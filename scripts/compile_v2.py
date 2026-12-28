#!/usr/bin/env python3
"""Build rank-r adapters under protocol v2 (plan step 9): compiled shift ("port"), offline SFT and offline DPO.

Differences from src/compiler/default_recipe.py: SimpleRL's literal chat prompt, stop on <|im_end|>, every token
shifted (no fork selection, no second round), longer calibration answers, and the 300 held-out dev problems are
excluded from calibration. All three arms use the same 256 prompts per seed. No answers or verifiers are used.

  python scripts/compile_v2.py rollouts --pair 7b_1.7b --source student --seeds 42 123 456
  python scripts/compile_v2.py rollouts --pair 7b_1.7b --source teacher --seeds 42 123 456   # for sft and dpo
  python scripts/compile_v2.py fit --pair 7b_1.7b --arm port --seeds 42 123 456

Rollouts are sampled once at --cap tokens. A sample cut to N tokens is distributed as if sampled with limit N, and
cached log-probs do not depend on later tokens, so `fit --max-new-tokens N` just slices the same cache.
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import re
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO_ROOT), str(REPO_ROOT / "scripts")]

import step1_teacher_eval_audit as audit  # noqa: E402

OUT_DIR = REPO_ROOT / "results" / "adapters_v2"
PAIRS = {
    "7b_1.7b": {"student": "student_1.7b", "rl": "teacher_7b", "base": "teacher_7b_base"},
    # The teacher's own base: transfer loses nothing, so any gap to the teacher is what a small adapter cannot hold.
    "7b_self": {"student": "teacher_7b_base", "rl": "teacher_7b", "base": "teacher_7b_base"},
    # The student has its own published RL version (rl_1.5b) to compare with. After the chat prompt this small base writes
    # nonsense (69 of 80 answers never ended, in float32), so it reads the simple prompt its RL version was trained with.
    "7b_1.5b": {"student": "q25_1.5b", "rl": "teacher_7b", "base": "teacher_7b_base", "prompts": ("abel", "simplerl")},
    "14b_14b": {"student": "student", "rl": "teacher", "base": "teacher_base"},
    # Each model reads the answer after the prompt that suits it, in its own tokens.
    "7b_llama8b": {"student": "llama_8b", "rl": "teacher_7b", "base": "teacher_7b_base",
                   "prompts": ("abel", "simplerl")},
    # Control: the same teacher before its RL, to tell "RL was carried" from "a stronger model taught a weaker one".
    "7b_llama8b_base": {"student": "llama_8b", "rl": "teacher_7b_base", "base": "teacher_7b_base", "prompts": ("abel", "simplerl")},
    # The same two sets of answers in a family that has never seen them (scripts/other_family.py install makes its caches).
    "7b_mistral7b": {"student": "mistral_7b", "rl": "teacher_7b", "base": "teacher_7b_base", "prompts": ("abel", "simplerl")},
    "7b_mistral7b_base": {"student": "mistral_7b", "rl": "teacher_7b_base", "base": "teacher_7b_base", "prompts": ("abel", "simplerl")},
    # The same with one prompt for all three models. After "simplerl", which asks for a box, the RL teacher forbids ending
    # without one; the student's own prompt never asks for it, and the port then teaches it not to stop.
    "7b_llama8b_same": {"student": "llama_8b", "rl": "teacher_7b", "base": "teacher_7b_base", "prompts": ("abel", "abel")},
    "14b_llama8b": {"student": "llama_8b", "rl": "teacher", "base": "teacher_base", "prompts": ("abel", "simplerl")},
    "14b_qwen35": {"student": "qwen35_9b", "rl": "teacher", "base": "teacher_base", "prompts": ("simplerl", "simplerl")},
    "llama8b_1.7b": {"student": "student_1.7b", "rl": "rl_llama_8b", "base": "llama_8b",
                     "prompts": ("simplerl", "abel")},
    # The teacher was trained with its own prompt, so everyone reads that one.
    "olmo_8b": {"student": "qwen3_8b", "rl": "rl_olmo_7b", "base": "olmo_7b", "prompts": ("olmo", "olmo")},
    # Python instead of maths (plan step 18)
    "code_1.7b": {"student": "student_1.7b", "rl": "rl_code_7b", "base": "code_7b", "style": "code_chat"},
}
FIRST_PROMPTS = N_PROMPTS = 256  # --n-prompts changes N_PROMPTS; a larger set begins with the same 256


def use_prompts(args: argparse.Namespace) -> None:
    global N_PROMPTS
    N_PROMPTS = getattr(args, "n_prompts", None) or FIRST_PROMPTS


def repo_of(pair: str, role: str) -> str:
    return audit.MODELS[PAIRS[pair][role]]


def prompt_style(pair: str, role: str) -> str:
    """Prompt used by the student, or by both teachers."""
    style = PAIRS[pair].get("style", "simplerl")
    return PAIRS[pair].get("prompts", (style, style))[role != "student"]


def is_cross(pair: str) -> bool:
    return "prompts" in PAIRS[pair]


def tokenizer(pair: str, role: str):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(repo_of(pair, role))


def in_student_tokens(pair: str, p: dict, out, stu_tok) -> tuple[list[int], list[int]]:
    """A teacher answer as the student would have written it: its own prompt, tokens and stop token."""
    from src.compiler.cross_shift import own_stop

    prompt = stu_tok(audit.build_prompt(p["problem"], prompt_style(pair, "student")))["input_ids"]
    gen = stu_tok(out.text, add_special_tokens=False, split_special_tokens=True)["input_ids"]
    return prompt, gen + ([own_stop(stu_tok)] if out.finish_reason == "stop" else [])


def without_stop_string(gen: list[int], text: str, tok) -> list[int]:
    """The answer without the stop string ("\\nQuestion:"), which vLLM cuts from the text but not from the tokens.

    It ends with the stop token instead: the student chose to finish there, so the decision to stop gets a target too.
    """
    from src.compiler.cross_shift import own_stop

    n = len(gen)
    while n and len(tok.decode(gen[:n], skip_special_tokens=True)) > len(text):
        n -= 1
    return gen[:n] + [own_stop(tok)]


def calibration_problems(seed: int, n: int | None = None, code: bool = False) -> list[dict]:
    """MATH train, level >= 2, without MATH-500 and without the held-out dev problems. Or prompts for Python code."""
    n = n or N_PROMPTS
    if code:
        from src.eval_harness.code_suites import calibration_problems as code_problems

        return code_problems(seed, n)
    from datasets import load_dataset

    def norm(s: str) -> str:
        return re.sub(r"\s+", " ", s.strip())

    banned = {norm(p["problem"]) for stage in ("dev", "confirm") for p in audit.load_problems(stage, 300, 42)}
    items = []
    for i, r in enumerate(load_dataset("SevenAIGmbH/MATH-lighteval", "default", split="train")):
        lvl = re.search(r"\d", str(r["level"]))
        if lvl and int(lvl.group()) >= 2 and norm(r["problem"]) not in banned:
            items.append({"id": f"math_train_{i}", "problem": r["problem"]})
    random.Random(seed).shuffle(items)
    return items[:n]


def prompts_tag() -> str:
    return "" if N_PROMPTS == FIRST_PROMPTS else f"_n{N_PROMPTS}"


def rollout_path(pair: str, source: str, seed: int, cap: int) -> Path:
    """source: student, teacher, or after_NAME = the student carrying the adapter NAME_s{seed} (second round)."""
    return OUT_DIR / pair / f"cache_rollouts_{source}_s{seed}_m{cap}{prompts_tag()}.pt"


def load_rollouts(pair: str, source: str, seed: int, cap: int) -> list[dict]:
    import torch

    d = torch.load(rollout_path(pair, source, seed, cap), weights_only=False)
    if source.startswith("after_") and d["adapter_sha"] != audit.file_hash(adapter_of(pair, source, seed)):
        sys.exit(f"{source} s{seed}: these answers were written with another version of the adapter. Move them away.")
    want = prompt_style(pair, "rl" if source.startswith("teacher") else "student")
    if d.get("prompt", want) != want:  # files from before 2026-12-23 do not say
        sys.exit(f"{source} s{seed}: these answers were written after the prompt {d['prompt']}, not {want}. Move them away.")
    return d["seqs"]


def adapter_of(pair: str, source: str, seed: int) -> Path:
    return OUT_DIR / pair / f"{source.removeprefix('after_')}_s{seed}.pt"


def cmd_rollouts(args: argparse.Namespace) -> None:
    import torch

    use_prompts(args)
    after = args.source.startswith("after_")
    if not after and args.source not in ("student", "teacher", "teacher_f16"):
        sys.exit("--source must be student, teacher, teacher_f16 or after_NAME")
    todo = []
    for s in args.seeds:
        if rollout_path(args.pair, args.source, s, args.cap).exists():
            load_rollouts(args.pair, args.source, s, args.cap)  # stops if the adapter has changed since
        else:
            todo.append(s)
    if not todo:
        print("[v2] rollouts exist, skipping")
        return
    from vllm import LLM, SamplingParams

    problems = {s: calibration_problems(s, code=args.pair.startswith("code")) for s in todo}
    role = "rl" if args.source.startswith("teacher") else "student"
    style = prompt_style(args.pair, role)
    loras, kw = {}, {}
    if after:
        import tempfile

        from vllm.lora.request import LoRARequest

        from src.eval_harness.model_loader import AdapterSpec, export_adapters_as_peft_dir

        names = ("model.layers.", "model.language_model.layers.") if PAIRS[args.pair]["student"] == "qwen35_9b" else None
        rank, tmp = 1, Path(tempfile.mkdtemp(prefix="lora_"))
        for i, s in enumerate(todo):
            d, r = export_adapters_as_peft_dir([AdapterSpec(path=adapter_of(args.pair, args.source, s))], tmp / str(s), rename=names)
            loras[s], rank = LoRARequest(f"{args.source}_s{s}", i + 1, d), max(rank, r)
        kw = {"enable_lora": True, "max_loras": len(todo), "max_lora_rank": next(r for r in (1, 8, 16, 32, 64) if r >= rank)}
    llm = LLM(model=repo_of(args.pair, role), dtype="float16" if args.source == "teacher_f16" else "bfloat16", max_model_len=args.cap + 2048, **kw,
              seed=audit.engine_seed(args.pair, args.source if after else role, args.cap, todo), enable_prefix_caching=True, **audit.engine_memory(PAIRS[args.pair][role]))
    rules = audit.stop_rules(style, PAIRS[args.pair][role])
    if after:  # an adapter may end with the chat stop token it was trained with, as in eval_v2
        rules["stop_token_ids"] = audit.stop_rules("simplerl", PAIRS[args.pair][role]).get("stop_token_ids")
    reqs = [(s, k, audit.build_prompt(p["problem"], style)) for s in todo for k, p in enumerate(problems[s])]
    if after:
        from eval_v2 import check_adapters

        check_adapters(llm, {str(s): r for s, r in loras.items()}, repo_of(args.pair, role),
                       {str(s): str(adapter_of(args.pair, args.source, s)) for s in todo}, [r[2] for r in reqs[:2]])
    stu_tok = tokenizer(args.pair, "student") if is_cross(args.pair) and role == "rl" else None
    t0 = time.time()
    outs = llm.generate(
        [r[2] for r in reqs],
        [SamplingParams(temperature=1.0, top_p=0.95, max_tokens=args.cap, **rules)] * len(reqs),
        **({"lora_request": [loras[r[0]] for r in reqs]} if after else {}))
    for s in todo:
        seqs, n_len = [], 0
        for (rs, k, _), o in zip(reqs, outs):
            if rs != s:
                continue
            gen = list(o.outputs[0].token_ids)  # includes the stop token, so learning to stop is part of the target
            n_len += o.outputs[0].finish_reason == "length"
            p = list(o.prompt_token_ids)
            if isinstance(o.outputs[0].stop_reason, str) and not stu_tok:
                gen = without_stop_string(gen, o.outputs[0].text, llm.get_tokenizer())
            if stu_tok:
                p, gen = in_student_tokens(args.pair, problems[s][k], o.outputs[0], stu_tok)
            if gen:
                seqs.append({"ids": torch.tensor(p + gen), "p_len": len(p), "g_len": len(gen), "prompt_idx": k})
        path = rollout_path(args.pair, args.source, s, args.cap)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"seqs": seqs, "problem_ids": [p["id"] for p in problems[s]], "wall_sec": time.time() - t0, "prompt": style,
                    "adapter_sha": audit.file_hash(adapter_of(args.pair, args.source, s)) if after else None}, path)
        boxed = sum("\\boxed" in o.outputs[0].text for (rs, *_), o in zip(reqs, outs) if rs == s)
        print(f"[v2] {path.name}: {len(seqs)} answers, mean {sum(q['g_len'] for q in seqs) / len(seqs):.0f} tokens, "
              f"{n_len} hit the limit, {boxed} with a box", flush=True)


def _shared_vocab(pair: str):
    if is_cross(pair):
        from src.compiler.cross_shift import stop_ids

        tok = tokenizer(pair, "student")
        return max(tok.get_vocab().values()) + 1, stop_ids(tok)[0]
    toks = [tokenizer(pair, r) for r in ("student", "rl", "base")]
    vocabs = [t.get_vocab() for t in toks]
    n = min(len(v) for v in vocabs)
    ref = {i: t for t, i in vocabs[0].items() if i < n}
    if any({i: t for t, i in v.items() if i < n} != ref for v in vocabs[1:]):
        sys.exit("tokenizers differ: use the cross-tokenizer compiler")
    pad = toks[0].pad_token_id
    return n, pad if pad is not None else audit.CHATML_STOP_IDS[1]


def _device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"  # cpu is only for the tests


def _load(repo: str, dtype=None):
    import torch
    from src.compiler.offline_compiler import load_text_causal_lm

    return load_text_causal_lm(repo, device=_device(), dtype=dtype or torch.bfloat16, attn_implementation="sdpa")


def _free() -> None:
    import torch

    gc.collect()
    torch.cuda.empty_cache()


_FIT_MODEL: dict = {}


def fit_model(pair: str, rank: int):
    """The frozen student with adapters attached, kept between fits (every fit re-initialises the adapters)."""
    if (pair, rank) not in _FIT_MODEL:
        from src.compiler.rank_adapter import attach_rank_adapters

        _FIT_MODEL.clear()
        _free()
        student = _load(repo_of(pair, "student"))
        for p in student.parameters():
            p.requires_grad = False
        _FIT_MODEL[pair, rank] = student, attach_rank_adapters(student, rank=rank)
    return _FIT_MODEL[pair, rank]


CROSS_SCORING = 3  # raise it when cross_shift.py scores tokens differently: old caches and adapters are then not reused


def cached_shift(args: argparse.Namespace, source: str = "student") -> dict[int, list[dict]]:
    """Student top-k log-probs and both teachers' log-probs at the same tokens, for every seed. Cached on disk.

    The student is always the plain one, whoever wrote the answers: in the second round the goal is still
    "plain student + shift", now at the places the adapted student reaches.
    """
    import torch
    from src.compiler.offline_compiler import cache_m2_topk_batched, cache_teacher_at_topidx_batched

    union = getattr(args, "support", "top") == "union"
    exact = {"float32": "_tf32", "float16": "_tf16"}.get(getattr(args, "teacher_dtype", "bfloat16"), "")

    def path(s: int) -> Path:
        tag = ("" if source == "student" else f"{source}_")
        return OUT_DIR / args.pair / f"cache_shift_{tag}s{s}_m{args.cap}_k{args.top_k}{'_union' if union else ''}{exact}{prompts_tag()}{f'_x{CROSS_SCORING}' if is_cross(args.pair) else ''}.pt"

    def fresh(s: int) -> bool:  # rebuilt rollouts make the cache stale
        r = rollout_path(args.pair, source, s, args.cap)
        if source != "student":
            load_rollouts(args.pair, source, s, args.cap)  # stops if they belong to another adapter
        return path(s).exists() and (not r.exists() or path(s).stat().st_mtime >= r.stat().st_mtime)

    out = {s: torch.load(path(s), weights_only=False) for s in args.seeds if fresh(s)}
    todo = [s for s in args.seeds if s not in out]
    if todo:
        n_vocab, pad = _shared_vocab(args.pair)
        _FIT_MODEL.clear()  # it carries an adapter, and its memory is needed here
        _free()
        for s in todo:
            out[s] = load_rollouts(args.pair, source, s, args.cap)
        flat = [q for s in todo for q in out[s]]
        kw = dict(shared_vocab=n_vocab, pad_token_id=pad, batch_size=args.cache_batch, device=_device())
        m = _load(repo_of(args.pair, "student"))
        with torch.inference_mode():
            cache_m2_topk_batched(m, flat, top_k=args.top_k, **kw)
        del m
        _free()
        if union and not is_cross(args.pair):
            widen(args, flat, n_vocab, pad)
        if is_cross(args.pair):
            _cross_teachers(args, {s: out[s] for s in todo})
        for key, role in (() if is_cross(args.pair) else (("lp_m1_base", "base"), ("lp_m1_rl", "rl"))):
            cache_teacher_at_topidx_batched(repo_of(args.pair, role), flat, key=key, eos_token_id=pad,
                                            dtype=_teacher_dtype(args), **kw)
            _free()
        if union:
            drop_repeats(flat)
        if any(not torch.isfinite(q[k]).all() for q in flat for k in ("lp_m1_base", "lp_m1_rl")):  # a float16 overflow
            sys.exit("the teachers' log-probs are not all finite: use --teacher-dtype float32")
        for s in todo:
            torch.save(out[s], path(s))
    return out


UNION = (24, 8)  # the student's and the RL teacher's most likely tokens, plus the stop tokens


def widen(args: argparse.Namespace, seqs: list[dict], n_vocab: int, pad: int) -> None:
    """Replace the student's top 32 by the union of its top 24, the RL teacher's top 8 and the stop tokens.

    An entry that repeats a token gets lp_m2 = -1e4 and no shift, so it has no probability anywhere.
    """
    import torch
    from src.compiler.offline_compiler import cache_m2_topk_batched, cache_student_at_topidx_batched

    kw = dict(shared_vocab=n_vocab, pad_token_id=pad, batch_size=args.cache_batch, device=_device())
    tea = [{k: q[k] for k in ("ids", "p_len", "g_len")} for q in seqs]
    m = _load(repo_of(args.pair, "rl"), _teacher_dtype(args))
    with torch.inference_mode():
        cache_m2_topk_batched(m, tea, top_k=UNION[1], **kw)
    del m
    _free()
    stops = torch.tensor([t for t in audit.CHATML_STOP_IDS if t < n_vocab], dtype=torch.int32)
    missed = total = 0.0
    for q, t in zip(seqs, tea):
        far = (t["top_idx"][:, :, None] != q["top_idx"][:, None, :]).all(-1)  # teacher tokens the student's 32 leave out
        missed, total = missed + float((t["lp_m2"].exp() * far).sum()), total + len(far)
        q["top_idx"] = torch.cat([q["top_idx"][:, :UNION[0]], t["top_idx"], stops.expand(len(far), -1)], dim=-1)
    print(f"[v2] RL teacher probability on tokens outside the student's top {args.top_k}: {100 * missed / total:.3f}% on average", flush=True)
    m = _load(repo_of(args.pair, "student"))
    with torch.inference_mode():
        cache_student_at_topidx_batched(m, seqs, lp_key="lp_m2", ent_key="ent_m2", **kw)
    del m
    _free()


def drop_repeats(seqs: list[dict]) -> None:
    import torch

    for q in seqs:
        ix = q["top_idx"]
        again = torch.stack([(ix[:, :k] == ix[:, k:k + 1]).any(-1) for k in range(ix.shape[1])], dim=-1)
        for k, v in (("lp_m2", -1e4), ("lp_m1_base", 0.0), ("lp_m1_rl", 0.0)):
            q[k] = q[k].masked_fill(again, v)


def union_targets(seqs: list[dict], clip: float) -> list:
    """Student + shift on the chosen tokens. A last column holds all other tokens, which are not shifted."""
    import torch

    out = []
    for q in seqs:
        lp = q["lp_m2"].float()
        rest = (1.0 - lp.exp().sum(-1, keepdim=True)).clamp_min(1e-6)
        shift = (q["lp_m1_rl"].float() - q["lp_m1_base"].float()).clamp(-clip, clip)
        out.append(torch.softmax(torch.cat([lp + shift, rest.log()], dim=-1), dim=-1))
    return out


def reshape_shift(seqs: list[dict], scale: float, kl_cap: float, clip: float) -> tuple[list[dict], dict]:
    """Scale the shift, limit it to +-clip, then shrink it per token to the largest share whose KL stays under kl_cap."""
    import torch

    out, capped, total = [], 0, 0
    for q in seqs:
        lp = q["lp_m2"].float()
        ref = torch.log_softmax(lp, -1)
        d = ((q["lp_m1_rl"].float() - q["lp_m1_base"].float()) * scale).clamp(-clip, clip)

        def kl(a):
            t = torch.log_softmax(lp + a * d, -1)
            return (t.exp() * (t - ref)).sum(-1, keepdim=True)

        a = torch.ones(len(lp), 1)
        if kl_cap:
            over = kl(a) > kl_cap  # the KL grows with a: along the line lp + a d its derivative is a times a variance
            low, high = torch.zeros_like(a), torch.ones_like(a)
            for _ in range(20):
                mid = (low + high) / 2
                low, high = torch.where(kl(mid) > kl_cap, low, mid), torch.where(kl(mid) > kl_cap, mid, high)
            a = torch.where(over, low, a)
            capped += int(over.sum())
        total += len(lp)
        out.append({**q, "lp_m1_rl": q["lp_m1_base"].float() + a * d})
    return out, {"tokens_capped": round(capped / total, 4)}


def _teacher_dtype(args: argparse.Namespace):
    import torch

    return getattr(torch, getattr(args, "teacher_dtype", "bfloat16"))


def _cross_union(args: argparse.Namespace, flat: list[dict], prompts: list[str], stu_tok, tea_tok) -> None:
    """The student's top tokens become its top 24, the RL teacher's top 8 written as student tokens, and the stop tokens."""
    import torch
    from src.compiler.cross_shift import prepare, stop_ids, teacher_top
    from src.compiler.offline_compiler import cache_student_at_topidx_batched

    prepare(flat, stu_tok, tea_tok, prompts)
    m = _load(repo_of(args.pair, "rl"), _teacher_dtype(args))
    extra, missed = teacher_top(m, flat, UNION[1], stu_tok, tea_tok, batch_size=args.cache_batch, device=_device())
    del m
    _free()
    print(f"[v2] RL teacher probability on tokens outside the student's top {args.top_k}: {100 * missed:.3f}% on average", flush=True)
    stops = torch.tensor(stop_ids(stu_tok), dtype=torch.int32)
    for q, e in zip(flat, extra):
        q["top_idx"] = torch.cat([q["top_idx"][:, :UNION[0]].int(), e.int(), stops.expand(len(e), -1)], dim=-1)
    n_vocab, pad = _shared_vocab(args.pair)
    m = _load(repo_of(args.pair, "student"))
    with torch.inference_mode():
        cache_student_at_topidx_batched(m, flat, lp_key="lp_m2", ent_key="ent_m2", shared_vocab=n_vocab, pad_token_id=pad,
                                        batch_size=args.cache_batch, device=_device())
    del m
    _free()


def _cross_teachers(args: argparse.Namespace, seqs: dict[int, list[dict]]) -> None:
    import torch
    from src.compiler.cross_shift import prepare, score_teacher, stop_ids, token_bytes

    stu_tok, tea_tok = tokenizer(args.pair, "student"), tokenizer(args.pair, "rl")
    base_tok = tokenizer(args.pair, "base")  # special tokens may have other names, as in OLMo's RL model
    if token_bytes(base_tok) != token_bytes(tea_tok) or stop_ids(base_tok) != stop_ids(tea_tok):
        sys.exit("the teacher and its base have different vocabularies")
    flat, prompts = [], []
    for s, qs in seqs.items():
        problems = calibration_problems(s, code=args.pair.startswith("code"))
        flat += qs
        prompts += [audit.build_prompt(problems[q["prompt_idx"]]["problem"], prompt_style(args.pair, "rl")) for q in qs]
    if getattr(args, "support", "top") == "union":
        _cross_union(args, flat, prompts, stu_tok, tea_tok)
    print(f"[v2] matching tokens: {prepare(flat, stu_tok, tea_tok, prompts)}", flush=True)
    for key, role in (("lp_m1_base", "base"), ("lp_m1_rl", "rl")):
        m = _load(repo_of(args.pair, role), _teacher_dtype(args))
        score_teacher(m, flat, key, tea_tok, batch_size=args.cache_batch, device=_device())
        del m
        _free()


def loop_start(gen: list[int], block: int = 64, repeated: float = 0.75) -> int:
    """Where an answer only repeats itself until its end; its length if it does not.

    A place is a repeat when its next 8 tokens already came earlier in the answer. Walks back from the end while at
    least 75% of a block of 64 are repeats, so loops of any length are found and their first pass is kept.
    A list of some 50 or more cases that differ only in their numbers also counts as a loop near its end.
    """
    seen, rep = set(), []
    for i in range(len(gen) - 7):
        piece = tuple(gen[i:i + 8])
        rep.append(piece in seen)
        seen.add(piece)
    start = len(rep)
    while start >= block and sum(rep[start - block:start]) >= repeated * block:
        start -= block
    if 0 < start < block and sum(rep[:start]) >= repeated * start:  # what is left at the front is less than a block
        start = 0
    while start < len(rep) and not rep[start]:  # the first block may begin with new text
        start += 1
    return start if len(rep) - start >= 2 * block else len(gen)


def clean(seqs: list[dict], limit: int) -> tuple[list[dict], dict]:
    """Without answers under 8 tokens, and without the looping end of answers that hit the token limit."""
    out, info = [], {"dropped_short": 0, "loops_cut": 0, "loop_tokens_cut": 0}
    for q in seqs:
        g = int(q["g_len"])
        if g >= limit:
            keep = loop_start(q["ids"][q["p_len"]:].tolist())
            if keep < g:
                info["loops_cut"] += 1
                info["loop_tokens_cut"] += g - keep
                q, g = cut([q], keep)[0], keep
        if g < 8:
            info["dropped_short"] += 1
        else:
            out.append(q)
    return out, info


AFTER_BOX = 32


def cut_after_box(seqs: list[dict], tok) -> tuple[list[dict], dict]:
    """End an answer 32 tokens after its first complete \\boxed{...}. What a base model writes later is mostly another
    problem or nonsense; the 32 tokens keep the place where the teacher says "stop here"."""
    from src.compiler.cross_shift import token_bytes

    names, out, info = token_bytes(tok), [], {"cut_after_box": 0, "tokens_cut_after_box": 0}
    for q in seqs:
        text, depth, end = b"", 0, None
        for n, t in enumerate(q["ids"][q["p_len"]:].tolist(), 1):
            at = len(text)
            text += (names[t] if t < len(names) else None) or b""
            for i in range(at, len(text)):
                if depth:
                    depth += {123: 1, 125: -1}.get(text[i], 0)
                    end = n if depth == 0 else None
                elif text[i] == 123 and text[:i].endswith(b"\\boxed"):
                    depth = 1
                if end:
                    break
            if end:
                break
        if end and int(q["g_len"]) > end + AFTER_BOX:
            info["cut_after_box"] += 1
            info["tokens_cut_after_box"] += int(q["g_len"]) - end - AFTER_BOX
            q = cut([q], end + AFTER_BOX)[0]
        out.append(q)
    return out, info


def cut(seqs: list[dict], limit: int) -> list[dict]:
    """The same answers as if they had been sampled with a shorter token limit."""
    out = []
    for q in seqs:
        g = min(int(q["g_len"]), limit)
        r = {**q, "g_len": g, "ids": q["ids"][: q["p_len"] + g]}
        for k in ("ent_m2", "lp_m2", "top_idx", "lp_m1_base", "lp_m1_rl", "mapped", "no_target"):
            if k in q:
                r[k] = q[k][:g]
        out.append(r)
    return out


def shift_stats(seqs: list[dict], clip: float) -> dict:
    import torch

    d = torch.cat([q["lp_m1_rl"] - q["lp_m1_base"] for q in seqs]).float()
    p = torch.cat([q["lp_m2"] for q in seqs]).float().exp()
    over = d.abs() > clip
    top1 = d[:, 0].abs()
    return {"tokens": len(d), "student_mass_in_top_k": round(float(p.sum(-1).mean()), 4),
            "positions_with_a_clipped_token": round(float(over.any(-1).float().mean()), 4),
            "student_mass_clipped": round(float((p * over).sum(-1).mean()), 5),
            "mean_abs_shift_top1": round(float(top1.mean()), 4)}


def control_targets(seqs: list[dict], targets: list, kind: str, clip: float, seed: int) -> tuple[list, dict]:
    """Targets for the two controls (plan steps 21 and 22), in place of the real shift.

    sharpen   the student's own distribution at one lower temperature, chosen so that the mean entropy equals that of
              the real targets. Same confidence, no information from the teacher.
    shuffled  the real shifts, dealt out to other tokens with nearly the same student entropy (blocks of 64 in entropy
              order). Same sizes and same sharpening on average, but the content no longer fits the context.
    teacher   ordinary distillation: the RL teacher's own distribution over the student's top tokens, without its base and
              without a clip. A baseline, not a control: does taking the difference to the base help at all?
    """
    import torch

    lp = torch.cat([q["lp_m2"] for q in seqs]).float()
    lens = [int(q["g_len"]) for q in seqs]

    def entropy(p) -> float:
        return float(-(p * p.clamp_min(1e-12).log()).sum(-1).mean())

    want = entropy(torch.cat(targets).float())
    if kind == "sharpen":
        lo, hi = 0.05, 20.0
        for _ in range(60):
            beta = (lo * hi) ** 0.5
            lo, hi = (beta, hi) if entropy(torch.softmax(beta * lp, -1)) > want else (lo, beta)
        p, info = torch.softmax(beta * lp, -1), {"inverse_temperature": round(beta, 4)}
    elif kind == "teacher":
        rl = torch.cat([q["lp_m1_rl"] for q in seqs]).float()
        p, info = torch.softmax(rl, -1), {"teacher_mass_in_top_k": round(float(rl.exp().sum(-1).mean()), 4)}
    else:
        d = torch.cat([q["lp_m1_rl"] - q["lp_m1_base"] for q in seqs]).float().clamp(-clip, clip)
        order = torch.cat([q["ent_m2"] for q in seqs]).float().argsort(stable=True)
        g = torch.Generator().manual_seed(seed)
        source = order.clone()
        for block in range(0, len(order), 64):
            n = len(order[block:block + 64])
            # a random cyclic order moves every shift to a different token
            perm = torch.randperm(n, generator=g)
            source[block:block + n][perm] = order[block:block + n][perm.roll(1)]
        moved = torch.empty_like(d)
        moved[order] = d[source]
        p, info = torch.softmax(lp + moved, -1), {}
    info.update(entropy_real_targets=round(want, 4), entropy_control_targets=round(entropy(p), 4),
                entropy_student=round(entropy(torch.softmax(lp, -1)), 4))
    return list(p.split(lens)), info


# defaults of `fit`, filled in late so that --like can tell which ones were typed
PLAIN = {"max_new_tokens": 2048, "clip": 3.0, "top_k": 32, "beta": 0.1, "cap": 2048}


def cmd_fit(args: argparse.Namespace) -> None:
    import torch
    from src.compiler.offline_baselines import fit_rank1_offline_dpo, fit_rank1_offline_sft
    from src.compiler.offline_compiler import fit_rank_adapter_kl
    from src.compiler.targets import build_target_probs

    def path(s: int) -> Path:
        return OUT_DIR / args.pair / f"{args.name or args.arm}_s{s}.pt"

    keys = ("arm", "max_new_tokens", "clip", "top_k", "rank", "epochs", "lr", "beta", "cap", "shift", "reshuffle", "clean", "answers",
            "loss", "weight_power", "support", "length_normalize", "teacher_dtype", "teacher_answers",
            "init", "shift_scale", "kl_cap", "scoring", "cut_after_box", "n_prompts")
    before = {"reshuffle": False, "clean": False, "answers": ["student"], "loss": "forward", "weight_power": 0.0,
              "support": "top", "length_normalize": False, "teacher_dtype": "bfloat16",
              "teacher_answers": "teacher", "init": "random", "shift_scale": 1.0, "kl_cap": 0.0, "scoring": 1, "cut_after_box": False, "n_prompts": FIRST_PROMPTS}  # adapters built before these options existed
    args.scoring = CROSS_SCORING if args.arm == "port" and is_cross(args.pair) else 1
    if args.like:
        pair, _, name = args.like.rpartition("/")
        like = json.loads((OUT_DIR / (pair or args.pair) / f"{name}_s42.json").read_text())["config"]
        if like["arm"] != args.arm:
            sys.exit(f"{args.like} is a {like['arm']} adapter, not {args.arm}")
        given = {k for k in ("answers", "epochs", "loss", "weight_power", "support", "teacher_dtype", "teacher_answers",
                             "init", "shift_scale", "kl_cap", "lr", "n_prompts", *PLAIN) if getattr(args, k) is not None}
        given |= {k for k in ("reshuffle", "clean", "length_normalize", "cut_after_box") if getattr(args, k)}
        for k in set(keys) - {"rank", "shift", "scoring"} - given:
            setattr(args, k, like.get(k, before.get(k)) if k in before else like[k])
    if args.shift != "rl" and not args.like:
        sys.exit("controls need --like: they train with the settings and learning rate of the real adapter")
    for k, v in (before | PLAIN | {"epochs": 6}).items():
        if getattr(args, k) is None:
            setattr(args, k, v)
    if args.arm != "port" and (args.reshuffle or args.loss != "forward" or args.weight_power or args.support != "top"):
        sys.exit("--reshuffle, --loss, --weight-power and --support are for the port arm (SFT and DPO always reshuffle)")
    if args.teacher_dtype != "bfloat16" and args.arm != "port":
        sys.exit("--teacher-dtype is for the port arm; sft and dpo have --teacher-answers")
    if args.teacher_answers != "teacher" and args.arm == "port":
        sys.exit("--teacher-answers is for the sft and dpo arms: the port never sees a teacher answer")
    if args.arm != "dpo" and args.length_normalize:
        sys.exit("--length-normalize is for the dpo arm")
    if args.shift == "teacher" and is_cross(args.pair):
        sys.exit("--shift teacher needs a teacher with the student's tokens: other pairs hold no plain teacher probabilities")
    if args.support == "union" and args.shift != "rl":
        sys.exit("--support union is not written for controls")
    if args.arm != "port" and (args.shift_scale != 1.0 or args.kl_cap) or args.shift != "rl" and (args.shift_scale != 1.0 or args.kl_cap):
        sys.exit("--shift-scale and --kl-cap are for the port arm, without controls")
    if (args.loss != "forward" or args.weight_power or args.support != "top" or args.shift_scale != 1.0 or args.kl_cap) and args.lr is None and args.arm == "port":
        sys.exit("--loss, --weight-power and --support need an explicit --lr")
    if args.arm == "sft" and args.answers != ["student"]:
        sys.exit("SFT does not use the student's answers")
    if len(set(args.answers)) != len(args.answers) or f"after_{args.name or args.arm}" in args.answers:
        sys.exit("--answers repeats a source or names the adapter being built")
    settings = {k: getattr(args, k) for k in keys}
    use_prompts(args)
    todo = []
    for s in args.seeds:
        if path(s).with_suffix(".json").exists():
            have = json.loads(path(s).with_suffix(".json").read_text())["config"]
            bad = {k: (have.get(k, before.get(k)), v) for k, v in settings.items() if have.get(k, before.get(k)) != v}
            if bad:
                sys.exit(f"{path(s).name} was built with other settings (have, want): {bad}. Use another --name.")
        else:
            todo.append(s)
    if not todo:
        print("[v2] adapters exist, skipping")
        return
    n_vocab, pad = _shared_vocab(args.pair)
    if args.arm == "port":
        caches = [cached_shift(args, src) for src in args.answers]
    student, adapters = fit_model(args.pair, args.rank)
    free = None
    if args.pass_tokens is not None and _device() == "cuda":
        from src.compiler.fit_passes import measure_free_tokens

        free = measure_free_tokens(student, n_vocab)
    if args.pass_tokens == 0:
        args.pass_tokens = min(free or 2200, 8800)  # passes that need no recomputing are the cheapest

    for s in todo:
        info: dict = {}
        if args.arm == "port":
            seqs, lr = [q for c in caches for q in cut(c[s], args.max_new_tokens)], args.lr
            if args.clean:
                seqs, info["clean"] = clean(seqs, args.max_new_tokens)
            if args.cut_after_box:
                seqs, info["cut_after_box"] = cut_after_box(seqs, tokenizer(args.pair, "student"))
            if args.shift_scale != 1.0 or args.kl_cap:
                seqs, info["kl_cap"] = reshape_shift(seqs, args.shift_scale, args.kl_cap, args.clip)
            if is_cross(args.pair):  # last: it depends on the final size of the other shifts
                from src.compiler.cross_shift import fill_unmapped

                seqs = fill_unmapped(seqs, args.clip)
            if args.support == "union":
                targets = union_targets(seqs, args.clip)
            else:
                targets, _ = build_target_probs(seqs, shift_mode="raw_rl", mask_mode="alltok", clip_val=args.clip, seed=s)
            info["shift"] = shift_stats(seqs, args.clip)
            if args.shift != "rl":
                targets, info["control"] = control_targets(seqs, targets, args.shift, args.clip, s)
                # The automatic rate depends on the size of the shift. A control must not lose by training slower.
                real = OUT_DIR / args.pair / f"{args.like}_s{s}.json"
                lr = json.loads(real.read_text())["fit"]["lr_used"]

            def fit(mb: int) -> dict:
                return fit_rank_adapter_kl(
                    student, adapters, seqs, targets, shared_vocab=n_vocab, pad_token_id=pad, epochs=args.epochs,
                    batch_size=16, micro_batch_size=mb, lr=lr or 1e-3, eta_min=1e-5, warmup_frac=0.10,
                    grad_checkpointing=args.grad_ckpt, seed=s, save_path=path(s), auto_lr=lr is None and not is_cross(args.pair), device=_device(),
                    restore_best_epoch=True, stage_name=f"{args.arm} s{s}",
                    pass_tokens=args.pass_tokens, free_tokens=free, reshuffle=args.reshuffle,
                    loss=args.loss, weight_power=args.weight_power, init=args.init)
        else:
            rolls = {}
            for src in (["teacher"] if args.arm == "sft" else ["teacher", *args.answers]):
                got = cut(load_rollouts(args.pair, args.teacher_answers if src == "teacher" else src, s, args.cap), args.max_new_tokens)
                if args.clean:
                    got, info[f"clean_{src}"] = clean(got, args.max_new_tokens)
                if args.cut_after_box:
                    got, info[f"cut_after_box_{src}"] = cut_after_box(got, tokenizer(args.pair, "student"))
                rolls[src] = {q["prompt_idx"]: q for q in got}
            # one pair per prompt and source of worse answers: the teacher's answer against each
            pairs = [(src, i) for src in list(rolls)[1:] or ["teacher"] for i in sorted(set(rolls["teacher"]) & set(rolls[src]))]
            chosen = [rolls["teacher"][i] for _, i in pairs]
            kw = dict(pad_token_id=pad, epochs=args.epochs, batch_size=16, grad_checkpointing=args.grad_ckpt,
                      seed=s, save_path=path(s), device=_device(), pass_tokens=args.pass_tokens, init=args.init)

            def fit(mb: int) -> dict:
                if args.arm == "sft":
                    return fit_rank1_offline_sft(student, adapters, chosen, micro_batch_size=mb, free_tokens=free,
                                                 lr=args.lr or 3e-4, **kw)
                return fit_rank1_offline_dpo(student, adapters, chosen, [rolls[src][i] for src, i in pairs],
                                             micro_batch_size=mb, lr=args.lr or 1e-4, beta=args.beta,
                                             free_tokens=free, length_normalize=args.length_normalize, **kw)

        mb = args.micro_batch
        while True:
            t0 = time.time()
            try:
                info["fit"] = fit(mb)
                break
            except torch.OutOfMemoryError:
                if free is not None and free > 100:  # gradients do not depend on what is recomputed
                    free = int(0.6 * free)
                    print(f"[v2] out of memory, restarting with {free} tokens free of checkpointing", flush=True)
                elif mb == 1 or args.pass_tokens:
                    raise
                else:
                    mb //= 2  # gradients do not depend on the micro-batch size, so restarting is safe
                    print(f"[v2] out of memory, restarting with micro-batch {mb}", flush=True)
            student.zero_grad(set_to_none=True)
            _free()
        info.update(seed=s, seconds=round(time.time() - t0, 1), micro_batch=mb, config=vars(args) | {"fn": None})
        path(s).with_suffix(".json").write_text(json.dumps(info, indent=2, default=str), encoding="utf-8")
        print(f"[v2] wrote {path(s).name}: {json.dumps({k: info[k] for k in info if k != 'config'})}", flush=True)
        _free()


def cmd_scale(args: argparse.Namespace) -> None:
    """NAME_s{seed} -> NAME_x{factor}_s{seed}: the same adapter, stronger or weaker. Allowed for every method alike."""
    import torch

    for s in args.seeds:
        src = OUT_DIR / args.pair / f"{args.name}_s{s}.pt"
        for x in args.factors:
            dst = src.with_name(f"{args.name}_x{x:g}_s{s}.pt")
            if dst.exists():
                print(f"[v2] exists: {dst.name}")
                continue
            info = json.loads(src.with_suffix(".json").read_text())
            torch.save({k: {**v, "lora_B": v["lora_B"] * x} for k, v in torch.load(src, weights_only=True).items()}, dst)
            info["scaled"] = {"from": src.name, "factor": x}
            dst.with_suffix(".json").write_text(json.dumps(info, indent=2), encoding="utf-8")
            print(f"[v2] wrote {dst.name}")


def cmd_kl(args: argparse.Namespace) -> None:
    """How far port adapters are from their target on answers they were not trained on: --on SOURCE of --on-seed."""
    import torch
    from src.compiler.offline_compiler import cache_student_at_topidx_batched, fit_rank_adapter_kl
    from src.compiler.rank_adapter import load_rank_adapters
    from src.compiler.targets import build_target_probs

    use_prompts(args)
    n_vocab, pad = _shared_vocab(args.pair)
    args.seeds, args.top_k = [args.on_seed], 32
    seqs = [q for q in cached_shift(args, args.on)[args.on_seed]]
    if args.unseen_by:  # leave out problems that the adapters' own prompt sets contain
        code, (seed, n) = args.pair.startswith("code"), args.unseen_by
        known = {p["id"] for p in calibration_problems(seed, n, code)}
        mine = calibration_problems(args.on_seed, code=code)
        seqs = [q for q in seqs if mine[q["prompt_idx"]]["id"] not in known]
        print(f"[v2] {len(seqs)} answers to problems outside the first {n} of seed {seed}", flush=True)
    seqs, _ = clean(seqs, 2048)
    if is_cross(args.pair):
        from src.compiler.cross_shift import fill_unmapped

        seqs = fill_unmapped(seqs, args.clip)
    targets, _ = build_target_probs(seqs, shift_mode="raw_rl", mask_mode="alltok", clip_val=args.clip, seed=args.on_seed)
    for name in args.names:
        rank = torch.load(OUT_DIR / args.pair / f"{name}.pt", weights_only=True).popitem()[1]["lora_A"].shape[0]
        student, adapters = fit_model(args.pair, rank)
        load_rank_adapters(adapters, OUT_DIR / args.pair / f"{name}.pt")
        r = fit_rank_adapter_kl(student, adapters, seqs, targets, shared_vocab=n_vocab, pad_token_id=pad, epochs=0,
                                micro_batch_size=args.micro_batch, warm_start=True, device=_device(), measure_only=True)
        print(f"[v2] {name} on {args.on} answers of seed {args.on_seed}: KL {r['kl_init']:.4f} without, {r['kl']:.4f} with the "
              f"adapter ({100 * (1 - r['kl'] / r['kl_init']):.0f}% closed)", flush=True)
        # the plain loss does not see where else the adapter puts probability
        got = [{k: q[k] for k in ("ids", "p_len", "g_len", "top_idx")} for q in seqs]
        with torch.inference_mode():
            cache_student_at_topidx_batched(student, got, lp_key="lp", ent_key="ent", shared_vocab=n_vocab, pad_token_id=pad,
                                            batch_size=args.cache_batch, device=_device())
        a, b = (1 - torch.cat([q[k] for q in x]).float().exp().sum(-1) for x, k in ((seqs, "lp_m2"), (got, "lp")))
        print(f"[v2]   outside the plain student's top {args.top_k}: {100 * a.mean():.2f}% without, {100 * b.mean():.2f}% with the adapter; "
              f"places with over 10% there: {100 * (a > 0.1).float().mean():.2f}% and {100 * (b > 0.1).float().mean():.2f}%", flush=True)


def fit_many(ap: argparse.ArgumentParser, file: Path) -> None:
    import shlex
    import traceback

    lines = [ln for ln in file.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")]
    jobs, failed = [ap.parse_args(["fit", *shlex.split(ln)]) for ln in lines], []  # a typo stops everything at once
    for ln, job in zip(lines, jobs):
        print(f"[v2] fit {ln}", flush=True)
        try:
            cmd_fit(job)
        except (Exception, SystemExit) as e:  # one bad fit must not cost the others
            traceback.print_exc()
            failed.append(f"{ln}: {e!r}")
            _FIT_MODEL.clear()
            _free()
    if failed:
        sys.exit("[v2] failed fits:\n" + "\n".join(failed))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("rollouts")
    r.add_argument("--source", required=True, help="student, teacher (bf16), teacher_f16 (float16), or after_NAME: the student carrying the adapter NAME_s{seed}")
    r.set_defaults(fn=cmd_rollouts)
    f = sub.add_parser("fit")
    f.add_argument("--arm", choices=("port", "sft", "dpo"), required=True)
    f.add_argument("--name", help="output name, when it is not just the arm")
    f.add_argument("--like", metavar="NAME", help="take the settings of the adapter NAME_s42 (PAIR/NAME for another pair), except --rank, --shift and any setting given here")
    f.add_argument("--max-new-tokens", type=int, default=None, help="default: 2048")
    f.add_argument("--clip", type=float, default=None, help="default: 3")
    f.add_argument("--top-k", type=int, default=None, help="default: 32")
    f.add_argument("--rank", type=int, default=1)
    f.add_argument("--shift", choices=("rl", "sharpen", "shuffled", "teacher"), default="rl",
                   help="port arm only: two controls, and 'teacher' = ordinary distillation")
    f.add_argument("--epochs", type=int, default=None, help="default: 6, or what --like used")
    f.add_argument("--loss", choices=("forward", "reverse", "mix"), default=None, help="port: direction of the KL")
    f.add_argument("--weight-power", type=float, default=None, help="port: weight tokens by the size of the change to this power")
    f.add_argument("--support", choices=("top", "union"), default=None,
                   help="port: the student's top tokens only, or also the RL teacher's, the stop tokens and one entry for the rest")
    f.add_argument("--teacher-dtype", choices=("bfloat16", "float16", "float32"), default=None,
                   help="port: number format of both teachers when the shift is measured. SimpleRL-Zoo stores its models in "
                        "float32, and most of what RL changed is smaller than a bf16 step")
    f.add_argument("--init", choices=("random", "data"), default=None,
                   help="data: start lora_A from the gradient of the method's own loss on 64 of its answers (all arms)")
    f.add_argument("--shift-scale", type=float, default=None, help="port: multiply the shift before it is limited")
    f.add_argument("--kl-cap", type=float, default=None, metavar="NATS",
                   help="port: shrink the whole shift of a token until KL(target || student) is at most this, instead of "
                        "cutting single candidates; use with --clip 10, which then only guards against extremes")
    f.add_argument("--teacher-answers", choices=("teacher", "teacher_f16"), default=None,
                   help="sft and dpo: answers of the teacher run in bf16, or in float16, which keeps nearly all of its RL changes")
    f.add_argument("--length-normalize", action="store_true", help="dpo: mean instead of summed log-probs")
    f.add_argument("--lr", type=float, default=None, help="default: 1e-3 port, 3e-4 sft, 1e-4 dpo")
    f.add_argument("--beta", type=float, default=None, help="default: 0.1")
    f.add_argument("--micro-batch", type=int, default=8)
    f.add_argument("--cache-batch", type=int, default=8)
    f.add_argument("--reshuffle", action="store_true", help="port: new random batches every epoch, as SFT and DPO have")
    f.add_argument("--clean", action="store_true", help="drop answers under 8 tokens and the looping end of cut-off answers")
    f.add_argument("--cut-after-box", action="store_true", help=f"end every answer {AFTER_BOX} tokens after its first complete \\\\boxed{{}}")
    f.add_argument("--answers", nargs="+", default=None, metavar="SOURCE",
                   help="default: student, or what --like used. Whose answers to train on (port) or to prefer the teacher's over (dpo); a second round is: student after_NAME")
    f.add_argument("--grad-ckpt", action="store_true")
    f.add_argument("--pass-tokens", type=int, default=None, metavar="N",
                   help="split each step by padded tokens instead of --micro-batch, and checkpoint only when "
                        "needed; 0 = as many tokens as fit without checkpointing")
    f.set_defaults(fn=cmd_fit)
    m = sub.add_parser("fit-many", help="several fits in one process: one `fit` argument line per line of the file")
    m.add_argument("file", type=Path)
    m.set_defaults(fn=lambda args: fit_many(ap, args.file))
    x = sub.add_parser("scale", help="copies of finished adapters with a stronger or weaker effect")
    x.add_argument("--name", required=True)
    x.add_argument("--factors", type=float, nargs="+", default=[1.25, 1.5])
    x.set_defaults(fn=cmd_scale)
    k = sub.add_parser("kl", help="distance of port adapters to their target on answers they were not trained on")
    k.add_argument("--names", nargs="+", required=True, help="file names without .pt")
    k.add_argument("--on", default="student", help="whose answers: student, or after_NAME")
    k.add_argument("--on-seed", type=int, default=123)
    k.add_argument("--unseen-by", type=int, nargs=2, metavar=("SEED", "N"), help="only problems that are not among the first N of SEED")
    k.add_argument("--clip", type=float, default=3.0)
    k.add_argument("--teacher-dtype", choices=("bfloat16", "float16", "float32"), default="float32")
    k.add_argument("--cache-batch", type=int, default=8)
    k.add_argument("--micro-batch", type=int, default=8)
    k.set_defaults(fn=cmd_kl)
    for p in (r, f, x, k):
        p.add_argument("--pair", choices=PAIRS, required=True)
        p.add_argument("--seeds", type=int, nargs="+", default=[42])
        if p is not x:
            p.add_argument("--n-prompts", type=int, default=None, help="unlabelled prompts per seed, for every method. Default: 256")
        p.add_argument("--cap", type=int, default=None if p is f else 2048, help="default: 2048")
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
