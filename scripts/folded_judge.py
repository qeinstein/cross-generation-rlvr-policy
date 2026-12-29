"""One arm on an engine that cannot hold an adapter (a model split over two cards): the adapter is folded into the weights first.

  python scripts/folded_judge.py fold BASE_FOLDER ADAPTER.pt OUT_FOLDER
  python scripts/folded_judge.py judge FOLDER PROBLEMS.json OUT ARM --host llama --expect 0.352 --made-from ADAPTER.pt [--sampled]

Before any answer, the folded model must give the stored check answers the chance that the same adapter gave them on the L4 (--expect, natural log a token).
Same problems, prompts, stop rules, random seeds and marking as `other_family.py judge`."""
from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]


def fold(a: argparse.Namespace) -> None:
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    base, out = Path(a.base), Path(a.out); out.mkdir(parents=True); state = torch.load(a.adapter, map_location="cpu", weights_only=True); used = set()
    shards = sorted(base.glob("model*.safetensors")); assert shards, f"no weights in {base}"
    for f in shards:
        with safe_open(f, "pt") as s:
            new = {}
            for k in s.keys():
                w = s.get_tensor(k); name = k.removesuffix(".weight")
                if name in state:  # the L4 engine holds the adapter in bf16 too
                    A, B = (state[name][x].to(torch.bfloat16).float() for x in ("lora_A", "lora_B")); assert w.shape == (B.shape[0], A.shape[1]), k; w = w.float() + B @ A; used.add(name)
                w = w.to(torch.float16) if w.is_floating_point() else w; assert not w.is_floating_point() or w.isfinite().all(), f"{k} does not fit float16"; new[k] = w.contiguous()
        save_file(new, out / f.name, {"format": "pt"})
    assert used == set(state), f"{len(state) - len(used)} adapter layers were not found in the model"
    for f in base.iterdir():
        if f.is_file() and not f.name.endswith(".safetensors"):
            shutil.copy(f, out / f.name)
    print(f"FOLDED {len(used)} layers into {len(shards)} files", flush=True)


def judge(a: argparse.Namespace) -> None:
    from other_family import CAP, HOSTS, answers, load, rows, save, there
    from src.eval_harness.native_adapter import build_llm
    from step1_teacher_eval_audit import MODELS, stop_rules
    from vllm import SamplingParams

    D, out = load(Path(a.problems)), Path(a.out); ps, end = D["problems"], out / f"judged_{a.arm}.json.gz"
    if there(end, ps):
        return print("JUDGED BEFORE")
    e = build_llm(a.folder, {}, 1, llama=True, dtype="float16", gpu_memory_utilization=0.93, max_num_seqs=64, max_model_len=CAP + 2048, enable_prefix_caching=True, seed=0, tensor_parallel_size=a.cards)
    got = e.generate([{"prompt_token_ids": q["ids"]} for q in D["check"]], SamplingParams(temperature=0, max_tokens=1, prompt_logprobs=0))
    now = -float(np.mean([np.mean([x[t].logprob for x, t in zip(r.prompt_logprobs[q["p_len"]:], q["ids"][q["p_len"]:])]) for q, r in zip(D["check"], got)]))
    print(f"CHECK {a.arm}: the Qwen model's answers cost {now:.4f} a token, on the L4 {a.expect}", flush=True)
    if not abs(now - a.expect) <= 0.01:  # nan is not within 0.01 either
        raise SystemExit("WRONG MODEL OR FORMAT")
    rules = stop_rules("abel", HOSTS[a.host][0]); params = [SamplingParams(**({"temperature": 1.0, "top_p": 0.95, "seed": p["n"]} if a.sampled else {"temperature": 0}), max_tokens=CAP, **rules) for p in ps]
    made = hashlib.sha256(repr(sorted(rules.items())).encode() + Path(a.made_from).read_bytes()).hexdigest()[:16]; part = out / f"judged_{a.arm}.part.json.gz"
    how = f"{MODELS[HOSTS[a.host][0]]} {a.arm} folded {'sampled' if a.sampled else 'greedy'} float16 {CAP} {made}"
    save(end, rows(ps, answers(e, None, [p["prompt"] for p in ps], params, ps, part, D["check"][0]["ids"][0], how))); part.unlink(missing_ok=True)
    s = [x["samples"][0] for x in load(end)]; print(f"JUDGED {a.arm}: {100 * np.mean([x['right'] for x in s]):.1f}% right, {np.mean([x['n_tokens'] for x in s]):.0f} tokens, cut off {100 * np.mean([x['finish'] == 'length' for x in s]):.1f}%", flush=True); print("JUDGEEND", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(required=True)
    p = sub.add_parser("fold"); p.set_defaults(run=fold); p.add_argument("base"); p.add_argument("adapter"); p.add_argument("out")
    p = sub.add_parser("judge"); p.set_defaults(run=judge); p.add_argument("folder"); p.add_argument("problems"); p.add_argument("out"); p.add_argument("arm"); p.add_argument("--host", choices=("llama", "mistral"), required=True); p.add_argument("--expect", type=float, required=True); p.add_argument("--made-from", required=True); p.add_argument("--sampled", action="store_true"); p.add_argument("--cards", type=int, default=2)
    a = ap.parse_args(); a.run(a)
