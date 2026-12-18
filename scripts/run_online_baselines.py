#!/usr/bin/env python3
"""Heavily optimized 100%-budget Online Baselines & Compile->RELEX Trainer (Steps 9-10, 15).

Speed & correctness optimizations (matching compiler/eval_harness standards):
  1. Length-sorted micro-batched GRPO & OPD backward passes (mb=4-8 instead of bs=1 -> ~4x faster)
     with exact token-level batch weighting (Dr. GRPO) and zero-tensor logsumexp gather.
  2. Unique-vocab lm_head slicing (~50x less lm_head FLOPs/VRAM) in batched Online Direct-OPD / S2D-OPD.
  3. Zero-copy reference model for LoRA-GRPO/Compile->RELEX (toggle adapter scale=0.0 -> 0 extra VRAM!).
  4. Automatic GPU residency for small/mid teachers; safe student+optimizer CPU offload with
     --offload-teachers when scoring 7B-14B teachers on 23GB L4 / 40GB A100 GPUs.
  5. Exact linear weight-space RELEX extrapolation for both full-param and LoRA checkpoints
     (eliminating quadratic B(T)@A(T) distortion).
  6. Matched GPU-minute curve logging (--curve-steps + --prior-compile-sec + --eval-curve) with
     single-session multi-LoRA vLLM evaluation.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import re
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.compiler.offline_compiler import (
    _build_response_gather_indices,
    _forward_selected_logits,
    _forward_selected_topk_logits,
    forward_selected_chosen_logprobs,
    load_text_causal_lm,
    load_unlabeled_code_calibration_prompts,
)
from src.compiler.rank_adapter import (
    TemporarilyMergedLoRA,
    attach_rank_adapters,
    merge_and_unwrap_rank_adapters,
    save_rank_adapters,
)
from src.eval_harness.accounting import ComputeTracker
from src.eval_harness.benchmarks import format_math_prompt, format_mbpp_prompt
from src.eval_harness.gpu_profile import can_colocate_vllm_rollouts, get_gpu_profile
from src.eval_harness.model_loader import AdapterSpec, merge_rank_adapters_into_model
from src.eval_harness.runner import (
    atomic_write_json,
    evaluate_variants_single_vllm_session,
    recommend_max_model_len,
    run_evaluation_job,
)
from src.eval_harness.verifiers import (
    extract_boxed,
    extract_python_code,
    math_answers_match,
    verify_code_scripts_parallel,
)
from src.online.losses import (
    compute_direct_opd_loss,
    compute_grpo_advantages,
    compute_grpo_loss,
    compute_s2d_opd_loss,
)
from src.online.relex import extrapolate_relex_lora_into_base_sd, extrapolate_relex_state_dicts
from src.online.vllm_rollout import BatchStopStringsCriteria, ColocatedVLLMRolloutEngine
from src.online.vllm_rollout import truncate_at_stop_strings as _truncate_at_stop_strings

BASE_MATH_STOPS = ["\n\nProblem:", "\nProblem:", "\n\nQuestion:", "\n\nExercise:"]
BASE_CODE_STOPS = ["\n```", "```", "\n\nTask:", "\nTask:"]


def load_math_train_pool(seed: int = 42, *, prompt_mode: str = "base", tokenizer=None) -> list[tuple[str, str]]:
    """Load leak-free MATH train (problem, answer) pairs (levels >= 2, deduped vs MATH-500)."""
    from datasets import load_dataset

    test_ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    test_probs = {re.sub(r"\s+", " ", r["problem"].strip()) for r in test_ds}
    train_ds = load_dataset("SevenAIGmbH/MATH-lighteval", "default", split="train")

    pool: list[tuple[str, str]] = []
    for row in train_ds:
        pnorm = re.sub(r"\s+", " ", row["problem"].strip())
        if pnorm in test_probs:
            continue
        lvl_str = str(row.get("level", "Level 3"))
        m = re.search(r"(\d+)", lvl_str)
        if m and int(m.group(1)) < 2:
            continue
        gold = extract_boxed(str(row.get("solution", ""))) or str(row.get("answer", "")).strip()
        if not gold:
            continue
        pool.append((format_math_prompt(row["problem"], prompt_mode=prompt_mode, tokenizer=tokenizer), gold))

    rng = random.Random(seed)
    rng.shuffle(pool)
    return pool


def load_code_train_pool(seed: int = 42, *, prompt_mode: str = "base", tokenizer=None) -> list[tuple[str, str]]:
    """Load leak-free MBPP train+validation (prompt, unit_test_code) pairs deduped vs MBPP+/HE+ test."""
    from datasets import load_dataset

    test_texts: set[str] = set()
    for repo in ("evalplus/mbppplus", "evalplus/humanevalplus"):
        try:
            for r in load_dataset(repo, split="test"):
                test_texts.add(re.sub(r"\s+", " ", str(r.get("prompt", "")).strip().lower()))
        except Exception:
            pass

    pool: list[tuple[str, str]] = []
    for sp in ("train", "validation"):
        ds = load_dataset("google-research-datasets/mbpp", "full", split=sp)
        for row in ds:
            txt = str(row.get("text", "")).strip()
            norm = re.sub(r"\s+", " ", txt.lower())
            tlist = [str(t) for t in (row.get("test_list") or []) if str(t).strip()]
            if not txt or norm in test_texts or not tlist:
                continue
            test_code = "\n".join(tlist)
            pool.append((format_mbpp_prompt(txt, tlist[0], prompt_mode=prompt_mode, tokenizer=tokenizer), test_code))

    rng = random.Random(seed)
    rng.shuffle(pool)
    return pool


class PinnedReadOnlyOffload:
    """Zero-copy-back GPU loader for frozen read-only teacher models (12x faster PCIe offload on L4).

    Pins all parameters & buffers permanently in host RAM once. On `__enter__`, streams weights
    one-way CPU->GPU (`non_blocking=True`). On `__exit__`, simply re-binds parameters back to the
    permanent pinned CPU tensors and frees GPU memory — ZERO GPU->CPU transfer and ZERO re-pinning!
    """

    def __init__(self, model: torch.nn.Module, device: str = "cuda"):
        self.model = model
        self.device = device
        self._cpu_params: dict[str, torch.Tensor] = {}
        self._cpu_buffers: dict[str, torch.Tensor] = {}
        # Pin in host RAM whenever free RAM comfortably exceeds 1.5x model size + 8GB (~25-50 GB/s DMA!)
        can_pin = False
        if torch.cuda.is_available():
            try:
                import psutil

                model_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
                avail_bytes = int(psutil.virtual_memory().available)
                can_pin = avail_bytes > int(model_bytes * 1.5 + 8 * 1024**3)
            except Exception:
                can_pin = False
        for name, p in model.named_parameters():
            t = p.detach().to("cpu")
            if can_pin and not t.is_pinned():
                try:
                    t = t.pin_memory()
                except RuntimeError:
                    pass
            p.data = t
            self._cpu_params[name] = t
        for name, b in model.named_buffers():
            t = b.detach().to("cpu")
            if can_pin and not t.is_pinned():
                try:
                    t = t.pin_memory()
                except RuntimeError:
                    pass
            b.data = t
            self._cpu_buffers[name] = t

    def __enter__(self):
        with torch.no_grad():
            for name, p in self.model.named_parameters():
                p.data = self._cpu_params[name].to(self.device, non_blocking=True)
            for name, b in self.model.named_buffers():
                b.data = self._cpu_buffers[name].to(self.device, non_blocking=True)
        return self.model

    def __exit__(self, exc_type, exc_val, exc_tb):
        with torch.no_grad():
            for name, p in self.model.named_parameters():
                p.data = self._cpu_params[name]
            for name, b in self.model.named_buffers():
                b.data = self._cpu_buffers[name]
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return False


def _move_optimizer_state(opt: torch.optim.Optimizer, device: str) -> None:
    """Move all tensor states inside an AdamW optimizer to `device`."""
    for state in opt.state.values():
        for k, v in state.items():
            if torch.is_tensor(v):
                state[k] = v.to(device, non_blocking=(device == "cuda"))


def _set_use_cache(model, flag: bool) -> None:
    cfg = getattr(model, "config", None)
    if cfg is not None:
        if hasattr(cfg, "use_cache"):
            cfg.use_cache = flag
        text_cfg = getattr(cfg, "text_config", None)
        if text_cfg is not None and hasattr(text_cfg, "use_cache"):
            text_cfg.use_cache = flag


@torch.inference_mode()
def sample_rollouts_hf(
    model,
    tok,
    prompts: list[str],
    *,
    group_size: int = 8,
    max_new_tokens: int = 768,
    max_prompt_length: int = 1024,
    temperature: float = 0.8,
    top_p: float = 0.95,
    stop_strings: list[str] | None = None,
    gen_batch_size: int = 16,
    device: str = "cuda",
) -> list[dict]:
    """Generate G rollouts per prompt using chunked pure-GPU decoding, then truncate at stop strings."""
    tok.padding_side = "left"
    model.eval()
    _set_use_cache(model, True)

    flat_p = [p for p in prompts for _ in range(group_size)]
    active_stops = BASE_MATH_STOPS if stop_strings is None else stop_strings
    rollouts: list[dict] = []
    eos_id = tok.eos_token_id
    pad_id = tok.pad_token_id
    gbs = max(1, int(gen_batch_size))

    from transformers import StoppingCriteriaList

    for st in range(0, len(flat_p), gbs):
        chunk_p = flat_p[st : st + gbs]
        enc = tok(chunk_p, return_tensors="pt", padding=True, truncation=True, max_length=max_prompt_length).to(device)
        in_len = int(enc["input_ids"].shape[1])

        gen_kwargs = dict(
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )
        if active_stops:
            gen_kwargs["stopping_criteria"] = StoppingCriteriaList(
                [
                    BatchStopStringsCriteria(
                        tok, active_stops, prompt_len=in_len, eos_token_id=eos_id, check_every=16
                    )
                ]
            )
        try:
            out = model.generate(**enc, logits_to_keep=1, **gen_kwargs)
        except TypeError:
            out = model.generate(**enc, **gen_kwargs)

        for bi in range(out.shape[0]):
            nonpad = enc["attention_mask"][bi].nonzero(as_tuple=True)[0]
            p_start = int(nonpad[0].item())
            p_len = in_len - p_start
            gen = out[bi, in_len:]
            stop_mask = gen == eos_id
            if pad_id is not None and pad_id != eos_id:
                stop_mask = stop_mask | (gen == pad_id)
            stop_pos = stop_mask.nonzero(as_tuple=True)[0]
            if len(stop_pos) > 0:
                first_stop = int(stop_pos[0].item())
                g_len = first_stop + 1 if int(gen[first_stop].item()) == eos_id else first_stop
            else:
                g_len = int(gen.shape[0])
            g_len = max(1, g_len)
            g_len, text = _truncate_at_stop_strings(tok, gen[:g_len], active_stops)
            full_ids = torch.cat([out[bi, p_start:in_len], gen[:g_len]], dim=0).cpu()
            rollouts.append({"ids": full_ids, "p_len": p_len, "g_len": g_len, "text": text})
    _set_use_cache(model, False)
    return rollouts


@torch.inference_mode()
def score_chosen_logprobs_batched(
    model,
    rollouts: list[dict],
    *,
    shared_vocab: int,
    pad_token_id: int,
    batch_size: int = 16,
    device: str = "cuda",
) -> list[torch.Tensor]:
    """Vectorized response-only chosen-token log-prob scoring (zero fp32 log_softmax tensor!)."""
    model.eval()
    out_lps: list[torch.Tensor | None] = [None] * len(rollouts)
    order = sorted(range(len(rollouts)), key=lambda i: int(rollouts[i]["ids"].shape[0]))

    for st in range(0, len(order), batch_size):
        idxs = order[st : st + batch_size]
        max_l = max(int(rollouts[i]["ids"].shape[0]) for i in idxs)
        inp_cpu = torch.full((len(idxs), max_l), pad_token_id, dtype=torch.long)
        msk_cpu = torch.zeros((len(idxs), max_l), dtype=torch.long)
        for bi, i in enumerate(idxs):
            L = int(rollouts[i]["ids"].shape[0])
            inp_cpu[bi, :L] = rollouts[i]["ids"]
            msk_cpu[bi, :L] = 1
        inp = inp_cpu.to(device, non_blocking=True)
        msk = msk_cpu.to(device, non_blocking=True)

        b_idx, p_idx, g_lens = _build_response_gather_indices(rollouts, idxs, device)
        flat_tgt = torch.cat(
            [rollouts[i]["ids"][rollouts[i]["p_len"] : rollouts[i]["p_len"] + rollouts[i]["g_len"]] for i in idxs],
            dim=0,
        ).to(device, non_blocking=True)
        lp_flat = forward_selected_chosen_logprobs(
            model, inp, msk, b_idx, p_idx, flat_tgt, shared_vocab=shared_vocab, chunk_size=512
        ).cpu()
        off = 0
        for i, gl in zip(idxs, g_lens):
            out_lps[i] = lp_flat[off : off + gl]
            off += gl
    return [x for x in out_lps if x is not None]


@torch.inference_mode()
def score_topk_logprobs_batched(
    model,
    rollouts: list[dict],
    *,
    shared_vocab: int,
    top_k: int = 32,
    pad_token_id: int = 0,
    eos_token_id: int = 0,
    top_idx_list: list[torch.Tensor] | None = None,
    batch_size: int = 16,
    device: str = "cuda",
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Vectorized response-only top-K log-prob scoring (zero fp32 log_softmax tensor!)."""
    model.eval()
    lps_out: list[torch.Tensor | None] = [None] * len(rollouts)
    idx_out: list[torch.Tensor | None] = [None] * len(rollouts)
    order = sorted(range(len(rollouts)), key=lambda i: int(rollouts[i]["ids"].shape[0]))

    backbone, lm_head = None, None
    from src.compiler.offline_compiler import resolve_text_backbone_and_lm_head

    backbone, lm_head = resolve_text_backbone_and_lm_head(model)
    use_chunked_lm = backbone is not None and lm_head is not None
    w_eff = lm_head.weight[:shared_vocab] if (use_chunked_lm and isinstance(lm_head, torch.nn.Linear)) else None
    b_eff = (
        (lm_head.bias[:shared_vocab] if lm_head.bias is not None else None)
        if (use_chunked_lm and isinstance(lm_head, torch.nn.Linear))
        else None
    )

    for st in range(0, len(order), batch_size):
        idxs = order[st : st + batch_size]
        max_l = max(int(rollouts[i]["ids"].shape[0]) for i in idxs)
        inp_cpu = torch.full((len(idxs), max_l), pad_token_id, dtype=torch.long)
        msk_cpu = torch.zeros((len(idxs), max_l), dtype=torch.long)
        for bi, i in enumerate(idxs):
            ids = rollouts[i]["ids"].clone()
            ids[ids >= shared_vocab] = eos_token_id
            L = int(ids.shape[0])
            inp_cpu[bi, :L] = ids
            msk_cpu[bi, :L] = 1
        inp = inp_cpu.to(device, non_blocking=True)
        msk = msk_cpu.to(device, non_blocking=True)

        b_idx, p_idx, g_lens = _build_response_gather_indices(rollouts, idxs, device)
        if use_chunked_lm:
            h_sel = backbone(input_ids=inp, attention_mask=msk).last_hidden_state[b_idx, p_idx]
            n_resp = int(h_sel.shape[0])
        else:
            lg_resp = _forward_selected_logits(model, inp, msk, b_idx, p_idx, shared_vocab)
            n_resp = int(lg_resp.shape[0])

        if top_idx_list is None:
            lp_chunks, id_chunks = [], []
            for cs in range(0, n_resp, 512):
                ce = min(n_resp, cs + 512)
                if use_chunked_lm:
                    ch = (
                        F.linear(h_sel[cs:ce], w_eff, b_eff).float()
                        if w_eff is not None
                        else lm_head(h_sel[cs:ce])[:, :shared_vocab].float()
                    )
                else:
                    ch = lg_resp[cs:ce].float()
                log_z = torch.logsumexp(ch, dim=-1, keepdim=True)
                tlg, tid = torch.topk(ch, k=top_k, dim=-1)
                lp_chunks.append((tlg - log_z).cpu())
                id_chunks.append(tid.to(torch.int32).cpu())
            lp_flat = torch.cat(lp_chunks, dim=0)
            id_flat = torch.cat(id_chunks, dim=0)
        else:
            flat_tidx = torch.cat([top_idx_list[i].long() for i in idxs], dim=0).to(device, non_blocking=True)
            lp_chunks = []
            for cs in range(0, n_resp, 512):
                ce = min(n_resp, cs + 512)
                if use_chunked_lm:
                    ch = (
                        F.linear(h_sel[cs:ce], w_eff, b_eff).float()
                        if w_eff is not None
                        else lm_head(h_sel[cs:ce])[:, :shared_vocab].float()
                    )
                else:
                    ch = lg_resp[cs:ce].float()
                log_z = torch.logsumexp(ch, dim=-1, keepdim=True)
                lp_chunks.append((ch.gather(-1, flat_tidx[cs:ce]) - log_z).cpu())
            lp_flat = torch.cat(lp_chunks, dim=0)
            id_flat = None

        off = 0
        for i, gl in zip(idxs, g_lens):
            lps_out[i] = lp_flat[off : off + gl]
            idx_out[i] = id_flat[off : off + gl] if id_flat is not None else top_idx_list[i]
            off += gl
    return [x for x in lps_out if x is not None], [x for x in idx_out if x is not None]


def _set_lora_scale(lora_ads, scale: float) -> None:
    if lora_ads:
        for ad in lora_ads.values():
            ad.scale = scale


def _snapshot_lora_dict(lora_ads) -> dict[str, dict[str, torch.Tensor]]:
    return {
        k: {"lora_A": v.lora_A.detach().cpu().clone(), "lora_B": v.lora_B.detach().cpu().clone()}
        for k, v in lora_ads.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Optimized 100%-budget Online Baselines & Compile->RELEX")
    parser.add_argument("--method", choices=["grpo", "compile_relex", "direct_opd", "s2d_opd"], required=True)
    parser.add_argument("--m2-base", required=True)
    parser.add_argument("--m1-base", default=None, help="Required for direct_opd and s2d_opd")
    parser.add_argument("--m1-rl", default=None, help="Required for direct_opd and s2d_opd")
    parser.add_argument("--m1-revision", default=None)
    parser.add_argument("--m2-revision", default=None)
    parser.add_argument("--m1-rl-adapter", default=None, help="Optional Rank-k adapter merged onto --m1-rl")
    parser.add_argument("--domain", default="math", choices=["math", "code"])
    parser.add_argument("--prompt-mode", default="base", choices=["base", "instruct", "math_4shot"])
    parser.add_argument("--max-model-len", type=int, default=None)
    parser.add_argument("--init-adapter", default=None, help="PATH or PATH:SCALE for compile_relex warm-start")
    parser.add_argument("--scale", required=True)
    parser.add_argument("--run-tag", default="", help="Optional suffix to isolate tuning sweep runs")
    parser.add_argument("--steps", type=int, default=80, help="80 = 100%% budget, 20 = 25%% budget")
    parser.add_argument("--prompts-per-step", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--train-micro-batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=768)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--cosine-lr", action="store_true", help="Use 10%% linear warmup + cosine decay to 0.1*lr")
    parser.add_argument("--kl-coef", type=float, default=0.01)
    parser.add_argument("--shift-clip", type=float, default=3.0)
    parser.add_argument("--shift-scale", type=float, default=1.0)
    parser.add_argument("--kl-direction", choices=["reverse", "forward"], default="reverse")
    parser.add_argument("--s2d-keep-frac", type=float, default=0.20)
    parser.add_argument("--lora-rank", type=int, default=0, help="0 = full-parameter; >0 = LoRA (e.g. 64)")
    parser.add_argument("--offload-teachers", action="store_true", help="Offload teachers/ref to CPU between steps")
    parser.add_argument("--grad-checkpointing", action="store_true")
    parser.add_argument("--vllm-rollouts", dest="vllm_rollouts", action="store_true", default=None)
    parser.add_argument("--no-vllm-rollouts", dest="vllm_rollouts", action="store_false")
    parser.add_argument(
        "--relex-steps", nargs="*", type=int, default=list(range(1, 21)),
        help="Observed prefix for RELEX: every step 1..T_cut (published algorithm)",
    )
    parser.add_argument("--relex-target-step", type=int, default=80)
    parser.add_argument("--curve-steps", nargs="*", type=int, default=[], help="Matched GPU-minute checkpoints to save")
    parser.add_argument("--prior-compile-sec", type=float, default=0.0, help="Prior offline compile sec for compile_relex")
    parser.add_argument("--eval-curve", action="store_true", help="Evaluate all saved --curve-steps checkpoints")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--suites", nargs="+", default=["math500", "amc23"])
    parser.add_argument("--eval-max-new-tokens", type=int, default=None, help="Optional max_new_tokens override for eval suites")
    parser.add_argument("--gpu-mem-util", type=float, default=0.88)
    parser.add_argument("--ckpt-dir", default="artifacts/checkpoints/online")
    parser.add_argument("--output", required=True)
    parser.add_argument("--skip-eval", action="store_true")
    args = parser.parse_args()

    if args.method in ("direct_opd", "s2d_opd") and (not args.m1_base or not args.m1_rl):
        raise ValueError(f"--m1-base and --m1-rl are required for {args.method}")
    if args.method == "compile_relex" and not args.init_adapter:
        raise ValueError("--init-adapter is required for compile_relex")

    from transformers import AutoTokenizer

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    tag_part = f"_{args.run_tag}" if args.run_tag else ""
    ckpt_root = Path(args.ckpt_dir) / f"{args.scale}_{args.method}{tag_part}_s{args.seed}"
    ckpt_root.mkdir(parents=True, exist_ok=True)
    out_file = Path(args.output)

    tracker = ComputeTracker(run_id=ckpt_root.name, scale=args.scale, method=args.method, n_gpus=1)

    tok_m2_kw = {"trust_remote_code": True}
    if args.m2_revision is not None:
        tok_m2_kw["revision"] = args.m2_revision
    tok = AutoTokenizer.from_pretrained(args.m2_base, **tok_m2_kw)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.truncation_side = "left"

    shared_vocab = len(tok)
    if args.m1_base:
        tok_m1_kw = {"trust_remote_code": True}
        if args.m1_revision is not None:
            tok_m1_kw["revision"] = args.m1_revision
        tok_m1 = AutoTokenizer.from_pretrained(args.m1_base, **tok_m1_kw)
        shared_vocab = min(shared_vocab, len(tok_m1))

    # Keep vision tower intact on student so save_pretrained() writes complete VL checkpoints (e.g. Qwen3.5-9B).
    student = load_text_causal_lm(
        args.m2_base,
        revision=args.m2_revision,
        device="cuda",
        dtype=torch.bfloat16,
        attn_implementation="auto",
        drop_vision_tower=False,
    )
    if args.init_adapter:
        merge_rank_adapters_into_model(student, [AdapterSpec.parse(args.init_adapter)])

    need_relex = args.method in ("grpo", "compile_relex") and len(args.relex_steps) >= 2
    base_sd_cpu = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()} if need_relex else None

    # If LoRA + warm-start + curve eval, persist warm-start base once so multi-LoRA vLLM evaluates all curve points at once
    lora_eval_base_dir: Path | None = None
    if args.lora_rank > 0 and args.init_adapter:
        lora_eval_base_dir = ckpt_root / "warmstart_base"
        student.save_pretrained(lora_eval_base_dir, safe_serialization=True)
        tok.save_pretrained(lora_eval_base_dir)

    # Zero-copy reference model when --lora-rank > 0 (toggle scale=0.0 = exact pi_compiled / M2_base!)
    ref_device = "cpu" if args.offload_teachers else "cuda"
    if args.lora_rank > 0:
        ref_model = None
        for p in student.parameters():
            p.requires_grad = False
        lora_ads = attach_rank_adapters(student, rank=args.lora_rank)
        trainable = [p for ad in lora_ads.values() for p in (ad.lora_A, ad.lora_B)]
    else:
        lora_ads = None
        ref_model = load_text_causal_lm(
            args.m2_base, revision=args.m2_revision, device=ref_device, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        if args.init_adapter:
            merge_rank_adapters_into_model(ref_model, [AdapterSpec.parse(args.init_adapter)])
        ref_model.eval()
        trainable = [p for p in student.parameters() if p.requires_grad]

    if args.grad_checkpointing and hasattr(student, "gradient_checkpointing_enable"):
        student.gradient_checkpointing_enable()
        if hasattr(student, "enable_input_require_grads"):
            student.enable_input_require_grads()

    # On <=48GB GPUs (L4 / A100-40GB) with offloaded 7B-14B teachers, offload student+opt during teacher scoring
    gpu_prof = get_gpu_profile()
    gpu_total_gb = gpu_prof.gpu_total_gb if gpu_prof.has_cuda else 80.0
    need_student_offload = bool(
        args.offload_teachers and args.method in ("direct_opd", "s2d_opd") and gpu_total_gb < 50.0
    )
    score_bs = 16 if (gpu_prof.is_80gb_class and not args.offload_teachers) else (8 if gpu_prof.is_80gb_class else 4)
    if need_student_offload:
        opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0)
    else:
        try:
            opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0, fused=True)
        except (TypeError, RuntimeError):
            opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0)

    scheduler = None
    if args.cosine_lr and args.steps > 1:
        warmup_steps = max(1, int(round(0.10 * args.steps)))

        def _lr_lambda(cur_step: int) -> float:
            if cur_step < warmup_steps:
                return float(cur_step + 1) / float(warmup_steps)
            prog = float(cur_step - warmup_steps) / float(max(1, args.steps - warmup_steps))
            return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)

    m1_base_mdl, m1_rl_mdl = None, None
    m1_base_offload, m1_rl_offload = None, None
    stream_teachers_from_disk = False
    if args.method in ("direct_opd", "s2d_opd"):
        is_14b_tea = any(x in args.m1_base.lower() for x in ("14b", "32b", "70b"))
        can_pin_teachers = (not args.offload_teachers) or (gpu_prof.host_ram_gb >= (95.0 if is_14b_tea else 55.0))
        if can_pin_teachers:
            m1_base_mdl = load_text_causal_lm(
                args.m1_base, revision=args.m1_revision, device=ref_device, dtype=torch.bfloat16, attn_implementation="auto"
            )
            m1_base_mdl.eval()
            m1_rl_rev = args.m1_revision if args.m1_rl_adapter is not None else None
            m1_rl_mdl = load_text_causal_lm(
                args.m1_rl, revision=m1_rl_rev, device=ref_device, dtype=torch.bfloat16, attn_implementation="auto"
            )
            if args.m1_rl_adapter is not None:
                merge_rank_adapters_into_model(m1_rl_mdl, [AdapterSpec(path=str(args.m1_rl_adapter), scale=1.0)])
            m1_rl_mdl.eval()
            if args.offload_teachers:
                m1_base_offload = PinnedReadOnlyOffload(m1_base_mdl, device="cuda")
                m1_rl_offload = PinnedReadOnlyOffload(m1_rl_mdl, device="cuda")
        else:
            stream_teachers_from_disk = True
            print(
                f"[{args.method}] Low host RAM ({gpu_prof.host_ram_gb:.0f}GB) for 14B teachers; streaming sequentially from disk.",
                flush=True,
            )

    if args.domain == "code":
        if args.method in ("grpo", "compile_relex"):
            pool = load_code_train_pool(seed=args.seed, prompt_mode=args.prompt_mode, tokenizer=tok)
        else:
            code_prompts = load_unlabeled_code_calibration_prompts(
                max(512, args.steps * args.prompts_per_step),
                seed=args.seed,
                prompt_mode=args.prompt_mode,
                tokenizer=tok,
            )
            pool = [(p, "") for p in code_prompts]
        active_stops = BASE_CODE_STOPS if args.prompt_mode == "base" else []
    else:
        pool = load_math_train_pool(seed=args.seed, prompt_mode=args.prompt_mode, tokenizer=tok)
        active_stops = BASE_MATH_STOPS if args.prompt_mode in ("base", "math_4shot") else []
    max_prompt_len = 1536 if args.prompt_mode == "math_4shot" else 1024
    relex_snaps: list[tuple[int, dict]] = []
    curve_ckpts: dict[int, dict] = {}
    step_logs: list[dict] = []
    pool_idx = 0

    m2_low = args.m2_base.lower()
    if gpu_prof.is_80gb_class:
        if any(x in m2_low for x in ("14b", "32b", "70b", "qwen3.5", "qwen3_5")):
            gen_bs = 16
        else:
            gen_bs = 32
    elif any(x in m2_low for x in ("14b", "32b", "70b", "olmo", "qwen3.5", "qwen3_5")) or args.prompt_mode == "math_4shot":
        gen_bs = 8
    elif any(x in m2_low for x in ("7b", "8b", "9b")):
        gen_bs = 16
    else:
        gen_bs = 32

    # Persistent colocated vLLM LoRA rollout engine on >=70GB GPUs (10-30x faster online rollouts!)
    vllm_rollout_engine: ColocatedVLLMRolloutEngine | None = None
    is_14b_tea_flag = bool(args.m1_base and any(x in args.m1_base.lower() for x in ("14b", "32b", "70b")))
    teachers_in_vram = bool(args.method in ("direct_opd", "s2d_opd") and (not args.offload_teachers or is_14b_tea_flag))
    auto_vllm_ok, auto_vllm_util = can_colocate_vllm_rollouts(
        args.m2_base, args.lora_rank, has_teachers_in_vram=teachers_in_vram, profile=gpu_prof
    )
    want_vllm_rollouts = auto_vllm_ok if args.vllm_rollouts is None else bool(args.vllm_rollouts and args.lora_rank > 0)
    if want_vllm_rollouts:
        rollout_base = str(lora_eval_base_dir) if lora_eval_base_dir is not None else args.m2_base
        rollout_rev = None if lora_eval_base_dir is not None else args.m2_revision
        try:
            vllm_rollout_engine = ColocatedVLLMRolloutEngine(
                rollout_base,
                revision=rollout_rev,
                max_lora_rank=args.lora_rank,
                max_prompt_len=max_prompt_len,
                max_new_tokens=args.max_new_tokens,
                gpu_memory_utilization=auto_vllm_util if auto_vllm_util > 0 else 0.30,
                seed=args.seed,
            )
            print(
                f"[{args.method}] Colocated vLLM LoRA rollout engine ACTIVE (util={auto_vllm_util or 0.30:.2f})",
                flush=True,
            )
        except Exception as e:
            print(f"[{args.method}] Colocated vLLM rollout fallback to HF generate ({e})", flush=True)
            vllm_rollout_engine = None

    t_train_start = time.perf_counter()

    import contextlib

    with contextlib.ExitStack() as rollout_stack:
        if vllm_rollout_engine is not None:
            rollout_stack.enter_context(vllm_rollout_engine)
        rollout_stack.enter_context(tracker.stage("online_train"))
        for step in range(1, args.steps + 1):
            batch_pairs = [pool[(pool_idx + j) % len(pool)] for j in range(args.prompts_per_step)]
            pool_idx += args.prompts_per_step
            prompts = [p for p, _ in batch_pairs]
            golds = [g for _, g in batch_pairs]

            G = args.group_size if args.method in ("grpo", "compile_relex") else 2
            if vllm_rollout_engine is not None and lora_ads is not None:
                rollouts = vllm_rollout_engine.generate_rollouts(
                    prompts,
                    lora_ads,
                    group_size=G,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    stop_strings=active_stops,
                    step_seed=args.seed + step * 1009,
                )
            else:
                if args.grad_checkpointing and hasattr(student, "gradient_checkpointing_disable"):
                    student.gradient_checkpointing_disable()
                # Temporarily merge LoRA into base.weight for pure-Linear decode speed (zero ULP drift on exit!)
                with TemporarilyMergedLoRA(lora_ads):
                    rollouts = sample_rollouts_hf(
                        student,
                        tok,
                        prompts,
                        group_size=G,
                        max_new_tokens=args.max_new_tokens,
                        max_prompt_length=max_prompt_len,
                        temperature=args.temperature,
                        stop_strings=active_stops,
                        gen_batch_size=gen_bs,
                    )
                if args.grad_checkpointing and hasattr(student, "gradient_checkpointing_enable"):
                    student.gradient_checkpointing_enable()
                    if hasattr(student, "enable_input_require_grads"):
                        student.enable_input_require_grads()

            if args.method in ("grpo", "compile_relex"):
                rew_list = []
                if args.domain == "code":
                    flat_scripts = []
                    for pi, test_code in enumerate(golds):
                        for r in rollouts[pi * G : (pi + 1) * G]:
                            code = extract_python_code(r["text"])
                            flat_scripts.append(f"{code}\n\n{test_code}\n")
                    passed = verify_code_scripts_parallel(flat_scripts, timeout_sec=3.0, mem_limit_mb=1024)
                    for pi in range(len(golds)):
                        rew_list.append([1.0 if ok else 0.0 for ok in passed[pi * G : (pi + 1) * G]])
                else:
                    for pi, g in enumerate(golds):
                        grp = rollouts[pi * G : (pi + 1) * G]
                        rew_list.append([1.0 if math_answers_match(extract_boxed(r["text"]), g) else 0.0 for r in grp])
                rewards = torch.tensor(rew_list, dtype=torch.float32)  # (B, G)
                advs = compute_grpo_advantages(rewards, dr_grpo=True).reshape(-1)  # (B*G,)

                # Single-step GRPO: lp_old == lp_cur.detach() identically (saves an entire 32-seq forward pass!)
                # On step 1 with LoRA (lora_B == 0) or kl_coef <= 0, skip ref scoring pass too!
                skip_ref_pass = bool((lora_ads is not None and step == 1) or float(args.kl_coef) <= 0.0)
                if skip_ref_pass:
                    lp_ref_list = None
                elif lora_ads is not None:
                    _set_lora_scale(lora_ads, 0.0)
                    lp_ref_list = score_chosen_logprobs_batched(
                        student, rollouts, shared_vocab=shared_vocab, pad_token_id=tok.pad_token_id, batch_size=score_bs
                    )
                    _set_lora_scale(lora_ads, 1.0)
                else:
                    if args.offload_teachers:
                        ref_model.to("cuda")
                    lp_ref_list = score_chosen_logprobs_batched(
                        ref_model, rollouts, shared_vocab=shared_vocab, pad_token_id=tok.pad_token_id, batch_size=score_bs
                    )
                    if args.offload_teachers:
                        ref_model.to("cpu")
                        torch.cuda.empty_cache()

                student.train()
                _set_use_cache(student, False)
                opt.zero_grad(set_to_none=True)

                # When kl_coef == 0 (pure Dr. GRPO), sequences with adv == 0 have identically zero gradient!
                active_idxs = (
                    [i for i in range(len(rollouts)) if abs(float(advs[i].item())) > 1e-6]
                    if float(args.kl_coef) <= 0.0
                    else list(range(len(rollouts)))
                )
                order = sorted(active_idxs, key=lambda i: int(rollouts[i]["ids"].shape[0]))
                total_resp_toks = sum(int(rollouts[i]["g_len"]) for i in range(len(rollouts)))
                step_loss = 0.0
                step_kl = 0.0

                for mst in range(0, len(order), args.train_micro_batch_size):
                    sub_idxs = order[mst : mst + args.train_micro_batch_size]
                    max_l = max(int(rollouts[i]["ids"].shape[0]) for i in sub_idxs)
                    inp_cpu = torch.full((len(sub_idxs), max_l), tok.pad_token_id, dtype=torch.long)
                    msk_cpu = torch.zeros((len(sub_idxs), max_l), dtype=torch.long)
                    for bi, i in enumerate(sub_idxs):
                        L = int(rollouts[i]["ids"].shape[0])
                        inp_cpu[bi, :L] = rollouts[i]["ids"]
                        msk_cpu[bi, :L] = 1
                    inp = inp_cpu.to("cuda", non_blocking=True)
                    msk = msk_cpu.to("cuda", non_blocking=True)

                    b_idx, p_idx, g_lens = _build_response_gather_indices(rollouts, sub_idxs, "cuda")
                    flat_tgt = torch.cat(
                        [
                            rollouts[i]["ids"][rollouts[i]["p_len"] : rollouts[i]["p_len"] + rollouts[i]["g_len"]]
                            for i in sub_idxs
                        ],
                        dim=0,
                    ).to("cuda", non_blocking=True)
                    # Exact chunked lm_head backward: 20-40x less logit VRAM!
                    lp_cur_flat = forward_selected_chosen_logprobs(
                        student, inp, msk, b_idx, p_idx, flat_tgt, shared_vocab=shared_vocab, chunk_size=256
                    )
                    lp_old_flat = lp_cur_flat.detach()
                    lp_ref_flat = (
                        lp_cur_flat.detach()
                        if lp_ref_list is None
                        else torch.cat([lp_ref_list[i] for i in sub_idxs], dim=0).to("cuda", non_blocking=True)
                    )
                    adv_flat = torch.cat(
                        [torch.full((gl,), float(advs[i].item())) for i, gl in zip(sub_idxs, g_lens)], dim=0
                    ).to("cuda", non_blocking=True)

                    mb_toks = int(lp_cur_flat.numel())
                    w_mb = mb_toks / max(1, total_resp_toks)
                    rmask = torch.ones_like(lp_cur_flat)
                    loss_mb, m_mb = compute_grpo_loss(
                        lp_cur_flat.unsqueeze(0),
                        lp_old_flat.unsqueeze(0),
                        lp_ref_flat.unsqueeze(0),
                        adv_flat.unsqueeze(0),
                        rmask.unsqueeze(0),
                        kl_coef=args.kl_coef,
                    )
                    scaled = loss_mb * w_mb
                    scaled.backward()
                    step_loss += float(scaled.item())
                    step_kl += float(m_mb["kl_mean"]) * w_mb

                if order:
                    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                    opt.step()
                if scheduler is not None:
                    scheduler.step()
                step_logs.append(
                    {
                        "step": step,
                        "mean_reward": round(float(rewards.mean().item()), 4),
                        "loss": round(step_loss, 5),
                        "kl_ref": round(step_kl, 5),
                        "elapsed_sec": round(time.perf_counter() - t_train_start, 2),
                    }
                )
            else:
                # Online Direct-OPD or S2D-OPD with batched scoring & unique-vocab lm_head!
                if lora_ads is not None:
                    _set_lora_scale(lora_ads, 0.0)
                    lp_m2_list, tidx_list = score_topk_logprobs_batched(
                        student, rollouts, shared_vocab=shared_vocab, top_k=32,
                        pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id, batch_size=score_bs,
                    )
                    _set_lora_scale(lora_ads, 1.0)
                else:
                    if args.offload_teachers:
                        ref_model.to("cuda")
                    lp_m2_list, tidx_list = score_topk_logprobs_batched(
                        ref_model, rollouts, shared_vocab=shared_vocab, top_k=32,
                        pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id, batch_size=score_bs,
                    )
                    if args.offload_teachers:
                        ref_model.to("cpu")
                        torch.cuda.empty_cache()

                if need_student_offload:
                    student.to("cpu")
                    _move_optimizer_state(opt, "cpu")
                    torch.cuda.empty_cache()

                if stream_teachers_from_disk:
                    _tb = load_text_causal_lm(
                        args.m1_base, revision=args.m1_revision, device="cuda", dtype=torch.bfloat16, attn_implementation="auto"
                    )
                    lp_m1b_list, _ = score_topk_logprobs_batched(
                        _tb, rollouts, shared_vocab=shared_vocab, top_k=32,
                        pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id, top_idx_list=tidx_list,
                        batch_size=score_bs,
                    )
                    del _tb
                    gc.collect()
                    torch.cuda.empty_cache()

                    _tr = load_text_causal_lm(
                        args.m1_rl,
                        revision=args.m1_revision if args.m1_rl_adapter is not None else None,
                        device="cuda",
                        dtype=torch.bfloat16,
                        attn_implementation="auto",
                    )
                    if args.m1_rl_adapter is not None:
                        merge_rank_adapters_into_model(_tr, [AdapterSpec(path=str(args.m1_rl_adapter), scale=1.0)])
                    lp_m1r_list, _ = score_topk_logprobs_batched(
                        _tr, rollouts, shared_vocab=shared_vocab, top_k=32,
                        pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id, top_idx_list=tidx_list,
                        batch_size=score_bs,
                    )
                    del _tr
                    gc.collect()
                    torch.cuda.empty_cache()
                else:
                    if m1_base_offload is not None:
                        with m1_base_offload:
                            lp_m1b_list, _ = score_topk_logprobs_batched(
                                m1_base_mdl, rollouts, shared_vocab=shared_vocab, top_k=32,
                                pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id, top_idx_list=tidx_list,
                                batch_size=score_bs,
                            )
                    else:
                        lp_m1b_list, _ = score_topk_logprobs_batched(
                            m1_base_mdl, rollouts, shared_vocab=shared_vocab, top_k=32,
                            pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id, top_idx_list=tidx_list,
                            batch_size=score_bs,
                        )

                    if m1_rl_offload is not None:
                        with m1_rl_offload:
                            lp_m1r_list, _ = score_topk_logprobs_batched(
                                m1_rl_mdl, rollouts, shared_vocab=shared_vocab, top_k=32,
                                pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id, top_idx_list=tidx_list,
                                batch_size=score_bs,
                            )
                    else:
                        lp_m1r_list, _ = score_topk_logprobs_batched(
                            m1_rl_mdl, rollouts, shared_vocab=shared_vocab, top_k=32,
                            pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id, top_idx_list=tidx_list,
                            batch_size=score_bs,
                        )

                if need_student_offload:
                    student.to("cuda")
                    _move_optimizer_state(opt, "cuda")

                student.train()
                _set_use_cache(student, False)
                opt.zero_grad(set_to_none=True)

                order = sorted(range(len(rollouts)), key=lambda i: int(rollouts[i]["ids"].shape[0]))
                total_resp_toks = sum(int(r["g_len"]) for r in rollouts)
                step_loss = 0.0
                step_base_kl = 0.0

                for mst in range(0, len(order), args.train_micro_batch_size):
                    sub_idxs = order[mst : mst + args.train_micro_batch_size]
                    max_l = max(int(rollouts[i]["ids"].shape[0]) for i in sub_idxs)
                    inp = torch.full((len(sub_idxs), max_l), tok.pad_token_id, dtype=torch.long, device="cuda")
                    msk = torch.zeros((len(sub_idxs), max_l), dtype=torch.long, device="cuda")
                    for bi, i in enumerate(sub_idxs):
                        L = int(rollouts[i]["ids"].shape[0])
                        inp[bi, :L] = rollouts[i]["ids"].to("cuda", non_blocking=True)
                        msk[bi, :L] = 1

                    b_idx, p_idx, _ = _build_response_gather_indices(rollouts, sub_idxs, "cuda")
                    flat_tidx = torch.cat([tidx_list[i].long() for i in sub_idxs], dim=0).to("cuda", non_blocking=True)
                    lg_k = _forward_selected_topk_logits(student, inp, msk, b_idx, p_idx, flat_tidx, shared_vocab).float()
                    lp_m2_f = torch.cat([lp_m2_list[i] for i in sub_idxs], dim=0).to("cuda", non_blocking=True)
                    lp_1b_f = torch.cat([lp_m1b_list[i] for i in sub_idxs], dim=0).to("cuda", non_blocking=True)
                    lp_1r_f = torch.cat([lp_m1r_list[i] for i in sub_idxs], dim=0).to("cuda", non_blocking=True)
                    rmask = torch.ones(int(lg_k.shape[0]), device="cuda")

                    w_mb = int(lg_k.shape[0]) / max(1, total_resp_toks)
                    if args.method == "direct_opd":
                        loss_mb, m_mb = compute_direct_opd_loss(
                            lg_k,
                            lp_m2_f,
                            lp_1b_f,
                            lp_1r_f,
                            rmask,
                            shift_clip=args.shift_clip,
                            shift_scale=args.shift_scale,
                            kl_coef=args.kl_coef,
                            kl_direction=args.kl_direction,
                        )
                    else:
                        loss_mb, m_mb = compute_s2d_opd_loss(
                            lg_k,
                            lp_m2_f,
                            lp_1b_f,
                            lp_1r_f,
                            rmask,
                            keep_frac=args.s2d_keep_frac,
                            shift_clip=args.shift_clip,
                            shift_scale=args.shift_scale,
                            kl_coef=args.kl_coef,
                            kl_direction=args.kl_direction,
                        )
                    scaled = loss_mb * w_mb
                    scaled.backward()
                    step_loss += float(scaled.item())
                    step_base_kl += float(m_mb["base_kl"]) * w_mb

                if order:
                    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                    opt.step()
                if scheduler is not None:
                    scheduler.step()
                step_logs.append(
                    {
                        "step": step,
                        "loss": round(step_loss, 5),
                        "base_kl": round(step_base_kl, 5),
                        "elapsed_sec": round(time.perf_counter() - t_train_start, 2),
                    }
                )

            if step in args.relex_steps and args.method in ("grpo", "compile_relex"):
                if args.lora_rank > 0:
                    relex_snaps.append((step, _snapshot_lora_dict(lora_ads)))
                else:
                    snap = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
                    relex_snaps.append((step, snap))

            if step in args.curve_steps and step < args.steps:
                c_dir = ckpt_root / f"step_{step}"
                c_dir.mkdir(parents=True, exist_ok=True)
                elapsed = round(time.perf_counter() - t_train_start, 2)
                if args.lora_rank > 0:
                    ad_file = c_dir / "lora_adapter.pt"
                    save_rank_adapters(lora_ads, ad_file)
                    curve_ckpts[step] = {
                        "path": str(ad_file),
                        "is_lora": True,
                        "train_sec": elapsed,
                        "total_gpu_sec": round(args.prior_compile_sec + elapsed, 2),
                    }
                else:
                    student.save_pretrained(c_dir, safe_serialization=True)
                    tok.save_pretrained(c_dir)
                    curve_ckpts[step] = {
                        "path": str(c_dir),
                        "is_lora": False,
                        "train_sec": elapsed,
                        "total_gpu_sec": round(args.prior_compile_sec + elapsed, 2),
                    }

            print(f"[{args.method} step {step}/{args.steps}] {step_logs[-1]}", flush=True)

    # Exact linear weight-space CPU RELEX extrapolation (zero quadratic B@A distortion for LoRA!)
    relex_dir = None
    relex_stats = None
    relex_sd = None
    if len(relex_snaps) >= 2 and args.method in ("grpo", "compile_relex"):
        with tracker.stage("relex_cpu"):
            if args.lora_rank > 0:
                relex_sd, relex_stats = extrapolate_relex_lora_into_base_sd(
                    base_sd_cpu,
                    relex_snaps,
                    target_step=args.relex_target_step,
                    out_dtype=torch.bfloat16,
                )
            else:
                relex_sd, relex_stats = extrapolate_relex_state_dicts(
                    base_sd_cpu,
                    relex_snaps,
                    target_step=args.relex_target_step,
                    out_dtype=torch.bfloat16,
                )

    final_train_sec = round(float(tracker.stage_seconds.get("online_train", time.perf_counter() - t_train_start)), 2)
    final_dir = ckpt_root / "final"
    final_lora_pt: Path | None = None
    if args.lora_rank > 0:
        final_lora_pt = ckpt_root / "final_lora.pt"
        save_rank_adapters(lora_ads, final_lora_pt)
        merge_and_unwrap_rank_adapters(student)
        student.save_pretrained(final_dir, safe_serialization=True)
        tok.save_pretrained(final_dir)
        if relex_sd is not None:
            student.load_state_dict(relex_sd)
            relex_dir = ckpt_root / f"relex_t{args.relex_target_step}"
            student.save_pretrained(relex_dir, safe_serialization=True)
            tok.save_pretrained(relex_dir)
    else:
        student.save_pretrained(final_dir, safe_serialization=True)
        tok.save_pretrained(final_dir)
        if relex_sd is not None:
            student.load_state_dict(relex_sd)
            relex_dir = ckpt_root / f"relex_t{args.relex_target_step}"
            student.save_pretrained(relex_dir, safe_serialization=True)
            tok.save_pretrained(relex_dir)

    del student, ref_model, m1_base_mdl, m1_rl_mdl, m1_base_offload, m1_rl_offload
    gc.collect()
    torch.cuda.empty_cache()

    report = {
        "meta": vars(args),
        "step_logs": step_logs,
        "relex_stats": relex_stats,
        "curve_ckpts": curve_ckpts,
        "final_train_sec": final_train_sec,
        "final_total_gpu_sec": round(args.prior_compile_sec + final_train_sec, 2),
        "compute": tracker.summary(),
        "final_ckpt": str(final_dir),
        "final_lora_pt": str(final_lora_pt) if final_lora_pt else None,
        "relex_ckpt": str(relex_dir) if relex_dir else None,
        "curve_evals": {},
    }
    tracker.append_ledger()
    atomic_write_json(out_file, report)

    if not args.skip_eval:
        base_rec_len = recommend_max_model_len(args.suites, model_id=args.m2_base)
        if args.eval_max_new_tokens is not None:
            base_rec_len = max(base_rec_len, int(args.eval_max_new_tokens) + 1024)
        eval_max_len = args.max_model_len or (
            max(3072, base_rec_len) if args.prompt_mode == "math_4shot" else (base_rec_len if args.eval_max_new_tokens else None)
        )
        if args.lora_rank > 0 and args.eval_curve and curve_ckpts:
            # Evaluate all LoRA curve checkpoints + final in ONE persistent multi-LoRA vLLM session!
            eval_base = str(lora_eval_base_dir) if lora_eval_base_dir is not None else args.m2_base
            eval_rev = None if lora_eval_base_dir is not None else args.m2_revision
            variants: list[tuple[str, list[AdapterSpec]]] = []
            for st_num in sorted(curve_ckpts.keys()):
                variants.append((f"step_{st_num}", [AdapterSpec(path=curve_ckpts[st_num]["path"], scale=1.0)]))
            if final_lora_pt is not None:
                variants.append(("final", [AdapterSpec(path=str(final_lora_pt), scale=1.0)]))

            def _on_done(vname: str, v_bench: dict) -> None:
                if vname == "final":
                    report["final_eval"] = v_bench
                else:
                    report["curve_evals"][vname] = v_bench
                atomic_write_json(out_file, report)

            evaluate_variants_single_vllm_session(
                base_model=eval_base,
                revision=eval_rev,
                variants=variants,
                suites=args.suites,
                prompt_mode=args.prompt_mode,
                seed=args.seed,
                max_model_len=eval_max_len,
                max_new_tokens_override=args.eval_max_new_tokens,
                max_lora_rank=max(32, args.lora_rank),
                gpu_memory_utilization=args.gpu_mem_util,
                on_variant_done=_on_done,
            )
        else:
            if args.eval_curve and curve_ckpts:
                for st_num in sorted(curve_ckpts.keys()):
                    c_ev = run_evaluation_job(
                        model=curve_ckpts[st_num]["path"],
                        suites=args.suites,
                        output_path=str(out_file.with_name(f"{out_file.stem}_step{st_num}_eval.json")),
                        prompt_mode=args.prompt_mode,
                        seed=args.seed,
                        max_model_len=eval_max_len,
                        max_new_tokens_override=args.eval_max_new_tokens,
                        gpu_memory_utilization=args.gpu_mem_util,
                    )
                    report["curve_evals"][f"step_{st_num}"] = c_ev["benchmarks"]
                    atomic_write_json(out_file, report)
            final_eval = run_evaluation_job(
                model=str(final_dir),
                suites=args.suites,
                output_path=str(out_file.with_name(f"{out_file.stem}_final_eval.json")),
                prompt_mode=args.prompt_mode,
                seed=args.seed,
                max_model_len=eval_max_len,
                max_new_tokens_override=args.eval_max_new_tokens,
                gpu_memory_utilization=args.gpu_mem_util,
            )
            report["final_eval"] = final_eval["benchmarks"]
            atomic_write_json(out_file, report)

        if relex_dir is not None:
            relex_eval = run_evaluation_job(
                model=str(relex_dir),
                suites=args.suites,
                output_path=str(out_file.with_name(f"{out_file.stem}_relex_eval.json")),
                prompt_mode=args.prompt_mode,
                seed=args.seed,
                max_model_len=eval_max_len,
                max_new_tokens_override=args.eval_max_new_tokens,
                gpu_memory_utilization=args.gpu_mem_util,
            )
            report["relex_eval"] = relex_eval["benchmarks"]
            atomic_write_json(out_file, report)


if __name__ == "__main__":
    main()
