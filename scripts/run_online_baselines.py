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
import os
import random
import re
import shutil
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
    unwrap_rank_adapters_no_merge,
)
from src.eval_harness.accounting import ComputeTracker
from src.eval_harness.benchmarks import format_math_prompt, format_mbpp_prompt
from src.eval_harness.gpu_profile import (
    can_colocate_vllm_rollouts,
    can_colocate_vllm_rollouts_with_sleep,
    get_gpu_profile,
    is_14b_plus_model,
    is_hybrid_or_vlm_model,
    is_mid_7b_9b_model,
    recommend_vllm_limits,
)
from src.eval_harness.model_loader import (
    AdapterSpec,
    LazyMergedDir,
    PreMergedDir,
    _choose_fast_merge_dir,
    _estimate_model_merge_bytes,
    _try_fast_safetensors_merge,
    merge_rank_adapters_into_model,
)
from src.eval_harness.runner import (
    atomic_update_json,
    atomic_write_json,
    evaluate_variants_single_vllm_session,
    recommend_max_model_len,
    run_evaluation_job,
    slice_variant_shard,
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
from src.online.relex import (
    extrapolate_relex_lora_inplace,
    extrapolate_relex_lora_into_base_sd,
    extrapolate_relex_lora_to_safetensors_dir,
    extrapolate_relex_state_dicts,
)
from src.online.vllm_rollout import (
    BatchStopStringsCriteria,
    ColocatedVLLMRolloutEngine,
    _normalize_eos_ids,
)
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
    """Load leak-free MBPP train+validation (prompt, unit_test_code) pairs deduped by task_id, entry_point, and text."""
    from datasets import load_dataset

    test_texts: set[str] = set()
    test_entry_points: set[str] = set()
    test_mbpp_ids: set[int] = set()
    for repo in ("evalplus/mbppplus", "evalplus/humanevalplus"):
        try:
            for r in load_dataset(repo, split="test"):
                test_texts.add(re.sub(r"\s+", " ", str(r.get("prompt", "")).strip().lower()))
                ep = str(r.get("entry_point", "")).strip().lower()
                if ep:
                    test_entry_points.add(ep)
                if repo == "evalplus/mbppplus":
                    m_tid = re.search(r"\d+", str(r.get("task_id", "")))
                    if m_tid:
                        test_mbpp_ids.add(int(m_tid.group(0)))
        except Exception:
            pass

    pool: list[tuple[str, str]] = []
    for sp in ("train", "validation"):
        ds = load_dataset("google-research-datasets/mbpp", "full", split=sp)
        for row in ds:
            m_row_tid = re.search(r"\d+", str(row.get("task_id", "")))
            if m_row_tid and int(m_row_tid.group(0)) in test_mbpp_ids:
                continue
            txt = str(row.get("text", "")).strip()
            norm = re.sub(r"\s+", " ", txt.lower())
            code_ref = str(row.get("code", "") or "")
            m_def = re.search(r"def\s+([a-zA-Z_]\w*)\s*\(", code_ref)
            tlist = [str(t) for t in (row.get("test_list") or []) if str(t).strip()]
            if (
                not txt
                or norm in test_texts
                or not tlist
                or (m_def is not None and m_def.group(1).lower() in test_entry_points)
            ):
                continue
            setup = str(row.get("test_setup_code", "") or "").strip()
            test_code = (setup + "\n" + "\n".join(tlist)) if setup else "\n".join(tlist)
            pool.append((format_mbpp_prompt(txt, tlist[0], prompt_mode=prompt_mode, tokenizer=tokenizer), test_code))

    rng = random.Random(seed)
    rng.shuffle(pool)
    return pool


class PinnedReadOnlyOffload:
    """Zero-copy-back GPU loader for frozen read-only models (12x faster PCIe offload).

    Pins tensors one-by-one in host RAM (freeing unpinned copies immediately so peak RAM overhead
    is <=150 MB instead of 1.5x model size!). On `__enter__`, streams weights one-way CPU->GPU
    (`non_blocking=True`). On `__exit__`, re-binds parameters back to permanent pinned CPU tensors.
    """

    def __init__(self, model: torch.nn.Module, device: str = "cuda", *, frozen_only: bool = False):
        self.model = model
        self.device = device
        self.frozen_only = bool(frozen_only)
        self._cpu_params: dict[str, torch.Tensor] = {}
        self._cpu_buffers: dict[str, torch.Tensor] = {}
        can_pin = False
        if torch.cuda.is_available():
            try:
                import psutil

                avail_bytes = int(psutil.virtual_memory().available)
                # Tensor-by-tensor pinning only needs ~4 GB scratch headroom (old tensor freed on rebind)
                can_pin = avail_bytes > 4 * 1024**3
            except Exception:
                can_pin = False
        for name, p in model.named_parameters():
            if self.frozen_only and p.requires_grad:
                continue
            t = p.detach().to("cpu")
            if can_pin and not t.is_pinned():
                try:
                    t = t.pin_memory()
                except RuntimeError:
                    can_pin = False
            p.data = t
            self._cpu_params[name] = t
        for name, b in model.named_buffers():
            t = b.detach().to("cpu")
            if can_pin and not t.is_pinned():
                try:
                    t = t.pin_memory()
                except RuntimeError:
                    can_pin = False
            b.data = t
            self._cpu_buffers[name] = t

    def load_to_gpu(self) -> None:
        with torch.no_grad():
            for name, p in self.model.named_parameters():
                if name in self._cpu_params:
                    p.data = self._cpu_params[name].to(self.device, non_blocking=True)
            for name, b in self.model.named_buffers():
                if name in self._cpu_buffers:
                    b.data = self._cpu_buffers[name].to(self.device, non_blocking=True)

    def offload_to_cpu(self) -> None:
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            torch.cuda.synchronize()
        with torch.no_grad():
            for name, p in self.model.named_parameters():
                if name in self._cpu_params:
                    p.data = self._cpu_params[name]
            for name, b in self.model.named_buffers():
                if name in self._cpu_buffers:
                    b.data = self._cpu_buffers[name]
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            torch.cuda.empty_cache()

    def __enter__(self):
        self.load_to_gpu()
        return self.model

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.offload_to_cpu()
        return False


def _move_optimizer_state(opt: torch.optim.Optimizer, device: str) -> None:
    """Move all non-step tensor states inside an AdamW optimizer to `device`."""
    is_cuda = str(device).startswith("cuda")
    for state in opt.state.values():
        for k, v in state.items():
            # AdamW(capturable=False) requires state["step"] to remain a CPU tensor!
            if k == "step":
                continue
            if torch.is_tensor(v):
                state[k] = v.to(device, non_blocking=is_cuda)


def _set_use_cache(model, flag: bool) -> None:
    from src.compiler.offline_compiler import resolve_text_backbone_and_lm_head

    targets = [model]
    backbone, _ = resolve_text_backbone_and_lm_head(model)
    if backbone is not None and backbone is not model:
        targets.append(backbone)
    for m in targets:
        cfg = getattr(m, "config", None)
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
    eos_ids = _normalize_eos_ids(tok.eos_token_id)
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
            use_cache=True,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )
        if active_stops:
            gen_kwargs["stopping_criteria"] = StoppingCriteriaList(
                [
                    BatchStopStringsCriteria(
                        tok, active_stops, prompt_len=in_len, eos_token_id=tok.eos_token_id, check_every=16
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
            stop_mask = torch.zeros_like(gen, dtype=torch.bool)
            for eid in eos_ids:
                stop_mask = stop_mask | (gen == eid)
            if pad_id is not None and pad_id not in eos_ids:
                stop_mask = stop_mask | (gen == pad_id)
            stop_pos = stop_mask.nonzero(as_tuple=True)[0]
            if len(stop_pos) > 0:
                first_stop = int(stop_pos[0].item())
                g_len = first_stop + 1 if int(gen[first_stop].item()) in eos_ids else first_stop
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
            model, inp, msk, b_idx, p_idx, flat_tgt, shared_vocab=shared_vocab,
            chunk_size=2048 if get_gpu_profile().is_80gb_class else 512,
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
    mask_oov: bool = False,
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

    safe_oov_id = pad_token_id if 0 <= pad_token_id < shared_vocab else 0
    chunk_sz = 2048 if (get_gpu_profile().is_80gb_class and shared_vocab <= 160000) else 512

    for st in range(0, len(order), batch_size):
        idxs = order[st : st + batch_size]
        max_l = max(int(rollouts[i]["ids"].shape[0]) for i in idxs)
        inp_cpu = torch.full((len(idxs), max_l), safe_oov_id, dtype=torch.long)
        msk_cpu = torch.zeros((len(idxs), max_l), dtype=torch.long)
        for bi, i in enumerate(idxs):
            ids = rollouts[i]["ids"].clone()
            L = int(ids.shape[0])
            if mask_oov:
                # Mask student-only tokens (e.g. Qwen3 <think>/</think> >= 151665) in attention on M1 teachers
                oov_mask = ids >= shared_vocab
                if bool(oov_mask.any().item()):
                    ids[oov_mask] = safe_oov_id
                inp_cpu[bi, :L] = ids
                msk_cpu[bi, :L] = (~oov_mask).long()
            else:
                inp_cpu[bi, :L] = ids
                msk_cpu[bi, :L] = 1
        inp = inp_cpu.to(device, non_blocking=True)
        msk = msk_cpu.to(device, non_blocking=True)

        b_idx, p_idx, g_lens = _build_response_gather_indices(rollouts, idxs, device)
        if use_chunked_lm:
            try:
                h_sel = backbone(input_ids=inp, attention_mask=msk, use_cache=False).last_hidden_state[b_idx, p_idx]
            except TypeError:
                h_sel = backbone(input_ids=inp, attention_mask=msk).last_hidden_state[b_idx, p_idx]
            n_resp = int(h_sel.shape[0])
        else:
            lg_resp = _forward_selected_logits(model, inp, msk, b_idx, p_idx, shared_vocab)
            n_resp = int(lg_resp.shape[0])

        if top_idx_list is None:
            lp_chunks, id_chunks = [], []
            for cs in range(0, n_resp, chunk_sz):
                ce = min(n_resp, cs + chunk_sz)
                if use_chunked_lm:
                    ch_raw = (
                        F.linear(h_sel[cs:ce], w_eff, b_eff)
                        if w_eff is not None
                        else lm_head(h_sel[cs:ce])[:, :shared_vocab]
                    )
                else:
                    ch_raw = lg_resp[cs:ce]
                tlg_raw, tid = torch.topk(ch_raw, k=top_k, dim=-1)
                ch = ch_raw.float()
                log_z = torch.logsumexp(ch, dim=-1, keepdim=True)
                lp_chunks.append(tlg_raw.float() - log_z)
                id_chunks.append(tid.to(torch.int32))
            lp_flat = torch.cat(lp_chunks, dim=0).cpu()
            id_flat = torch.cat(id_chunks, dim=0).cpu()
        else:
            flat_tidx = torch.cat([top_idx_list[i].long() for i in idxs], dim=0).to(device, non_blocking=True)
            lp_chunks = []
            for cs in range(0, n_resp, chunk_sz):
                ce = min(n_resp, cs + chunk_sz)
                if use_chunked_lm:
                    ch = (
                        F.linear(h_sel[cs:ce], w_eff, b_eff).float()
                        if w_eff is not None
                        else lm_head(h_sel[cs:ce])[:, :shared_vocab].float()
                    )
                else:
                    ch = lg_resp[cs:ce].float()
                log_z = torch.logsumexp(ch, dim=-1, keepdim=True)
                lp_chunks.append(ch.gather(-1, flat_tidx[cs:ce]) - log_z)
            lp_flat = torch.cat(lp_chunks, dim=0).cpu()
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
    # Cast to bf16 on GPU first (halves PCIe D2H bytes, avoids redundant CPU .clone()!)
    return {
        k: {
            "lora_A": v.lora_A.detach().to(dtype=torch.bfloat16).cpu(),
            "lora_B": v.lora_B.detach().to(dtype=torch.bfloat16).cpu(),
        }
        for k, v in lora_ads.items()
    }


def _run_fused_opd_multirun(args) -> None:
    """Fused multi-method/multi-seed Direct-OPD + S2D-OPD runner (1 student/teacher/vLLM boot for all 6 runs!).

    Bit-for-bit identical per-(method, seed) training to running separate processes (resets LoRA weights,
    optimizer, LR scheduler, prompt pool, and RNG seeds cleanly between each run), then evaluates all
    trained adapters in one pipelined pure-BF16 vLLM session.
    """
    import contextlib
    import json
    from transformers import AutoTokenizer

    methods = list(args.methods) if args.methods else [args.method]
    seeds = [int(s) for s in args.seeds] if args.seeds else [int(args.seed)]
    if any(m not in ("direct_opd", "s2d_opd") for m in methods):
        raise ValueError(f"Fused multi-run mode supports only direct_opd/s2d_opd, got {methods}")
    if not args.m1_base or not args.m1_rl:
        raise ValueError("--m1-base and --m1-rl are required for OPD")
    if args.lora_rank <= 0:
        raise ValueError("Fused multi-run OPD requires --lora-rank > 0")
    if not args.out_dir:
        raise ValueError("--out-dir is required when using --methods or --seeds")

    tag_prefix = args.run_tag or "step15"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def _out_path(meth: str, s: int) -> Path:
        return out_dir / f"{tag_prefix}_{meth}_{args.scale.lower()}_s{s}.json"

    pending: list[tuple[str, int]] = []
    for meth in methods:
        for s in seeds:
            op = _out_path(meth, s)
            if op.exists():
                try:
                    if json.loads(op.read_text(encoding="utf-8")).get("final_eval"):
                        continue
                except Exception:
                    pass
            pending.append((meth, s))
    if not pending:
        print(f"[fused_opd {args.scale}] All {len(methods) * len(seeds)} runs already complete!", flush=True)
        return

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    tok_m2_kw = {"trust_remote_code": True}
    if args.m2_revision is not None:
        tok_m2_kw["revision"] = args.m2_revision
    tok = AutoTokenizer.from_pretrained(args.m2_base, **tok_m2_kw)
    eos_ids_main = _normalize_eos_ids(tok.eos_token_id)
    if tok.pad_token_id is None and eos_ids_main:
        tok.pad_token_id = eos_ids_main[0]
    eos_id_scalar = eos_ids_main[0] if eos_ids_main else tok.pad_token_id
    tok.truncation_side = "left"

    tok_m1_kw = {"trust_remote_code": True}
    if args.m1_revision is not None:
        tok_m1_kw["revision"] = args.m1_revision
    tok_m1 = AutoTokenizer.from_pretrained(args.m1_base, **tok_m1_kw)
    shared_vocab = min(len(tok), len(tok_m1))

    gpu_prof = get_gpu_profile()
    gpu_total_gb = gpu_prof.gpu_total_gb if gpu_prof.has_cuda else 80.0
    is_14b_m2 = is_14b_plus_model(args.m2_base)
    is_mid_m2 = is_mid_7b_9b_model(args.m2_base)
    is_hyb_m2 = is_hybrid_or_vlm_model(args.m2_base)

    eff_grad_ckpt = bool(args.grad_checkpointing)
    eff_micro_bs = int(args.train_micro_batch_size)
    is_copacked = bool(os.environ.get("RLVR_VLLM_GPU_UTIL_CAP", "").strip())
    if gpu_prof.is_80gb_class:
        if not is_14b_m2 and not is_mid_m2 and not is_hyb_m2:
            eff_grad_ckpt = False
            eff_micro_bs = max(eff_micro_bs, 8 if is_copacked else 16)
        elif is_mid_m2 and not is_hyb_m2 and not is_copacked and "olmo" not in args.m2_base.lower():
            eff_grad_ckpt = False
            eff_micro_bs = max(eff_micro_bs, 4)
        else:
            eff_grad_ckpt = True
            eff_micro_bs = max(eff_micro_bs, 8)
    elif gpu_prof.gpu_total_gb < 30.0:
        # 24GB L4 VRAM safety guard: prevents guaranteed step-1 OOM on 4B & long-rollout 1.7B!
        if is_14b_m2 or is_mid_m2 or is_hyb_m2 or any(t in args.m2_base.lower() for t in ("4b", "3b")):
            eff_grad_ckpt = True
            eff_micro_bs = min(max(eff_micro_bs, 4), 4)
        elif "0.6b" in args.m2_base.lower():
            eff_grad_ckpt = False
            eff_micro_bs = max(eff_micro_bs, 8)
        else:
            eff_grad_ckpt = False
            eff_micro_bs = min(eff_micro_bs, 2)
    args.train_micro_batch_size = eff_micro_bs
    lm_chunk_sz = 1024 if (gpu_prof.is_80gb_class and len(tok) <= 160000) else 512

    def _est_model_gb(mid: str | None) -> float:
        if not mid:
            return 0.0
        if is_14b_plus_model(mid):
            return 29.0
        if is_mid_7b_9b_model(mid) or "olmo" in mid.lower():
            return 16.0
        if any(t in mid.lower() for t in ("4b", "3b")):
            return 8.5
        if "0.6b" in mid.lower():
            return 1.5
        return 3.5

    eff_offload_teachers = bool(args.offload_teachers)
    if gpu_prof.is_80gb_class and eff_offload_teachers and not is_copacked:
        can_vllm_off, vllm_util_off = can_colocate_vllm_rollouts(
            args.m2_base, args.lora_rank, has_teachers_in_vram=False, profile=gpu_prof
        )
        vllm_reserve_gb = gpu_total_gb * vllm_util_off if can_vllm_off else 0.0
        est_vram = _est_model_gb(args.m2_base) + 2.0 * _est_model_gb(args.m1_base) + vllm_reserve_gb
        if est_vram + 14.0 < gpu_total_gb:
            eff_offload_teachers = False
            print(f"[fused_opd] Auto-keeping teachers in 80GB VRAM (est={est_vram:.1f}GB < {gpu_total_gb - 14.0:.0f}GB)", flush=True)
    args.offload_teachers = eff_offload_teachers

    student = load_text_causal_lm(
        args.m2_base, revision=args.m2_revision, device="cuda", dtype=torch.bfloat16,
        attn_implementation="auto", drop_vision_tower=False,
    )
    for p in student.parameters():
        p.requires_grad = False
    lora_ads = attach_rank_adapters(student, rank=args.lora_rank)
    trainable = [p for ad in lora_ads.values() for p in (ad.lora_A, ad.lora_B)]

    if eff_grad_ckpt and hasattr(student, "gradient_checkpointing_enable"):
        student.gradient_checkpointing_enable()
        if not getattr(student, "_rlvr_irg", False) and hasattr(student, "enable_input_require_grads"):
            student.enable_input_require_grads()
            student._rlvr_irg = True

    is_14b_tea_flag = bool(is_14b_plus_model(args.m1_base))
    is_mid_tea_flag = bool(is_mid_7b_9b_model(args.m1_base) or "olmo" in args.m1_base.lower())
    teachers_in_vram = bool(not args.offload_teachers)
    auto_vllm_ok, auto_vllm_util, auto_vllm_sleep = can_colocate_vllm_rollouts_with_sleep(
        args.m2_base, args.lora_rank, has_teachers_in_vram=teachers_in_vram, profile=gpu_prof
    )
    want_vllm_rollouts = auto_vllm_ok if args.vllm_rollouts is None else bool(args.vllm_rollouts)
    need_student_offload = bool(
        args.offload_teachers
        and gpu_total_gb < 50.0
        and (_est_model_gb(args.m2_base) + _est_model_gb(args.m1_base) + 6.0 > gpu_total_gb)
    )
    _vllm_live_gb = gpu_total_gb * (auto_vllm_util if auto_vllm_util > 0 else 0.30)
    _need_opd_vllm_sleep = bool(
        args.offload_teachers
        and gpu_total_gb < 50.0
        and (_vllm_live_gb + _est_model_gb(args.m1_base) + (0.0 if need_student_offload else _est_model_gb(args.m2_base)) + 4.5 > gpu_total_gb)
    )
    use_vllm_sleep = bool(want_vllm_rollouts and (auto_vllm_sleep or _need_opd_vllm_sleep))
    score_bs = (
        32
        if (gpu_prof.is_80gb_class and not is_14b_m2 and not is_14b_tea_flag)
        else (
            16
            if (gpu_prof.is_80gb_class or (not is_14b_m2 and not is_14b_tea_flag and not is_mid_m2 and not is_mid_tea_flag))
            else (8 if not is_14b_tea_flag else 4)
        )
    )
    ref_device = "cpu" if args.offload_teachers else "cuda"

    m1_base_mdl, m1_rl_mdl = None, None
    m1_base_offload, m1_rl_offload = None, None
    stream_teachers_from_disk = False
    need_pin_ram = 72.0 if is_14b_tea_flag else (40.0 if is_mid_tea_flag else 16.0)
    can_pin_teachers = (not args.offload_teachers) or (gpu_prof.host_ram_gb >= need_pin_ram)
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

    active_stops = (
        (BASE_CODE_STOPS if args.prompt_mode == "base" else [])
        if args.domain == "code"
        else (BASE_MATH_STOPS if args.prompt_mode in ("base", "math_4shot") else [])
    )
    max_prompt_len = 1536 if args.prompt_mode == "math_4shot" else 1024
    m2_low = args.m2_base.lower()
    gen_bs = (16 if is_14b_m2 else 32) if gpu_prof.is_80gb_class else (8 if (is_14b_m2 or is_hyb_m2 or "olmo" in m2_low) else (16 if is_mid_m2 else 32))

    vllm_rollout_engine: ColocatedVLLMRolloutEngine | None = None
    student_frozen_offload: PinnedReadOnlyOffload | None = None
    if want_vllm_rollouts:
        if use_vllm_sleep:
            student_frozen_offload = PinnedReadOnlyOffload(student, device="cuda", frozen_only=True)
            student_frozen_offload.offload_to_cpu()
        try:
            vllm_rollout_engine = ColocatedVLLMRolloutEngine(
                args.m2_base,
                revision=args.m2_revision,
                max_lora_rank=args.lora_rank,
                max_prompt_len=max_prompt_len,
                max_new_tokens=args.max_new_tokens,
                gpu_memory_utilization=auto_vllm_util if auto_vllm_util > 0 else 0.30,
                seed=seeds[0],
                enable_sleep_mode=use_vllm_sleep,
            )
            if use_vllm_sleep:
                vllm_rollout_engine.sleep(level=1)
                student_frozen_offload.load_to_gpu()
            print(
                f"[fused_opd {args.scale}] Colocated vLLM LoRA rollout engine ACTIVE "
                f"(util={auto_vllm_util or 0.30:.2f}, sleep_mode={use_vllm_sleep})",
                flush=True,
            )
        except Exception as e:
            print(f"[fused_opd {args.scale}] Colocated vLLM fallback to HF generate ({e})", flush=True)
            if vllm_rollout_engine is not None:
                vllm_rollout_engine.close()
            vllm_rollout_engine = None
            if student_frozen_offload is not None:
                student_frozen_offload.load_to_gpu()
                student_frozen_offload = None
                use_vllm_sleep = False

    hf_merge_cache: dict[str, torch.Tensor] = {}
    pool_cache: dict[int, list[tuple[str, str]]] = {}
    reports_by_key: dict[str, tuple[Path, dict]] = {}
    eval_variants: list[tuple[str, list[AdapterSpec], int]] = []

    with contextlib.ExitStack() as rollout_stack:
        if vllm_rollout_engine is not None:
            rollout_stack.enter_context(vllm_rollout_engine)

        for cur_method, cur_seed in pending:
            torch.manual_seed(cur_seed)
            random.seed(cur_seed)
            for ad in lora_ads.values():
                ad.reset_adapter()
                ad.scale = 1.0

            if need_student_offload and student_frozen_offload is None:
                opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0)
            else:
                try:
                    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0, fused=True)
                except (TypeError, RuntimeError):
                    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0)

            scheduler = None
            if args.cosine_lr and args.steps > 1:
                warmup_steps = max(1, int(round(0.10 * args.steps)))

                def _lr_lambda(cur_step: int, ws: int = warmup_steps) -> float:
                    if cur_step < ws:
                        return float(cur_step + 1) / float(ws)
                    prog = float(cur_step - ws) / float(max(1, args.steps - ws))
                    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

                scheduler = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)

            if cur_seed not in pool_cache:
                if args.domain == "code":
                    c_prompts = load_unlabeled_code_calibration_prompts(
                        max(512, args.steps * args.prompts_per_step),
                        seed=cur_seed, prompt_mode=args.prompt_mode, tokenizer=tok,
                    )
                    pool_cache[cur_seed] = [(p, "") for p in c_prompts]
                else:
                    pool_cache[cur_seed] = load_math_train_pool(seed=cur_seed, prompt_mode=args.prompt_mode, tokenizer=tok)
            pool = pool_cache[cur_seed]

            tag_part = f"_{args.run_tag}" if args.run_tag else ""
            ckpt_root = Path(args.ckpt_dir) / f"{args.scale}_{cur_method}{tag_part}_s{cur_seed}"
            ckpt_root.mkdir(parents=True, exist_ok=True)
            tracker = ComputeTracker(run_id=ckpt_root.name, scale=args.scale, method=cur_method, n_gpus=1)
            step_logs: list[dict] = []
            pool_idx = 0
            t_train_start = time.perf_counter()

            with tracker.stage("online_train"):
                for step in range(1, args.steps + 1):
                    batch_pairs = [pool[(pool_idx + j) % len(pool)] for j in range(args.prompts_per_step)]
                    pool_idx += args.prompts_per_step
                    prompts = [p for p, _ in batch_pairs]
                    G = 2
                    if vllm_rollout_engine is not None:
                        if use_vllm_sleep and student_frozen_offload is not None:
                            student_frozen_offload.offload_to_cpu()
                            vllm_rollout_engine.wake_up()
                        try:
                            rollouts = vllm_rollout_engine.generate_rollouts(
                                prompts, lora_ads, group_size=G, max_new_tokens=args.max_new_tokens,
                                temperature=args.temperature, stop_strings=active_stops,
                                step_seed=cur_seed + step * 1009,
                            )
                        finally:
                            if use_vllm_sleep and student_frozen_offload is not None:
                                vllm_rollout_engine.sleep(level=1)
                                student_frozen_offload.load_to_gpu()
                    else:
                        if eff_grad_ckpt and hasattr(student, "gradient_checkpointing_disable"):
                            student.gradient_checkpointing_disable()
                        with TemporarilyMergedLoRA(lora_ads, cached_base_cpu=hf_merge_cache):
                            rollouts = sample_rollouts_hf(
                                student, tok, prompts, group_size=G, max_new_tokens=args.max_new_tokens,
                                max_prompt_length=max_prompt_len, temperature=args.temperature,
                                stop_strings=active_stops, gen_batch_size=gen_bs,
                            )
                        if eff_grad_ckpt and hasattr(student, "gradient_checkpointing_enable"):
                            student.gradient_checkpointing_enable()

                    _set_lora_scale(lora_ads, 0.0)
                    lp_m2_list, tidx_list = score_topk_logprobs_batched(
                        student, rollouts, shared_vocab=shared_vocab, top_k=32,
                        pad_token_id=tok.pad_token_id, eos_token_id=eos_id_scalar,
                        batch_size=score_bs, mask_oov=False,
                    )
                    _set_lora_scale(lora_ads, 1.0)

                    if need_student_offload:
                        if student_frozen_offload is not None:
                            student_frozen_offload.offload_to_cpu()
                        else:
                            student.to("cpu")
                            _move_optimizer_state(opt, "cpu")
                        torch.cuda.empty_cache()

                    if stream_teachers_from_disk:
                        _tb = load_text_causal_lm(
                            args.m1_base, revision=args.m1_revision, device="cuda", dtype=torch.bfloat16, attn_implementation="auto"
                        )
                        lp_m1b_list, _ = score_topk_logprobs_batched(
                            _tb, rollouts, shared_vocab=shared_vocab, top_k=32,
                            pad_token_id=tok.pad_token_id, eos_token_id=eos_id_scalar, top_idx_list=tidx_list,
                            batch_size=score_bs, mask_oov=True,
                        )
                        del _tb
                        gc.collect()
                        torch.cuda.empty_cache()
                        _tr = load_text_causal_lm(
                            args.m1_rl, revision=args.m1_revision if args.m1_rl_adapter is not None else None,
                            device="cuda", dtype=torch.bfloat16, attn_implementation="auto",
                        )
                        if args.m1_rl_adapter is not None:
                            merge_rank_adapters_into_model(_tr, [AdapterSpec(path=str(args.m1_rl_adapter), scale=1.0)])
                        lp_m1r_list, _ = score_topk_logprobs_batched(
                            _tr, rollouts, shared_vocab=shared_vocab, top_k=32,
                            pad_token_id=tok.pad_token_id, eos_token_id=eos_id_scalar, top_idx_list=tidx_list,
                            batch_size=score_bs, mask_oov=True,
                        )
                        del _tr
                        gc.collect()
                        torch.cuda.empty_cache()
                    else:
                        if m1_base_offload is not None:
                            with m1_base_offload:
                                lp_m1b_list, _ = score_topk_logprobs_batched(
                                    m1_base_mdl, rollouts, shared_vocab=shared_vocab, top_k=32,
                                    pad_token_id=tok.pad_token_id, eos_token_id=eos_id_scalar, top_idx_list=tidx_list,
                                    batch_size=score_bs, mask_oov=True,
                                )
                        else:
                            lp_m1b_list, _ = score_topk_logprobs_batched(
                                m1_base_mdl, rollouts, shared_vocab=shared_vocab, top_k=32,
                                pad_token_id=tok.pad_token_id, eos_token_id=eos_id_scalar, top_idx_list=tidx_list,
                                batch_size=score_bs, mask_oov=True,
                            )
                        if m1_rl_offload is not None:
                            with m1_rl_offload:
                                lp_m1r_list, _ = score_topk_logprobs_batched(
                                    m1_rl_mdl, rollouts, shared_vocab=shared_vocab, top_k=32,
                                    pad_token_id=tok.pad_token_id, eos_token_id=eos_id_scalar, top_idx_list=tidx_list,
                                    batch_size=score_bs, mask_oov=True,
                                )
                        else:
                            lp_m1r_list, _ = score_topk_logprobs_batched(
                                m1_rl_mdl, rollouts, shared_vocab=shared_vocab, top_k=32,
                                pad_token_id=tok.pad_token_id, eos_token_id=eos_id_scalar, top_idx_list=tidx_list,
                                batch_size=score_bs, mask_oov=True,
                            )

                    if need_student_offload:
                        if student_frozen_offload is not None:
                            student_frozen_offload.load_to_gpu()
                        else:
                            student.to("cuda")
                            _move_optimizer_state(opt, "cuda")

                    student.train()
                    _set_use_cache(student, False)
                    opt.zero_grad(set_to_none=True)

                    order = sorted(range(len(rollouts)), key=lambda i: int(rollouts[i]["ids"].shape[0]))
                    total_resp_toks = sum(int(r["g_len"]) for r in rollouts)
                    step_loss = 0.0
                    step_base_kl = 0.0

                    for mst in range(0, len(order), eff_micro_bs):
                        sub_idxs = order[mst : mst + eff_micro_bs]
                        max_l = max(int(rollouts[i]["ids"].shape[0]) for i in sub_idxs)
                        inp_cpu = torch.full((len(sub_idxs), max_l), tok.pad_token_id, dtype=torch.long)
                        msk_cpu = torch.zeros((len(sub_idxs), max_l), dtype=torch.long)
                        for bi, i in enumerate(sub_idxs):
                            L = int(rollouts[i]["ids"].shape[0])
                            inp_cpu[bi, :L] = rollouts[i]["ids"]
                            msk_cpu[bi, :L] = 1
                        inp = inp_cpu.to("cuda", non_blocking=True)
                        msk = msk_cpu.to("cuda", non_blocking=True)

                        b_idx, p_idx, _ = _build_response_gather_indices(rollouts, sub_idxs, "cuda")
                        flat_tidx = torch.cat([tidx_list[i].long() for i in sub_idxs], dim=0).to("cuda", non_blocking=True)
                        lg_k = _forward_selected_topk_logits(student, inp, msk, b_idx, p_idx, flat_tidx, shared_vocab).float()
                        lp_m2_f = torch.cat([lp_m2_list[i] for i in sub_idxs], dim=0).to("cuda", non_blocking=True)
                        lp_1b_f = torch.cat([lp_m1b_list[i] for i in sub_idxs], dim=0).to("cuda", non_blocking=True)
                        lp_1r_f = torch.cat([lp_m1r_list[i] for i in sub_idxs], dim=0).to("cuda", non_blocking=True)
                        rmask = torch.ones(int(lg_k.shape[0]), device="cuda")

                        w_mb = int(lg_k.shape[0]) / max(1, total_resp_toks)
                        if cur_method == "direct_opd":
                            loss_mb, m_mb = compute_direct_opd_loss(
                                lg_k, lp_m2_f, lp_1b_f, lp_1r_f, rmask,
                                shift_clip=args.shift_clip, shift_scale=args.shift_scale,
                                kl_coef=args.kl_coef, kl_direction=args.kl_direction,
                            )
                        else:
                            loss_mb, m_mb = compute_s2d_opd_loss(
                                lg_k, lp_m2_f, lp_1b_f, lp_1r_f, rmask,
                                keep_frac=args.s2d_keep_frac, shift_clip=args.shift_clip,
                                shift_scale=args.shift_scale, kl_coef=args.kl_coef,
                                kl_direction=args.kl_direction,
                            )
                        scaled = loss_mb * w_mb
                        scaled.backward()
                        step_loss += float(scaled.item())
                        step_base_kl += float(m_mb["base_kl"]) * w_mb
                        del inp, msk, b_idx, p_idx, flat_tidx, lg_k, lp_m2_f, lp_1b_f, lp_1r_f, rmask, loss_mb, scaled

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
                    print(f"[{cur_method} s{cur_seed} step {step}/{args.steps}] {step_logs[-1]}", flush=True)

            final_train_sec = round(float(tracker.stage_seconds.get("online_train", time.perf_counter() - t_train_start)), 2)
            final_lora_pt = ckpt_root / "final_lora.pt"
            save_rank_adapters(lora_ads, final_lora_pt, dtype=torch.bfloat16)
            meta_copy = dict(vars(args))
            meta_copy["method"] = cur_method
            meta_copy["seed"] = cur_seed
            out_file = _out_path(cur_method, cur_seed)
            meta_copy["output"] = str(out_file)
            report = {
                "meta": meta_copy,
                "step_logs": step_logs,
                "relex_stats": None,
                "curve_ckpts": {},
                "final_train_sec": final_train_sec,
                "final_total_gpu_sec": final_train_sec,
                "compute": tracker.summary(),
                "final_ckpt": None,
                "final_lora_pt": str(final_lora_pt),
                "relex_ckpt": None,
                "curve_evals": {},
            }
            tracker.append_ledger()
            atomic_write_json(out_file, report)
            vkey = f"{cur_method}_s{cur_seed}"
            reports_by_key[vkey] = (out_file, report)
            eval_variants.append((vkey, [AdapterSpec(path=str(final_lora_pt), scale=1.0)], cur_seed))
            del opt, scheduler

    hf_merge_cache.clear()
    del student, lora_ads, trainable, student_frozen_offload, m1_base_mdl, m1_rl_mdl, m1_base_offload, m1_rl_offload, vllm_rollout_engine
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        if hasattr(torch.cuda, "ipc_collect"):
            torch.cuda.ipc_collect()
        _free_b, _tot_b = torch.cuda.mem_get_info()
        print(f"[fused_opd {args.scale}] Pre-eval free VRAM: {_free_b / 1024**3:.2f} / {_tot_b / 1024**3:.2f} GiB", flush=True)

    if not args.skip_eval and eval_variants:
        base_rec_len = recommend_max_model_len(args.suites, args.eval_max_new_tokens, model_id=args.m2_base)
        eval_max_len = args.max_model_len or (
            max(3072, base_rec_len) if args.prompt_mode == "math_4shot" else base_rec_len
        )
        rec_seqs, rec_batched = recommend_vllm_limits(args.m2_base, eval_max_len, enable_lora=False)

        def _on_done(vname: str, v_bench: dict) -> None:
            op, rep = reports_by_key[vname]
            rep["final_eval"] = v_bench
            atomic_write_json(op, rep)

        evaluate_variants_single_vllm_session(
            base_model=args.m2_base,
            revision=args.m2_revision,
            variants=eval_variants,
            suites=args.suites,
            prompt_mode=args.prompt_mode,
            seed=seeds[0],
            max_model_len=eval_max_len,
            max_num_seqs=rec_seqs,
            max_num_batched_tokens=rec_batched,
            max_new_tokens_override=args.eval_max_new_tokens,
            max_lora_rank=max(32, args.lora_rank),
            max_loras=max(1, min(8, len(eval_variants))),
            gpu_memory_utilization=args.gpu_mem_util,
            on_variant_done=_on_done,
            release_gpu_when_generated=True,
        )


def _run_fused_grpo_multirun(args) -> None:
    """Fused multi-seed GRPO + RELEX runner (1 student load + 1 colocated vLLM rollout boot across all seeds!).

    Bit-for-bit identical per-seed training to separate processes (resets LoRA weights, AdamW, LR scheduler,
    prompt pool, and RNG seeds cleanly between each seed). Saves per-seed RELEX LoRA snapshots to a temp
    file on disk (0 GB RAM accumulation across seeds), evaluates all seeds' curve+final LoRAs in one
    pipelined pure-BF16 vLLM session, then evaluates each seed's exact RELEX checkpoint via fast
    safetensors patching in /dev/shm.
    """
    import contextlib
    from transformers import AutoTokenizer

    seeds = [int(s) for s in args.seeds]
    if args.lora_rank <= 0:
        raise ValueError("Fused multi-seed GRPO requires --lora-rank > 0")
    if not args.out_dir:
        raise ValueError("--out-dir is required for fused multi-seed GRPO")

    tag_prefix = args.run_tag or "step15"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    need_relex = len(args.relex_steps) >= 2

    def _out_path(s: int) -> Path:
        return out_dir / f"{tag_prefix}_grpo_{args.scale.lower()}_s{s}.json"

    pending_seeds: list[int] = []
    for s in seeds:
        op = _out_path(s)
        if op.exists():
            try:
                d = json.loads(op.read_text(encoding="utf-8"))
                if d.get("final_eval") and (not need_relex or d.get("relex_eval")):
                    continue
            except Exception:
                pass
        pending_seeds.append(s)
    if not pending_seeds:
        print(f"[fused_grpo {args.scale}] All {len(seeds)} seeds already complete!", flush=True)
        return

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    tok_m2_kw = {"trust_remote_code": True}
    if args.m2_revision is not None:
        tok_m2_kw["revision"] = args.m2_revision
    tok = AutoTokenizer.from_pretrained(args.m2_base, **tok_m2_kw)
    eos_ids_main = _normalize_eos_ids(tok.eos_token_id)
    if tok.pad_token_id is None and eos_ids_main:
        tok.pad_token_id = eos_ids_main[0]
    tok.truncation_side = "left"

    gpu_prof = get_gpu_profile()
    is_14b_m2 = is_14b_plus_model(args.m2_base)
    is_mid_m2 = is_mid_7b_9b_model(args.m2_base)
    is_hyb_m2 = is_hybrid_or_vlm_model(args.m2_base)

    eff_grad_ckpt = bool(args.grad_checkpointing)
    eff_micro_bs = int(args.train_micro_batch_size)
    is_copacked = bool(os.environ.get("RLVR_VLLM_GPU_UTIL_CAP", "").strip())
    if gpu_prof.is_80gb_class:
        if not is_14b_m2 and not is_mid_m2 and not is_hyb_m2:
            eff_grad_ckpt = False
            eff_micro_bs = max(eff_micro_bs, 8 if is_copacked else 16)
        elif is_mid_m2 and not is_hyb_m2 and not is_copacked and "olmo" not in args.m2_base.lower():
            eff_grad_ckpt = False
            eff_micro_bs = max(eff_micro_bs, 4)
        else:
            eff_grad_ckpt = True
            eff_micro_bs = max(eff_micro_bs, 16 if is_14b_m2 else 8)
    elif gpu_prof.gpu_total_gb < 30.0:
        # 24GB L4 VRAM safety guard: prevents guaranteed step-1 OOM on 4B & long-rollout 1.7B!
        if is_14b_m2 or is_mid_m2 or is_hyb_m2 or any(t in args.m2_base.lower() for t in ("4b", "3b")):
            eff_grad_ckpt = True
            eff_micro_bs = min(max(eff_micro_bs, 4), 4)
        elif "0.6b" in args.m2_base.lower():
            eff_grad_ckpt = False
            eff_micro_bs = max(eff_micro_bs, 8)
        else:
            eff_grad_ckpt = False
            eff_micro_bs = min(eff_micro_bs, 2)
    args.train_micro_batch_size = eff_micro_bs
    lm_chunk_sz = 1024 if (gpu_prof.is_80gb_class and len(tok) <= 160000) else 512
    score_bs = 32 if (gpu_prof.is_80gb_class and not is_14b_m2) else (16 if (gpu_prof.is_80gb_class or (not is_14b_m2 and not is_mid_m2)) else 4)

    # Pre-scan pending seeds so pure-eval resumes skip loading student + vLLM rollout engine (0 MiB parent VRAM!)
    need_any_train = False
    for cur_seed in pending_seeds:
        ckpt_root = Path(args.ckpt_dir) / f"{args.scale}_grpo_{tag_prefix}_s{cur_seed}"
        out_file = _out_path(cur_seed)
        final_lora_pt = ckpt_root / "final_lora.pt"
        snap_file = ckpt_root / "_relex_snaps.pt"
        existing_rep = None
        if out_file.exists() and final_lora_pt.exists():
            try:
                cand_rep = json.loads(out_file.read_text(encoding="utf-8"))
                if len(cand_rep.get("step_logs", [])) >= args.steps:
                    existing_rep = cand_rep
            except Exception:
                existing_rep = None
        if existing_rep is None:
            need_any_train = True
            break
        if need_relex and not existing_rep.get("relex_eval") and not snap_file.exists():
            need_any_train = True
            break

    student = None
    lora_ads = None
    trainable = None
    vllm_rollout_engine: ColocatedVLLMRolloutEngine | None = None
    student_frozen_offload: PinnedReadOnlyOffload | None = None
    use_vllm_sleep = False
    max_prompt_len = 1536 if args.prompt_mode == "math_4shot" else 1024
    m2_low = args.m2_base.lower()
    if gpu_prof.is_80gb_class:
        gen_bs = 16 if is_14b_m2 else 32
    elif is_14b_m2 or is_hyb_m2 or "olmo" in m2_low or args.prompt_mode == "math_4shot":
        gen_bs = 8
    elif is_mid_m2:
        gen_bs = 16
    else:
        gen_bs = 32

    if need_any_train:
        student = load_text_causal_lm(
            args.m2_base,
            revision=args.m2_revision,
            device="cuda",
            dtype=torch.bfloat16,
            attn_implementation="auto",
            drop_vision_tower=False,
        )
        for p in student.parameters():
            p.requires_grad = False
        lora_ads = attach_rank_adapters(student, rank=args.lora_rank)
        trainable = [p for ad in lora_ads.values() for p in (ad.lora_A, ad.lora_B)]

        if eff_grad_ckpt and hasattr(student, "gradient_checkpointing_enable"):
            student.gradient_checkpointing_enable()
            if not getattr(student, "_rlvr_irg", False) and hasattr(student, "enable_input_require_grads"):
                student.enable_input_require_grads()
                student._rlvr_irg = True

        auto_vllm_ok, auto_vllm_util, auto_vllm_sleep = can_colocate_vllm_rollouts_with_sleep(
            args.m2_base, args.lora_rank, has_teachers_in_vram=False, profile=gpu_prof
        )
        want_vllm_rollouts = auto_vllm_ok if args.vllm_rollouts is None else bool(args.vllm_rollouts)
        use_vllm_sleep = bool(want_vllm_rollouts and auto_vllm_sleep)

        if want_vllm_rollouts:
            if use_vllm_sleep:
                student_frozen_offload = PinnedReadOnlyOffload(student, device="cuda", frozen_only=True)
                student_frozen_offload.offload_to_cpu()
            try:
                vllm_rollout_engine = ColocatedVLLMRolloutEngine(
                    args.m2_base,
                    revision=args.m2_revision,
                    max_lora_rank=args.lora_rank,
                    max_prompt_len=max_prompt_len,
                    max_new_tokens=args.max_new_tokens,
                    gpu_memory_utilization=auto_vllm_util if auto_vllm_util > 0 else 0.30,
                    seed=pending_seeds[0],
                    enable_sleep_mode=use_vllm_sleep,
                )
                if use_vllm_sleep:
                    vllm_rollout_engine.sleep(level=1)
                    student_frozen_offload.load_to_gpu()
                print(
                    f"[fused_grpo {args.scale}] Colocated vLLM LoRA rollout engine ACTIVE "
                    f"(util={auto_vllm_util or 0.30:.2f}, sleep_mode={use_vllm_sleep})",
                    flush=True,
                )
            except Exception as e:
                print(f"[fused_grpo {args.scale}] Colocated vLLM fallback to HF generate ({e})", flush=True)
                if vllm_rollout_engine is not None:
                    vllm_rollout_engine.close()
                vllm_rollout_engine = None
                if student_frozen_offload is not None:
                    student_frozen_offload.load_to_gpu()
                    student_frozen_offload = None
                    use_vllm_sleep = False
    else:
        print(f"[fused_grpo {args.scale}] Pure-eval resume: skipping student & rollout engine load (0 training steps)", flush=True)

    active_stops = (
        (BASE_CODE_STOPS if args.prompt_mode == "base" else [])
        if args.domain == "code"
        else (BASE_MATH_STOPS if args.prompt_mode in ("base", "math_4shot") else [])
    )
    hf_merge_cache: dict[str, torch.Tensor] = {}
    eval_variants: list[tuple[str, list[AdapterSpec], int]] = []
    variant_meta: dict[str, tuple[int, str]] = {}  # vkey -> (seed, "final" | "step_N")
    reports_by_seed: dict[int, tuple[Path, dict]] = {}
    relex_snap_paths: dict[int, Path] = {}

    with contextlib.ExitStack() as rollout_stack:
        if vllm_rollout_engine is not None:
            rollout_stack.enter_context(vllm_rollout_engine)

        for cur_seed in pending_seeds:
            ckpt_root = Path(args.ckpt_dir) / f"{args.scale}_grpo_{tag_prefix}_s{cur_seed}"
            ckpt_root.mkdir(parents=True, exist_ok=True)
            out_file = _out_path(cur_seed)
            final_lora_pt = ckpt_root / "final_lora.pt"
            snap_file = ckpt_root / "_relex_snaps.pt"
            existing_report: dict | None = None
            if out_file.exists() and final_lora_pt.exists():
                try:
                    cand_rep = json.loads(out_file.read_text(encoding="utf-8"))
                    if len(cand_rep.get("step_logs", [])) >= args.steps:
                        existing_report = cand_rep
                except Exception:
                    existing_report = None

            if existing_report is not None:
                need_relex_rebuild = bool(
                    need_relex and not existing_report.get("relex_eval") and not snap_file.exists()
                )
                steps_to_run = max(args.relex_steps) if need_relex_rebuild else 0
                if steps_to_run == 0:
                    print(f"[fused_grpo s{cur_seed}] Resuming from saved final_lora.pt (0 training steps needed)", flush=True)
                else:
                    print(
                        f"[fused_grpo s{cur_seed}] Resuming saved final_lora.pt; running only steps 1..{steps_to_run} for RELEX",
                        flush=True,
                    )
            else:
                steps_to_run = args.steps

            torch.manual_seed(cur_seed)
            random.seed(cur_seed)
            opt = None
            scheduler = None
            if steps_to_run > 0:
                for ad in lora_ads.values():
                    ad.reset_adapter()
                    ad.scale = 1.0
                try:
                    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0, fused=True)
                except (TypeError, RuntimeError):
                    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0)
                if args.cosine_lr and args.steps > 1:
                    warmup_steps = max(1, int(round(0.10 * args.steps)))

                    def _lr_lambda(cur_step: int, ws: int = warmup_steps) -> float:
                        if cur_step < ws:
                            return float(cur_step + 1) / float(ws)
                        prog = float(cur_step - ws) / float(max(1, args.steps - ws))
                        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

                    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)

            if steps_to_run > 0:
                if args.domain == "code":
                    pool = load_code_train_pool(seed=cur_seed, prompt_mode=args.prompt_mode, tokenizer=tok)
                else:
                    pool = load_math_train_pool(seed=cur_seed, prompt_mode=args.prompt_mode, tokenizer=tok)
            else:
                pool = []

            tracker = ComputeTracker(run_id=ckpt_root.name, scale=args.scale, method="grpo", n_gpus=1)
            use_curve = bool(
                existing_report is None
                and args.curve_steps
                and (args.curve_seed is None or int(args.curve_seed) == cur_seed)
            )
            relex_snaps: list[tuple[int, dict]] = []
            curve_ckpts: dict[int, dict] = {}
            step_logs: list[dict] = []
            pool_idx = 0
            t_train_start = time.perf_counter()

            with tracker.stage("online_train"):
                for step in range(1, steps_to_run + 1):
                    batch_pairs = [pool[(pool_idx + j) % len(pool)] for j in range(args.prompts_per_step)]
                    pool_idx += args.prompts_per_step
                    prompts = [p for p, _ in batch_pairs]
                    golds = [g for _, g in batch_pairs]
                    G = args.group_size

                    if vllm_rollout_engine is not None:
                        if use_vllm_sleep and student_frozen_offload is not None:
                            student_frozen_offload.offload_to_cpu()
                            vllm_rollout_engine.wake_up()
                        try:
                            rollouts = vllm_rollout_engine.generate_rollouts(
                                prompts,
                                lora_ads,
                                group_size=G,
                                max_new_tokens=args.max_new_tokens,
                                temperature=args.temperature,
                                stop_strings=active_stops,
                                step_seed=cur_seed + step * 1009,
                            )
                        finally:
                            if use_vllm_sleep and student_frozen_offload is not None:
                                vllm_rollout_engine.sleep(level=1)
                                student_frozen_offload.load_to_gpu()
                    else:
                        if eff_grad_ckpt and hasattr(student, "gradient_checkpointing_disable"):
                            student.gradient_checkpointing_disable()
                        with TemporarilyMergedLoRA(lora_ads, cached_base_cpu=hf_merge_cache):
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
                        if eff_grad_ckpt and hasattr(student, "gradient_checkpointing_enable"):
                            student.gradient_checkpointing_enable()

                    # Overlap CPU reward verification (code subprocesses / SymPy math) with GPU reference scoring!
                    import concurrent.futures as _cf

                    def _compute_rewards_and_advs(_rollouts=rollouts, _golds=golds):
                        _rl = []
                        if args.domain == "code":
                            flat_scripts = []
                            for pi, test_code in enumerate(_golds):
                                for r in _rollouts[pi * G : (pi + 1) * G]:
                                    code = extract_python_code(r["text"])
                                    flat_scripts.append(f"{code}\n\n{test_code}\n")
                            passed = verify_code_scripts_parallel(flat_scripts, timeout_sec=3.0, mem_limit_mb=1024)
                            for pi in range(len(_golds)):
                                _rl.append([1.0 if ok else 0.0 for ok in passed[pi * G : (pi + 1) * G]])
                        else:
                            for pi, g in enumerate(_golds):
                                grp = _rollouts[pi * G : (pi + 1) * G]
                                _rl.append([1.0 if math_answers_match(extract_boxed(r["text"]), g) else 0.0 for r in grp])
                        _rews = torch.tensor(_rl, dtype=torch.float32)
                        return _rews, compute_grpo_advantages(_rews, dr_grpo=True).reshape(-1)

                    skip_ref_pass = bool(step == 1 or float(args.kl_coef) <= 0.0)
                    if skip_ref_pass:
                        rewards, advs = _compute_rewards_and_advs()
                        lp_ref_list = None
                    else:
                        with _cf.ThreadPoolExecutor(max_workers=1) as _rew_ex:
                            _rew_fut = _rew_ex.submit(_compute_rewards_and_advs)
                            _set_lora_scale(lora_ads, 0.0)
                            lp_ref_list = score_chosen_logprobs_batched(
                                student, rollouts, shared_vocab=None, pad_token_id=tok.pad_token_id, batch_size=score_bs
                            )
                            _set_lora_scale(lora_ads, 1.0)
                            rewards, advs = _rew_fut.result()

                    student.train()
                    _set_use_cache(student, False)
                    opt.zero_grad(set_to_none=True)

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
                        lp_cur_flat = forward_selected_chosen_logprobs(
                            student, inp, msk, b_idx, p_idx, flat_tgt, shared_vocab=None, chunk_size=lm_chunk_sz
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
                        del inp, msk, b_idx, p_idx, flat_tgt, lp_cur_flat, lp_old_flat, lp_ref_flat, adv_flat, rmask, loss_mb, scaled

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
                    if step in args.relex_steps:
                        relex_snaps.append((step, _snapshot_lora_dict(lora_ads)))
                    if use_curve and step in args.curve_steps and step < args.steps:
                        c_dir = ckpt_root / f"step_{step}"
                        c_dir.mkdir(parents=True, exist_ok=True)
                        ad_file = c_dir / "lora_adapter.pt"
                        save_rank_adapters(lora_ads, ad_file, dtype=torch.bfloat16)
                        elapsed = round(time.perf_counter() - t_train_start, 2)
                        curve_ckpts[step] = {
                            "path": str(ad_file),
                            "is_lora": True,
                            "train_sec": elapsed,
                            "total_gpu_sec": round(args.prior_compile_sec + elapsed, 2),
                        }
                    print(f"[grpo s{cur_seed} step {step}/{args.steps}] {step_logs[-1]}", flush=True)

            if len(relex_snaps) >= 2:
                torch.save(relex_snaps, snap_file)
                relex_snaps.clear()
            if snap_file.exists() and (existing_report is None or not existing_report.get("relex_eval")):
                relex_snap_paths[cur_seed] = snap_file

            if existing_report is not None:
                report = existing_report
                curve_ckpts = {int(k): v for k, v in (report.get("curve_ckpts") or {}).items()}
            else:
                final_train_sec = round(float(tracker.stage_seconds.get("online_train", time.perf_counter() - t_train_start)), 2)
                save_rank_adapters(lora_ads, final_lora_pt, dtype=torch.bfloat16)
                meta_d = dict(vars(args))
                meta_d["method"] = "grpo"
                meta_d["seed"] = cur_seed
                meta_d["output"] = str(out_file)
                report = {
                    "meta": meta_d,
                    "step_logs": step_logs,
                    "relex_stats": None,
                    "curve_ckpts": curve_ckpts,
                    "final_train_sec": final_train_sec,
                    "final_total_gpu_sec": round(args.prior_compile_sec + final_train_sec, 2),
                    "compute": tracker.summary(),
                    "final_ckpt": None,
                    "final_lora_pt": str(final_lora_pt),
                    "relex_ckpt": None,
                    "curve_evals": {},
                }
                tracker.append_ledger()
                atomic_write_json(out_file, report)
            reports_by_seed[cur_seed] = (out_file, report)

            if args.eval_curve and curve_ckpts:
                for st_num in sorted(curve_ckpts.keys()):
                    if f"step_{st_num}" not in (report.get("curve_evals") or {}):
                        vk = f"s{cur_seed}__step_{st_num}"
                        eval_variants.append((vk, [AdapterSpec(path=curve_ckpts[st_num]["path"], scale=1.0)], cur_seed))
                        variant_meta[vk] = (cur_seed, f"step_{st_num}")
            if not report.get("final_eval"):
                vk_f = f"s{cur_seed}__final"
                eval_variants.append((vk_f, [AdapterSpec(path=str(final_lora_pt), scale=1.0)], cur_seed))
                variant_meta[vk_f] = (cur_seed, "final")
            del opt, scheduler

    hf_merge_cache.clear()
    del student, lora_ads, trainable, student_frozen_offload, vllm_rollout_engine
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        if hasattr(torch.cuda, "ipc_collect"):
            torch.cuda.ipc_collect()
        _free_b, _tot_b = torch.cuda.mem_get_info()
        print(f"[fused_grpo {args.scale}] Pre-eval free VRAM: {_free_b / 1024**3:.2f} / {_tot_b / 1024**3:.2f} GiB", flush=True)

    try:
        if not args.skip_eval:
            base_rec_len = recommend_max_model_len(args.suites, args.eval_max_new_tokens, model_id=args.m2_base)
            eval_max_len = args.max_model_len or (
                max(3072, base_rec_len) if args.prompt_mode == "math_4shot" else base_rec_len
            )
            rec_seqs, rec_batched = recommend_vllm_limits(args.m2_base, eval_max_len, enable_lora=False)

            relex_seeds = [s for s in pending_seeds if s in relex_snap_paths]
            # Build unified candidate list (curve + final + relex) so --variant-shard splits evenly across GPUs
            # and ALL variants share ONE single vLLM engine via in-place reload_weights whenever /dev/shm fits!
            combined_entries: list[tuple[str, Any, int]] = list(eval_variants)
            for s_id in relex_seeds:
                vk_r = f"s{s_id}__relex"
                combined_entries.append((vk_r, ("__relex_pending__", s_id), s_id))
                variant_meta[vk_r] = (s_id, "relex")

            sharded_entries = slice_variant_shard(combined_entries, args.variant_shard)
            shard_lora_vars = [e for e in sharded_entries if not (isinstance(e[1], tuple) and e[1][0] == "__relex_pending__")]
            shard_relex_seeds = [e[1][1] for e in sharded_entries if isinstance(e[1], tuple) and e[1][0] == "__relex_pending__"]

            est_m_bytes = _estimate_model_merge_bytes(args.m2_base)
            shm_p = Path("/dev/shm")
            shm_free = shutil.disk_usage(shm_p).free if shm_p.exists() else 0
            can_unify_relex = bool(shard_relex_seeds) and (shm_free > int((len(shard_relex_seeds) + 1.5) * est_m_bytes))

            built_relex_dirs: dict[int, Path] = {}

            def _build_relex_dir(s_id: int) -> Path:
                snap_file = relex_snap_paths[s_id]
                rdir = Path(_choose_fast_merge_dir(model_path=args.m2_base))
                snaps = torch.load(snap_file, map_location="cpu", weights_only=True)
                ok_fast, r_stats = extrapolate_relex_lora_to_safetensors_dir(
                    args.m2_base,
                    snaps,
                    target_step=args.relex_target_step,
                    out_dir=str(rdir),
                    revision=args.m2_revision,
                )
                if not ok_fast:
                    base_m = load_text_causal_lm(
                        args.m2_base, revision=args.m2_revision, device="cuda", dtype=torch.bfloat16,
                        attn_implementation="auto", drop_vision_tower=False,
                    )
                    r_stats = extrapolate_relex_lora_inplace(base_m, snaps, target_step=args.relex_target_step)
                    _set_use_cache(base_m, True)
                    base_m.save_pretrained(rdir, safe_serialization=True, max_shard_size="8GB")
                    tok.save_pretrained(rdir)
                    del base_m
                del snaps
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                op, rep = reports_by_seed[s_id]
                rep["relex_stats"] = r_stats
                atomic_update_json(op, lambda cur, _rs=r_stats, _r=rep: {**_r, **cur, "relex_stats": _rs})
                return rdir

            def _on_any_done(vname: str, v_bench: dict) -> None:
                s_id, kind = variant_meta[vname]
                op, rep = reports_by_seed[s_id]

                def _upd(cur: dict, _r=rep, _k=kind, _vb=v_bench) -> dict:
                    base_rep = cur if cur else dict(_r)
                    if _k == "final":
                        base_rep["final_eval"] = _vb
                    elif _k == "relex":
                        base_rep["relex_eval"] = _vb
                    else:
                        base_rep.setdefault("curve_evals", {})[_k] = _vb
                    return base_rep

                reports_by_seed[s_id] = (op, atomic_update_json(op, _upd))
                if kind == "relex":
                    relex_snap_paths[s_id].unlink(missing_ok=True)

            try:
                # Always unify curve + final + RELEX into ONE single vLLM engine via LazyMergedDir!
                # Each RELEX dir is built right before reload_weights and deleted immediately after (<=1x /dev/shm!).
                unified_vars: list[tuple[str, Any, int]] = list(shard_lora_vars)
                for s_id in shard_relex_seeds:
                    unified_vars.append(
                        (f"s{s_id}__relex", LazyMergedDir(builder=(lambda _sid=s_id: str(_build_relex_dir(_sid)))), s_id)
                    )
                if unified_vars:
                    evaluate_variants_single_vllm_session(
                        base_model=args.m2_base,
                        revision=args.m2_revision,
                        variants=unified_vars,
                        suites=args.suites,
                        prompt_mode=args.prompt_mode,
                        seed=pending_seeds[0],
                        max_model_len=eval_max_len,
                        max_num_seqs=rec_seqs,
                        max_num_batched_tokens=rec_batched,
                        max_new_tokens_override=args.eval_max_new_tokens,
                        max_lora_rank=max(32, args.lora_rank),
                        max_loras=max(1, min(8, len(unified_vars))),
                        gpu_memory_utilization=args.gpu_mem_util,
                        on_variant_done=_on_any_done,
                        release_gpu_when_generated=True,
                    )
            finally:
                for rdir in built_relex_dirs.values():
                    shutil.rmtree(rdir, ignore_errors=True)
    finally:
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Optimized 100%-budget Online Baselines & Compile->RELEX")
    parser.add_argument("--method", choices=["grpo", "compile_relex", "direct_opd", "s2d_opd"], default=None)
    parser.add_argument("--methods", nargs="+", choices=["direct_opd", "s2d_opd"], default=None, help="Fused multi-method OPD mode")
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
    parser.add_argument("--curve-seed", type=int, default=None, help="In fused --seeds GRPO mode, record --curve-steps only for this seed")
    parser.add_argument("--prior-compile-sec", type=float, default=0.0, help="Prior offline compile sec for compile_relex")
    parser.add_argument("--eval-curve", action="store_true", help="Evaluate all saved --curve-steps checkpoints")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Fused multi-seed mode (OPD or GRPO)")
    parser.add_argument("--suites", nargs="+", default=["math500", "amc23"])
    parser.add_argument("--eval-max-new-tokens", type=int, default=None, help="Optional max_new_tokens override for eval suites")
    parser.add_argument("--gpu-mem-util", type=float, default=0.92)
    parser.add_argument("--ckpt-dir", default="artifacts/checkpoints/online")
    parser.add_argument("--output", default=None)
    parser.add_argument("--out-dir", default=None, help="Output directory for fused --methods/--seeds mode")
    parser.add_argument("--variant-shard", default=None, help="Optional 'K/N' (1-indexed) shard for 2-GPU pure-eval resume")
    parser.add_argument("--skip-eval", action="store_true")
    args = parser.parse_args()

    if args.seeds and args.method == "grpo" and not args.methods:
        _run_fused_grpo_multirun(args)
        return
    if args.methods or args.seeds:
        _run_fused_opd_multirun(args)
        return
    if not args.method:
        raise ValueError("--method (or --methods) is required")
    if not args.output:
        raise ValueError("--output is required in single-run mode")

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
    eos_ids_main = _normalize_eos_ids(tok.eos_token_id)
    if tok.pad_token_id is None and eos_ids_main:
        tok.pad_token_id = eos_ids_main[0]
    eos_id_scalar = eos_ids_main[0] if eos_ids_main else tok.pad_token_id
    tok.truncation_side = "left"

    shared_vocab: int | None = None
    if args.m1_base:
        tok_m1_kw = {"trust_remote_code": True}
        if args.m1_revision is not None:
            tok_m1_kw["revision"] = args.m1_revision
        tok_m1 = AutoTokenizer.from_pretrained(args.m1_base, **tok_m1_kw)
        shared_vocab = min(len(tok), len(tok_m1))

    gpu_prof = get_gpu_profile()
    gpu_total_gb = gpu_prof.gpu_total_gb if gpu_prof.has_cuda else 80.0
    is_14b_m2 = is_14b_plus_model(args.m2_base)
    is_mid_m2 = is_mid_7b_9b_model(args.m2_base)
    is_hyb_m2 = is_hybrid_or_vlm_model(args.m2_base)

    # Auto-unthrottle micro-batch size & grad checkpointing on 80GB GPUs (zero math change!)
    eff_grad_ckpt = bool(args.grad_checkpointing)
    eff_micro_bs = int(args.train_micro_batch_size)
    is_copacked = bool(os.environ.get("RLVR_VLLM_GPU_UTIL_CAP", "").strip())
    if gpu_prof.is_80gb_class:
        if not is_14b_m2 and not is_mid_m2 and not is_hyb_m2:
            eff_grad_ckpt = False
            eff_micro_bs = max(eff_micro_bs, 8 if is_copacked else 16)
        elif is_mid_m2 and not is_hyb_m2 and not is_copacked and "olmo" not in args.m2_base.lower():
            eff_grad_ckpt = False
            eff_micro_bs = max(eff_micro_bs, 4)
        else:
            eff_grad_ckpt = True
            eff_micro_bs = max(eff_micro_bs, 16 if is_14b_m2 else 8)
    elif gpu_prof.gpu_total_gb < 30.0:
        # 24GB L4 VRAM safety guard: prevents guaranteed step-1 OOM on 4B & long-rollout 1.7B!
        if is_14b_m2 or is_mid_m2 or is_hyb_m2 or any(t in args.m2_base.lower() for t in ("4b", "3b")):
            eff_grad_ckpt = True
            eff_micro_bs = min(max(eff_micro_bs, 4), 4)
        elif "0.6b" in args.m2_base.lower():
            eff_grad_ckpt = False
            eff_micro_bs = max(eff_micro_bs, 8)
        else:
            eff_grad_ckpt = False
            eff_micro_bs = min(eff_micro_bs, 2)
    args.train_micro_batch_size = eff_micro_bs
    lm_chunk_sz = 1024 if (gpu_prof.is_80gb_class and len(tok) <= 160000) else 512

    # Auto-keep teachers permanently in VRAM on 80GB when student + 2*teachers + colocated vLLM < 66 GB!
    def _est_model_gb(mid: str | None) -> float:
        if not mid:
            return 0.0
        if is_14b_plus_model(mid):
            return 29.0
        if is_mid_7b_9b_model(mid) or "olmo" in mid.lower():
            return 16.0
        if any(t in mid.lower() for t in ("4b", "3b")):
            return 8.5
        if "0.6b" in mid.lower():
            return 1.5
        return 3.5

    eff_offload_teachers = bool(args.offload_teachers)
    if gpu_prof.is_80gb_class and eff_offload_teachers and not is_copacked and args.method in ("direct_opd", "s2d_opd"):
        # Reserve VRAM for colocated vLLM rollouts too so we NEVER disable 10x-faster vLLM rollouts just to
        # pin teachers in VRAM (e.g. on 8B OPD, colocated vLLM + pinned RAM teachers is ~4x faster than HF generate!).
        can_vllm_off, vllm_util_off = can_colocate_vllm_rollouts(
            args.m2_base, args.lora_rank, has_teachers_in_vram=False, profile=gpu_prof
        )
        vllm_reserve_gb = gpu_total_gb * vllm_util_off if can_vllm_off else 0.0
        est_vram = _est_model_gb(args.m2_base) + 2.0 * _est_model_gb(args.m1_base) + vllm_reserve_gb
        if est_vram + 14.0 < gpu_total_gb:
            eff_offload_teachers = False
            print(f"[{args.method}] Auto-keeping teachers in 80GB VRAM (est={est_vram:.1f}GB < {gpu_total_gb - 14.0:.0f}GB)", flush=True)
    args.offload_teachers = eff_offload_teachers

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
    # When lora_rank > 0, frozen base weights W_0 NEVER change -> no 29.5 GB base_sd_cpu copy needed!
    base_sd_cpu = (
        {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
        if (need_relex and args.lora_rank <= 0)
        else None
    )

    is_14b_tea_flag = bool(args.m1_base and is_14b_plus_model(args.m1_base))
    is_mid_tea_flag = bool(args.m1_base and (is_mid_7b_9b_model(args.m1_base) or "olmo" in args.m1_base.lower()))
    teachers_in_vram = bool(args.method in ("direct_opd", "s2d_opd") and not args.offload_teachers)
    auto_vllm_ok, auto_vllm_util, auto_vllm_sleep = can_colocate_vllm_rollouts_with_sleep(
        args.m2_base, args.lora_rank, has_teachers_in_vram=teachers_in_vram, profile=gpu_prof
    )
    want_vllm_rollouts = auto_vllm_ok if args.vllm_rollouts is None else bool(args.vllm_rollouts and args.lora_rank > 0)
    _need_stu_off_pre = bool(
        args.offload_teachers
        and args.method in ("direct_opd", "s2d_opd")
        and gpu_total_gb < 50.0
        and (_est_model_gb(args.m2_base) + _est_model_gb(args.m1_base) + 6.0 > gpu_total_gb)
    )
    _vllm_live_gb_s = gpu_total_gb * (auto_vllm_util if auto_vllm_util > 0 else 0.30)
    _need_opd_vllm_sleep_s = bool(
        args.offload_teachers
        and args.method in ("direct_opd", "s2d_opd")
        and gpu_total_gb < 50.0
        and (_vllm_live_gb_s + _est_model_gb(args.m1_base) + (0.0 if _need_stu_off_pre else _est_model_gb(args.m2_base)) + 4.5 > gpu_total_gb)
    )
    use_vllm_sleep = bool(want_vllm_rollouts and (auto_vllm_sleep or _need_opd_vllm_sleep_s))

    # Persist warmstart_base ONLY when actually needed; prefer /dev/shm FastSafetensorsMerge (~2-4s vs ~25s disk write!)
    lora_eval_base_dir: Path | None = None
    if args.lora_rank > 0 and args.init_adapter and (want_vllm_rollouts or (args.eval_curve and args.curve_steps)):
        lora_eval_base_dir = Path(_choose_fast_merge_dir(model_path=args.m2_base))
        if not _try_fast_safetensors_merge(
            args.m2_base, args.m2_revision, [AdapterSpec.parse(args.init_adapter)], str(lora_eval_base_dir)
        ):
            student.save_pretrained(lora_eval_base_dir, safe_serialization=True, max_shard_size="8GB")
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

    if eff_grad_ckpt and hasattr(student, "gradient_checkpointing_enable"):
        student.gradient_checkpointing_enable()
        if not getattr(student, "_rlvr_irg", False) and hasattr(student, "enable_input_require_grads"):
            student.enable_input_require_grads()
            student._rlvr_irg = True

    # On <=48GB GPUs (L4 / A100-40GB) with offloaded 7B-14B teachers, offload student+opt during teacher scoring
    need_student_offload = bool(
        args.offload_teachers
        and args.method in ("direct_opd", "s2d_opd")
        and gpu_total_gb < 50.0
        and (_est_model_gb(args.m2_base) + _est_model_gb(args.m1_base) + 6.0 > gpu_total_gb)
    )
    score_bs = (
        32
        if (gpu_prof.is_80gb_class and not is_14b_m2 and not is_14b_tea_flag)
        else (
            16
            if (gpu_prof.is_80gb_class or (not is_14b_m2 and not is_14b_tea_flag and not is_mid_m2 and not is_mid_tea_flag))
            else (8 if not is_14b_tea_flag else 4)
        )
    )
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
        is_14b_tea = is_14b_plus_model(args.m1_base)
        need_pin_ram = 72.0 if is_14b_tea else (40.0 if is_mid_tea_flag else 16.0)
        can_pin_teachers = (not args.offload_teachers) or (gpu_prof.host_ram_gb >= need_pin_ram)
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
        if is_14b_m2:
            gen_bs = 16
        else:
            # Includes Qwen3.5-9B (32 rollouts = ~24 GB < 80 GB -> 1 decode pass instead of 2!)
            gen_bs = 32
    elif is_14b_m2 or is_hyb_m2 or "olmo" in m2_low or args.prompt_mode == "math_4shot":
        gen_bs = 8
    elif is_mid_m2:
        gen_bs = 16
    else:
        gen_bs = 32

    # Persistent colocated vLLM LoRA rollout engine on >=70GB GPUs (10-30x faster online rollouts!)
    vllm_rollout_engine: ColocatedVLLMRolloutEngine | None = None
    student_frozen_offload: PinnedReadOnlyOffload | None = None
    if want_vllm_rollouts:
        rollout_base = str(lora_eval_base_dir) if lora_eval_base_dir is not None else args.m2_base
        rollout_rev = None if lora_eval_base_dir is not None else args.m2_revision
        if use_vllm_sleep:
            # Pin frozen 14B base weights in host RAM and offload before booting vLLM in sleep mode!
            student_frozen_offload = PinnedReadOnlyOffload(student, device="cuda", frozen_only=True)
            student_frozen_offload.offload_to_cpu()
        try:
            vllm_rollout_engine = ColocatedVLLMRolloutEngine(
                rollout_base,
                revision=rollout_rev,
                max_lora_rank=args.lora_rank,
                max_prompt_len=max_prompt_len,
                max_new_tokens=args.max_new_tokens,
                gpu_memory_utilization=auto_vllm_util if auto_vllm_util > 0 else 0.30,
                seed=args.seed,
                enable_sleep_mode=use_vllm_sleep,
            )
            if use_vllm_sleep:
                vllm_rollout_engine.sleep(level=1)
                student_frozen_offload.load_to_gpu()
            print(
                f"[{args.method}] Colocated vLLM LoRA rollout engine ACTIVE "
                f"(util={auto_vllm_util or 0.30:.2f}, sleep_mode={use_vllm_sleep})",
                flush=True,
            )
        except Exception as e:
            print(f"[{args.method}] Colocated vLLM rollout fallback to HF generate ({e})", flush=True)
            if vllm_rollout_engine is not None:
                vllm_rollout_engine.close()
            vllm_rollout_engine = None
            if student_frozen_offload is not None:
                student_frozen_offload.load_to_gpu()
                student_frozen_offload = None
                use_vllm_sleep = False

    hf_merge_cache: dict[str, torch.Tensor] = {}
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
                if use_vllm_sleep and student_frozen_offload is not None:
                    student_frozen_offload.offload_to_cpu()
                    vllm_rollout_engine.wake_up()
                try:
                    rollouts = vllm_rollout_engine.generate_rollouts(
                        prompts,
                        lora_ads,
                        group_size=G,
                        max_new_tokens=args.max_new_tokens,
                        temperature=args.temperature,
                        stop_strings=active_stops,
                        step_seed=args.seed + step * 1009,
                    )
                finally:
                    if use_vllm_sleep and student_frozen_offload is not None:
                        vllm_rollout_engine.sleep(level=1)
                        student_frozen_offload.load_to_gpu()
            else:
                if eff_grad_ckpt and hasattr(student, "gradient_checkpointing_disable"):
                    student.gradient_checkpointing_disable()
                # Temporarily merge LoRA into base.weight with persistent pinned CPU backup (zero per-step D2H churn!)
                with TemporarilyMergedLoRA(lora_ads, cached_base_cpu=hf_merge_cache):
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
                if eff_grad_ckpt and hasattr(student, "gradient_checkpointing_enable"):
                    student.gradient_checkpointing_enable()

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
                        student, inp, msk, b_idx, p_idx, flat_tgt, shared_vocab=shared_vocab, chunk_size=lm_chunk_sz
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
                    del inp, msk, b_idx, p_idx, flat_tgt, lp_cur_flat, lp_old_flat, lp_ref_flat, adv_flat, rmask, loss_mb, scaled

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
                        pad_token_id=tok.pad_token_id, eos_token_id=eos_id_scalar, batch_size=score_bs,
                    )
                    _set_lora_scale(lora_ads, 1.0)
                else:
                    if args.offload_teachers:
                        ref_model.to("cuda")
                    lp_m2_list, tidx_list = score_topk_logprobs_batched(
                        ref_model, rollouts, shared_vocab=shared_vocab, top_k=32,
                        pad_token_id=tok.pad_token_id, eos_token_id=eos_id_scalar, batch_size=score_bs,
                    )
                    if args.offload_teachers:
                        ref_model.to("cpu")
                        torch.cuda.empty_cache()

                if need_student_offload:
                    if student_frozen_offload is not None:
                        student_frozen_offload.offload_to_cpu()
                    else:
                        student.to("cpu")
                        _move_optimizer_state(opt, "cpu")
                    torch.cuda.empty_cache()

                if stream_teachers_from_disk:
                    _tb = load_text_causal_lm(
                        args.m1_base, revision=args.m1_revision, device="cuda", dtype=torch.bfloat16, attn_implementation="auto"
                    )
                    lp_m1b_list, _ = score_topk_logprobs_batched(
                        _tb, rollouts, shared_vocab=shared_vocab, top_k=32,
                        pad_token_id=tok.pad_token_id, eos_token_id=eos_id_scalar, top_idx_list=tidx_list,
                        batch_size=score_bs, mask_oov=True,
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
                        pad_token_id=tok.pad_token_id, eos_token_id=eos_id_scalar, top_idx_list=tidx_list,
                        batch_size=score_bs, mask_oov=True,
                    )
                    del _tr
                    gc.collect()
                    torch.cuda.empty_cache()
                else:
                    if m1_base_offload is not None:
                        with m1_base_offload:
                            lp_m1b_list, _ = score_topk_logprobs_batched(
                                m1_base_mdl, rollouts, shared_vocab=shared_vocab, top_k=32,
                                pad_token_id=tok.pad_token_id, eos_token_id=eos_id_scalar, top_idx_list=tidx_list,
                                batch_size=score_bs, mask_oov=True,
                            )
                    else:
                        lp_m1b_list, _ = score_topk_logprobs_batched(
                            m1_base_mdl, rollouts, shared_vocab=shared_vocab, top_k=32,
                            pad_token_id=tok.pad_token_id, eos_token_id=eos_id_scalar, top_idx_list=tidx_list,
                            batch_size=score_bs, mask_oov=True,
                        )

                    if m1_rl_offload is not None:
                        with m1_rl_offload:
                            lp_m1r_list, _ = score_topk_logprobs_batched(
                                m1_rl_mdl, rollouts, shared_vocab=shared_vocab, top_k=32,
                                pad_token_id=tok.pad_token_id, eos_token_id=eos_id_scalar, top_idx_list=tidx_list,
                                batch_size=score_bs, mask_oov=True,
                            )
                    else:
                        lp_m1r_list, _ = score_topk_logprobs_batched(
                            m1_rl_mdl, rollouts, shared_vocab=shared_vocab, top_k=32,
                            pad_token_id=tok.pad_token_id, eos_token_id=eos_id_scalar, top_idx_list=tidx_list,
                            batch_size=score_bs, mask_oov=True,
                        )

                if need_student_offload:
                    if student_frozen_offload is not None:
                        student_frozen_offload.load_to_gpu()
                    else:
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
                    inp_cpu = torch.full((len(sub_idxs), max_l), tok.pad_token_id, dtype=torch.long)
                    msk_cpu = torch.zeros((len(sub_idxs), max_l), dtype=torch.long)
                    for bi, i in enumerate(sub_idxs):
                        L = int(rollouts[i]["ids"].shape[0])
                        inp_cpu[bi, :L] = rollouts[i]["ids"]
                        msk_cpu[bi, :L] = 1
                    inp = inp_cpu.to("cuda", non_blocking=True)
                    msk = msk_cpu.to("cuda", non_blocking=True)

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
                    del inp, msk, b_idx, p_idx, flat_tidx, lg_k, lp_m2_f, lp_1b_f, lp_1r_f, rmask, loss_mb, scaled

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
                    save_rank_adapters(lora_ads, ad_file, dtype=torch.bfloat16)
                    curve_ckpts[step] = {
                        "path": str(ad_file),
                        "is_lora": True,
                        "train_sec": elapsed,
                        "total_gpu_sec": round(args.prior_compile_sec + elapsed, 2),
                    }
                else:
                    _set_use_cache(student, True)
                    student.save_pretrained(c_dir, safe_serialization=True)
                    tok.save_pretrained(c_dir)
                    _set_use_cache(student, False)
                    curve_ckpts[step] = {
                        "path": str(c_dir),
                        "is_lora": False,
                        "train_sec": elapsed,
                        "total_gpu_sec": round(args.prior_compile_sec + elapsed, 2),
                    }

            print(f"[{args.method} step {step}/{args.steps}] {step_logs[-1]}", flush=True)

    # Free optimizer, teachers, and HF merge cache BEFORE RELEX to minimize peak RAM/VRAM!
    hf_merge_cache.clear()
    del opt, m1_base_mdl, m1_rl_mdl, m1_base_offload, m1_rl_offload, student_frozen_offload
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    final_train_sec = round(float(tracker.stage_seconds.get("online_train", time.perf_counter() - t_train_start)), 2)
    final_dir: Path | None = None
    final_lora_pt: Path | None = None
    relex_dir: Path | None = None
    relex_is_tmp = False
    relex_stats = None

    if args.lora_rank > 0:
        # Save tiny bf16 LoRA adapter (no 16-29 GB final/ disk write needed — evaluated via single-session vLLM!)
        final_lora_pt = ckpt_root / "final_lora.pt"
        save_rank_adapters(lora_ads, final_lora_pt, dtype=torch.bfloat16)
        if len(relex_snaps) >= 2 and args.method in ("grpo", "compile_relex"):
            if args.skip_eval:
                relex_dir = ckpt_root / f"relex_t{args.relex_target_step}"
                relex_is_tmp = False
            else:
                relex_dir = Path(_choose_fast_merge_dir(model_path=args.m2_base))
                relex_is_tmp = True
            relex_src = str(lora_eval_base_dir) if lora_eval_base_dir is not None else args.m2_base
            relex_rev = None if lora_eval_base_dir is not None else args.m2_revision
            with tracker.stage("relex_cpu"):
                ok_fast_r, relex_stats = extrapolate_relex_lora_to_safetensors_dir(
                    relex_src,
                    relex_snaps,
                    target_step=args.relex_target_step,
                    out_dir=str(relex_dir),
                    revision=relex_rev,
                )
                if not ok_fast_r:
                    # Fallback: recover exact untouched W_0 on GPU without merging, apply exact RELEX in-place
                    unwrap_rank_adapters_no_merge(student)
                    relex_stats = extrapolate_relex_lora_inplace(
                        student, relex_snaps, target_step=args.relex_target_step
                    )
                    _set_use_cache(student, True)
                    student.save_pretrained(relex_dir, safe_serialization=True, max_shard_size="8GB")
                    tok.save_pretrained(relex_dir)
            relex_snaps.clear()
    else:
        _set_use_cache(student, True)
        final_dir = ckpt_root / "final"
        student.save_pretrained(final_dir, safe_serialization=True)
        tok.save_pretrained(final_dir)
        if len(relex_snaps) >= 2 and args.method in ("grpo", "compile_relex"):
            with tracker.stage("relex_cpu"):
                relex_sd, relex_stats = extrapolate_relex_state_dicts(
                    base_sd_cpu, relex_snaps, target_step=args.relex_target_step, out_dtype=torch.bfloat16
                )
            relex_snaps.clear()
            student.load_state_dict(relex_sd)
            del relex_sd
            if args.skip_eval:
                relex_dir = ckpt_root / f"relex_t{args.relex_target_step}"
                relex_is_tmp = False
            else:
                relex_dir = Path(_choose_fast_merge_dir(model_path=args.m2_base))
                relex_is_tmp = True
            student.save_pretrained(relex_dir, safe_serialization=True, max_shard_size="8GB")
            tok.save_pretrained(relex_dir)

    del student, ref_model, base_sd_cpu, lora_ads, trainable, vllm_rollout_engine
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        if hasattr(torch.cuda, "ipc_collect"):
            torch.cuda.ipc_collect()
        _free_b, _tot_b = torch.cuda.mem_get_info()
        print(f"[{args.method}] Pre-eval free VRAM: {_free_b / 1024**3:.2f} / {_tot_b / 1024**3:.2f} GiB", flush=True)

    report = {
        "meta": vars(args),
        "step_logs": step_logs,
        "relex_stats": relex_stats,
        "curve_ckpts": curve_ckpts,
        "final_train_sec": final_train_sec,
        "final_total_gpu_sec": round(args.prior_compile_sec + final_train_sec, 2),
        "compute": tracker.summary(),
        "final_ckpt": str(final_dir) if final_dir else None,
        "final_lora_pt": str(final_lora_pt) if final_lora_pt else None,
        "relex_ckpt": str(relex_dir) if relex_dir else None,
        "curve_evals": {},
    }
    tracker.append_ledger()
    atomic_write_json(out_file, report)

    try:
        if not args.skip_eval:
            base_rec_len = recommend_max_model_len(args.suites, args.eval_max_new_tokens, model_id=args.m2_base)
            eval_max_len = args.max_model_len or (
                max(3072, base_rec_len) if args.prompt_mode == "math_4shot" else base_rec_len
            )
            rec_seqs, rec_batched = recommend_vllm_limits(args.m2_base, eval_max_len)
            relex_handled_in_unified = False
            if args.lora_rank > 0 and final_lora_pt is not None:
                # Unified megabatched single-session vLLM eval for curve + final + RELEX (1 engine, ~0.7s reload!)
                eval_base = str(lora_eval_base_dir) if lora_eval_base_dir is not None else args.m2_base
                eval_rev = None if lora_eval_base_dir is not None else args.m2_revision
                init_specs = (
                    [AdapterSpec.parse(args.init_adapter)]
                    if (args.init_adapter and lora_eval_base_dir is None)
                    else []
                )
                variants: list[tuple[str, Any]] = []
                if args.eval_curve and curve_ckpts:
                    for st_num in sorted(curve_ckpts.keys()):
                        variants.append((f"step_{st_num}", init_specs + [AdapterSpec(path=curve_ckpts[st_num]["path"], scale=1.0)]))
                variants.append(("final", init_specs + [AdapterSpec(path=str(final_lora_pt), scale=1.0)]))
                if relex_dir is not None:
                    variants.append(("relex", PreMergedDir(str(relex_dir))))
                    relex_handled_in_unified = True

                def _on_done(vname: str, v_bench: dict) -> None:
                    if vname == "final":
                        report["final_eval"] = v_bench
                    elif vname == "relex":
                        report["relex_eval"] = v_bench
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
                    max_num_seqs=rec_seqs,
                    max_num_batched_tokens=rec_batched,
                    max_new_tokens_override=args.eval_max_new_tokens,
                    max_lora_rank=max(32, args.lora_rank),
                    max_loras=max(1, min(8, len(variants))),
                    gpu_memory_utilization=args.gpu_mem_util,
                    on_variant_done=_on_done,
                    release_gpu_when_generated=(relex_dir is None or relex_handled_in_unified),
                )
                # Free warmstart_base immediately after curve+final+relex eval finishes
                if lora_eval_base_dir is not None and lora_eval_base_dir.exists():
                    shutil.rmtree(lora_eval_base_dir, ignore_errors=True)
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
                    release_gpu_when_generated=(relex_dir is None),
                )
                report["final_eval"] = final_eval["benchmarks"]
                atomic_write_json(out_file, report)

            if relex_dir is not None and not relex_handled_in_unified:
                def _on_relex_done(_vname: str, v_bench: dict) -> None:
                    report["relex_eval"] = v_bench
                    atomic_write_json(out_file, report)

                evaluate_variants_single_vllm_session(
                    base_model=str(relex_dir),
                    variants=[("relex", [])],
                    suites=args.suites,
                    prompt_mode=args.prompt_mode,
                    seed=args.seed,
                    max_model_len=eval_max_len,
                    max_num_seqs=rec_seqs,
                    max_num_batched_tokens=rec_batched,
                    max_new_tokens_override=args.eval_max_new_tokens,
                    gpu_memory_utilization=args.gpu_mem_util,
                    on_variant_done=_on_relex_done,
                    release_gpu_when_generated=True,
                )
    finally:
        if lora_eval_base_dir is not None and lora_eval_base_dir.exists():
            shutil.rmtree(lora_eval_base_dir, ignore_errors=True)
        if relex_is_tmp and relex_dir is not None and relex_dir.exists():
            shutil.rmtree(relex_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
