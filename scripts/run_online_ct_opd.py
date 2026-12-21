#!/usr/bin/env python3
"""Online Cross-Tokenizer OPD (CT-OPD) Baseline for Pillars 3 & 4 (Steps 18-19).

Implements genuine, well-tuned Online Cross-Tokenizer On-Policy Distillation (`arXiv:2610.08448`
shared-support byte-aligned online OPD) head-to-head against our Offline Cross-Tokenizer Fork Compiler:
  - Generates on-policy rollouts from the live student policy pi_theta on MATH train prompts every step.
  - Aligns every student rollout position to exact UTF-8 byte boundaries in teacher tokenizer T_1.
  - Scores both legacy teachers (M1_base, M1_RL) on the live student rollouts over shared top-K
    support S_t = topK(M2_base) cap V_1 (vocabulary-size-invariant Proposition-2 renormalization)
    using unique-vocab lm_head slicing (~50x fewer teacher lm_head FLOPs, bit-for-bit identical).
  - Updates an r=64 LoRA adapter on M2_base via forward-KL distillation toward
    p_tgt(v | S_t) = softmax(log p_ref(v | S_t) + clip(Delta_RL(v | S_t), -3, 3)) on aligned positions
    with KL anchor to frozen M2_base (zero-copy scale=0.0).
  - Hardened for 40 GB A100 + 83 GB host RAM + Qwen3.5-9B-Base (DeltaNet VLM):
    offloads AdamW state + student weights before teacher scoring, sets use_cache on text_config,
    passes logits_to_keep=1 during generate(), and sets max_model_len=3072 for math_4shot.
"""

from __future__ import annotations

import argparse
import gc
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.compiler.cross_tokenizer import (
    align_sequence_byte_boundaries,
    build_student_to_teacher_id_tensor,
    build_vocab_piece_table,
)
from src.compiler.offline_compiler import (
    load_text_causal_lm,
    resolve_text_backbone_and_lm_head,
)
from src.compiler.rank_adapter import TemporarilyMergedLoRA, attach_rank_adapters, save_rank_adapters
from src.eval_harness.accounting import ComputeTracker
from src.eval_harness.benchmarks import format_math_prompt
from src.eval_harness.gpu_profile import can_colocate_vllm_rollouts, get_gpu_profile
from src.eval_harness.model_loader import AdapterSpec
from src.eval_harness.runner import atomic_write_json, evaluate_variants_single_vllm_session, recommend_max_model_len
from src.online.vllm_rollout import BatchStopStringsCriteria, ColocatedVLLMRolloutEngine


def _cleanup_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _set_use_cache_all(model: torch.nn.Module, flag: bool) -> None:
    """Set use_cache across both top-level config and nested text_config / backbone.config (Qwen3.5 safe)."""
    cfg = getattr(model, "config", None)
    if cfg is not None:
        cfg.use_cache = flag
        text_cfg = getattr(cfg, "text_config", None)
        if text_cfg is not None:
            text_cfg.use_cache = flag
    backbone, _ = resolve_text_backbone_and_lm_head(model)
    if backbone is not None and getattr(backbone, "config", None) is not None:
        backbone.config.use_cache = flag


def _move_optimizer_state(opt: torch.optim.Optimizer, device: str) -> None:
    is_cuda = str(device).startswith("cuda")
    for state in opt.state.values():
        for k, v in state.items():
            # AdamW(capturable=False) requires state["step"] to remain a CPU tensor!
            if k == "step":
                continue
            if isinstance(v, torch.Tensor):
                state[k] = v.to(device, non_blocking=is_cuda)


def _dedup_topk_teacher_ids(cand_stu: torch.Tensor, stu_to_tea: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Map student top-K IDs (N, K) to unique valid atomic teacher IDs (N, K)."""
    _, width = cand_stu.shape
    stu_vocab = int(stu_to_tea.shape[0])
    safe_stu = cand_stu.clamp(0, stu_vocab - 1)
    cand_tea = stu_to_tea[safe_stu].to(torch.long)
    cand_tea = torch.where((cand_stu >= 0) & (cand_stu < stu_vocab), cand_tea, torch.full_like(cand_tea, -1))
    eq_pair = (cand_tea.unsqueeze(2) == cand_tea.unsqueeze(1)) & (cand_tea.unsqueeze(1) >= 0)
    lower_tri = torch.tril(torch.ones((width, width), dtype=torch.bool, device=cand_tea.device), diagonal=-1)
    is_dup = (eq_pair & lower_tri.unsqueeze(0)).any(dim=2)
    cand_tea = torch.where(is_dup, torch.full_like(cand_tea, -1), cand_tea)
    return cand_tea, cand_tea >= 0


@torch.inference_mode()
def _score_loaded_teacher_shared_support(
    mdl: torch.nn.Module,
    aligned_items: list[dict[str, Any]],
    *,
    pad_token_id: int,
    batch_size: int,
    logit_chunk_tokens: int,
    device: str,
) -> list[torch.Tensor]:
    """Score S_t via unique-vocab lm_head slicing (~50x faster) using an ALREADY-LOADED teacher."""
    mdl.eval()
    backbone, lm_head = resolve_text_backbone_and_lm_head(mdl)
    v_sz = int(lm_head.weight.shape[0])

    out_lps: list[torch.Tensor | None] = [None] * len(aligned_items)
    order = sorted(range(len(aligned_items)), key=lambda i: int(aligned_items[i]["teacher_ids"].shape[0]), reverse=True)

    for st in range(0, len(order), batch_size):
        b_idx = order[st : st + batch_size]
        b_items = [aligned_items[i] for i in b_idx]
        ml = max(int(x["teacher_ids"].shape[0]) for x in b_items)
        inp_cpu = torch.full((len(b_items), ml), pad_token_id, dtype=torch.long)
        msk_cpu = torch.zeros((len(b_items), ml), dtype=torch.long)
        for bi, it in enumerate(b_items):
            l = int(it["teacher_ids"].shape[0])
            inp_cpu[bi, :l] = it["teacher_ids"]
            msk_cpu[bi, :l] = 1
        inp = inp_cpu.to(device, non_blocking=True)
        msk = msk_cpu.to(device, non_blocking=True)
        hidden = backbone(input_ids=inp, attention_mask=msk, use_cache=False).last_hidden_state
        del inp, msk

        b_rows: list[int] = []
        b_cols: list[int] = []
        b_ctea: list[torch.Tensor] = []
        b_vcand: list[torch.Tensor] = []
        counts: list[int] = []
        for bi, it in enumerate(b_items):
            idx_v = it["valid_tok"].nonzero(as_tuple=True)[0]
            counts.append(int(idx_v.numel()))
            if idx_v.numel() > 0:
                tpos = it["teacher_pos"][idx_v].tolist()
                b_rows.extend([bi] * len(tpos))
                b_cols.extend(tpos)
                b_ctea.append(it["cand_tea"][idx_v])
                b_vcand.append(it["valid_cand"][idx_v])

        n_val = len(b_rows)
        if n_val == 0:
            del hidden
            for orig_i, it in zip(b_idx, b_items):
                out_lps[orig_i] = torch.zeros(
                    (int(it["valid_tok"].shape[0]), int(it["cand_tea"].shape[1])), dtype=torch.float32
                )
            continue

        sel_h = hidden[torch.tensor(b_rows, device=device), torch.tensor(b_cols, device=device), :]
        del hidden
        all_ctea = torch.cat(b_ctea, dim=0).to(device=device, dtype=torch.long)
        all_vcand = torch.cat(b_vcand, dim=0).to(device=device)

        lp_chunks: list[torch.Tensor] = []
        for cs in range(0, n_val, logit_chunk_tokens):
            ce = min(cs + logit_chunk_tokens, n_val)
            h_chunk = sel_h[cs:ce]
            ct = all_ctea[cs:ce]
            vc = all_vcand[cs:ce] & (ct >= 0) & (ct < v_sz)
            safe_ct = ct.clamp(0, v_sz - 1)
            uniq_t, inv_t = torch.unique(safe_ct, return_inverse=True)
            has_bias = getattr(lm_head, "bias", None) is not None
            if int(uniq_t.numel()) <= int(0.25 * v_sz):
                sub_w = lm_head.weight.index_select(0, uniq_t)
                if sub_w.dtype != h_chunk.dtype:
                    sub_w = sub_w.to(h_chunk.dtype)
                sub_b = lm_head.bias.index_select(0, uniq_t) if has_bias else None
                if sub_b is not None and sub_b.dtype != h_chunk.dtype:
                    sub_b = sub_b.to(h_chunk.dtype)
                sub = F.linear(h_chunk, sub_w, sub_b).float().gather(-1, inv_t).masked_fill(~vc, -1e9)
            else:
                w_full = lm_head.weight if lm_head.weight.dtype == h_chunk.dtype else lm_head.weight.to(h_chunk.dtype)
                b_full = (
                    (lm_head.bias if lm_head.bias.dtype == h_chunk.dtype else lm_head.bias.to(h_chunk.dtype))
                    if has_bias
                    else None
                )
                sub = F.linear(h_chunk, w_full, b_full).float().gather(-1, safe_ct).masked_fill(~vc, -1e9)
            lp_s = F.log_softmax(sub, dim=-1).masked_fill(~vc, 0.0)
            lp_chunks.append(lp_s.cpu())
            del sub, lp_s

        flat_lp = torch.cat(lp_chunks, dim=0)
        del sel_h, all_ctea, all_vcand

        off = 0
        for orig_i, it, cnt in zip(b_idx, b_items, counts):
            g_len = int(it["valid_tok"].shape[0])
            k_w = int(it["cand_tea"].shape[1])
            buf = torch.zeros((g_len, k_w), dtype=torch.float32)
            if cnt > 0:
                buf[it["valid_tok"]] = flat_lp[off : off + cnt]
            out_lps[orig_i] = buf
            off += cnt

    return [x for x in out_lps if x is not None]


@torch.inference_mode()
def _score_teacher_shared_support_batch(
    model_id: str,
    aligned_items: list[dict[str, Any]],
    *,
    revision: str | None,
    pad_token_id: int,
    batch_size: int,
    logit_chunk_tokens: int,
    device: str,
) -> list[torch.Tensor]:
    """Disk-streaming fallback when host RAM is too small to pin frozen teachers."""
    mdl = load_text_causal_lm(model_id, revision=revision, device=device, dtype=torch.bfloat16)
    try:
        return _score_loaded_teacher_shared_support(
            mdl,
            aligned_items,
            pad_token_id=pad_token_id,
            batch_size=batch_size,
            logit_chunk_tokens=logit_chunk_tokens,
            device=device,
        )
    finally:
        del mdl
        _cleanup_gpu()


def main() -> None:
    parser = argparse.ArgumentParser(description="Online Cross-Tokenizer OPD (CT-OPD) Baseline (Steps 18-19).")
    parser.add_argument("--m1-base", required=True)
    parser.add_argument("--m1-rl", required=True)
    parser.add_argument("--m1-revision", default=None)
    parser.add_argument("--m2-base", required=True)
    parser.add_argument("--scale", required=True, help="e.g. llama31_8b or qwen35_9b or olmo_to_qwen8b")
    parser.add_argument("--prompt-mode", default="base", choices=["base", "math_4shot"])
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--prompts-per-step", type=int, default=8)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--top-k", type=int, default=32)
    parser.add_argument("--lora-rank", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--kl-coef", type=float, default=0.05)
    parser.add_argument("--clip-val", type=float, default=3.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Fused multi-seed mode (1 student/teacher/vLLM boot for all seeds)")
    parser.add_argument("--suites", nargs="+", default=["math500", "amc23"])
    parser.add_argument("--adapter-dir", default="results/adapters/online_ct_opd")
    parser.add_argument("--output", default=None)
    parser.add_argument("--out-prefix", default=None, help="Output prefix for --seeds mode: <out-prefix>_s{seed}.json")
    parser.add_argument("--ledger", default="results/compute_ledger.jsonl")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    seeds = [int(s) for s in args.seeds] if args.seeds else [int(args.seed)]
    if args.seeds and not args.out_prefix:
        raise ValueError("--out-prefix is required when --seeds is specified")
    if not args.seeds and not args.output:
        raise ValueError("--output is required in single-seed mode")

    def _out_path_for(s: int) -> Path:
        return Path(f"{args.out_prefix}_s{s}.json") if args.out_prefix else Path(args.output)

    import json

    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    pending_seeds: list[int] = []
    for s in seeds:
        op = _out_path_for(s)
        if op.exists():
            try:
                if "variants" in json.loads(op.read_text(encoding="utf-8")):
                    continue
            except Exception:
                pass
        pending_seeds.append(s)
    if not pending_seeds:
        print(f"[Online CT-OPD {args.scale}] All seeds already complete!", flush=True)
        return

    from scripts.run_online_baselines import (
        BASE_MATH_STOPS,
        PinnedReadOnlyOffload,
        _truncate_at_stop_strings,
        load_math_train_pool,
    )
    from transformers import StoppingCriteriaList

    ad_dir = Path(args.adapter_dir)
    ad_dir.mkdir(parents=True, exist_ok=True)
    for s in pending_seeds:
        _out_path_for(s).parent.mkdir(parents=True, exist_ok=True)

    tok_stu = AutoTokenizer.from_pretrained(args.m2_base, trust_remote_code=True)
    if tok_stu.pad_token_id is None:
        tok_stu.pad_token_id = tok_stu.eos_token_id[0] if isinstance(tok_stu.eos_token_id, (list, tuple)) else tok_stu.eos_token_id
    tok_stu.truncation_side = "left"
    pad_stu = int(tok_stu.pad_token_id)
    eos_stu = int(tok_stu.eos_token_id[0] if isinstance(tok_stu.eos_token_id, (list, tuple)) else tok_stu.eos_token_id)

    tok_tea_kw: dict[str, Any] = {"trust_remote_code": True}
    if args.m1_revision is not None:
        tok_tea_kw["revision"] = args.m1_revision
    tok_tea = AutoTokenizer.from_pretrained(args.m1_base, **tok_tea_kw)
    raw_tea_eos = tok_tea.eos_token_id
    tea_eos_scalar = int(raw_tea_eos[0]) if isinstance(raw_tea_eos, (list, tuple)) else (int(raw_tea_eos) if raw_tea_eos is not None else 0)
    if tok_tea.pad_token_id is None:
        tok_tea.pad_token_id = tea_eos_scalar
    pad_tea = int(tok_tea.pad_token_id)

    stu_pieces = build_vocab_piece_table(tok_stu)
    tea_pieces = build_vocab_piece_table(tok_tea)
    stu_to_tea = build_student_to_teacher_id_tensor(
        tok_stu, tok_tea, student_pieces=stu_pieces, teacher_pieces=tea_pieces
    )

    if args.device.startswith("cuda") and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    ad_pts_by_seed: dict[int, Path] = {}
    step_logs_by_seed: dict[int, list[dict[str, Any]]] = {}
    compute_by_seed: dict[int, dict[str, Any]] = {}
    seeds_needing_train: list[int] = []
    for cur_seed in pending_seeds:
        cand_pt = ad_dir / f"online_ct_opd_{args.scale.lower()}_s{cur_seed}.pt"
        if cand_pt.exists():
            print(f"[Online CT-OPD s{cur_seed}] Reusing saved adapter {cand_pt} (0 training steps needed)", flush=True)
            ad_pts_by_seed[cur_seed] = cand_pt
            step_logs_by_seed[cur_seed] = []
            compute_by_seed[cur_seed] = {"reused_adapter": str(cand_pt)}
        else:
            seeds_needing_train.append(cur_seed)

    if seeds_needing_train:
        student = load_text_causal_lm(args.m2_base, device=args.device, dtype=torch.bfloat16)
        for p in student.parameters():
            p.requires_grad = False
        adapters = attach_rank_adapters(student, rank=args.lora_rank)
        trainable = [p for ad in adapters.values() for p in (ad.lora_A, ad.lora_B)]
    else:
        student = None
        adapters = {}
        trainable = []
    gpu_prof = get_gpu_profile()
    is_14b_tea = any(x in args.m1_base.lower() for x in ("14b", "32b", "70b"))
    tea_bs = (12 if is_14b_tea else 16) if gpu_prof.is_80gb_class else (4 if is_14b_tea else 8)
    tea_chunk = 2048 if (gpu_prof.is_80gb_class and len(tok_tea) <= 160000) else (512 if gpu_prof.is_80gb_class else 256)
    gen_chunk = 32 if gpu_prof.is_80gb_class else 8
    micro_bs = 16 if gpu_prof.is_80gb_class else 2
    max_prompt_len = 1280 if args.prompt_mode == "math_4shot" else 768

    # On 80GB GPUs with <=8B teachers + >=55GB RAM, prefer ram_offload + colocated vLLM rollouts (~4x faster
    # than keeping teachers in VRAM and running slow HF generate(), e.g. 18_ct_opd_olmo_to_qwen3_8b!).
    can_vllm_if_offloaded, _ = can_colocate_vllm_rollouts(
        args.m2_base, args.lora_rank, has_teachers_in_vram=False, profile=gpu_prof
    )
    teacher_mode = "disk"
    m1_base_mdl, m1_rl_mdl = None, None
    m1_base_offload, m1_rl_offload = None, None
    if not seeds_needing_train:
        teacher_mode = "skipped_resume"
    elif gpu_prof.is_80gb_class and not is_14b_tea and not (can_vllm_if_offloaded and gpu_prof.host_ram_gb >= 55.0):
        teacher_mode = "gpu"
        m1_base_mdl = load_text_causal_lm(args.m1_base, revision=args.m1_revision, device=args.device, dtype=torch.bfloat16)
        m1_rl_mdl = load_text_causal_lm(args.m1_rl, revision=None, device=args.device, dtype=torch.bfloat16)
        m1_base_mdl.eval()
        m1_rl_mdl.eval()
    elif gpu_prof.host_ram_gb >= (72.0 if is_14b_tea else 40.0):
        teacher_mode = "ram_offload"
        m1_base_mdl = load_text_causal_lm(args.m1_base, revision=args.m1_revision, device="cpu", dtype=torch.bfloat16)
        m1_rl_mdl = load_text_causal_lm(args.m1_rl, revision=None, device="cpu", dtype=torch.bfloat16)
        m1_base_mdl.eval()
        m1_rl_mdl.eval()
        m1_base_offload = PinnedReadOnlyOffload(m1_base_mdl, device=args.device)
        m1_rl_offload = PinnedReadOnlyOffload(m1_rl_mdl, device=args.device)
    print(f"[Online CT-OPD] Teacher mode: {teacher_mode} (GPU={gpu_prof.gpu_total_gb:.0f}GB, RAM={gpu_prof.host_ram_gb:.0f}GB)", flush=True)

    # Optional colocated vLLM rollout engine on 80GB GPUs when teachers are offloaded to RAM
    vllm_rollout_engine: ColocatedVLLMRolloutEngine | None = None
    auto_vllm_ok, auto_vllm_util = can_colocate_vllm_rollouts(
        args.m2_base, args.lora_rank, has_teachers_in_vram=(teacher_mode == "gpu"), profile=gpu_prof
    )
    if auto_vllm_ok and is_14b_tea and gpu_prof.is_80gb_class:
        # 32 rollouts x 512 tok only needs ~2GB KV; capping to 0.26 (~20.8GB) leaves 59GB so 8B student (16GB)
        # + 14B teacher (29GB) fit simultaneously with ZERO per-step student CPU offload across all 60 steps!
        auto_vllm_util = min(auto_vllm_util, 0.26)
    if seeds_needing_train and auto_vllm_ok:
        try:
            vllm_rollout_engine = ColocatedVLLMRolloutEngine(
                args.m2_base,
                max_lora_rank=args.lora_rank,
                max_prompt_len=max_prompt_len,
                max_new_tokens=args.max_new_tokens,
                gpu_memory_utilization=auto_vllm_util,
                seed=seeds_needing_train[0],
            )
            print(f"[Online CT-OPD] Colocated vLLM LoRA rollout engine ACTIVE (util={auto_vllm_util:.2f})", flush=True)
        except Exception as e:
            print(f"[Online CT-OPD] Colocated vLLM fallback to HF generate ({e})", flush=True)
            vllm_rollout_engine = None

    # On 80GB: with vLLM capped to 0.26 (21GB) when is_14b_tea=True, student (16GB) + 14B teacher (29GB) + vLLM (21GB) = 66GB < 80GB!
    need_student_offload = not gpu_prof.is_80gb_class
    student_frozen_offload: PinnedReadOnlyOffload | None = None
    if student is not None and need_student_offload and gpu_prof.host_ram_gb >= 110.0:
        student_frozen_offload = PinnedReadOnlyOffload(student, device=args.device, frozen_only=True)
        student_frozen_offload.load_to_gpu()
    if student is not None and not getattr(student, "_rlvr_irg", False) and hasattr(student, "enable_input_require_grads"):
        student.enable_input_require_grads()
        student._rlvr_irg = True
    hf_merge_cache: dict[str, torch.Tensor] = {}

    import contextlib

    backbone = None
    lm_head = None
    with contextlib.ExitStack() as rollout_stack:
        if vllm_rollout_engine is not None:
            rollout_stack.enter_context(vllm_rollout_engine)

        for cur_seed in seeds_needing_train:
            torch.manual_seed(cur_seed)
            np.random.seed(cur_seed)
            for ad in adapters.values():
                ad.reset_adapter()
                ad.scale = 1.0
            if not need_student_offload and args.device.startswith("cuda") and torch.cuda.is_available():
                try:
                    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0, fused=True)
                except (TypeError, RuntimeError):
                    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0)
            else:
                opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0)

            raw_pool = load_math_train_pool(seed=cur_seed)
            if args.prompt_mode == "math_4shot":
                train_prompts = [
                    format_math_prompt(
                        p.split("Problem: ", 1)[1].rsplit("\n\nSolution:", 1)[0], prompt_mode="math_4shot"
                    )
                    for p, _ in raw_pool
                ]
            else:
                train_prompts = [p for p, _ in raw_pool]

            tracker = ComputeTracker(
                run_id=f"online_ct_opd_{args.scale.lower()}_s{cur_seed}",
                method="online_ct_opd",
                scale=args.scale,
                n_gpus=1,
            )
            step_logs: list[dict[str, Any]] = []
            pool_idx = 0
            t_train_start = time.time()

            with tracker.stage("online_train"):
                for step in range(1, args.steps + 1):
                    ts = time.time()
                    batch_p = [train_prompts[(pool_idx + i) % len(train_prompts)] for i in range(args.prompts_per_step)]
                    pool_idx += args.prompts_per_step
                    flat_p = [p for p in batch_p for _ in range(args.group_size)]

                    # 1. On-policy student rollouts (colocated vLLM on 80GB or early-stop HF generate)
                    if vllm_rollout_engine is not None:
                        seqs = vllm_rollout_engine.generate_rollouts(
                            batch_p,
                            adapters,
                            group_size=args.group_size,
                            max_new_tokens=args.max_new_tokens,
                            temperature=0.8,
                            top_p=0.95,
                            stop_strings=BASE_MATH_STOPS,
                            step_seed=cur_seed + step * 1009,
                        )
                    else:
                        student.eval()
                        if hasattr(student, "gradient_checkpointing_disable"):
                            student.gradient_checkpointing_disable()
                        _set_use_cache_all(student, True)
                        tok_stu.padding_side = "left"
                        seqs = []
                        with TemporarilyMergedLoRA(adapters, cached_base_cpu=hf_merge_cache), torch.inference_mode():
                            for gst in range(0, len(flat_p), gen_chunk):
                                enc = tok_stu(
                                    flat_p[gst : gst + gen_chunk],
                                    return_tensors="pt",
                                    padding=True,
                                    truncation=True,
                                    max_length=max_prompt_len,
                                ).to(args.device)
                                in_len = int(enc["input_ids"].shape[1])
                                gen_kw: dict[str, Any] = {
                                    "max_new_tokens": args.max_new_tokens,
                                    "do_sample": True,
                                    "temperature": 0.8,
                                    "top_p": 0.95,
                                    "use_cache": True,
                                    "pad_token_id": pad_stu,
                                    "eos_token_id": eos_stu,
                                    "logits_to_keep": 1,
                                    "stopping_criteria": StoppingCriteriaList(
                                        [
                                            BatchStopStringsCriteria(
                                                tok_stu, BASE_MATH_STOPS, prompt_len=in_len, eos_token_id=eos_stu, check_every=16
                                            )
                                        ]
                                    ),
                                }
                                try:
                                    out = student.generate(**enc, **gen_kw)
                                except TypeError:
                                    gen_kw.pop("logits_to_keep", None)
                                    out = student.generate(**enc, **gen_kw)
                                for ri in range(out.shape[0]):
                                    p_ids = enc["input_ids"][ri][enc["attention_mask"][ri].bool()].tolist()
                                    raw_g = out[ri, in_len:].tolist()
                                    if eos_stu in raw_g:
                                        raw_g = raw_g[: raw_g.index(eos_stu) + 1]
                                    while len(raw_g) > 1 and raw_g[-1] == pad_stu and pad_stu != eos_stu:
                                        raw_g.pop()
                                    raw_t = torch.tensor(raw_g if raw_g else [eos_stu], dtype=torch.long)
                                    g_len, _ = _truncate_at_stop_strings(tok_stu, raw_t, BASE_MATH_STOPS)
                                    g_ids = raw_t[:g_len].tolist() or [eos_stu]
                                    seqs.append(
                                        {
                                            "ids": torch.tensor(p_ids + g_ids, dtype=torch.long),
                                            "p_len": len(p_ids),
                                            "g_len": len(g_ids),
                                        }
                                    )
                                del enc, out
                        tok_stu.padding_side = "right"
                        _set_use_cache_all(student, False)

                    # 2. Extract student top-K candidate IDs + frozen ref log-probs on S_t (scale=0.0)
                    student.eval()
                    backbone, lm_head = resolve_text_backbone_and_lm_head(student)
                    for ad in adapters.values():
                        ad.scale = 0.0
                    aligned_slots: list[dict[str, Any] | None] = [None] * len(seqs)
                    stu_order = sorted(range(len(seqs)), key=lambda i: int(seqs[i]["ids"].shape[0]))
                    with torch.inference_mode():
                        stu_score_bs = 16 if gpu_prof.is_80gb_class else 8
                        for st in range(0, len(stu_order), stu_score_bs):
                            b_ix = stu_order[st : st + stu_score_bs]
                            b_s = [seqs[i] for i in b_ix]
                            ml = max(int(s["ids"].shape[0]) for s in b_s)
                            inp_cpu = torch.full((len(b_s), ml), pad_stu, dtype=torch.long)
                            msk_cpu = torch.zeros((len(b_s), ml), dtype=torch.long)
                            rmsk_cpu = torch.zeros((len(b_s), ml - 1), dtype=torch.bool)
                            for bi, s in enumerate(b_s):
                                l = int(s["ids"].shape[0])
                                inp_cpu[bi, :l] = s["ids"]
                                msk_cpu[bi, :l] = 1
                                rmsk_cpu[bi, s["p_len"] - 1 : s["p_len"] - 1 + s["g_len"]] = True
                            h = backbone(
                                input_ids=inp_cpu.to(args.device, non_blocking=True),
                                attention_mask=msk_cpu.to(args.device, non_blocking=True),
                                use_cache=False,
                            ).last_hidden_state
                            rh = h[:, :-1, :][rmsk_cpu.to(args.device, non_blocking=True)]
                            del h

                            cids_list, clgs_list = [], []
                            for cs in range(0, int(rh.shape[0]), tea_chunk):
                                lg = lm_head(rh[cs : cs + tea_chunk]).float()
                                vals, tids = torch.topk(lg, k=min(args.top_k, int(lg.shape[-1])), dim=-1)
                                cids_list.append(tids.cpu())
                                clgs_list.append(vals.cpu())
                                del lg
                            del rh
                            flat_cids = torch.cat(cids_list, dim=0)
                            flat_clgs = torch.cat(clgs_list, dim=0)

                            off = 0
                            for s_i, s in zip(b_ix, b_s):
                                gl = int(s["g_len"])
                                c_stu = flat_cids[off : off + gl]
                                c_lgs = flat_clgs[off : off + gl]
                                off += gl
                                al = align_sequence_byte_boundaries(
                                    tok_stu,
                                    tok_tea,
                                    s["ids"].tolist(),
                                    int(s["p_len"]),
                                    gl,
                                    student_pieces=stu_pieces,
                                    teacher_pieces=tea_pieces,
                                )
                                c_tea, v_cand = _dedup_topk_teacher_ids(c_stu, stu_to_tea)
                                v_tok = (al["teacher_pos"] >= 0) & (v_cand.sum(dim=-1) >= 2)
                                lp_ref_s = F.log_softmax(c_lgs.masked_fill(~v_cand, -1e9), dim=-1).masked_fill(~v_cand, 0.0)
                                aligned_slots[s_i] = {
                                    "teacher_ids": al["teacher_ids"],
                                    "teacher_pos": al["teacher_pos"],
                                    "cand_stu": c_stu,
                                    "cand_tea": c_tea,
                                    "valid_cand": v_cand,
                                    "valid_tok": v_tok,
                                    "lp_ref_s": lp_ref_s,
                                }
                    aligned_items: list[dict[str, Any]] = [it for it in aligned_slots if it is not None]
                    if len(aligned_items) != len(seqs):
                        raise RuntimeError("CT-OPD student scoring left a rollout unscored")

                    # 3. Teacher scoring (GPU-resident, Pinned RAM offload ~1s, or disk fallback)
                    if need_student_offload:
                        _move_optimizer_state(opt, "cpu")
                        if student_frozen_offload is not None:
                            student_frozen_offload.offload_to_cpu()
                            for ad in adapters.values():
                                ad.lora_A.data = ad.lora_A.data.to("cpu")
                                ad.lora_B.data = ad.lora_B.data.to("cpu")
                        else:
                            student.to("cpu")
                        _cleanup_gpu()
                    if teacher_mode == "gpu":
                        lp_m1_base = _score_loaded_teacher_shared_support(
                            m1_base_mdl, aligned_items, pad_token_id=pad_tea, batch_size=tea_bs, logit_chunk_tokens=tea_chunk, device=args.device
                        )
                        lp_m1_rl = _score_loaded_teacher_shared_support(
                            m1_rl_mdl, aligned_items, pad_token_id=pad_tea, batch_size=tea_bs, logit_chunk_tokens=tea_chunk, device=args.device
                        )
                    elif teacher_mode == "ram_offload":
                        with m1_base_offload:
                            lp_m1_base = _score_loaded_teacher_shared_support(
                                m1_base_mdl, aligned_items, pad_token_id=pad_tea, batch_size=tea_bs, logit_chunk_tokens=tea_chunk, device=args.device
                            )
                        with m1_rl_offload:
                            lp_m1_rl = _score_loaded_teacher_shared_support(
                                m1_rl_mdl, aligned_items, pad_token_id=pad_tea, batch_size=tea_bs, logit_chunk_tokens=tea_chunk, device=args.device
                            )
                    else:
                        lp_m1_base = _score_teacher_shared_support_batch(
                            args.m1_base,
                            aligned_items,
                            revision=args.m1_revision,
                            pad_token_id=pad_tea,
                            batch_size=tea_bs,
                            logit_chunk_tokens=tea_chunk,
                            device=args.device,
                        )
                        lp_m1_rl = _score_teacher_shared_support_batch(
                            args.m1_rl,
                            aligned_items,
                            revision=None,
                            pad_token_id=pad_tea,
                            batch_size=tea_bs,
                            logit_chunk_tokens=tea_chunk,
                            device=args.device,
                        )

                    # Build exact Proposition-2 target distributions on S_t
                    target_probs_list: list[torch.Tensor] = []
                    total_valid_toks = 0
                    for it, lpb, lpr in zip(aligned_items, lp_m1_base, lp_m1_rl):
                        vc = it["valid_cand"]
                        d_rl = torch.clamp(lpr - lpb, -args.clip_val, args.clip_val).masked_fill(~vc, 0.0)
                        tgt_logits = (it["lp_ref_s"] + d_rl).masked_fill(~vc, -1e9)
                        p_tgt = F.softmax(tgt_logits, dim=-1).masked_fill(~vc, 0.0)
                        target_probs_list.append(p_tgt)
                        total_valid_toks += int(it["valid_tok"].sum().item())

                    # 4. Bring student & AdamW back to GPU (if offloaded) and run length-sorted micro-batched CT-OPD update
                    if need_student_offload:
                        if student_frozen_offload is not None:
                            student_frozen_offload.load_to_gpu()
                            for ad in adapters.values():
                                ad.lora_A.data = ad.lora_A.data.to(args.device, non_blocking=True)
                                ad.lora_B.data = ad.lora_B.data.to(args.device, non_blocking=True)
                        else:
                            student.to(args.device)
                        _move_optimizer_state(opt, args.device)
                    for ad in adapters.values():
                        ad.scale = 1.0
                    _set_use_cache_all(student, False)
                    student.gradient_checkpointing_enable()
                    student.train()
                    backbone, lm_head = resolve_text_backbone_and_lm_head(student)
                    opt.zero_grad(set_to_none=True)

                    order = sorted(range(len(seqs)), key=lambda i: int(seqs[i]["ids"].shape[0]), reverse=True)
                    step_loss = 0.0
                    denom = float(max(1, total_valid_toks))

                    for mst in range(0, len(order), micro_bs):
                        mb_i = order[mst : mst + micro_bs]
                        vt_cpu = torch.cat([aligned_items[i]["valid_tok"] for i in mb_i], dim=0)
                        if not vt_cpu.any():
                            continue
                        mb_s = [seqs[i] for i in mb_i]
                        ml = max(int(s["ids"].shape[0]) for s in mb_s)
                        inp_cpu = torch.full((len(mb_s), ml), pad_stu, dtype=torch.long)
                        msk_cpu = torch.zeros((len(mb_s), ml), dtype=torch.long)
                        rmsk_cpu = torch.zeros((len(mb_s), ml - 1), dtype=torch.bool)
                        for bi, s in enumerate(mb_s):
                            l = int(s["ids"].shape[0])
                            inp_cpu[bi, :l] = s["ids"]
                            msk_cpu[bi, :l] = 1
                            rmsk_cpu[bi, s["p_len"] - 1 : s["p_len"] - 1 + s["g_len"]] = True

                        h = backbone(
                            input_ids=inp_cpu.to(args.device, non_blocking=True),
                            attention_mask=msk_cpu.to(args.device, non_blocking=True),
                            use_cache=False,
                        ).last_hidden_state
                        rh = h[:, :-1, :][rmsk_cpu.to(args.device, non_blocking=True)]
                        del h

                        sel_h = rh[vt_cpu.to(args.device, non_blocking=True)]
                        del rh

                        c_stu_v = torch.cat([aligned_items[i]["cand_stu"] for i in mb_i], dim=0)[vt_cpu].to(args.device, non_blocking=True)
                        v_cand_v = torch.cat([aligned_items[i]["valid_cand"] for i in mb_i], dim=0)[vt_cpu].to(args.device, non_blocking=True)
                        p_tgt_v = torch.cat([target_probs_list[i] for i in mb_i], dim=0)[vt_cpu].to(args.device, non_blocking=True)
                        lp_ref_v = torch.cat([aligned_items[i]["lp_ref_s"] for i in mb_i], dim=0)[vt_cpu].to(args.device, non_blocking=True)

                        uniq_ids, inv_idx = torch.unique(c_stu_v, return_inverse=True)
                        v_stu_lm = int(lm_head.weight.shape[0])
                        has_bias_s = getattr(lm_head, "bias", None) is not None
                        if int(uniq_ids.numel()) <= int(0.25 * v_stu_lm):
                            sub_w = lm_head.weight.index_select(0, uniq_ids)
                            if sub_w.dtype != sel_h.dtype:
                                sub_w = sub_w.to(sel_h.dtype)
                            sub_b = lm_head.bias.index_select(0, uniq_ids) if has_bias_s else None
                            if sub_b is not None and sub_b.dtype != sel_h.dtype:
                                sub_b = sub_b.to(sel_h.dtype)
                            lg_s = F.linear(sel_h, sub_w, sub_b).float().gather(-1, inv_idx).masked_fill(~v_cand_v, -1e9)
                        else:
                            w_full = lm_head.weight if lm_head.weight.dtype == sel_h.dtype else lm_head.weight.to(sel_h.dtype)
                            b_full = (
                                (lm_head.bias if lm_head.bias.dtype == sel_h.dtype else lm_head.bias.to(sel_h.dtype))
                                if has_bias_s
                                else None
                            )
                            lg_s = F.linear(sel_h, w_full, b_full).float().gather(-1, c_stu_v).masked_fill(~v_cand_v, -1e9)
                        lp_s = F.log_softmax(lg_s, dim=-1)

                        kl_tgt = (p_tgt_v * (torch.log(p_tgt_v.clamp(min=1e-8)) - lp_s)).masked_fill(~v_cand_v, 0.0).sum(dim=-1)
                        if args.kl_coef > 0.0:
                            p_ref_v = lp_ref_v.exp().masked_fill(~v_cand_v, 0.0)
                            kl_ref = (p_ref_v * (lp_ref_v - lp_s)).masked_fill(~v_cand_v, 0.0).sum(dim=-1)
                            tok_loss = kl_tgt + args.kl_coef * kl_ref
                        else:
                            tok_loss = kl_tgt

                        mb_loss = tok_loss.sum() / denom
                        mb_loss.backward()
                        step_loss += float(mb_loss.item())
                        del sel_h, lg_s, lp_s, kl_tgt, tok_loss, mb_loss

                    if total_valid_toks > 0:
                        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                        opt.step()
                    opt.zero_grad(set_to_none=True)

                    step_rec = {
                        "step": step,
                        "loss": round(step_loss, 5),
                        "valid_aligned_toks": total_valid_toks,
                        "step_sec": round(time.time() - ts, 2),
                        "elapsed_sec": round(time.time() - t_train_start, 2),
                    }
                    step_logs.append(step_rec)
                    print(f"[Online CT-OPD s{cur_seed} {step}/{args.steps}] {step_rec}", flush=True)

            ad_pt = ad_dir / f"online_ct_opd_{args.scale.lower()}_s{cur_seed}.pt"
            save_rank_adapters(adapters, ad_pt, dtype=torch.bfloat16)
            ad_pts_by_seed[cur_seed] = ad_pt
            step_logs_by_seed[cur_seed] = step_logs
            compute_by_seed[cur_seed] = tracker.summary()
            tracker.append_ledger(args.ledger)
            del opt

    hf_merge_cache.clear()
    del student, backbone, lm_head, adapters, trainable, m1_base_mdl, m1_rl_mdl, m1_base_offload, m1_rl_offload, student_frozen_offload, vllm_rollout_engine
    _cleanup_gpu()

    # 5. Evaluate ALL pending seeds' Online CT-OPD adapters in ONE pipelined vLLM session (crash-safe save per seed!)
    base_rec_len = recommend_max_model_len(args.suites, model_id=args.m2_base)
    eval_max_len = max(3072, base_rec_len) if args.prompt_mode == "math_4shot" else base_rec_len
    eval_variants = [(f"s{s}__online_ct_opd", [AdapterSpec(path=str(ad_pts_by_seed[s]), scale=1.0)], s) for s in pending_seeds]
    seed_by_vn = {f"s{s}__online_ct_opd": s for s in pending_seeds}

    def _on_ct_done(vn: str, vb: dict[str, Any]) -> None:
        s = seed_by_vn[vn]
        payload = {
            "method": "online_ct_opd",
            "scale": args.scale,
            "seed": s,
            "m1_base": args.m1_base,
            "m1_rl": args.m1_rl,
            "m2_base": args.m2_base,
            "prompt_mode": args.prompt_mode,
            "steps": args.steps,
            "lora_rank": args.lora_rank,
            "adapter_path": str(ad_pts_by_seed[s]),
            "step_logs": step_logs_by_seed[s],
            "compute": compute_by_seed[s],
            "variants": {"online_ct_opd": vb},
        }
        op = _out_path_for(s)
        atomic_write_json(op, payload)
        print(f"[Online CT-OPD s{s}] Saved results -> {op}", flush=True)

    evaluate_variants_single_vllm_session(
        base_model=args.m2_base,
        variants=eval_variants,
        suites=args.suites,
        prompt_mode=args.prompt_mode,
        seed=pending_seeds[0],
        max_model_len=eval_max_len,
        max_lora_rank=max(64, args.lora_rank),
        max_loras=max(1, len(eval_variants)),
        on_variant_done=_on_ct_done,
        release_gpu_when_generated=True,
    )


if __name__ == "__main__":
    main()
