#!/usr/bin/env python3
"""Step 17 — Same-Format Multi-Domain Functional Composition & Proposition 3 Audit (Phase 6).

Compiles Math and Code Rank-1 adapters onto a shared target base model (OLMo-3-7B@main or Qwen3-8B-Base)
under both `Fork` (ForkCompile-Default) and `AllTok` (AllTok + raw Delta_RL), then evaluates direct
additive weight composition W_2 + DeltaW_math + DeltaW_code (zero joint training, zero verifiers):
  1. Single-session multi-LoRA vLLM evaluation of all 7 variants (`base`, `fork_math`, `fork_code`,
     `fork_composed`, `alltok_math`, `alltok_code`, `alltok_composed`) on MATH-500, HumanEval+,
     MBPP+, and MMLU-500.
  2. Direct Proposition 3 verification on 120 Math rollouts + 120 Code rollouts in ONE model load:
       - Functional KL drift D_KL(pi_A(.|x_{<t}) || pi_{A+B}(.|x_{<t})) separately on Domain-A
         bottom-80% routine tokens vs top-20% decision forks.
       - Logit perturbation ||Delta z_B(x_{<t})||_2 and ||Delta z_B(x_{<t})||_inf separately on
         routine-80% vs fork-20% tokens.
       - Weight-space Frobenius matrix cosine similarity <DeltaW_A, DeltaW_B>_F / (||A||_F ||B||_F).
"""

from __future__ import annotations

import argparse
import gc
import os
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.compiler.default_recipe import DEFAULT_CONFIG, compile_fork_default_multiseed
from src.compiler.offline_compiler import (
    fit_rank_adapter_kl,
    load_text_causal_lm,
    resolve_text_backbone_and_lm_head,
)
from src.compiler.rank_adapter import attach_rank_adapters
from src.compiler.targets import build_target_probs
from src.eval_harness.gpu_profile import get_gpu_profile, is_14b_plus_model, is_mid_7b_9b_model
from src.eval_harness.model_loader import AdapterSpec
from src.eval_harness.runner import (
    atomic_update_json,
    atomic_write_json,
    evaluate_variants_single_vllm_session,
    slice_variant_shard,
)


def _cleanup_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        if hasattr(torch.cuda, "ipc_collect"):
            torch.cuda.ipc_collect()


def _is_mid_or_large(model_id: str) -> bool:
    return is_mid_7b_9b_model(model_id) or is_14b_plus_model(model_id)


def _is_14b_or_larger(model_id: str) -> bool:
    return is_14b_plus_model(model_id)


def compute_adapter_matrix_cosine(path_a: Path, path_b: Path) -> dict[str, float]:
    """Exact weight-space Frobenius cosine similarity between two Rank-r LoRA adapters without forming d_out x d_in."""
    sa = torch.load(path_a, map_location="cpu", weights_only=True)
    sb = torch.load(path_b, map_location="cpu", weights_only=True)
    common = sorted(set(sa.keys()) & set(sb.keys()))
    inner = 0.0
    norm_a_sq = 0.0
    norm_b_sq = 0.0
    for k in common:
        Aa, Ba = sa[k]["lora_A"].float(), sa[k]["lora_B"].float()
        Ab, Bb = sb[k]["lora_A"].float(), sb[k]["lora_B"].float()
        inner += float(((Bb.T @ Ba) * (Aa @ Ab.T)).sum().item())
        norm_a_sq += float(((Ba.T @ Ba) * (Aa @ Aa.T)).sum().item())
        norm_b_sq += float(((Bb.T @ Bb) * (Ab @ Ab.T)).sum().item())
    denom = max(1e-12, float(np.sqrt(max(0.0, norm_a_sq)) * np.sqrt(max(0.0, norm_b_sq))))
    return {
        "n_modules": len(common),
        "frobenius_norm_a": round(float(np.sqrt(max(0.0, norm_a_sq))), 6),
        "frobenius_norm_b": round(float(np.sqrt(max(0.0, norm_b_sq))), 6),
        "matrix_cosine": round(inner / denom, 6),
    }


def _compile_alltok_from_r1_cache(
    *,
    m2_base: str,
    m2_revision: str | None,
    cache_r1_path: Path,
    save_path: Path,
    shared_vocab: int,
    pad_token_id: int,
    micro_batch_size: int,
    grad_checkpointing: bool,
    seed: int,
    device: str,
) -> dict[str, Any]:
    """Fit an AllTok + raw Delta_RL Rank-1 adapter on the EXACT same Round-1 cached logits as Fork."""
    if save_path.exists():
        return {"reused": str(save_path)}
    obj = torch.load(cache_r1_path, map_location="cpu", weights_only=False)
    seqs = obj["seqs"]
    targets, stats = build_target_probs(
        seqs,
        shift_mode="raw_rl",
        mask_mode="alltok",
        fork_frac=1.0,
        clip_val=DEFAULT_CONFIG.clip_val,
        seed=seed,
    )
    student = load_text_causal_lm(m2_base, revision=m2_revision, device=device, dtype=torch.bfloat16)
    for p in student.parameters():
        p.requires_grad = False
    adapters = attach_rank_adapters(student, rank=1)
    fit = fit_rank_adapter_kl(
        student,
        adapters,
        seqs,
        targets,
        shared_vocab=shared_vocab,
        pad_token_id=pad_token_id,
        epochs=DEFAULT_CONFIG.epochs_r1,
        batch_size=DEFAULT_CONFIG.batch_size,
        micro_batch_size=micro_batch_size,
        lr=DEFAULT_CONFIG.base_lr,
        eta_min=DEFAULT_CONFIG.eta_min,
        grad_clip=DEFAULT_CONFIG.grad_clip,
        grad_checkpointing=grad_checkpointing,
        seed=seed,
        device=device,
        save_path=save_path,
        warm_start=False,
        auto_lr=True,
        ref_key="lp_m2",
        warmup_frac=DEFAULT_CONFIG.warmup_frac,
        restore_best_epoch=True,
    )
    del student, adapters
    _cleanup_gpu()
    return {"mask_stats": stats, "fit": fit}


def _apply_composed_delta_inplace(
    adapters: dict[str, Any],
    base_weights_cpu: dict[str, torch.Tensor],
    adapter_paths: Sequence[Path],
    device: str,
) -> None:
    """Merge 0, 1, or 2 Rank-1 adapters directly into wrapped base weights (exact & zero LoRA overhead)."""
    states = [torch.load(p, map_location="cpu", weights_only=True) for p in adapter_paths]
    with torch.no_grad():
        for name, mod in adapters.items():
            w = base_weights_cpu[name].to(device=device, dtype=torch.float32)
            for st in states:
                if name in st:
                    a = st[name]["lora_A"].to(device=device, dtype=torch.float32)
                    b = st[name]["lora_B"].to(device=device, dtype=torch.float32)
                    w.add_(b @ a)
            mod.base.weight.data.copy_(w.to(mod.base.weight.dtype))
            mod.scale = 0.0


@torch.inference_mode()
def measure_all_prop3_interferences_single_load(
    *,
    m2_base: str,
    m2_revision: str | None,
    math_seqs: Sequence[dict[str, Any]],
    code_seqs: Sequence[dict[str, Any]],
    pad_token_id: int,
    fork_math_pt: Path,
    fork_code_pt: Path,
    alltok_math_pt: Path,
    alltok_code_pt: Path,
    fork_frac: float = 0.20,
    logit_chunk_tokens: int = 128,
    device: str = "cuda",
    preloaded_state: tuple[Any, dict[str, Any], dict[str, torch.Tensor]] | None = None,
) -> dict[str, Any]:
    """Run all 4 Proposition 3 functional interference audits in ONE single student model load (~3.5x faster)."""
    gpu_prof = get_gpu_profile()
    batch_size = (16 if gpu_prof.is_80gb_class else 4) if _is_14b_or_larger(m2_base) else (24 if gpu_prof.is_80gb_class else 8)
    eff_chunk = 2048 if gpu_prof.is_80gb_class else max(256, int(logit_chunk_tokens))
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    owns_model = preloaded_state is None
    if preloaded_state is not None:
        mdl, adapters, base_cpu = preloaded_state
    else:
        mdl = load_text_causal_lm(m2_base, revision=m2_revision, device=device, dtype=torch.bfloat16)
        adapters = attach_rank_adapters(mdl, rank=1)
        base_cpu = {name: mod.base.weight.detach().cpu().clone() for name, mod in adapters.items()}
    mdl.eval()
    backbone, lm_head = resolve_text_backbone_and_lm_head(mdl)

    def _collect_resp_hidden(sub_seqs: Sequence[dict[str, Any]], order: list[int]) -> list[torch.Tensor]:
        out_h: list[torch.Tensor] = []
        for st in range(0, len(order), batch_size):
            b_seqs = [sub_seqs[i] for i in order[st : st + batch_size]]
            ml = max(int(len(s["ids"])) for s in b_seqs)
            inp_cpu = torch.full((len(b_seqs), ml), pad_token_id, dtype=torch.long)
            msk_cpu = torch.zeros((len(b_seqs), ml), dtype=torch.long)
            rmsk_cpu = torch.zeros((len(b_seqs), ml - 1), dtype=torch.bool)
            for bi, s in enumerate(b_seqs):
                ids = s["ids"].cpu().to(torch.long) if isinstance(s["ids"], torch.Tensor) else torch.tensor(s["ids"], dtype=torch.long)
                l_tot = int(ids.shape[0])
                p_len, g_len = int(s["p_len"]), int(s["g_len"])
                inp_cpu[bi, :l_tot] = ids
                msk_cpu[bi, :l_tot] = 1
                rmsk_cpu[bi, p_len - 1 : p_len - 1 + g_len] = True
            inp = inp_cpu.to(device, non_blocking=True)
            msk = msk_cpu.to(device, non_blocking=True)
            rmsk = rmsk_cpu.to(device, non_blocking=True)
            h = backbone(input_ids=inp, attention_mask=msk, use_cache=False).last_hidden_state
            out_h.append(h[:, :-1, :][rmsk].cpu())
            del h, inp, msk, rmsk
        return out_h

    def _compute_base_entropy(sub_seqs: Sequence[dict[str, Any]], order: list[int]) -> np.ndarray:
        # Reuse cached ent_m2 directly when available (skips 2 of 6 full 152k passes -> 1.5x faster, bit-for-bit exact!)
        if all("ent_m2" in s for s in sub_seqs):
            return np.concatenate([sub_seqs[i]["ent_m2"].float().cpu().numpy() for i in order])
        _apply_composed_delta_inplace(adapters, base_cpu, [], device)
        h_list = _collect_resp_hidden(sub_seqs, order)
        ent_chunks: list[np.ndarray] = []
        for hb in h_list:
            n_tok = int(hb.shape[0])
            for cs in range(0, n_tok, eff_chunk):
                ce = min(cs + eff_chunk, n_tok)
                lg = lm_head(hb[cs:ce].to(device)).float()
                lz = torch.logsumexp(lg, dim=-1, keepdim=True)
                p = (lg - lz).exp()
                ent = (lz.squeeze(-1) - (p * lg).sum(dim=-1)).clamp(min=0.0)
                ent_chunks.append(ent.cpu().numpy())
                del lg, lz, p, ent
        del h_list
        return np.concatenate(ent_chunks)

    def _compare_pair(
        sub_seqs: Sequence[dict[str, Any]],
        order: list[int],
        ent_base: np.ndarray,
        adapter_a: Path,
        adapter_b: Path,
    ) -> dict[str, Any]:
        _apply_composed_delta_inplace(adapters, base_cpu, [adapter_a], device)
        h_a_list = _collect_resp_hidden(sub_seqs, order)
        _apply_composed_delta_inplace(adapters, base_cpu, [adapter_a, adapter_b], device)
        h_ab_list = _collect_resp_hidden(sub_seqs, order)

        kl_chunks: list[np.ndarray] = []
        dz_l2_chunks: list[np.ndarray] = []
        dz_linf_chunks: list[np.ndarray] = []
        for ha, hab in zip(h_a_list, h_ab_list):
            n_tok = int(ha.shape[0])
            for cs in range(0, n_tok, eff_chunk):
                ce = min(cs + eff_chunk, n_tok)
                za = lm_head(ha[cs:ce].to(device)).float()
                zab = lm_head(hab[cs:ce].to(device)).float()
                dz = (zab - za) - (zab - za).mean(dim=-1, keepdim=True)
                dz_l2_chunks.append(torch.linalg.vector_norm(dz, ord=2, dim=-1).cpu().numpy())
                dz_linf_chunks.append(dz.abs().max(dim=-1).values.cpu().numpy())
                # Fused logsumexp KL avoids materializing two (chunk, 152k) log_softmax tensors!
                lza = torch.logsumexp(za, dim=-1, keepdim=True)
                lzb = torch.logsumexp(zab, dim=-1, keepdim=True)
                pa = torch.exp(za - lza)
                kl = ((lzb - lza).squeeze(-1) + (pa * (za - zab)).sum(dim=-1)).clamp(min=0.0)
                kl_chunks.append(kl.cpu().numpy())
                del za, zab, dz, lza, lzb, pa, kl
        del h_a_list, h_ab_list

        kl_arr = np.concatenate(kl_chunks)
        l2_arr = np.concatenate(dz_l2_chunks)
        linf_arr = np.concatenate(dz_linf_chunks)
        tau80 = float(np.percentile(ent_base, 100.0 * (1.0 - fork_frac)))

        out: dict[str, Any] = {"n_tokens": int(ent_base.size), "fork_tau80": round(tau80, 4)}
        for pname, pmask in [
            ("all_tokens", np.ones(ent_base.size, dtype=bool)),
            ("routine_80pct", ent_base < tau80),
            ("forks_top20pct", ent_base >= tau80),
        ]:
            if not pmask.any():
                out[pname] = {"n_tokens": 0}
                continue
            out[pname] = {
                "n_tokens": int(pmask.sum()),
                "mean_kl_piA_to_piAB": round(float(np.mean(kl_arr[pmask])), 6),
                "median_kl_piA_to_piAB": round(float(np.median(kl_arr[pmask])), 6),
                "mean_dz_l2": round(float(np.mean(l2_arr[pmask])), 5),
                "mean_dz_linf": round(float(np.mean(linf_arr[pmask])), 5),
            }
        return out

    math_sub = list(math_seqs[:120])
    math_ord = sorted(range(len(math_sub)), key=lambda i: int(len(math_sub[i]["ids"])), reverse=True)
    code_sub = list(code_seqs[:120])
    code_ord = sorted(range(len(code_sub)), key=lambda i: int(len(code_sub[i]["ids"])), reverse=True)

    ent_math = _compute_base_entropy(math_sub, math_ord)
    math_fork = _compare_pair(math_sub, math_ord, ent_math, fork_math_pt, fork_code_pt)
    math_alltok = _compare_pair(math_sub, math_ord, ent_math, alltok_math_pt, alltok_code_pt)

    ent_code = _compute_base_entropy(code_sub, code_ord)
    code_fork = _compare_pair(code_sub, code_ord, ent_code, fork_code_pt, fork_math_pt)
    code_alltok = _compare_pair(code_sub, code_ord, ent_code, alltok_code_pt, alltok_math_pt)

    if owns_model:
        del mdl, adapters, base_cpu
        _cleanup_gpu()
    else:
        _apply_composed_delta_inplace(adapters, base_cpu, [], device)
    return {
        "weight_cosine_fork": compute_adapter_matrix_cosine(fork_math_pt, fork_code_pt),
        "weight_cosine_alltok": compute_adapter_matrix_cosine(alltok_math_pt, alltok_code_pt),
        "math_domain_fork_drift": math_fork,
        "math_domain_alltok_drift": math_alltok,
        "code_domain_fork_drift": code_fork,
        "code_domain_alltok_drift": code_alltok,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 17: Same-Format Multi-Domain Functional Composition.")
    parser.add_argument("--m2-base", required=True)
    parser.add_argument("--m2-revision", default=None)
    parser.add_argument("--m1-math-base", required=True)
    parser.add_argument("--m1-math-rl", required=True)
    parser.add_argument("--m1-code-base", required=True)
    parser.add_argument("--m1-code-rl", required=True)
    parser.add_argument("--scale", required=True, help="e.g. olmo3_7b or qwen3_8b")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="Optional multi-seed fused mode (1 base eval + batched Math/Code compiles across all seeds)",
    )
    parser.add_argument("--micro-batch-size", type=int, default=4)
    parser.add_argument("--cache-batch-size", type=int, default=8)
    parser.add_argument("--grad-checkpointing", action="store_true")
    parser.add_argument("--suites", nargs="+", default=["math500", "humaneval_plus", "mbpp_plus", "mmlu_500"])
    parser.add_argument(
        "--eval-math-max-new-tokens",
        type=int,
        default=None,
        help="Optional max_new_tokens override applied only to math suites (e.g. 4096 for OLMo-3)",
    )
    parser.add_argument("--adapter-dir", default="results/adapters/step17_comp")
    parser.add_argument("--reuse-base-eval-json", default=None, help="Optional existing eval JSON whose base_eval suites are reused")
    parser.add_argument(
        "--reuse-math-from",
        default=None,
        help="Optional 'ADAPTER_DIR:SCALE:EVAL_PREFIX' (e.g. results/adapters/default_v1:8B:results/evals/step14_default_8b) "
        "to reuse identical Math fork/alltok adapters, R1 caches, and math500 evals with zero duplicate work",
    )
    parser.add_argument("--variant-shard", default=None, help="Optional 'K/N' (1-indexed) shard of pending eval variants for 2-GPU data parallelism")
    parser.add_argument("--output", default=None)
    parser.add_argument("--out-prefix", default=None, help="Output prefix for --seeds mode: <out-prefix>_s{seed}.json")
    parser.add_argument("--ledger", default="results/compute_ledger.jsonl")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    from src.eval_harness.benchmarks import canonical_suite_name
    args.suites = [canonical_suite_name(s) for s in args.suites]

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
        print(f"[Step 17 {args.scale}] All seeds already complete!", flush=True)
        return

    from src.eval_harness.gpu_profile import get_gpu_profile

    prof = get_gpu_profile()
    use_grad_ckpt = bool(args.grad_checkpointing or _is_14b_or_larger(args.m2_base) or (not prof.is_80gb_class and _is_mid_or_large(args.m2_base)))
    if prof.is_80gb_class:
        eff_mbs = 4 if _is_14b_or_larger(args.m2_base) else 8
    else:
        eff_mbs = min(args.micro_batch_size, 2 if _is_14b_or_larger(args.m2_base) else 4) if _is_mid_or_large(args.m2_base) else args.micro_batch_size

    tok_m2 = AutoTokenizer.from_pretrained(args.m2_base, revision=args.m2_revision, trust_remote_code=True)
    if tok_m2.pad_token_id is None:
        tok_m2.pad_token_id = tok_m2.eos_token_id[0] if isinstance(tok_m2.eos_token_id, (list, tuple)) else tok_m2.eos_token_id
    pad_id = int(tok_m2.pad_token_id)

    tok_math = AutoTokenizer.from_pretrained(args.m1_math_base, trust_remote_code=True)
    tok_code = AutoTokenizer.from_pretrained(args.m1_code_base, trust_remote_code=True)
    sv_math = min(len(tok_math), len(tok_m2))
    sv_code = min(len(tok_code), len(tok_m2))

    paths: dict[int, dict[str, Path]] = {}
    for s in pending_seeds:
        ad_dir = Path(args.adapter_dir) / f"{args.scale.lower()}_s{s}"
        ad_dir.mkdir(parents=True, exist_ok=True)
        paths[s] = {
            "fork_math": ad_dir / "fork_math.pt",
            "fork_code": ad_dir / "fork_code.pt",
            "alltok_math": ad_dir / "alltok_math.pt",
            "alltok_code": ad_dir / "alltok_code.pt",
            "cache_math_r1": ad_dir / "cache_math_r1.pt",
            "cache_math_r2": ad_dir / "cache_math_r2.pt",
            "cache_code_r1": ad_dir / "cache_code_r1.pt",
            "cache_code_r2": ad_dir / "cache_code_r2.pt",
        }

    # Optional exact Math artifact reuse (e.g. 17_qwen3_8b reuses 14a_8b's identical Math adapters, R1 caches & math500 evals!)
    reused_var_suites: dict[str, dict[str, Any]] = {}
    if args.reuse_math_from:
        import shutil as _shutil

        try:
            r_adir_s, r_scale, r_eprefix = args.reuse_math_from.split(":", 2)
            r_adir = Path(r_adir_s)
            for s in pending_seeds:
                for src_p, dst_k in (
                    (r_adir / f"fork_default_{r_scale.lower()}_s{s}.pt", "fork_math"),
                    (r_adir / f"alltok_raw_{r_scale.lower()}_s{s}.pt", "alltok_math"),
                    (r_adir / f"cache_r1_{r_scale}_s{s}.pt", "cache_math_r1"),
                    (r_adir / f"cache_r1_{r_scale.lower()}_s{s}.pt", "cache_math_r1"),
                ):
                    if src_p.exists() and not paths[s][dst_k].exists():
                        _shutil.copy2(src_p, paths[s][dst_k])
                ev_p = Path(f"{r_eprefix}_s{s}.json")
                if ev_p.exists():
                    rdoc = json.loads(ev_p.read_text(encoding="utf-8"))
                    if rdoc.get("meta", {}).get("m2_base") == args.m2_base and rdoc.get("meta", {}).get("prompt_mode", "base") == "base":
                        for r_src_k, v_dst_k in (("eval", f"s{s}__fork_math"), ("alltok_raw_eval", f"s{s}__alltok_math")):
                            cand_e = rdoc.get(r_src_k, {})
                            for b in args.suites:
                                if b in cand_e:
                                    reused_var_suites.setdefault(v_dst_k, {})[b] = cand_e[b]
            if reused_var_suites:
                print(f"[Step 17 {args.scale}] Reusing Math adapters/evals from {args.reuse_math_from} ({len(reused_var_suites)} variants)", flush=True)
        except Exception as e:
            print(f"[Step 17 {args.scale}] Ignoring --reuse-math-from ({e})", flush=True)

    # 1. Batched multi-seed ForkCompile-Default Math & Code compiles (1 M1/M2 load per domain!)
    comp_math_by_seed: dict[int, dict[str, Any]] = {}
    math_specs = []
    for s in pending_seeds:
        if paths[s]["fork_math"].exists() and paths[s]["cache_math_r1"].exists():
            comp_math_by_seed[s] = {"reused": str(paths[s]["fork_math"]), "shared_vocab": sv_math}
        else:
            math_specs.append({
                "seed": s,
                "save_path": paths[s]["fork_math"],
                "cache_r1_path": paths[s]["cache_math_r1"],
                "cache_r2_path": paths[s]["cache_math_r2"],
            })
    if math_specs:
        comp_math_by_seed.update(
            compile_fork_default_multiseed(
                m1_base=args.m1_math_base, m1_rl=args.m1_math_rl, m2_base=args.m2_base, m2_revision=args.m2_revision,
                seed_specs=math_specs, scale=f"{args.scale}_comp_math", domain="math",
                micro_batch_size=eff_mbs, cache_batch_size=args.cache_batch_size,
                grad_checkpointing=use_grad_ckpt, device=args.device, ledger_path=args.ledger,
            )
        )

    comp_code_by_seed: dict[int, dict[str, Any]] = {}
    code_specs = []
    for s in pending_seeds:
        if paths[s]["fork_code"].exists() and paths[s]["cache_code_r1"].exists():
            comp_code_by_seed[s] = {"reused": str(paths[s]["fork_code"]), "shared_vocab": sv_code}
        else:
            code_specs.append({
                "seed": s,
                "save_path": paths[s]["fork_code"],
                "cache_r1_path": paths[s]["cache_code_r1"],
                "cache_r2_path": paths[s]["cache_code_r2"],
            })
    if code_specs:
        comp_code_by_seed.update(
            compile_fork_default_multiseed(
                m1_base=args.m1_code_base, m1_rl=args.m1_code_rl, m2_base=args.m2_base, m2_revision=args.m2_revision,
                seed_specs=code_specs, scale=f"{args.scale}_comp_code", domain="code",
                micro_batch_size=eff_mbs, cache_batch_size=args.cache_batch_size,
                grad_checkpointing=use_grad_ckpt, device=args.device, ledger_path=args.ledger,
            )
        )

    # 2 + 3. Fit ALL AllTok adapters AND run Proposition 3 audit in ONE single student model load!
    alltok_math_fits: dict[int, dict[str, Any]] = {}
    alltok_code_fits: dict[int, dict[str, Any]] = {}
    need_alltok = any(not (paths[s]["alltok_math"].exists() and paths[s]["alltok_code"].exists()) for s in pending_seeds)
    prop3_cache_path = Path(args.adapter_dir) / f".{args.scale.lower()}_prop3_cache.json"
    prop3_by_seed: dict[int, dict[str, Any]] = {}
    if prop3_cache_path.exists():
        try:
            loaded_p3 = json.loads(prop3_cache_path.read_text(encoding="utf-8"))
            for s in pending_seeds:
                if str(s) in loaded_p3:
                    prop3_by_seed[s] = loaded_p3[str(s)]
        except Exception:
            pass
    need_prop3 = any(s not in prop3_by_seed for s in pending_seeds)

    if need_alltok or need_prop3:
        student = load_text_causal_lm(args.m2_base, revision=args.m2_revision, device=args.device, dtype=torch.bfloat16)
        for p in student.parameters():
            p.requires_grad = False
        adapters = attach_rank_adapters(student, rank=DEFAULT_CONFIG.rank)
        try:
            if need_alltok:
                for s in pending_seeds:
                    for dom, pt_key, ck_key, sv_val, fits_map in (
                        ("math", "alltok_math", "cache_math_r1", int(comp_math_by_seed[s].get("shared_vocab", sv_math)), alltok_math_fits),
                        ("code", "alltok_code", "cache_code_r1", int(comp_code_by_seed[s].get("shared_vocab", sv_code)), alltok_code_fits),
                    ):
                        if paths[s][pt_key].exists():
                            fits_map[s] = {"reused": str(paths[s][pt_key])}
                            continue
                        seqs = torch.load(paths[s][ck_key], map_location="cpu", weights_only=False)["seqs"]
                        targets, mstats = build_target_probs(
                            seqs, shift_mode="raw_rl", mask_mode="alltok", fork_frac=DEFAULT_CONFIG.fork_frac,
                            clip_val=DEFAULT_CONFIG.clip_val, seed=s,
                        )
                        fit = fit_rank_adapter_kl(
                            student, adapters, seqs, targets, shared_vocab=sv_val, pad_token_id=pad_id,
                            epochs=DEFAULT_CONFIG.epochs_r1, batch_size=DEFAULT_CONFIG.batch_size,
                            micro_batch_size=eff_mbs, lr=DEFAULT_CONFIG.base_lr, eta_min=DEFAULT_CONFIG.eta_min,
                            grad_clip=DEFAULT_CONFIG.grad_clip, grad_checkpointing=use_grad_ckpt, seed=s,
                            device=args.device, save_path=paths[s][pt_key], warm_start=False, auto_lr=True,
                            ref_key="lp_m2", warmup_frac=DEFAULT_CONFIG.warmup_frac, restore_best_epoch=True,
                        )
                        fits_map[s] = {"mask_stats": mstats, "fit": fit}
                        print(f"[Step 17 {args.scale} s{s}] alltok_{dom} fit done", flush=True)
            else:
                for s in pending_seeds:
                    alltok_math_fits[s] = {"reused": str(paths[s]["alltok_math"])}
                    alltok_code_fits[s] = {"reused": str(paths[s]["alltok_code"])}

            if need_prop3:
                for ad in adapters.values():
                    ad.reset_adapter()
                    ad.scale = 0.0
                p3_base_cpu = {name: mod.base.weight.detach().cpu().clone() for name, mod in adapters.items()}
                try:
                    for s in pending_seeds:
                        if s in prop3_by_seed:
                            continue
                        math_seqs = torch.load(paths[s]["cache_math_r1"], map_location="cpu", weights_only=False)["seqs"]
                        code_seqs = torch.load(paths[s]["cache_code_r1"], map_location="cpu", weights_only=False)["seqs"]
                        prop3_by_seed[s] = measure_all_prop3_interferences_single_load(
                            m2_base=args.m2_base, m2_revision=args.m2_revision, math_seqs=math_seqs, code_seqs=code_seqs,
                            pad_token_id=pad_id, fork_math_pt=paths[s]["fork_math"], fork_code_pt=paths[s]["fork_code"],
                            alltok_math_pt=paths[s]["alltok_math"], alltok_code_pt=paths[s]["alltok_code"], device=args.device,
                            preloaded_state=(student, adapters, p3_base_cpu),
                        )
                        atomic_update_json(prop3_cache_path, lambda cur, _s=str(s), _v=prop3_by_seed[s]: {**cur, _s: _v})
                        print(f"[Step 17 {args.scale} s{s}] Prop 3 audit done", flush=True)
                finally:
                    del p3_base_cpu
        finally:
            del student, adapters
            _cleanup_gpu()
    else:
        for s in pending_seeds:
            alltok_math_fits[s] = {"reused": str(paths[s]["alltok_math"])}
            alltok_code_fits[s] = {"reused": str(paths[s]["alltok_code"])}

    # 4. Evaluate Base ONCE (reusing any already-completed base suites) + ALL seeds' 6 variants!
    reused_base: dict[str, Any] = {}
    if args.reuse_base_eval_json and Path(args.reuse_base_eval_json).exists() and args.eval_math_max_new_tokens is None:
        try:
            ref_doc = json.loads(Path(args.reuse_base_eval_json).read_text(encoding="utf-8"))
            ref_meta = ref_doc.get("meta", {})
            if ref_meta.get("m2_base") == args.m2_base and ref_meta.get("prompt_mode", "base") == "base":
                cand = ref_doc.get("base_eval", {})
                for b in args.suites:
                    if b in cand:
                        reused_base[b] = cand[b]
                if reused_base:
                    print(f"[Step 17 {args.scale}] Reusing base_eval for {sorted(reused_base)} from {args.reuse_base_eval_json}", flush=True)
        except Exception as e:
            print(f"[Step 17 {args.scale}] Ignoring --reuse-base-eval-json ({e})", flush=True)

    # Crash-safe incremental variant cache (safe for restarts & 2-GPU --variant-shard!)
    partial_path = (
        Path(f"{args.out_prefix}.partial_variants.json")
        if args.out_prefix
        else Path(args.output).with_suffix(".partial_variants.json")
    )
    eval_res: dict[str, dict[str, Any]] = {}
    if partial_path.exists():
        try:
            eval_res = json.loads(partial_path.read_text(encoding="utf-8"))
        except Exception:
            eval_res = {}
    if reused_base:
        eval_res.setdefault("base", {}).update(reused_base)
    for vk, sdict in reused_var_suites.items():
        eval_res.setdefault(vk, {}).update(sdict)

    all_variants: list[tuple[str, list[AdapterSpec], int]] = [("base", [], pending_seeds[0])]
    for s in pending_seeds:
        p = paths[s]
        all_variants.extend([
            (f"s{s}__fork_math", [AdapterSpec(path=str(p["fork_math"]), scale=1.0)], s),
            (f"s{s}__fork_code", [AdapterSpec(path=str(p["fork_code"]), scale=1.0)], s),
            (f"s{s}__fork_composed", [AdapterSpec(path=str(p["fork_math"]), scale=1.0), AdapterSpec(path=str(p["fork_code"]), scale=1.0)], s),
            (f"s{s}__alltok_math", [AdapterSpec(path=str(p["alltok_math"]), scale=1.0)], s),
            (f"s{s}__alltok_code", [AdapterSpec(path=str(p["alltok_code"]), scale=1.0)], s),
            (f"s{s}__alltok_composed", [AdapterSpec(path=str(p["alltok_math"]), scale=1.0), AdapterSpec(path=str(p["alltok_code"]), scale=1.0)], s),
        ])

    # Group pending variants by their exact missing suites (so reused math500 or partial resumes skip zero-work suites!)
    pending_by_suites: dict[tuple[str, ...], list[tuple[str, list[AdapterSpec], int]]] = {}
    for vn, ads, vs in all_variants:
        done_s = eval_res.get(vn, {})
        miss = tuple(b for b in args.suites if b not in done_s)
        if miss:
            pending_by_suites.setdefault(miss, []).append((vn, ads, vs))

    math_suite_names = {"math500", "math500_hard_p32", "gsm8k", "amc23", "aime_24_26", "olympiadbench"}
    eval_override: dict[str, int] | None = None
    eval_max_len: int | None = None
    if args.eval_math_max_new_tokens is not None:
        eval_override = {s_nm: int(args.eval_math_max_new_tokens) for s_nm in args.suites if s_nm in math_suite_names}
        if eval_override:
            eval_max_len = int(args.eval_math_max_new_tokens) + 1536

    def _on_var_done(vn: str, vb: dict[str, Any]) -> None:
        def _upd(cur: dict) -> dict:
            cur.setdefault(vn, {}).update(vb)
            return cur
        merged = atomic_update_json(partial_path, _upd)
        eval_res[vn] = merged[vn]

    groups = list(pending_by_suites.items())
    for gi, (suite_tuple, group_vars) in enumerate(groups):
        sharded_vars = slice_variant_shard(group_vars, args.variant_shard)
        if not sharded_vars:
            continue
        grp_max_len = eval_max_len if any(b in math_suite_names for b in suite_tuple) else None
        grp_override = eval_override if any(b in math_suite_names for b in suite_tuple) else None
        evaluate_variants_single_vllm_session(
            base_model=args.m2_base,
            revision=args.m2_revision,
            variants=sharded_vars,
            suites=list(suite_tuple),
            prompt_mode="base",
            seed=pending_seeds[0],
            max_model_len=grp_max_len,
            max_new_tokens_override=grp_override,
            max_lora_rank=8,
            max_loras=max(6, min(24, len(sharded_vars))),
            on_variant_done=_on_var_done,
            release_gpu_when_generated=(gi == len(groups) - 1),
        )

    # Reload full partial_variants under flock so multi-GPU shards assemble final JSONs ONLY when all variants are present!
    if partial_path.exists():
        eval_res = json.loads(partial_path.read_text(encoding="utf-8"))
    if reused_base:
        eval_res.setdefault("base", {}).update(reused_base)
    for vk, sdict in reused_var_suites.items():
        eval_res.setdefault(vk, {}).update(sdict)

    for s in pending_seeds:
        req_vnames = [
            "base", f"s{s}__fork_math", f"s{s}__fork_code", f"s{s}__fork_composed",
            f"s{s}__alltok_math", f"s{s}__alltok_code", f"s{s}__alltok_composed",
        ]
        if not all(vn in eval_res and all(b in eval_res[vn] for b in args.suites) for vn in req_vnames):
            continue
        out_p = _out_path_for(s)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "scale": args.scale,
            "seed": s,
            "models": {
                "m2_base": args.m2_base,
                "m2_revision": args.m2_revision,
                "m1_math_base": args.m1_math_base,
                "m1_math_rl": args.m1_math_rl,
                "m1_code_base": args.m1_code_base,
                "m1_code_rl": args.m1_code_rl,
            },
            "compile": {
                "fork_math": comp_math_by_seed[s],
                "fork_code": comp_code_by_seed[s],
                "alltok_math": alltok_math_fits[s],
                "alltok_code": alltok_code_fits[s],
            },
            "proposition3_functional_interference": prop3_by_seed[s],
            "variants": {
                "base": eval_res["base"],
                "fork_math": eval_res[f"s{s}__fork_math"],
                "fork_code": eval_res[f"s{s}__fork_code"],
                "fork_composed": eval_res[f"s{s}__fork_composed"],
                "alltok_math": eval_res[f"s{s}__alltok_math"],
                "alltok_code": eval_res[f"s{s}__alltok_code"],
                "alltok_composed": eval_res[f"s{s}__alltok_composed"],
            },
        }
        atomic_write_json(out_p, payload)
        print(f"[Step 17 {args.scale} s{s}] Saved multi-domain composition + Prop 3 audit -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
