#!/usr/bin/env python3
"""Step 6 — Full 4x4 Cross-Lab Tokenizer Invariance of Decision Forks Audit.

Generates N=256 unlabeled math rollouts + caches full-vocab entropy and top-64 log-probs
for each of the 4 independent tokenizer families (all 100% open/ungated, all fit on 24GB L4):
  - qwen25_3 : Qwen/Qwen3-8B-Base                  (151k BPE, shared with Qwen2.5)
  - llama31  : NousResearch/Meta-Llama-3.1-8B      (128k tiktoken BPE)
  - olmo3    : allenai/Olmo-3-1025-7B              (100k dolma2 BPE)
  - qwen35   : Qwen/Qwen3.5-9B-Base                (248k BPE, Gated DeltaNet)

Then computes the complete 4x4 directed cross-tokenizer matrix on CPU (< 5s total!) measuring:
  1. UTF-8 byte-boundary alignment rate on top-20% forks vs. bottom-80% routine tokens (+ perm p)
  2. Exact full-vocab Proposition 2 shared mass P_M2(S_t) on forks vs. routine (+ perm p)
  3. Conditional top-K shared mass and joint usable fork coverage rate
Saves every student prefix buffer to `--cache-dir` so Step 8 reuses them with zero recomputation.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.compiler.cross_tokenizer import (
    audit_tokenizer_invariance,
    build_teacher_bytes_to_id,
    build_vocab_piece_table,
)
from src.compiler.offline_compiler import (
    cache_m2_topk_batched,
    generate_unlabeled_prefixes_vllm,
    load_text_causal_lm,
    load_unlabeled_math_calibration_prompts,
)
from src.eval_harness.accounting import ComputeTracker
from src.eval_harness.runner import atomic_write_json

DEFAULT_FAMILIES: dict[str, str] = {
    "qwen25_3": "Qwen/Qwen3-8B-Base",
    "llama31": "NousResearch/Meta-Llama-3.1-8B",
    "olmo3": "allenai/Olmo-3-1025-7B",
    "qwen35": "Qwen/Qwen3.5-9B-Base",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 6: 4x4 Tokenizer Invariance of Decision Forks Audit")
    parser.add_argument(
        "--families",
        nargs="+",
        default=list(DEFAULT_FAMILIES.keys()),
        choices=list(DEFAULT_FAMILIES.keys()),
        help="Subset of families to generate student rollouts for (all 4 tokenizers are audited as teachers).",
    )
    parser.add_argument("--n-calib", type=int, default=256)
    parser.add_argument("--top-k", type=int, default=64)
    parser.add_argument("--fork-frac", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache-batch-size", type=int, default=4)
    parser.add_argument("--gpu-mem-util", type=float, default=0.88)
    parser.add_argument("--cache-dir", default="results/adapters/step6_caches")
    parser.add_argument("--output", default="results/evals/step6_tokenizer_invariance_matrix.json")
    parser.add_argument("--ledger", default="results/compute_ledger_step6.jsonl")
    args = parser.parse_args()

    from transformers import AutoTokenizer

    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_file = Path(args.output)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    if out_file.exists():
        report = json.loads(out_file.read_text(encoding="utf-8"))
    else:
        report = {
            "meta": {
                "experiment": "step6_tokenizer_invariance_matrix",
                "families": DEFAULT_FAMILIES,
                "n_calib": args.n_calib,
                "top_k": args.top_k,
                "fork_frac": args.fork_frac,
                "seed": args.seed,
            },
            "student_timings": {},
            "matrix": {},
        }

    # Load all 4 tokenizers + precompute piece tables & byte maps ONCE (~2s total on CPU)
    tokenizers: dict[str, object] = {}
    piece_tables: dict[str, list[str]] = {}
    byte_maps: dict[str, dict[bytes, int]] = {}
    for fam, model_id in DEFAULT_FAMILIES.items():
        tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id
        tokenizers[fam] = tok
        pieces = build_vocab_piece_table(tok)
        piece_tables[fam] = pieces
        byte_maps[fam] = build_teacher_bytes_to_id(tok, teacher_pieces=pieces)
        print(
            f"[Step 6] Loaded tokenizer {fam:8s} ({model_id}): vocab={len(tok)}, valid_utf8_bytes={len(byte_maps[fam])}",
            flush=True,
        )

    prompts = load_unlabeled_math_calibration_prompts(args.n_calib, seed=args.seed)

    # Generate & cache student rollouts + top-K/entropy one model at a time (fits cleanly on 24GB L4!)
    for stu_fam in args.families:
        stu_model = DEFAULT_FAMILIES[stu_fam]
        tok_stu = tokenizers[stu_fam]
        cfile = cache_dir / f"step6_{stu_fam}_n{args.n_calib}_k{args.top_k}_s{args.seed}.pt"

        if cfile.exists():
            print(f"[Step 6] Reusing cached rollouts for {stu_fam} from {cfile}", flush=True)
            obj = torch.load(cfile, map_location="cpu", weights_only=False)
            seqs = obj["seqs"]
            report["student_timings"][stu_fam] = obj.get("timing", {})
        else:
            tracker = ComputeTracker(run_id=f"step6_audit_{stu_fam}_s{args.seed}", scale=stu_fam, method="step6_audit")
            with tracker.stage("prefix_gen"):
                seqs = generate_unlabeled_prefixes_vllm(
                    stu_model,
                    prompts,
                    seed=args.seed,
                    gpu_memory_utilization=args.gpu_mem_util,
                )
            with tracker.stage("logit_cache"):
                mdl = load_text_causal_lm(stu_model, device="cuda")
                mdl.eval()
                cache_m2_topk_batched(
                    mdl,
                    seqs,
                    shared_vocab=len(tok_stu),
                    top_k=args.top_k,
                    pad_token_id=tok_stu.pad_token_id,
                    batch_size=args.cache_batch_size,
                    device="cuda",
                )
                del mdl
                gc.collect()
                torch.cuda.empty_cache()

            timing = tracker.summary()
            tracker.append_ledger(args.ledger)
            report["student_timings"][stu_fam] = timing
            torch.save({"seqs": seqs, "timing": timing, "model_id": stu_model}, cfile)

        # Audit this student buffer against ALL 4 teacher tokenizers on CPU (< 1s total!)
        t_cpu = time.perf_counter()
        for tea_fam in DEFAULT_FAMILIES:
            pair_key = f"{tea_fam}_to_{stu_fam}"
            res = audit_tokenizer_invariance(
                seqs,
                tok_stu,
                tokenizers[tea_fam],
                fork_frac=args.fork_frac,
                teacher_bytes_to_id=byte_maps[tea_fam],
                student_pieces=piece_tables[stu_fam],
                teacher_pieces=piece_tables[tea_fam],
                use_cached_alignment=False,
            )
            res["teacher_family"] = tea_fam
            res["student_family"] = stu_fam
            res["teacher_model"] = DEFAULT_FAMILIES[tea_fam]
            res["student_model"] = stu_model
            report["matrix"][pair_key] = res
            print(
                f"  [{pair_key:20s}] "
                f"align: fork={res['byte_alignment_rate_forks']*100:5.2f}% vs rout={res['byte_alignment_rate_routine']*100:5.2f}% "
                f"(Δ={res['byte_alignment_delta_forks_minus_routine']*100:+5.2f}pp, p={res['byte_alignment_perm_p']:.4f}) | "
                f"P_M2(S_t): fork={res['shared_atomic_mass_full_vocab_forks']*100:5.2f}% vs rout={res['shared_atomic_mass_full_vocab_routine']*100:5.2f}% | "
                f"usable_forks={res['usable_fork_coverage_rate']*100:5.2f}%",
                flush=True,
            )
        print(f"[Step 6] Audited {stu_fam} against all 4 tokenizers in {time.perf_counter() - t_cpu:.2f}s CPU", flush=True)
        atomic_write_json(out_file, report)
        del seqs
        gc.collect()

    print(f"\n[Step 6] Complete 4x4 matrix saved to {out_file}", flush=True)


if __name__ == "__main__":
    main()
