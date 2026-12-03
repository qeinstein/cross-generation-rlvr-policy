# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch>=2.4.0",
#   "transformers>=4.51.0",
#   "huggingface_hub>=0.30.0",
#   "numpy>=1.26.0",
# ]
# ///
"""
RELEX (Wei et al., arXiv:2605.21468) Rank-1 Temporal Trajectory Extrapolation:
Given base checkpoint W_0 and early GRPO checkpoints W_{t1}, W_{t2} (e.g., steps 15 and 30
of a 120-step scratch run), fits the rank-1 temporal direction V_1 and linear coefficient c(t)
per parameter tensor and extrapolates to target step T (e.g., 120) at zero extra rollout cost.
"""

import argparse
import json
import shutil
import time
from pathlib import Path

import torch
from huggingface_hub import HfApi, snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--hf-repo", default="Fluxx08/res-opd-artifacts")
    parser.add_argument("--scratch-run-name", required=True)
    parser.add_argument("--steps", default="15,30")
    parser.add_argument("--target-step", type=int, default=120)
    parser.add_argument("--output-run-name", required=True)
    args = parser.parse_args()

    t0 = time.time()
    steps = [int(s) for s in args.steps.split(",")]
    assert len(steps) >= 2, "Need at least 2 early checkpoints for RELEX extrapolation"

    print(f"[RELEX] Base={args.base_model}, steps={steps} -> target={args.target_step}", flush=True)
    base_model = AutoModelForCausalLM.from_pretrained(args.base_model, torch_dtype=torch.float32, trust_remote_code=True)
    tok = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    w0 = {k: v.clone() for k, v in base_model.state_dict().items()}

    ckpts = []
    for s in steps:
        local_dir = snapshot_download(
            repo_id=args.hf_repo,
            repo_type="dataset",
            allow_patterns=[f"checkpoints/{args.scratch_run_name}/step_{s}/*"],
            local_dir="/tmp/relex_dl",
        )
        m_dir = Path(local_dir) / "checkpoints" / args.scratch_run_name / f"step_{s}"
        m = AutoModelForCausalLM.from_pretrained(m_dir, torch_dtype=torch.float32, trust_remote_code=True)
        ckpts.append((s, {k: v.clone() for k, v in m.state_dict().items()}))
        del m

    # Extrapolate each parameter tensor via rank-1 trajectory SVD across observation steps t in {0, s1, s2, ...}
    # For each tensor, stack flattened deltas D = [d_{s1}, d_{s2}, ...] (shape [K, P]),
    # compute leading right singular vector v1 and projections c_k = d_{s_k} . v1,
    # fit linear slope c(t) = a * t through origin (since c(0)=0), and set W_T = W_0 + (a * T) * v1.
    ts = torch.tensor(steps, dtype=torch.float32)
    denom_t = float((ts * ts).sum().item())

    new_sd = {}
    explained_vars = []
    for k, base_w in w0.items():
        if not base_w.is_floating_point():
            new_sd[k] = base_w
            continue
        deltas = torch.stack([(sd[k] - base_w).reshape(-1) for _, sd in ckpts], dim=0)  # [K, P]
        # Gram matrix G = D D^T (tiny KxK) to avoid huge P-dim SVD
        G = deltas @ deltas.T  # [K, K]
        eigvals, eigvecs = torch.linalg.eigh(G)
        top_val = float(eigvals[-1].clamp(min=0.0).item())
        tot_val = float(eigvals.clamp(min=0.0).sum().item())
        if top_val < 1e-18:
            new_sd[k] = base_w
            continue
        explained_vars.append(top_val / (tot_val + 1e-18))
        u1 = eigvecs[:, -1]  # [K]
        v1 = (u1 @ deltas) / (top_val ** 0.5 + 1e-12)  # [P], unit vector
        c_obs = deltas @ v1  # [K]
        slope = float((ts * c_obs).sum().item()) / denom_t
        c_target = slope * args.target_step
        new_sd[k] = (base_w + (c_target * v1).reshape_as(base_w)).to(torch.bfloat16)

    base_model.load_state_dict(new_sd)
    out_dir = Path("/tmp/relex_out") / args.output_run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    base_model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)

    meta = {
        "output_run_name": args.output_run_name,
        "base_model": args.base_model,
        "scratch_run_name": args.scratch_run_name,
        "obs_steps": steps,
        "target_step": args.target_step,
        "mean_rank1_explained_variance": round(sum(explained_vars) / max(1, len(explained_vars)), 5),
        "wall_sec": round(time.time() - t0, 1),
    }
    with open(out_dir / "relex_meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    api = HfApi()
    api.upload_folder(
        folder_path=str(out_dir),
        path_in_repo=f"checkpoints/{args.output_run_name}/final",
        repo_id=args.hf_repo,
        repo_type="dataset",
    )
    api.upload_file(
        path_or_fileobj=str(out_dir / "relex_meta.json"),
        path_in_repo=f"logs/{args.output_run_name}.json",
        repo_id=args.hf_repo,
        repo_type="dataset",
    )
    shutil.rmtree(out_dir, ignore_errors=True)
    print("[RELEX Done]", json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
