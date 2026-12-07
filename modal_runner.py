"""Reusable Modal 1.7.0 serverless GPU runner for all plan.md experiments.

Mounts three persistent Modal Volumes:
  - rlvr-hf-cache   -> /root/.cache/huggingface  (model weights cached across runs)
  - rlvr-vllm-cache -> /root/.cache/vllm         (compiled vLLM/FlashInfer kernels cached)
  - rlvr-artifacts  -> /workspace/artifacts      (adapters, caches, JSON evals, compute ledger)

Example:
  venv/bin/modal run modal_runner.py --cmd "python3 scripts/run_gate_a_unified.py \
    --m1-base Qwen/Qwen2.5-1.5B \
    --m1-rl hkust-nlp/Qwen-2.5-1.5B-SimpleRL-Zoo \
    --m2-base Qwen/Qwen3-1.7B-Base \
    --scale 1.7B --seeds 42 \
    --adapter-dir /workspace/artifacts/adapters/gate_a \
    --out-dir /workspace/artifacts/results/evals"
"""

from __future__ import annotations

import os
import shlex
import subprocess
from pathlib import Path

import modal

APP_NAME = "cross-gen-rlvr-gpu"
app = modal.App(APP_NAME)

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.0-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install(
        "vllm>=0.8.0",
        "datasets>=3.0.0",
        "sympy>=1.13.0",
        "accelerate>=1.0.0",
        "huggingface_hub[hf_transfer]>=0.30.0",
        "safetensors>=0.4.5",
        "numpy>=1.26.0",
        "scipy>=1.13.0",
        "pytest>=8.0.0",
    )
    .env(
        {
            "HF_HOME": "/root/.cache/huggingface",
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "VLLM_CACHE_ROOT": "/root/.cache/vllm",
            "PYTHONPATH": "/root/repo",
            "TOKENIZERS_PARALLELISM": "false",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
    .add_local_dir("src", remote_path="/root/repo/src")
    .add_local_dir("scripts", remote_path="/root/repo/scripts")
    .add_local_dir("tests", remote_path="/root/repo/tests")
)

hf_cache_vol = modal.Volume.from_name("rlvr-hf-cache", create_if_missing=True)
vllm_cache_vol = modal.Volume.from_name("rlvr-vllm-cache", create_if_missing=True)
artifacts_vol = modal.Volume.from_name("rlvr-artifacts", create_if_missing=True)

VOLUMES = {
    "/root/.cache/huggingface": hf_cache_vol,
    "/root/.cache/vllm": vllm_cache_vol,
    "/workspace/artifacts": artifacts_vol,
}


def _execute_command(cmd: str) -> int:
    os.chdir("/root/repo")
    # Link /root/repo/results -> /workspace/artifacts/results so default ledger & outputs persist
    art_results = Path("/workspace/artifacts/results")
    art_results.mkdir(parents=True, exist_ok=True)
    repo_results = Path("/root/repo/results")
    if not repo_results.exists():
        repo_results.symlink_to(art_results)

    print(f"[Modal] Running: {cmd}", flush=True)
    proc = subprocess.run(cmd, shell=True, check=False)

    # Always commit volumes even if a run partially completed (preserves incremental checkpoints)
    hf_cache_vol.commit()
    vllm_cache_vol.commit()
    artifacts_vol.commit()

    if proc.returncode != 0:
        raise RuntimeError(f"Command failed with exit code {proc.returncode}: {cmd}")
    return proc.returncode


@app.function(
    image=image,
    gpu="H100",
    cpu=16,
    memory=64 * 1024,
    volumes=VOLUMES,
    timeout=4 * 3600,
)
def run_on_h100(cmd: str) -> int:
    return _execute_command(cmd)


@app.function(
    image=image,
    gpu="A100-80GB",
    cpu=16,
    memory=64 * 1024,
    volumes=VOLUMES,
    timeout=6 * 3600,
)
def run_on_a100(cmd: str) -> int:
    return _execute_command(cmd)


@app.local_entrypoint()
def main(cmd: str, gpu: str = "H100") -> None:
    gpu_upper = gpu.upper().strip()
    if gpu_upper == "H100":
        run_on_h100.remote(cmd)
    elif gpu_upper in ("A100", "A100-80GB"):
        run_on_a100.remote(cmd)
    else:
        raise ValueError(f"Unsupported --gpu '{gpu}'. Choose 'H100' or 'A100-80GB'.")
