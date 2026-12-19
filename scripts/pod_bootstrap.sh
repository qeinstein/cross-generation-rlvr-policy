#!/usr/bin/env bash
# One-shot pod setup + detached launch of the Step 13 -> 21 GPU pipeline.
# Run from the repo root on the pod with the HF token in the environment:
#   HF_TOKEN=... bash scripts/pod_bootstrap.sh
# Writes progress to /workspace/bootstrap.log; the pipeline itself logs to /workspace/pipeline.log.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${HF_TOKEN:?HF_TOKEN must be exported before running pod_bootstrap.sh}"
export HF_HOME="${HF_HOME:-/workspace/hf}"
mkdir -p "$HF_HOME"

# Ubuntu 24.04 marks system Python as externally managed: install into a dedicated venv on /workspace.
VENV="${VENV:-/workspace/venv}"
SYSPY="$(command -v python3)"  # uv lives in the system interpreter, not the venv
"$SYSPY" -m pip install -q --break-system-packages uv 2>/dev/null || "$SYSPY" -m pip install -q uv
[ -x "$VENV/bin/python" ] || "$SYSPY" -m uv venv "$VENV" --python "$SYSPY"
export PATH="$VENV/bin:$PATH"
# vLLM pins its own compatible torch + transformers; install it first, then the rest without overriding them.
"$SYSPY" -m uv pip install --python "$VENV/bin/python" -q vllm
"$SYSPY" -m uv pip install --python "$VENV/bin/python" -q datasets sympy accelerate psutil hf_transfer safetensors huggingface_hub pytest
# Best-effort fused kernels (installed INDEPENDENTLY so a missing wheel for one never blocks the others!):
# 1. flash-linear-attention (pure Triton -> 3-5x speedup on Step 19 Qwen3.5-9B GatedDeltaNet)
"$SYSPY" -m uv pip install --python "$VENV/bin/python" -q flash-linear-attention 2>/dev/null || true
# 2. causal-conv1d (prebuilt wheel only -> extra speedup for Qwen3.5 short conv)
"$SYSPY" -m uv pip install --python "$VENV/bin/python" -q --only-binary=:all: causal-conv1d 2>/dev/null || true
# 3. flash-attn (prebuilt wheel only -> enables FlashAttention-2 across all HF caching & online training)
"$SYSPY" -m uv pip install --python "$VENV/bin/python" -q --only-binary=:all: flash-attn 2>/dev/null || true
# 4. liger-kernel (pure Triton -> fused RMSNorm/RoPE/SwiGLU for 1.35-1.7x faster HF caching & training)
"$SYSPY" -m uv pip install --python "$VENV/bin/python" -q liger-kernel 2>/dev/null || true

"$VENV/bin/python" - <<'EOF'
import torch, vllm, transformers
assert torch.cuda.is_available(), "no CUDA device visible"
p = torch.cuda.get_device_properties(0)
print(f"READY torch={torch.__version__} vllm={vllm.__version__} transformers={transformers.__version__} "
      f"gpu={p.name} vram={p.total_memory / 1024**3:.0f}GB")
EOF

# CPU unit tests must pass in this exact environment before any GPU job starts.
PYTHONPATH=. "$VENV/bin/python" -m pytest -q tests/ -x

# Restore compiled adapters, OLMo-3 teacher, and backed-up pod evals/state atomically from the private artifacts repo.
HF_HUB_ENABLE_HF_TRANSFER=1 "$VENV/bin/python" - <<'EOF'
import os
import shutil
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download
repo = "Fluxx08/cross-generation-rlvr-artifacts"
skip_prefixes = ("cache_", "ct_r1_", "ct_r2_", "pool_")
for f in HfApi().list_repo_files(repo):
    rel = None
    if f.startswith("adapters/") and f.endswith(".pt"):
        rel = f
    elif f.startswith("pod_results/"):
        sub = f[len("pod_results/"):]
        if sub.startswith(("evals/", "adapters/")) or sub in ("compute_ledger.jsonl", "pipeline_state.json"):
            if not Path(sub).name.startswith(skip_prefixes):
                rel = sub
    if rel is not None:
        dst = Path("results") / rel
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            src = hf_hub_download(repo, f)
            tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
            try:
                shutil.copyfile(src, tmp)
                os.replace(tmp, dst)
            except BaseException:
                tmp.unlink(missing_ok=True)
                raise
            print("restored", dst)
EOF

nohup "$VENV/bin/python" -u scripts/gpu_pipeline.py --num-gpus auto "$@" < /dev/null > /workspace/pipeline.log 2>&1 &
echo "PIPELINE LAUNCHED pid=$!"
