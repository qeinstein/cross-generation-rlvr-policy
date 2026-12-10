#!/usr/bin/env bash
# One-shot pod setup + detached launch of the Step 13 -> 21 GPU pipeline.
# Run from the repo root on the pod with the HF token in the environment:
#   HF_TOKEN=... bash scripts/pod_bootstrap.sh
# Writes progress to /workspace/bootstrap.log; the pipeline itself logs to /workspace/pipeline.log.
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HOME="${HF_HOME:-/workspace/hf}"
mkdir -p "$HF_HOME"

python3 -m pip install -q --upgrade pip uv
# vLLM pins its own compatible torch + transformers; install it first, then the rest without overriding them.
uv pip install --system -q vllm
uv pip install --system -q datasets sympy accelerate psutil hf_transfer safetensors huggingface_hub pytest

python3 - <<'EOF'
import torch, vllm, transformers
assert torch.cuda.is_available(), "no CUDA device visible"
p = torch.cuda.get_device_properties(0)
print(f"READY torch={torch.__version__} vllm={vllm.__version__} transformers={transformers.__version__} "
      f"gpu={p.name} vram={p.total_memory / 1024**3:.0f}GB")
EOF

# CPU unit tests must pass in this exact environment before any GPU job starts.
PYTHONPATH=. python3 -m pytest -q tests/ -x

# Restore compiled adapters + OLMo-3 Stage-1 RL teacher from the private artifacts repo.
python3 - <<'EOF'
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download
repo = "Fluxx08/cross-generation-rlvr-artifacts"
for f in HfApi().list_repo_files(repo):
    if f.startswith("adapters/") and f.endswith(".pt"):
        dst = Path("results") / f
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            src = hf_hub_download(repo, f)
            dst.write_bytes(Path(src).read_bytes())
            print("restored", dst)
EOF

nohup python3 -u scripts/gpu_pipeline.py > /workspace/pipeline.log 2>&1 &
echo "PIPELINE LAUNCHED pid=$!"
