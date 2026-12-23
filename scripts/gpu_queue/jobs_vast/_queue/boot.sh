#!/usr/bin/env bash
# installs once, fetches the two teachers in the background, then runs the queue
cd /content; export HF_HUB_DISABLE_TELEMETRY=1
if [ ! -e booted ]; then
  command -v uv >/dev/null || python3 -m pip install -q uv || python3 -m pip install -q --break-system-packages uv || exit 1
  [ -x venv/bin/python ] || uv venv -q venv --python 3.12 || exit 1
  uv pip install -q --python venv/bin/python vllm==0.35.0 datasets sympy psutil && uv pip install -q --python venv/bin/python --no-deps accelerate==1.16.0 || exit 1
  venv/bin/python -c "import vllm,torch,transformers,accelerate;print(vllm.__version__,torch.__version__,transformers.__version__)" || exit 1
  touch booted
fi
(for m in hkust-nlp/Qwen-2.5-7B-SimpleRL-Zoo Qwen/Qwen2.5-7B; do venv/bin/hf download $m --include '*.safetensors' '*.json' '*.txt'; done > logs/download.log 2>&1) &
exec bash queue.sh
