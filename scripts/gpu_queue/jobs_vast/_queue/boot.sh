#!/usr/bin/env bash
# installs once, with the model downloads beside it, then runs the queue
cd /content; export HF_HUB_DISABLE_TELEMETRY=1
if [ ! -e booted ]; then
  command -v uv >/dev/null || python3 -m pip install -q uv || python3 -m pip install -q --break-system-packages uv || exit 1
  # the models arrive while the software installs
  for m in Qwen/Qwen3-1.7B-Base hkust-nlp/Qwen-2.5-7B-SimpleRL-Zoo Qwen/Qwen2.5-7B; do
    uv tool run -q --from huggingface_hub hf download $m --include '*.safetensors' --include '*.json' --include '*.txt' > logs/download_${m##*/}.log 2>&1 &
  done
  [ -x venv/bin/python ] || uv venv -q venv --python 3.12 || exit 1
  uv pip install -q --python venv/bin/python vllm==0.35.0 datasets sympy psutil && uv pip install -q --python venv/bin/python --no-deps accelerate==1.16.0 || exit 1
  venv/bin/python -c "import vllm,torch,transformers,accelerate;print(vllm.__version__,torch.__version__,transformers.__version__)" || exit 1
  venv/bin/vllm download-kernels || echo 'kernels not downloaded; job 57 decides'
  touch booted
fi
exec bash queue.sh
