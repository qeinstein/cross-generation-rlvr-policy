#!/usr/bin/env bash
# the vote test (PREREGISTERED_VOTES.md) on one card, both folders one after the other. Runs in /content/vt (scripts/ src/ problems.json p4_n1024_e3_s42.pt).
# Started again it goes on where it was. Everything worth keeping lands in out/.
cd /content/vt; mkdir -p out/none out/shift out/log; exec 8>.lock; flock -n 8 || { echo "already running"; exit 0; }
[ ! -e out/progress ] || mv out/progress out/progress.$(date +%s)
T=$(date +%s); say(){ echo "$(date +%T) $(( $(date +%s)-T ))s $*" | tee -a out/progress; }; die(){ say "FAILED $*"; exit 1; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee -a out/progress
[ -e .env_ok ] || { which uv >/dev/null || pip install -q uv; uv venv -q --allow-existing /content/v --python 3.12 && uv pip install -q --python /content/v/bin/python vllm==0.35.0 --torch-backend=auto datasets sympy psutil && uv pip install -q --python /content/v/bin/python --no-deps accelerate==1.16.0 liger-kernel==0.8.7 && touch .env_ok; } > out/log/env 2>&1 || die install
export PATH=/content/v/bin:$PATH PYTHONPATH=. HF_HUB_DISABLE_TELEMETRY=1 VLLM_RAISE_ON_LOGIT_NANS=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python -c "from huggingface_hub import snapshot_download as d; d('Qwen/Qwen3-1.7B-Base', allow_patterns=['*.json', '*.safetensors', '*.txt'])" > out/log/get 2>&1 || die download
say ready
for step in write train judge; do for k in none shift; do
  s=none; [ $k = shift ] && s=p4_n1024_e3_s42.pt
  python -u scripts/votes.py $step problems.json out/$k --start $s >> out/log/$k 2>&1 || die "$k $step: $(grep -E 'Error|differ|about other' out/log/$k | tail -n 1 | cut -c1-300)"; say "$k $step done"
done; done
python scripts/votes.py verdict out/none out/shift > out/verdict.json 2> out/log/verdict || die verdict; say VOTESEND
