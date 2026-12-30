cd /root/p; tar xzf q.tgz; T=$SECONDS; nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader; echo "$(nproc) cores"; free -g | sed -n 2p
export PATH=/venv/main/bin:/opt/conda/bin:$PATH OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HOME=/root/hf TOKENIZERS_PARALLELISM=false
pip install -q "transformers==5.27.1" accelerate safetensors "huggingface_hub[hf_xet]" 2>&1 | tail -2
python -c "import torch,transformers; print(torch.__version__, transformers.__version__, torch.cuda.device_count(), 'cards')"
M=Qwen/Qwen3-1.7B-Base; mkdir -p out
python -c "from huggingface_hub import snapshot_download as d; print(d('$M', allow_patterns=['*.json','*.safetensors','*.txt']))" && echo "model here after $((SECONDS-T))s"
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader -l 5 > out/gpu.txt & G=$!
j(){ echo "[\"fit\",\"--arm\",\"$1\",\"--hosts\",\"$M=q\",\"--texts\",\"$2\",\"--lr\",\"$3\",\"--steps\",\"$4\",\"--out\",\"out/$5_$1\"]"; }
t(){ echo "[\"test\",\"out/$1.pt\",\"--hosts\",\"$M=q\",\"--out\",\"out/test_$1.json\",\"--shuffles\",\"$2\"]"; }
{ echo "[\"prepare\",\"$M=q\"]"; j words texts_16x64.json 1e-3 21 plain; j lora texts_16x64.json 2e-3 21 plain; j free texts_16x64.json 1e-3 11 plain; j words texts_16x128.json 1e-3 11 big; } | python scripts/gadget.py serve 2>&1 | while IFS= read -r l; do echo "$((SECONDS-T))s $l"; done
echo "=== compiled"; { j words texts_16x64.json 1e-3 31 comp; j lora texts_16x64.json 2e-3 31 comp; } | GADGET_COMPILE=1 python scripts/gadget.py serve 2>&1 | while IFS= read -r l; do echo "$((SECONDS-T))s $l"; done
kill $G; echo "whole job $((SECONDS-T))s"; sort -t, -k2 -n out/gpu.txt | tail -1; rm -f out/*.pt; echo ALLDONE
