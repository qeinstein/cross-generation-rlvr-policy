# step 1 on one machine; ARMS is written in front of this file by the launcher
cd /root/p; tar xzf q.tgz; T=$SECONDS; nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader; echo "$(nproc) cores"; N=$(nvidia-smi -L | wc -l)
export PATH=/venv/main/bin:/opt/conda/bin:$PATH OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HOME=/root/hf HF_XET_HIGH_PERFORMANCE=1 TOKENIZERS_PARALLELISM=false
pip install -q "transformers==5.27.1" "accelerate" "safetensors" "huggingface_hub[hf_xet]" 2>&1 | tail -2
python -c "import torch,transformers; print(torch.__version__, transformers.__version__, torch.cuda.device_count(), 'cards')"
M=Qwen/Qwen3-1.7B-Base
python -c "from huggingface_hub import snapshot_download as d; print(d('$M', allow_patterns=['*.json','*.safetensors','*.txt']))" && echo "model here after $((SECONDS-T))s"
mkdir -p out; nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader -l 20 > out/gpu.txt & G=$!
python scripts/gadget_step1.py run $M=q --texts texts_16x64.json texts_16x128.json --out out --gpus $N --arms $ARMS
kill $G; echo "whole job $((SECONDS-T))s"; echo ALLDONE
