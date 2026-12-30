# step 1 on one machine (ARMS=... in front to share the arms between machines). Upload folder: q.tgz, texts, scripts, src/compiler
cd /root/p; tar xzf q.tgz; T=$SECONDS; nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader; echo "$(nproc) cores"; N=$(nvidia-smi -L | wc -l)
export PATH=/venv/main/bin:/opt/conda/bin:$PATH OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HOME=/root/hf TOKENIZERS_PARALLELISM=false GADGET_COMPILE=1
pip install -q "transformers==5.27.1" accelerate safetensors "huggingface_hub[hf_xet]" vastai 2>&1 | grep -v WARNING
# nobody there (laptop asleep): the machine stops itself 10 minutes after the job, or after 3 hours; the cards stop billing, the disk keeps the results
halt(){ vastai stop instance "$CONTAINER_ID" --api-key "$CONTAINER_API_KEY"; }
vastai show instance "$CONTAINER_ID" --api-key "$CONTAINER_API_KEY" > /dev/null 2>&1 && echo "self-stop works" || echo "self-stop does NOT work"
( sleep 10800; halt ) > /dev/null 2>&1 &
python -c "import torch,transformers; print(torch.__version__, transformers.__version__, torch.cuda.device_count(), 'cards')"; M=Qwen/Qwen3-1.7B-Base; mkdir -p out
python -c "from huggingface_hub import snapshot_download as d; print(d('$M', allow_patterns=['*.json','*.safetensors','*.txt']))" && echo "model here after $((SECONDS-T))s"
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader -l 20 > out/gpu.txt & G=$!
python scripts/gadget_step1.py run $M=q --texts texts_16x64.json texts_16x128.json --out out --gpus $N ${ARMS:+--arms $ARMS}
kill $G; python - <<'P'
import json; from pathlib import Path
a = json.loads(Path("out/choice.json").read_text()); keep = {f"{k}_lr{v['best']:g}_s{s}.pt" for k, v in a.items() if v["best"] is not None for s in range(3)}
[f.unlink() for f in Path("out/runs").glob("*.pt") if f.name not in keep]  # the other learning rates keep their scores and logs
P
echo "whole job $((SECONDS-T))s"; echo ALLDONE
sleep 600; halt
