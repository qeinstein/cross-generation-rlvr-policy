# several families at once (4 cards). Upload folder: q.tgz (Qwen3's data), problems.json, texts_16x64.json, old/ (step 1 files), scripts, src
cd /root/p; tar xzf q.tgz; mv q d_qwen; T=$SECONDS; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; echo "$(nproc) cores"; free -g | sed -n 2p
export PATH=/venv/main/bin:/opt/conda/bin:$PATH OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HOME=/root/hf TOKENIZERS_PARALLELISM=false
halt(){ vastai stop instance "$CONTAINER_ID" --api-key "$CONTAINER_API_KEY"; }
say(){ echo "$((SECONDS-T))s $*"; }
die(){ say "STOPPED: $*"; echo ALLDONE; sleep 600; halt; exit 1; }
( sleep 10800; halt ) > /dev/null 2>&1 &
pip install -q "transformers==5.27.1" accelerate safetensors "huggingface_hub[hf_xet]" vastai uv datasets sympy psutil 2>&1 | grep -v WARNING
vastai show instance "$CONTAINER_ID" --api-key "$CONTAINER_API_KEY" > /dev/null 2>&1 && say "self-stop works" || say "self-stop does NOT work"
Q=Qwen/Qwen3-1.7B-Base; NAMES=(smol olmo stable granite); REPOS=(HuggingFaceTB/SmolLM2-1.7B allenai/OLMo-2-0425-1B stabilityai/stablelm-2-1_6b ibm-granite/granite-3.3-2b-base)
mkdir -p out/log
( uv venv -q /root/v --python 3.12 && uv pip install -q --python /root/v/bin/python vllm --torch-backend=auto datasets sympy psutil > out/log/vllm_install 2>&1; echo $? > /root/v_done ) &
for r in $Q "${REPOS[@]}" Qwen/Qwen2.5-7B hkust-nlp/Qwen-2.5-7B-SimpleRL-Zoo; do python -c "from huggingface_hub import snapshot_download as d; d('$r', allow_patterns=['*.json','*.safetensors','*.txt','*.model'])" > out/log/get_${r##*/} 2>&1 || echo "$r" >> out/log/get_failed & done; wait %2 %3 %4 %5 %6 %7 %8 2>/dev/null
until [ -e /root/v_done ]; do sleep 2; done; [ -e out/log/get_failed ] && die "download failed: $(cat out/log/get_failed)"; [ "$(cat /root/v_done)" = 0 ] || die "vLLM install failed"; say "software and models are here"
each(){ local pid=() i; for i in 0 1 2 3; do ( export CUDA_VISIBLE_DEVICES=$i; "$1" $i ) & pid+=($!); done; for i in "${pid[@]}"; do wait $i || return 1; done; }
s1(){ /root/v/bin/python scripts/gadget_data.py sample ${REPOS[$1]} d_${NAMES[$1]} --problems problems.json > out/log/sample_${NAMES[$1]} 2>&1; }
s2(){ python scripts/gadget_data.py top ${REPOS[$1]} d_${NAMES[$1]} > out/log/top_${NAMES[$1]} 2>&1; }
s3(){ local r=$([ $1 -lt 2 ] && echo rl || echo base) k=$(( $1 % 2 * 2 )); python scripts/gadget_data.py teach $r d_${NAMES[$k]}:${REPOS[$k]} d_${NAMES[$((k+1))]}:${REPOS[$((k+1))]} --problems problems.json > out/log/teach_${r}_$k 2>&1; }
each s1 || die sampling; say sampled; grep -h SAMPLED out/log/sample_*; each s2 || die "top 32"; grep -hE "TOP|kept" out/log/top_*; say "top 32"; each s3 || die teachers; grep -h TAUGHT out/log/teach_*; say "teachers have read them"
D=(); for i in 0 1 2 3; do D+=("d_${NAMES[$i]}:${REPOS[$i]}"); done; python scripts/gadget_data.py join "${D[@]}" | tee out/log/join || die join
s4(){ python scripts/gadget.py prepare ${REPOS[$1]}=d_${NAMES[$1]} $([ $1 = 0 ] && echo $Q=d_qwen) > out/log/prepare_$1 2>&1; }
each s4 || die prepare; grep -hE "PREPARED|NOISE" out/log/prepare_*; say "data ready"
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader -l 20 > out/gpu.txt & G=$!
GADGET_COMPILE=1 python scripts/gadget_step2.py run --practice $Q=d_qwen ${REPOS[0]}=d_smol ${REPOS[1]}=d_olmo ${REPOS[2]}=d_stable --unseen ${REPOS[3]}=d_granite --texts texts_16x64.json --known 0 \
  --old old/words_lr0.0003_s0.pt old/words_lr0.0003_s1.pt old/words_lr0.0003_s2.pt --out out --cards 4
kill $G; python - <<'P'
import json; from pathlib import Path
a = json.loads(Path("out/choice.json").read_text()); keep = {f"{k}_lr{v['best']:g}_s{s}.pt" for k, v in a.items() if v["best"] is not None for s in range(3)}
[f.unlink() for f in Path("out/runs").glob("*.pt") if f.name not in keep]
P
mkdir -p out/data; for n in "${NAMES[@]}"; do tar czf out/data/$n.tgz d_$n/{ids,idoff,off,plen,prompt,top,shift}.npy; done
say "whole job"; echo ALLDONE; sleep 600; halt
