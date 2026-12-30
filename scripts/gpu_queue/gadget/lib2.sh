# shared by step2.sh and trial2.sh. Specs are FOLDER:REPO, as gadget_data.py reads them
export PATH=/venv/main/bin:/opt/conda/bin:$PATH OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HOME=/root/hf TOKENIZERS_PARALLELISM=false
T=$SECONDS; mkdir -p out/log
for v in CONTAINER_ID CONTAINER_API_KEY; do export $v="$(tr '\0' '\n' < /proc/1/environ | sed -n "s/^$v=//p")"; done  # an ssh shell does not get them
halt(){ vastai stop instance "$CONTAINER_ID" --api-key "$CONTAINER_API_KEY"; }
# the machine stops 10 minutes after the laptop was last seen: vast_job.sh touches this file while it watches and downloads
away(){ touch alive; while [ $(( $(date +%s) - $(stat -c %Y alive) )) -lt 600 ]; do sleep 15; done; halt; }
save(){ mkdir -p out/data; for f in d_*/answers.json; do [ -s "$f" ] && gzip -c "$f" > "out/data/$(dirname "$f").answers.json.gz"; done; }
say(){ echo "$((SECONDS-T))s $*"; }
die(){ say "STOPPED: $*"; tail -n 25 out/log/${2-none}* 2>/dev/null | cut -c1-400; save; echo ALLDONE; away; exit 1; }
# software and models: vLLM lives in its own environment. $1: vLLM version, "" for the newest, "no" for none; $2: GB of disk needed; the rest: repos
setup(){ local v=$1 r p=(); [ $(( $(df -BG --output=avail /root | tail -1 | tr -dc 0-9) + $(du -sBG $HF_HOME /root/v 2>/dev/null | cut -dG -f1 | paste -sd+ | sed 's/^$/0/') )) -ge $2 ] || { echo "too little disk"; return 1; }; shift 2; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; echo "$(nproc) cores"; free -g | sed -n 2p; df -h /root | tail -1
  pip install -q "transformers==5.27.1" accelerate safetensors "huggingface_hub[hf_xet]" vastai uv datasets sympy psutil 2>&1 | grep -v WARNING
  vastai show instance "$CONTAINER_ID" --api-key "$CONTAINER_API_KEY" > /dev/null 2>&1 && say "self-stop works" || say "self-stop does NOT work"
  [ "$v" = no ] || ( uv venv -q /root/v --python 3.12 && uv pip install -q --python /root/v/bin/python "vllm$v" --torch-backend=auto datasets sympy psutil && say "vLLM installed" ) > out/log/vllm_install 2>&1 & p+=($!)
  for r in "$@"; do ( python -c "from huggingface_hub import snapshot_download as d; d('$r', allow_patterns=['*.json','*.safetensors','*.txt','*.model'])" > out/log/get_${r##*/} 2>&1 && say "have $r" ) & p+=($!); done
  for r in "${p[@]}"; do wait $r || return 1; done; [ "$v" = no ] || /root/v/bin/python -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__)" 2>/dev/null | tail -1; }
# pool CARDS FUNCTION ITEM...: every item once, each on a free card
pool(){ local n=$1 f=$2; shift 2; export -f "$f"; printf '%s\n' "$@" | xargs -d '\n' -P "$n" -I{} bash -c 'for g in $(seq 0 $(('"$n"'-1))); do exec 9>/tmp/card$g; flock -n 9 && { CUDA_VISIBLE_DEVICES=$g '"$f"' "{}" 9>&-; exit $?; }; done; exit 9'; }
sample(){ local d=${1%%:*}; [ -s $d/answers.json ] || /root/v/bin/python scripts/gadget_data.py sample ${1#*:} $d --problems problems.json > out/log/sample_$d 2>&1; }
# a job that is started again skips what has a mark
once(){ local m=.done_$1 l=$2; shift 2; [ -e $m ] || { "$@" > out/log/$l 2>&1 && touch $m; }; }; export -f once
top32(){ local d=${1%%:*}; once top_$d top_$d python scripts/gadget_data.py top ${1#*:} $d; }
# "rl 0 SPEC SPEC": one teacher reads the answers of these hosts
teach(){ set -- $1; local r=$1 k=$2; shift 2; once teach_${r}_$k teach_${r}_$k python scripts/gadget_data.py teach $r "$@" --problems problems.json ${TEACHER:+--teacher ${TEACHER/ROLE/$r}}; }
prep(){ local d=${1%%:*}; once prep_$d prepare_$d python scripts/gadget.py prepare ${1#*:}=$d; }
