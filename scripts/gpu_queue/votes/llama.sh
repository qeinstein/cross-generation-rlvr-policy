#!/usr/bin/env bash
# PREREGISTERED_LLAMA.md on the L4 of the vote test. Runs in /content/vl, writes /content/vt/out/llama. Started again it goes on where it was.
cd /content/vl; O=/content/vt/out; R=$O/llama; exec 5>.lock_llama; flock -n 5 || { echo "already running"; exit 0; }
[ ! -e $O/progress_llama ] || mv $O/progress_llama $O/progress_llama.$(date +%s)
T=$(date +%s); say(){ echo "$(date +%T) $(( $(date +%s)-T ))s $*" | tee -a $O/progress_llama; }; die(){ say "FAILED $*"; exit 1; }
[ -e $O/verdict_llama.json ] && { say LLAMAEND; exit 0; }
export PATH=/content/v/bin:$PATH PYTHONPATH=. HF_HUB_DISABLE_TELEMETRY=1 VLLM_RAISE_ON_LOGIT_NANS=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p $R; [ "$(df --output=avail -BG /root /content | tail -n +2 | sort -n | head -1 | tr -dc 0-9)" -ge 80 ] || die "less than 80 GB of disk left"
get(){ for i in 1 2 3; do python -c "import sys; from huggingface_hub import snapshot_download as d; d(sys.argv[1], allow_patterns=['*.json', '*.safetensors', '*.txt', 'tokenizer*'])" "$1" >> $O/log/get_llama 2>&1 && return 0; sleep 10; done; return 1; }
get hkust-nlp/Llama-3.1-8B-SimpleRL-Zoo & twin=$!
get NousResearch/Meta-Llama-3.1-8B || die "download of the plain model"; say "the plain Llama is here"
while pgrep -f '[v]otes/(run|key|unstick|rounds)[.]sh|[s]cripts/(votes|unstick|rounds)[.]py' >/dev/null; do sleep 3; done
one(){ python -u scripts/other_family.py $1 problems_llama.json $R "${@:2}" >> $O/log/llama 2>&1; }
go(){ one "$@" || { say "$1 $2 once more"; sleep 20; one "$@"; } || die "$*: $(grep -E 'Error|does not run|about other' $O/log/llama | tail -n 1 | cut -c1-300)"; say "$1 $2 done"; }
go judge files --dir .; wait $twin || die "download of the RL twin"; go judge twin
python scripts/other_family.py verdict problems_llama.json $R > $O/verdict_llama.json.tmp 2> $O/log/verdict_llama || die verdict; mv $O/verdict_llama.json.tmp $O/verdict_llama.json; say LLAMAEND
