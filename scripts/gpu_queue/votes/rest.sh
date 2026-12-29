#!/usr/bin/env bash
# What was left when Colab ended the card after 24 hours (2026-12-28, 11:08), on a fresh card: the rest of sampled.sh and all of gsm.sh, the comparisons with normal RL first (PREREGISTERED_FAMILIES.md).
# First of all the pages of PREREGISTERED_READING.md (added 2026-12-28, 16:50).
# Runs in /content/rest (scripts/ src/ problems and gsm files, {mistral,llama}/q4_sft{,base}_s42.pt), writes /content/vt/out/{mistral,llama}_{t1,gsm,gsm_t1}; answers that are there already are kept, also those of an arm that was cut short (judged_X.part.json.gz, written every two minutes). Started again it goes on where it was.
cd /content/rest || exit 1; O=/content/vt/out; mkdir -p $O/log; exec 9>.lock_rest; flock -n 9 || { echo "already running"; exit 0; }
[ ! -e $O/progress_rest ] || mv $O/progress_rest $O/progress_rest.$(date +%s)
T=$(date +%s); say(){ echo "$(date +%T) $(( $(date +%s)-T ))s $*" | tee -a $O/progress_rest; }; die(){ say "FAILED $*"; exit 1; }
for x in mix_list.json gadget_file.json.gz results/adapters_v2/7b_llama8b/q4_sft_s42.json; do [ -s $x ] || die "$x is missing"; done; for f in mistral llama; do for x in gsm_$f.json problems_$f.json reads_$f.json $f/q4_sft_s42.pt $f/q4_sftbase_s42.pt $O/${f}_t1/judged_R.json.gz; do [ -s $x ] || die "$x is missing"; done; done; for k in S A; do [ -s $O/mistral_t1/judged_$k.json.gz ] || die "mistral_t1 $k is missing"; done
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee -a $O/progress_rest
for i in $(seq 60); do u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); [ "${u:-0}" -lt 1500 ] && break; [ $i -lt 60 ] || die "the card is not free: $u MiB"; sleep 3; done
[ -e .env_ok ] || { which uv >/dev/null || pip install -q uv; uv venv -q --allow-existing /content/v --python 3.12 && uv pip install -q --python /content/v/bin/python vllm==0.35.0 --torch-backend=auto datasets sympy psutil && uv pip install -q --python /content/v/bin/python --no-deps accelerate==1.16.0 liger-kernel==0.8.7 && touch .env_ok; } > $O/log/env 2>&1 || die install
export PATH=/content/v/bin:$PATH PYTHONPATH=. HF_HUB_DISABLE_TELEMETRY=1 VLLM_RAISE_ON_LOGIT_NANS=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
get(){ for i in 1 2 3; do python -c "import sys; from huggingface_hub import snapshot_download as d; d(sys.argv[1], allow_patterns=['*.json', 'model*.safetensors', 'tokenizer*'])" "$1" >> $O/log/get_rest 2>&1 && return 0; sleep 10; done; return 1; }
get NousResearch/Meta-Llama-3.1-8B || die "download of Llama"; say ready
{ get hkust-nlp/Mistral-7B-v0.1-SimpleRL-Zoo && get mistralai/Mistral-7B-v0.1 && get hkust-nlp/Llama-3.1-8B-SimpleRL-Zoo; } 9>&- & more=$!; trap 'kill $more 2>/dev/null' EXIT
j(){ local f=$1 kind=$2 t="" p=problems_$1.json; case $kind in gsm*) p=gsm_$f.json;; reads) p=reads_$f.json;; esac; case $kind in *t1) t=--sampled;; esac; local d=$O/${f}_$kind name="$f $kind $3 ${4:-}"; mkdir -p $d
  set -- python -u scripts/other_family.py judge $p $d $3 --host $f --dir $f ${4:+--only $4} $t
  "$@" >> $O/log/rest 2>&1 || { say "$name once more"; sleep 20; "$@" >> $O/log/rest 2>&1; } || die "$name: $(grep -E 'Error|does not run|about other' $O/log/rest | tail -n 1 | cut -c1-300)"; say "$name done"; }
# the file with easy and hard problems (PREREGISTERED_MIX.md): the RL model writes, both families learn it, then GSM8K and MATH
M=$O/mix; r(){ local name=$1; shift; "$@" >> $O/log/rest 2>&1 || { say "$name once more"; sleep 20; "$@" >> $O/log/rest 2>&1; } || die "$name: $(grep -E 'Error|does not run|settings|too few|about other|Move' $O/log/rest | tail -n 1 | cut -c1-300)"; say "$name done"; }
mixfile(){ mkdir -p $M; [ -s $M/answers.json.gz ] || get hkust-nlp/Qwen-2.5-7B-SimpleRL-Zoo || die "download of the RL model"; r "mix write" python -u scripts/other_family.py mixwrite mix_list.json $M/answers.json.gz; r "mix file" python scripts/other_family.py mixfile mix_list.json $M/answers.json.gz gadget_file.json.gz $M/mix_file.json.gz; }
mix(){ local f=$1 pair=7b_mistral7b; [ $f = llama ] && pair=7b_llama8b; local a=$M/$f/q4_mix_s42; mkdir -p $M/$f results/adapters_v2/$pair; if [ -s $a.pt ] && [ -s $a.json ]; then cp $a.* results/adapters_v2/$pair/; else
  r "mix install $f" python scripts/other_family.py install $M/mix_file.json.gz $f; r "mix train $f" python -u scripts/compile_v2.py fit --pair $pair --name q4_mix --seeds 42 --n-prompts 2048 --arm sft --like 7b_llama8b/q4_sft --pass-tokens 0; for x in json pt; do cp results/adapters_v2/$pair/q4_mix_s42.$x $a.$x.tmp && mv $a.$x.tmp $a.$x || die "copy of the adapter $f"; done; fi
  cp $a.pt $f/ || die "copy of the adapter $f"; j $f gsm mix; j $f greedy mix; }
j llama reads reads JKNH; wait $more || die "download of the other models"
for f in llama mistral; do j $f gsm twin; j $f gsm files SA; done; mixfile; mix llama; mix mistral; j llama t1 files SA; for f in llama mistral; do j $f gsm_t1 twin; j $f gsm_t1 files SA; done  # GSM8K first since the reading test failed (2026-12-28, 23:40)
for k in gsm gsm_t1 t1; do j mistral $k files B; j llama $k without; done; j mistral t1 shots; j llama t1 shots; j mistral reads reads JNH
for f in mistral llama; do for k in t1 gsm gsm_t1; do p=gsm_$f.json; [ $k = t1 ] && p=problems_$f.json; d=$O/${f}_$k; python scripts/other_family.py verdict $p $d --host $f > $d/verdict.json.tmp 2>> $O/log/rest || die "verdict $f $k"; mv $d/verdict.json.tmp $d/verdict.json; done; done; say RESTEND
