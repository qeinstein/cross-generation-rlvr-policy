#!/usr/bin/env bash
# family.sh NAME (PREREGISTERED_FAMILIES.md): the same two text files as adapters in another family, against its own normal RL. Runs in /content/fam, writes /content/vt/out/NAME. Started again it goes on where it was.
F=$1; [ "$F" = mistral ] || { echo "which family?"; exit 2; }
cd /content/fam; O=/content/vt/out; R=$O/$F; exec 7>.lock_family; flock -n 7 || { echo "already running"; exit 0; }
[ ! -e $O/progress_$F ] || mv $O/progress_$F $O/progress_$F.$(date +%s)
T=$(date +%s); say(){ echo "$(date +%T) $(( $(date +%s)-T ))s $*" | tee -a $O/progress_$F; }; die(){ say "FAILED $*"; exit 1; }
export PATH=/content/v/bin:$PATH PYTHONPATH=. HF_HUB_DISABLE_TELEMETRY=1 VLLM_RAISE_ON_LOGIT_NANS=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p $O/log $R; pgrep -f '[v]otes/llama(_without|_shots)?[.]sh' >/dev/null && die "an older test still has the card"
case $F in mistral) HOST=mistralai/Mistral-7B-v0.1; TWIN=hkust-nlp/Mistral-7B-v0.1-SimpleRL-Zoo; PAIR=7b_mistral7b;; esac
need=60; H=~/.cache/huggingface/hub/models--; [ -d $H${HOST/\//--} ] && [ -d $H${TWIN/\//--} ] && need=5; [ "$(df --output=avail -BG /root | tail -n 1 | tr -dc 0-9)" -ge $need ] || die "less than $need GB of disk left"
get(){ for i in 1 2 3; do python -c "import sys; from huggingface_hub import snapshot_download as d; d(sys.argv[1], allow_patterns=['*.json', 'model*.safetensors', 'tokenizer*'])" "$1" >> $O/log/get_$F 2>&1 && return 0; sleep 10; done; return 1; }
get $TWIN 7>&- & twin=$!; trap 'kill $twin 2>/dev/null' EXIT; get $HOST || die "download of the plain model"; say "the plain model is here"
run(){ local name=$1; shift; "$@" >> $O/log/$F 2>&1 || { say "$name once more"; sleep 20; "$@" >> $O/log/$F 2>&1; } || die "$name: $(grep -E 'Error|does not run|settings' $O/log/$F | tail -n 1 | cut -c1-300)"; say "$name done"; }
run install python scripts/other_family.py install gadget_file.json.gz $F
run problems python scripts/other_family.py problems_for problems_shots.json $F problems_$F.json; cp problems_$F.json $R/
P="--seeds 42 --n-prompts 1024 --arm sft --like 7b_llama8b/q4_sft --pass-tokens 0"
run "training S" python -u scripts/compile_v2.py fit --pair $PAIR --name q4_sft $P; cp results/adapters_v2/$PAIR/q4_sft_s42.* .; cp results/adapters_v2/$PAIR/q4_sft_s42.* $R/
run "training B" python -u scripts/compile_v2.py fit --pair ${PAIR}_base --name q4_sftbase $P; cp results/adapters_v2/${PAIR}_base/q4_sftbase_s42.* .; cp results/adapters_v2/${PAIR}_base/q4_sftbase_s42.* $R/
J="python -u scripts/other_family.py judge problems_$F.json $R --host $F"
run "judging S B A" $J files --dir .; run "judging F G" $J shots
run check python -u scripts/other_family.py check problems_$F.json $R --host $F --dir . --log $O/log/$F
wait $twin || die "download of the RL twin"; run "judging R" $J twin
python scripts/other_family.py verdict problems_$F.json $R --host $F > $R/verdict.json.tmp 2>> $O/log/$F || die verdict; mv $R/verdict.json.tmp $R/verdict.json; say FAMILYEND
