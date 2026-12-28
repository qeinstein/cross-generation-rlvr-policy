#!/usr/bin/env bash
# PREREGISTERED_FAMILIES.md, second reading: all arms of both families once more with the settings the makers of the RL versions test with (temperature 1.0, top-p 0.95). Runs in /content/smp, writes /content/vt/out/{mistral,llama}_t1. Started again it goes on where it was.
cd /content/smp; O=/content/vt/out; exec 8>.lock_sampled; flock -n 8 || { echo "already running"; exit 0; }
[ ! -e $O/progress_sampled ] || mv $O/progress_sampled $O/progress_sampled.$(date +%s)
T=$(date +%s); say(){ echo "$(date +%T) $(( $(date +%s)-T ))s $*" | tee -a $O/progress_sampled; }; die(){ say "FAILED $*"; exit 1; }
export PATH=/content/v/bin:$PATH PYTHONPATH=. HF_HUB_DISABLE_TELEMETRY=1 VLLM_RAISE_ON_LOGIT_NANS=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p $O/log $O/mistral_t1 $O/llama_t1 mistral llama; cp -n /content/fam/q4_sft{,base}_s42.pt mistral/; cp -n /content/vl2/q4_sft{,base}_s42.pt llama/; cp -n /content/fam/problems_mistral.json /content/fam/problems_shots.json .; ln -sf problems_shots.json problems_llama.json
while pgrep -f '[v]otes/(family|llama|llama_shots|llama_without)[.]sh' >/dev/null; do sleep 3; done
j(){ local f=$1 name="$1 $2 ${3:-}"; shift; set -- python -u scripts/other_family.py judge problems_$f.json $O/${f}_t1 $1 --host $f --dir $f --sampled ${2:+--only $2}; "$@" >> $O/log/sampled 2>&1 || { say "$name once more"; sleep 20; "$@" >> $O/log/sampled 2>&1; } || die "$name: $(grep -E 'Error|does not run' $O/log/sampled | tail -n 1 | cut -c1-300)"; say "$name done"; }
j mistral twin; j mistral files SA; j llama twin; j llama files SA   # the comparison with normal RL first
j mistral files B; j mistral shots; j llama without; j llama shots
for f in mistral llama; do python scripts/other_family.py verdict problems_$f.json $O/${f}_t1 --host $f > $O/${f}_t1/verdict.json.tmp 2>> $O/log/sampled || die "verdict $f"; mv $O/${f}_t1/verdict.json.tmp $O/${f}_t1/verdict.json; done; say SAMPLEDEND
