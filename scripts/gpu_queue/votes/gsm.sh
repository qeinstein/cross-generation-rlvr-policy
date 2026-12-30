#!/usr/bin/env bash
# PREREGISTERED_FAMILIES.md, "RL's home ground": plain model, both files and own normal RL on GSM8K's 1,319 test problems, both families, greedy and with the makers' settings. Runs in /content/gsm after sampled.sh, writes /content/vt/out/{mistral,llama}_gsm{,_t1}. Started again it goes on where it was.
cd /content/gsm || exit 1; O=/content/vt/out; F=/content/smp; exec 9>.lock_gsm; flock -n 9 || { echo "already running"; exit 0; }
[ ! -e $O/progress_gsm ] || mv $O/progress_gsm $O/progress_gsm.$(date +%s)
T=$(date +%s); say(){ echo "$(date +%T) $(( $(date +%s)-T ))s $*" | tee -a $O/progress_gsm; }; die(){ say "FAILED $*"; exit 1; }
export PATH=/content/v/bin:$PATH PYTHONPATH=. HF_HUB_DISABLE_TELEMETRY=1 VLLM_RAISE_ON_LOGIT_NANS=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p $O/log; for f in mistral llama; do for x in gsm_$f.json $F/$f/q4_sft_s42.pt $F/$f/q4_sftbase_s42.pt; do [ -s $x ] || die "$x is missing"; done; done; say "waits for the second reading"
idle=0; while :; do  # two minutes of patience, in case the second reading is started again
  if pgrep -f '[v]otes/(family|sampled)[.]sh|[s]cripts/other_family[.]py' > /dev/null; then idle=0; elif grep -q SAMPLEDEND $O/progress_sampled; then break; else idle=$((idle+1)); [ $idle -lt 40 ] || die "the second reading did not end well"; fi; sleep 3; done
for i in $(seq 60); do u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); [ "${u:-0}" -lt 1500 ] && break; [ $i -lt 60 ] || die "the card is not free: $u MiB"; sleep 3; done
j(){ local f=$1 t=$2 name="$1 $3 ${4:-} $2" d=$O/${1}_gsm$2; mkdir -p $d; set -- python -u scripts/other_family.py judge gsm_$f.json $d $3 --host $f --dir $F/$f ${4:+--only $4} ${t:+--sampled}
  "$@" >> $O/log/gsm 2>&1 || { say "$name once more"; sleep 20; "$@" >> $O/log/gsm 2>&1; } || die "$name: $(grep -E 'Error|does not run|about other' $O/log/gsm | tail -n 1 | cut -c1-300)"; say "$name done"; }
for f in mistral llama; do for t in "" _t1; do j $f "$t" twin; j $f "$t" files SA; done; done   # the comparison with normal RL first
for t in "" _t1; do j mistral "$t" files B; j llama "$t" without; done
for f in mistral llama; do for t in "" _t1; do d=$O/${f}_gsm$t; python scripts/other_family.py verdict gsm_$f.json $d --host $f > $d/verdict.json.tmp 2>> $O/log/gsm || die "verdict $f $t"; mv $d/verdict.json.tmp $d/verdict.json; done; done; say GSMEND
