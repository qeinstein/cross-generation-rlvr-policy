#!/usr/bin/env bash
# PREREGISTERED_FAMILIES.md, "RL's home ground": plain model, file and own normal RL on GSM8K's 1,319 test problems, both families, greedy and with the makers' settings. Runs in /content/gsm after sampled.sh, writes /content/vt/out/{mistral,llama}_gsm{,_t1}. Started again it goes on where it was.
cd /content/gsm; O=/content/vt/out; exec 9>.lock_gsm; flock -n 9 || { echo "already running"; exit 0; }
[ ! -e $O/progress_gsm ] || mv $O/progress_gsm $O/progress_gsm.$(date +%s)
T=$(date +%s); say(){ echo "$(date +%T) $(( $(date +%s)-T ))s $*" | tee -a $O/progress_gsm; }; die(){ say "FAILED $*"; exit 1; }
export PATH=/content/v/bin:$PATH PYTHONPATH=. HF_HUB_DISABLE_TELEMETRY=1 VLLM_RAISE_ON_LOGIT_NANS=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p $O/log; say "waits for the second reading"
while pgrep -f '[v]otes/(family|sampled)[.]sh' >/dev/null; do sleep 3; done; grep -q SAMPLEDEND $O/progress_sampled || die "the second reading ended with an error"
j(){ local f=$1 what=$2 t=$3 d; d=$O/${f}_gsm$t; mkdir -p $d; set -- python -u scripts/other_family.py judge gsm_$f.json $d $what --host $f --dir /content/smp/$f; [ $what = files ] && set -- "$@" --only SA; [ -z "$t" ] || set -- "$@" --sampled
  "$@" >> $O/log/gsm 2>&1 || { say "$f $what $t once more"; sleep 20; "$@" >> $O/log/gsm 2>&1; } || die "$f $what $t: $(grep -E 'Error|does not run' $O/log/gsm | tail -n 1 | cut -c1-300)"; say "$f $what $t done"; }
for f in mistral llama; do for t in "" _t1; do j $f twin "$t"; j $f files "$t"; python scripts/other_family.py verdict gsm_$f.json $O/${f}_gsm$t --host $f > $O/${f}_gsm$t/verdict.json.tmp 2>> $O/log/gsm || die "verdict $f $t"; mv $O/${f}_gsm$t/verdict.json.tmp $O/${f}_gsm$t/verdict.json; done; done; say GSMEND
