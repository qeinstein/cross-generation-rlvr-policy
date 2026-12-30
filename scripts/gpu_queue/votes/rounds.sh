#!/usr/bin/env bash
# PREREGISTERED_ROUNDS.md on the card of the vote test: waits until the hint test is over, then six rounds of practice and one judging. Runs in /content/vr, reads /content/vt/out/{none,shift}, writes /content/vt/out/rounds. Started again it goes on where it was.
cd /content/vr; O=/content/vt/out; R=$O/rounds; exec 6>.lock_rounds; flock -n 6 || { echo "already running"; exit 0; }
[ ! -e $O/progress_rounds ] || mv $O/progress_rounds $O/progress_rounds.$(date +%s)
T=$(date +%s); say(){ echo "$(date +%T) $(( $(date +%s)-T ))s $*" | tee -a $O/progress_rounds; }; die(){ say "FAILED $*"; exit 1; }
[ -e $O/verdict_rounds.json ] && { say ROUNDSEND; exit 0; }
export PATH=/content/v/bin:$PATH PYTHONPATH=. HF_HUB_DISABLE_TELEMETRY=1 VLLM_RAISE_ON_LOGIT_NANS=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p $R; for f in votes_small.json.gz check.json; do [ -e $R/$f ] || { cp $O/none/$f $R/$f.tmp && mv $R/$f.tmp $R/$f; } || die copy; done; say "rounds wait for the card"
while pgrep -f '[v]otes/(run|key|unstick)[.]sh|[s]cripts/(votes|unstick)[.]py' >/dev/null; do sleep 3; done
for i in $(seq 60); do [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -lt 1500 ] && break; sleep 3; done; say "rounds start"  # one job on the card at a time; the hint test may also have failed, this one does not need it
one(){ python -u scripts/rounds.py $1 problems_rounds.json $R "${@:2}" >> $O/log/rounds 2>&1; }
go(){ one "$@" || { say "$1 $2 once more"; sleep 20; one "$@"; } || die "$*: $(grep -E 'Error|do not run|does not run|about other' $O/log/rounds | tail -n 1 | cut -c1-300)"; say "$1 $2 done"; }
go train 1; for r in 2 3 4 5 6; do go write $r; go train $r; done
go judge --shift /content/vt/p4_n1024_e3_s42.pt --shift-check $O/shift/check.json
python scripts/rounds.py verdict $R > $O/verdict_rounds.json.tmp 2> $O/log/verdict_rounds || die verdict; mv $O/verdict_rounds.json.tmp $O/verdict_rounds.json; say ROUNDSEND
