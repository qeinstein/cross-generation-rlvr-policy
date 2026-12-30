#!/usr/bin/env bash
# PREREGISTERED_WORKOUT.md on the card of the vote test: waits for run.sh to end, then trains on the same answers marked by the key (K), then a second round (K2).
# Runs in /content/vk (its own copy of the code); reads /content/vt/out/none; writes /content/vt/out/{key,key2}, so that watch.sh copies it. Started again it goes on where it was.
cd /content/vk; O=/content/vt/out; exec 8>.lock; flock -n 8 || { echo "already running"; exit 0; }
[ ! -e $O/progress_key ] || mv $O/progress_key $O/progress_key.$(date +%s)
T=$(date +%s); say(){ echo "$(date +%T) $(( $(date +%s)-T ))s $*" | tee -a $O/progress_key; }; die(){ say "FAILED $*"; exit 1; }
until grep -q VOTESEND $O/progress 2>/dev/null; do grep -q FAILED $O/progress 2>/dev/null && die "the vote test ended with an error"; sleep 5; done
export PATH=/content/v/bin:$PATH PYTHONPATH=. HF_HUB_DISABLE_TELEMETRY=1 VLLM_RAISE_ON_LOGIT_NANS=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p $O/key $O/key2; cp -n $O/none/votes_*.json.gz $O/none/check.json $O/none/greedy__start.json.gz $O/key/; say "key starts"
go(){ while pgrep -f '[v]otes/unstick.sh' >/dev/null; do sleep 5; done; python -u scripts/votes.py $1 problems.json $O/$2 --start "$3" "${@:4}" >> $O/log/$2 2>&1 || die "$2 $1: $(grep -E 'Error|differ|about other|do not run' $O/log/$2 | tail -n 1 | cut -c1-300)"; say "$2 $1 done"; }
go train key none --key --sizes full; go judge key none --sizes full
B=$(python scripts/votes.py best $O/key) || die best; say "K takes $B"
F=$O/key2/greedy__start.json.gz; [ -e $F ] || { cp $O/key/greedy__$(basename "$B" .pt).json.gz $F.tmp && mv $F.tmp $F; } || die copy  # the same adapter has just answered these problems
go write key2 "$B"; go train key2 "$B" --key --sizes full; go judge key2 "$B" --sizes full
python scripts/votes.py workout $O/none $O/shift $O/key $O/key2 > $O/verdict_key.json.tmp 2> $O/log/verdict_key || die verdict; mv $O/verdict_key.json.tmp $O/verdict_key.json; say KEYEND
