#!/usr/bin/env bash
# keep.sh SCRATCH: ask for a card, send the rest of the work (with every answer copied so far), copy results, and start over when Colab takes the card away. Its log is SCRATCH/keep.log. Ends at RESTEND, or with an error that needs a look.
D=$1; R=$(cd "$(dirname "$0")/../../.." && pwd); L=$D/keep.log; bad=0; export COLAB_CLI_ASSIGN_RETRIES=0; say(){ echo "$(date +%T) $*" | tee -a $L; }
exec 9>$D/.lock_keep; flock -n 9 || { echo "already running"; exit 0; }
while :; do
  bash $D/send_rest.sh x pack >> $L 2>&1 || { say "PACKING FAILED"; exit 8; }  # before a card is held
  say "asking for a card"; bash $R/scripts/gpu_queue/acquire_al.sh $D >> $L 2>&1 9>&- || { say "ASKING ENDED with $?"; exit 2; }
  s=$(cat $D/got); say "CARD $s"
  if bash $D/send_rest.sh $s >> $L 2>&1; then say "RUNS on $s"; bad=0; else bad=$((bad+1)); say "sending failed ($bad)"; [ $bad -ge 5 ] && exit 7; sleep 20; continue; fi
  bash $R/scripts/gpu_queue/votes/watch.sh $D $s rest 2>/dev/null 9>&- | while read -r l; do say "$l"; done; rc=${PIPESTATUS[0]}
  [ $rc = 5 ] && { say "LOST $s"; continue; }; say "ENDED with $rc"; exit $rc
done
