#!/bin/bash
# race.sh JOB PAYLOAD OUT MAX OFFER...: rents the offers, keeps the first machine that boots, gives back the others, then runs the job there
JOB=$1; PAY=$2; OUT=$3; MAX=$4; shift 4; D=$(dirname "$0"); T0=$(date +%s); IDS=(); KEEP=
back(){ for i in "${IDS[@]}"; do [ "$i" = "$KEEP" ] || vastai destroy instance "$i" -y 2>&1 | tail -1; done; }
trap back EXIT
for o in "$@"; do i=$(vastai create instance $o --image vastai/pytorch:2.12.1-cuda-12.6.3-py312-24.04-2026-12-18 --disk ${DISK:-50} ${BID:+--bid_price $BID} --ssh --direct --cancel-unavail --raw 2>/dev/null | python3 -c "import json,sys; print(json.load(sys.stdin).get('new_contract',''))" 2>/dev/null); echo "offer $o machine $i"; [ -n "$i" ] && IDS+=("$i"); done
[ ${#IDS[@]} = 0 ] && { echo NOMACHINE; exit 1; }
while [ -z "$KEEP" ]; do
  [ $(( $(date +%s) - T0 )) -gt 1200 ] && { echo NOBOOT; exit 1; }; sleep 8
  KEEP=$(vastai show instances --raw 2>/dev/null | python3 -c "
import json,sys
print(next((str(o['id']) for o in json.load(sys.stdin) if str(o['id']) in sys.argv[1:] and o['actual_status']=='running'),''))" "${IDS[@]}")
done
echo "$(( $(date +%s) - T0 ))s keep $KEEP"; back; trap - EXIT; echo "$KEEP" > "$D/g1_id"
exec bash "$D/vast_job.sh" "$KEEP" "$PAY" "$JOB" "$OUT" "$MAX"
