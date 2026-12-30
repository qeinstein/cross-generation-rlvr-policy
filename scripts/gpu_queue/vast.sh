#!/usr/bin/env bash
# vast.sh SCRATCH REPO HOST PORT start|watch [SEEN]
#   start: check the card's power limit, then upload code, jobs and the nine adapters to a rented Vast.ai machine and start the queue. Safe to repeat.
#   watch: copy results and logs back every 45 s; return when more than SEEN jobs have ended, or contact is lost.
# No token is sent: the models are public. Existing local results are never overwritten. It never stops the machine.
set -u; D=$1; R=$2; H=root@$3; P=$4; cd "$R"
K="-i ${VAST_KEY:-$HOME/.ssh/vast_agent} -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile=$D/vast_hosts -o ConnectTimeout=20 -o ServerAliveInterval=15 -o ServerAliveCountMax=4 -o LogLevel=ERROR"
on() { timeout 120 ssh $K -p $P $H "$@"; }
case $5 in
start)
  # look at the card before anything is downloaded: downloads cost money, and a card can be capped far below its normal power
  on 'nvidia-smi --query-gpu=name,power.limit,power.default_limit --format=csv,noheader,nounits | awk -F", " "{print; if (\$2 < 0.6 * \$3) bad = 1} END {exit bad}"' ||
    { echo "NOT STARTED: the power limit is under 60% of normal, or no answer. Nothing was downloaded."; [ "${FORCE:-0}" = 1 ] || exit 7; }
  on 'touch ~/.no_auto_tmux; mkdir -p /content/step1 /content/jobs /content/logs; command -v rsync >/dev/null || { apt-get -qq update; apt-get -qq install -y rsync; } >/dev/null 2>&1; command -v rsync; nvidia-smi -L; df -h /content | tail -1' || exit 6
  A=results/adapters_v2/7b_1.7b
  rsync -azR --exclude=__pycache__ -e "ssh $K -p $P" src scripts tests $A/{port,dpo,sft}_s{42,123,456}.{pt,json} $A/cache_rollouts_student_s{42,123}_m2048.pt $(ls $A/p3_*_s42.{pt,json} 2>/dev/null) $H:/content/step1/ || exit 6
  # held-out results we already have, so a second machine continues where the first one stopped
  G=results/step1_teacher_eval/generations; f=$(ls $G/student_1.7b__dev__* $G/student_1.7b+{port,dpo,sft}_s{42,123,456}__dev__* $G/student_1.7b+p3_*__dev__*.gz $G/rast_7b_1.7b{,_float16}__dev__* 2>/dev/null)
  [ -z "$f" ] || rsync -azR -e "ssh $K -p $P" $f $H:/content/step1/ || exit 6
  rsync -az -e "ssh $K -p $P" ${JOBS:-scripts/gpu_queue/jobs_vast}/ $H:/content/jobs/ || exit 6
  on 'cp /content/jobs/_queue/*.sh /content/; pgrep -f "^bash (boot|queue).sh" >/dev/null && echo ALREADY RUNNING || { cd /content; setsid nohup bash boot.sh > logs/boot.log 2>&1 < /dev/null & echo STARTED; }';;
watch)
  bad=0; mkdir -p "$D/vastlogs"
  while :; do
    s=$(on 'cat /content/history 2>/dev/null | sed "s/^/HIST /"; echo "CUR $(cat /content/current 2>/dev/null)"; pgrep -f "^bash (boot|queue).sh" >/dev/null && echo ALIVE || echo GONE; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; df -h /content | tail -1')
    if ! grep -qE "^(ALIVE|GONE)$" <<<"$s"; then bad=$((bad+1)); [ $bad -ge 15 ] && { echo "LOST CONTACT"; exit 4; }; sleep 30; continue; fi
    { date +%T; echo "$s"; } > "$D/vast_last.txt"
    ok=1; rsync -az --ignore-existing --exclude='cache_*' --exclude='*.tmp' --exclude='.*' -e "ssh $K -p $P" $H:/content/step1/results/ results/ || ok=0
    rsync -az -e "ssh $K -p $P" $H:/content/logs/ "$D/vastlogs/" || ok=0
    for f in results/step1_teacher_eval/generations/*.part*of*; do [ -e "${f%.part*}" ] && rm -f "$f"; done  # pieces of finished files
    if [ $ok = 1 ]; then
      bad=0; [ $(grep -c ^HIST <<<"$s") -gt ${6:-0} ] && { echo "$s"; exit 0; }
      grep -q ^GONE <<<"$s" && { echo "QUEUE GONE"; echo "$s"; tail -5 "$D/vastlogs/boot.log"; exit 5; }
    else bad=$((bad+1)); [ $bad -ge 15 ] && { echo "CANNOT COPY RESULTS"; exit 4; }; fi
    sleep ${EVERY:-45}
  done;;
esac
