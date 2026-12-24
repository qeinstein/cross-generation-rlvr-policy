#!/bin/bash
# vast_job.sh INSTANCE_ID PAYLOAD_DIR JOB_SCRIPT OUT_DIR MAX_SECONDS: upload, run, fetch, always destroy
ON=$ATTACH; ID=$1; PAY=$2; JOB=$3; OUT=$4; MAX=$5; T0=$(date +%s); mkdir -p "$OUT"; el(){ echo $(( $(date +%s) - T0 )); }
fin(){ if [ "$ON" = 1 ] && [ "$GOT" != 1 ]; then vastai stop instance $ID 2>&1 | tail -1; echo "$(el)s results NOT fetched: machine stopped, its disk is kept"; return; fi
  for i in 1 2 3; do vastai destroy instance $ID -y 2>&1 | tail -1; sleep 3; n=$(vastai show instances --raw 2>/dev/null | python3 -c "import json,sys; print(sum(o['id']==$ID for o in json.load(sys.stdin)))"); [ "$n" = 0 ] && break; done; echo "$(el)s this machine still there: $n"; }
trap 'kill $LIFE 2>/dev/null; fin' EXIT
late(){ [ $(el) -gt $MAX ]; }
addr(){ vastai show instances --raw 2>/dev/null | python3 -c "
import json,sys
for o in json.load(sys.stdin):
    if o['id']==$ID and o['actual_status']=='running':
        p=(o.get('ports') or {}).get('22/tcp'); print(o['public_ipaddr'].strip(), p[0]['HostPort']) if p else print(o['ssh_host'],o['ssh_port'])"; }
until read H P < <(addr) && [ -n "$P" ]; do [ $(el) -gt 600 ] && { echo "NOBOOT"; exit 1; }; sleep 5; done
SSH="ssh -i $HOME/.ssh/vast_agent -p $P -o StrictHostKeyChecking=accept-new -o ConnectTimeout=10 -o ServerAliveInterval=15 root@$H"
until $SSH true 2>/dev/null; do [ $(el) -gt 660 ] && { echo "NOSSH"; exit 1; }; sleep 4; done; echo "$(el)s machine up"
# every step is repeated until the machine confirms it: a lost connection must not leave a paid machine idle
tries(){ for n in 1 2 3 4 5 6; do "$@" && return 0; sleep 5; done; echo "FAILED: $1"; exit 1; }
up(){ tar cf - -C "$PAY" . | timeout 900 $SSH 'mkdir -p /root/p && tar xf - -C /root/p && echo GOT' 2>/dev/null | grep -q GOT; }
send(){ timeout 60 $SSH 'cat > /root/p/job.sh; md5sum < /root/p/job.sh' < "$JOB" 2>/dev/null | grep -q "$(md5sum < "$JOB" | cut -d" " -f1)"; }
start(){ timeout 60 $SSH '[ -e /root/p/job.log ] || (cd /root/p; nohup setsid bash job.sh > job.log 2>&1 < /dev/null &); sleep 2; [ -e /root/p/job.log ] && echo ON' < /dev/null 2>/dev/null | grep -q ON; }
[ -n "$ATTACH" ] || { tries up; echo "$(el)s uploaded"; tries send; }  # ATTACH=1: the job already runs, only watch it
tries start; ON=1; echo "$(el)s started"
while sleep 60 && kill -0 $$; do timeout 40 $SSH 'touch /root/p/alive' < /dev/null 2>/dev/null; done & LIFE=$!  # the machine stops itself 10 minutes after the last of these
until timeout 60 $SSH 'grep -q ALLDONE /root/p/job.log' 2>/dev/null; do late && { echo LATE; break; }; sleep 15; timeout 120 $SSH 'cd /root/p && tar czf - --exclude="*.pt" --exclude=out/data job.log out 2>/dev/null' 2>/dev/null | tar xzf - -C "$OUT" 2>/dev/null; done
# results first, then the data of the hosts, which is large
fetch(){ local m; m=$(timeout 300 $SSH "cd /root/p && mkdir -p out/data && tar czf /root/o.tgz $1 && md5sum < /root/o.tgz" 2>/dev/null | tail -1); timeout 1800 $SSH 'cat /root/o.tgz' > "$OUT/o.tgz" 2>/dev/null
  [ -n "$m" ] && [ "$m" = "$(md5sum < "$OUT/o.tgz")" ] && tar xzf "$OUT/o.tgz" -C "$OUT" && rm "$OUT/o.tgz"; }
tries fetch "--exclude=out/data job.log out"; echo "$(el)s results fetched"; tries fetch out/data; GOT=1; echo "$(el)s fetched"
