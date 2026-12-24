#!/bin/bash
# vast_job.sh INSTANCE_ID PAYLOAD_DIR JOB_SCRIPT OUT_DIR MAX_SECONDS: upload, run, fetch, always destroy
ID=$1; PAY=$2; JOB=$3; OUT=$4; MAX=$5; T0=$(date +%s); mkdir -p "$OUT"; el(){ echo $(( $(date +%s) - T0 )); }
fin(){ for i in 1 2 3; do vastai destroy instance $ID -y 2>&1 | tail -1; sleep 3; n=$(vastai show instances --raw 2>/dev/null | python3 -c "import json,sys; print(sum(o['id']==$ID for o in json.load(sys.stdin)))"); [ "$n" = 0 ] && break; done; echo "$(el)s this machine still there: $n"; }
trap fin EXIT
late(){ [ $(el) -gt $MAX ]; }
addr(){ vastai show instances --raw 2>/dev/null | python3 -c "
import json,sys
for o in json.load(sys.stdin):
    if o['id']==$ID and o['actual_status']=='running':
        p=(o.get('ports') or {}).get('22/tcp'); print(o['public_ipaddr'].strip(), p[0]['HostPort']) if p else print(o['ssh_host'],o['ssh_port'])"; }
until read H P < <(addr) && [ -n "$P" ]; do [ $(el) -gt 600 ] && { echo "NOBOOT"; exit 1; }; sleep 5; done
SSH="ssh -i $HOME/.ssh/vast_agent -p $P -o StrictHostKeyChecking=accept-new -o ConnectTimeout=10 -o ServerAliveInterval=15 root@$H"
until $SSH true 2>/dev/null; do [ $(el) -gt 660 ] && { echo "NOSSH"; exit 1; }; sleep 4; done; echo "$(el)s machine up"
tar cf - -C "$PAY" . | $SSH 'mkdir -p /root/p && tar xf - -C /root/p'; echo "$(el)s uploaded"
$SSH 'cat > /root/p/job.sh' < "$JOB"; $SSH 'cd /root/p && nohup setsid bash job.sh > job.log 2>&1 < /dev/null &' ; echo "$(el)s started"
until $SSH 'grep -q ALLDONE /root/p/job.log' 2>/dev/null; do late && { echo LATE; break; }; sleep 15; $SSH 'cd /root/p && tar czf - --exclude="*.pt" job.log out 2>/dev/null' 2>/dev/null | tar xzf - -C "$OUT" 2>/dev/null; done
$SSH 'cd /root/p && tar cf - job.log out' | tar xf - -C "$OUT"; echo "$(el)s fetched"
