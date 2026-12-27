#!/usr/bin/env bash
# watch.sh SCRATCH SESSION: every 90 s copy new files of out/ to SCRATCH/votes_out (judged by checksum), so that a lost card costs little. Ends at VOTESEND or FAILED once everything is here. Exit 5: no answer 20 times in a row.
D=$1; S=$2; O=$D/votes_out; miss=0; mkdir -p $O $D/wt; cat > $D/listv.py <<'P'
import subprocess as s
print(s.run("cd /content/vt; echo ALIVE; find out -type f ! -name '*.tmp' -exec md5sum {} +; echo ---; pgrep -f '[v]otes/run.sh' >/dev/null || grep -q VOTESEND out/progress || echo 'FAILED run.sh is not running'; tail -n 2 out/progress; tail -qn 1 out/log/none out/log/shift | tr '\\r' '\\n' | tail -n 2 | cut -c1-200", shell=True, capture_output=True, text=True).stdout)
P
while :; do
  o=$(timeout 80 colab exec -s $S -f $D/listv.py --timeout 60 2>&1)
  if ! grep -q ALIVE <<<"$o"; then miss=$((miss+1)); [ $miss -ge 20 ] && { echo "LOST CONTACT"; exit 5; }; sleep 20; continue; fi
  miss=0; { date; sed -n '/^---/,$p' <<<"$o"; } > $D/last_votes.txt; bad=0
  while read -r m f; do
    t=$O/${f#out/}; [ "$(md5sum < $t 2>/dev/null | cut -c1-32)" = $m ] && continue
    mkdir -p "$(dirname $t)"; rm -f $D/wt/now; timeout 200 colab download -s $S /content/vt/$f $D/wt/now </dev/null >/dev/null 2>&1; [ -e $D/wt/now ] || { bad=$((bad+1)); continue; }
    case $f in out/log/*|out/progress) mv -f $D/wt/now $t;; *) [ "$(md5sum < $D/wt/now | cut -c1-32)" = $m ] && mv -f $D/wt/now $t || bad=$((bad+1));; esac
  done < <(grep -E '^[0-9a-f]{32}  out/' <<<"$o")
  n=$(sed -n '/^---/,$p' <<<"$o" | grep -E " done|ready" | tail -1); [ -n "$n" ] && [ "$n" != "$last" ] && { echo "$n"; last=$n; }
  grep -qE "VOTESEND|FAILED" <<<"$o" && [ $bad = 0 ] && { cat $D/last_votes.txt; break; }; sleep 90
done
