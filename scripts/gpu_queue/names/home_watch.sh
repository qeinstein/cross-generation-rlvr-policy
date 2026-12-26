#!/usr/bin/env bash
# home_watch.sh SCRATCH SESSION [WORD]: every 90 s copy new files of keep/ to SCRATCH/keep (checked by checksum), so that a lost card costs little. Ends when the listing matches WORD (a pattern). Exit 5: no answer 20 times in a row.
D=$1; S=$2; W=${3:-SEEDEND|FAILED}; miss=0; mkdir -p $D/keep $D/wt; cat > $D/list.py <<'P'
import subprocess as s
print(s.run("cd /content/n2; echo ALIVE; cp log/* keep/log/ 2>/dev/null || { mkdir -p keep/log; cp log/* keep/log/; }; find keep -type f ! -name '*.tmp' -exec md5sum {} +; echo ---; pgrep -f '[n]ames/home.sh' >/dev/null || grep -q SEEDEND keep/progress || echo 'FAILED home.sh is not running'; tail -n 3 keep/progress; grep -E '% right|Error' log/home | tail -n 6 | cut -c1-200",shell=True,capture_output=True,text=True).stdout)
P
while :; do
  o=$(timeout 80 colab exec -s $S -f $D/list.py --timeout 60 2>&1)
  if ! grep -q ALIVE <<<"$o"; then miss=$((miss+1)); [ $miss -ge 20 ] && { echo "LOST CONTACT"; exit 5; }; sleep 20; continue; fi
  miss=0; { date; sed -n '/^---/,$p' <<<"$o"; } > $D/last_home.txt; bad=0
  while read -r m f; do
    [ "$(md5sum < $D/$f 2>/dev/null | cut -c1-32)" = $m ] && continue
    mkdir -p "$(dirname $D/$f)"; rm -f $D/wt/now; timeout 200 colab download -s $S /content/n2/$f $D/wt/now </dev/null >/dev/null 2>&1; [ -e $D/wt/now ] || { bad=$((bad+1)); continue; }
    case $f in keep/log/*|keep/progress) mv -f $D/wt/now $D/$f 2>/dev/null;; *) [ "$(md5sum < $D/wt/now 2>/dev/null | cut -c1-32)" = $m ] && mv -f $D/wt/now $D/$f || bad=$((bad+1));; esac
  done < <(grep -E '^[0-9a-f]{32}  keep/' <<<"$o")
  grep -qE "$W" <<<"$o" && [ $bad = 0 ] && { cat $D/last_home.txt; break; }; sleep 90
done
