#!/usr/bin/env bash
# watchq.sh SCRATCH REPO SEEN: sync outputs; return when history has more than SEEN lines. Never stops the session.
D=$1; R=$2; SEEN=$3; bad=0; export COLUMNS=200
while :; do
  o=$(timeout 90 colab exec -s ${S:-step1b} -f $D/statq.py --timeout 60 2>&1)
  { date +%T; echo "$o"; } > $D/lastq${S:-}.txt
  if ! grep -q "^QUEUE" <<<"$o"; then bad=$((bad+1)); [ $bad -ge 15 ] && { echo "LOST CONTACT: $o"; exit 4; }; sleep 30; continue; fi
  bad=0; miss=0
  while read -r _ f sz; do
    [ -z "$f" ] && continue
    [ "$(stat -c %s "$R/$f" 2>/dev/null)" = "$sz" ] && continue
    mkdir -p "$(dirname "$R/$f")"; p="$R/$(dirname $f)/.$(basename $f).part"
    timeout 600 colab download -s ${S:-step1b} "/content/step1/$f" "$p" >/dev/null 2>&1
    if [ "$(stat -c %s "$p" 2>/dev/null)" = "$sz" ]; then mv "$p" "$R/$f"; rm -f "$R/$f".part*of*; else miss=1; rm -f "$p"; fi
  done < <(grep '^FILE ' <<<"$o")
  h=$(grep -c '^HIST' <<<"$o")
  [ $h -gt $SEEN ] && [ $miss = 0 ] && { echo "$o" | grep -v ^FILE; exit 0; }
  grep -q "^QUEUE 0" <<<"$o" && grep -q "content/booted" <<<"$o" && { echo "QUEUE PROCESS GONE"; echo "$o"; exit 5; }
  sleep 45
done
