#!/usr/bin/env bash
# watch.sh SCRATCH SESSION [key|unstick|rounds|llama|shots|without|mistral|sampled|gsm|rest]: every 90 s copy new files of out/ to SCRATCH/votes_out (judged by checksum), so that a lost card costs little. Ends at VOTESEND (or at the end of key.sh, unstick.sh or rounds.sh) or FAILED once everything is here. Exit 5: the session is gone, or no answer 20 times in a row. Exit 1: FAILED.
D=$1; S=$2; END=VOTESEND; RUN=run.sh; PRO=progress; LOG="none out/log/shift"; [ "$3" = key ] && { END=KEYEND; RUN=key.sh; PRO=progress_key; LOG="key out/log/key2"; }; [ "$3" = unstick ] && { END=UNSTICKEND; RUN=unstick.sh; PRO=progress_unstick; LOG=unstick; }; [ "$3" = rounds ] && { END=ROUNDSEND; RUN=rounds.sh; PRO=progress_rounds; LOG=rounds; }; [ "$3" = llama ] && { END=LLAMAEND; RUN=llama.sh; PRO=progress_llama; LOG=llama; }; [ "$3" = shots ] && { END=SHOTSEND; RUN=llama_shots.sh; PRO=progress_shots; LOG=shots; }; [ "$3" = mistral ] && { END=FAMILYEND; RUN=family.sh; PRO=progress_mistral; LOG=mistral; }; [ "$3" = sampled ] && { END=SAMPLEDEND; RUN=sampled.sh; PRO=progress_sampled; LOG=sampled; }; [ "$3" = gsm ] && { END=GSMEND; RUN=gsm.sh; PRO=progress_gsm; LOG=gsm; }; [ "$3" = rest ] && { END=RESTEND; RUN=rest.sh; PRO=progress_rest; LOG=rest; }; [ "$3" = without ] && { END=WITHOUTEND; RUN=llama_without.sh; PRO=progress_without; LOG=without; }; O=$D/votes_out; miss=0; mkdir -p $O $D/wt_$END; sed "s/RUN/$RUN/g; s/ENDWORD/$END/; s/PRO/$PRO/g; s#LOGS#$LOG#" > $D/listv_$END.py <<'P'
import subprocess as s
print(s.run("cd /content/vt; echo ALIVE; find out -type f ! -name '*.tmp' -exec md5sum {} +; echo ---; pgrep -f '[v]otes/RUN' >/dev/null || grep -q ENDWORD out/PRO || echo 'FAILED RUN is not running'; tail -n 2 out/PRO; tail -qn 1 out/log/LOGS | tr '\\r' '\\n' | tail -n 2 | cut -c1-200 | sed 's/^/  /'", shell=True, capture_output=True, text=True).stdout)
P
while :; do
  o=$(timeout 80 colab exec -s $S -f $D/listv_$END.py --timeout 60 2>&1)
  if ! grep -q ALIVE <<<"$o"; then grep -q "Session '$S' not found" <<<"$o" && { echo "SESSION GONE $(date +%T)"; exit 5; }; miss=$((miss+1)); [ $miss -ge 20 ] && { echo "LOST CONTACT"; exit 5; }; sleep 20; continue; fi
  miss=0; { date; sed -n '/^---/,$p' <<<"$o"; } > $D/last_$END.txt; bad=0
  while read -r m f; do
    t=$O/${f#out/}; [ "$(md5sum < $t 2>/dev/null | cut -c1-32)" = $m ] && continue
    mkdir -p "$(dirname $t)"; rm -f $D/wt_$END/now; timeout 200 colab download -s $S /content/vt/$f $D/wt_$END/now </dev/null >/dev/null 2>&1; [ -e $D/wt_$END/now ] || { bad=$((bad+1)); continue; }
    case $f in out/log/*|out/progress*) mv -f $D/wt_$END/now $t;; *.part.json.gz) gzip -t $D/wt_$END/now 2>/dev/null && mv -f $D/wt_$END/now $t || bad=$((bad+1));; *) [ "$(md5sum < $D/wt_$END/now | cut -c1-32)" = $m ] && mv -f $D/wt_$END/now $t || bad=$((bad+1));; esac
  done < <(grep -E '^[0-9a-f]{32}  out/' <<<"$o")
  n=$(sed -n '/^---/,$p' <<<"$o" | grep -E " done|ready" | tail -1); [ -n "$n" ] && [ "$n" != "$last" ] && { echo "$n"; last=$n; }
  grep -qE "^([0-9:]+ [0-9]+s )?($END|FAILED)" <<<"$o" && [ $bad = 0 ] && { cat $D/last_$END.txt; grep -qE "^([0-9:]+ [0-9]+s )?FAILED" <<<"$o" && exit 1; break; }; sleep 90
done
