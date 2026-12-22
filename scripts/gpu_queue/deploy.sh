#!/usr/bin/env bash
# deploy.sh SCRATCH REPO: set up a fresh machine (code, jobs, finished results) and start the queue. Safe to repeat.
D=$1; cd $2
tar czf $D/code2.tgz --exclude=__pycache__ src scripts tests; tar czf $D/j2.tgz -C ${JOBS:-$D/jobs2} .
tar czf $D/res.tgz --exclude='.*.part' --exclude='cache_shift*' $(ls -d results/step1_teacher_eval/generations results/step1_teacher_eval/grades_v2 results/step1_teacher_eval/knowledge results/step1_teacher_eval/rast_engine_ok__*.json results/adapters_v2 2>/dev/null)
ls -la $D/res.tgz | cut -c20-60
want=$(cd $D; md5sum code2.tgz j2.tgz res.tgz | sed 's|  |  /content/|')
cat > $D/md5.py <<P
import subprocess as s
print(s.run("""echo "$want" | md5sum -c""",shell=True,capture_output=True,text=True).stdout)
P
for i in 1 2 3 4 5 6; do
  for f in code2 j2 res; do grep -q "$f.tgz: OK" <<<"$ok" || timeout 400 colab upload -s ${S:-step1b} $D/$f.tgz /content/$f.tgz >/dev/null 2>&1; done
  ok=$(timeout 90 colab exec -s ${S:-step1b} -f $D/md5.py --timeout 60 2>&1); [ $(grep -c ": OK" <<<"$ok") = 3 ] && break; sleep 5
done
[ $(grep -c ": OK" <<<"$ok") = 3 ] || { echo "UPLOAD FAILED: $ok" | cut -c1-400; exit 6; }
timeout 100 colab exec -s ${S:-step1b} -f $D/boot.py --timeout 60 2>&1 | cut -c1-900
