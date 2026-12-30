#!/usr/bin/env bash
# ship.sh SCRATCH REPO: upload code and any new job files; never touches running jobs. Colab sometimes answers 500 to an
# upload that did arrive, so success is judged by checksum.
D=$1; cd $2; tar czf $D/code2.tgz --exclude=__pycache__ src scripts tests; tar czf $D/j2.tgz -C ${JOBS:?set JOBS to the job folder} .
A=$(md5sum < $D/code2.tgz | cut -c1-32); B=$(md5sum < $D/j2.tgz | cut -c1-32)
cat > $D/ship.py <<P
import subprocess as s
print(s.run("""cd /content/step1 && echo "$A  /content/code2.tgz\n$B  /content/j2.tgz" | md5sum -c --status && tar xzf /content/code2.tgz && tar xzf /content/j2.tgz -C /content/jobs && echo SHIPPED; ls /content/jobs | tr '\\\\n' ' '; echo; cat /content/history""",shell=True,capture_output=True,text=True).stdout)
P
for i in 1 2 3 4; do
  timeout 200 colab upload -s ${S:-step1b} $D/code2.tgz /content/code2.tgz >/dev/null 2>&1; timeout 100 colab upload -s ${S:-step1b} $D/j2.tgz /content/j2.tgz >/dev/null 2>&1
  o=$(timeout 100 colab exec -s ${S:-step1b} -f $D/ship.py --timeout 60 2>&1); grep -q SHIPPED <<<"$o" && { echo "$o"; exit 0; }; sleep 5
done; echo "NOT SHIPPED"; echo "$o" | cut -c1-500; exit 1
