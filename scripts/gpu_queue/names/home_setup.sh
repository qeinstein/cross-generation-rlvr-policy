#!/usr/bin/env bash
# home_setup.sh SCRATCH REPO SESSION: upload data, code and the given files (judged by checksum), then start home.sh. Harmless when repeated.
D=$1; S=$3; cd $2; [ ! -e $D/keep ] || mv $D/keep $D/keep.$(date +%s)  # never write over what an earlier card gave
 tar czf $D/code2.tgz --exclude=__pycache__ scripts src; tar czf $D/given.tgz -C $D given
want=$(cd $D; md5sum data1.tgz code2.tgz given.tgz | sed 's|  |  /content/|')
cat > $D/md5h.py <<P
import subprocess as s
print(s.run("""echo "$want" | md5sum -c""",shell=True,capture_output=True,text=True).stdout)
P
for i in 1 2 3 4 5 6; do
  for f in given code2 data1; do grep -q "$f.tgz: OK" <<<"$ok" || timeout 500 colab upload -s $S $D/$f.tgz /content/$f.tgz >/dev/null 2>&1; done
  ok=$(timeout 90 colab exec -s $S -f $D/md5h.py --timeout 60 2>&1); [ $(grep -c ": OK" <<<"$ok") = 3 ] && break; sleep 5
done
[ $(grep -c ": OK" <<<"$ok") = 3 ] || { echo "UPLOAD FAILED: $ok" | cut -c1-400; exit 6; }
cat > $D/start_home.py <<'P'
import subprocess as s
print(s.run("mkdir -p /content/n2/shared && tar xzf /content/code2.tgz -C /content/n2 && tar xzf /content/given.tgz -C /content/n2 && tar xzf /content/data1.tgz -C /content/n2/shared && chmod -R u+w /content/n2/shared && ls /content/n2 /content/n2/given; nvidia-smi -L; free -g | head -2; which uv || pip install -q uv",shell=True,capture_output=True,text=True).stdout)
s.Popen("mkdir -p log; exec bash scripts/gpu_queue/names/home.sh > log/job 2>&1",shell=True,start_new_session=True,cwd="/content/n2",stdout=s.DEVNULL,stderr=s.DEVNULL); print("JOB STARTED")
P
timeout 150 colab exec -s $S -f $D/start_home.py --timeout 120 2>&1 | cut -c1-600
