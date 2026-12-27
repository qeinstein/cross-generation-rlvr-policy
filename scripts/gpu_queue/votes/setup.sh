#!/usr/bin/env bash
# setup.sh SCRATCH REPO SESSION: upload code, adapter and problems (judged by checksum), then start run.sh. Harmless when repeated. SCRATCH/votes_data holds problems.json and the adapter.
D=$1; S=$3; cd $2
tar czf $D/votes.tgz --exclude=__pycache__ scripts src -C $D/votes_data problems.json p4_n1024_e3_s42.pt; want=$(md5sum < $D/votes.tgz | cut -c1-32)
cat > $D/md5v.py <<'P'
import subprocess as s
print(s.run("md5sum /content/votes.tgz", shell=True, capture_output=True, text=True).stdout)
P
for i in 1 2 3 4 5 6; do
  timeout 90 colab exec -s $S -f $D/md5v.py --timeout 60 2>&1 | grep -q $want && { ok=1; break; }
  timeout 300 colab upload -s $S $D/votes.tgz /content/votes.tgz >/dev/null 2>&1; sleep 2
done
[ "$ok" = 1 ] || { echo "UPLOAD FAILED"; exit 6; }
cat > $D/start_votes.py <<'P'
import subprocess as s
print(s.run("mkdir -p /content/vt && tar xzf /content/votes.tgz -C /content/vt && ls /content/vt; nvidia-smi -L; free -g | head -2", shell=True, capture_output=True, text=True).stdout)
s.Popen("exec bash scripts/gpu_queue/votes/run.sh > job.log 2>&1", shell=True, start_new_session=True, cwd="/content/vt", stdout=s.DEVNULL, stderr=s.DEVNULL); print("JOB STARTED")
P
for i in 1 2 3 4; do  # the first call to a new card can lose its connection; run.sh holds a lock, so a second start is harmless
  o=$(timeout 90 colab exec -s $S -f $D/start_votes.py --timeout 60 2>&1); grep -q "JOB STARTED" <<<"$o" && { cut -c1-600 <<<"$o"; exit 0; }; sleep 3
done; echo "START FAILED"; exit 7
