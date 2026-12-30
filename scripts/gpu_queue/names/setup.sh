#!/usr/bin/env bash
# setup.sh SCRATCH REPO SESSION: upload data and code (judged by checksum), then fetch the models in the background. Then starts step1.sh, which waits for each model.
D=$1; S=$3; cd $2; tar czf $D/code1.tgz --exclude=__pycache__ scripts src
want=$(cd $D; md5sum data1.tgz code1.tgz | sed 's|  |  /content/|')
cat > $D/md5n.py <<P
import subprocess as s
print(s.run("""echo "$want" | md5sum -c""",shell=True,capture_output=True,text=True).stdout)
P
for i in 1 2 3 4 5 6; do
  for f in data1 code1; do grep -q "$f.tgz: OK" <<<"$ok" || timeout 500 colab upload -s $S $D/$f.tgz /content/$f.tgz >/dev/null 2>&1; done
  ok=$(timeout 90 colab exec -s $S -f $D/md5n.py --timeout 60 2>&1); [ $(grep -c ": OK" <<<"$ok") = 2 ] && break; sleep 5
done
[ $(grep -c ": OK" <<<"$ok") = 2 ] || { echo "UPLOAD FAILED: $ok" | cut -c1-400; exit 6; }
cat > $D/prep.py <<'P'
import subprocess as s
print(s.run("mkdir -p /content/n1/shared /content/n1/log && tar xzf /content/code1.tgz -C /content/n1 && tar xzf /content/data1.tgz -C /content/n1/shared && ls /content/n1 /content/n1/shared; nvidia-smi -L; nproc; df -h /content | tail -1; free -g | head -2; python -c 'import torch, transformers; print(torch.__version__, transformers.__version__)'",shell=True,capture_output=True,text=True).stdout)
g="""from huggingface_hub import snapshot_download as d
for r in ("Qwen/Qwen3-1.7B-Base","Qwen/Qwen2.5-7B"): d(r, allow_patterns=["*.json","*.safetensors","*.txt"]); print("have", r, flush=True)"""
open("/content/n1/get.py","w").write(g)
if not s.run("pgrep -f '[g]et.py'",shell=True,capture_output=True).stdout: s.Popen("cd /content/n1 && pip install -q accelerate 'huggingface_hub[hf_xet]' > log/pip 2>&1; python get.py > log/get 2>&1",shell=True,start_new_session=True); print("DOWNLOAD STARTED")
if not s.run("pgrep -f '[n]ames/step1.sh'",shell=True,capture_output=True).stdout: s.Popen("while [ ! -e /content/n1/log/get ]; do sleep 1; done; exec bash /content/n1/scripts/gpu_queue/names/step1.sh > /content/n1/log/job 2>&1",shell=True,start_new_session=True); print("JOB STARTED")
else: print("JOB STILL RUNNING")
P
timeout 150 colab exec -s $S -f $D/prep.py --timeout 120 2>&1 | cut -c1-600
