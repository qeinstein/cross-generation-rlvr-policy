"""Build a private Kaggle job (two T4s, float16) that runs plan step 20b's 1.5B models: kaggle_t4_eval.py OUT_FOLDER REPO.

Then: kaggle kernels push -p OUT_FOLDER/kag1 --accelerator NvidiaTeslaT4
The job first repeats a finished bf16 run (Qwen3-1.7B on MATH-500) in float16, to show whether the format changes scores.
Its results belong in results/step1_teacher_eval_t4/, never beside the bf16 ones.
"""
import base64, io, json, sys, tarfile
from pathlib import Path
D, R = Path(sys.argv[1]), Path(sys.argv[2])
(D / "kag1").mkdir(parents=True, exist_ok=True)
buf = io.BytesIO()
with tarfile.open(fileobj=buf, mode="w:xz") as t:
    for d in ("src", "scripts"):
        t.add(R / d, d, filter=lambda i: None if "__pycache__" in i.name else i)
code = base64.b64encode(buf.getvalue()).decode()
body = r'''
import base64, io, os, subprocess, sys, tarfile, time
T0 = time.time()
W = "/kaggle/working"; os.makedirs("/tmp/w", exist_ok=True); os.chdir("/tmp/w")
tarfile.open(fileobj=io.BytesIO(base64.b64decode(CODE)), mode="r:xz").extractall(".")
sh = lambda c: subprocess.run(c, shell=True, check=True)
sh("nvidia-smi; free -g | head -2; df -h /tmp /kaggle/working | cat; nproc")
sh("pip install -q uv && uv venv -q /tmp/venv --python 3.12 && uv pip install -q --python /tmp/venv/bin/python vllm==0.35.0 datasets sympy psutil && uv pip install -q --python /tmp/venv/bin/python --no-deps accelerate==1.16.0")
sh("/tmp/venv/bin/python -c \"import vllm,torch;print(vllm.__version__,torch.__version__,torch.cuda.is_available(),torch.cuda.get_arch_list());x=torch.ones(9,device='cuda');print((x@x).item())\"")
E = {**os.environ, "PYTHONPATH": ".", "HF_HOME": "/tmp/hf", "HF_HUB_DISABLE_TELEMETRY": "1", "VLLM_RAISE_ON_LOGIT_NANS": "1", "RLVR_EVAL_DIR": W + "/eval", "PATH": "/tmp/venv/bin:" + os.environ["PATH"]}
G = "simplerl:0 simplerl:0.3 simplerl:0.5 simplerl:0.7 simplerl:1.0 abel:0 abel:0.3 abel:0.5 abel:0.7 abel:1.0"
ev = "python scripts/eval_v2.py --dtype float16 --arms base "
base = ev + f"--parts 2 --suite dev --settings {G} --then confirm --model "
jobs = {0: "r=0; " + ev + "--model student_1.7b --suite confirm --settings simplerl:1.0 harness:0.7 --n 4 || r=1; " + base + "rl_1.5b || r=1; exit $r",
        1: base + "q25_1.5b"}
ps = {}
for g, c in jobs.items():
    ps[g] = subprocess.Popen(["bash", "-c", c], env={**E, "CUDA_VISIBLE_DEVICES": str(g)}, stdout=open(f"{W}/gpu{g}.log", "w"), stderr=subprocess.STDOUT, start_new_session=True)
last = 0
while any(p.poll() is None for p in ps.values()):
    time.sleep(10)
    if time.time() - last > 300:
        last = time.time()
        for g in ps:
            t = open(f"{W}/gpu{g}.log", errors="replace").read().replace("\r", "\n").strip().split("\n")
            print(int(last - T0), "s gpu", g, "|", " || ".join(t[-2:])[-300:], flush=True)
    if time.time() - T0 > 11.3 * 3600:  # end by ourselves, so that everything finished is saved
        for p in ps.values():
            if p.poll() is None: os.killpg(p.pid, 15)
        print("TIME LIMIT", flush=True); time.sleep(30); break
for g, p in ps.items():
    print("gpu", g, "exit", p.poll()); print(open(f"{W}/gpu{g}.log", errors="replace").read()[-4000:], flush=True)
import json; json.dump({"exit_codes": {g: p.poll() for g, p in ps.items()}, "seconds": int(time.time() - T0)}, open(W + "/status.json", "w"))
sh(f"find {W} -type f | xargs ls -la")
'''
(D / "kag1/run.py").write_text(f'CODE = "{code}"\n' + body)
(D / "kag1/kernel-metadata.json").write_text(json.dumps({
    "id": "toheebogunade/small-eval-1", "title": "small-eval-1", "code_file": "run.py", "language": "python", "kernel_type": "script",
    "is_private": "true", "enable_gpu": "true", "enable_tpu": "false", "enable_internet": "true", "machine_shape": "NvidiaTeslaT4",
    "dataset_sources": [], "competition_sources": [], "kernel_sources": [], "model_sources": []}, indent=1))
print(len(code))
