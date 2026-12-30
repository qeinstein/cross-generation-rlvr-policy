"""Build a private Kaggle job (two T4s, float16) for test 1 without RAST: port, DPO, SFT and base on Qwen3-1.7B.

  python scripts/kaggle_test1.py OUT_FOLDER REPO NUMBER HOURS     then: kaggle kernels push -p OUT_FOLDER/test1-NUMBER

Same protocol as jobs 18, 20 and 21: temperatures chosen on 300 held-out problems, then MATH-500, three seeds per method.
GPU 0 runs port, then base. GPU 1 runs DPO, then SFT. So the deciding pair, port against DPO, finishes first.
A job stops itself after HOURS and keeps every finished round. NUMBER 2 and up continue from job NUMBER - 1.
The adapters come from the private dataset toheebogunade/rlvr-1p7b-adapters (the final *_s42, *_s123 and *_s456 files).
Results belong in results/step1_teacher_eval_t4/, never beside the bf16 ones.
"""
import base64, io, json, sys, tarfile
from pathlib import Path
D, R, N, HOURS = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4])
assert 0.3 < HOURS <= 11.3, "Kaggle ends a job at 12 hours"
out = D / f"test1-{N}"; out.mkdir(parents=True, exist_ok=True)
buf = io.BytesIO()
with tarfile.open(fileobj=buf, mode="w:xz") as t:
    for d in ("src", "scripts"):
        t.add(R / d, d, filter=lambda i: None if "__pycache__" in i.name else i)
code = base64.b64encode(buf.getvalue()).decode()
body = r'''
import base64, glob, hashlib, io, json, os, shutil, subprocess, sys, tarfile, time
T0 = time.time()
W = "/kaggle/working"; os.makedirs("/tmp/w", exist_ok=True); os.chdir("/tmp/w")
tarfile.open(fileobj=io.BytesIO(base64.b64decode(CODE)), mode="r:xz").extractall(".")
sh = lambda c: subprocess.run(c, shell=True, check=True)
sh("nvidia-smi; free -g | head -2; df -h /tmp /kaggle/working | cat; nproc")
A = "results/adapters_v2/7b_1.7b"; os.makedirs(A)
for name, md5 in ADAPTERS.items():
    src = glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    assert src, f"{name} is missing from the dataset"
    shutil.copy(src[0], A)
    assert hashlib.md5(open(f"{A}/{name}", "rb").read()).hexdigest() == md5, f"{name} is not the adapter on the laptop"
os.makedirs(W + "/eval/generations")
if NUMBER > 1:  # one packed file, so that a renamed or missing answer file cannot go unnoticed
    old, st = (glob.glob(f"/kaggle/input/**/{f}", recursive=True) for f in ("answers.bin", "status.json"))
    assert len(old) == len(st) == 1, f"answers of the job before: {old} {st}"
    raw = open(old[0], "rb").read()
    assert hashlib.md5(raw).hexdigest() == json.load(open(st[0]))["answers_md5"], "the answers of the job before are damaged"
    tarfile.open(fileobj=io.BytesIO(raw)).extractall(W, filter="data"); sh(f"ls -la {W}/eval/generations")
sh("pip install -q uv && uv venv -q /tmp/venv --python 3.12 && uv pip install -q --python /tmp/venv/bin/python vllm==0.35.0 datasets sympy psutil && uv pip install -q --python /tmp/venv/bin/python --no-deps accelerate==1.16.0")
E = {**os.environ, "PYTHONPATH": ".", "HF_HOME": "/tmp/hf", "HF_HUB_DISABLE_TELEMETRY": "1", "VLLM_RAISE_ON_LOGIT_NANS": "1", "RLVR_EVAL_DIR": W + "/eval", "PATH": "/tmp/venv/bin:" + os.environ["PATH"]}
grid = lambda p: " ".join(f"{p}:{t}" for t in ("0", "0.3", "0.5", "0.7", "1.0"))
ev = "python -u scripts/eval_v2.py --dtype float16 --max-seqs 160 --parts 4 --model student_1.7b --suite dev --then confirm "
arm = lambda a: ev + f"--check --settings {grid('simplerl')} --arms " + " ".join(f"{a}_s{s}={A}/{a}_s{s}.pt" for s in (42, 123, 456))
base = ev + f"--settings {grid('simplerl')} {grid('harness')} --arms base"
jobs = {0: [arm("port"), base], 1: [arm("dpo"), arm("sft")]}
ps = {}
for g, cs in jobs.items():
    c = "r=0; " + "; ".join(f"{x} || r=1" for x in cs) + "; exit $r"
    ps[g] = subprocess.Popen(["bash", "-c", c], env={**E, "CUDA_VISIBLE_DEVICES": str(g)}, stdout=open(f"{W}/gpu{g}.log", "w"), stderr=subprocess.STDOUT, start_new_session=True)
last, stopped = 0, False
while any(p.poll() is None for p in ps.values()):
    time.sleep(10)
    if time.time() - last > 300:
        last = time.time()
        for g in ps:
            t = open(f"{W}/gpu{g}.log", errors="replace").read().replace("\r", "\n").strip().split("\n")
            print(int(last - T0), "s gpu", g, "|", " || ".join(t[-2:])[-300:], flush=True)
    if time.time() - T0 > HOURS * 3600:  # end by ourselves, so that everything finished is saved
        stopped = True
        for p in ps.values():
            if p.poll() is None: os.killpg(p.pid, 15)
        print("TIME LIMIT", flush=True); time.sleep(30)
        for p in ps.values():  # also when the shell itself is gone: vLLM's own process may still be there
            try: os.killpg(p.pid, 9)
            except ProcessLookupError: pass
        break
for g, p in ps.items():
    print("gpu", g, "exit", p.poll()); print(open(f"{W}/gpu{g}.log", errors="replace").read()[-4000:], flush=True)
with tarfile.open(W + "/answers.bin", "w") as t: t.add(W + "/eval", "eval")
answers_md5 = hashlib.md5(open(W + "/answers.bin", "rb").read()).hexdigest()
json.dump({"answers_md5": answers_md5, "exit_codes": {g: p.poll() for g, p in ps.items()}, "stopped_by_time": stopped, "seconds": int(time.time() - T0)}, open(W + "/status.json", "w"))
sh(f"find {W} -type f | xargs ls -la")
'''
import hashlib
md5 = {f"{a}_s{s}.pt": hashlib.md5((R / f"results/adapters_v2/7b_1.7b/{a}_s{s}.pt").read_bytes()).hexdigest()
       for a in ("port", "dpo", "sft") for s in (42, 123, 456)}
(out / "run.py").write_text(f'CODE = "{code}"\nADAPTERS = {md5!r}\nNUMBER, HOURS = {N}, {HOURS}\n' + body)
me = "toheebogunade/rlvr-test1-"
(out / "kernel-metadata.json").write_text(json.dumps({
    "id": f"{me}{N}", "title": f"rlvr-test1-{N}", "code_file": "run.py", "language": "python", "kernel_type": "script",
    "is_private": "true", "enable_gpu": "true", "enable_tpu": "false", "enable_internet": "true", "machine_shape": "NvidiaTeslaT4",
    "dataset_sources": ["toheebogunade/rlvr-1p7b-adapters"], "competition_sources": [],
    "kernel_sources": [f"{me}{N - 1}"] if N > 1 else [], "model_sources": []}, indent=1))
print(out, len(code))
