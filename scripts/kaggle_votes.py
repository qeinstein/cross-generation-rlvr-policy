"""Build a private Kaggle job (two T4s, float16) for PREREGISTERED_VOTES.md.

  python scripts/kaggle_votes.py OUT_FOLDER REPO NAME HOURS [trial] [--after NAME]      then: kaggle kernels push -p OUT_FOLDER/NAME

GPU 0 runs the plain host (arms A, b, B), GPU 1 the host that starts with the shift adapter (C, d, D): write, train, judge.
The private dataset toheebogunade/rlvr-votes holds the adapter and the problems. --after: go on from the files of an earlier job.
A trial uses 32 fit problems and 16 practice problems and never opens a judged one. A job stops itself after HOURS and keeps every finished file.
"""
import argparse, base64, hashlib, io, json, tarfile
from pathlib import Path

ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("repo"); ap.add_argument("name"); ap.add_argument("hours", type=float); ap.add_argument("mode", nargs="?", choices=["trial"]); ap.add_argument("--after")
a = ap.parse_args(); R, out, ME = Path(a.repo), Path(a.out) / a.name, "toheebogunade"
assert 0.1 < a.hours <= 11.3, "Kaggle ends a job at 12 hours"
out.mkdir(parents=True, exist_ok=True); buf = io.BytesIO()
with tarfile.open(fileobj=buf, mode="w:xz") as t:
    for d in ("src", "scripts"):
        t.add(R / d, d, filter=lambda i: None if "__pycache__" in i.name else i)
body = r'''
import base64, glob, hashlib, io, json, os, shutil, signal, subprocess, sys, tarfile, time
T0 = time.time()
W = "/kaggle/working"; os.makedirs("/tmp/w", exist_ok=True); os.chdir("/tmp/w")
tarfile.open(fileobj=io.BytesIO(base64.b64decode(CODE)), mode="r:xz").extractall(".")
sh = lambda c: subprocess.run(c, shell=True, check=True)
sh("nvidia-smi; free -g | head -2; df -h /tmp /kaggle/working | cat; nproc")
for name, md5 in FILES.items():
    src = glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    assert src, f"{name} is missing from the dataset"
    assert hashlib.md5(open(src[0], "rb").read()).hexdigest() == md5, f"{name} is not the file on the laptop"
    shutil.copy(src[0], name)
for k in ("none", "shift"):
    os.makedirs(f"{W}/{k}", exist_ok=True)
    for f in glob.glob(f"/kaggle/input/**/{AFTER}/**/{k}/*", recursive=True) if AFTER else []:
        shutil.copy(f, f"{W}/{k}/")
    print(k, "has", os.listdir(f"{W}/{k}")); assert not AFTER or os.listdir(f"{W}/{k}"), f"no files of {AFTER} for {k}"
if TRIAL:
    P = json.load(open("problems.json")); json.dump([p for p in P if p["n"] < 224 or 1024 <= p["n"] < 1040], open("problems.json", "w"))
sh("pip install -q uv && uv venv -q /tmp/venv --python 3.12 && uv pip install -q --python /tmp/venv/bin/python vllm==0.35.0 datasets sympy psutil && uv pip install -q --python /tmp/venv/bin/python --no-deps accelerate==1.16.0 liger-kernel==0.8.7")
E = {**os.environ, "PYTHONPATH": ".", "HF_HOME": "/tmp/hf", "HF_HUB_DISABLE_TELEMETRY": "1", "VLLM_RAISE_ON_LOGIT_NANS": "1", "TOKENIZERS_PARALLELISM": "false", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "PATH": "/tmp/venv/bin:" + os.environ["PATH"], **({"VOTES_SMALL": "16"} if TRIAL else {})}
subprocess.run(["python", "-c", "from huggingface_hub import snapshot_download as d; d('Qwen/Qwen3-1.7B-Base', allow_patterns=['*.json', '*.safetensors', '*.txt'])"], env=E, check=True)
print("ready after", int(time.time() - T0), "s", flush=True); ps = {}
for g, (k, start) in enumerate({"none": "none", "shift": "p4_n1024_e3_s42.pt"}.items()):
    c = " && ".join(f"python -u scripts/votes.py {step} problems.json {W}/{k} --start {start}" for step in ("write", "train", "judge"))
    ps[g] = subprocess.Popen(["bash", "-c", c], env={**E, "CUDA_VISIBLE_DEVICES": str(g)}, stdout=open(f"{W}/gpu{g}.log", "w"), stderr=subprocess.STDOUT, start_new_session=True)
last, stopped = 0, False; tail = lambda g, n: open(f"{W}/gpu{g}.log", errors="replace").read().replace("\r", "\n").strip().split("\n")[-n:]
while any(p.poll() is None for p in ps.values()):
    time.sleep(10)
    if time.time() - last > (60 if TRIAL else 300):
        last = time.time()
        for g in ps:
            print(int(last - T0), "s gpu", g, "|", " || ".join(tail(g, 2))[-300:], flush=True)
        sh("nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader")
    if time.time() - T0 > HOURS * 3600:  # end by ourselves, so that everything finished is saved
        stopped = True; print("TIME LIMIT", flush=True)
        for sig in (signal.SIGTERM, signal.SIGKILL):
            for p in ps.values():
                try: os.killpg(p.pid, sig)
                except ProcessLookupError: pass
            time.sleep(20)
        break
for g, p in ps.items():
    print("gpu", g, "exit", p.poll())
    for l in open(f"{W}/gpu{g}.log", errors="replace").read().replace("\r", "\n").split("\n"):
        if l.startswith(("GREEDY", "VOTES", "CHECK", "TRAINED", "[liger", "[fit]", "gradient not", "WRITE", "TRAINEND", "JUDGE", "out of memory")): print(l[:900])
    print("\n".join(tail(g, 40))[-5000:], flush=True)
json.dump({"exit_codes": {g: p.poll() for g, p in ps.items()}, "stopped_by_time": stopped, "seconds": int(time.time() - T0)}, open(W + "/status.json", "w"))
sh(f"find {W} -type f | xargs ls -la")
'''
D = Path(a.out) / "data"; files = {f: hashlib.md5((D / f).read_bytes()).hexdigest() for f in ("p4_n1024_e3_s42.pt", "problems.json")}
code = base64.b64encode(buf.getvalue()).decode()
(out / "run.py").write_text(f'CODE = "{code}"\nFILES, AFTER, TRIAL, HOURS = {files!r}, {a.after!r}, {a.mode == "trial"}, {a.hours}\n' + body)
(out / "kernel-metadata.json").write_text(json.dumps({
    "id": f"{ME}/{a.name}", "title": a.name, "code_file": "run.py", "language": "python", "kernel_type": "script", "is_private": "true", "enable_gpu": "true", "enable_tpu": "false", "enable_internet": "true",
    "machine_shape": "NvidiaTeslaT4", "dataset_sources": [f"{ME}/rlvr-votes"], "competition_sources": [], "kernel_sources": [f"{ME}/{a.after}"] if a.after else [], "model_sources": []}, indent=1))
print(out, len(code), "characters of code")
