"""Build a private Kaggle job (two T4s, float16) for PREREGISTERED_PRACTICE.md: one learning rate per card, then the exams.

  python scripts/kaggle_practice.py OUT_FOLDER NAME HOURS PACK.json.gz GSM.json MATH.json [--trial] [--after NAME]      then: kaggle kernels push -p OUT_FOLDER/NAME

The learning rate is chosen on the exercises before any exam starts. The job stops itself after HOURS and keeps every finished step and exam; --after goes on from the files of an earlier job.
No score of a test problem is printed; the files hold them. --trial: 4 steps on 64 exercises, exams with 24 problems, for speed and faults only."""
import argparse, base64, io, json, tarfile
from pathlib import Path

ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("name"); ap.add_argument("hours", type=float); ap.add_argument("pack"); ap.add_argument("gsm"); ap.add_argument("math"); ap.add_argument("--trial", action="store_true"); ap.add_argument("--seqs", nargs=2, default=["128", "128"], help="answers written side by side, for each card"); ap.add_argument("--after")
a = ap.parse_args(); R, out, ME = Path(__file__).resolve().parent.parent, Path(a.out) / a.name, "toheebogunade"
assert 0.1 < a.hours <= 11.3, "Kaggle ends a job at 12 hours"
out.mkdir(parents=True, exist_ok=True); buf = io.BytesIO()
with tarfile.open(fileobj=buf, mode="w:xz") as t:
    for d in ("src", "scripts"):
        t.add(R / d, d, filter=lambda i: None if "__pycache__" in i.name or "gpu_queue" in i.name else i)
    t.add(a.pack, "pack.json.gz")
    for name, f in (("gsm.json", a.gsm), ("math.json", a.math)):  # only what the exam needs
        b = json.dumps({"problems": json.loads(Path(f).read_text())["problems"]}).encode(); i = tarfile.TarInfo(name); i.size = len(b); t.addfile(i, io.BytesIO(b))
body = r'''
import base64, glob, io, json, os, shutil, signal, subprocess, sys, tarfile, time
T0 = time.time(); W = "/kaggle/working"; O = W + "/out"; os.makedirs("/tmp/w", exist_ok=True); os.makedirs(O, exist_ok=True); os.chdir("/tmp/w")
tarfile.open(fileobj=io.BytesIO(base64.b64decode(CODE)), mode="r:xz").extractall(".", filter="data")
sh = lambda c: subprocess.run(c, shell=True, check=True)
sh("nvidia-smi; free -g | head -2; df -h /tmp /kaggle/working | cat; nproc")
assert subprocess.run("nvidia-smi -L", shell=True, capture_output=True, text=True).stdout.count("GPU ") == 2, "two cards are needed"
if AFTER:
    src = glob.glob(f"/kaggle/input/**/{AFTER}/**/out", recursive=True) + glob.glob(f"/kaggle/input/{AFTER}/out"); assert src, f"no files of {AFTER}"
    shutil.copytree(src[0], O, dirs_exist_ok=True)
sh("pip install -q uv && uv venv -q /tmp/venv --python 3.12 && uv pip install -q --python /tmp/venv/bin/python vllm==0.35.0 datasets sympy psutil && uv pip install -q --python /tmp/venv/bin/python --no-deps accelerate==1.16.0 liger-kernel==0.8.7")
E = {**os.environ, "PYTHONPATH": "/tmp/w", "HF_HOME": "/tmp/hf", "HF_HUB_DISABLE_TELEMETRY": "1", "VLLM_NO_USAGE_STATS": "1", "VLLM_RAISE_ON_LOGIT_NANS": "1", "TOKENIZERS_PARALLELISM": "false", "OMP_NUM_THREADS": "1", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "PATH": "/tmp/venv/bin:" + os.environ["PATH"]}
for m in ("Qwen/Qwen2.5-1.5B", "hkust-nlp/Qwen-2.5-1.5B-SimpleRL-Zoo"):
    subprocess.run(["python", "-c", f"from huggingface_hub import snapshot_download as d; d('{m}', allow_patterns=['*.json', 'model*.safetensors', 'tokenizer*', 'vocab*', 'merges*'])"], env=E, check=True)
print("ready after", int(time.time() - T0), "s", flush=True)

def both(jobs, tries=3):
    """One job per card; a job that fails is started again (it goes on where it was) up to `tries` times. Returns the exit codes; None: stopped by the time limit."""
    logs = [open(f"{W}/{n}.log", "a") for n, _ in jobs]; start = lambda k: subprocess.Popen(["python", "-u", "scripts/practice.py", *jobs[k][1]], env={**E, "CUDA_VISIBLE_DEVICES": str(k)}, stdout=logs[k], stderr=subprocess.STDOUT, start_new_session=True)
    ps, used, done, last = [start(k) for k in range(len(jobs))], [1] * len(jobs), {}, time.time()
    while len(done) < len(jobs):
        time.sleep(TICK)
        for k, p in enumerate(ps):
            if k in done or p.poll() is None: continue
            if p.returncode and used[k] < tries:
                print(jobs[k][0], "FAILED with", p.returncode, "once more", flush=True); print(open(f"{W}/{jobs[k][0]}.log", errors="replace").read()[-2500:], flush=True); used[k] += 1; time.sleep(TICK); ps[k] = start(k)
            else:
                done[k] = p.returncode; print(jobs[k][0], "ENDED with", p.returncode, "after", int(time.time() - T0), "s", flush=True)
        if time.time() - last > 300:
            last = time.time()
            for n, _ in jobs:
                print(int(last - T0), "s |", n, "|", open(f"{W}/{n}.log", errors="replace").read().replace("\r", "\n").strip().split("\n")[-1][-330:], flush=True)
            sh("nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader")
        if time.time() - T0 > HOURS * 3600:
            print("TIME LIMIT", flush=True)
            for k, p in enumerate(ps):
                if k not in done:
                    for sig in (signal.SIGTERM, signal.SIGKILL):
                        try: os.killpg(p.pid, sig)
                        except ProcessLookupError: pass
                        time.sleep(3)
                    done[k] = None
    return [done[k] for k in range(len(jobs))]

rates = {"lr3e-4": "3e-4", "lr1e-3": "1e-3"}; extra = ["--steps", "4", "--trial", "32", "--exercises", "16"] if TRIAL else []; steps = 4 if TRIAL else 100
for n, r in rates.items():
    os.makedirs(f"{O}/{n}", exist_ok=True); json.dump({"lr": float(r)}, open(f"{O}/{n}/rate.json", "w"))
end = both([(n, ["run", "pack.json.gz", f"{O}/{n}", "--lr", r, "--max-seqs", q, *extra]) for (n, r), q in zip(rates.items(), SEQS)]); status = {"practice": end}
if end == [0, 0]:
    c = subprocess.run(["python", "scripts/practice.py", "choose", *(f"{O}/{n}" for n in rates)], env=E, check=True, capture_output=True, text=True).stdout; print(c, flush=True); open(O + "/choice.json", "w").write(c)
    taken = os.path.basename(json.loads(c)["taken"]); other = next(n for n in rates if n != taken); os.makedirs(O + "/arms", exist_ok=True)
    for name, f in (("K", f"{taken}/step100.pt"), ("K50", f"{taken}/step50.pt"), ("K25", f"{taken}/step25.pt"), ("L", f"{other}/step100.pt")):
        shutil.copy(f"{O}/{taken}/now.pt" if TRIAL else f"{O}/{f}", f"{O}/arms/{name}.pt")
    small = ["--trial", "24"] if TRIAL else []
    status["exam"] = both([(n, ["exam", O + "/exam", "gsm.json", "math.json", "--adapters", O + "/arms", *small, "--arms", *arms]) for n, arms in (("exam0", ["K", "A", "K50"]), ("exam1", ["R", "L", "K25"]))])
status["seconds"] = int(time.time() - T0); json.dump(status, open(W + "/status.json", "w"))
for n in ("lr3e-4", "lr1e-3", "exam0", "exam1"):
    if os.path.exists(f"{W}/{n}.log"):
        t = open(f"{W}/{n}.log", errors="replace").read().replace("\r", "\n").split("\n"); print("=====", n); print("\n".join(l[:400] for l in t if l.startswith(("STEP", "EXAM", "PRACTICE")) or "KV cache" in l or "preempt" in l)[-6000:], flush=True)
sh(f"rm -f {O}/*/state.tmp; find {W} -type f | xargs ls -la"); print("THE JOB ENDED", status, flush=True)  # never an error for Kaggle: the finished steps have to stay usable for --after
'''
code = base64.b64encode(buf.getvalue()).decode()
(out / "run.py").write_text(f'CODE = "{code}"\nAFTER, HOURS, TRIAL, SEQS, TICK = {a.after!r}, {a.hours}, {a.trial}, {a.seqs}, 5\n' + body)
(out / "kernel-metadata.json").write_text(json.dumps({
    "id": f"{ME}/{a.name}", "title": a.name, "code_file": "run.py", "language": "python", "kernel_type": "script", "is_private": "true", "enable_gpu": "true", "enable_tpu": "false", "enable_internet": "true",
    "machine_shape": "NvidiaTeslaT4", "dataset_sources": [], "competition_sources": [], "kernel_sources": [f"{ME}/{a.after}"] if a.after else [], "model_sources": []}, indent=1))
print(out, len(code), "characters of code")
