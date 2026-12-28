"""Build a private Kaggle job (two T4s, float16, the model split over both) for the reading test in Llama (PREREGISTERED_READING.md).

  python scripts/kaggle_reads.py OUT_FOLDER READS.json NAME HOURS [--only FJKNH] [--after NAME]      then: kaggle kernels push -p OUT_FOLDER/NAME

F (the four known examples) is read again here, because float16 scores are never compared with bf16 ones. The job ends itself after HOURS and keeps
every finished block of 32 answers; --after goes on from the files of an earlier job.
Before any answer, plain Llama must give the stored check answers the chance it gave them on Colab (0.555 a token, bf16).
The queue is long (over an hour), so the job has three ways to start the engine and takes the next one if a way does not get to that check.
"""
import argparse, base64, io, json, tarfile
from pathlib import Path

ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("reads"); ap.add_argument("name"); ap.add_argument("hours", type=float); ap.add_argument("--only", default="FJKNH"); ap.add_argument("--after")
a = ap.parse_args(); R, out, ME = Path(__file__).resolve().parent.parent, Path(a.out) / a.name, "toheebogunade"
assert 0.1 < a.hours <= 11.3, "Kaggle ends a job at 12 hours"
out.mkdir(parents=True, exist_ok=True); buf = io.BytesIO()
with tarfile.open(fileobj=buf, mode="w:xz") as t:
    for d in ("src", "scripts"):
        t.add(R / d, d, filter=lambda i: None if "__pycache__" in i.name or "gpu_queue" in i.name else i)
    t.add(a.reads, "reads.json")
body = r'''
import base64, glob, io, json, os, re, shutil, signal, subprocess, sys, tarfile, time
T0 = time.time()
W = "/kaggle/working"; O = W + "/out"; os.makedirs("/tmp/w", exist_ok=True); os.makedirs(O, exist_ok=True); os.chdir("/tmp/w")
tarfile.open(fileobj=io.BytesIO(base64.b64decode(CODE)), mode="r:xz").extractall(".", filter="data")
sh = lambda c: subprocess.run(c, shell=True, check=True)
hide = lambda s: re.sub(r"(JUDGED \w): [0-9.]+% right", r"\1: done", s)  # no score is shown before the code has been audited; the files hold them
sh("nvidia-smi; free -g | head -2; df -h /tmp /kaggle/working /dev/shm | cat; nproc")
assert subprocess.run("nvidia-smi -L", shell=True, capture_output=True, text=True).stdout.count("GPU ") == 2, "two cards are needed"
for f in glob.glob(f"/kaggle/input/**/{AFTER}/**/out/judged_*", recursive=True) if AFTER else []:
    shutil.copy(f, O)
print("answers that are there:", os.listdir(O), flush=True); assert not AFTER or os.listdir(O), f"no files of {AFTER}"
sh("pip install -q uv && uv venv -q /tmp/venv --python 3.12 && uv pip install -q --python /tmp/venv/bin/python vllm==0.35.0 datasets sympy psutil && uv pip install -q --python /tmp/venv/bin/python --no-deps accelerate==1.16.0 liger-kernel==0.8.7")
E = {**os.environ, "PYTHONPATH": "/tmp/w", "HF_HOME": "/tmp/hf", "HF_HUB_DISABLE_TELEMETRY": "1", "VLLM_NO_USAGE_STATS": "1", "VLLM_RAISE_ON_LOGIT_NANS": "1", "VLLM_WORKER_MULTIPROC_METHOD": "spawn", "TOKENIZERS_PARALLELISM": "false", "PATH": "/tmp/venv/bin:" + os.environ["PATH"]}
subprocess.run(["python", "-c", "from huggingface_hub import snapshot_download as d; d('NousResearch/Meta-Llama-3.1-8B', allow_patterns=['*.json', 'model*.safetensors', 'tokenizer*'])"], env=E, check=True)
print("ready after", int(time.time() - T0), "s", flush=True)
# The engine's own Llama, registered in every process of the engine by its plug-in hook; without it the engine takes the Transformers code for a split Llama.
os.makedirs("own_llama-1.dist-info", exist_ok=True)
open("own_llama-1.dist-info/METADATA", "w").write("Metadata-Version: 2.1\nName: own-llama\nVersion: 1\n"); open("own_llama-1.dist-info/entry_points.txt", "w").write("[vllm.general_plugins]\nown_llama = own_llama:register\n")
open("own_llama.py", "w").write("def register():\n    from vllm import ModelRegistry\n    ModelRegistry.register_model('OwnLlama', 'vllm.model_executor.models.llama:LlamaForCausalLM')\n")
WAYS = [{"SPLIT_ARCH": "OwnLlama"}, {"SPLIT_ARCH": "OwnLlama", "SPLIT_EAGER": "1", "NCCL_P2P_DISABLE": "1"}, {"SPLIT_EAGER": "1", "NCCL_P2P_DISABLE": "1"}]  # the next one only if a way never got to its first check
way = json.load(open(O + "/judged_way.json")) if os.path.exists(O + "/judged_way.json") else 0; again = 0; L = W + "/log.txt"; why = ""
while True:
    print(f"WAY {way}", WAYS[way], flush=True); open(L, "a").write(f"\nWAY {way} {WAYS[way]}\n"); shown = os.path.getsize(L)
    p = subprocess.Popen(["python", "-u", "scripts/other_family.py", "judge", "reads.json", O, "reads", "--only", ONLY, "--dtype", "float16", "--cards", "2", "--max-seqs", "64"], env={**E, **WAYS[way]}, stdout=open(L, "a"), stderr=subprocess.STDOUT, start_new_session=True)
    last = moved = time.time(); size, why, good = 0, "", False
    while p.poll() is None and not why:
        time.sleep(TICK); raw = open(L, "rb").read()[shown:]; text = raw.decode(errors="replace").replace("\r", "\n")
        if len(raw) != size:
            size, moved = len(raw), time.time()
        cost = [x for pair in re.findall(r"^CHECK \w: .* cost (\S+) a token, (\S+) without a file", text, re.M) for x in pair]
        if not all(abs(float(x) - 0.555) <= 0.01 for x in cost):  # nan and inf are not within 0.01 either
            why = f"WRONG MODEL OR FORMAT: the check answers cost {cost} a token, on Colab 0.555"
        elif cost and not good:
            good = True; json.dump(way, open(O + "/judged_way.json", "w")); print("FIRST CHECK PASSED", cost, "after", int(time.time() - T0), "s", flush=True)
        if time.time() - moved > QUIET:
            why = "NOTHING HAPPENS"
        if time.time() - T0 > HOURS * 3600:
            why = "TIME LIMIT"
        if time.time() - last > 300:
            last = time.time(); print(int(last - T0), "s |", hide(" || ".join(text.strip().split("\n")[-2:]))[-300:], flush=True); sh("nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader")
    if why:
        print(why, flush=True)
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try: os.killpg(p.pid, sig)
            except ProcessLookupError: pass
            time.sleep(TICK)
    p.wait()
    try: os.killpg(p.pid, signal.SIGKILL)  # a worker that outlived the engine would keep the cards full
    except ProcessLookupError: pass
    text = open(L, "rb").read()[shown:].decode(errors="replace").replace("\r", "\n")
    if p.returncode == 0 or why == "TIME LIMIT":
        break
    print("THIS TRY FAILED", p.returncode, "\n".join(l[:300] for l in text.split("\n") if re.search(r"Error|Failed:|died|OutOfMemory|NCCL WARN", l) and not l.startswith("  "))[-2500:], flush=True)
    if os.path.exists(O + "/judged_way.json"):  # there may be answers made this way: never go on in another
        again += 1
    else:
        way, again = way + 1, 0
    if again > 2 or way >= len(WAYS):
        break
    time.sleep(TICK)
text = open(L, errors="replace").read().replace("\r", "\n")
for l in text.split("\n"):
    if l.startswith(("WAY", "CHECK", "JUDGEEND", "judged_")) or re.search("KV cache|preempt|Backends selected", l): print(l[:300])
print(hide(text)[-3000:], flush=True)  # the verdict comes from `other_family.py reading`
json.dump({"exit": p.returncode, "stopped": why, "way": way, "seconds": int(time.time() - T0)}, open(W + "/status.json", "w")); sh(f"find {W} -type f | xargs ls -la")
print("THE JOB ENDED", p.returncode, why)  # never an error for Kaggle: the finished answers have to stay usable for --after
'''
code = base64.b64encode(buf.getvalue()).decode()
(out / "run.py").write_text(f'CODE = "{code}"\nAFTER, HOURS, ONLY, TICK, QUIET = {a.after!r}, {a.hours}, {a.only!r}, 10, 1200\n' + body)
(out / "kernel-metadata.json").write_text(json.dumps({
    "id": f"{ME}/{a.name}", "title": a.name, "code_file": "run.py", "language": "python", "kernel_type": "script", "is_private": "true", "enable_gpu": "true", "enable_tpu": "false", "enable_internet": "true",
    "machine_shape": "NvidiaTeslaT4", "dataset_sources": [], "competition_sources": [], "kernel_sources": [f"{ME}/{a.after}"] if a.after else [], "model_sources": []}, indent=1))
print(out, len(code), "characters of code")
