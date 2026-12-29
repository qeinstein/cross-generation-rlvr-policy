"""Build a private Kaggle job (two T4s, float16, the model split over both) for the files S and B of one family on MATH with the makers' settings (PREREGISTERED_FAMILIES.md).

  python scripts/kaggle_files.py OUT_FOLDER HOST NAME HOURS [--only BS] [--after NAME]      then: kaggle kernels push -p OUT_FOLDER/NAME

The private dataset toheebogunade/rlvr-files holds the adapters (HOST_S.pt, HOST_B.pt) and the problems (HOST.json); it is checked against the laptop's files.
A split engine cannot hold an adapter, so each one is folded into the weights first (scripts/folded_judge.py), and float16 scores are only compared with each other.
The job ends itself after HOURS and keeps every finished block of 32 answers; --after goes on from the files of an earlier job. Engine and restarts as in kaggle_reads.py.
"""
import argparse, base64, hashlib, io, json, tarfile
from pathlib import Path

COST = {"llama": {"S": 0.144, "B": 0.352}, "mistral": {"S": 0.102, "B": 0.353}}  # what the check answers cost with these adapters on the L4
BASE = {"llama": "NousResearch/Meta-Llama-3.1-8B", "mistral": "mistralai/Mistral-7B-v0.1"}
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("host", choices=COST); ap.add_argument("name"); ap.add_argument("hours", type=float); ap.add_argument("--only", default="BS"); ap.add_argument("--after"); ap.add_argument("--data", required=True, help="the folder of the dataset on the laptop")
a = ap.parse_args(); R, out, ME = Path(__file__).resolve().parent.parent, Path(a.out) / a.name, "toheebogunade"
assert 0.1 < a.hours <= 11.3, "Kaggle ends a job at 12 hours"; assert a.only and set(a.only) <= set("SB")
FILES = {n: hashlib.md5((Path(a.data) / n).read_bytes()).hexdigest() for n in [f"{a.host}.json", *(f"{a.host}_{k}.pt" for k in a.only)]}
out.mkdir(parents=True, exist_ok=True); buf = io.BytesIO()
with tarfile.open(fileobj=buf, mode="w:xz") as t:
    for d in ("src", "scripts"):
        t.add(R / d, d, filter=lambda i: None if "__pycache__" in i.name or "gpu_queue" in i.name else i)
body = r'''
import base64, glob, hashlib, io, json, os, re, shutil, signal, subprocess, sys, tarfile, time
T0 = time.time()
W = "/kaggle/working"; O = W + "/out"; os.makedirs("/tmp/w", exist_ok=True); os.makedirs(O, exist_ok=True); os.chdir("/tmp/w")
tarfile.open(fileobj=io.BytesIO(base64.b64decode(CODE)), mode="r:xz").extractall(".", filter="data")
sh = lambda c: subprocess.run(c, shell=True, check=True)
hide = lambda s: re.sub(r"(JUDGED \w): [0-9.]+% right", r"\1: done", s)  # no score is shown before the code has been audited; the files hold them
sh("nvidia-smi; free -g | head -2; df -h /tmp /kaggle/working /dev/shm | cat; nproc")
assert subprocess.run("nvidia-smi -L", shell=True, capture_output=True, text=True).stdout.count("GPU ") == 2, "two cards are needed"
for name, md5 in FILES.items():
    src = [f for f in glob.glob(f"/kaggle/input/**/{name}", recursive=True) if hashlib.md5(open(f, "rb").read()).hexdigest() == md5]
    assert src, f"{name} is not in the dataset as it is on the laptop"
    shutil.copy(src[0], name)
for f in glob.glob(f"/kaggle/input/**/{AFTER}/**/out/judged_*", recursive=True) if AFTER else []:
    shutil.copy(f, O)
print("answers that are there:", os.listdir(O), flush=True); assert not AFTER or os.listdir(O), f"no files of {AFTER}"
sh("pip install -q uv && uv venv -q /tmp/venv --python 3.12 && uv pip install -q --python /tmp/venv/bin/python vllm==0.35.0 datasets sympy psutil && uv pip install -q --python /tmp/venv/bin/python --no-deps accelerate==1.16.0 liger-kernel==0.8.7")
E = {**os.environ, "PYTHONPATH": "/tmp/w", "HF_HOME": "/tmp/hf", "HF_HUB_DISABLE_TELEMETRY": "1", "VLLM_NO_USAGE_STATS": "1", "VLLM_RAISE_ON_LOGIT_NANS": "1", "VLLM_WORKER_MULTIPROC_METHOD": "spawn", "TOKENIZERS_PARALLELISM": "false", "PATH": "/tmp/venv/bin:" + os.environ["PATH"]}
subprocess.run(["python", "-c", "from huggingface_hub import snapshot_download as d; d('" + BASE + "', local_dir='/tmp/base', allow_patterns=['*.json', 'model*.safetensors', 'tokenizer*'])"], env=E, check=True)
print("ready after", int(time.time() - T0), "s", flush=True)
# The engine's own Llama, registered in every process of the engine by its plug-in hook; without it the engine takes the Transformers code for a split Llama.
os.makedirs("own_llama-1.dist-info", exist_ok=True)
open("own_llama-1.dist-info/METADATA", "w").write("Metadata-Version: 2.1\nName: own-llama\nVersion: 1\n"); open("own_llama-1.dist-info/entry_points.txt", "w").write("[vllm.general_plugins]\nown_llama = own_llama:register\n")
open("own_llama.py", "w").write("def register():\n    from vllm import ModelRegistry\n    ModelRegistry.register_model('OwnLlama', 'vllm.model_executor.models.llama:LlamaForCausalLM')\n")
WAYS = [{"SPLIT_ARCH": "OwnLlama"}, {"SPLIT_ARCH": "OwnLlama", "SPLIT_EAGER": "1", "NCCL_P2P_DISABLE": "1"}, {"SPLIT_EAGER": "1", "NCCL_P2P_DISABLE": "1"}]  # the next one only if a way never got to its first check
way = json.load(open(O + "/judged_way.json")) if os.path.exists(O + "/judged_way.json") else 0; L = W + "/log.txt"; why = ""; open(L, "a").close(); ended = {}
for ARM in ONLY:
    if why == "TIME LIMIT" or way >= len(WAYS): break
    again = 0; why = ""; shutil.rmtree("/tmp/folded", ignore_errors=True); sh("df -h /tmp | tail -1")
    subprocess.run(["python", "scripts/folded_judge.py", "fold", "/tmp/base", f"{HOST}_{ARM}.pt", "/tmp/folded"], env=E, check=True)
    while True:
        print(f"WAY {way}", WAYS[way], flush=True); open(L, "a").write(f"\nWAY {way} {WAYS[way]}\n"); shown = os.path.getsize(L)
        p = subprocess.Popen(["python", "-u", "scripts/folded_judge.py", "judge", "/tmp/folded", f"{HOST}.json", O, ARM, "--host", HOST, "--expect", str(COST[ARM]), "--made-from", f"{HOST}_{ARM}.pt", "--sampled"], env={**E, **WAYS[way]}, stdout=open(L, "a"), stderr=subprocess.STDOUT, start_new_session=True)
        last = moved = time.time(); size, why, good = 0, "", False
        while p.poll() is None and not why:
            time.sleep(TICK); raw = open(L, "rb").read()[shown:]; text = raw.decode(errors="replace").replace("\r", "\n")
            if len(raw) != size:
                size, moved = len(raw), time.time()
            cost = re.findall(r"^CHECK \w: .* cost (\S+) a token, on the L4", text, re.M)
            if cost and not abs(float(cost[-1]) - COST[ARM]) <= 0.01:  # nan is not within 0.01 either
                why = f"WRONG MODEL OR FORMAT: the check answers cost {cost} a token, on the L4 {COST[ARM]}"
            elif cost and not good:
                good = True; json.dump(way, open(O + "/judged_way.json", "w")); print("CHECK PASSED", ARM, cost, "after", int(time.time() - T0), "s", flush=True)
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
    ended[ARM] = [p.returncode, why]
text = open(L, errors="replace").read().replace("\r", "\n")
for l in text.split("\n"):
    if l.startswith(("WAY", "CHECK", "JUDGEEND", "judged_")) or re.search("KV cache|preempt|Backends selected", l): print(l[:300])
print(hide(text)[-3000:], flush=True)  # scores are read on the laptop
json.dump({"ended": ended, "way": way, "seconds": int(time.time() - T0)}, open(W + "/status.json", "w")); sh(f"find {W} -type f | xargs ls -la")
print("THE JOB ENDED", ended)  # never an error for Kaggle: the finished answers have to stay usable for --after
'''
code = base64.b64encode(buf.getvalue()).decode()
(out / "run.py").write_text(f'CODE = "{code}"\nAFTER, HOURS, ONLY, TICK, QUIET = {a.after!r}, {a.hours}, {a.only!r}, 10, 1200\nHOST, BASE, COST, FILES = {a.host!r}, {BASE[a.host]!r}, {COST[a.host]}, {FILES}\n' + body)
(out / "kernel-metadata.json").write_text(json.dumps({
    "id": f"{ME}/{a.name}", "title": a.name, "code_file": "run.py", "language": "python", "kernel_type": "script", "is_private": "true", "enable_gpu": "true", "enable_tpu": "false", "enable_internet": "true",
    "machine_shape": "NvidiaTeslaT4", "dataset_sources": [f"{ME}/rlvr-files"], "competition_sources": [], "kernel_sources": [f"{ME}/{a.after}"] if a.after else [], "model_sources": []}, indent=1))
print(out, len(code), "characters of code")
