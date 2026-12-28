"""Build the two private Kaggle jobs for GSM8K (two T4s each, float16): python scripts/kaggle_gsm.py OUT_FOLDER ADAPTERS_AND_PROBLEMS_FOLDER

OUT_FOLDER/data is the private dataset (gsm_{mistral,llama}.json and {mistral,llama}_{S,B}.pt), OUT_FOLDER/rlvr-gsm-{mistral,llama} are the jobs.
Then: kaggle datasets create -p OUT/data, and per job: kaggle kernels push -p OUT/rlvr-gsm-NAME --accelerator NvidiaTeslaT4
"""
import base64, hashlib, io, json, shutil, sys, tarfile  # noqa: E401
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent; D, SRC = Path(sys.argv[1]), Path(sys.argv[2]); OWNER = sys.argv[3]
(D / "data").mkdir(parents=True, exist_ok=True); sums = {}
for f in [f"{x}_{y}.pt" for x in ("mistral", "llama") for y in "SB"] + ["gsm_mistral.json", "gsm_llama.json"]:
    shutil.copy(SRC / f, D / "data" / f); sums[f] = hashlib.md5((SRC / f).read_bytes()).hexdigest()
(D / "data/dataset-metadata.json").write_text(json.dumps({"title": "rlvr-gsm", "id": f"{OWNER}/rlvr-gsm", "licenses": [{"name": "other"}]}))
buf = io.BytesIO()
with tarfile.open(fileobj=buf, mode="w:xz") as t:
    for d in ("src", "scripts"):
        t.add(ROOT / d, d, filter=lambda i: None if "__pycache__" in i.name else i)
BODY = r'''
import base64, glob, hashlib, io, json, os, shutil, signal, subprocess, tarfile, threading, time
T0 = time.time(); W = "/kaggle/working"; HOURS = 8.5; os.makedirs("/tmp/w", exist_ok=True); os.chdir("/tmp/w")
tarfile.open(fileobj=io.BytesIO(base64.b64decode(CODE)), mode="r:xz").extractall(".")
sh = lambda c: subprocess.run(c, shell=True, check=True)
sh("nvidia-smi; free -g | head -2; df -h /tmp /kaggle/working | cat; nproc")
for name, md5 in FILES.items():
    if FAMILY in name:
        src = glob.glob(f"/kaggle/input/**/{name}", recursive=True); assert src, f"{name} is missing"
        assert hashlib.md5(open(src[0], "rb").read()).hexdigest() == md5, f"{name} is not the file on the laptop"; shutil.copy(src[0], name)
sh("pip install -q uv && uv venv -q /tmp/venv --python 3.12 && uv pip install -q --python /tmp/venv/bin/python vllm==0.35.0 datasets sympy psutil && uv pip install -q --python /tmp/venv/bin/python --no-deps accelerate==1.16.0")
E = {**os.environ, "PYTHONPATH": ".", "HF_HOME": "/tmp/hf", "HF_HUB_DISABLE_TELEMETRY": "1", "VLLM_RAISE_ON_LOGIT_NANS": "1", "TOKENIZERS_PARALLELISM": "false", "PATH": "/tmp/venv/bin:" + os.environ["PATH"]}
def left(): return HOURS * 3600 - (time.time() - T0)
def run(*c):  # its lines also go to the job's log; ended by ourselves before Kaggle does, so that everything finished is kept
    print(int(time.time() - T0), "s", *c[-7:], flush=True); p = subprocess.Popen(c, env=E, start_new_session=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace"); late = threading.Timer(max(left(), 1), lambda: os.killpg(p.pid, signal.SIGKILL)); late.start(); log = open(f"{W}/log.txt", "a")
    for l in p.stdout:
        log.write(l)
        if l.startswith(("CHECK", "JUDGED", "ADDED")) or "Error" in l: print(l[:600], end="", flush=True)
    code = p.wait(); late.cancel(); log.close()
    if code: raise SystemExit(f"stopped: exit {code} after {int(time.time() - T0)} s")
def get(repo):
    for i in range(3):
        o = subprocess.run(["python", "-c", "import sys; from huggingface_hub import snapshot_download as d; print(d(sys.argv[1], allow_patterns=['*.json', 'model*.safetensors', 'tokenizer*']))", repo], env=E, capture_output=True, text=True)
        if o.returncode == 0: return o.stdout.strip().split("\n")[-1]
        print(o.stderr[-800:], flush=True); time.sleep(10)
    raise SystemExit("no download of " + repo)
def judge(arm, model): run("python", "-u", "scripts/gsm_t4.py", "judge", f"gsm_{FAMILY}.json", W, arm, model, "--host", FAMILY)
HOST, TWIN = MODELS
plain = get(HOST); print(int(time.time() - T0), "s plain model is here", flush=True)
run("python", "-u", "scripts/gsm_t4.py", "add", plain, f"{FAMILY}_S.pt", "/tmp/with"); judge("S", "/tmp/with"); shutil.rmtree("/tmp/with")
judge("R", get(TWIN)); judge("A", plain)
run("python", "-u", "scripts/gsm_t4.py", "add", plain, f"{FAMILY}_B.pt", "/tmp/with"); judge("B", "/tmp/with")
print("KAGEND", int(time.time() - T0), "s", flush=True)
'''
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from other_family import HOSTS  # noqa: E402
from step1_teacher_eval_audit import MODELS  # noqa: E402

code = base64.b64encode(buf.getvalue()).decode()
for fam, pair in HOSTS.items():
    k = D / f"rlvr-gsm-{fam}"; k.mkdir(exist_ok=True); (k / "run.py").write_text(f"CODE = {code!r}\nFILES = {sums!r}\nFAMILY = {fam!r}\nMODELS = {tuple(MODELS[x] for x in pair)!r}\n" + BODY)
    (k / "kernel-metadata.json").write_text(json.dumps({"id": f"{OWNER}/rlvr-gsm-{fam}", "title": f"rlvr-gsm-{fam}", "code_file": "run.py", "language": "python", "kernel_type": "script", "is_private": "true", "enable_gpu": "true", "enable_tpu": "false", "enable_internet": "true", "machine_shape": "NvidiaTeslaT4", "dataset_sources": [f"{OWNER}/rlvr-gsm"], "competition_sources": [], "kernel_sources": [], "model_sources": []}, indent=1))
print("built", [f"{(D / f'rlvr-gsm-{x}/run.py').stat().st_size / 1e3:.0f} KB" for x in HOSTS], sums)
