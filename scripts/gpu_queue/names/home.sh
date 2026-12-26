#!/usr/bin/env bash
# home check of PREREGISTERED_NAMES.md on one card, from nothing: states, half-A rules, adapters, right answers, second seeds of the idea check.
# Runs in /content/n2 (scripts/ src/ shared/ given/). Started again it goes on where it was. Everything worth keeping lands in keep/.
cd /content/n2; mkdir -p log keep/home cmp; export HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=.
exec 8>.lock; flock -n 8 || { echo "already running"; exit 0; }
[ ! -e keep/progress ] || mv keep/progress keep/progress.$(date +%s)  # an old FAILED must not end the watcher of a new start
T=$(date +%s); say(){ echo "$(date +%T) $(( $(date +%s)-T ))s $*" | tee -a keep/progress; }; die(){ say "FAILED $*"; say HOMESTOP; pkill -P $V; wait $V; exit 1; }  # the vLLM install in the background would keep the lock
once(){ local m=.done_$1; shift; [ -e $m ] || { "$@" && touch $m; }; }
M=Qwen/Qwen3-1.7B-Base; D=shared/qwen_teacher; echo '[]' > empty.json
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee -a keep/progress
env_(){ uv venv -q --allow-existing /content/v --python 3.12 && uv pip install -q --python /content/v/bin/python vllm==0.35.0 --torch-backend=auto datasets sympy psutil && /content/v/bin/python -c "import vllm, torch; print(vllm.__version__, torch.__version__)"; }
( once env env_ > log/env 2>&1 ) & V=$!
once pip pip install -q accelerate 'huggingface_hub[hf_xet]' > log/pip 2>&1
once get python -c "from huggingface_hub import snapshot_download as d; d('$M', allow_patterns=['*.json','*.safetensors','*.txt'])" > log/get 2>&1 || die download
once read python -u scripts/names_step1.py read $M $D R17 --proj given/proj_r17.pt > log/read 2>&1 || die read; say "$(tail -n 1 log/read)"
once prepare python -u scripts/gadget.py prepare $M=$D > log/prepare 2>&1 || die prepare
once make python -u scripts/names_compile.py make $D R17 - given cmp > log/make 2>&1 || die make; cp cmp/raw.json keep/; say "half-A rules done"
fit(){ python -u scripts/gadget.py fit --arm lora --hosts $M=cmp/$1 --texts empty.json --lr 5e-4 --seed $2 --out cmp/lora_$1_s$2 > log/fit_$1_s$2 2>&1 && cp cmp/lora_$1_s$2.* keep/; }
for a in self table true; do once fit_${a}_0 fit $a 0 || die "adapter $a"; say "adapter $a seed 0: $(grep CHOICE log/fit_${a}_s0 | grep -oE '"choice": \{[^}]*\}')"; done
python - <<'P' | tee -a keep/progress  # practice scores of the first run count only for an adapter that came out the same (registered: within 1 point)
import json
seen, first = json.load(open("given/seen.json")), {"self": 16.09, "table": 11.25, "true": 37.32}
for a, x in first.items():
    now = next(iter(json.load(open(f"cmp/lora_{a}_s0.json"))["choice"].values())); same = abs(now - x) <= 1; print(f"adapter {a} closes {now} now, {x} first:", "practice scores kept" if same else "practice scores thrown away")
    seen = {k: v for k, v in seen.items() if same or k.split()[0] != a}
json.dump(seen, open("keep/home/seen.json", "w"), indent=1)
P
[ -e keep/home/seen.json ] || die "practice scores"
wait $V; [ -e .done_env ] || die "vLLM could not be installed"
for m in 0.88 0.8; do
  /content/v/bin/python -u scripts/names_home.py run given/problems.json keep/home --rule given/self_0.pt --proj given/proj_r17.pt --lora self=cmp/lora_self_s0.pt table=cmp/lora_table_s0.pt true=cmp/lora_true_s0.pt --data $D --states R17 --memory $m --seen keep/home/seen.json >> log/home 2>&1 && break
  grep -qE 'OutOfMemory|out of memory' log/home || break
done
grep -q HOMEEND log/home || die "home check"; say "home check done: $(tail -n 3 keep/home/verdict.json | tr -d '\n')"; say HOMESTOP
for a in self table; do once fit_${a}_1 fit $a 1 && say "adapter $a seed 1 done" || say "NO SEED 1 for $a"; done
python scripts/names_compile.py show cmp > log/show 2>&1; say SEEDEND
