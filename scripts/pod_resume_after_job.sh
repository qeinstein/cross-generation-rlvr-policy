#!/usr/bin/env bash
# Pod helper: wait for the currently running pipeline job (PID $1) to exit, run the MATH-500
# evaluation-format diagnostic on the free GPU, then relaunch the pipeline with the current code.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=/workspace/venv/bin/python
JOB_PID="$1"
while kill -0 "$JOB_PID" 2>/dev/null; do sleep 10; done
echo "[resume] job $JOB_PID exited at $(date -u)"
OLMO=allenai/Olmo-3-1025-7B
for M in \
  "olmo_rlzero_math=allenai/Olmo-3-7B-RL-Zero-Math" \
  "olmo_main_base=$OLMO@main" \
  "olmo_s1_base=$OLMO@stage1-step1413814" \
  "olmo_s1_teacher=$OLMO@stage1-step1413814+results/adapters/olmo3_s1_rl_teacher_s42.pt:1.0" \
  "olmo_s2_base=$OLMO@stage2-step47684"; do
  timeout 2400 $PY -u scripts/diag_math_eval_format.py --model "$M" --settings base:768 base:4096 instruct:4096 \
    || echo "[resume] diag failed for $M"
done
timeout 1200 $PY -u scripts/diag_math_eval_format.py --model "llama31_8b_base=NousResearch/Meta-Llama-3.1-8B" \
  --settings base:768 math_4shot:768 || echo "[resume] diag failed for llama"
echo "[resume] diagnostics done at $(date -u); relaunching pipeline"
echo "=== RELAUNCH with faithful RELEX + 13f code Step-0 (a2e27fc+)" >> /workspace/pipeline.log
setsid nohup $PY -u scripts/gpu_pipeline.py --retry-failed >> /workspace/pipeline.log 2>&1 < /dev/null &
echo "[resume] pipeline pid $!"
