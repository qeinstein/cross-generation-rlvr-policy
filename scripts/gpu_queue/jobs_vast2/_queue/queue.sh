#!/usr/bin/env bash
# Runs /content/jobs/*.sh in name order, one at a time, then waits for more. If the GPU check fails, nothing else runs.
cd /content/step1; export PYTHONPATH=. HF_HUB_DISABLE_TELEMETRY=1 PATH=/content/venv/bin:$PATH PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True VLLM_USE_FLASHINFER_SAMPLER=1
while :; do
  j=$(for f in /content/jobs/*.sh; do [ -e "$f" ] && [ ! -e "$f.done" ] && [ ! -e "$f.failed" ] && echo "$f"; done | head -1)
  if [ -z "$j" ] || [ -e /content/jobs/57_gpu_check.sh.failed ]; then sleep 5; continue; fi
  n=$(basename "$j" .sh); echo "$n $(date +%s)" > /content/current
  bash -e "$j" > /content/logs/$n.log 2>&1 && touch "$j.done" || touch "$j.failed"
  echo "$n $(date +%s) $([ -e "$j.done" ] && echo done || echo FAILED)" >> /content/history; rm -f /content/current
done
