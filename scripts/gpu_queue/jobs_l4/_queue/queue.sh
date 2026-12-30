#!/usr/bin/env bash
# Runs /content/jobs/*.sh in name order, one at a time, forever. New jobs can be added while it runs.
mkdir -p /content/jobs /content/logs; cd /content/step1
export PYTHONPATH=. HF_HUB_DISABLE_TELEMETRY=1 PATH=/content/venv/bin:$PATH PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
while pgrep -f '[r]emote_14b.sh' >/dev/null; do sleep 5; done
while :; do
  j=$(for f in /content/jobs/*.sh; do [ -e "$f" ] && [ ! -e "$f.done" ] && [ ! -e "$f.failed" ] && echo "$f"; done | head -1)
  [ -z "$j" ] && { sleep 5; continue; }
  n=$(basename $j .sh); echo "$n $(date +%s)" > /content/current
  # model downloads fill the disk; the ones still needed come back in a minute or two
  need=65; case $n in *14*) need=125;; esac
  [ $(df --output=avail -BG /content | tail -1 | tr -dc 0-9) -lt $need ] && rm -rf /root/.cache/huggingface/hub/models--*
  bash -e $j > /content/logs/$n.log 2>&1 && touch $j.done || touch $j.failed
  echo "$n $(date +%s) $([ -e $j.done ] && echo done || echo FAILED)" >> /content/history; rm -f /content/current
done
