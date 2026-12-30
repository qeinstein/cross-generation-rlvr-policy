#!/usr/bin/env bash
# PREREGISTERED_LLAMA.md, statement 5, right after llama.sh: plain Llama with a page of four solved examples (F, G). Runs in /content/vl3, writes /content/vt/out/llama. However it ends, it hands the card to the control B (llama_without.sh in /content/vl2).
cd /content/vl3; O=/content/vt/out; R=$O/llama; exec 6>.lock_shots; flock -n 6 || { echo "already running"; exit 0; }
[ ! -e $O/progress_shots ] || mv $O/progress_shots $O/progress_shots.$(date +%s)
T=$(date +%s); say(){ echo "$(date +%T) $(( $(date +%s)-T ))s $*" | tee -a $O/progress_shots; }; die(){ say "FAILED $*"; exit 1; }
next(){ trap - EXIT; pkill -TERM -P $$ 2>/dev/null && { for _ in $(seq 10); do pkill -0 -P $$ 2>/dev/null || break; sleep 1; done; pkill -KILL -P $$ 2>/dev/null; sleep 1; }  # nothing of ours may still hold the card
  { grep -q LLAMAEND $O/progress_llama 2>/dev/null || pgrep -f '[v]otes/llama[.]sh' >/dev/null; } && (cd /content/vl2 && exec setsid bash scripts/gpu_queue/votes/llama_without.sh > job_without.log 2>&1 < /dev/null 6>&- &); }; trap next EXIT
export PATH=/content/v/bin:$PATH PYTHONPATH=. HF_HUB_DISABLE_TELEMETRY=1 VLLM_RAISE_ON_LOGIT_NANS=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p $O/log $R; ! pgrep -f '[v]otes/llama_without[.]sh' >/dev/null || die "llama_without.sh is still running"; say "waits for the Llama test"
until grep -q LLAMAEND $O/progress_llama 2>/dev/null || ! pgrep -f '[v]otes/llama[.]sh' >/dev/null; do sleep 3; done; grep -q LLAMAEND $O/progress_llama || die "the Llama test ended with an error"
one(){ python -u scripts/other_family.py judge problems_shots.json $R shots >> $O/log/shots 2>&1; }
one || { say "once more"; sleep 20; one; } || die "$(grep -E 'Error|does not run' $O/log/shots | tail -n 1 | cut -c1-300)"; say "judge shots done"
python scripts/other_family.py verdict problems_shots.json $R > $R/verdict_shots.json.tmp 2>> $O/log/shots || die verdict; mv $R/verdict_shots.json.tmp $R/verdict_shots.json; say SHOTSEND
