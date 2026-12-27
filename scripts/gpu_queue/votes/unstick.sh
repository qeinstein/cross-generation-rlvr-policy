#!/usr/bin/env bash
# PREREGISTERED_UNSTICK.md on the card of the vote test: waits for run.sh to end; key.sh waits for this one. Runs in /content/vk, reads /content/vt/out/none, writes /content/vt/out/unstick.
cd /content/vk; O=/content/vt/out; exec 7>.lock_unstick; flock -n 7 || { echo "already running"; exit 0; }
[ ! -e $O/progress_unstick ] || mv $O/progress_unstick $O/progress_unstick.$(date +%s)
T=$(date +%s); say(){ echo "$(date +%T) $(( $(date +%s)-T ))s $*" | tee -a $O/progress_unstick; }; die(){ say "FAILED $*"; exit 1; }
export PATH=/content/v/bin:$PATH PYTHONPATH=. HF_HUB_DISABLE_TELEMETRY=1 VLLM_RAISE_ON_LOGIT_NANS=1 TOKENIZERS_PARALLELISM=false
mkdir -p $O/unstick; [ "$(df --output=avail -BG /root /content | tail -n +2 | sort -n | head -1 | tr -dc 0-9)" -ge 45 ] || die "less than 45 GB of disk left"  # the 7B is stored in 32 bits: 30.5 GB
[ -e $O/verdict_unstick.json ] && { say UNSTICKEND; exit 0; }
python -c "from huggingface_hub import snapshot_download as d; d('hkust-nlp/Qwen-2.5-7B-SimpleRL-Zoo', allow_patterns=['*.json', '*.safetensors', '*.txt'])" > $O/log/get7b 2>&1 || die download
say "the 7B is here"
until grep -q VOTESEND $O/progress 2>/dev/null; do grep -q FAILED $O/progress 2>/dev/null && die "the vote test ended with an error"; sleep 3; done
while pgrep -f '[s]cripts/votes.py' >/dev/null; do sleep 5; done  # one job on the card at a time, also after a restart
for step in source host; do python -u scripts/unstick.py $step problems.json $O/none $O/unstick >> $O/log/unstick 2>&1 || die "$step: $(grep -E 'Error|error' $O/log/unstick | tail -n 1 | cut -c1-300)"; say "$step done"; done
python scripts/unstick.py verdict $O/unstick > $O/verdict_unstick.json.tmp 2> $O/log/verdict_unstick || die verdict; mv $O/verdict_unstick.json.tmp $O/verdict_unstick.json; say UNSTICKEND
