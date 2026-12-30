#!/usr/bin/env bash
# PREREGISTERED_LLAMA.md, after llama.sh: check the engine against the training code, then control B (the file made from Qwen before its RL), if S helped. Runs in /content/vl2, writes /content/vt/out/llama. Started again it goes on where it was.
cd /content/vl2; O=/content/vt/out; R=$O/llama; exec 4>.lock_without; flock -n 4 || { echo "already running"; exit 0; }
[ ! -e $O/progress_without ] || mv $O/progress_without $O/progress_without.$(date +%s)
T=$(date +%s); say(){ echo "$(date +%T) $(( $(date +%s)-T ))s $*" | tee -a $O/progress_without; }; die(){ say "FAILED $*"; exit 1; }
export PATH=/content/v/bin:$PATH PYTHONPATH=. HF_HUB_DISABLE_TELEMETRY=1 VLLM_RAISE_ON_LOGIT_NANS=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
[ -e $R/judged_B.json.gz ] && { say WITHOUTEND; exit 0; }; mkdir -p $R
python -c "from huggingface_hub import snapshot_download as d; d('Qwen/Qwen2.5-7B', allow_patterns=['*.json', '*.safetensors', '*.txt'])" > $O/log/get_qwen 2>&1 || die download; say "Qwen before RL is here"
until grep -q LLAMAEND $O/progress_llama 2>/dev/null || ! pgrep -f '[v]otes/llama[.]sh' >/dev/null; do sleep 3; done; grep -q LLAMAEND $O/progress_llama || die "the Llama test ended with an error"
run(){ local name=$1; shift; "$@" >> $O/log/without 2>&1 || { say "$name once more"; sleep 20; "$@" >> $O/log/without 2>&1; } || die "$name: $(grep -E 'Error|does not run' $O/log/without | tail -n 1 | cut -c1-300)"; say "$name done"; }
run check python -u scripts/other_family.py check problems_llama.json $R --dir .
python scripts/other_family.py verdict problems_llama.json $R > $R/verdict_now.json 2>> $O/log/without || die verdict
python -c "import json,sys; sys.exit('S' not in json.load(open('$R/verdict_now.json'))['holds under both']['2. a file carries across families'])" || { say "S did not help, so no control is needed. WITHOUTEND"; exit 0; }
P="--pair 7b_llama8b_base --seeds 42 --n-prompts 1024"; mkdir -p results/adapters_v2/7b_llama8b; cp -n q4_sft_s42.json results/adapters_v2/7b_llama8b/
run answers python -u scripts/compile_v2.py rollouts $P --source teacher_f16
run training python -u scripts/compile_v2.py fit $P --arm sft --like 7b_llama8b/q4_sft --name q4_sftbase --pass-tokens 0
cp results/adapters_v2/7b_llama8b_base/q4_sftbase_s42.* .; cp results/adapters_v2/7b_llama8b_base/*s42* $R/
run judging python -u scripts/other_family.py judge problems_llama.json $R without --dir .
python scripts/other_family.py verdict problems_llama.json $R > $R/verdict_now.json 2>> $O/log/without || die verdict; say WITHOUTEND
