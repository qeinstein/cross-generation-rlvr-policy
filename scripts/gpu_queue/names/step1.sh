#!/usr/bin/env bash
# step 1 of PREREGISTERED_NAMES.md on one card. Runs in /content/n1 (scripts/, shared/). Started again it goes on where it was.
cd /content/n1; mkdir -p out log; export HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
T=$(date +%s); say(){ echo "$(( $(date +%s)-T ))s $*" | tee -a out/progress; }; D=shared/qwen_teacher; N="python -u scripts/names_step1.py"
once(){ local m=.done_$1; shift; [ -e $m ] && return 0; "$@" && touch $m; }
die(){ say "FAILED $*"; exit 1; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee -a out/progress
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader -l 20 >> out/gpu.txt & G=$!; trap 'kill $G' EXIT
once r7 $N read Qwen/Qwen2.5-7B $D R7 > log/r7 2>&1 || die r7; say "7B has read"
once r17 $N read Qwen/Qwen3-1.7B-Base $D R17 > log/r17 2>&1 || die r17; say "1.7B has read"; cp R7/proj.pt out/proj_r7.pt; cp R17/proj.pt out/proj_r17.pt
once tables $N tables $D out > log/tables 2>&1 || die tables; say "tables done"
net(){ EMB_LR=1e-3 DROP=0.2 PER_OUT=out/net_$1.npz once net$1 python -u scripts/universal_probe.py $D full $1 24 > log/net$1 2>&1; }
(for s in 0 1 2; do net $s || exit 1; done; say "network done") & P=$!
once rule $N fit $D R7 out --name rule --extras > log/rule 2>&1 || die rule; say "rule done"
once self $N fit $D R17 out --name self > log/self 2>&1 || die self; say "1.7B's own rule done"
wait $P || die net
$N verdict out > log/verdict 2>&1 || die verdict; cp -r log out/; tar czf out.tgz out; say ALLDONE
