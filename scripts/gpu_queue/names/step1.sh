#!/usr/bin/env bash
# step 1 of PREREGISTERED_NAMES.md on one card. Runs in /content/n1 (scripts/, shared/). Started again it goes on where it was.
cd /content/n1; mkdir -p out log; export HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
T=$(date +%s); say(){ echo "$(( $(date +%s)-T ))s $*" | tee -a out/progress; }; D=shared/qwen_teacher; N="python -u scripts/names_step1.py"
once(){ local m=.done_$1; shift; ( flock 9; [ -e $m ] || { "$@" && touch $m; } ) 9>$m.lock; }  # a second start waits for a copy that still runs
die(){ say "FAILED $*"; exit 1; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee -a out/progress
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader -l 20 >> out/gpu.txt & G=$!; trap 'kill $G' EXIT
have(){ until grep -q "have $1" log/get; do pgrep -f '[g]et.py' >/dev/null || grep -q "have $1" log/get || return 1; sleep 2; done; }  # wait for a download
BIG=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | awk '{print ($1>30000)}')
net(){ EMB_LR=1e-3 DROP=0.2 PER_OUT=out/net_$1.npz once net$1 python -u scripts/universal_probe.py $D full $1 24 >> log/net$1 2>&1 && say "network $1 done"; }
small(){ have Qwen/Qwen3-1.7B-Base && once r17 $N read Qwen/Qwen3-1.7B-Base $D R17 >> log/r17 2>&1 && cp R17/proj.pt out/proj_r17.pt && once self $N fit $D R17 out --name self >> log/self 2>&1 && say "1.7B's own rule done"; }
if [ $BIG = 1 ]; then net 0 & A=$!; net 1 & B=$!; net 2 & C=$!; else (net 0 && net 1 && net 2) & A=$!; B=$A; C=$A; fi
small & S=$!
once tables $N tables $D out >> log/tables 2>&1 || die tables; say "tables done"
have Qwen/Qwen2.5-7B || die download; [ $BIG = 1 ] || wait $S || die self  # an L4 has no room for both models
once r7 $N read Qwen/Qwen2.5-7B $D R7 --pass-tokens $([ $BIG = 1 ] && echo 16000 || echo 8000) >> log/r7 2>&1 || die r7; cp R7/proj.pt out/proj_r7.pt; say "7B has read"
once rule $N fit $D R7 out --name rule --extras >> log/rule 2>&1 || die rule; say "rule done"
for j in $S $A $B $C; do wait $j || die "self or network"; done
$N verdict out > log/verdict 2>&1 || die verdict; cp -r log out/; tar czf out.tgz out; say ALLDONE
