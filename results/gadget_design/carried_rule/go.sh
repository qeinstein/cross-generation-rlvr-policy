#!/bin/bash
cd ~/.cache/rlvr_tmp/rule; export OMP_NUM_THREADS=1 TMPDIR=~/.cache/rlvr_tmp
PY="uv run --offline --no-project --python 3.12 --index https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match --with torch --with transformers --with safetensors --with numpy --with accelerate python -W ignore"
for w in 0 1 2; do nice -n 3 $PY src.py $w 3 > src$w.log 2>&1 & done; wait
for h in gpt2 opt pythia; do nice -n 3 $PY tgt.py $h > tgt_$h.log 2>&1 & done; wait
grep -hv -E 'Loading|dtype' src?.log tgt_*.log
