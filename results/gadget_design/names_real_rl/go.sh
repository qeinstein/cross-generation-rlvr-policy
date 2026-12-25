#!/bin/bash
cd ~/.cache/rlvr_tmp/realrl; export OMP_NUM_THREADS=1 TMPDIR=~/.cache/rlvr_tmp
PY="uv run --offline --no-project --python 3.12 --index https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match --with torch --with transformers --with safetensors --with numpy --with accelerate python -W ignore"
(for w in 0; do $PY read.py smol 0 2; done) > s0.log 2>&1 & $PY read.py smol 1 2 > s1.log 2>&1 & (for h in pythia gpt2; do $PY read.py $h 0 1; done) > h.log 2>&1 & wait
tr '\r' '\n' < s0.log | tail -1; tr '\r' '\n' < s1.log | tail -1; grep -a places h.log | tr '\r' '\n' | grep places
