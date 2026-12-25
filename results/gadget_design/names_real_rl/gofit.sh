#!/bin/bash
cd ~/.cache/rlvr_tmp/realrl; export OMP_NUM_THREADS=1 TMPDIR=~/.cache/rlvr_tmp
PY="uv run --offline --no-project --python 3.12 --index https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match --with torch --with numpy python -W ignore"
printf '%s\n' "pythia 0" "gpt2 0" "pythia 1" "gpt2 1" "pythia 2" "gpt2 2" | xargs -P 3 -I{} bash -c 'set -- {}; '"$PY"' fit.py $1 $2 > fit_$1_$2.log 2>&1'
cat fit_*_?.log | tail -100
