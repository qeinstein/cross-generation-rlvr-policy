#!/usr/bin/env bash
# chain.sh SCRATCH REPO: ask for an A100 or L4 until one is free, then set it up. The jobs start by hand, once the audits are in.
export COLAB_CLI_ASSIGN_RETRIES=0; bash $2/scripts/gpu_queue/acquire_al.sh $1 || exit $?
bash $2/scripts/gpu_queue/names/setup.sh $1 $2 "$(cat $1/got)"; timeout 40 colab usage 2>&1 | tail -3
