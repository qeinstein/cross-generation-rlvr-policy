#!/usr/bin/env bash
# chain_any.sh SCRATCH REPO: get an A100, L4 or G4, whichever is free first, set it up, sync until the first job ends
D=$1; R=$2; export COLAB_CLI_ASSIGN_RETRIES=0
bash $D/acquire_any.sh $D || exit $?
unset S JOBS
case "$(cat $D/got)" in
  step1c) export S=step1c JOBS=$D/jobsL4;;
  step1g) export S=step1g   # full A100 job list; return right after setup so the hourly price is read first
    bash $D/deploy.sh $D $R || exit 6; timeout 40 colab usage 2>&1 | tail -3; echo "G4 READY: check price and memory"; exit 0;;
esac
bash $D/go.sh $D $R
