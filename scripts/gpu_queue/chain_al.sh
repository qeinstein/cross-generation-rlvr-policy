#!/usr/bin/env bash
# chain_al.sh SCRATCH REPO: get an A100 or L4, whichever is free first, and start only tests 1 and 2 (on an L4: the parts without RAST)
D=$1; R=$2; export COLAB_CLI_ASSIGN_RETRIES=0
bash $D/acquire_al.sh $D || exit $?
case "$(cat $D/got)" in
  step1b) unset S; export JOBS=$D/jobsT;;
  step1c) export S=step1c JOBS=$D/jobsTL4;;
  *) echo "unknown session"; exit 7;;
esac
exec bash $D/go.sh $D $R
