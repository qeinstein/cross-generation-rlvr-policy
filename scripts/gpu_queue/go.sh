#!/usr/bin/env bash
# wait for the machine that acquire14.sh is asking for, set it up, then sync until the first job ends
D=$1; R=$2
until timeout 60 colab sessions 2>&1 | grep -q ${S:-step1b}; do sleep 10; done
bash $D/deploy.sh $D $R || exit 6
timeout 40 colab usage 2>&1 | tail -3
bash $D/watchq.sh $D $R 0
