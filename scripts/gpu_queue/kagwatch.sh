#!/usr/bin/env bash
# kagwatch.sh KERNEL: return only when Kaggle itself says the job ended; keeps the access token fresh
while :; do
  ~/.local/share/uv/tools/kaggle/bin/python "$(dirname "$0")/kagrenew.py" >/dev/null 2>&1
  s=$(timeout 40 kaggle kernels status $1 2>&1 | tail -1)
  grep -qE 'KernelWorkerStatus\.(ERROR|COMPLETE|CANCEL)' <<<"$s" && { echo "$s"; timeout 60 kaggle kernels logs $1 2>&1 | tail -c 9000; exit 0; }
  sleep 60
done
