#!/bin/bash
# pack2.sh OUT TEXTS PROBLEMS [FOLDER...]: the upload folder of step2.sh and trial2.sh; FOLDER: d_NAME with answers.json from the trial
set -e; O=${1:?}; T=$2; P=$3; shift 3; R=$(cd "$(dirname "$0")/../../.." && pwd); [ -e "$O" ] && { echo "$O exists"; exit 1; }
mkdir -p "$O/scripts/gpu_queue/gadget"; cp "$T" "$O/texts_16x64_8.json"; cp "$P" "$O/problems.json"; cp "$R"/scripts/{compile_v2,gadget,gadget_data,gadget_step1,gadget_step2,step1_teacher_eval_audit}.py "$O/scripts/"
cp "$R/scripts/gpu_queue/gadget/lib2.sh" "$O/scripts/gpu_queue/gadget/"; mkdir -p "$O/src"; cp -r "$R/src/compiler" "$R/src/eval_harness" "$O/src/"; [ -e "$R/src/__init__.py" ] && cp "$R/src/__init__.py" "$O/src/"
find "$O" -name __pycache__ -type d -prune -exec rm -r {} +; for f in "$@"; do mkdir -p "$O/$(basename "$f")"; cp "$f/answers.json" "$O/$(basename "$f")/"; done; du -sh "$O"
