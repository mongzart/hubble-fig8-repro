#!/usr/bin/env bash
set -uo pipefail
mkdir -p logs
CUDA_VISIBLE_DEVICES=0 .venv/bin/python run_cuda_manifest.py --manifest manifest_finish_gpu0.json --execute > logs/finish_gpu0.log 2>&1 &
pid0=$!
CUDA_VISIBLE_DEVICES=1 .venv/bin/python run_cuda_manifest.py --manifest manifest_finish_gpu1.json --execute > logs/finish_gpu1.log 2>&1 &
pid1=$!
wait "$pid0"; rc0=$?
wait "$pid1"; rc1=$?
printf 'GPU0 exit=%s GPU1 exit=%s\n' "$rc0" "$rc1"
if [ "$rc0" -ne 0 ] || [ "$rc1" -ne 0 ]; then exit 1; fi
