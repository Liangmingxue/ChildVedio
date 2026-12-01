#!/usr/bin/env bash
# Wait for the cost benchmark to release GPU 1, then run the corrective experiments on GPU 1 only.
set -u
cd "$(dirname "$0")"
echo waiting > fix.status
exec 8>cost.lock
flock 8
exec 8>&-
echo running > fix.status
export CUDA_VISIBLE_DEVICES=1
if bash run.sh fusion_refit.py && bash run.sh clause_rescore.py; then
    echo complete > fix.status
else
    echo failed > fix.status
    exit 1
fi
