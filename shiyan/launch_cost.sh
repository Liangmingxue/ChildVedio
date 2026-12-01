#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
exec 9>cost.lock
flock -n 9
echo running > cost.status
if bash run.sh cost_benchmark.py; then
    echo complete > cost.status
else
    echo failed > cost.status
    exit 1
fi
