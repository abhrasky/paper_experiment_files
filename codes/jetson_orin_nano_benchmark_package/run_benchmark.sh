#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

bash scripts/capture_jetson_state.sh
python3 scripts/verify_package.py
python3 scripts/benchmark_runtime.py \
  --device 0 \
  --power-backend tegrastats \
  --warmup 50 \
  --iterations 500 \
  --repeats 5 \
  --cooldown-seconds 30 \
  --idle-sample-seconds 5 \
  --sample-interval 0.1 \
  --resume
python3 scripts/summarize_results.py
