#!/usr/bin/env bash
# Run the full pipeline after the reward model is trained: baseline, DPO, PPO.
set -euo pipefail
LOG="${LOG_DIR:-outputs/logs}"
mkdir -p "$LOG"
uv run python -m rlhf_distil.compare baseline 2>&1 | tee "$LOG/baseline.log"
uv run python -m rlhf_distil.dpo 2>&1 | tee "$LOG/dpo.log"
uv run python -m rlhf_distil.ppo 2>&1 | tee "$LOG/ppo.log"
uv run python -m rlhf_distil.compare compare
