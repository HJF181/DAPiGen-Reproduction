#!/usr/bin/env bash
set -euo pipefail

PY=/home/hanyi/miniconda3/envs/hjf_mdl/bin/python
PIPE=/home/hanyi/HJF/PI_ClosedLoop/code/pcff_pipeline.py
WORKDIR=/home/hanyi/HJF/PI_ClosedLoop/md_runs

echo "[$(date '+%F %T')] === START Stage 4A (ANC_01_DP20: 10 chains x DP=20 = 7820 atoms) ==="
"$PY" "$PIPE" --mode stage4a --mol-id ANC_01_DP20 --work-dir "$WORKDIR"

echo "[$(date '+%F %T')] === START Stage 4B v3 (ANC_01_DP20: 900K -> 250K slow cooling) ==="
"$PY" "$PIPE" --mode stage4b --mol-id ANC_01_DP20 --work-dir "$WORKDIR" --t-high 900 --max-v-ratio 1.12 --s4b-subdir stage4b_cooling_v3

echo "[$(date '+%F %T')] === ALL DONE (ANC_01_DP20) ==="
