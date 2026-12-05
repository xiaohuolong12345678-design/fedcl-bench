#!/usr/bin/env bash
set -u
ROOT='/home/xiaohuolong/E/ARIS科研/项目产出/research-aris-project-P3'
cd "$ROOT"
PY=/home/xiaohuolong/miniconda3/envs/p2seg/bin/python
export PYTHONPATH=src FEDCLBENCH_DATA=data
LOG=results/extension_chain.log
echo "$(date '+%F %T') [fecam-chain] start" >> "$LOG"
for spec in t9_fecam_clients t9_fecam_core t9_fecam_inr t9_fecam_budget; do
  echo "$(date '+%F %T') [fecam-chain] launching $spec" >> "$LOG"
  ~/bin/gpu-run "$PY" -m fedcl_bench.cli sweep --spec "specs/${spec}.json" --out results/raw >> "$LOG" 2>&1
  echo "$(date '+%F %T') [fecam-chain] $spec exit=$?" >> "$LOG"
done
echo "$(date '+%F %T') [fecam-chain] all done" >> "$LOG"
