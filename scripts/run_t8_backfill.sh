#!/usr/bin/env bash
set -u
ROOT='/home/xiaohuolong/E/ARIS科研/项目产出/research-aris-project-P3'
cd "$ROOT"
PY=/home/xiaohuolong/miniconda3/envs/p2seg/bin/python
export PYTHONPATH=src FEDCLBENCH_DATA=data
~/bin/gpu-run "$PY" -m fedcl_bench.cli sweep --spec specs/t8_backfill_iid30.json --out results/raw >> results/extension_chain.log 2>&1
echo "$(date '+%F %T') [backfill-iid30] exit=$?" >> results/extension_chain.log
