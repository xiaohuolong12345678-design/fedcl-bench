#!/usr/bin/env bash
# B 线扩展实验链：客户端轴 -> ImageNet-R -> 预算敏感性
# 每段独立包 gpu-run（串行拿锁）；sweep 自带断点续跑（已存在输出自动跳过）
set -u
ROOT='/home/xiaohuolong/E/ARIS科研/项目产出/research-aris-project-P3'
cd "$ROOT"
PY=/home/xiaohuolong/miniconda3/envs/p2seg/bin/python
export PYTHONPATH=src FEDCLBENCH_DATA=data
LOG=results/extension_chain.log

echo "$(date '+%F %T') [chain] start" >> "$LOG"
for spec in t3_clients_full t7_imagenetr t8_budget; do
  echo "$(date '+%F %T') [chain] launching $spec" >> "$LOG"
  ~/bin/gpu-run "$PY" -m fedcl_bench.cli sweep --spec "specs/${spec}.json" --out results/raw >> "$LOG" 2>&1
  echo "$(date '+%F %T') [chain] $spec exit=$?" >> "$LOG"
done
echo "$(date '+%F %T') [chain] all done" >> "$LOG"
