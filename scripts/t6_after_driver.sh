#!/bin/bash
# 等 drive_benchmark.py 退出后, 在 GPU 空闲时跑 FEMNIST writer 轴层
source ~/.aris/env.sh
cd "/media/xiaohuolong/E/ARIS科研/项目产出/research-aris-project-P3"
export PYTHONPATH=src FEDCLBENCH_DATA=data
PY=/home/xiaohuolong/miniconda3/envs/p2seg/bin/python
while pgrep -f drive_benchmark.py > /dev/null; do sleep 300; done
echo "$(date '+%H:%M') driver exited; waiting for GPU >= 6000MB" >> results/gpu_wait.log
while true; do
  FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  [ "$FREE" -ge 4500 ] && break
  echo "$(date '+%H:%M') free=${FREE}MB waiting" >> results/gpu_wait.log
  sleep 300
done
$PY -m fedcl_bench.cli sweep --spec specs/t6_femnist.json >> results/sweep_t6.log 2>&1
echo T6_DONE >> results/gpu_wait.log
