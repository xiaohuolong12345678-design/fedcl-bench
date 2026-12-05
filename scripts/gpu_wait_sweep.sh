#!/bin/bash
# 错峰规则守卫: free VRAM >= 6000MB 才启动训练; 每5分钟复查(规则30分钟粒度,更保守)
source ~/.aris/env.sh
cd "/media/xiaohuolong/E/ARIS科研/项目产出/research-aris-project-P3"
export PYTHONPATH=src FEDCLBENCH_DATA=data
PY=/home/xiaohuolong/miniconda3/envs/p2seg/bin/python
while true; do
  FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  if [ "$FREE" -ge 6000 ]; then break; fi
  echo "$(date '+%H:%M') free=${FREE}MB <6000, waiting..." >> results/gpu_wait.log
  sleep 300
done
echo "$(date '+%H:%M') free=${FREE}MB, starting calibration sweeps" >> results/gpu_wait.log
$PY -m fedcl_bench.cli sweep --spec specs/calibration_gate.json >> results/sweep_cal.log 2>&1
$PY -m fedcl_bench.cli sweep --spec specs/calibration_centralized.json >> results/sweep_cal.log 2>&1
echo CALIBRATION_DONE >> results/gpu_wait.log
