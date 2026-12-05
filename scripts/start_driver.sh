#!/bin/bash
setsid nohup /home/xiaohuolong/miniconda3/envs/p2seg/bin/python scripts/drive_benchmark.py >> results/driver_stdout.log 2>&1 &
echo "driver launched $!"
