#!/bin/bash
# Master serial queue for ALL remaining GPU work (v1.05).
# Runs strictly sequentially; each sweep's internal guard (free>=1500MB)
# paces starts. Waits for the already-running T1 sweep to finish first.
source ~/.aris/env.sh
cd "/media/xiaohuolong/E/ARIS科研/项目产出/research-aris-project-P3"
export PYTHONPATH=src FEDCLBENCH_DATA=data PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/home/xiaohuolong/miniconda3/envs/p2seg/bin/python
Q=results/master_queue.log
echo "$(date '+%m-%d %H:%M') master queue started" >> $Q

# 0. wait for the running T1 sweep to exit (it is valid naive work)
while pgrep -f "specs/t1_core.json" > /dev/null; do sleep 120; done
echo "$(date '+%m-%d %H:%M') T1 done/exited" >> $Q

# 1. derpp r30 calibration rerun (fixed code) + gate re-evaluation
$PY -m fedcl_bench.cli sweep --spec specs/calibration_gate_lite.json --out results/calibration >> $Q 2>&1
$PY scripts/evaluate_gate.py >> $Q 2>&1

# 2. generate T2/T6 specs with the gate-chosen norm
$PY - <<'EOF' >> $Q 2>&1
import json
dec = json.load(open("results/calibration/gate_decision.json"))
norm = dec["norm"]
base = {"out": "results/raw", "dataset": "cifar100", "num_tasks": 10,
        "partitioner": "dirichlet", "n_clients": 10, "rounds_per_task": 30,
        "local_epochs": 2, "batch_size": 64, "norm": norm}
t2 = dict(base, grid={"method": ["fedprox", "ewc", "lwf", "replay", "derpp", "gdumb"],
                      "alpha": [0.1, 0.5], "order": ["seed1"], "seed": [0, 1]})
json.dump(t2, open("specs/t2_baselines.json", "w"), indent=1)
t6 = {"out": "results/raw", "dataset": "femnist", "num_tasks": 10,
      "partitioner": "writer", "alpha": 0.5, "n_clients": 10,
      "rounds_per_task": 30, "local_epochs": 2, "batch_size": 64,
      "norm": "gn",
      "grid": {"method": ["naive", "replay", "derpp"],
               "order": ["seed1", "seed2"], "seed": [0, 1, 2]}}
json.dump(t6, open("specs/t6_femnist_r30.json", "w"), indent=1)
print("specs regenerated with norm=", norm)
EOF

# 3. FEMNIST learning probe at r30 (writer partition, gn): naive 1 run
$PY -m fedcl_bench.cli sweep --spec specs/t6_femnist_probe.json --out results/raw >> $Q 2>&1
$PY - <<'EOF' >> $Q 2>&1
import json, glob
import numpy as np
best = 0
for p in glob.glob("results/raw/femnist-naive-*r30*.json"):
    r = json.load(open(p))
    diag = np.nan_to_num(np.diag(np.array(r["acc_matrix"])), nan=0)
    best = max(best, float(diag[-1]))
print(f"FEMNIST_PROBE last_task_acc={best:.3f} -> {'OK' if best >= 0.45 else 'NEEDS_MORE_BUDGET'}")
EOF

# 4. T2 baselines (fixed code for replay/derpp)
$PY -m fedcl_bench.cli sweep --spec specs/t2_baselines.json --out results/raw >> $Q 2>&1

# 5. T6 FEMNIST full rerun at r30
$PY -m fedcl_bench.cli sweep --spec specs/t6_femnist_r30.json --out results/raw >> $Q 2>&1

# 6. T8 oracle (gate-chosen norm)
$PY -m fedcl_bench.cli joint --out results/raw --config "{\"dataset\":\"cifar100\",\"num_tasks\":10,\"order\":\"seed1\",\"seed\":0,\"norm\":\"$($PY -c "import json;print(json.load(open('results/calibration/gate_decision.json'))['norm'])")\",\"joint_epochs\":20,\"batch_size\":64}" >> $Q 2>&1

echo "$(date '+%m-%d %H:%M') ALL_QUEUE_DONE" >> $Q
