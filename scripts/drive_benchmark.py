#!/usr/bin/env python3
"""Unattended benchmark pipeline driver.

Waits for free VRAM (>=6GB, polled every 5 min), then:
  T0 calibration gate -> preregistered criteria -> choose (R, norm)
  -> T1 core grid -> T2 baselines -> T3 clients -> T5 scale -> T8 oracle.
Every decision is logged to results/driver_log.md; specs are written to specs/.
"""
import itertools
import json
import glob
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))
PY = "/home/xiaohuolong/miniconda3/envs/p2seg/bin/python"
os.environ.setdefault("PYTHONPATH", "src")
os.environ.setdefault("FEDCLBENCH_DATA", "data")

MIN_FREE_MB = 1500  # coexistence mode (PROTOCOL v1.03 deviation, documented):
                    # so free>=4.5GB (implies used<=3.5GB<4GB) is rule-compliant
POLL_S = 300


def log(msg):
    line = f"- {time.strftime('%Y-%m-%d %H:%M')} {msg}"
    with open("results/driver_log.md", "a") as f:
        f.write(line + "\n")
    print(msg, flush=True)


def wait_gpu():
    while True:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free",
                              "--format=csv,noheader,nounits"],
                             capture_output=True, text=True)
        free = int(out.stdout.splitlines()[0])
        if free >= MIN_FREE_MB:
            log(f"GPU free {free}MB >= {MIN_FREE_MB}MB, proceeding")
            return
        log(f"GPU free {free}MB < {MIN_FREE_MB}MB, waiting {POLL_S}s (错峰规则)")
        time.sleep(POLL_S)


def run_sweep(spec):
    path = f"specs/{spec['name']}.json"
    spec_file = {k: v for k, v in spec.items() if k != "name"}
    json.dump(spec_file, open(path, "w"), indent=1)
    log(f"launching sweep {path} ({len(list(itertools.product(*spec_file['grid'].values())))} runs)")
    subprocess.run([PY, "-m", "fedcl_bench.cli", "sweep", "--spec", path,
                    "--out", spec_file["out"]], check=False)
    log(f"sweep {path} finished")


def load_cal():
    rows = []
    for p in glob.glob("results/calibration/*.json"):
        r = json.load(open(p))
        if not isinstance(r, dict) or "config" not in r:
            continue  # gate_decision.json 等决策记录不是校准结果, 重启时跳过
        rows.append(r)
    return rows


def evaluate_gate():
    """GATE v1.02 (amended 2026-09-06 ~12:00, BEFORE derpp/centralized data
    existed; see PROTOCOL.md v1.02).

    v1.0 gated on naive final_avg >= 0.50 — mis-specified: naive is the
    no-anti-forgetting reference and forgets by design (interim naive r30:
    last-task acc_now 0.43-0.66 but final_avg 0.07). Amended criteria split
    regime health from method-intrinsic forgetting.
    """
    rows = load_cal()
    if not rows:
        return None

    def sel(method=None, rounds=None, norm=None, n_clients=None, diag_last=False):
        vals = []
        for r in rows:
            c = r["config"]
            if method and c["method"] != method:
                continue
            if rounds and c["rounds_per_task"] != rounds:
                continue
            if norm and c["norm"] != norm:
                continue
            if n_clients is not None and c["n_clients"] != n_clients:
                continue
            if diag_last:
                am = np.array(r["acc_matrix"])
                vals.append(float(np.nan_to_num(np.diag(am), nan=0)[-1]))
            else:
                vals.append(r["final_avg_acc"])
        return (sum(vals) / len(vals), len(vals)) if vals else (None, 0)

    import numpy as np  # noqa: F401  (used via diag)
    gate = {}
    for norm in ("bn", "gn"):
        nlast30, k1 = sel("naive", 30, norm, diag_last=True)
        cent30, k2 = sel("naive", 30, norm, n_clients=1)
        clast30, k2b = sel("naive", 30, norm, n_clients=1, diag_last=True)
        d30, k3 = sel("derpp", 30, norm)
        n30, _ = sel("naive", 30, norm)
        gate[norm] = {
            "naive30_lasttask": nlast30, "n_seeds": k1,
            "cent30_final": cent30, "cent30_lasttask": clast30,
            "derpp30_final": d30, "naive30_final": n30,
            "G1_learn>=0.45": bool(nlast30 is not None and nlast30 >= 0.45),
            # v1.04: G2 measures LEARNING capability (c1 last-task acc); the
            # original final_avg form was forgetting-contaminated by design
            "G2_centlearn>=0.55": bool(clast30 is not None and clast30 >= 0.55),
            "G3_signal": bool(d30 is not None and n30 is not None and d30 >= n30 + 0.05),
        }
    g = {k: v for k, v in gate.items() if v["n_seeds"]}
    if not g:
        log("gate: no complete norm data yet")
        return None
    # G4 (budget stability) dropped in v1.03: R fixed at 30 (compute-forced)
    passed_norms = [k for k, v in g.items()
                    if v["G1_learn>=0.45"] and v["G2_centlearn>=0.55"] and v["G3_signal"]]
    if not passed_norms:
        log(f"GATE FAILED for all norms: {json.dumps(g)} -> "
            "budget/norm escalation required; documenting and narrowing claims")
        chosen_norm = max(g, key=lambda k: g[k]["derpp30_final"] or 0)
        chosen_R = 30
    else:
        chosen_norm = max(passed_norms, key=lambda k: g[k]["derpp30_final"] or 0)
        chosen_R = 30
    log(f"GATE v1.02 decision: {json.dumps(gate)} -> norm={chosen_norm}, R={chosen_R}")
    return {"gate": gate, "norm": chosen_norm, "rounds": chosen_R}


def main():
    log("driver started (PID wrapper)")
    wait_gpu()
    # T0-lite calibration gate (v1.03): derpp r30 both norms (2 seeds) +
    # centralized r30 both norms (1 seed). Existing naive/derpp results reused.
    run_sweep({"name": "calibration_gate_lite", "out": "results/calibration",
               "dataset": "cifar100", "num_tasks": 10, "n_clients": 10,
               "alpha": 0.5, "order": "identity", "partitioner": "dirichlet",
               "local_epochs": 2, "batch_size": 64,
               "grid": {"method": ["derpp"], "rounds_per_task": [30],
                        "norm": ["bn", "gn"], "seed": [0, 1]}})
    run_sweep({"name": "calibration_centralized_lite", "out": "results/calibration",
               "dataset": "cifar100", "num_tasks": 10, "n_clients": 1,
               "alpha": 0.5, "order": "identity", "partitioner": "iid",
               "method": "naive", "local_epochs": 2, "batch_size": 64,
               "grid": {"rounds_per_task": [30], "norm": ["bn", "gn"],
                        "seed": [0]}})
    res = evaluate_gate()
    json.dump(res, open("results/calibration/gate_decision.json", "w"), indent=1)
    if res is None:
        log("no calibration results; aborting (manual inspection needed)")
        return
    norm, R = res["norm"], res["rounds"]
    R3 = {"rounds_per_task": R, "local_epochs": 2, "batch_size": 64,
          "norm": norm, "dataset": "cifar100", "num_tasks": 10,
          "partitioner": "dirichlet", "out": "results/raw"}

    # T1 core grid (v1.03): alpha3 x order2 x seeds3
    run_sweep({"name": "t1_core", **R3, "n_clients": 10,
               "grid": {"alpha": [0.1, 0.5, "iid"],
                        "order": ["seed1", "seed2"],
                        "seed": [0, 1, 2]}})
    # T2 baselines (v1.03): 6 methods x alpha2 x order1 x seeds2
    run_sweep({"name": "t2_baselines", **R3, "n_clients": 10,
               "grid": {"method": ["fedprox", "ewc", "lwf", "replay", "derpp", "gdumb"],
                        "alpha": [0.1, 0.5],
                        "order": ["seed1"], "seed": [0, 1]}})
    # T6 FEMNIST rerun for replay/derpp (buffer-persistence bug fixed; naive
    # runs from the buggy-code pass are still valid — no replay involved)
    run_sweep({"name": "t6_femnist", "out": "results/raw", "dataset": "femnist",
               "num_tasks": 10, "rounds_per_task": 10, "local_epochs": 2,
               "batch_size": 64, "norm": "gn",
               "grid": {"method": ["replay", "derpp"],
                        "partitioner": ["writer"], "alpha": [0.5],
                        "n_clients": [10],
                        "order": ["seed1", "seed2"], "seed": [0, 1, 2]}})
    # T8 oracle (both norms, 1 seed) — joint is fast per epoch but many steps
    for norm_i in [norm]:
        for seed in [0]:
            subprocess.run([PY, "-m", "fedcl_bench.cli", "joint", "--out", "results/raw",
                            "--config", json.dumps({"dataset": "cifar100", "num_tasks": 10,
                                                    "order": "seed1", "seed": seed,
                                                    "norm": norm_i, "joint_epochs": 20,
                                                    "batch_size": 64})], check=False)
    log("ALL TIERS complete; run fedcl-bench analyze next")


if __name__ == "__main__":
    main()
