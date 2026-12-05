"""Generic parallel sweep worker: processes a spec's configs in REVERSE order,
skipping runs whose result files already exist (GPU sweep walks forward)."""
import argparse
import itertools
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))
os.environ.setdefault("FEDCLBENCH_DATA", "data")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
if os.environ.get("WORKER_FORCE_CPU") == "1":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.setdefault("OMP_NUM_THREADS", "6")
    os.environ.setdefault("MKL_NUM_THREADS", "6")

import torch  # noqa: E402

from fedcl_bench.benchmark import RunConfig, run_single  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--spec", required=True)
ap.add_argument("--device", default="gpu", choices=["gpu", "cpu"])
args = ap.parse_args()

if args.device == "cpu":
    torch.set_num_threads(6)

spec = json.load(open(args.spec))
base = {k: v for k, v in spec.items() if k not in ("grid", "out")}
out = spec.get("out", "results/raw")
keys = list(spec["grid"].keys())
combos = list(itertools.product(*spec["grid"].values()))[::-1]  # reverse

for combo in combos:
    kv = dict(zip(keys, combo))
    cfg = RunConfig(**{**base, **kv})
    path = os.path.join(out, cfg.run_id() + ".json")
    if os.path.exists(path):
        continue
    t0 = time.time()
    try:
        r = run_single(cfg, out, log=lambda m: print(m, flush=True))
        print(f"[pw-{args.device}] {cfg.run_id()} wall={time.time()-t0:.0f}s "
              f"acc={r['final_avg_acc']:.3f}", flush=True)
    except Exception as e:
        print(f"[pw-{args.device}] error {cfg.run_id()}: {e}", flush=True)
print(f"[pw-{args.device}] exhausted spec {args.spec}", flush=True)
