"""CPU worker: process T1 configs in REVERSE order (GPU sweep runs forward,
so the two workers meet in the middle without duplicating runs)."""
import itertools
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))
os.environ["CUDA_VISIBLE_DEVICES"] = ""  # force CPU
os.environ.setdefault("FEDCLBENCH_DATA", "data")
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")

import torch  # noqa: E402
torch.set_num_threads(8)

from fedcl_bench.benchmark import RunConfig, run_single  # noqa: E402

spec = json.load(open("specs/t1_core.json"))
base = {k: v for k, v in spec.items() if k not in ("grid", "out")}
out = spec.get("out", "results/raw")
keys = list(spec["grid"].keys())
combos = list(itertools.product(*spec["grid"].values()))[::-1]  # reversed

done = skipped = 0
for combo in combos:
    kv = dict(zip(keys, combo))
    cfg = RunConfig(**{**base, **kv})
    path = os.path.join(out, cfg.run_id() + ".json")
    if os.path.exists(path):
        skipped += 1
        continue
    t0 = time.time()
    try:
        r = run_single(cfg, out, log=lambda m: print(m, flush=True))
        done += 1
        print(f"[cpu-worker] done {cfg.run_id()} wall={time.time()-t0:.0f}s "
              f"acc={r['final_avg_acc']:.3f}", flush=True)
    except Exception as e:
        print(f"[cpu-worker] error {cfg.run_id()}: {e}", flush=True)
print(f"[cpu-worker] finished: {done} run, {skipped} skipped", flush=True)
