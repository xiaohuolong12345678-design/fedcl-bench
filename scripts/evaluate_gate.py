"""Re-evaluate the calibration gate from existing results (driver import)."""
import importlib.util
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
spec = importlib.util.spec_from_file_location(
    "drive_benchmark", os.path.join(ROOT, "scripts", "drive_benchmark.py"))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
res = mod.evaluate_gate()
if res is None:
    print("GATE_INCOMPLETE")
    sys.exit(1)
json.dump(res, open("results/calibration/gate_decision.json", "w"), indent=1)
print("GATE_REDECIDED norm=%s R=%s" % (res["norm"], res["rounds"]))
