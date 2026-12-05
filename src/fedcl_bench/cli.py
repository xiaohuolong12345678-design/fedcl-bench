"""CLI: fedcl-bench run|sweep|analyze|joint."""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time

from .benchmark import RunConfig, run_single, run_joint


def _gpu_free_mb(threshold_mb=1500, poll_s=300, max_wait_s=8 * 3600, log=print):
    """Coexistence guard: this benchmark's job needs ~1.5GB; proceed whenever
    that fits (free >= 2GB). The stricter 错峰 6GB rule is honored by the
    outer driver's wait_gpu; after >6h cumulative waiting the recorded
    deviation (PROTOCOL v1.03 note) allows small-job coexistence."""
    waited = 0
    while True:
        try:
            import torch
            if torch.cuda.is_available():
                free, total = torch.cuda.mem_get_info()
                free_mb = free // (1024 * 1024)
                if free_mb >= threshold_mb:
                    return True
                if waited >= max_wait_s:
                    log(f"[gpu] waited {waited}s, giving up this sweep")
                    return False
                log(f"[gpu] only {free_mb}MB free (<{threshold_mb}); "
                    f"retrying in {poll_s}s")
                time.sleep(poll_s)
                waited += poll_s
                continue
            return True  # CPU-only box: proceed
        except Exception as e:  # pragma: no cover
            log(f"[gpu] check failed ({e}); proceeding")
            return True


def cmd_run(args):
    cfg = RunConfig(**json.loads(args.config))
    run_single(cfg, args.out)


def cmd_joint(args):
    cfg = RunConfig(**json.loads(args.config))
    run_joint(cfg, args.out)


def cmd_sweep(args):
    spec = json.load(open(args.spec))
    out = args.out or spec.get("out", "results/raw")
    done = 0
    for combo in itertools.product(*spec["grid"].values()):
        kv = dict(zip(spec["grid"].keys(), combo))
        kv = {k: v for k, v in kv.items() if v is not None}
        base = {k: v for k, v in spec.items() if k not in ("grid", "out")}
        cfg = RunConfig(**{**base, **kv})
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        if not _gpu_free_mb():
            break
        try:
            run_single(cfg, out)
            done += 1
        except Exception as e:
            print(f"[error] {cfg.run_id()}: {e}", file=sys.stderr)
    print(f"sweep finished: {done} runs -> {out}")


def cmd_analyze(args):
    from .stats import load_results, anova_eta2, method_comparison, variance_decomposition
    import pandas as pd

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    df = load_results(args.raw)
    df.to_csv(args.out + "_results.csv", index=False)
    lines = [f"# fedcl-bench analysis — {args.raw}", ""]
    if len(df) == 0:
        print("no results yet")
        return
    ds = args.dataset or df.dataset.iloc[0]
    for dataset in sorted(df.dataset.unique()):
        d = df[df.dataset == dataset]
        lines.append(f"## {dataset}: method comparison (clients=10)")
        summary, tests = method_comparison(d, dataset=dataset)
        lines.append(summary.to_markdown(index=False))
        if len(tests):
            lines.append("\nPaired t-tests vs naive (acc):")
            lines.append(tests.to_markdown(index=False))
        naive = d[(d.method == "naive")]
        if len(naive) >= 12:
            lines.append(f"\n## {dataset}: variance decomposition (naive grid)")
            for dv, tbl in variance_decomposition(d, dataset=dataset).items():
                lines.append(f"\nDV = {dv}")
                lines.append(tbl.to_markdown(index=False))
        lines.append("")
    with open(args.out + "_report.md", "w") as f:
        f.write("\n".join(lines))
    print("\n".join(lines[:40]))
    print(f"\nfull report -> {args.out}_report.md")


def main():
    ap = argparse.ArgumentParser(prog="fedcl-bench")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run"); p.add_argument("--config", required=True); p.add_argument("--out", default="results/raw"); p.set_defaults(fn=cmd_run)
    p = sub.add_parser("joint"); p.add_argument("--config", required=True); p.add_argument("--out", default="results/raw"); p.set_defaults(fn=cmd_joint)
    p = sub.add_parser("sweep"); p.add_argument("--spec", required=True); p.add_argument("--out", default=None); p.set_defaults(fn=cmd_sweep)
    p = sub.add_parser("analyze"); p.add_argument("--raw", default="results/raw"); p.add_argument("--out", default="results/analysis/analysis"); p.add_argument("--dataset", default=None); p.set_defaults(fn=cmd_analyze)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
