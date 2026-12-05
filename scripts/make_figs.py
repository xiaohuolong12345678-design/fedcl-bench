"""Generate paper figures/tables from results JSONs (run after sweeps)."""
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from fedcl_bench.stats import (anova_eta2, load_results, method_comparison,  # noqa
                               bootstrap_eta2_ci, sign_consistency, mde)

OUT = os.path.join(ROOT, "paper", "figs")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 11, "figure.dpi": 150})


def fig_variance(df, dataset="cifar100", method="naive"):
    """Partial eta^2 of protocol axes on final acc and forgetting."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    for ax, dv, title in zip(axes, ["final_acc", "forgetting"],
                             ["Final accuracy", "Forgetting"]):
        d = df[(df.dataset == dataset) & (df.method == method) & (~df.oracle)]
        try:
            tbl, _ = anova_eta2(d, dv=dv)
        except Exception:
            continue
        tbl = tbl[~tbl.term.str.contains("Residual")]
        labels = [t.replace("C(", "").replace(")", "").replace(":n_clients", "×clients")
                  .replace("alpha", "α").replace("order", "order").replace(":", "×")
                  for t in tbl.term]
        ax.barh(labels, tbl.partial_eta2, color="#4878CF")
        ax.set_title(f"{title} ({dataset}, {method})")
        ax.set_xlabel("partial η²")
        ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f"variance_{dataset}_{method}.pdf"))
    plt.close(fig)


def fig_acc_matrix_curves(df, dataset="cifar100", n_clients=10, alpha="0.1",
                          order="seed1"):
    """Final accuracy per task for each method at fixed protocol cell."""
    d = df[(df.dataset == dataset) & (df.n_clients == n_clients) &
           (df.alpha.astype(str) == str(alpha)) & (df.order == order) & (~df.oracle)]
    files = {}
    raw = os.path.join(ROOT, "results", "raw")
    for r in d.itertuples():
        pat = os.path.join(raw, f"{r.run_id}.json")
        if os.path.exists(pat):
            files[r.method] = json.load(open(pat))["acc_matrix"]
    if not files:
        return
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    for m, am in sorted(files.items()):
        T = len(am)
        finals = [am[t][t] for t in range(T)]
        finals_after = [am[T - 1][j] for j in range(T)]
        ax.plot(range(1, T + 1), finals, "--o", ms=3, label=f"{m} (just-learned)")
        ax.plot(range(1, T + 1), finals_after, "-s", ms=3, label=f"{m} (final)")
    ax.set_xlabel("task id")
    ax.set_ylabel("accuracy")
    ax.set_title(f"{dataset}, {n_clients} clients, α={alpha}, order={order}")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f"curves_{dataset}_{alpha}_{order}.pdf"))
    plt.close(fig)


def table_method_summary(df, dataset="cifar100"):
    summary, tests = method_comparison(df, dataset=dataset)
    summary.to_csv(os.path.join(OUT, f"method_summary_{dataset}.csv"), index=False)
    if len(tests):
        tests.to_csv(os.path.join(OUT, f"paired_tests_{dataset}.csv"), index=False)
    return summary, tests


def main():
    df = load_results(os.path.join(ROOT, "results", "raw"))
    if len(df) == 0:
        print("no results yet")
        return
    df.to_csv(os.path.join(OUT, "all_results.csv"), index=False)
    for method in ["naive", "derpp"]:
        try:
            fig_variance(df, method=method)
        except Exception as e:
            print("variance fig failed:", e)
    for alpha in ["0.1", "0.5"]:
        try:
            fig_acc_matrix_curves(df, alpha=alpha)
        except Exception as e:
            print("curves fig failed:", e)
    summary, tests = table_method_summary(df)
    print(summary)
    print(tests)


if __name__ == "__main__":
    main()
