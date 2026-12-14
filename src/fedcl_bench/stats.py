"""Statistical analysis of benchmark results (preregistered, PROTOCOL v1.02).

Primary inference: three-way ANOVA partial eta^2 + bootstrap paired-difference
CIs (resampling seeds), BH correction across the preregistered hypothesis
family, H3 sign-consistency binomial tests, MDE report, logit-transform
robustness check near the floor.
"""

from __future__ import annotations

import glob
import json
import os

import numpy as np
import pandas as pd
from scipy import stats


# ---------------------------------------------------------------- loading ---
def load_results(raw_dir):
    rows = []
    for p in sorted(glob.glob(os.path.join(raw_dir, "*.json"))):
        with open(p) as stream:
            r = json.load(stream)
        c = r["config"]
        rows.append({
            "run_id": r["run_id"],
            "dataset": c["dataset"], "method": c["method"],
            "partitioner": c["partitioner"], "alpha": str(c["alpha"]),
            "n_clients": c["n_clients"], "order": c["order"], "seed": c["seed"],
            "rounds": c["rounds_per_task"], "norm": c.get("norm", "bn"),
            "final_acc": r["final_avg_acc"],
            "forgetting": r["forgetting"],
            "bwt": r["backward_transfer"],
            "avg_inc": r["avg_incremental_acc"],
            "client_weighted_acc": r.get("client_weighted_acc"),
            "forward_transfer": r.get("forward_transfer"),
            "comm_gb": (r.get("comm_bytes_total") or 0) / 1e9,
            "wall_min": (r.get("wall_time_s") or 0) / 60,
            "oracle": "oracle" in r.get("note", ""),
        })
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ ANOVA ---
def anova_eta2(df, dv="final_acc", factors=("alpha", "order", "n_clients")):
    """ANOVA with partial eta-squared; constant-level factors are dropped
    (their interactions are not estimable) and reported to the caller."""
    import statsmodels.api as sm

    d = df.copy()
    used = [f for f in factors if d[f].astype(str).nunique() > 1]
    dropped = [f for f in factors if f not in used]
    if dropped:
        print(f"[anova] constant factors dropped (not estimable): {dropped}")
    if not used:
        return pd.DataFrame(), None
    for f in used:
        d[f] = d[f].astype(str)
    formula = f"{dv} ~ " + " * ".join(f"C({f})" for f in used)
    model = smf_ols(formula, d)
    table = sm.stats.anova_lm(model, typ=2)
    ss_res = table["sum_sq"].get("Residual", np.nan)
    out = []
    for name, row in table.iterrows():
        if name == "Residual":
            continue
        ss = row["sum_sq"]
        out.append({"term": name, "sum_sq": ss, "df": row["df"],
                    "F": row["F"], "p": row["PR(>F)"],
                    "partial_eta2": ss / (ss + ss_res) if ss_res > 0 else np.nan})
    return pd.DataFrame(out), model


def smf_ols(formula, data):
    import statsmodels.formula.api as smf
    return smf.ols(formula, data=data).fit()


def bootstrap_eta2_ci(df, dv="final_acc", factors=("alpha", "order", "n_clients"),
                      n_boot=2000, seed=0, level=0.95):
    """Bootstrap CI for each partial eta^2 by resampling seed values."""
    rng = np.random.RandomState(seed)
    seeds = sorted(df.seed.unique())
    if len(seeds) < 2:
        return pd.DataFrame()
    boots = {k: [] for k in
             [t for t in factors] + [f"{a}:{b}" for a in factors for b in factors if a != b]}
    boots = {"main": {f: [] for f in factors}, "inter2": set(), }
    # simpler: collect full tables
    tables = []
    for _ in range(n_boot):
        pick = rng.choice(seeds, size=len(seeds), replace=True)
        parts = [df[df.seed == s] for s in pick]
        d = pd.concat(parts)
        try:
            tbl, _ = anova_eta2(d, dv=dv, factors=factors)
        except Exception:
            continue
        tbl = tbl.set_index("term")["partial_eta2"]
        tables.append(tbl)
    if not tables:
        return pd.DataFrame()
    all_t = pd.concat(tables, axis=1)
    lo = (1 - level) / 2 * 100
    out = pd.DataFrame({
        "eta2_mean": all_t.mean(axis=1),
        "eta2_lo": np.nanpercentile(all_t, lo, axis=1),
        "eta2_hi": np.nanpercentile(all_t, 100 - lo, axis=1),
    })
    return out


def bootstrap_paired_gap(df, m1, m2, dv="final_acc", n_boot=5000, seed=0):
    """Paired bootstrap CI for mean(m1 - m2) over shared (alpha, order, seed)."""
    a = (df[df.method == m1].groupby(["alpha", "order", "seed"])[dv].mean()).sort_index()
    b = (df[df.method == m2].groupby(["alpha", "order", "seed"])[dv].mean()).sort_index()
    common = a.index.intersection(b.index)
    if len(common) < 3:
        return None
    d = (a.loc[common] - b.loc[common]).values
    rng = np.random.RandomState(seed)
    boots = [np.mean(rng.choice(d, size=len(d), replace=True)) for _ in range(n_boot)]
    t, p = stats.ttest_rel(a.loc[common], b.loc[common])
    return {"mean_gap": float(d.mean()),
            "ci_lo": float(np.percentile(boots, 2.5)),
            "ci_hi": float(np.percentile(boots, 97.5)),
            "t": float(t), "p": float(p), "n_pairs": int(len(common))}


def sign_consistency(df, dv="forgetting"):
    """H3: per-method protocol-gap sign consistency across seeds (binomial)."""
    out = []
    for m in df.method.unique():
        d = df[df.method == m]
        for axis, col in (("alpha", "alpha"), ("order", "order")):
            gaps = []
            keys = [k for k in d[col].unique()]
            if len(keys) < 2:
                continue
            k0, k1 = keys[0], keys[-1]
            for s in d.seed.unique():
                ds = d[(d.seed == s) & (d["order"] == "seed1")] if col == "alpha" else d[d.seed == s]
                a = ds[ds[col] == k0][dv].mean()
                b = ds[ds[col] == k1][dv].mean()
                if not (np.isnan(a) or np.isnan(b)):
                    gaps.append(np.sign(b - a))
            n_pos = int(sum(1 for g in gaps if g > 0))
            n = len(gaps)
            if n >= 2:
                p = stats.binomtest(n_pos, n, 0.5).pvalue
                out.append({"method": m, "axis": axis, "n_consistent": n_pos,
                            "n": n, "binom_p": float(p)})
    return pd.DataFrame(out)


def benjamini_hochberg(pvals):
    p = np.asarray(pvals, float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order] * n / (np.arange(n) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(ranked, 1)
    return out


def mde(df, dv="final_acc", power=0.8, alpha=0.05):
    """Observed-based minimal detectable effect for paired seed comparisons."""
    d = df[~df.oracle]
    if d.seed.nunique() < 2:
        return None
    # pooled within-cell std across seeds
    cell = d.groupby(["alpha", "order"])[dv]
    within = cell.std().dropna()
    if len(within) == 0 or within.mean() == 0:
        return None
    s = float(within.mean())
    n = d.seed.nunique()
    z_a = stats.norm.ppf(1 - alpha / 2)
    z_b = stats.norm.ppf(power)
    return {"sigma_within": s, "n_seeds": n, "mde": float((z_a + z_b) * s / np.sqrt(n))}


def logit_transform(p, eps=1e-3):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def variance_decomposition(df, dataset="cifar100", method="naive"):
    d = df[(df.dataset == dataset) & (df.method == method) & (~df.oracle)]
    tables = {}
    for dv in ["final_acc", "forgetting"]:
        tbl, _ = anova_eta2(d, dv=dv)
        tables[dv] = tbl
    return tables


def method_comparison(df, dataset="cifar100", n_clients=10, partitioner="dirichlet"):
    d = df[(df.dataset == dataset) & (df.n_clients == n_clients) &
           (df.partitioner == partitioner) & (~df.oracle)]
    cells = (d.groupby(["method", "alpha", "order", "seed"])
              .agg(final_acc=("final_acc", "mean"), forgetting=("forgetting", "mean"))
              .reset_index())
    summary = (cells.groupby(["method", "alpha"])
               .agg(acc_mean=("final_acc", "mean"), acc_std=("final_acc", "std"),
                    forget_mean=("forgetting", "mean"), forget_std=("forgetting", "std"),
                    n=("final_acc", "size"))
               .reset_index())
    tests = []
    for alpha in sorted(cells.alpha.unique()):
        base = cells[(cells.method == "naive") & (cells.alpha == alpha)] \
            .set_index(["order", "seed"]).sort_index()
        for m in cells.method.unique():
            if m == "naive":
                continue
            other = cells[(cells.method == m) & (cells.alpha == alpha)] \
                .set_index(["order", "seed"]).sort_index()
            common = base.index.intersection(other.index)
            if len(common) < 3:
                continue
            a, b = base.loc[common, "final_acc"], other.loc[common, "final_acc"]
            t, p = stats.ttest_rel(b, a)
            tests.append({"alpha": alpha, "method": m, "delta_acc": float((b - a).mean()),
                          "t": float(t), "p": float(p), "n_pairs": int(len(common))})
    if tests:
        tdf = pd.DataFrame(tests)
        tdf["p_bh"] = benjamini_hochberg(tdf.p.values)
        return summary, tdf
    return summary, pd.DataFrame()
