#!/usr/bin/env python3
"""B-line extension analysis: 3-way ANOVA (alpha x order x n_clients),
method comparison across client counts, ImageNet-R table, budget R30-vs-R60.
Outputs: results/analysis/extension_report.md + extension_results.json"""
import json, glob, sys, os
from collections import defaultdict
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm

sys.path.insert(0, 'src')

rows = []
for f in glob.glob('results/raw/*.json'):
    try:
        d = json.load(open(f))
    except Exception:
        continue
    cfg = d['config']
    if cfg.get('rounds_per_task') not in (30, 60):
        continue
    rows.append(dict(
        dataset=cfg['dataset'], method=cfg['method'],
        alpha=str(cfg['alpha']), order=cfg['order'],
        n_clients=cfg['n_clients'], seed=cfg['seed'],
        rounds=cfg['rounds_per_task'],
        final_acc=d.get('final_avg_acc'), forgetting=d.get('forgetting'),
        bwt=d.get('backward_transfer'),
    ))
df = pd.DataFrame(rows)
out = {}
lines = ['# fedcl-bench extension analysis (B-line)', '']

# ---- 1) 3-way ANOVA on naive grid, seeds 0-1 (balanced) ----
g = df[(df.method == 'naive') & (df.dataset == 'cifar100') & (df.rounds == 30)
       & (df.seed.isin([0, 1])) & (df.n_clients.isin([5, 10, 20, 50]))
       & (df.order.isin(['seed1', 'seed2']))]
g = g.copy()
g['alpha_c'] = pd.Categorical(g.alpha, categories=['0.1', '0.5', 'iid'])
g['order_c'] = pd.Categorical(g.order)
g['nc_c'] = pd.Categorical(g.n_clients)
lines.append(f'## 3-way ANOVA (naive, n_clients x alpha x order; N={len(g)})')
lines.append(f'cell counts: {g.groupby(["n_clients","alpha","order"]).size().unique().tolist()} runs/cell')
for dv in ['forgetting', 'final_acc']:
    m = smf.ols(f'{dv} ~ C(alpha_c) * C(order_c) * C(nc_c)', data=g).fit()
    tbl = anova_lm(m, typ=2)
    tbl['partial_eta2'] = tbl['sum_sq'] / (tbl['sum_sq'] + tbl['residual_ss'] if 'residual_ss' in tbl else tbl.sum_sq.sum() - tbl.sum_sq.sum() + 0)
    # correct partial eta2: SS_effect / (SS_effect + SS_residual)
    ss_res = tbl.loc['Residual', 'sum_sq']
    tbl['partial_eta2'] = tbl['sum_sq'] / (tbl['sum_sq'] + ss_res)
    out[f'anova3_{dv}'] = {k: dict(sum_sq=float(v['sum_sq']), df=float(v['df']),
                                   F=float(v['F']), p=float(v['PR(>F)']),
                                   partial_eta2=float(v['partial_eta2']))
                           for k, v in tbl.iterrows() if k != 'Residual'}
    lines.append(f'\n### DV = {dv}')
    lines.append(tbl.to_markdown(floatfmt='.4f'))
    # interaction sanity: also fit without 3-way interaction
lines.append('')

# ---- 2) method x n_clients medians (forgetting, final_acc) ----
mc = df[(df.dataset == 'cifar100') & (df.rounds == 30)
        & (df.method.isin(['naive', 'replay', 'derpp']))
        & (df.n_clients.isin([5, 10, 20, 50]))]
med = mc.groupby(['method', 'n_clients'])[['final_acc', 'forgetting']].median().round(3)
out['method_x_clients_median'] = json.loads(med.reset_index().to_json(orient='records'))
lines.append('## Method x n_clients (median, runs at all alpha/order/seed)')
lines.append(med.to_markdown())
lines.append('')

# ---- 3) ImageNet-R table ----
inr = df[df.dataset == 'imagenet_r'].groupby('method')[['final_acc', 'forgetting']].agg(['median', 'count']).round(3)
out['imagenet_r'] = json.loads(inr.reset_index().to_json(orient='records'))
lines.append('## ImageNet-R (median over 8 runs/method)')
lines.append(inr.to_markdown())
lines.append('')

# ---- 4) Budget R30 vs R60 (n=10, alpha in {0.1,iid}, order=seed1) ----
b = df[(df.dataset == 'cifar100') & (df.n_clients == 10)
       & (df.order == 'seed1') & (df.alpha.isin(['0.1', 'iid']))
       & (df.method.isin(['naive', 'replay', 'derpp']))]
piv = b.pivot_table(index=['method', 'alpha'], columns='rounds',
                    values=['final_acc', 'forgetting'], aggfunc='median').round(3)
out['budget_r30_vs_r60'] = json.loads(piv.reset_index().to_json(orient='records'))
lines.append('## Budget R30 vs R60 (n=10, order=seed1, median)')
lines.append(piv.to_markdown())
lines.append('')

os.makedirs('results/analysis', exist_ok=True)
open('results/analysis/extension_report.md', 'w').write('\n'.join(lines))
json.dump(out, open('results/analysis/extension_results.json', 'w'), indent=1)
print('\n'.join(lines[:14]))
print('...\nfull -> results/analysis/extension_report.md')
