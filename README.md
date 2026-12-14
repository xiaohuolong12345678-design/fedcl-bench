# fedcl-bench

`fedcl-bench` is a Python toolkit for configuring and analysing federated
class-incremental learning experiments. It records the protocol and the task
accuracy matrix for each run so comparisons can be scoped to explicit settings.

> **Correction to the historical results.** The 10-client Split-CIFAR100 cohort
> mixes BatchNorm and GroupNorm, whereas the 5-, 20-, and 50-client cohorts in the
> historical three-way analysis use BatchNorm. Its pooled effect sizes do not
> isolate a client-count effect. The historical FedProx and EWC options compute
> penalty values from detached tensors, so the penalties do not affect parameter
> gradients. The stored-logit replay option (`derpp`) can produce a non-finite
> loss when it compares masked logits with finite stored targets before all
> classes are seen. Do not use those historical runs as validated method
> comparisons. The historical calibration also used official CIFAR-100 test
> scores to select normalization. The archived `forward_transfer` field uses
> different candidate classes for the random and pre-training scores. Neither
> the old selection results nor that field should be treated as independent
> performance evidence. The original files in `results/` remain for provenance.

## Install

```bash
python -m pip install '.[torch]' tabulate  # from the repository root
```

Requires Python ≥ 3.9. Training runs use one GPU (≤ 4.5 GB VRAM) or CPU.

## Quick start

```bash
# single run: FedAvg+finetune (naive) on Split-CIFAR100, 10 clients, Dirichlet 0.1
fedcl-bench run --config '{
  "dataset": "cifar100", "order": "seed1", "partitioner": "dirichlet",
  "alpha": 0.1, "n_clients": 10, "seed": 0, "method": "naive"}' --out new_runs/raw

# inspect the historical archive without overwriting it or training models
fedcl-bench analyze --raw results/raw --out new_runs/archive_summary
```

Datasets: CIFAR-100 downloads automatically via torchvision; ImageNet-R
(50-class deterministic subset, 64×64) is read from `data/imagenet-r`;
FEMNIST is built from `data/femnist.npz` (see `scripts/build_femnist.py`).

## Protocol space

| Axis | Values |
|---|---|
| Datasets | `cifar100` (10×10 tasks), `imagenet_r` (50-class subset), `femnist` (62-class chars) |
| Class orders | `identity`, `seed1`, `seed2` (3 fixed schemes) |
| Partitioners (8) | `iid`, `dirichlet(α)`, `pathological`, `quantity`, `shard`, `balanced_dirichlet`, `overlap`, `dominant` |
| Clients | any (study grid: 5 / 10 / 20 / 50) |
| Seeds | 2–3 (partition + training stochasticity) |
| Budget | `rounds_per_task` configurable (study: 30, plus 60-round robustness check) |

## Methods (9)

Options include `naive` (sequential FedAvg), `replay` (per-client class-quota
exemplars), `lwf`, `derpp` (a stored-logit adaptation), `gdumb`
(server-exemplar retraining), `fecam` (a shared-covariance prototype reference),
and `joint` (pooled-data reference). These are implementations in this toolkit,
not verified reproductions of the original methods. `fedprox` and `ewc` remain
accessible in this snapshot but are affected by the gradient issue above.

## Metrics

The federated runner exports a task accuracy matrix, derived metrics, timing,
and an estimated parameter-upload volume. The legacy field
`client_weighted_acc` is weighted by training-task sizes, not by individual
client evaluation results.

## Historical archive

`results/raw/`, `results/calibration/`, and `results/analysis/` preserve the
original outputs. `fedcl-bench analyze` is an exploratory summary: it does not
stratify its variance decomposition by `norm` or exclude the affected methods.
Do not use its pooled results for comparisons without checking the selected
settings and the corrections above.

The run JSON contains the recorded configuration and metrics, not an exact
sample-level evaluation manifest or a model checkpoint. Historical sweep
specifications are retained in `specs/` for reference. They do not establish
that a current run will reproduce the archived outputs.

## License

MIT

## Frozen-split workflow check (`pilot/`)

From the root of this checkout, run the read-only check with Python 3.9+
(standard library only, no GPU, dataset, or package installation):

```bash
python -I pilot/check_records.py
```

The checker verifies the frozen manifest and source digests, split disjointness
by ID and pixel digest, and coverage of each training task by the client plan.
It checks ordered evaluation IDs and batch sizes in `pilot/records/`, rebuilds
the validation matrices and four pairs of metrics from batch counts, and
compares them with `pilot/verified.json`. Each run covers 3,000 validation
reads across five stages and 2,000 test reads at the end. These short runs
check traceability, not relative method performance.

The logs link validation and test start by checkpoint digest. They do not
contain predictions or prove that a model produced the logged counts. Model
weights and CIFAR-100 images are not distributed. With the original weights,
add `--checkpoints PATH`, where `PATH/<run_id>/last.pth` holds each file.

`run_split_pilot.py` and `launch_split_pilot.sh` are the original experiment
sources, not the public record checker. The latter is specific to the original
cluster. To reconstruct the deployment, copy `pilot/run_split_pilot.py` to
`scripts/run_split_pilot.py` in a new directory and copy **only** the five
`src/fedcl_bench/` files listed in `pilot/manifest.json` into the same relative
paths there. Set `PYTHONPATH` to that new directory's `src` and place a copy
of `manifest.json` in an otherwise empty `evidence/` directory. Use the
versions in `manifest.json` and the official `cifar-100-python/{train,test}`
files under `DATA`. Run from the new directory on an allocated CUDA device:

```bash
python scripts/run_split_pilot.py train --data DATA --out evidence
python scripts/run_split_pilot.py test --data DATA --out evidence
python scripts/run_split_pilot.py verify --data DATA --out evidence
```

The original `verify` stage needs the resulting checkpoint files and writes a
new `verified.json`. Do not point it at `pilot/`. A new training run may give
different numerical results. The package version is `0.1.0`; `v0.2` in the
historical commit message is not a package version.
