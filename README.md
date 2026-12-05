# fedcl-bench

**A unified, pip-installable benchmark and toolkit for Federated Class-Incremental
Learning (FedCL) — and a protocol-driven measurement study built on it.**

FedCL research suffers from protocol fragmentation: every paper assembles its own
(client count × class order × data partition × budget) protocol, so reported results
are not comparable. `fedcl-bench` factorises these axes into an explicit
configuration space, adds a standard forgetting/transfer metric suite with per-run
provenance manifests, and ships a three-way variance-decomposition analysis — so the
*relative contribution of each protocol axis to catastrophic forgetting* can be
measured under identical training conditions.

## Headline findings (v0.2, full 223-run study)

Across a three-way design on Split-CIFAR100 — client count (5/10/20/50) ×
partition regime (Dirichlet α∈{0.1,0.5}, IID) × two random class orders, two to
three seeds per cell:

- **Partition regime dominates forgetting** (partial η² = 0.970, p < 1e-4).
- **Client count is a second major factor** (η² = 0.906, p < 1e-4); the two
  leading axes interact (η² = 0.667). Class order is negligible across the two
  tested random orders (η² = 0.015).
- **Anti-forgetting benefit scales with federation size**: between 5 and 50
  clients, median forgetting falls 0.63 → 0.52 (naive), 0.46 → 0.24 (replay),
  0.24 → 0.13 (DER++); the replay–DER++ gap narrows from 0.22 to 0.11.
- The mechanism ordering (naive worst, DER++ best) **replicates on ImageNet-R**
  (50-class stream) and is preserved under a doubled communication budget
  (R = 30 → 60).

## Install

```bash
pip install fedcl-bench            # core (analysis + protocol code)
pip install "fedcl-bench[torch]"   # with torch/torchvision for training runs
```

Requires Python ≥ 3.9. Training runs use one GPU (≤ 4.5 GB VRAM) or CPU.

## Quick start

```bash
# single run: FedAvg+finetune (naive) on Split-CIFAR100, 10 clients, Dirichlet 0.1
fedcl-bench run --config '{
  "dataset": "cifar100", "order": "seed1", "partitioner": "dirichlet",
  "alpha": 0.1, "n_clients": 10, "seed": 0, "method": "naive"}' --out results/raw

# a full sweep (grid product, VRAM-guard aware, resume-safe)
fedcl-bench sweep --spec specs/t3_clients_full.json --out results/raw

# aggregate + three-way ANOVA + paired tests
fedcl-bench analyze --raw results/raw --out results/analysis/analysis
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

`naive` (FedAvg finetune), `fedprox`, `ewc`, `lwf` (LwF-MC), `replay`
(per-client class-balanced exemplars), `derpp` (DER++ buffer), `gdumb`
(server-exemplar retrain), `fecam` (prototype-based, NeurIPS 2023),
`joint` (centralised oracle).

## Metrics

Per-task accuracy matrix; final average accuracy, average incremental accuracy,
forgetting (max-over-time minus final), backward transfer, forward transfer,
client-weighted accuracy — exported per run as JSON with full configuration
provenance, wall-clock timing, and communication-byte accounting.

## Variance decomposition

`fedcl-bench analyze` fits `final_acc ~ C(alpha) * C(order) * C(n_clients)` and
reports partial η² for each protocol axis and their interactions — answering:
*is FedCL forgetting driven mainly by partition heterogeneity, federation size,
or the class order?*

## Provenance and reproducibility

Every run is fully deterministic given `(seed, config)`; each JSON result embeds
its complete configuration. The specs in `specs/` regenerate the paper's grids:
`t1_core.json` (fixed-client), `t3_clients_full.json` (client-count axis),
`t7_imagenetr.json` (second dataset), `t8_budget.json` (budget check). A
calibration-gate protocol (`specs/calibration_gate.json`) catches silent
baseline defects before large sweeps; the deviation log documents any gate
escalation.

## License

MIT
