"""Package-level tests: partitioner invariants, metrics math, CLI smoke (CPU)."""

import numpy as np
import pytest

from fedcl_bench.data import partition, PARTITIONERS
from fedcl_bench.stats import load_results


def _toy_labels(n_per_class=100, n_classes=10, seed=0):
    rng = np.random.RandomState(seed)
    y = np.repeat(np.arange(n_classes), n_per_class)
    return rng.permutation(y)


@pytest.mark.parametrize("name", PARTITIONERS)
def test_partition_invariants(name):
    y = _toy_labels()
    idx_lists = partition(name, y, n_clients=5, alpha=0.5, rng=np.random.RandomState(0))
    # every sample assigned exactly once
    all_idx = np.concatenate(idx_lists)
    assert len(all_idx) == len(y) and len(np.unique(all_idx)) == len(y)
    # deterministic given the same rng seed
    again = partition(name, y, n_clients=5, alpha=0.5, rng=np.random.RandomState(0))
    for a, b in zip(idx_lists, again):
        assert np.array_equal(a, b)
    # dirichlet at low alpha is more skewed than iid (mass concentration)
    if name == "dirichlet":
        shares = np.array([len(i) for i in idx_lists], float)
        assert shares.max() / shares.sum() > 1.0 / 5  # non-degenerate


def test_partition_alpha_monotonicity():
    """alpha -> inf approaches equal shares; alpha small approaches winner-take-most."""
    y = _toy_labels()

    def cv(idx_lists):
        sizes = [len(i) for i in idx_lists]
        return np.std(sizes) / np.mean(sizes)

    equal = partition("dirichlet", y, 5, alpha=1e6, rng=np.random.RandomState(1))
    skew = partition("dirichlet", y, 5, alpha=0.01, rng=np.random.RandomState(1))
    assert cv(equal) < cv(skew)


def test_metrics_from_known_matrix():
    """Forgetting/BWT on a hand-checkable accuracy matrix."""
    R = np.array([
        [0.8, np.nan, np.nan],
        [0.2, 0.7, np.nan],
        [0.1, 0.3, 0.6],
    ])
    final = R[-1]
    final_avg = np.nanmean(final)
    forget = np.nanmax(R[:-1, :-1], axis=0) - final[:-1]
    assert abs(final_avg - (0.1 + 0.3 + 0.6) / 3) < 1e-9
    assert abs(forget[0] - (0.8 - 0.1)) < 1e-9
    assert abs(forget[1] - (0.7 - 0.3)) < 1e-9
    diag = np.array([R[0, 0], R[1, 1]])
    bwt = np.mean(final[:2] - diag)
    assert abs(bwt - np.mean([(0.1 - 0.8), (0.3 - 0.7)])) < 1e-9


def test_stats_loader_roundtrip(tmp_path):
    import json
    raw = tmp_path / "raw"
    raw.mkdir()
    cfg = dict(dataset="cifar100", method="naive", partitioner="dirichlet",
               alpha=0.1, n_clients=10, order="seed1", seed=0, num_tasks=10,
               rounds_per_task=10, norm="bn")
    with (raw / "x.json").open("w") as stream:
        json.dump({"run_id": "x", "config": cfg, "final_avg_acc": 0.5,
                   "avg_incremental_acc": 0.55, "forgetting": 0.2,
                   "backward_transfer": -0.2, "note": "", "wall_time_s": 60.0}, stream)
    df = load_results(str(raw))
    assert len(df) == 1 and abs(df.iloc[0].final_acc - 0.5) < 1e-9
