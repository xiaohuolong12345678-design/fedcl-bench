"""Dataset streams and client partition protocols for FedCL benchmarking.

A *stream* is an ordered list of tasks; each task is a set of class ids over a
fixed label space. A *partition* assigns the union of a task's training samples
to clients. Partitioners are factorised from task streams so that
(client count) x (class order) x (partition heterogeneity) can be swept
independently — the core protocol contribution of the toolkit.
"""

from __future__ import annotations

import os
import numpy as np
import torchvision
from torchvision import transforms

CACHE = os.environ.get("FEDCLBENCH_DATA", os.path.expanduser("~/.fedcl_bench/data"))

# ---------------------------------------------------------------- streams ---


class TaskStream:
    """Ordered sequence of tasks over a fixed label space.

    Attributes
    ----------
    n_classes : int
    tasks : list[list[int]]  class ids per task (in arrival order)
    train_x, train_y : np.ndarray  full training images (uint8 HWC) / labels
    test_x, test_y : np.ndarray
    writers : np.ndarray or None  writer id per training sample (FEMNIST)
    """

    def __init__(self, name, n_classes, tasks, train_x, train_y, test_x, test_y,
                 writers=None):
        self.name, self.n_classes, self.tasks = name, n_classes, tasks
        self.train_x, self.train_y = train_x, train_y
        self.test_x, self.test_y = test_x, test_y
        self.writers = writers

    def task_data(self, t):
        """Return (x, y, class_list) for task ``t``."""
        classes = self.tasks[t]
        mask = np.isin(self.train_y, classes)
        writers = self.writers[mask] if self.writers is not None else None
        return self.train_x[mask], self.train_y[mask], classes, writers

    def eval_data(self, upto):
        """Return test data of all classes seen up to task ``upto``."""
        classes = sorted({c for t in self.tasks[: upto + 1] for c in t})
        mask = np.isin(self.test_y, classes)
        return self.test_x[mask], self.test_y[mask], classes


def _order_classes(n_classes, order):
    if order == "identity":
        return list(range(n_classes))
    if order.startswith("seed"):
        rng = np.random.RandomState(int(order[4:]))
        return rng.permutation(n_classes).tolist()
    raise ValueError(f"unknown order {order!r}")


def make_stream(name, order="identity", num_tasks=10, root=None, image_net_r_dir=None):
    """Build a TaskStream for one of the supported datasets.

    name : cifar100 | imagenet_r | femnist
    order: identity | seed<int>   (class-order scheme)
    """
    root = root or CACHE
    tform = transforms.Compose([transforms.ToTensor()])  # datasets return PIL; we keep numpy
    if name == "cifar100":
        tr = torchvision.datasets.CIFAR100(root, train=True, download=True, transform=tform)
        te = torchvision.datasets.CIFAR100(root, train=False, download=True, transform=tform)
        n_classes, per_task = 100, 100 // num_tasks
        train_x = tr.data.astype(np.uint8)
        train_y = np.array(tr.targets)
        test_x, test_y = te.data.astype(np.uint8), np.array(te.targets)
    elif name == "imagenet_r":
        base = image_net_r_dir or os.path.join(root, "imagenet-r")
        if not os.path.isdir(base):
            raise FileNotFoundError(f"ImageNet-R not found at {base}; download it first")
        train_x, train_y, test_x, test_y = _load_imagenet_r(base)[0]
        n_classes = int(train_y.max()) + 1
        per_task = n_classes // num_tasks
    elif name == "femnist":
        (train_x, train_y, test_x, test_y, train_w), _ = _load_femnist(root)
        n_classes, per_task = int(train_y.max()) + 1, int(train_y.max() + 1) // num_tasks
        perm = _order_classes(n_classes, order)
        tasks = [sorted(perm[i * per_task : (i + 1) * per_task]) for i in range(num_tasks)]
        return TaskStream(name, n_classes, tasks, train_x, train_y, test_x, test_y,
                          writers=train_w)
    else:
        raise ValueError(name)
    perm = _order_classes(n_classes, order)
    tasks = [sorted(perm[i * per_task : (i + 1) * per_task]) for i in range(num_tasks)]
    return TaskStream(name, n_classes, tasks, train_x, train_y, test_x, test_y)


def _load_imagenet_r(base):
    """Deterministic 50-class subset of ImageNet-R at 64x64."""
    from PIL import Image

    rng = np.random.RandomState(7)
    wned_dirs = sorted(os.listdir(base))
    cls_dirs = list(rng.permutation(wned_dirs)[:50])
    cls_of = {d: i for i, d in enumerate(cls_dirs)}
    size = (64, 64)
    xs_tr, ys_tr, xs_te, ys_te = [], [], [], []
    for d in cls_dirs:
        files = sorted(os.listdir(os.path.join(base, d)))
        idx = rng.permutation(len(files))
        n_te = max(20, int(0.15 * len(files)))
        split = {"te": idx[:n_te], "tr": idx[n_te:]}
        for part, ids in split.items():
            for k in ids:
                im = Image.open(os.path.join(base, d, files[k])).convert("RGB").resize(size)
                (xs_te if part == "te" else xs_tr).append(np.asarray(im, np.uint8))
                (ys_te if part == "te" else ys_tr).append(cls_of[d])
    return (
        (np.stack(xs_tr), np.array(ys_tr), np.stack(xs_te), np.array(ys_te)),
        None,
    )


def _load_femnist(root):
    """FEMNIST by-class images (62 classes), 28x28 gray; 300 imgs/class cap.

    Uses the torchvision-style EMNIST *byclass* binary only if a cached FEMNIST
    npz is absent; the two share the label space. Prefer a genuine FEMNIST npz
    placed at ``<root>/femnist.npz`` (arrays: x_train uint8 N*28*28, y_train,
    x_test, y_test).
    """
    npz = os.path.join(root, "femnist.npz")
    if os.path.exists(npz):
        z = np.load(npz)
        return (z["x_train"], z["y_train"], z["x_test"], z["y_test"],
                z.get("w_train")), None
    import torchvision.datasets as D

    tr = D.EMNIST(root, split="byclass", train=True, download=True)
    te = D.EMNIST(root, split="byclass", train=False, download=True)
    xtr, ytr = tr.data.numpy(), tr.targets.numpy()
    xte, yte = te.data.numpy(), te.targets.numpy()
    keep = np.concatenate([[1], np.arange(0, 62)])  # placeholder, replaced below
    # Subsample to <=300 images per class to keep runs light.
    rng = np.random.RandomState(3)
    tr_idx, te_idx = [], []
    for c in np.unique(ytr):
        ci = np.where(ytr == c)[0]
        tr_idx.append(rng.choice(ci, size=min(300, len(ci)), replace=False))
        te_idx.append(rng.choice(np.where(yte == c)[0], size=min(60, (yte == c).sum()), replace=False))
    tr_idx, te_idx = np.concatenate(tr_idx), np.concatenate(te_idx)
    return (xtr[tr_idx], ytr[tr_idx], xte[te_idx], yte[te_idx]), None


# ----------------------------------------------------------- partitioners ---


def partition(name, y, n_clients, alpha=0.5, rng=None, classes_per_client=2,
              writers=None):
    """Assign task-training indices to clients.

    Returns list of index arrays, one per client (possibly empty).
    All partitioners are deterministic given ``rng``. ``writers`` enables the
    ``writer`` partitioner (each client receives all samples of its writer
    group; ``alpha`` carries writers-per-grouping granularity is expressed by
    grouping writers into ``n_clients`` balanced groups via seeded round-robin).
    """
    rng = rng or np.random.RandomState(0)
    y = np.asarray(y)
    classes = np.unique(y)
    n = len(y)
    if name == "writer":
        if writers is None:
            raise ValueError("writer partitioner requires writer ids")
        uniq = np.unique(writers)
        group = {w: k % n_clients for k, w in enumerate(sorted(uniq.tolist()))}
        client_idx = [[] for _ in range(n_clients)]
        for i, w in enumerate(writers):
            client_idx[group[str(w)]].append(i)
        return [np.array(sorted(v), dtype=np.int64) for v in client_idx]
    if name == "iid":
        return np.array_split(rng.permutation(n), n_clients)
    if name == "dirichlet":
        idx_by_c = {c: rng.permutation(np.where(y == c)[0]) for c in classes}
        client_idx = [[] for _ in range(n_clients)]
        for c in classes:
            p = rng.dirichlet([alpha] * n_clients)
            cuts = (np.cumsum(p) * len(idx_by_c[c])).astype(int)[:-1]
            for k, part in enumerate(np.split(idx_by_c[c], cuts)):
                client_idx[k].extend(part.tolist())
        return [np.array(sorted(v), dtype=np.int64) for v in client_idx]
    if name == "pathological":
        # each client receives `classes_per_client` classes, 2 shards per class
        shards = []
        for c in classes:
            ci = rng.permutation(np.where(y == c)[0])
            shards += [s for s in np.array_split(ci, 2)]
        rng.shuffle(shards)
        return [np.array(sorted(np.concatenate(shards[k::n_clients])), dtype=np.int64) for k in range(n_clients)]
    if name == "quantity":
        # unequal sizes, class-balanced within client
        p = rng.dirichlet([alpha] * n_clients)
        sizes = (p * n).astype(int)
        sizes[-1] = n - sizes[:-1].sum()
        out, pool = [], rng.permutation(n)
        pos = 0
        for k in range(n_clients):
            take = pool[pos : pos + sizes[k]]
            pos += sizes[k]
            out.append(np.array(sorted(take), dtype=np.int64))
        return out
    if name == "shard":
        # classic FedAvg shard protocol: sort by label, split into 2*n_clients shards
        order = np.argsort(y, kind="stable")
        shards = np.array_split(order, 2 * n_clients)
        return [np.array(sorted(np.concatenate(shards[k::n_clients])), dtype=np.int64) for k in range(n_clients)]
    if name == "balanced_dirichlet":
        # Guaranteed minimum quota (floor(n_c/N) per class per client) plus
        # Dirichlet(alpha) over the leftover mass. Exact partition; every
        # client sees every class.
        client_idx = [[] for _ in range(n_clients)]
        for c in classes:
            idx_c = rng.permutation(np.where(y == c)[0])
            q = len(idx_c) // n_clients
            for k in range(n_clients):
                client_idx[k].extend(idx_c[k * q:(k + 1) * q].tolist())
            rest = idx_c[q * n_clients:]
            p = rng.dirichlet([alpha] * n_clients)
            cuts = (np.cumsum(p) * len(rest)).astype(int)[:-1]
            for k, part in enumerate(np.split(rest, cuts)):
                client_idx[k].extend(part.tolist())
        return [np.array(sorted(v), dtype=np.int64) for v in client_idx]
    if name == "overlap":
        # All clients see all classes; one shared Dirichlet draw on client
        # TOTALS (fixed across classes), so within-client class proportions
        # mirror the population while sizes stay skewed. Exact partition.
        p = rng.dirichlet([max(alpha, 0.05)] * n_clients)
        client_idx = [[] for _ in range(n_clients)]
        for c in classes:
            idx_c = rng.permutation(np.where(y == c)[0])
            cuts = (np.cumsum(p) * len(idx_c)).astype(int)[:-1]
            for k, part in enumerate(np.split(idx_c, cuts)):
                client_idx[k].extend(part.tolist())
        return [np.array(sorted(v), dtype=np.int64) for v in client_idx]
    if name == "dominant":
        # Class c's dominant client holds ~80% of c's samples; the remaining
        # 20% is spread by Dirichlet(alpha). Dominants round-robin so each
        # client dominates ceil(C/N) classes. Exact partition.
        n_classes = len(classes)
        client_idx = [[] for _ in range(n_clients)]
        for j, c in enumerate(classes):
            idx_c = rng.permutation(np.where(y == c)[0])
            dom = j % n_clients
            n_dom = int(0.8 * len(idx_c))
            client_idx[dom].extend(idx_c[:n_dom].tolist())
            rest = idx_c[n_dom:]
            p = rng.dirichlet([alpha] * n_clients)
            cuts = (np.cumsum(p) * len(rest)).astype(int)[:-1]
            for k, part in enumerate(np.split(rest, cuts)):
                client_idx[k].extend(part.tolist())
        return [np.array(sorted(v), dtype=np.int64) for v in client_idx]
    raise ValueError(f"unknown partitioner {name!r}")


PARTITIONERS = [
    "iid", "dirichlet", "pathological", "quantity",
    "shard", "balanced_dirichlet", "overlap", "dominant",
]

ORDER_SCHEMES = ["identity", "seed1", "seed2"]  # the 3 class-order schemes


def cap_per_client(indices, y, cap, rng):
    if len(indices) <= cap:
        return indices
    return rng.choice(indices, size=cap, replace=False)
