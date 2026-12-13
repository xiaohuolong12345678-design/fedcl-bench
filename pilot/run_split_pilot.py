"""Freeze and verify a small split-isolation pilot, separate from archived runs."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import pickle
import platform
from types import SimpleNamespace

import numpy as np
import torch
import torchvision

from fedcl_bench.benchmark import RunConfig, _rng, evaluate, run_single
from fedcl_bench.data import TaskStream, _order_classes, partition
from fedcl_bench.methods import prenormalize
from fedcl_bench.models import make_model

ROOT = Path(__file__).resolve().parents[1]
SIZES = {"train": 40, "validation": 10, "test": 20}


def digest_stream(f, algorithm):
    h = hashlib.new(algorithm)
    for chunk in iter(lambda: f.read(1024 * 1024), b""):
        h.update(chunk)
    return h.hexdigest()


def digest(path):
    with path.open("rb") as f:
        return digest_stream(f, "sha256")


def pixel_hash(image):
    return hashlib.sha256(image.tobytes()).hexdigest()


def code_hashes():
    files = [Path(__file__), *sorted((ROOT / "src/fedcl_bench").glob("*.py"))]
    return {str(p.relative_to(ROOT)): digest(p) for p in files}


def save_json(path, value):
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_cifar(root, *, train):
    # torchvision's integrity check opens both files, including in train mode.
    # Check the official digest for only the file this stage is allowed to read.
    files = (torchvision.datasets.CIFAR100.train_list if train
             else torchvision.datasets.CIFAR100.test_list)
    [(name, expected_md5)] = files
    path = root / "cifar-100-python" / name
    with path.open("rb") as f:
        if digest_stream(f, "md5") != expected_md5:
            raise ValueError(f"not the official CIFAR-100 {name} file")
        f.seek(0)
        batch = pickle.load(f, encoding="latin1")
    data = batch["data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    return SimpleNamespace(data=data, targets=batch["fine_labels"])


def choose_splits(train, test, sizes=SIZES, n_classes=100):
    """Reserve official test content before selecting disjoint train/validation samples."""
    rng = np.random.default_rng(241210)
    train_y, test_y = np.asarray(train.targets), np.asarray(test.targets)
    official_test = {pixel_hash(x) for x in test.data}
    train_hashes, test_hashes = set(official_test), set()
    out = {s: [] for s in sizes}
    for c in range(n_classes):
        for split, source, labels, used in (
            ("train", train, train_y, train_hashes),
            ("validation", train, train_y, train_hashes),
            ("test", test, test_y, test_hashes),
        ):
            found = 0
            for idx in rng.permutation(np.flatnonzero(labels == c)):
                h = pixel_hash(source.data[idx])
                if h in used:
                    continue
                used.add(h)
                prefix = "test" if split == "test" else "train"
                out[split].append([f"{prefix}:{idx}", c, h])
                found += 1
                if found == sizes[split]:
                    break
            if found != sizes[split]:
                raise ValueError(f"not enough unique images for {split}, class {c}")
    check_splits(out)
    return out


def check_splits(splits):
    ids, hashes = set(), set()
    for name, rows in splits.items():
        prefix = "test:" if name == "test" else "train:"
        if not rows:
            raise ValueError(f"empty {name} split")
        for sample, label, h in rows:
            if not sample.startswith(prefix) or sample in ids or h in hashes:
                raise ValueError(f"non-disjoint or unexpected sample {sample}")
            ids.add(sample)
            hashes.add(h)


def checked_arrays(source, rows):
    indices = [int(key.split(":")[1]) for key, _, _ in rows]
    labels = np.array([label for _, label, _ in rows])
    images = source.data[indices]
    if list(labels) != [source.targets[i] for i in indices]:
        raise ValueError("dataset labels differ from manifest")
    if any(pixel_hash(x) != row[2] for x, row in zip(images, rows)):
        raise ValueError("dataset content differs from manifest")
    return images, labels


def task_rows(rows, classes):
    return [row for row in rows if row[1] in classes]


def client_plan(rows, tasks, cfg):
    plans = []
    for t, classes in enumerate(tasks):
        cell = task_rows(rows, classes)
        assignments = partition(cfg.partitioner, np.array([r[1] for r in cell]),
                                cfg.n_clients, alpha=cfg.alpha, rng=_rng(cfg.seed, "part", t))
        plans.append([[cell[i][0] for i in indices] for indices in assignments])
    return plans


def freeze(root, out):
    train, test = load_cifar(root, train=True), load_cifar(root, train=False)
    splits = choose_splits(train, test)
    order = _order_classes(100, "seed1")
    tasks = [sorted(order[i:i + 20]) for i in range(0, 100, 20)]
    configs = [RunConfig(order="seed1", n_clients=5, seed=seed, method=method,
                         num_tasks=len(tasks), rounds_per_task=2, local_epochs=1,
                         eval_batch=128)
               for seed in (0, 1) for method in ("naive", "replay")]
    manifest = {
        "dataset": "torchvision CIFAR-100 official train and test files",
        "dataset_sha256": {s: digest(root / "cifar-100-python" / s) for s in ("train", "test")},
        "code_sha256": code_hashes(),
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "torch": torch.__version__, "torchvision": torchvision.__version__},
        "splits": splits, "tasks": tasks,
        "configs": [asdict(c) for c in configs],
        "client_plans": {str(c.seed): client_plan(splits["train"], tasks, c) for c in configs},
        "checkpoint": "final post-task model (last.pth), no test-based selection",
    }
    out.mkdir(parents=True, exist_ok=False)
    save_json(out / "manifest.json", manifest)
    print("Frozen manifest SHA-256:", digest(out / "manifest.json"), flush=True)


def load_manifest(out):
    m = load_json(out / "manifest.json")
    if m["code_sha256"] != code_hashes():
        raise ValueError("source differs from frozen manifest")
    check_splits(m["splits"])
    if {s: len(rows) for s, rows in m["splits"].items()} != {s: 100 * n for s, n in SIZES.items()}:
        raise ValueError("incorrect split sizes")
    configs = m["configs"]
    if len(configs) != 4 or {(c["method"], c["seed"]) for c in configs} != {
        (method, seed) for seed in (0, 1) for method in ("naive", "replay")
    } or any({k: v for k, v in c.items() if k not in ("method", "seed")}
             != {k: v for k, v in configs[0].items() if k not in ("method", "seed")}
             for c in configs):
        raise ValueError("pilot configuration grid is not paired")
    return m


def verify_source(root, manifest, name):
    if digest(root / "cifar-100-python" / name) != manifest["dataset_sha256"][name]:
        raise ValueError(f"CIFAR-100 {name} file differs from frozen manifest")


class ValidationRun:
    def __init__(self, stream, config, manifest, out):
        self.stream = stream
        self.train = manifest["splits"]["train"]
        self.validation = manifest["splits"]["validation"]
        self.plan = manifest["client_plans"][str(config.seed)]
        self.out = out / config.run_id()
        self.out.mkdir(exist_ok=False)
        self.events = []

    def check_partition(self, t, partitions):
        ids = [r[0] for r in task_rows(self.train, self.stream.tasks[t])]
        actual = [[ids[i] for i in p] for p in partitions]
        if actual != self.plan[t] or sorted(i for p in actual for i in p) != sorted(ids):
            raise ValueError(f"training clients differ from frozen assignments at task {t}")

    def check_parameters(self, model):
        if not all(torch.isfinite(v).all().item() for v in model.parameters()):
            raise ValueError("non-finite model parameters")

    def on_batch(self, t, j, mask):
        ids = [self.validation[i][0] for i in np.flatnonzero(mask)]
        return lambda a, b, hits: self.events.append({
            "split": "validation", "task_trained": t, "task_evaluated": j,
            "ids": ids[a:b], "correct": hits,
        })

    def finish(self, path, model, matrix, cfg, seconds):
        torch.save(model.state_dict(), self.out / "last.pth")
        result = {"config": asdict(cfg), "validation_batches": self.events,
                  "validation_matrix": [[float(v) if np.isfinite(v) else None for v in row]
                                        for row in matrix],
                  "checkpoint_sha256": digest(self.out / "last.pth"),
                  "train_seconds": seconds}
        save_json(self.out / "validation.json", result)
        print(f"Completed validation: {cfg.run_id()}", flush=True)
        return result


def train_runs(root, out, m):
    if not torch.cuda.is_available():
        raise RuntimeError("training requires the assigned CUDA device")
    verify_source(root, m, "train")
    source = load_cifar(root, train=True)
    train_x, train_y = checked_arrays(source, m["splits"]["train"])
    val_x, val_y = checked_arrays(source, m["splits"]["validation"])
    del source
    stream = TaskStream("cifar100", 100, m["tasks"], train_x, train_y, val_x, val_y)
    for settings in m["configs"]:
        cfg = RunConfig(**settings)
        pred_path = out / cfg.run_id()
        if pred_path.exists():
            raise FileExistsError(pred_path)
        validation = ValidationRun(stream, cfg, m, out)
        run_single(cfg, str(out), log=lambda msg: print(msg, flush=True), validation=validation)


def verify_validation(m, cfg, run):
    data = load_json(run / "validation.json")
    if data["config"] != asdict(cfg) or data["checkpoint_sha256"] != digest(run / "last.pth"):
        raise ValueError("configuration or checkpoint differs from validation record")
    batches = data["validation_batches"]
    tasks = m["tasks"]
    if {(b["task_trained"], b["task_evaluated"]) for b in batches} != {
        (t, j) for t in range(len(tasks)) for j in range(t + 1)
    } or any(b["split"] != "validation" for b in batches):
        raise ValueError("unexpected validation events")
    matrix = data["validation_matrix"]
    for t, row in enumerate(matrix):
        for j, value in enumerate(row):
            if j > t:
                if value is not None:
                    raise ValueError("future task was evaluated")
                continue
            matched = [b for b in batches if (b["task_trained"], b["task_evaluated"]) == (t, j)]
            ids = [i for b in matched for i in b["ids"]]
            expected = [r[0] for r in task_rows(m["splits"]["validation"], tasks[j])]
            if ids != expected or not math.isclose(value, sum(b["correct"] for b in matched) / len(ids)):
                raise ValueError("validation identifiers or scores do not reconcile")
    T = len(tasks)
    return float(np.mean([max(matrix[i][j] for i in range(j, T - 1)) - matrix[-1][j]
                          for j in range(T - 1)]))


def test_runs(root, out, m):
    configs = [RunConfig(**c) for c in m["configs"]]
    for cfg in configs:
        verify_validation(m, cfg, out / cfg.run_id())
    if not torch.cuda.is_available():
        raise RuntimeError("test requires the assigned CUDA device")
    verify_source(root, m, "test")
    rows = m["splits"]["test"]
    x, y = checked_arrays(load_cifar(root, train=False), rows)
    normalized = prenormalize(x)
    for cfg in configs:
        run = out / cfg.run_id()
        # Record intent before reading any test features with the model. An interrupted
        # test is not silently repeated in the same evidence directory.
        save_json(run / "test_started.json", {"checkpoint_sha256": digest(run / "last.pth")})
        model = make_model("cifar100", 100, norm=cfg.norm).to("cuda")
        model.load_state_dict(torch.load(run / "last.pth", map_location="cuda", weights_only=True))
        events = []
        def record(a, b, hits):
            events.append({"ids": [item[0] for item in rows[a:b]], "correct": hits})
        score = evaluate(model, normalized, y, range(100), "cuda", cfg, on_batch=record)
        save_json(run / "test.json", {"split": "test", "accuracy": score, "batches": events})
        print(f"Completed final test: {cfg.run_id()}", flush=True)


def verify(out, m):
    evidence = []
    for settings in m["configs"]:
        cfg = RunConfig(**settings)
        run = out / cfg.run_id()
        forgetting = verify_validation(m, cfg, run)
        test = load_json(run / "test.json")
        batches = test["batches"]
        ids = [i for b in batches for i in b["ids"]]
        if test["split"] != "test" or ids != [row[0] for row in m["splits"]["test"]]:
            raise ValueError("test read identifiers differ from frozen IDs")
        if not math.isclose(test["accuracy"], sum(b["correct"] for b in batches) / len(ids)):
            raise ValueError("test score does not reconcile")
        if load_json(run / "test_started.json")["checkpoint_sha256"] != digest(run / "last.pth"):
            raise ValueError("test checkpoint does not match final model")
        evidence.append({"method": cfg.method, "seed": cfg.seed,
                         "validation_forgetting": forgetting, "test_accuracy": test["accuracy"],
                         "test_reads": len(ids)})
    save_json(out / "verified.json", {"manifest_sha256": digest(out / "manifest.json"),
                                    "runs": evidence})
    print(json.dumps(evidence, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "train", "test", "verify"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze(args.data, args.out)
    else:
        m = load_manifest(args.out)
        if args.stage == "verify":
            verify(args.out, m)
        else:
            (train_runs if args.stage == "train" else test_runs)(args.data, args.out, m)


if __name__ == "__main__":
    main()
