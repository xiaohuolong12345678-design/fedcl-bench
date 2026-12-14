"""Benchmark orchestrator: run one FedCL configuration end-to-end."""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, asdict, field

import numpy as np
import torch

from .data import make_stream, partition, cap_per_client
from .methods import FedCLMethod, JointOracle, to_tensor_batch, prenormalize
from .models import make_model

_STREAM_CACHE: dict[tuple, object] = {}


def get_stream(dataset, order, num_tasks, image_net_r_dir=None):
    key = (dataset, order, num_tasks, image_net_r_dir)
    if key not in _STREAM_CACHE:
        _STREAM_CACHE[key] = make_stream(dataset, order, num_tasks,
                                         image_net_r_dir=image_net_r_dir)
    return _STREAM_CACHE[key]


@dataclass
class RunConfig:
    dataset: str = "cifar100"
    order: str = "identity"          # identity | seed1 | seed2  (3 class-order schemes)
    partitioner: str = "dirichlet"
    alpha: float = 0.5
    n_clients: int = 10
    seed: int = 0
    method: str = "naive"
    num_tasks: int = 10
    rounds_per_task: int = 10
    local_epochs: int = 2
    batch_size: int = 64
    lr: float = 0.05
    weight_decay: float = 1e-4
    cap_per_client: int | None = None  # None => fixed-total normalization: all task data used
    buffer_per_class: int = 20
    derpp_per_class: int = 20
    derpp_gamma: float = 1.0
    fedprox_mu: float = 0.01
    ewc_lambda: float = 1000.0
    ewc_fisher_draws: int = 5
    lwf_lambda: float = 1.0
    gdumb_per_class: int = 100
    gdumb_epochs: int = 5
    joint_epochs: int = 20
    eval_batch: int = 1024
    fecam_lambda: float = 0.01        # FeCAM covariance shrinkage (lambda * I)
    norm: str = "bn"                  # bn | gn  (preregistered norm axis)
    image_net_r_dir: str | None = None

    def run_id(self):
        raw = json.dumps(asdict(self), sort_keys=True)
        h = hashlib.md5(raw.encode()).hexdigest()[:10]
        return (f"{self.dataset}-{self.method}-c{self.n_clients}-{self.partitioner}"
                f"a{self.alpha}-{self.order}-s{self.seed}-{h}")


def _rng(seed, *parts):
    h = hashlib.md5(("|".join(map(str, (seed,) + parts))).encode()).hexdigest()
    return np.random.RandomState(int(h[:8], 16))


def evaluate(model, test_x_norm, test_y, classes_seen, device, cfg, *, on_batch=None):
    """``test_x_norm`` is a pre-normalised float32 NCHW array subset."""
    mask = torch.zeros(model.n_classes, dtype=torch.bool, device=device)
    mask[list(classes_seen)] = True
    model.eval()
    correct = 0
    with torch.no_grad():
        for s in range(0, len(test_y), cfg.eval_batch):
            xi = torch.from_numpy(np.ascontiguousarray(test_x_norm[s : s + cfg.eval_batch])).to(device)
            yi = torch.from_numpy(test_y[s : s + cfg.eval_batch]).long().to(device)
            pred = model(xi, mask=mask).argmax(1)
            hits = int((pred == yi).sum())
            correct += hits
            if on_batch is not None:
                on_batch(s, s + len(yi), hits)
    return correct / max(1, len(test_y))


def run_single(cfg: RunConfig, out_dir: str, log=print, *, validation=None) -> dict:
    """Run the legacy benchmark, or use an explicit validation-only protocol."""
    os.makedirs(out_dir, exist_ok=True)
    rid = cfg.run_id()
    path = os.path.join(out_dir, f"{rid}.json")
    if os.path.exists(path):
        if validation is not None:
            raise FileExistsError(path)
        log(f"[skip] {rid}")
        return json.load(open(path))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if validation is not None and device != "cuda":
        raise RuntimeError("the validation pilot requires its assigned CUDA device")
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    stream = (get_stream(cfg.dataset, cfg.order, cfg.num_tasks, cfg.image_net_r_dir)
              if validation is None else validation.stream)
    model = make_model(cfg.dataset, stream.n_classes, norm=cfg.norm).to(device)
    method = FedCLMethod(cfg.method, model, device, stream.n_classes, cfg)
    param_bytes = sum(p.numel() for p in model.parameters()) * 4
    bytes_per_round = cfg.n_clients * param_bytes  # each client uploads once per round

    acc_matrix = np.full((cfg.num_tasks, cfg.num_tasks), np.nan)
    pre_acc = np.full(cfg.num_tasks, np.nan)      # acc on task j just before training it
    random_acc = np.full(cfg.num_tasks, np.nan)   # random-init acc per task (FwT baseline)
    task_train_counts = np.zeros(cfg.num_tasks)
    task_wall = []
    # For an explicit validation protocol these arrays contain validation only.
    test_norm = prenormalize(stream.test_x)
    if validation is None:
        for j, tcls in enumerate(stream.tasks):
            m = np.isin(stream.test_y, tcls)
            random_acc[j] = evaluate(model, test_norm[m], stream.test_y[m],
                                     tcls, device, cfg)
    t0 = time.time()
    for t in range(cfg.num_tasks):
        t_task = time.time()
        x, y, classes, tw = stream.task_data(t)
        task_train_counts[t] = len(y)
        rng_part = _rng(cfg.seed, "part", t)
        part_name = "iid" if str(cfg.alpha) in ("iid", "anchor_iid") else cfg.partitioner
        idx_lists = partition(part_name, y, cfg.n_clients,
                              alpha=0.5 if part_name == "iid" else cfg.alpha,
                              rng=rng_part, writers=tw)
        clients_data = []
        for k, idx in enumerate(idx_lists):
            if cfg.cap_per_client is not None:
                idx = cap_per_client(idx, y, cfg.cap_per_client, rng_part)
            clients_data.append((x[idx], y[idx]))
        if validation is not None:
            validation.check_partition(t, idx_lists)
        seen = sorted({c for tt in stream.tasks[: t + 1] for c in tt})
        mask = method._seen_mask(seen)
        if validation is None:
            pre_acc[t] = evaluate(model, test_norm[np.isin(stream.test_y, classes)],
                                  stream.test_y[np.isin(stream.test_y, classes)],
                                  seen, device, cfg)
        method.begin_task(t, classes, seen, clients_data)
        for r in range(cfg.rounds_per_task):
            states = []
            for cid in range(cfg.n_clients):
                sd, n = method.local_train(cid, mask, _rng(cfg.seed, "r", t, r, cid))
                states.append((sd, n))
            method.aggregate(states)
            method.post_round()
        method.post_task(t)
        task_wall.append(round(time.time() - t_task, 1))
        if validation is not None:
            validation.check_parameters(model)
        for j in range(t + 1):
            tcls = stream.tasks[j]
            m = np.isin(stream.test_y, tcls)
            on_batch = None if validation is None else validation.on_batch(t, j, m)
            acc_matrix[t, j] = evaluate(model, test_norm[m], stream.test_y[m],
                                        seen, device, cfg, on_batch=on_batch)
        log(f"[{rid}] task {t+1}/{cfg.num_tasks} "
            f"acc_now={acc_matrix[t, t]:.3f} elapsed={time.time()-t0:.0f}s")

    T = cfg.num_tasks
    if validation is not None:
        return validation.finish(path, model, acc_matrix, cfg, time.time() - t0)
    final_per_task = acc_matrix[T - 1]
    final_avg = float(np.nanmean(final_per_task))
    avg_inc = float(np.mean([np.nanmean(acc_matrix[t, : t + 1]) for t in range(T)]))
    if T > 1:
        forget = np.nanmax(acc_matrix[: T - 1], axis=0) - final_per_task
        forgetting = float(np.nanmean(forget[: T - 1]))
        bwt = float(np.mean(final_per_task[: T - 1] -
                            np.array([acc_matrix[j, j] for j in range(T - 1)])))
    else:
        forgetting, bwt = 0.0, 0.0
    client_weighted = float(np.sum(task_train_counts / task_train_counts.sum()
                                   * final_per_task))
    forward_transfer = float(np.nanmean(pre_acc - random_acc))
    result = {
        "run_id": rid,
        "config": asdict(cfg),
        "acc_matrix": acc_matrix.tolist(),
        "final_avg_acc": final_avg,
        "avg_incremental_acc": avg_inc,
        "forgetting": forgetting,
        "backward_transfer": bwt,
        "client_weighted_acc": client_weighted,
        "forward_transfer": forward_transfer,
        "random_accs": random_acc.tolist(),
        "pre_accs": pre_acc.tolist(),
        "task_train_counts": task_train_counts.tolist(),
        "task_wall_s": task_wall,
        "comm_bytes_total": int(bytes_per_round * cfg.rounds_per_task * cfg.num_tasks),
        "model_param_bytes": int(param_bytes),
        "wall_time_s": round(time.time() - t0, 1),
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(path, "w") as f:
        json.dump(result, f)
    log(f"[done] {rid} final_acc={final_avg:.4f} forget={forgetting:.4f} "
        f"time={result['wall_time_s']}s")
    return result


def run_joint(cfg: RunConfig, out_dir: str, log=print) -> dict:
    """Centralised oracle: joint training over all tasks."""
    os.makedirs(out_dir, exist_ok=True)
    rid = cfg.run_id() + "-oracle"
    path = os.path.join(out_dir, f"{rid}.json")
    if os.path.exists(path):
        return json.load(open(path))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(cfg.seed)
    stream = get_stream(cfg.dataset, cfg.order, cfg.num_tasks, cfg.image_net_r_dir)
    oracle = JointOracle(lambda n: make_model(cfg.dataset, n), device, cfg)
    t0 = time.time()
    model = oracle.run(stream, cfg.seed)
    test_norm = prenormalize(stream.test_x)
    accs = []
    for j, tcls in enumerate(stream.tasks):
        m = np.isin(stream.test_y, tcls)
        accs.append(evaluate(model, test_norm[m], stream.test_y[m],
                             range(stream.n_classes), device, cfg))
    result = {
        "run_id": rid,
        "config": asdict(cfg),
        "acc_matrix": np.array(accs).reshape(1, -1).tolist(),
        "final_avg_acc": float(np.mean(accs)),
        "avg_incremental_acc": float(np.mean(accs)),
        "forgetting": 0.0,
        "backward_transfer": 0.0,
        "wall_time_s": round(time.time() - t0, 1),
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "note": "joint oracle (upper bound)",
    }
    with open(path, "w") as f:
        json.dump(result, f)
    log(f"[done] {rid} oracle_acc={result['final_avg_acc']:.4f}")
    return result
