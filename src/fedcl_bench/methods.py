"""Composable FedCL baselines.

Every method shares the same federated loop (local SGD -> FedAvg) and differs
only in its anti-forgetting mechanism, so protocol effects can be isolated
from aggregation effects. Methods:

  naive    sequential finetuning (lower reference; the vanilla FedCL pipeline)
  fedprox  proximal term to the global model (FL-side regulariser, no CL)
  ewc      federated EWC with server-averaged diagonal Fisher
  lwf      LwF-MC distillation from the previous global model
  replay   per-client class-balanced exemplar buffer (iCaRL-style memory)
  derpp    per-client random buffer + logit replay (DER++)
  gdumb    server-exemplar greedy-balanced buffer, retrain from scratch per task
  joint    non-federated oracle (centralised, all tasks at once) — upper bound

Clients are simulated sequentially on one device; per-client memory buffers
are kept separate exactly as in a real deployment.
"""

from __future__ import annotations

import copy
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

METHODS = ["naive", "fedprox", "ewc", "lwf", "replay", "derpp", "gdumb", "fecam", "joint"]


def to_tensor(x):
    """uint8 NHWC/HWC images -> normalised float tensor NCHW on CPU."""
    xi = torch.from_numpy(np.ascontiguousarray(x)).float()
    if xi.ndim == 3:  # HWC or HW
        xi = xi.permute(2, 0, 1).unsqueeze(0) if xi.shape[-1] == 3 else xi.unsqueeze(0).unsqueeze(0)
    return (xi / 255.0 - 0.5) / 0.5


def to_tensor_batch(x):
    xi = torch.from_numpy(np.ascontiguousarray(x)).float()
    if xi.ndim == 4 and xi.shape[-1] in (1, 3):  # NHWC -> NCHW
        xi = xi.permute(0, 3, 1, 2)
    elif xi.ndim == 3 and xi.shape[-1] in (1, 3):  # single HWC/HW image
        xi = xi.permute(2, 0, 1).unsqueeze(0)
    elif xi.ndim == 3:  # (N, H, W) grayscale
        xi = xi.unsqueeze(1)
    return (xi / 255.0 - 0.5) / 0.5


def prenormalize(x):
    """uint8 image stack -> normalised float32 NCHW numpy (one-time cache)."""
    a = np.asarray(x, dtype=np.float32) / 127.5 - 1.0
    if a.ndim == 4 and a.shape[-1] in (1, 3):
        a = a.transpose(0, 3, 1, 2)
    elif a.ndim == 3 and a.shape[-1] in (1, 3):
        a = a.transpose(2, 0, 1)[None]
    elif a.ndim == 3:
        a = a[:, None, :, :]
    return a


class ClientBuffer:
    """Class-balanced exemplar store for one client (persists across tasks)."""

    def __init__(self, per_class, with_logits=False):
        self.per_class = per_class
        self.with_logits = with_logits
        self.x, self.y, self.logits = None, None, None

    def counts(self):
        if self.y is None:
            return {}
        u, c = np.unique(self.y, return_counts=True)
        return dict(zip(u.tolist(), c.tolist()))

    def add(self, x, y, logits=None):
        take = []
        cnt = self.counts()
        for c in np.unique(y):
            need = self.per_class - cnt.get(int(c), 0)
            if need <= 0:
                continue
            idx = np.where(y == c)[0][:need]
            take.extend(idx.tolist())
        if not take:
            return
        sel = np.array(take)
        nx = x[sel]
        ny = y[sel]
        self.x = nx if self.x is None else np.concatenate([self.x, nx])
        self.y = ny if self.y is None else np.concatenate([self.y, ny])
        if self.with_logits and logits is not None:
            nl = logits[sel]
            self.logits = nl if self.logits is None else np.concatenate([self.logits, nl])

    def data(self):
        if self.with_logits:
            return self.x, self.y, self.logits
        return self.x, self.y


class FedCLMethod:
    """One federated continual-learning method driven by the benchmark loop."""

    def __init__(self, name, model, device, n_classes, cfg):
        assert name in METHODS
        self.name, self.model, self.device, self.n_classes = name, model, device, n_classes
        self.cfg = cfg
        self.old_model = None
        self.old_params = None
        self.fisher = None
        self.round_global = None
        self.buffers: dict[int, ClientBuffer] = {}
        self.server_buffer_x = self.server_buffer_y = None
        self.task_idx = 0
        self.proto_means: dict[int, torch.Tensor] = {}
        self._local_model = copy.deepcopy(model).to(device)  # reusable workspace

    def _seen_mask(self, classes_seen):
        m = torch.zeros(self.n_classes, dtype=torch.bool, device=self.device)
        m[list(classes_seen)] = True
        return m

    def _clone_global(self):
        return {k: v.detach().clone() for k, v in self.model.state_dict().items()}

    # ------------------------------------------------------------- lifecycle
    def begin_task(self, t, classes, classes_seen, clients_data):
        self.task_idx = t
        self.classes, self.classes_seen = classes, classes_seen
        if self.name == "fecam":
            # training happens through the linear head; prototype evaluation
            # is switched back on in post_task
            self.model.use_fecam = False
        if self.name == "lwf" and t > 0:
            self.old_model = copy.deepcopy(self.model).eval()
            for p in self.old_model.parameters():
                p.requires_grad_(False)
        if self.name == "ewc":
            self.old_params = {k: v.detach().clone()
                               for k, v in self.model.state_dict().items()
                               if v.dtype.is_floating_point}
        if self.name in {"replay", "derpp"}:
            # buffers persist across tasks (exemplars of past classes); create
            # each client slot only once
            for cid in range(len(clients_data)):
                if cid not in self.buffers:
                    self.buffers[cid] = ClientBuffer(
                        self.cfg.buffer_per_class if self.name == "replay"
                        else self.cfg.derpp_per_class,
                        with_logits=(self.name == "derpp"))
        self.round_global = self._clone_global()
        self._clients_data = clients_data
        # one-time normalised caches (mathematically identical to per-batch
        # normalisation; removes repeated uint8->float conversion from the
        # training hot loop)
        self._client_norm = [prenormalize(x) for x, _ in clients_data]

    # ---------------------------------------------------------- local losses
    def _local_loss(self, model, xi, yi, mask, cid, rng):
        cfg, loss = self.cfg, None
        cur = F.cross_entropy(model(xi, mask=mask), yi)
        if self.name == "naive":
            return cur
        if self.name == "fedprox":
            pen = sum(((v - self.round_global[k]) ** 2).sum()
                      for k, v in model.state_dict().items() if v.dtype.is_floating_point)
            return cur + cfg.fedprox_mu * 0.5 * pen
        if self.name == "ewc":
            if self.fisher is not None and self.task_idx > 0:
                pen = sum((self.fisher[k] * (v - self.old_params[k]) ** 2).sum()
                          for k, v in model.state_dict().items()
                          if v.dtype.is_floating_point and k in self.fisher)
                return cur + cfg.ewc_lambda * 0.5 * pen
            return cur
        if self.name == "lwf":
            if self.old_model is not None and self.task_idx > 0:
                with torch.no_grad():
                    old = self.old_model(xi)
                T = 2.0
                kd = F.binary_cross_entropy_with_logits(
                    model(xi, mask=mask)[:, : old.shape[1]] / T, torch.sigmoid(old / T))
                return cur + cfg.lwf_lambda * kd
            return cur
        if self.name in {"replay", "derpp"}:
            buf = self.buffers.get(cid)
            if buf is None or buf.y is None:
                return cur
            if self.name == "replay":
                bx, by = buf.data()
                sel = rng.choice(len(by), size=min(len(by), cfg.batch_size), replace=False)
                bi = to_tensor_batch(bx[sel]).to(self.device)
                bl = torch.from_numpy(by[sel]).long().to(self.device)
                return cur + F.cross_entropy(model(bi, mask=mask), bl)
            bx, by, blogits = buf.data()
            sel = rng.choice(len(by), size=min(len(by), cfg.batch_size), replace=False)
            bi = to_tensor_batch(bx[sel]).to(self.device)
            bl = torch.from_numpy(by[sel]).long().to(self.device)
            stored = torch.from_numpy(blogits[sel]).float().to(self.device)
            out_buf = model(bi, mask=mask)
            return cur + F.cross_entropy(out_buf, bl) \
                + cfg.derpp_gamma * F.mse_loss(out_buf, stored)
        return cur

    def local_train(self, cid, mask, rng):
        """Train a local copy of the global model on client ``cid``'s data."""
        cfg = self.cfg
        x_cur, y_cur = self._clients_data[cid]
        model = self._local_model
        model.load_state_dict(self.model.state_dict())
        model.train()
        opt = torch.optim.SGD(model.parameters(), lr=cfg.lr, momentum=0.9,
                              weight_decay=cfg.weight_decay)
        n = len(y_cur)
        if n == 0:
            return {k: v.detach().clone() for k, v in model.state_dict().items()}, 0
        xn = self._client_norm[cid]
        steps = max(1, math.ceil(n / cfg.batch_size))
        for _ in range(cfg.local_epochs):
            order = rng.permutation(n)
            for s in range(steps):
                idx = order[s * cfg.batch_size : (s + 1) * cfg.batch_size]
                xi = torch.from_numpy(np.ascontiguousarray(xn[idx])).to(self.device)
                yi = torch.from_numpy(y_cur[idx]).long().to(self.device)
                opt.zero_grad()
                self._local_loss(model, xi, yi, mask, cid, rng).backward()
                opt.step()
        return {k: v.detach().clone() for k, v in model.state_dict().items()}, n

    def aggregate(self, states_weights):
        states_weights = [(sd, w) for sd, w in states_weights if w > 0]
        if not states_weights:
            return
        total = sum(w for _, w in states_weights)
        avg = {}
        for k, v in self.model.state_dict().items():
            acc = None
            for sd, w in states_weights:
                t = sd[k].float() * (w / total)
                acc = t if acc is None else acc + t
            avg[k] = acc.to(v.dtype)
        self.model.load_state_dict(avg)

    def post_round(self):
        self.round_global = self._clone_global()

    # ------------------------------------------------------------- post task
    def post_task(self, t):
        if self.name in {"replay", "derpp"}:
            for cid, (x, y) in enumerate(self._clients_data):
                if len(y) == 0:
                    continue
                if self.name == "derpp":
                    # store logits computed by the round-final global model at
                    # addition time (proper DER++ logit replay targets)
                    with torch.no_grad():
                        self.model.eval()
                        logits = self.model(
                            to_tensor_batch(x).to(self.device)).cpu().numpy()
                    self.buffers[cid].add(x, y, logits=logits)
                else:
                    self.buffers[cid].add(x, y)
        if self.name == "ewc":
            self._estimate_fisher()
        if self.name == "gdumb":
            xs = np.concatenate([x for x, _ in self._clients_data if len(x)])
            ys = np.concatenate([y for _, y in self._clients_data if len(y)])
            self._gdumb_update(xs, ys)
            self._gdumb_retrain()
        if self.name == "fecam":
            self._fecam_update()

    def _fecam_update(self):
        """FeCAM (Goswami et al., CVPR 2023) federated adaptation.

        Local training is plain FedAvg fine-tuning; after each task the
        linear head is replaced by per-class Gaussian prototypes in the
        current feature space. Class means are computed from the task data
        while each class is current (privacy-friendly: statistics, not raw
        exemplars, are what cross to the server); the shared covariance is
        re-estimated from the current task every round of tasks, following
        FeCAM's unified-covariance formulation with shrinkage lambda.
        """
        xs = np.concatenate([x for x, _ in self._clients_data if len(x)])
        ys = np.concatenate([y for _, y in self._clients_data if len(y)])
        self.model.eval()
        feats = []
        with torch.no_grad():
            for i in range(0, len(xs), 2048):
                xb = to_tensor_batch(xs[i:i + 2048]).to(self.device)
                feats.append(self.model.features(xb).cpu())
        F_all = torch.cat(feats)
        for c in self.classes:
            sel = torch.tensor(ys == c, dtype=torch.bool)
            if sel.any():
                self.proto_means[int(c)] = F_all[sel].mean(0)
        d = F_all.shape[1]
        cov = torch.cov(F_all.T)
        # FeCAM stabilisation: eigendecomposition with small-eigenvalue
        # clamping (degenerate directions get a floor of 1e-4 * mean eig),
        # plus lambda * I shrinkage; then invert in the eigenbasis.
        evals, evecs = torch.linalg.eigh(cov)
        floor = 1e-4 * evals.mean().clamp(min=1e-12)
        evals = evals.clamp(min=floor) + self.cfg.fecam_lambda
        prec = (evecs / evals) @ evecs.T
        means = torch.stack([
            self.proto_means.get(c, torch.zeros(d)) for c in range(self.n_classes)
        ])
        self.model.attach_fecam_head(means, prec)
        self.model.fecam_head.to(self.device)
        self.model.use_fecam = True

    def _estimate_fisher(self):
        est = {}
        rng = np.random.RandomState(0)
        n_draws = self.cfg.ewc_fisher_draws
        mask = self._seen_mask(self.classes_seen)
        xs_all = np.concatenate([x for x, _ in self._clients_data if len(x)])
        ys_all = np.concatenate([y for _, y in self._clients_data if len(y)])
        for _ in range(n_draws):
            idx = rng.choice(len(ys_all), size=min(self.cfg.batch_size, len(ys_all)),
                             replace=False)
            xi = to_tensor_batch(xs_all[idx]).to(self.device)
            yi = torch.from_numpy(ys_all[idx]).long().to(self.device)
            self.model.zero_grad()
            F.cross_entropy(self.model(xi, mask=mask), yi).backward()
            for k, v in self.model.named_parameters():
                if v.grad is not None:
                    g = v.grad.detach() ** 2
                    est[k] = g if k not in est else est[k] + g
        self.fisher = {k: g / n_draws for k, g in est.items()}

    # ------------------------------------------------------------- gdumb ---
    def _gdumb_update(self, xs, ys):
        cap = self.cfg.gdumb_per_class
        rng = np.random.RandomState(0)
        counts, sel = {}, []
        for i in rng.permutation(len(ys)):
            c = int(ys[i])
            if counts.get(c, 0) < cap:
                counts[c] = counts.get(c, 0) + 1
                sel.append(i)
        self.server_buffer_x = xs[np.array(sel)]
        self.server_buffer_y = ys[np.array(sel)]

    def _gdumb_retrain(self):
        xs, ys = self.server_buffer_x, self.server_buffer_y
        xs_n = prenormalize(xs)
        model = copy.deepcopy(self.model)
        model.train()
        opt = torch.optim.SGD(model.parameters(), lr=self.cfg.lr, momentum=0.9,
                              weight_decay=self.cfg.weight_decay)
        mask = self._seen_mask(self.classes_seen)
        rng = np.random.RandomState(0)
        n = len(ys)
        for _ in range(self.cfg.gdumb_epochs):
            order = rng.permutation(n)
            for s in range(0, n, self.cfg.batch_size):
                idx = order[s : s + self.cfg.batch_size]
                xi = torch.from_numpy(np.ascontiguousarray(xs_n[idx])).to(self.device)
                yi = torch.from_numpy(ys[idx]).long().to(self.device)
                opt.zero_grad()
                F.cross_entropy(model(xi, mask=mask), yi).backward()
                opt.step()
        self.model.load_state_dict(model.state_dict())


class JointOracle:
    """Centralised upper bound: joint training over all task data."""

    def __init__(self, model_fn, device, cfg):
        self.model_fn, self.device, self.cfg = model_fn, device, cfg

    def run(self, stream, seed):
        torch.manual_seed(seed)
        model = self.model_fn(stream.n_classes).to(self.device)
        xs_n = prenormalize(stream.train_x)
        ys = stream.train_y
        mask_all = torch.ones(stream.n_classes, dtype=torch.bool, device=self.device)
        opt = torch.optim.SGD(model.parameters(), lr=self.cfg.lr, momentum=0.9,
                              weight_decay=self.cfg.weight_decay)
        rng = np.random.RandomState(seed)
        n = len(ys)
        for _ in range(self.cfg.joint_epochs):
            order = rng.permutation(n)
            for s in range(0, n, self.cfg.batch_size):
                idx = order[s : s + self.cfg.batch_size]
                xi = torch.from_numpy(np.ascontiguousarray(xs_n[idx])).to(self.device)
                yi = torch.from_numpy(ys[idx]).long().to(self.device)
                opt.zero_grad()
                F.cross_entropy(model(xi, mask=mask_all), yi).backward()
                opt.step()
        return model
