"""Backbone networks used by the benchmark (all fit a single 8 GB GPU).

Normalization axis: ``bn`` (BatchNorm2d, the naive FedCL default whose drift
under non-IID is a known pathology) vs ``gn`` (GroupNorm, drift-free default).
The norm choice is an explicit, preregistered benchmark axis, not an
implementation detail.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def make_norm(kind, channels):
    if kind == "bn":
        return nn.BatchNorm2d(channels)
    if kind == "gn":
        return nn.GroupNorm(8, channels)
    raise ValueError(kind)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, cin, cout, stride=1, norm="bn"):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = make_norm(norm, cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = make_norm(norm, cout)
        self.short = nn.Sequential()
        if stride != 1 or cin != cout:
            self.short = nn.Sequential(
                nn.Conv2d(cin, cout, 1, stride, bias=False), make_norm(norm, cout))

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.short(x), inplace=True)


class ResNet18Cifar(nn.Module):
    """Standard CIFAR-style ResNet-18 (3x3 stem, no maxpool), masked head.

    The classifier always has ``n_classes`` outputs; ``forward`` optionally
    masks logits to classes seen so far (incremental evaluation protocol).
    """

    def __init__(self, n_classes, in_channels=3, norm="bn"):
        super().__init__()
        self.n_classes = n_classes
        self.conv1 = nn.Conv2d(in_channels, 64, 3, 1, 1, bias=False)
        self.bn1 = make_norm(norm, 64)
        self.layer1 = self._make_layer(64, 64, 2, 1, norm)
        self.layer2 = self._make_layer(64, 128, 2, 2, norm)
        self.layer3 = self._make_layer(128, 256, 2, 2, norm)
        self.layer4 = self._make_layer(256, 512, 2, 2, norm)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(512, n_classes)
        self.fecam_head = None          # optional FeCAM prototype head
        self.use_fecam = False

    @staticmethod
    def _make_layer(cin, cout, blocks, stride, norm):
        layers = [BasicBlock(cin, cout, stride, norm)]
        layers += [BasicBlock(cout, cout, 1, norm) for _ in range(blocks - 1)]
        return nn.Sequential(*layers)

    def features(self, x):
        x = F.relu(self.bn1(self.conv1(x)), inplace=True)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return self.pool(x).flatten(1)

    def attach_fecam_head(self, means, precision):
        """FeCAM evaluation head: negated Mahalanobis distance logits."""
        head = FeCAMHead(means, precision)
        # bypass nn.Module registration: the head must not appear in
        # state_dict (it is evaluation-only and carries no trained params)
        object.__setattr__(self, "fecam_head", head)

    def forward(self, x, mask=None):
        if self.use_fecam and self.fecam_head is not None:
            return self.fecam_head(self.features(x), mask)
        logits = self.fc(self.features(x))
        if mask is not None:
            logits = logits.masked_fill(~mask, float("-inf"))
        return logits


class FeCAMHead(nn.Module):
    """FeCAM prototype head (Goswami et al., CVPR 2023).

    Computes negated Mahalanobis distances between backbone features and
    per-class Gaussian means under a shared (shrunk) covariance, so that
    ``argmax`` matches the nearest-prototype class. Unseen classes are
    masked by the caller in the same way as linear-head logits.
    """

    def __init__(self, means, precision):
        super().__init__()
        self.register_buffer("means", means)
        self.register_buffer("L", torch.linalg.cholesky(precision))

    def forward(self, feats, mask=None):
        z = feats @ self.L.T
        mu = self.means @ self.L.T
        logits = -torch.cdist(z, mu) ** 2
        if mask is not None:
            logits = logits.masked_fill(~mask.unsqueeze(0), float("-inf"))
        return logits


class SimpleCNN(nn.Module):
    """Small CNN for 28x28 grayscale streams (FEMNIST)."""

    def __init__(self, n_classes, in_channels=1):
        super().__init__()
        self.n_classes = n_classes
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, 1, 1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, 1, 1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, 1, 1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.fc = nn.Linear(128, n_classes)

    def features(self, x):
        return self.net(x).flatten(1)

    def forward(self, x, mask=None):
        logits = self.fc(self.features(x))
        if mask is not None:
            logits = logits.masked_fill(~mask, float("-inf"))
        return logits


def make_model(stream_name, n_classes, norm="bn"):
    if stream_name in ("cifar100", "imagenet_r"):
        return ResNet18Cifar(n_classes, 3, norm=norm)
    if stream_name == "femnist":
        return SimpleCNN(n_classes, 1)
    raise ValueError(stream_name)
