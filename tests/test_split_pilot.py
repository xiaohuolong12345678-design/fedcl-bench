import importlib.util
import pickle
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

SCRIPT = Path(__file__).resolve().parents[1] / "pilot/run_split_pilot.py"
SPEC = importlib.util.spec_from_file_location("split_pilot", SCRIPT)
pilot = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(pilot)


def test_splits_remove_shared_content_and_reject_duplicate_ids():
    train = SimpleNamespace(data=np.arange(12).reshape(-1, 1), targets=[0] * 6 + [1] * 6)
    test = SimpleNamespace(data=np.array([[0], [12], [6], [13]]), targets=[0, 0, 1, 1])
    splits = pilot.choose_splits(train, test, {"train": 2, "validation": 1, "test": 1}, 2)
    assert {len(v) for v in splits.values()} == {2, 4}
    assert not ({"train:0", "train:6"} & {r[0] for v in splits.values() for r in v})
    splits["validation"].append(splits["train"][0])
    with pytest.raises(ValueError, match="non-disjoint"):
        pilot.check_splits(splits)


def test_train_loader_never_opens_test_file(tmp_path, monkeypatch):
    source = tmp_path / "cifar-100-python"
    source.mkdir()
    train = source / "train"
    train.write_bytes(pickle.dumps({"data": np.zeros((1, 3072), np.uint8), "fine_labels": [2]}))
    with train.open("rb") as f:
        md5 = pilot.digest_stream(f, "md5")
    monkeypatch.setattr(pilot.torchvision.datasets.CIFAR100, "train_list", [["train", md5]])
    assert pilot.load_cifar(tmp_path, train=True).targets == [2]
    assert not (source / "test").exists()


def test_train_stage_hands_only_validation_arrays_to_runner(tmp_path, monkeypatch):
    train = SimpleNamespace(data=np.arange(4).reshape(-1, 1), targets=[0, 1, 0, 1])
    rows = [[f"train:{i}", y, pilot.pixel_hash(train.data[i])] for i, y in enumerate(train.targets)]
    cfg = pilot.RunConfig(n_clients=1, num_tasks=2)
    manifest = {"splits": {"train": rows[:2], "validation": rows[2:], "test": [["test:0", 0, "unused"]]},
                "tasks": [[0], [1]], "client_plans": {"0": [[['train:0']], [['train:1']]]},
                "configs": [pilot.asdict(cfg)]}
    monkeypatch.setattr(pilot.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(pilot, "verify_source", lambda root, m, name: None if name == "train" else pytest.fail(name))
    def load(root, *, train=True):
        assert train
        return source
    source = train
    monkeypatch.setattr(pilot, "load_cifar", load)
    def run(config, out, *, log, validation):
        assert validation.stream.test_x[:, 0].tolist() == [2, 3]
        assert validation.stream.train_x[:, 0].tolist() == [0, 1]
        validation.check_partition(0, [np.array([0])])
        validation.on_batch(0, 0, np.array([True, False]))(0, 1, 1)
        assert validation.events[0]["ids"] == ["train:2"]
    monkeypatch.setattr(pilot, "run_single", run)
    pilot.train_runs(tmp_path, tmp_path, manifest)


def test_evaluate_records_consumed_batch_bounds_and_hits():
    class Model(torch.nn.Module):
        n_classes = 3
        def forward(self, x, mask):
            assert mask.tolist() == [True, True, False]
            return torch.tensor([[1., 0., -float("inf")]] * len(x))
    batches = []
    acc = pilot.evaluate(Model(), np.empty((3, 1)), np.array([0, 1, 0]), [0, 1], "cpu",
                         pilot.RunConfig(eval_batch=2), on_batch=lambda *a: batches.append(a))
    assert acc == 2 / 3 and batches == [(0, 2, 1), (2, 3, 1)]


def test_evidence_recomputes_validation_and_rejects_substituted_test_ids(tmp_path):
    cfg = pilot.RunConfig(num_tasks=2)
    manifest = {"configs": [pilot.asdict(cfg)], "tasks": [[0], [1]], "splits": {
        "validation": [["train:4", 0, "a"], ["train:9", 1, "b"]],
        "test": [["test:2", 0, "c"], ["test:3", 1, "d"]],
    }}
    pilot.save_json(tmp_path / "manifest.json", manifest)
    run = tmp_path / cfg.run_id()
    run.mkdir()
    last = run / "last.pth"
    last.write_bytes(b"model bytes for hash checking")
    h = pilot.digest(last)
    batches = [dict(split="validation", task_trained=t, task_evaluated=j,
                    ids=[sid], correct=hits)
               for t, j, sid, hits in [(0, 0, "train:4", 1), (1, 0, "train:4", 0),
                                        (1, 1, "train:9", 1)]]
    pilot.save_json(run / "validation.json", {"config": pilot.asdict(cfg),
                    "checkpoint_sha256": h, "validation_batches": batches,
                    "validation_matrix": [[1., None], [0., 1.]]})
    pilot.save_json(run / "test_started.json", {"checkpoint_sha256": h})
    record = {"split": "test", "accuracy": .5, "batches": [{"ids": ["test:2", "test:4"], "correct": 1}]}
    pilot.save_json(run / "test.json", record)
    with pytest.raises(ValueError, match="identifiers"):
        pilot.verify(tmp_path, manifest)
    (run / "test.json").unlink()
    record["batches"][0]["ids"][1] = "test:3"
    pilot.save_json(run / "test.json", record)
    pilot.verify(tmp_path, manifest)
    rows = pilot.load_json(tmp_path / "verified.json")["runs"]
    assert rows[0]["validation_forgetting"] == 1 and rows[0]["test_accuracy"] == .5
