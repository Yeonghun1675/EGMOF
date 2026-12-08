from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from lightning.pytorch.loggers import CSVLogger
from omegaconf import OmegaConf

from egmof.data.dataset import DESCRIPTOR_NAME, CSVDataset, JsonSplitDataset
from egmof.prop2desc.scheduler import BetaScheduler
from egmof.prop2desc.train import _build_datamodule, _build_loggers
from egmof.prop2desc.utils import Scaler


def test_beta_scheduler_linear_and_cosine() -> None:
    sched_lin = BetaScheduler(timestep=10, scheduler_mode="linear")
    assert sched_lin.betas.shape == (11,)
    assert sched_lin.betas[0].item() == 0.0
    assert torch.all(sched_lin.alphas_cumprod[1:] > 0)

    sched_cos = BetaScheduler(timestep=10, scheduler_mode="cosine")
    assert sched_cos.betas.shape == (11,)

    x0 = torch.randn(2, 1, 183)
    t = torch.tensor([1, 5])
    noise = torch.randn_like(x0)
    xt = sched_lin.q_sample(x0, t, noise)
    assert xt.shape == x0.shape

    with pytest.raises(ValueError, match="unknown beta schedule"):
        BetaScheduler(timestep=10, scheduler_mode="invalid")


def test_scaler_standard_and_minmax_roundtrip() -> None:
    d = 4
    std_scaler = Scaler(
        mode="standard",
        mean=[1.0] * d,
        std=[2.0] * d,
        target_mean=10.0,
        target_std=5.0,
    )
    x = torch.tensor([[1.0, 3.0, -1.0, 5.0]])
    y = torch.tensor([[15.0]])
    sx, sy = std_scaler.encode(x, y)
    rx, ry = std_scaler.decode(sx, sy)
    assert torch.allclose(rx, x, atol=1e-5)
    assert torch.allclose(ry, y, atol=1e-5)

    x_np = np.array([[1.0, 3.0, -1.0, 5.0]], dtype=np.float32)
    assert np.allclose(std_scaler.decode(std_scaler.encode(x_np)), x_np, atol=1e-5)

    mm_scaler = Scaler(
        mode="minmax",
        min=[0.0] * d,
        max=[10.0] * d,
        target_min=0.0,
        target_max=100.0,
    )
    sx2, sy2 = mm_scaler.encode(x, y)
    rx2, ry2 = mm_scaler.decode(sx2, sy2)
    assert torch.allclose(rx2, x, atol=1e-4)
    assert torch.allclose(ry2, y, atol=1e-4)


def _make_synthetic_df(n_rows: int = 3) -> pd.DataFrame:
    data = {name: np.linspace(0.1, 1.0, n_rows) + i * 0.01 for i, name in enumerate(DESCRIPTOR_NAME)}
    data["filename"] = [f"mof_{i}" for i in range(n_rows)]
    data["target"] = [float(i) for i in range(n_rows)]
    return pd.DataFrame(data)


def test_csv_and_json_datasets(tmp_path: Path) -> None:
    df = _make_synthetic_df(3)
    df.to_csv(tmp_path / "train.csv", index=False)

    csv_ds = CSVDataset(direc=tmp_path, split="train", target="target")
    assert len(csv_ds) == 3
    x, y = csv_ds[1]
    assert x.shape == (len(DESCRIPTOR_NAME),)
    assert y == 1.0

    bx, by = CSVDataset.collate([csv_ds[0], csv_ds[1]])
    assert bx.shape == (2, len(DESCRIPTOR_NAME))
    assert by.shape == (2, 1)

    stats = csv_ds.get_mean_and_std()
    assert len(stats["mean"]) == len(DESCRIPTOR_NAME)
    assert stats["target_mean"] == pytest.approx(1.0)

    df.to_csv(tmp_path / "total.csv", index=False)
    split_json = {"mof_0": 2.5, "mof_2": 7.5}
    (tmp_path / "train.json").write_text(json.dumps(split_json), encoding="utf-8")

    json_ds = JsonSplitDataset(direc=tmp_path, split="train", target="target")
    assert len(json_ds) == 2
    jx, jy = json_ds[0]
    assert jx.shape == (len(DESCRIPTOR_NAME),)
    assert jy == 2.5


def test_prop2desc_train_helpers_path_csv_and_no_wandb(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    df = _make_synthetic_df(2)
    df.to_csv(tmp_path / "train.csv", index=False)

    called = {"ensure": False}

    def fake_ensure(_path: str | Path) -> None:
        called["ensure"] = True

    monkeypatch.setattr("egmof.prop2desc.train._ensure_total_csv", fake_ensure)

    cfg = OmegaConf.create(
        {
            "logger": {"project": "EGMOF", "exp_name": None, "log_dir": str(tmp_path / "logs"), "use_wandb": False},
            "datamodule": {
                "path": str(tmp_path),
                "target": "target",
                "task": None,
                "dataset_cls": "csv",
                "batch_size": 2,
                "num_workers": 0,
            },
        }
    )
    dm = _build_datamodule(cfg, data_path=None, task=None)
    assert called["ensure"] is False
    assert dm.target == "target"

    class _DummyTBLogger:
        def __init__(self, save_dir, name):
            self.save_dir = save_dir
            self.name = name
            self.version = 0

    monkeypatch.setattr("egmof.prop2desc.train.TensorBoardLogger", _DummyTBLogger)

    loggers = _build_loggers(cfg)
    assert any(isinstance(lg, _DummyTBLogger) for lg in loggers)
    assert any(isinstance(lg, CSVLogger) for lg in loggers)
    assert not any(type(lg).__name__ == "WandbLogger" for lg in loggers)
