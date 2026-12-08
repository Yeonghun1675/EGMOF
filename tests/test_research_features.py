from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

# Allow importing `egmof` in lightweight test environments without optional CIF/chem packages.
def _stub_if_missing(root_pkg: str, submodules: list[str]) -> None:
    if root_pkg in sys.modules or importlib.util.find_spec(root_pkg) is not None:
        return
    for mod_name in submodules:
        stub = types.ModuleType(mod_name)
        stub.__path__ = []
        if mod_name == "pymatgen.io.cif":
            stub.CifParser = object
        elif mod_name == "molSimplify.Informatics.MOF.MOF_descriptors":
            stub.get_MOF_descriptors = lambda *a, **kw: None
        sys.modules[mod_name] = stub
    for mod_name in submodules:
        if "." in mod_name:
            parent, child = mod_name.rsplit(".", 1)
            setattr(sys.modules[parent], child, sys.modules[mod_name])


_stub_if_missing("requests", ["requests"])
_stub_if_missing("pymatgen", ["pymatgen", "pymatgen.io", "pymatgen.io.cif"])
_stub_if_missing(
    "molSimplify",
    [
        "molSimplify",
        "molSimplify.Informatics",
        "molSimplify.Informatics.MOF",
        "molSimplify.Informatics.MOF.MOF_descriptors",
    ],
)

import joblib
import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from egmof import EGMOF
from egmof.desc2mof.dataset import (
    EOS_TOKEN,
    MOF_ENCODE_DICT,
    PAD_TOKEN,
    SEP_TOKEN,
    SOS_TOKEN,
)
from egmof.desc2mof.model import Desc2MOF, cal_combination_loss
from egmof.desc2mof.utils import bb_cn_dict, topo_cn_dict
from egmof.evaluate import (
    compute_novelty,
    compute_property_metrics,
    compute_uniqueness,
    compute_validity_rate,
    compute_wmse_stats,
    evaluate_generated_mofs,
)
from egmof.generate import sk_predict
from egmof.train import train_sk_model
from egmof.utils import _load_sk_scaler


DESCRIPTOR_JSON = (
    Path(__file__).resolve().parents[1] / "src" / "egmof" / "data" / "descriptor_name.json"
)


def _make_synthetic_descriptor_csv(
    path: Path, n_rows: int, seed: int, descriptor_names: list[str]
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.normal(loc=2.0, scale=1.5, size=(n_rows, len(descriptor_names)))
    # Deterministic target depending on first 3 descriptors + small noise
    y = 3.0 * x[:, 0] - 1.5 * x[:, 1] + 0.8 * x[:, 2] + rng.normal(0.0, 0.05, size=n_rows)
    df = pd.DataFrame(x, columns=descriptor_names)
    df["target_property"] = y
    df.to_csv(path, index=False)
    return df


def _make_desc2mof_config(alpha: float = 0.1) -> dict:
    return {
        "feature_size": 183,
        "hid_dim": 32,
        "num_heads": 4,
        "dropout": 0.0,
        "num_layers": 1,
        "topo_size": 1286,
        "metal_node_size": 534,
        "metal_edge_size": 20,
        "selfies_size": 30,
        "cn_size": 11,
        "max_len": 256,
        "max_token_len": 32,
        "learning_rate": 1e-3,
        "warmup_steps": 10,
        "alpha": alpha,
        "temperature": 1.0,
    }


def _build_valid_acs_sequence(seq_len: int = 16) -> tuple[list[int], int, int, int]:
    """Build a valid token sequence for topology 'acs' (node CN=6, 1 edge CN=2)."""
    topo_id = MOF_ENCODE_DICT["acs"]
    node_cns, edge_count = topo_cn_dict[topo_id]
    assert list(node_cns) == [6]
    assert int(edge_count) == 1

    node_id = next(tok for tok, cn in bb_cn_dict.items() if cn == 6)
    wrong_node_id = next(tok for tok, cn in bb_cn_dict.items() if cn == 4)
    edge_id = next(tok for tok, cn in bb_cn_dict.items() if cn == 2)

    cn6_id = MOF_ENCODE_DICT["[CN_6]"]
    cn2_id = MOF_ENCODE_DICT["[CN_2]"]

    seq = [topo_id, cn6_id, node_id, SEP_TOKEN, cn2_id, edge_id, SEP_TOKEN, EOS_TOKEN]
    seq += [PAD_TOKEN] * (seq_len - len(seq))
    return seq, node_id, wrong_node_id, edge_id


def test_train_sk_model_end_to_end(tmp_path: Path):
    with open(DESCRIPTOR_JSON, "r") as f:
        descriptor_names = json.load(f)
    assert len(descriptor_names) == 183

    train_csv = tmp_path / "train.csv"
    val_csv = tmp_path / "val.csv"
    test_csv = tmp_path / "test.csv"
    _make_synthetic_descriptor_csv(train_csv, 80, seed=0, descriptor_names=descriptor_names)
    _make_synthetic_descriptor_csv(val_csv, 20, seed=1, descriptor_names=descriptor_names)
    test_df = _make_synthetic_descriptor_csv(
        test_csv, 20, seed=2, descriptor_names=descriptor_names
    )

    model_path = tmp_path / "rf_model.pkl"
    config_path = tmp_path / "sk_config.yaml"
    config_path.write_text("existing_key: keep_me\n")

    egmof = EGMOF(load_pretrained_modules=False)
    result = egmof.train_sk_model(
        train_data_path=train_csv,
        val_data_path=val_csv,
        test_data_path=test_csv,
        save_model_path=model_path,
        save_config_path=config_path,
        n_estimators=20,
        random_state=42,
        n_jobs=1,
    )

    assert model_path.exists()
    assert config_path.exists()
    assert egmof._sk_model is result["model"]
    assert egmof.sk_model is result["model"]
    assert egmof._sk_scaler is result["scaler"]
    assert egmof._sk_feature_importances == result["feature_importances"]
    assert len(result["feature_importances"]) == 183
    assert pytest.approx(sum(result["feature_importances"]), abs=1e-6) == 1.0

    for split in ("train", "val", "test"):
        assert set(result["metrics"][split].keys()) == {"r2", "mae", "rmse"}
    assert result["metrics"]["test"]["r2"] > 0.5

    # Verify saved YAML preserves existing keys and loads cleanly via _load_sk_scaler
    with open(config_path, "r") as f:
        saved_yaml = yaml.safe_load(f)
    assert saved_yaml["existing_key"] == "keep_me"
    assert len(saved_yaml["feature_importances"]) == 183
    assert set(saved_yaml["scaler_value"].keys()) == {
        "mean",
        "std",
        "target_mean",
        "target_std",
    }

    loaded_model = joblib.load(model_path)
    loaded_scaler, loaded_fi = _load_sk_scaler(config_path)
    assert loaded_fi == result["feature_importances"]

    x_test = test_df[descriptor_names].to_numpy(dtype=np.float64)
    preds = sk_predict(x_test, loaded_model, loaded_scaler)
    assert preds.shape == (20,)
    assert np.isfinite(preds).all()


def test_train_sk_model_minmax_scaler(tmp_path: Path):
    with open(DESCRIPTOR_JSON, "r") as f:
        descriptor_names = json.load(f)

    train_csv = tmp_path / "train_minmax.csv"
    df = _make_synthetic_descriptor_csv(
        train_csv, 40, seed=7, descriptor_names=descriptor_names
    )

    result = train_sk_model(
        train_data_path=train_csv,
        scaler_type="minmax",
        n_estimators=10,
        random_state=42,
        n_jobs=1,
    )
    x = df[descriptor_names].to_numpy(dtype=np.float64)
    scaled = result["scaler"].encode(x)
    assert scaled.min() >= -1e-6
    assert scaled.max() <= 1.0 + 1e-6


def test_cal_combination_loss_zero_and_differentiable():
    model = Desc2MOF(_make_desc2mof_config(alpha=0.1))
    seq, _, wrong_node_id, _ = _build_valid_acs_sequence(seq_len=16)
    target_output = torch.tensor([seq], dtype=torch.long)  # [1, 16]
    vocab_size = model.total_vocab_size

    # 1. Valid distribution: concentrate probability on ground-truth valid tokens
    valid_logits = torch.full((1, 16, vocab_size), -50.0)
    for t, tok in enumerate(seq):
        valid_logits[0, t, tok if tok != PAD_TOKEN else 0] = 50.0
    zero_loss = model.cal_combination_loss(valid_logits, target_output)
    assert zero_loss.item() < 1e-6

    # 2. Invalid token mass at position 2 (node position, expects CN=6, give CN=4)
    invalid_logits = torch.full((1, 16, vocab_size), -50.0)
    for t, tok in enumerate(seq):
        invalid_logits[0, t, tok if tok != PAD_TOKEN else 0] = 50.0
    invalid_logits[0, 2, wrong_node_id] = 60.0  # dominates softmax at t=2
    invalid_logits.requires_grad_(True)

    comb_loss = model.cal_combination_loss(invalid_logits, target_output)
    assert comb_loss.item() > 0.9
    comb_loss.backward()
    assert invalid_logits.grad is not None
    assert invalid_logits.grad.abs().sum().item() > 0.0


def test_desc2mof_training_step_with_and_without_alpha():
    seq, _, _, _ = _build_valid_acs_sequence(seq_len=16)
    inp = [SOS_TOKEN] + seq[:-1]
    desc = torch.randn(2, 183, 1)
    target_input = torch.tensor([inp, inp], dtype=torch.long)
    target_output = torch.tensor([seq, seq], dtype=torch.long)

    logged_alpha = []
    model_with_alpha = Desc2MOF(_make_desc2mof_config(alpha=0.25))
    model_with_alpha.log = lambda name, val, **kwargs: logged_alpha.append(name)
    loss_alpha = model_with_alpha.training_step((desc, target_input, target_output), 0)
    assert loss_alpha.requires_grad
    assert torch.isfinite(loss_alpha)
    assert {"train_ce_loss", "train_comb_loss", "train_loss"}.issubset(set(logged_alpha))

    logged_no_alpha = []
    model_no_alpha = Desc2MOF(_make_desc2mof_config(alpha=0.0))
    model_no_alpha.log = lambda name, val, **kwargs: logged_no_alpha.append(name)
    loss_no_alpha = model_no_alpha.training_step((desc, target_input, target_output), 0)
    assert loss_no_alpha.requires_grad
    assert "train_loss" in logged_no_alpha
    assert "train_comb_loss" not in logged_no_alpha


def test_evaluate_metrics():
    seq, _, wrong_node_id, _ = _build_valid_acs_sequence(seq_len=16)
    invalid_seq = list(seq)
    invalid_seq[2] = wrong_node_id  # CN mismatch

    token_validity = compute_validity_rate(generated_tokens=[seq, invalid_seq])
    assert pytest.approx(token_validity) == 0.5

    assert compute_uniqueness(["mof_a", "mof_b", "mof_a"]) == pytest.approx(2 / 3)
    assert compute_novelty(["mof_a", "mof_b", "mof_c"], ["mof_b", "mof_d"]) == pytest.approx(
        2 / 3
    )

    wmse = compute_wmse_stats([0.1, 0.2, 0.3, 0.4])
    assert wmse["mean"] == pytest.approx(0.25)
    assert wmse["median"] == pytest.approx(0.25)
    assert wmse["min"] == pytest.approx(0.1)
    assert wmse["max"] == pytest.approx(0.4)

    prop = compute_property_metrics(
        pred_values=[1.0, 2.0, 4.0],
        target_values=2.0,
        target_std=1.0,
    )
    assert prop["mae"] == pytest.approx(1.0)
    assert prop["hit_rate_within_1std"] == pytest.approx(2 / 3)

    df = pd.DataFrame(
        {
            "filename": ["mof_1", "mof_2", "mof_1"],
            "wmse": [0.1, 0.3, 0.2],
            "pred_value": [5.0, 5.5, 7.0],
        }
    )
    summary = evaluate_generated_mofs(
        df,
        reference_names={"mof_2", "mof_ref"},
        target_values=5.0,
        target_std=1.0,
        total_attempted=4,
    )
    assert summary["validity_rate"] == pytest.approx(0.75)
    assert summary["uniqueness"] == pytest.approx(2 / 3)
    assert summary["novelty"] == pytest.approx(2 / 3)
    assert summary["wmse"]["mean"] == pytest.approx(0.2)
    assert summary["property"]["mae"] == pytest.approx((0.0 + 0.5 + 2.0) / 3)
    assert summary["property"]["hit_rate_within_1std"] == pytest.approx(2 / 3)

    # Empty DataFrame edge case
    empty_summary = evaluate_generated_mofs(
        pd.DataFrame(columns=["filename", "wmse", "pred_value"]),
        reference_names={"mof_ref"},
        target_values=5.0,
        target_std=1.0,
    )
    assert empty_summary["validity_rate"] == 0.0
    assert empty_summary["uniqueness"] == 0.0
    assert empty_summary["novelty"] == 0.0
    assert empty_summary["wmse"]["count"] == 0


def test_standalone_cal_combination_loss_and_config_train(tmp_path: Path):
    seq, _, wrong_node_id, _ = _build_valid_acs_sequence(seq_len=16)
    target_output = torch.tensor([seq], dtype=torch.long)
    vocab_size = len(MOF_ENCODE_DICT)

    valid_logits = torch.full((1, 16, vocab_size), -50.0)
    for t, tok in enumerate(seq):
        valid_logits[0, t, tok if tok != PAD_TOKEN else 0] = 50.0
    assert cal_combination_loss(valid_logits, target_output).item() < 1e-6

    invalid_logits = valid_logits.clone()
    invalid_logits[0, 2, wrong_node_id] = 60.0
    invalid_logits.requires_grad_(True)
    loss = cal_combination_loss(invalid_logits, target_output)
    assert loss.item() > 0.9
    loss.backward()
    assert invalid_logits.grad.abs().sum().item() > 0.0

    # Config-driven EGMOF.train_sk_model with explicit kwarg override
    with open(DESCRIPTOR_JSON, "r") as f:
        descriptor_names = json.load(f)
    train_csv = tmp_path / "train.csv"
    _make_synthetic_descriptor_csv(train_csv, 30, seed=11, descriptor_names=descriptor_names)
    cfg_path = tmp_path / "sk_cfg.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "train_data_path": str(train_csv),
                "n_estimators": 50,
                "random_state": 42,
                "n_jobs": 1,
            }
        )
    )
    egmof = EGMOF(load_pretrained_modules=False)
    res = egmof.train_sk_model(sk_model_config_path=cfg_path, n_estimators=8)
    assert res["model"].n_estimators == 8
    saved_cfg = yaml.safe_load(cfg_path.read_text())
    assert "feature_importances" in saved_cfg
    assert "scaler_value" in saved_cfg
