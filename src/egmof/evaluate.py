from __future__ import annotations

from typing import Any, Iterable, Optional, Sequence

import numpy as np
import pandas as pd


def compute_validity_rate(
    valid_mask: Optional[Sequence[bool] | np.ndarray] = None,
    generated_tokens: Optional[Sequence[Sequence[int]]] = None,
) -> float:
    """Compute structural validity rate in [0.0, 1.0].

    Args:
        valid_mask: Boolean sequence indicating whether each sample is valid.
        generated_tokens: Token ID sequences evaluated with ``desc2mof.utils.is_valid``.

    Returns:
        Fraction of valid samples, or 0.0 if empty.
    """
    if valid_mask is None:
        if generated_tokens is None:
            raise ValueError("Either valid_mask or generated_tokens must be provided.")
        if len(generated_tokens) == 0:
            return 0.0
        from .desc2mof import SEP_TOKEN
        from .desc2mof.utils import is_valid

        valid_mask, _ = is_valid(list(generated_tokens), SEP_TOKEN_ID=SEP_TOKEN)

    arr = np.asarray(valid_mask, dtype=bool)
    if arr.size == 0:
        return 0.0
    return float(arr.mean())


def compute_uniqueness(mof_names: Sequence[str]) -> float:
    """Compute fraction of unique MOF names among generated samples."""
    if len(mof_names) == 0:
        return 0.0
    return float(len(set(mof_names)) / len(mof_names))


def compute_novelty(
    mof_names: Sequence[str],
    reference_names: Iterable[str],
) -> float:
    """Compute fraction of generated MOF names absent from ``reference_names``."""
    if len(mof_names) == 0:
        return 0.0
    ref_set = set(reference_names)
    novel_count = sum(1 for name in mof_names if name not in ref_set)
    return float(novel_count / len(mof_names))


def compute_wmse_stats(
    wmse_values: Sequence[float] | np.ndarray,
) -> dict[str, Optional[float]]:
    """Compute summary statistics (mean, std, median, min, max) for WMSE values."""
    arr = np.asarray(wmse_values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {
            "count": 0,
            "mean": None,
            "std": None,
            "median": None,
            "min": None,
            "max": None,
        }
    return {
        "count": int(arr.size),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "median": float(np.median(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def compute_property_metrics(
    pred_values: Sequence[float] | np.ndarray,
    target_values: float | Sequence[float] | np.ndarray,
    target_std: Optional[float] = None,
) -> dict[str, Optional[float]]:
    """Compute property prediction MAE, RMSE, and +-1 std hit rate."""
    preds = np.asarray(pred_values, dtype=float)
    if np.ndim(target_values) == 0:
        targets = np.full_like(preds, float(target_values), dtype=float)
    else:
        targets = np.asarray(target_values, dtype=float)

    if preds.shape != targets.shape:
        raise ValueError(
            f"Shape mismatch between pred_values {preds.shape} and target_values {targets.shape}."
        )

    valid = np.isfinite(preds) & np.isfinite(targets)
    preds = preds[valid]
    targets = targets[valid]

    if preds.size == 0:
        return {
            "count": 0,
            "mae": None,
            "rmse": None,
            "hit_rate_within_1std": None,
        }

    abs_err = np.abs(preds - targets)
    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(abs_err**2)))

    hit_rate: Optional[float] = None
    if target_std is not None:
        if target_std < 0:
            raise ValueError(f"target_std must be non-negative, got {target_std}")
        hit_rate = float(np.mean(abs_err <= target_std))

    return {
        "count": int(preds.size),
        "mae": mae,
        "rmse": rmse,
        "hit_rate_within_1std": hit_rate,
    }


def evaluate_generated_mofs(
    generated_df: Optional[pd.DataFrame] = None,
    *,
    mof_names: Optional[Sequence[str]] = None,
    valid_mask: Optional[Sequence[bool] | np.ndarray] = None,
    generated_tokens: Optional[Sequence[Sequence[int]]] = None,
    reference_names: Optional[Iterable[str]] = None,
    wmse_values: Optional[Sequence[float] | np.ndarray] = None,
    pred_values: Optional[Sequence[float] | np.ndarray] = None,
    target_values: Optional[float | Sequence[float] | np.ndarray] = None,
    target_std: Optional[float] = None,
    total_attempted: Optional[int] = None,
) -> dict[str, Any]:
    """Run closed-loop evaluation on generated MOFs.

    Computes structural validity rate, uniqueness, novelty (vs reference MOF
    names), WMSE summary statistics, and optional property MAE / hit rate
    within +-1 std.
    """
    if generated_df is not None:
        if mof_names is None and "filename" in generated_df.columns:
            mof_names = generated_df["filename"].astype(str).tolist()
        if wmse_values is None and "wmse" in generated_df.columns:
            wmse_values = generated_df["wmse"].to_numpy()
        if pred_values is None and "pred_value" in generated_df.columns:
            pred_values = generated_df["pred_value"].to_numpy()
        if valid_mask is None and "valid" in generated_df.columns:
            valid_mask = generated_df["valid"].to_numpy(dtype=bool)

    names_list = list(mof_names) if mof_names is not None else []

    if valid_mask is not None or generated_tokens is not None:
        validity_rate = compute_validity_rate(
            valid_mask=valid_mask, generated_tokens=generated_tokens
        )
    elif total_attempted is not None and total_attempted > 0:
        validity_rate = float(len(names_list) / total_attempted)
    else:
        validity_rate = 1.0 if len(names_list) > 0 else 0.0

    if valid_mask is not None and len(names_list) == len(valid_mask):
        mask_arr = np.asarray(valid_mask, dtype=bool)
        valid_names = [name for name, ok in zip(names_list, mask_arr) if ok]
    else:
        valid_names = names_list

    uniqueness = compute_uniqueness(valid_names)
    novelty = (
        compute_novelty(valid_names, reference_names)
        if reference_names is not None
        else None
    )
    wmse_stats = compute_wmse_stats(wmse_values) if wmse_values is not None else None
    property_metrics = (
        compute_property_metrics(pred_values, target_values, target_std=target_std)
        if pred_values is not None and target_values is not None
        else None
    )

    return {
        "num_total": int(total_attempted)
        if total_attempted is not None
        else (len(valid_mask) if valid_mask is not None else len(names_list)),
        "num_valid": len(valid_names),
        "num_unique": len(set(valid_names)),
        "validity_rate": validity_rate,
        "uniqueness": uniqueness,
        "novelty": novelty,
        "wmse": wmse_stats,
        "property": property_metrics,
    }
