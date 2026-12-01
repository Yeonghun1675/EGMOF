import os
from pathlib import Path
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader
from lightning.pytorch import Trainer, seed_everything
import lightning as pl
from lightning.pytorch import callbacks as pl_callbacks

from .desc2mof import Scaler, Desc2MOF as Desc2MOFModel
from .mof2desc import MOF2Desc as MOF2DescModel
from .mof2desc.model.dataset import CSVDataset as MOF2DescCSVDataset
from .desc2mof.dataset import CSVDataset as Desc2MOFCSVDataset
from .constants import DEFAULT_DESC2MOF_FEATURE_NAME


def create_desc2mof_dataloaders(
    config: dict,
    scaler: Scaler,
    train_dir: str | Path,
    val_dir: str | Path,
    test_dir: str | Path,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Create desc2mof dataloaders from config.

    Args:
        config: Config dict with max_token_len, batch_size, num_workers
        scaler: Scaler for descriptor normalization
        train_dir: Path to training CSV
        val_dir: Path to validation CSV
        test_dir: Path to test CSV

    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    feature_name_dir = config.get("feature_name_dir", DEFAULT_DESC2MOF_FEATURE_NAME)

    train_data = Desc2MOFCSVDataset(
        train_dir,
        max_len=config.get("max_token_len", 512),
        scaled=True,
        scaler=scaler,
        feature_name_dir=feature_name_dir,
    )
    val_data = Desc2MOFCSVDataset(
        val_dir,
        max_len=config.get("max_token_len", 512),
        scaled=True,
        scaler=scaler,
        feature_name_dir=feature_name_dir,
    )
    test_data = Desc2MOFCSVDataset(
        test_dir,
        max_len=config.get("max_token_len", 512),
        scaled=True,
        scaler=scaler,
        feature_name_dir=feature_name_dir,
    )

    train_loader = DataLoader(
        train_data,
        batch_size=config.get("batch_size", 256),
        num_workers=config.get("num_workers", 4),
        shuffle=True,
    )
    val_loader = DataLoader(
        val_data,
        batch_size=config.get("batch_size", 256),
        num_workers=config.get("num_workers", 4),
        shuffle=False,
    )
    test_loader = DataLoader(
        test_data,
        batch_size=config.get("batch_size", 256),
        num_workers=config.get("num_workers", 4),
        shuffle=False,
    )

    return train_loader, val_loader, test_loader


def create_mof2desc_dataloaders(
    config: dict,
    scaler: Scaler,
    train_dir: str | Path,
    valid_dir: str | Path,
    test_dir: str | Path,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Create mof2desc dataloaders from config.

    Args:
        config: Config dict with batch_size, num_workers
        scaler: Scaler for descriptor normalization
        train_dir: Path to training CSV
        valid_dir: Path to validation CSV
        test_dir: Path to test CSV

    Returns:
        Tuple of (train_loader, valid_loader, test_loader)
    """
    feature_name_dir = config.get("feature_name_dir", DEFAULT_DESC2MOF_FEATURE_NAME)

    train_data = MOF2DescCSVDataset(
        train_dir,
        scaled=True,
        scaler=scaler,
        feature_name_dir=feature_name_dir,
    )
    valid_data = MOF2DescCSVDataset(
        valid_dir,
        scaled=True,
        scaler=scaler,
        feature_name_dir=feature_name_dir,
    )
    test_data = MOF2DescCSVDataset(
        test_dir,
        scaled=True,
        scaler=scaler,
        feature_name_dir=feature_name_dir,
    )

    train_loader = DataLoader(
        train_data,
        batch_size=config.get("batch_size", 256),
        num_workers=config.get("num_workers", 4),
        shuffle=True,
    )
    valid_loader = DataLoader(
        valid_data,
        batch_size=config.get("batch_size", 256),
        num_workers=config.get("num_workers", 4),
        shuffle=False,
    )
    test_loader = DataLoader(
        test_data,
        batch_size=config.get("batch_size", 256),
        num_workers=config.get("num_workers", 4),
        shuffle=False,
    )

    return train_loader, valid_loader, test_loader


def train_desc2mof(
    config: dict,
    scaler: Scaler,
    train_dir: str | Path,
    val_dir: str | Path,
    test_dir: str | Path,
    accelerator: str = "gpu",
    devices: int = 1,
    max_epochs: int = 200,
    log_dir: str = "./logs_desc2mof",
    ckpt_dir: str = "./ckpt_desc2mof",
) -> Desc2MOFModel:
    """Train desc2mof model.

    Args:
        config: Config dict
        scaler: Scaler for descriptor normalization
        train_dir: Path to training CSV
        val_dir: Path to validation CSV
        test_dir: Path to test CSV
        accelerator: 'cpu' or 'gpu'
        devices: Number of devices
        max_epochs: Max training epochs
        log_dir: Directory for logs
        ckpt_dir: Directory for checkpoints

    Returns:
        Trained Desc2MOFModel
    """
    seed_everything(config.get("seed", 42), workers=True)

    train_loader, val_loader, test_loader = create_desc2mof_dataloaders(
        config, scaler, train_dir, val_dir, test_dir
    )

    os.makedirs(ckpt_dir, exist_ok=True)
    checkpoint_callback = pl.callbacks.ModelCheckpoint(
        dirpath=ckpt_dir,
        verbose=True,
        save_last=True,
        save_top_k=1,
        monitor="val/avg_val_loss",
        mode="min",
    )
    lr_callback = pl.callbacks.LearningRateMonitor()
    callbacks = [checkpoint_callback, lr_callback]

    os.makedirs(log_dir, exist_ok=True)
    logger = pl.loggers.TensorBoardLogger(log_dir, name=f"desc2mof")

    strategy = "ddp_find_unused_parameters_true"

    trainer = Trainer(
        accelerator=accelerator,
        devices=devices,
        num_nodes=config.get("num_nodes", 1),
        max_epochs=max_epochs,
        logger=logger,
        benchmark=True,
        strategy=strategy,
        log_every_n_steps=10,
        callbacks=callbacks,
    )

    model = Desc2MOFModel(config)
    trainer.fit(model, train_loader, val_loader)

    return model


def train_mof2desc(
    config: dict,
    scaler: Scaler,
    train_dir: str | Path,
    valid_dir: str | Path,
    test_dir: str | Path,
    accelerator: str = "gpu",
    devices: int = 1,
    max_epochs: int = 500,
    log_dir: str = "./logs_mof2desc",
    ckpt_dir: str = "./ckpt_mof2desc",
) -> MOF2DescModel:
    """Train mof2desc model.

    Args:
        config: Config dict
        scaler: Scaler for descriptor normalization
        train_dir: Path to training CSV
        valid_dir: Path to validation CSV
        test_dir: Path to test CSV
        accelerator: 'cpu' or 'gpu'
        devices: Number of devices
        max_epochs: Max training epochs
        log_dir: Directory for logs
        ckpt_dir: Directory for checkpoints

    Returns:
        Trained MOF2DescModel
    """
    seed_everything(config.get("seed", 42), workers=True)

    train_loader, valid_loader, test_loader = create_mof2desc_dataloaders(
        config, scaler, train_dir, valid_dir, test_dir
    )

    os.makedirs(ckpt_dir, exist_ok=True)
    checkpoint_callback = pl.callbacks.ModelCheckpoint(
        dirpath=ckpt_dir,
        verbose=True,
        save_last=True,
        save_top_k=1,
        monitor="val/avg_val_loss",
        mode="min",
    )
    lr_callback = pl.callbacks.LearningRateMonitor()
    callbacks = [checkpoint_callback, lr_callback]

    os.makedirs(log_dir, exist_ok=True)
    logger = pl.loggers.TensorBoardLogger(log_dir, name=f"mof2desc")

    strategy = "ddp_find_unused_parameters_true"

    trainer = Trainer(
        accelerator=accelerator,
        devices=devices,
        num_nodes=config.get("num_nodes", 1),
        max_epochs=max_epochs,
        logger=logger,
        benchmark=True,
        strategy=strategy,
        log_every_n_steps=10,
        callbacks=callbacks,
    )

    model = MOF2DescModel(config, scaler)
    trainer.fit(model, train_loader, valid_loader)

    return model


def _evaluate_regression_split(
    model,
    scaler: Scaler,
    df: pd.DataFrame,
    descriptor_names: list[str],
    target_col: str,
) -> dict[str, float]:
    """Compute R2, MAE, and RMSE on a dataframe split in original target scale."""
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    x_split = df[descriptor_names].to_numpy(dtype=np.float64)
    y_split = df[target_col].to_numpy(dtype=np.float64)
    y_pred_scaled = model.predict(scaler.encode(x_split))
    y_pred = scaler.decode_target(y_pred_scaled)

    return {
        "r2": float(r2_score(y_split, y_pred)),
        "mae": float(mean_absolute_error(y_split, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_split, y_pred))),
    }


def train_sk_model(
    train_data_path: str | Path,
    val_data_path: str | Path | None = None,
    test_data_path: str | Path | None = None,
    target_col: str = "target_property",
    scaler_type: str = "standard",
    save_model_path: str | Path | None = None,
    save_config_path: str | Path | None = None,
    descriptor_names_path: str | Path | None = None,
    n_estimators: int = 100,
    random_state: int = 42,
    n_jobs: int = -1,
    **rf_kwargs,
) -> dict:
    """Train a RandomForestRegressor on 183 MOF descriptors and fit a Scaler.

    Args:
        train_data_path: Path to training CSV containing ``target_col`` + 183 descriptors.
        val_data_path: Optional path to validation CSV.
        test_data_path: Optional path to test CSV.
        target_col: Target property column name (default: ``'target_property'``).
        scaler_type: ``'standard'`` or ``'minmax'``.
        save_model_path: Optional output path for ``joblib.dump`` (``.pkl``).
        save_config_path: Optional YAML path to write/update ``feature_importances`` and ``scaler_value``.
        descriptor_names_path: Optional JSON path listing descriptor columns.
        n_estimators: Number of trees in RandomForestRegressor.
        random_state: Random seed for RandomForestRegressor.
        n_jobs: Number of parallel jobs for RandomForestRegressor.
        **rf_kwargs: Additional keyword arguments passed to ``RandomForestRegressor``.

    Returns:
        Dict containing ``model``, ``scaler``, ``feature_importances``, ``scaler_value``,
        ``metrics``, ``model_path``, and ``config_path``.
    """
    import json
    import joblib
    import yaml
    from sklearn.ensemble import RandomForestRegressor

    if descriptor_names_path is None:
        descriptor_names_path = Path(__file__).resolve().parent / "data" / "descriptor_name.json"
    else:
        descriptor_names_path = Path(descriptor_names_path)

    with open(descriptor_names_path, "r") as f:
        descriptor_names: list[str] = json.load(f)

    train_df = pd.read_csv(train_data_path)
    required_cols = set(descriptor_names) | {target_col}
    missing = required_cols - set(train_df.columns)
    if missing:
        raise ValueError(f"Training CSV missing required columns: {sorted(missing)[:10]}")

    x_train = train_df[descriptor_names].to_numpy(dtype=np.float64)
    y_train = train_df[target_col].to_numpy(dtype=np.float64)

    if scaler_type == "standard":
        mean = x_train.mean(axis=0)
        std = x_train.std(axis=0)
        target_mean = float(y_train.mean())
        target_std = float(y_train.std())
    elif scaler_type == "minmax":
        mean = x_train.min(axis=0)
        std = x_train.max(axis=0) - mean
        target_mean = float(y_train.min())
        target_std = float(y_train.max() - target_mean)
    else:
        raise ValueError(f"Unsupported scaler_type: {scaler_type!r}. Expected 'standard' or 'minmax'.")

    scaler = Scaler(mean, std, target_mean, target_std)
    scaler_value = {
        "mean": [float(v) for v in mean],
        "std": [float(v) for v in std],
        "target_mean": float(target_mean),
        "target_std": float(target_std),
    }

    x_train_scaled = scaler.encode(x_train)
    y_train_scaled = scaler.encode_target(y_train)

    model = RandomForestRegressor(
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=n_jobs,
        **rf_kwargs,
    )
    model.fit(x_train_scaled, y_train_scaled)

    metrics = {
        "train": _evaluate_regression_split(model, scaler, train_df, descriptor_names, target_col)
    }
    if val_data_path is not None:
        val_df = pd.read_csv(val_data_path)
        metrics["val"] = _evaluate_regression_split(model, scaler, val_df, descriptor_names, target_col)
    if test_data_path is not None:
        test_df = pd.read_csv(test_data_path)
        metrics["test"] = _evaluate_regression_split(model, scaler, test_df, descriptor_names, target_col)

    feature_importances = model.feature_importances_.tolist()

    saved_model_path: str | None = None
    if save_model_path is not None:
        save_model_path = Path(save_model_path)
        save_model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, save_model_path)
        saved_model_path = str(save_model_path)

    saved_config_path: str | None = None
    if save_config_path is not None:
        save_config_path = Path(save_config_path)
        save_config_path.parent.mkdir(parents=True, exist_ok=True)
        cfg: dict = {}
        if save_config_path.exists():
            with open(save_config_path, "r") as f:
                loaded = yaml.safe_load(f)
                if isinstance(loaded, dict):
                    cfg = loaded
        cfg["feature_importances"] = feature_importances
        cfg["scaler_value"] = scaler_value
        with open(save_config_path, "w") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)
        saved_config_path = str(save_config_path)

    return {
        "model": model,
        "scaler": scaler,
        "feature_importances": feature_importances,
        "scaler_value": scaler_value,
        "metrics": metrics,
        "model_path": saved_model_path,
        "config_path": saved_config_path,
    }
