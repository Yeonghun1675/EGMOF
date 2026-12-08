from __future__ import annotations

from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = REPO_ROOT / "config"


def test_no_hardcoded_author_paths_in_configs() -> None:
    yaml_files = sorted(CONFIG_DIR.rglob("*.yaml"))
    assert yaml_files, "Expected YAML config files under config/"

    offenders: list[str] = []
    for cfg_path in yaml_files:
        text = cfg_path.read_text(encoding="utf-8")
        if "/home/users/" in text or "/home/dudgns1675/" in text:
            offenders.append(str(cfg_path.relative_to(REPO_ROOT)))

    assert offenders == [], f"Hardcoded author paths found in: {offenders}"


def test_dataset_configs_remain_valid_yaml_with_scaler() -> None:
    for subdir in ("h2uptake", "various_dataset"):
        files = sorted((CONFIG_DIR / subdir).glob("*.yaml"))
        assert files
        for cfg_path in files:
            data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
            assert isinstance(data, dict)
            assert "scaler_value" in data
            assert str(data["path"]).startswith("data/")
