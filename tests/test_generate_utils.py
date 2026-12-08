from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from egmof.builder import make_bbs
from egmof.descriptors import get_all_descriptors as gad


def test_get_xtb_download_info_platform_check(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(make_bbs.platform, "system", lambda: "Linux")
    monkeypatch.setattr(make_bbs.platform, "machine", lambda: "x86_64")
    url, archive = make_bbs.get_xtb_download_info()
    assert "linux-x86_64" in url
    assert archive.endswith(".tar.xz")

    monkeypatch.setattr(make_bbs.platform, "system", lambda: "Windows")
    monkeypatch.setattr(make_bbs.platform, "machine", lambda: "AMD64")
    with pytest.raises(RuntimeError, match="Unsupported OS/architecture"):
        make_bbs.get_xtb_download_info()


def test_make_bb_mocked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ok_bad, name_bad = make_bbs.make_bb("[C][Lr]", str(tmp_path), engine="mmff")
    assert (ok_bad, name_bad) == (False, "")

    calls: list[tuple[str, str]] = []

    def fake_decode(selfies_str: str, run_dir: str, out_xyz_name: str, **_kwargs) -> str:
        calls.append((selfies_str, out_xyz_name))
        out_path = Path(run_dir) / out_xyz_name
        out_path.write_text("1\n\nC 0 0 0\n", encoding="utf-8")
        return str(out_path)

    monkeypatch.setattr(make_bbs, "decode_selfies_to_xyz_opt", fake_decode)

    ok_e, name_e = make_bbs.make_bb("[Lr][C][Lr]", str(tmp_path), engine="mmff")
    assert (ok_e, name_e) == (True, "Gen_E1")

    ok_n, name_n = make_bbs.make_bb("[Lr][C]([Lr])[Lr]", str(tmp_path), engine="mmff")
    assert (ok_n, name_n) == (True, "Gen_N1")
    assert len(calls) == 2


def test_cif_to_zeo_stages_in_workdir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cif_dir = tmp_path / "cifs"
    work_dir = tmp_path / "work"
    cif_dir.mkdir()
    cif_path = cif_dir / "sample.cif"
    cif_path.write_text("data_sample\n", encoding="utf-8")

    def fake_run(cmd, **_kwargs):
        staged = Path(cmd[-1])
        assert staged.parent == work_dir.resolve()
        if "-sa" in cmd:
            staged.with_suffix(".sa").write_text(
                "@ sample.sa Unitcell_volume: 1000.0 Density: 1.2 ASA_A^2: 250.0\n",
                encoding="utf-8",
            )
        elif "-vol" in cmd:
            staged.with_suffix(".vol").write_text(
                "@ sample.vol AV_Volume_fraction: 0.45\n",
                encoding="utf-8",
            )
        elif "-res" in cmd:
            staged.with_suffix(".res").write_text(
                f"{staged} 10.0 5.0 8.0\n",
                encoding="utf-8",
            )
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(gad.subprocess, "run", fake_run)

    sa, pv, res = gad.cif_to_zeo(str(cif_path), "network", str(work_dir))

    assert sa["sample"]["sa"] == "250.0"
    assert pv["sample"]["vf"] == "0.45"
    assert res["sample"]["di"] == "10.0"
    assert not (cif_dir / "sample.sa").exists()
    assert not (cif_dir / "sample.vol").exists()
    assert not (cif_dir / "sample.res").exists()
