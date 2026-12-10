"""Packaging and module export verification tests."""

from __future__ import annotations

from pathlib import Path
import tomllib

from setuptools import build_meta

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_pyproject_dependencies_and_setuptools_metadata_build(tmp_path, monkeypatch):
    """Verifies pyproject.toml declares required runtime deps and builds wheel metadata cleanly."""
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    deps = [d.lower() for d in pyproject["project"]["dependencies"]]

    assert any(d.startswith("requests") for d in deps)
    assert any(d.startswith("pillow") for d in deps)
    assert any(d.startswith("numpy") for d in deps)
    assert not any(d.startswith("pypdf") for d in deps)
    assert not any(d.startswith("pyyaml") for d in deps)

    monkeypatch.chdir(REPO_ROOT)
    dist_info = build_meta.prepare_metadata_for_build_wheel(str(tmp_path))
    dist_info_dir = tmp_path / dist_info
    assert dist_info_dir.is_dir()

    top_level = (dist_info_dir / "top_level.txt").read_text(encoding="utf-8").splitlines()
    assert top_level == ["pdf_consensus_evaluator"]


def test_comb_filter_packaged_and_backward_compatible_shim():
    from pdf_consensus_evaluator import comb_filter as pkg_cf
    from utils import comb_filter as shim_cf

    for name in (
        "load_image",
        "crop_field_roi",
        "suppress_vertical_ticks",
        "suppress_comb_lines",
        "auto_detect_comb_rois",
        "prepare_crop_payload",
    ):
        assert getattr(shim_cf, name) is getattr(pkg_cf, name)
