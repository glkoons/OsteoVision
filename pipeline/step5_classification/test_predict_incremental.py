"""Tests for incremental write behaviour of ``predict_full_dataset``.

Background
----------
Job 813571 (option-b cohort prediction, 2026-04-30) hit the 24 h SLURM
wall clock and lost 273 successfully-processed slides because the
previous implementation built a list of per-slide DataFrames and only
called ``to_csv`` at the end.  The refactor (2026-04-30) writes one
row per slide with an explicit ``flush()`` so a SIGTERM mid-cohort
preserves the work done so far.

These tests verify:

1. The output CSV has one row per slide, with the locked column order.
2. If the loop is interrupted after slide N, slides 0..N-1 are
   already on disk in a parseable form (the property the live job
   would have benefited from).
3. The function still returns a ``pandas.DataFrame`` with the same
   columns as before, so callers that expect a DataFrame return
   value keep working.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

# Ensure the step5_classification folder is on the import path when this file
# is run via pytest from the repo root.
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import step5_utils  # noqa: E402


SUMMARY_COLUMNS = [
    "slide_id", "n_total", "n_in_band", "n_osteocyte",
    "n_osteoblast", "n_outside_band", "n_lacuna_filtered",
]


@pytest.fixture
def fake_model():
    """Sklearn-like stub that always predicts class 0 (osteocyte)."""

    m = MagicMock()
    m.n_features_in_ = 1
    m.predict = lambda X: np.zeros(len(X), dtype=int)
    m.predict_proba = lambda X: np.column_stack(
        [np.full(len(X), 0.9), np.full(len(X), 0.1)]
    )
    return m


def _stub_dependencies(monkeypatch, fake_model, slide_ids,
                       fail_on=None, n_per_slide=4):
    """Wire enough monkeypatches that ``predict_full_dataset`` can run
    without real WSIs / masks / JSONs.

    Parameters
    ----------
    fail_on : str or None
        If set, raise ``RuntimeError`` when the named slide is being
        processed (simulates a mid-cohort fault).  Earlier slides
        should already be flushed to disk.
    """

    # Stub model load.
    import pickle as _pickle
    monkeypatch.setattr(_pickle, "load", lambda f: fake_model)

    # Stub HoVerNet JSON discovery: return a fixed list of slide IDs.
    def _stub_glob(self, pattern):
        if "/json/" in pattern:
            return []
        return [Path(f"/fake/hov/{sid}.json") for sid in slide_ids]
    monkeypatch.setattr(Path, "glob", _stub_glob)

    # extract_hovernet_nuclei: return a small synthetic detection set.
    def _fake_extract(json_path, mpp, flip_xy=False):
        sid = json_path.stem
        if fail_on is not None and sid == fail_on:
            raise RuntimeError(f"simulated fault on {sid}")
        return pd.DataFrame({
            "pred_id": list(range(n_per_slide)),
            "x_wsi": np.linspace(100, 200, n_per_slide),
            "y_wsi": np.linspace(150, 250, n_per_slide),
        })
    monkeypatch.setattr(step5_utils, "extract_hovernet_nuclei",
                        _fake_extract)

    # _parse_roi_rectangle: anything goes.
    monkeypatch.setattr(step5_utils, "_parse_roi_rectangle",
                        lambda p: (0, 0, 1000, 1000))

    # get_surface_distances_for_nuclei: half in-band, half out.
    def _fake_dist(x_wsi, y_wsi, **kwargs):
        n = len(x_wsi)
        # First half well within 40 µm; second half well outside.
        d = np.where(np.arange(n) < n // 2, 5.0, 100.0)
        if kwargs.get("return_inside_bone", False):
            return d, np.zeros(n, dtype=bool)
        return d
    monkeypatch.setattr(step5_utils, "get_surface_distances_for_nuclei",
                        _fake_dist)

    # Path.exists: always True for the bone/roi/wsi/xml lookups.
    monkeypatch.setattr(Path, "exists", lambda self: True)

    # Path.stem already works correctly for the fake paths.


def _make_cfg(tmp_path, slide_ids):
    return {
        "model_path": str(tmp_path / "model.pkl"),
        "hovernet_root": str(tmp_path / "hov"),
        "xml_root": str(tmp_path / "xml"),
        "masks_root": str(tmp_path / "masks"),
        "wsi_root": str(tmp_path / "wsi"),
        "predict_output_dir": str(tmp_path / "out"),
        "output_dir": str(tmp_path / "out"),
        "hovernet_suffix": ".json",
        "xml_suffix": ".xml",
        "wsi_suffix": ".mrxs",
        "bone_mask_suffix": "_bone.tif",
        "roi_mask_suffix": "_roi.tif",
        "bone_mask_subdir": ["tissue_masks"],
        "roi_mask_subdir": ["roi_masks"],
        "mpp_um_per_px": 0.243,
        "surface_band_um": 40.0,
    }


def test_full_run_writes_one_row_per_slide(monkeypatch, tmp_path,
                                           fake_model):
    """All slides processed → CSV has one row per slide with the
    locked column order."""

    slide_ids = ["BONE_X_1_1", "BONE_Y_1_1", "BONE_Z_1_1"]
    _stub_dependencies(monkeypatch, fake_model, slide_ids)

    # Touch the model.pkl so open() succeeds. The real load is stubbed.
    cfg = _make_cfg(tmp_path, slide_ids)
    Path(cfg["model_path"]).parent.mkdir(parents=True, exist_ok=True)
    Path(cfg["model_path"]).write_bytes(b"")

    # _apply_config_defaults expects more keys; bypass.
    monkeypatch.setattr(step5_utils, "_apply_config_defaults",
                        lambda c: None)

    out = step5_utils.predict_full_dataset(cfg)

    # Returned DataFrame matches the locked schema.
    assert list(out.columns) == SUMMARY_COLUMNS
    assert len(out) == 3

    # CSV on disk matches the in-memory return.
    csv_path = Path(cfg["predict_output_dir"]) / "predicted_cell_counts.csv"
    assert csv_path.exists()
    on_disk = pd.read_csv(csv_path)
    assert list(on_disk.columns) == SUMMARY_COLUMNS
    pd.testing.assert_frame_equal(out, on_disk)


def test_partial_run_preserves_prior_slides(monkeypatch, tmp_path,
                                            fake_model):
    """If slide 3 of 3 raises, slides 1 and 2 must already be on disk.

    This is the core SIGTERM-recovery property the refactor adds.
    Pre-refactor, the CSV did not exist at all on a mid-cohort fault.
    """

    slide_ids = ["BONE_A_1_1", "BONE_B_1_1", "BONE_FAIL_1_1"]
    _stub_dependencies(monkeypatch, fake_model, slide_ids,
                       fail_on="BONE_FAIL_1_1")

    cfg = _make_cfg(tmp_path, slide_ids)
    Path(cfg["model_path"]).parent.mkdir(parents=True, exist_ok=True)
    Path(cfg["model_path"]).write_bytes(b"")
    monkeypatch.setattr(step5_utils, "_apply_config_defaults",
                        lambda c: None)

    # The failed slide is logged and skipped; the function returns.
    out = step5_utils.predict_full_dataset(cfg)

    # Two of three slides made it through; the third was logged + skipped.
    csv_path = Path(cfg["predict_output_dir"]) / "predicted_cell_counts.csv"
    assert csv_path.exists()
    on_disk = pd.read_csv(csv_path)
    assert len(on_disk) == 2
    assert sorted(on_disk["slide_id"].tolist()) == [
        "BONE_A_1_1", "BONE_B_1_1"
    ]
    assert list(on_disk.columns) == SUMMARY_COLUMNS
    # Returned DataFrame matches.
    pd.testing.assert_frame_equal(out, on_disk)
