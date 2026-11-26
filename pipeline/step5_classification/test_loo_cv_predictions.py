"""Unit test for the ``--save-predictions`` path in ``paper/analyses/step6_loo_cv.py``.

Guards the shape + schema of the pooled-predictions DataFrame that
fig3 panel A reads. Runs on sklearn-capable environments only (the
Docker analysis image / CI's matrix); bare Windows skips.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sklearn = pytest.importorskip("sklearn")
import numpy as np
import pandas as pd

SCRIPTS_DIR = (Path(__file__).resolve().parents[2] / "paper/analyses/step6_loo_cv.py").parent
sys.path.insert(0, str(SCRIPTS_DIR))

from step6_loo_cv import loo_cv  # noqa: E402


FEATURES = ["bone_surface_dist_um", "area_px2", "circularity",
            "bbox_eccentricity"]


def _make_synthetic_df(n_per_donor: int = 40, n_donors: int = 5,
                       seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = n_per_donor * n_donors
    donors = np.repeat([f"BONE_{d}" for d in range(1, n_donors + 1)],
                       n_per_donor)
    slides = np.array([f"{d}_1_1" for d in donors])
    # Generate a separable signal so the fitted classifier doesn't
    # produce degenerate probabilities.
    base = rng.normal(size=n)
    labels = np.where(base > 0, "osteoblast", "osteocyte")
    return pd.DataFrame({
        "slide_id": slides,
        "donor_id": donors,
        "gt_label": labels,
        "bone_surface_dist_um": base + rng.normal(scale=0.3, size=n),
        "area_px2": rng.normal(size=n),
        "circularity": rng.normal(size=n),
        "bbox_eccentricity": rng.normal(size=n),
    })


def test_loo_cv_single_return_unchanged():
    """Default (no collect_predictions) returns a single DataFrame."""
    df = _make_synthetic_df()
    out = loo_cv(df, FEATURES, standardize=True, seed=42, model="logistic")
    assert isinstance(out, pd.DataFrame)
    assert set(out.columns) == {
        "held_out_donor", "n_train", "n_test", "auc", "balanced_acc",
    }
    assert len(out) == df["donor_id"].nunique()


def test_loo_cv_collect_predictions_shape_and_schema():
    """collect_predictions=True returns (fold_df, pred_df) with pooled rows."""
    df = _make_synthetic_df()
    fold_df, pred_df = loo_cv(
        df, FEATURES, standardize=True, seed=42, model="logistic",
        collect_predictions=True,
    )
    # Pooled predictions cover every nucleus exactly once.
    assert len(pred_df) == len(df)
    assert list(pred_df["row_idx"].sort_values()) == list(range(len(df)))

    expected_cols = {"donor_id", "slide_id", "row_idx", "y_true", "y_prob"}
    assert expected_cols.issubset(pred_df.columns)

    # Probabilities in [0,1]; labels in {0,1}.
    assert pred_df["y_prob"].between(0.0, 1.0).all()
    assert set(pred_df["y_true"].unique()).issubset({0, 1})

    # Each donor's rows map to that donor's held-out fold — sanity check
    # that the pooled frame respects fold identity.
    for donor, g in pred_df.groupby("donor_id"):
        donor_rows = df.index[df["donor_id"] == donor].to_numpy()
        assert set(g["row_idx"]) == set(donor_rows)


def test_loo_cv_collect_predictions_slide_id_optional():
    """If slide_id is absent from the input, pred_df still builds."""
    df = _make_synthetic_df().drop(columns=["slide_id"])
    fold_df, pred_df = loo_cv(
        df, FEATURES, standardize=True, seed=42, model="logistic",
        collect_predictions=True,
    )
    assert "slide_id" not in pred_df.columns
    assert len(pred_df) == len(df)
