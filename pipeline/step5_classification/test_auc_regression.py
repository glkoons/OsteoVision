"""Regression guardrail: classifier AUC must not degrade below a pinned
baseline once final numbers are in place.

This test is intentionally data-dependent: it only runs when the
production output CSVs exist under ``output/step6/``. In CI (where
those paths don't exist), it skips gracefully.

Update the pinned floors below when a legitimately better classifier
ships, but NEVER lower them without a corresponding manuscript
revision. A tightening failure here means a code change somewhere in
steps 5/6 silently broke the classifier — investigate before merging.
"""
from __future__ import annotations

from pathlib import Path

import pytest


# Pinned floors (full 15-donor cohort run, 2026-04-15).
#
# Numbers as of the initial full-cohort rerun. If a code change pushes
# them up, tighten the floors in this file and document the lift in
# CHANGELOG.md. Never loosen them without a cited reason.
SINGLE_SPLIT_AUC_FLOOR     = 0.86   # classifier_metrics.csv roc_auc
SINGLE_SPLIT_BACC_FLOOR    = 0.80   # classifier_metrics.csv balanced_accuracy
LOO_CV_AUC_FLOOR           = 0.86   # loo_cv_summary.csv mean_auc (RF baseline)
LOO_CV_PERMUTATION_P_CEIL  = 0.01   # loo_cv_summary.csv permutation_p

METRICS_CSV = Path("output/step6/classifier_metrics.csv")
LOO_SUMMARY = Path("output/step6/loo_cv/loo_cv_summary.csv")


def _load_metric_pairs(csv_path: Path) -> dict:
    """Parse a long-form metric/value CSV into a dict."""
    import pandas as pd
    df = pd.read_csv(csv_path)
    return dict(zip(df["metric"], df["value"].astype(float)))


@pytest.mark.skipif(not METRICS_CSV.exists(),
                    reason=f"{METRICS_CSV} not produced on this box")
def test_single_split_auc_at_or_above_floor():
    m = _load_metric_pairs(METRICS_CSV)
    assert m["roc_auc"] >= SINGLE_SPLIT_AUC_FLOOR, (
        f"Single-split ROC-AUC {m['roc_auc']:.4f} dropped below floor "
        f"{SINGLE_SPLIT_AUC_FLOOR}. Investigate the last code change in "
        "pipeline/step4_detection_eval or pipeline/step5_classification before merging."
    )


@pytest.mark.skipif(not METRICS_CSV.exists(),
                    reason=f"{METRICS_CSV} not produced on this box")
def test_single_split_balanced_accuracy_at_or_above_floor():
    m = _load_metric_pairs(METRICS_CSV)
    assert m["balanced_accuracy"] >= SINGLE_SPLIT_BACC_FLOOR


@pytest.mark.skipif(not LOO_SUMMARY.exists(),
                    reason=f"{LOO_SUMMARY} not produced on this box")
def test_loo_cv_mean_auc_at_or_above_floor():
    import pandas as pd
    row = pd.read_csv(LOO_SUMMARY).iloc[0]
    assert float(row["mean_auc"]) >= LOO_CV_AUC_FLOOR, (
        f"LOO-CV mean AUC {row['mean_auc']:.4f} below floor "
        f"{LOO_CV_AUC_FLOOR}."
    )


@pytest.mark.skipif(not LOO_SUMMARY.exists(),
                    reason=f"{LOO_SUMMARY} not produced on this box")
def test_loo_cv_permutation_p_below_ceiling():
    import pandas as pd
    row = pd.read_csv(LOO_SUMMARY).iloc[0]
    p = float(row["permutation_p"])
    assert p <= LOO_CV_PERMUTATION_P_CEIL, (
        f"LOO-CV permutation p={p:.4f} exceeds ceiling "
        f"{LOO_CV_PERMUTATION_P_CEIL}."
    )
