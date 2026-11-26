"""End-to-end tests for the §3.3-bis-shipped diagnostic scripts.

Three scripts were refactored 2026-04-29 to take CLI args so external
readers can run them on their own cohort per
``pub/option_b_drafts/v1_5_rewrite_plan.md §3.3-bis``:

- ``paper/analyses/analyze_cohort_band_dropout.py``
- ``paper/analyses/diagnose_lacuna_features.py``
- ``paper/analyses/analyze_lacuna_features.py``

Earlier today these were smoke-tested with ``--help`` only, which only
exercises argparse's surface. The §3.3-bis publication claim ("scripts
ship for reader-side reproduction") needs at least one test confirming
each script runs end-to-end on synthetic input. Each test invokes the
script via ``subprocess.run`` (the path an external reader takes), not
by importing-and-calling ``main()`` (which bypasses argparse).

Scope: argparse + I/O surface only. The analytical logic (matplotlib
threshold heuristics, outlier-detection rationale) is out of scope —
the §3.3-bis claim is about reader-side reproducibility, not about
specific numerical outputs.

``diagnose_lacuna_features.py`` requires a WSI + bone mask + HoVer-Net
JSON + GT XML + classifier .pkl on disk to actually run; those inputs
only exist on the cluster. We test its argparse surface structurally
instead of running it end-to-end.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = (REPO_ROOT / "paper/analyses/diagnose_lacuna_features.py").parent

ANALYZE_COHORT_SCRIPT = SCRIPTS_DIR / "analyze_cohort_band_dropout.py"
ANALYZE_LACUNA_SCRIPT = SCRIPTS_DIR / "analyze_lacuna_features.py"
DIAGNOSE_LACUNA_SCRIPT = SCRIPTS_DIR / "diagnose_lacuna_features.py"


# ---------------------------------------------------------------------------
# analyze_cohort_band_dropout.py — easy: read CSVs, write CSVs.
# ---------------------------------------------------------------------------


def _write_synthetic_cohort_csvs(tmp_path: Path) -> tuple[Path, Path]:
    """Build a minimal pair of CSVs matching the schema the script reads.

    The script reads ``per_slide_dropouts.csv`` (slide_id, donor_id,
    n_in_bone_gt40, n_recovered_gt_match, gt_oc_total, error) and
    ``donor_metadata.csv`` (donor_id, sex, age). 6 slides across 3 donors
    is enough to exercise per-donor / per-sex / per-age-decade /
    outlier-slide aggregations.
    """
    cohort_csv = tmp_path / "per_slide_dropouts.csv"
    donor_csv = tmp_path / "donor_metadata.csv"

    cohort = pd.DataFrame([
        # donor 1, F, 54 -> 50s decade
        {"slide_id": "SLIDE_001", "donor_id": 1,
         "n_in_bone_gt40": 1000, "n_recovered_gt_match": 420,
         "gt_oc_total": 950, "error": ""},
        {"slide_id": "SLIDE_002", "donor_id": 1,
         "n_in_bone_gt40": 1100, "n_recovered_gt_match": 450,
         "gt_oc_total": 1000, "error": ""},
        # donor 2, M, 45 -> 40s decade. Make slide 2 a low outlier.
        {"slide_id": "SLIDE_003", "donor_id": 2,
         "n_in_bone_gt40": 1000, "n_recovered_gt_match": 410,
         "gt_oc_total": 980, "error": ""},
        {"slide_id": "SLIDE_004", "donor_id": 2,
         "n_in_bone_gt40": 1200, "n_recovered_gt_match": 60,
         "gt_oc_total": 1100, "error": ""},
        # donor 3, F, 75 -> 70s decade. Make slide 1 a high outlier.
        {"slide_id": "SLIDE_005", "donor_id": 3,
         "n_in_bone_gt40": 900, "n_recovered_gt_match": 800,
         "gt_oc_total": 850, "error": ""},
        {"slide_id": "SLIDE_006", "donor_id": 3,
         "n_in_bone_gt40": 950, "n_recovered_gt_match": 420,
         "gt_oc_total": 900, "error": ""},
    ])
    cohort.to_csv(cohort_csv, index=False)

    donors = pd.DataFrame([
        {"donor_id": 1, "sex": "F", "age": 54, "block_id": "A"},
        {"donor_id": 2, "sex": "M", "age": 45, "block_id": "B"},
        {"donor_id": 3, "sex": "F", "age": 75, "block_id": "C"},
    ])
    donors.to_csv(donor_csv, index=False)

    return cohort_csv, donor_csv


def test_analyze_cohort_band_dropout_runs_end_to_end(tmp_path: Path) -> None:
    """Invoke analyze_cohort_band_dropout.py via its CLI on synthetic
    input and check the four expected output CSVs land with sensible
    schemas."""
    cohort_csv, donor_csv = _write_synthetic_cohort_csvs(tmp_path)
    out_dir = tmp_path / "out"

    result = subprocess.run(
        [sys.executable, str(ANALYZE_COHORT_SCRIPT),
         "--cohort-csv", str(cohort_csv),
         "--donor-csv", str(donor_csv),
         "--out-dir", str(out_dir)],
        capture_output=True, text=True, timeout=60,
    )

    assert result.returncode == 0, (
        f"script exited {result.returncode}\n"
        f"STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    )

    for name in ("per_donor_match_rate.csv",
                 "per_sex_match_rate.csv",
                 "per_age_decade_match_rate.csv",
                 "outlier_slides.csv"):
        out_path = out_dir / name
        assert out_path.exists(), f"missing output: {name}"
        assert out_path.stat().st_size > 0, f"empty output: {name}"

    # Sanity: per-donor CSV has 3 rows (one per donor) with the donor_id
    # we wrote in. This confirms the merge + groupby ran correctly.
    per_donor = pd.read_csv(out_dir / "per_donor_match_rate.csv")
    assert len(per_donor) == 3
    assert set(per_donor["donor_id"]) == {1, 2, 3}
    assert "match_pct" in per_donor.columns
    assert "recall_pct" in per_donor.columns

    # Per-sex: F + M.
    per_sex = pd.read_csv(out_dir / "per_sex_match_rate.csv")
    assert set(per_sex["sex"]) == {"F", "M"}

    # Outliers: at least one (we constructed slide_2_2 + slide_3_1 to
    # be > 1 SD from the mean).
    outliers = pd.read_csv(out_dir / "outlier_slides.csv")
    assert len(outliers) >= 1
    assert "direction" in outliers.columns


# ---------------------------------------------------------------------------
# analyze_lacuna_features.py — easy: read per-detection CSV, write
# PNGs + threshold-table CSV.
# ---------------------------------------------------------------------------


def _write_synthetic_per_detection_csv(tmp_path: Path) -> Path:
    """Build a per-detection CSV matching what diagnose_lacuna_features
    dumps. Required columns: x_wsi, y_wsi, predicted_label, H_mean,
    inst_size, bone_surface_dist_um. We mix viewport / non-viewport
    rows and OB / OC / unclassified labels so all three plot panels
    have data."""
    rng_state = 0  # deterministic without pulling numpy here

    rows = []
    # Half the rows inside the Panel F dense viewport
    # (75347 <= x < 77207, 113151 <= y < 115351), half outside.
    for i in range(60):
        rows.append({
            "x_wsi": 76000 + (i % 10) * 50,
            "y_wsi": 114000 + (i % 10) * 50,
            "predicted_label": "osteoblast",
            "H_mean": 0.6 + 0.005 * i,
            "inst_size": 200 + 5 * i,
            "bone_surface_dist_um": 5.0 + 0.2 * i,  # surface zone
        })
    for i in range(60):
        rows.append({
            "x_wsi": 76200 + (i % 10) * 50,
            "y_wsi": 114200 + (i % 10) * 50,
            "predicted_label": "osteocyte",
            "H_mean": 0.4 + 0.003 * i,
            "inst_size": 150 + 3 * i,
            # Mix of surface (<=40) and deep (>40).
            "bone_surface_dist_um": 20.0 + 1.5 * i,
        })
    # Outside-viewport detections.
    for i in range(40):
        rows.append({
            "x_wsi": 50000 + i * 100,
            "y_wsi": 50000 + i * 100,
            "predicted_label": "osteoblast" if i % 2 == 0 else "osteocyte",
            "H_mean": 0.5 + 0.004 * i,
            "inst_size": 180 + 4 * i,
            "bone_surface_dist_um": 10.0 + 0.5 * i,
        })
    # A few unclassified (NaN label) to exercise the third hist branch.
    for i in range(10):
        rows.append({
            "x_wsi": 76100 + i * 30,
            "y_wsi": 114100 + i * 30,
            "predicted_label": None,
            "H_mean": 0.45 + 0.01 * i,
            "inst_size": 160 + 2 * i,
            "bone_surface_dist_um": 15.0 + 1.0 * i,
        })

    df = pd.DataFrame(rows)
    csv_path = tmp_path / "per_detection_features.csv"
    df.to_csv(csv_path, index=False)
    return csv_path


def test_analyze_lacuna_features_runs_end_to_end(tmp_path: Path) -> None:
    """Invoke analyze_lacuna_features.py via its CLI on a synthetic
    per-detection feature CSV and check the histogram PNG, joint
    scatter PNG, and threshold-table CSV all land."""
    input_csv = _write_synthetic_per_detection_csv(tmp_path)
    out_dir = tmp_path / "out"

    result = subprocess.run(
        [sys.executable, str(ANALYZE_LACUNA_SCRIPT),
         "--input-csv", str(input_csv),
         "--out-dir", str(out_dir)],
        capture_output=True, text=True, timeout=120,
    )

    assert result.returncode == 0, (
        f"script exited {result.returncode}\n"
        f"STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    )

    for name in ("h_mean_histogram.png",
                 "joint_H_inst_size.png",
                 "threshold_table.csv"):
        out_path = out_dir / name
        assert out_path.exists(), f"missing output: {name}"
        assert out_path.stat().st_size > 0, f"empty output: {name}"

    # Sanity: threshold-table has 8 rows (one per quantile in the
    # script's hardcoded list) and the expected columns.
    table = pd.read_csv(out_dir / "threshold_table.csv")
    assert len(table) == 8
    for col in ("percentile", "H_mean_threshold", "drop_total",
                "drop_surface_zone", "drop_deep_bone_recovered",
                "kept_total"):
        assert col in table.columns, f"missing column in threshold_table: {col}"


# ---------------------------------------------------------------------------
# diagnose_lacuna_features.py — hard: needs WSI / mask / JSON / GT XML /
# classifier .pkl on disk. We test the argparse surface structurally so
# the §3.3-bis CLI contract is locked, and skip the runtime test.
# ---------------------------------------------------------------------------


def test_diagnose_lacuna_features_argparse_surface() -> None:
    """Structural check on diagnose_lacuna_features.py's argparse
    surface. The runtime path requires a WSI + bone mask + HoVer-Net
    JSON + GT XML + classifier .pkl on disk — those inputs only exist
    on the cluster. Instead, we parse the script's ``--help`` output
    and confirm every flag the §3.3-bis publication claim names is
    present.
    """
    # Force UTF-8 stdio so the Unicode ``∝``/``→``/``µ``/``σ`` characters
    # in the script docstring don't choke the Windows cp1252 console.
    # PYTHONIOENCODING tells the child process to write UTF-8;
    # encoding="utf-8" tells subprocess to decode it as UTF-8.
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    result = subprocess.run(
        [sys.executable, str(DIAGNOSE_LACUNA_SCRIPT), "--help"],
        capture_output=True, timeout=30, env=env,
        encoding="utf-8", errors="replace",
    )
    assert result.returncode == 0, (
        f"--help exited {result.returncode}\nSTDERR:\n{result.stderr}"
    )

    help_text = result.stdout
    # The eight flags named in the §3.3-bis publication claim.
    for flag in ("--slide-id", "--viewport", "--wsi-root", "--json-root",
                 "--mask-root", "--gt-xml-root", "--classifier-pkl",
                 "--out-csv"):
        assert flag in help_text, (
            f"§3.3-bis flag {flag!r} missing from --help output"
        )


def test_diagnose_lacuna_features_runtime_skipped_on_non_cluster() -> None:
    """Document why we don't run diagnose_lacuna_features.py end-to-end
    in this test file: it needs cluster-only data on disk (a real
    .mrxs WSI, a bone mask TIFF, HoVer-Net JSON, GT XML, and the
    trained classifier .pkl). The argparse-surface test above locks
    the §3.3-bis CLI contract; the runtime path is exercised on the
    cluster as part of the §3.3-bis evidence-generation pipeline."""
    pytest.skip(
        "diagnose_lacuna_features.py runtime needs cluster-only inputs "
        "(.mrxs WSI, bone mask, HoVer-Net JSON, GT XML, classifier "
        ".pkl). Argparse surface tested separately; runtime path is "
        "exercised on the cluster."
    )
