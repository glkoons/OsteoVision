"""
test_step6.py — Unit tests for Step 6: Detection & Classification Comparison

Run with:
    python -m pytest pipeline/step6_statistics/test_step6.py -v
"""

import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import yaml

# Make the module importable from the repo root
sys.path.insert(0, str(Path(__file__).resolve().parent))
import step6_utils


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def config_yaml(tmp_path):
    """Write a minimal valid config.yaml."""
    cfg = {
        "step4_eval_csv": str(tmp_path / "eval.csv"),
        "step5_nuclei_csv": str(tmp_path / "nuclei.csv"),
        "step6_counts_csv": str(tmp_path / "counts.csv"),
        "output_dir": str(tmp_path / "output"),
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.dump(cfg), encoding="utf-8")
    return config_path, cfg


@pytest.fixture
def eval_df():
    """Synthetic step 4 evaluation DataFrame (3 slides, 2 pass QC1)."""
    return pd.DataFrame([
        {
            "slide_id": "SLIDE_1",
            "qc1_exclude": False,
            "band20_tp": 50, "band20_fp": 10, "band20_fn": 20,
            "band20_precision": 0.833, "band20_recall": 0.714, "band20_f1": 0.769,
            "band40_tp": 60, "band40_fp": 15, "band40_fn": 10,
            "band40_precision": 0.800, "band40_recall": 0.857, "band40_f1": 0.828,
            "n_pred_total": 500, "n_gt_total": 100,
        },
        {
            "slide_id": "SLIDE_2",
            "qc1_exclude": False,
            "band20_tp": 40, "band20_fp": 20, "band20_fn": 30,
            "band20_precision": 0.667, "band20_recall": 0.571, "band20_f1": 0.615,
            "band40_tp": 55, "band40_fp": 25, "band40_fn": 15,
            "band40_precision": 0.688, "band40_recall": 0.786, "band40_f1": 0.733,
            "n_pred_total": 400, "n_gt_total": 120,
        },
        {
            "slide_id": "SLIDE_3",
            "qc1_exclude": True,  # excluded
            "band20_tp": 5, "band20_fp": 50, "band20_fn": 80,
            "band20_precision": 0.091, "band20_recall": 0.059, "band20_f1": 0.071,
            "band40_tp": 8, "band40_fp": 55, "band40_fn": 75,
            "band40_precision": 0.127, "band40_recall": 0.096, "band40_f1": 0.110,
            "n_pred_total": 300, "n_gt_total": 90,
        },
    ])


@pytest.fixture
def nuclei_df():
    """Synthetic step 5 labeled nuclei (20 nuclei, 2 classes)."""
    rng = np.random.RandomState(42)
    n = 20
    gt = ["osteocyte"] * 10 + ["osteoblast"] * 10
    # Classifier gets most right, a few wrong
    pred = list(gt)
    pred[0] = "osteoblast"   # 1 osteocyte misclassified
    pred[15] = "osteocyte"   # 1 osteoblast misclassified

    return pd.DataFrame({
        "slide_id": ["SLIDE_1"] * 10 + ["SLIDE_2"] * 10,
        "gt_label": gt,
        "predicted_label": pred,
        "hovernet_type": rng.randint(1, 6, size=n),
        "bone_surface_dist_um": rng.uniform(0, 40, size=n),
    })


@pytest.fixture
def counts_df():
    """Synthetic step 6 compiled counts (3 slides, 2 donors)."""
    return pd.DataFrame([
        {"slide_id": "SLIDE_1", "donor_id": 1, "sex": "F", "age": 54,
         "bone_area_mm2": 5.0, "Osteocytes": 60, "Osteoblasts": 40},
        {"slide_id": "SLIDE_2", "donor_id": 2, "sex": "M", "age": 65,
         "bone_area_mm2": 8.0, "Osteocytes": 80, "Osteoblasts": 40},
        {"slide_id": "SLIDE_3", "donor_id": 2, "sex": "M", "age": 65,
         "bone_area_mm2": 6.0, "Osteocytes": 50, "Osteoblasts": 40},
    ])


@pytest.fixture
def timing_df():
    """Synthetic timing data (4 slides, 2 GPUs)."""
    return pd.DataFrame([
        {"slide_id": "SLIDE_1", "gpu": "RTX 2080 Ti", "infer_sec": 1800,
         "n_nuclei": 15000, "status": "OK"},
        {"slide_id": "SLIDE_2", "gpu": "RTX 2080 Ti", "infer_sec": 2100,
         "n_nuclei": 33000, "status": "OK"},
        {"slide_id": "SLIDE_3", "gpu": "GTX 1080 Ti", "infer_sec": 3200,
         "n_nuclei": 17000, "status": "OK"},
        {"slide_id": "SLIDE_4", "gpu": "GTX 1080 Ti", "infer_sec": 3400,
         "n_nuclei": 20000, "status": "OK"},
    ])


# ---------------------------------------------------------------------------
# Tests: load_config
# ---------------------------------------------------------------------------

class TestLoadConfig:

    def test_loads_valid_config(self, config_yaml):
        config_path, expected = config_yaml
        config = step6_utils.load_config(config_path)
        assert config["step4_eval_csv"] == expected["step4_eval_csv"]
        assert config["output_dir"] == expected["output_dir"]

    def test_raises_for_missing_file(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            step6_utils.load_config(tmp_path / "nonexistent.yaml")

    def test_raises_for_missing_key(self, tmp_path):
        cfg = {"step4_eval_csv": "/x"}
        p = tmp_path / "bad.yaml"
        p.write_text(yaml.dump(cfg), encoding="utf-8")
        with pytest.raises(ValueError, match="missing required keys"):
            step6_utils.load_config(p)

    def test_defaults_for_optional_keys(self, config_yaml):
        config_path, _ = config_yaml
        config = step6_utils.load_config(config_path)
        assert "timing_csv" in config
        assert "figure_dpi" in config
        assert "bands_um" in config


# ---------------------------------------------------------------------------
# Tests: detection_summary
# ---------------------------------------------------------------------------

class TestDetectionSummary:

    def test_returns_one_row_per_band(self, eval_df):
        result = step6_utils.detection_summary(eval_df, bands_um=[20.0, 40.0])
        assert len(result) == 2
        assert list(result["band_um"]) == [20.0, 40.0]

    def test_excludes_qc1_failed_slides(self, eval_df):
        result = step6_utils.detection_summary(eval_df, bands_um=[20.0])
        assert result.iloc[0]["n_slides"] == 2  # SLIDE_3 excluded

    def test_micro_precision_computed_correctly(self, eval_df):
        result = step6_utils.detection_summary(eval_df, bands_um=[20.0])
        # Micro: (50+40) / (50+40+10+20) = 90/120 = 0.75
        assert abs(result.iloc[0]["micro_precision"] - 0.75) < 0.01

    def test_micro_recall_computed_correctly(self, eval_df):
        result = step6_utils.detection_summary(eval_df, bands_um=[20.0])
        # Micro: (50+40) / (50+40+20+30) = 90/140 = 0.6429
        assert abs(result.iloc[0]["micro_recall"] - 0.6429) < 0.01

    def test_median_f1_is_median_of_per_slide(self, eval_df):
        result = step6_utils.detection_summary(eval_df, bands_um=[20.0])
        # Median of [0.769, 0.615] = 0.692
        assert abs(result.iloc[0]["median_f1"] - 0.692) < 0.01


# ---------------------------------------------------------------------------
# Tests: detection_by_donor
# ---------------------------------------------------------------------------

class TestDetectionByDonor:

    def test_returns_one_row_per_donor(self, eval_df, counts_df):
        result = step6_utils.detection_by_donor(eval_df, counts_df, band_um=20.0)
        assert len(result) == 2  # 2 donors (SLIDE_3 excluded by QC1)

    def test_handles_missing_donor_id(self, eval_df):
        empty_counts = pd.DataFrame({"slide_id": [], "donor_id": []})
        result = step6_utils.detection_by_donor(eval_df, empty_counts)
        assert result.empty


# ---------------------------------------------------------------------------
# Tests: classification_summary
# ---------------------------------------------------------------------------

class TestClassificationSummary:

    def test_counts_nuclei(self, nuclei_df):
        result = step6_utils.classification_summary(nuclei_df)
        assert result["n_nuclei"] == 20

    def test_accuracy_computed(self, nuclei_df):
        result = step6_utils.classification_summary(nuclei_df)
        # 18/20 correct
        assert result["accuracy"] == 0.9

    def test_per_class_metrics(self, nuclei_df):
        result = step6_utils.classification_summary(nuclei_df)
        assert "osteocyte" in result["per_class"]
        assert "osteoblast" in result["per_class"]
        assert result["per_class"]["osteocyte"]["support"] == 10

    def test_hovernet_type_distribution(self, nuclei_df):
        result = step6_utils.classification_summary(nuclei_df)
        assert "hovernet_type_distribution" in result
        total = sum(result["hovernet_type_distribution"].values())
        assert total == 20


# ---------------------------------------------------------------------------
# Tests: classification_by_donor
# ---------------------------------------------------------------------------

class TestClassificationByDonor:

    def test_returns_one_row_per_donor(self, nuclei_df, counts_df):
        result = step6_utils.classification_by_donor(nuclei_df, counts_df)
        assert len(result) == 2

    def test_accuracy_per_donor(self, nuclei_df, counts_df):
        result = step6_utils.classification_by_donor(nuclei_df, counts_df)
        # Each donor has 10 nuclei, 1 wrong each → accuracy = 0.9
        for _, row in result.iterrows():
            assert row["accuracy"] == 0.9


# ---------------------------------------------------------------------------
# Tests: timing_summary
# ---------------------------------------------------------------------------

class TestTimingSummary:

    def test_returns_one_row_per_gpu(self, timing_df):
        result = step6_utils.timing_summary(timing_df)
        assert len(result) == 2

    def test_empty_input(self):
        result = step6_utils.timing_summary(pd.DataFrame())
        assert result.empty

    def test_median_computed(self, timing_df):
        result = step6_utils.timing_summary(timing_df)
        rtx = result[result["gpu"] == "RTX 2080 Ti"].iloc[0]
        # Median of [1800, 2100] / 60 = median of [30, 35] = 32.5
        assert abs(rtx["median_min"] - 32.5) < 0.1


# ---------------------------------------------------------------------------
# Tests: density_comparison
# ---------------------------------------------------------------------------

class TestDensityComparison:

    def test_joins_eval_and_counts(self, eval_df, counts_df):
        result = step6_utils.density_comparison(eval_df, counts_df)
        # Only slides present in both: SLIDE_1, SLIDE_2, SLIDE_3
        assert len(result) == 3

    def test_ratio_computed(self, eval_df, counts_df):
        result = step6_utils.density_comparison(eval_df, counts_df)
        bone1 = result[result["slide_id"] == "SLIDE_1"].iloc[0]
        # HoVer-Net: 500, GT: 60+40=100, ratio = 5.0
        assert abs(bone1["ratio"] - 5.0) < 0.01

    def test_density_computed(self, eval_df, counts_df):
        result = step6_utils.density_comparison(eval_df, counts_df)
        bone1 = result[result["slide_id"] == "SLIDE_1"].iloc[0]
        # GT density: 100 / 5.0 mm² = 20 cells/mm²
        assert abs(bone1["gt_density"] - 20.0) < 0.1


# ---------------------------------------------------------------------------
# Tests: run_comparison (integration)
# ---------------------------------------------------------------------------

class TestRunComparison:

    def test_writes_output_csvs(self, tmp_path, eval_df, nuclei_df, counts_df, timing_df):
        # Write input CSVs
        eval_path = tmp_path / "eval.csv"
        nuclei_path = tmp_path / "nuclei.csv"
        counts_path = tmp_path / "counts.csv"
        timing_path = tmp_path / "timing.csv"
        output_dir = tmp_path / "output"

        eval_df.to_csv(eval_path, index=False)
        nuclei_df.to_csv(nuclei_path, index=False)
        counts_df.to_csv(counts_path, index=False)
        timing_df.to_csv(timing_path, index=False)

        config = {
            "step4_eval_csv": str(eval_path),
            "step5_nuclei_csv": str(nuclei_path),
            "step6_counts_csv": str(counts_path),
            "timing_csv": str(timing_path),
            "output_dir": str(output_dir),
            "bands_um": [20.0, 40.0],
        }

        result = step6_utils.run_comparison(config)

        assert (output_dir / "detection_summary.csv").exists()
        assert (output_dir / "detection_by_donor.csv").exists()
        assert (output_dir / "timing_summary.csv").exists()
        assert (output_dir / "density_comparison.csv").exists()

    def test_returns_expected_keys(self, tmp_path, eval_df, nuclei_df, counts_df):
        eval_path = tmp_path / "eval.csv"
        nuclei_path = tmp_path / "nuclei.csv"
        counts_path = tmp_path / "counts.csv"

        eval_df.to_csv(eval_path, index=False)
        nuclei_df.to_csv(nuclei_path, index=False)
        counts_df.to_csv(counts_path, index=False)

        config = {
            "step4_eval_csv": str(eval_path),
            "step5_nuclei_csv": str(nuclei_path),
            "step6_counts_csv": str(counts_path),
            "output_dir": str(tmp_path / "output"),
            "bands_um": [20.0, 40.0],
        }

        result = step6_utils.run_comparison(config)
        assert "detection_summary" in result
        assert "classification_summary" in result
        assert "timing_summary" in result
        assert "density_comparison" in result
        assert "detection_by_cell_type" in result
        assert "fp_rate_per_mm2" in result
        assert "gee_comparison" in result


# ---------------------------------------------------------------------------
# Tests: detection_by_cell_type
# ---------------------------------------------------------------------------

class TestDetectionByCellType:

    def test_returns_one_row_per_type(self, eval_df, nuclei_df, counts_df):
        result = step6_utils.detection_by_cell_type(eval_df, nuclei_df, counts_df)
        assert len(result) == 2
        assert set(result["cell_type"]) == {"osteocyte", "osteoblast"}

    def test_sensitivity_computed(self, eval_df, nuclei_df, counts_df):
        result = step6_utils.detection_by_cell_type(eval_df, nuclei_df, counts_df)
        # All sensitivities should be between 0 and 1
        assert (result["sensitivity"] >= 0).all()
        assert (result["sensitivity"] <= 1).all()

    def test_detected_counts_match_nuclei(self, eval_df, nuclei_df, counts_df):
        result = step6_utils.detection_by_cell_type(eval_df, nuclei_df, counts_df)
        ocy = result[result["cell_type"] == "osteocyte"].iloc[0]
        obl = result[result["cell_type"] == "osteoblast"].iloc[0]
        # Detected should match number of labeled nuclei per type
        assert ocy["n_detected"] == (nuclei_df["gt_label"] == "osteocyte").sum()
        assert obl["n_detected"] == (nuclei_df["gt_label"] == "osteoblast").sum()


# ---------------------------------------------------------------------------
# Tests: fp_rate_per_mm2
# ---------------------------------------------------------------------------

class TestFpRatePerMm2:

    def test_returns_rows_for_qc1_passing(self, eval_df, counts_df):
        result = step6_utils.fp_rate_per_mm2(eval_df, counts_df, band_um=20.0)
        # Only QC1-passing slides with matching counts (SLIDE_1, SLIDE_2)
        assert len(result) >= 1

    def test_fp_per_mm2_positive(self, eval_df, counts_df):
        result = step6_utils.fp_rate_per_mm2(eval_df, counts_df, band_um=20.0)
        if not result.empty:
            assert (result["fp_per_mm2"] >= 0).all()

    def test_missing_band_returns_empty(self, eval_df, counts_df):
        result = step6_utils.fp_rate_per_mm2(eval_df, counts_df, band_um=999.0)
        assert result.empty

    def test_zero_bone_area_does_not_divide_by_zero(self, eval_df):
        # Regression guard: fp_rate_per_mm2 must not divide by zero when a
        # slide reports 0 bone area. The implementation clips the divisor
        # to 0.01 mm2, which inflates fp_per_mm2 but keeps it finite.
        counts = pd.DataFrame({
            "slide_id": ["SLIDE_1", "SLIDE_2"],
            "bone_area_mm2": [0.0, 1.5],
        })
        result = step6_utils.fp_rate_per_mm2(eval_df, counts, band_um=20.0)
        assert not result.empty
        assert np.isfinite(result["fp_per_mm2"]).all()
        bone1 = result.loc[result["slide_id"] == "SLIDE_1"]
        if not bone1.empty:
            # bone_area=0 -> divisor clipped to 0.01 -> fp/0.01 = fp*100
            assert bone1["fp_per_mm2"].iloc[0] == bone1["fp_count"].iloc[0] * 100


# ---------------------------------------------------------------------------
# Tests: classification_by_donor with AUC
# ---------------------------------------------------------------------------

class TestClassificationByDonorAUC:

    def test_auc_column_present(self, nuclei_df, counts_df):
        # Add bone_surface_dist_um so AUC can be computed
        nuclei_df = nuclei_df.copy()
        nuclei_df["bone_surface_dist_um"] = np.where(
            nuclei_df["gt_label"] == "osteoblast",
            np.random.RandomState(42).uniform(0, 15, len(nuclei_df)),
            np.random.RandomState(42).uniform(15, 40, len(nuclei_df)),
        )
        result = step6_utils.classification_by_donor(nuclei_df, counts_df)
        assert "auc" in result.columns

    def test_auc_between_0_and_1(self, nuclei_df, counts_df):
        nuclei_df = nuclei_df.copy()
        nuclei_df["bone_surface_dist_um"] = np.where(
            nuclei_df["gt_label"] == "osteoblast",
            np.random.RandomState(42).uniform(0, 15, len(nuclei_df)),
            np.random.RandomState(42).uniform(15, 40, len(nuclei_df)),
        )
        result = step6_utils.classification_by_donor(nuclei_df, counts_df)
        valid = result["auc"].dropna()
        assert (valid >= 0).all() and (valid <= 1).all()

    def test_auc_positive_class_is_osteoblast(self, nuclei_df, counts_df):
        # Osteoblasts at LOW bone_surface_dist_um, osteocytes at HIGH.
        # With osteoblast as the positive class, AUC must be > 0.5.
        nuclei_df = nuclei_df.copy()
        nuclei_df["bone_surface_dist_um"] = np.where(
            nuclei_df["gt_label"] == "osteoblast",
            np.random.RandomState(0).uniform(0, 10, len(nuclei_df)),
            np.random.RandomState(0).uniform(20, 40, len(nuclei_df)),
        )
        result = step6_utils.classification_by_donor(nuclei_df, counts_df)
        valid = result["auc"].dropna()
        assert (valid > 0.5).all(), f"expected all AUCs > 0.5, got {valid.tolist()}"
