"""test_gee_comparison.py — Regression tests for step6_utils.gee_comparison.

This file fills the coverage gap surfaced by the 2026-04-30 capitalization
audit. The pre-existing test (`test_step6.py::TestRunComparison::
test_returns_expected_keys`) only asserts the `"gee_comparison"` key
exists in the returned dictionary; it never exercises the actual GEE
fitting, the column-name capitalization bridge, or the
GT-versus-classifier row structure.

These tests pin CURRENT BEHAVIOR (regression style). They do not assert
what the function "should" do — they assert what it does today. If a
test reveals an arguable behavior (e.g. a silent skip), that is flagged
in the deliverable report rather than fixed here.

Run with:
    py -3.13 -m pytest pipeline/step6_statistics/test_gee_comparison.py -v
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Make the module importable from the repo root (mirrors test_step6.py)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import step6_utils

# Skip the GEE-fit tests as a group if statsmodels is not installed.
# gee_comparison itself returns an empty DataFrame in that case; we keep
# the import-skip behavior at module scope so individual tests do not
# duplicate the guard.
statsmodels = pytest.importorskip(
    "statsmodels.api",
    reason="statsmodels is required for GEE comparison tests",
)


# ---------------------------------------------------------------------------
# Synthetic fixtures
# ---------------------------------------------------------------------------

def _build_synthetic_cohort(n_donors=4, slides_per_donor=3, seed=0):
    """Build a small donor/slide cohort whose covariates produce a fittable
    GEE model.

    Females have approximately 30 percent higher osteoblast density than
    males; age has roughly a 5 percent per-decade effect. Counts are
    generated from those expectations plus noise so the negative binomial
    GEE has signal to fit on without warning.

    Returns:
        tuple: (counts_df, predictions_df) with step 6 / step 5 schemas.
    """
    rng = np.random.RandomState(seed)
    rows_counts = []
    rows_pred = []

    sexes = ["F", "M", "F", "M", "F"]  # cycle through; donor count <= 5
    base_ages = [55, 62, 48, 70, 58]

    for donor_idx in range(n_donors):
        donor_id = f"DONOR_{donor_idx + 1}"
        sex = sexes[donor_idx % len(sexes)]
        age = base_ages[donor_idx % len(base_ages)]
        block_id = f"BLOCK_{(donor_idx % 2) + 1}"

        for slide_idx in range(slides_per_donor):
            slide_id = f"BONE_{donor_idx * slides_per_donor + slide_idx + 1}"
            bone_area = float(rng.uniform(3.0, 9.0))

            # Plausible osteoblast density: F ~ 12 / mm2, M ~ 9 / mm2
            ob_density_base = 12.0 if sex == "F" else 9.0
            age_factor = 1.0 + 0.05 * ((age - 55) / 10.0)
            ob_count = max(1, int(rng.poisson(
                ob_density_base * age_factor * bone_area)))

            # Osteocyte density flatter across sex (~ 18 / mm2 for both)
            oc_density_base = 18.0
            oc_count = max(1, int(rng.poisson(oc_density_base * bone_area)))

            rows_counts.append({
                "slide_id": slide_id,
                "donor_id": donor_id,
                "sex": sex,
                "age": age,
                "block_id": block_id,
                "bone_area_mm2": bone_area,
                "Osteocytes": oc_count,
                "Osteoblasts": ob_count,
            })

            # Classifier predictions are slightly noisy versions of GT
            rows_pred.append({
                "slide_id": slide_id,
                "n_osteocyte": max(1, int(rng.poisson(oc_count * 1.02))),
                "n_osteoblast": max(1, int(rng.poisson(ob_count * 0.95))),
            })

    return pd.DataFrame(rows_counts), pd.DataFrame(rows_pred)


@pytest.fixture
def cohort():
    """Default 4-donor / 12-slide cohort."""
    return _build_synthetic_cohort(n_donors=4, slides_per_donor=3, seed=0)


@pytest.fixture
def counts_df(cohort):
    return cohort[0]


@pytest.fixture
def predictions_csv(cohort, tmp_path):
    """Write the predictions DataFrame to a temp CSV and return the path."""
    pred_df = cohort[1]
    csv_path = tmp_path / "predicted_cell_counts.csv"
    pred_df.to_csv(csv_path, index=False)
    return csv_path


# ---------------------------------------------------------------------------
# Regression tests
# ---------------------------------------------------------------------------

class TestGeeComparison:
    """Pin current behavior of `gee_comparison` for the v1.4 / v1.5 ship."""

    def test_returns_dataframe(self, counts_df, predictions_csv):
        """The function returns a pandas DataFrame (never None)."""
        result = step6_utils.gee_comparison(counts_df, predictions_csv)
        assert isinstance(result, pd.DataFrame)

    def test_has_two_source_rows_per_cell_type(self, counts_df, predictions_csv):
        """Output has one GT row and one classifier row per cell type
        (Osteocytes + Osteoblasts), for a total of four rows when both
        GEEs converge.
        """
        result = step6_utils.gee_comparison(counts_df, predictions_csv)
        # Drop any rows where the GEE failed (those rows carry an "error"
        # column and no RR_sex_F); we want the converged rows.
        if "error" in result.columns:
            converged = result[result["error"].isna()]
        else:
            converged = result
        assert len(converged) == 4, (
            f"expected 4 converged rows (2 cell types x 2 sources), "
            f"got {len(converged)}\n{result}"
        )
        assert set(converged["cell_type"]) == {"Osteocytes", "Osteoblasts"}
        assert set(converged["source"]) == {"GT", "classifier"}

    def test_columns_present(self, counts_df, predictions_csv):
        """Output must contain the columns that drive `pub/methods.md
        section 9.3` and `paper/figures/fig4_gee_comparison.py`.
        """
        result = step6_utils.gee_comparison(counts_df, predictions_csv)
        # When at least one fit succeeds, all the rate-ratio columns
        # exist; we assert against a converged subset.
        if "error" in result.columns:
            converged = result[result["error"].isna()]
        else:
            converged = result
        assert not converged.empty, "no GEE row converged on the synthetic cohort"

        expected = {
            "cell_type", "source",
            "RR_sex_F", "CI_lo_sex", "CI_hi_sex", "p_sex",
            "RR_age_10y", "CI_lo_age", "CI_hi_age", "p_age",
            "n_slides", "converged",
        }
        missing = expected - set(converged.columns)
        assert not missing, f"missing columns in output: {missing}"

    def test_schema_matches_validate_gee_refit_contract(
        self, counts_df, predictions_csv,
    ):
        """Producer↔consumer schema contract.

        `scripts/release/validate_gee_refit.py` and
        `scripts/release/apply_v1_5_verdict.py` both consume the columns
        emitted by this function. If anyone renames a column here without
        updating those consumers, the v1.5 deploy will fail at the apply
        boundary with a misleading "missing columns" error (this exact
        bug bit us on 2026-05-01 — the function's docstring claimed
        `CI_lo` / `CI_hi` while the implementation emitted
        `CI_lo_sex` / `CI_hi_sex`).

        This test pins the contract: every column in
        `validate_gee_refit.REQUIRED_COLUMNS` must be present in the
        DataFrame returned by `gee_comparison()`.
        """
        if not (Path(__file__).resolve().parents[2] / "scripts" / "release").is_dir():
            pytest.skip("release scaffolding not present (public export)")
        # Make scripts/release/ importable.
        repo_root = Path(__file__).resolve().parents[2]
        release_dir = repo_root / "scripts" / "release"
        assert release_dir.exists(), (
            f"expected scripts/release/ at {release_dir}; if the layout "
            "changed, this test (and the deploy script's relative paths) "
            "needs updating"
        )
        sys.path.insert(0, str(release_dir))
        try:
            import validate_gee_refit  # noqa: WPS433  (test-time import)
        finally:
            # Avoid leaking sys.path mutations to other tests.
            sys.path.remove(str(release_dir))

        result = step6_utils.gee_comparison(counts_df, predictions_csv)
        if "error" in result.columns:
            converged = result[result["error"].isna()]
        else:
            converged = result
        assert not converged.empty, (
            "no GEE row converged on the synthetic cohort"
        )

        contract = set(validate_gee_refit.REQUIRED_COLUMNS)
        actual = set(converged.columns)
        missing_from_output = contract - actual
        assert not missing_from_output, (
            f"validate_gee_refit.REQUIRED_COLUMNS expects "
            f"{sorted(contract)} but gee_comparison() emits "
            f"{sorted(actual)}; missing: {sorted(missing_from_output)}. "
            "This will break the v1.5 deploy at the apply boundary — "
            "either rename the column back, or update "
            "scripts/release/validate_gee_refit.py + "
            "scripts/release/apply_v1_5_verdict.py:GEE_REQUIRED_COLUMNS "
            "to match the new schema."
        )

    def test_capitalization_bridge(self, counts_df, predictions_csv):
        """Regression guard for the column-name <-> row-value bridge.

        Step 6 GT counts arrive as DataFrame columns titled `Osteocytes`
        and `Osteoblasts` (capitalized, plural). Step 5 predictions
        arrive as columns `n_osteocyte` and `n_osteoblast` (lowercase,
        singular). The function must read both schemas correctly and
        emit row values keyed under the capitalized title-case form
        (`cell_type` in {"Osteocytes", "Osteoblasts"}).
        """
        # Sanity-check the input schemas explicitly, so that if a future
        # refactor renames either side this test fails on the schema
        # mismatch rather than on the GEE numerics.
        assert "Osteocytes" in counts_df.columns
        assert "Osteoblasts" in counts_df.columns
        pred_df = pd.read_csv(predictions_csv)
        assert "n_osteocyte" in pred_df.columns
        assert "n_osteoblast" in pred_df.columns

        result = step6_utils.gee_comparison(counts_df, predictions_csv)
        # The output cell_type column carries the title-case names from
        # the step 6 schema (the bridge target), regardless of which
        # source produced the row.
        assert set(result["cell_type"]).issubset({"Osteocytes", "Osteoblasts"})
        # The classifier rows must be present (n_osteocyte / n_osteoblast
        # were translated to Osteocytes / Osteoblasts entries).
        if "error" in result.columns:
            cls_rows = result[(result["source"] == "classifier")
                              & (result["error"].isna())]
        else:
            cls_rows = result[result["source"] == "classifier"]
        assert set(cls_rows["cell_type"]) == {"Osteocytes", "Osteoblasts"}

    def test_rr_in_plausible_range(self, counts_df, predictions_csv):
        """All rate ratios are positive finite floats; CIs envelope the
        point estimate; p-values are in [0, 1].
        """
        result = step6_utils.gee_comparison(counts_df, predictions_csv)
        if "error" in result.columns:
            converged = result[result["error"].isna()]
        else:
            converged = result
        assert not converged.empty

        for _, row in converged.iterrows():
            # Rate ratios positive and finite
            for col in ("RR_sex_F", "RR_age_10y"):
                rr = float(row[col])
                assert np.isfinite(rr), f"{col} is not finite: {rr}"
                assert rr > 0, f"{col} must be > 0, got {rr}"

            # CI envelopes the RR (within rounding tolerance — output is
            # rounded to 4 decimals before comparison).
            tol = 1e-3
            assert row["CI_lo_sex"] - tol <= row["RR_sex_F"] <= row["CI_hi_sex"] + tol, (
                f"sex CI does not envelope RR: "
                f"{row['CI_lo_sex']} <= {row['RR_sex_F']} <= {row['CI_hi_sex']}"
            )
            assert row["CI_lo_age"] - tol <= row["RR_age_10y"] <= row["CI_hi_age"] + tol, (
                f"age CI does not envelope RR: "
                f"{row['CI_lo_age']} <= {row['RR_age_10y']} <= {row['CI_hi_age']}"
            )

            # p-values in [0, 1]
            for col in ("p_sex", "p_age"):
                p = float(row[col])
                assert 0.0 <= p <= 1.0, f"{col} out of [0, 1]: {p}"

    def test_handles_missing_predictions_csv(self, counts_df, tmp_path):
        """When predictions_csv_path does not exist, the function logs a
        warning and returns an empty DataFrame (current behavior — see
        step6_utils.py:492-494).
        """
        result = step6_utils.gee_comparison(
            counts_df, tmp_path / "does_not_exist.csv")
        assert isinstance(result, pd.DataFrame)
        assert result.empty

    def test_handles_no_overlapping_slides(self, counts_df, tmp_path):
        """When the predictions CSV exists but shares no slide_id with
        counts_df, the function returns an empty DataFrame (current
        behavior — step6_utils.py:504-506).
        """
        # Predictions for slide IDs that don't appear in counts_df
        bogus_pred = pd.DataFrame({
            "slide_id": ["NO_SUCH_SLIDE_1", "NO_SUCH_SLIDE_2"],
            "n_osteocyte": [10, 20],
            "n_osteoblast": [5, 8],
        })
        bogus_path = tmp_path / "bogus_predictions.csv"
        bogus_pred.to_csv(bogus_path, index=False)

        result = step6_utils.gee_comparison(counts_df, bogus_path)
        assert isinstance(result, pd.DataFrame)
        assert result.empty
