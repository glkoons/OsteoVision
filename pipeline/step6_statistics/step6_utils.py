"""
step6_utils.py — Detection & Classification Performance Comparison
OsteoVision Pipeline — Step 6

Compares the original HoVer-Net nuclear detection (step 3) against the
trained bone-surface-distance classifier (step 5) and summarises both
detection and classification performance against ground-truth annotations.

Inputs:
  - Step 4 evaluation CSV (per-slide detection metrics)
  - Step 5 labeled nuclei CSV (per-nucleus predictions with GT labels)
  - Step 3 timing CSV (per-slide inference timings)
  - Step 6 compiled cell counts CSV (GT counts + bone area + donor metadata)

Outputs:
  - Detection summary table (precision, recall, F1 by band)
  - Classification comparison (HoVer-Net PanNuke types vs step 5 classifier)
  - Per-donor performance breakdown
  - Timing summary table
  - Publication-ready figures (ROC overlay, confusion matrices, timing bars)

Dependencies:
  pandas, numpy, matplotlib, scikit-learn, pyyaml
"""

import csv
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yaml

# Shared exclusion-list helper (pipeline/slide_exclusion.py), one folder up.
_PIPELINE_DIR = str(Path(__file__).resolve().parent.parent)
if _PIPELINE_DIR not in sys.path:
    sys.path.insert(0, _PIPELINE_DIR)
import slide_exclusion  # noqa: E402

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

def _safe_import_statsmodels():
    """Import statsmodels GEE, returning None if not available."""
    try:
        from statsmodels.genmod.generalized_estimating_equations import GEE
        from statsmodels.genmod.families import NegativeBinomial
        from statsmodels.genmod.cov_struct import Exchangeable
        import statsmodels.api as sm
        return sm, GEE, NegativeBinomial, Exchangeable
    except ImportError:
        return None, None, None, None


def load_config(config_path):
    """Load and validate the YAML configuration file.

    Args:
        config_path (str or Path): Path to the config.yaml file.

    Returns:
        dict: Validated configuration dictionary.

    Raises:
        FileNotFoundError: If the config file does not exist.
        ValueError: If a required key is missing.
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(
            f"Config file not found: {config_path}\n"
            "Copy config_template.yaml to config.yaml and fill in your paths."
        )

    with open(config_path, encoding="utf-8") as fh:
        config = yaml.safe_load(fh)

    required = [
        "step4_eval_csv",
        "step5_nuclei_csv",
        "step6_counts_csv",
        "output_dir",
    ]
    missing = [k for k in required if k not in config]
    if missing:
        raise ValueError(
            f"Config is missing required keys: {missing}\n"
            "See config_template.yaml for the complete list."
        )

    # Optional keys with defaults
    config.setdefault("timing_csv", "")
    config.setdefault("step5_predictions_csv", "")
    config.setdefault("figure_dpi", 150)
    config.setdefault("bands_um", [20.0, 40.0])
    # Remembered so each output's provenance record can hash the config.
    config["_config_path"] = str(config_path)

    return config


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_step4_eval(csv_path):
    """Load step 4 per-slide detection evaluation results.

    Args:
        csv_path (str or Path): Path to hovernet_eval_ALL.csv from step 4.

    Returns:
        pd.DataFrame: One row per slide with detection metrics, QC flags,
            and GT/prediction counts per bone-proximity band.
    """
    df = pd.read_csv(csv_path)
    logger.info("Step 4 eval: %d slides loaded from %s", len(df), csv_path)
    return df


def load_step5_nuclei(csv_path):
    """Load step 5 per-nucleus labeled dataset with classifier predictions.

    Args:
        csv_path (str or Path): Path to labeled_nuclei.csv from step 5.

    Returns:
        pd.DataFrame: One row per matched nucleus with GT label, predicted
            label, bone surface distance, and slide/split metadata.
    """
    df = pd.read_csv(csv_path)
    logger.info("Step 5 nuclei: %d rows loaded from %s", len(df), csv_path)
    return df


def load_step6_counts(csv_path):
    """Load step 6 compiled cell counts with donor metadata.

    Args:
        csv_path (str or Path): Path to cell_counts_compiled.csv from step 6.

    Returns:
        pd.DataFrame: One row per slide with GT cell counts, bone area,
            and donor metadata (sex, age, block_id).
    """
    df = pd.read_csv(csv_path)
    logger.info("Step 6 counts: %d slides loaded from %s", len(df), csv_path)
    return df


def load_timing(csv_path):
    """Load step 3 per-slide HoVer-Net timing data.

    Args:
        csv_path (str or Path): Path to timing_original_hovernet.csv.

    Returns:
        pd.DataFrame: One row per slide with timing breakdown and GPU info.
            Returns empty DataFrame if file doesn't exist.
    """
    csv_path = Path(csv_path)
    if not csv_path.exists() or str(csv_path) == "":
        logger.warning("Timing CSV not found: %s", csv_path)
        return pd.DataFrame()
    df = pd.read_csv(csv_path)
    logger.info("Timing: %d slides loaded from %s", len(df), csv_path)
    return df


# ---------------------------------------------------------------------------
# Detection analysis
# ---------------------------------------------------------------------------

def detection_summary(eval_df, bands_um=(20.0, 40.0)):
    """Compute aggregate detection metrics from step 4 evaluation results.

    For each bone-proximity band, computes micro-averaged and median
    precision, recall, and F1 across all QC1-passing slides.

    Args:
        eval_df (pd.DataFrame): Step 4 evaluation results (one row per slide).
        bands_um (tuple): Bone-proximity bands to summarise.

    Returns:
        pd.DataFrame: One row per band with columns: band_um,
            n_slides, median_precision, median_recall, median_f1,
            micro_precision, micro_recall, micro_f1.
    """
    # Filter to QC1-passing slides
    df = eval_df[~eval_df["qc1_exclude"].astype(bool)].copy()

    rows = []
    for band in bands_um:
        b = int(band)
        tp_col = f"band{b}_tp"
        fp_col = f"band{b}_fp"
        fn_col = f"band{b}_fn"
        p_col = f"band{b}_precision"
        r_col = f"band{b}_recall"
        f1_col = f"band{b}_f1"

        # Per-slide metrics (for median)
        if f1_col in df.columns:
            med_p = df[p_col].median()
            med_r = df[r_col].median()
            med_f1 = df[f1_col].median()
        else:
            med_p = med_r = med_f1 = float("nan")

        # Micro-averaged (sum TP/FP/FN across slides)
        if tp_col in df.columns:
            total_tp = df[tp_col].sum()
            total_fp = df[fp_col].sum()
            total_fn = df[fn_col].sum()
            micro_p = total_tp / max(total_tp + total_fp, 1)
            micro_r = total_tp / max(total_tp + total_fn, 1)
            micro_f1 = 2 * micro_p * micro_r / max(micro_p + micro_r, 1e-9)
        else:
            micro_p = micro_r = micro_f1 = float("nan")

        rows.append({
            "band_um": band,
            "n_slides": len(df),
            "median_precision": round(med_p, 4),
            "median_recall": round(med_r, 4),
            "median_f1": round(med_f1, 4),
            "micro_precision": round(micro_p, 4),
            "micro_recall": round(micro_r, 4),
            "micro_f1": round(micro_f1, 4),
        })

    return pd.DataFrame(rows)


def detection_by_donor(eval_df, counts_df, band_um=20.0):
    """Compute per-donor detection metrics by joining eval and donor metadata.

    Args:
        eval_df (pd.DataFrame): Step 4 evaluation results.
        counts_df (pd.DataFrame): Step 6 compiled counts with donor_id column.
        band_um (float): Which bone-proximity band to summarise.

    Returns:
        pd.DataFrame: One row per donor with aggregated metrics.
    """
    df = eval_df[~eval_df["qc1_exclude"].astype(bool)].copy()
    b = int(band_um)

    # Join donor_id from counts
    donor_map = counts_df[["slide_id", "donor_id"]].drop_duplicates()
    df = df.merge(donor_map, on="slide_id", how="left")

    if "donor_id" not in df.columns or df["donor_id"].isna().all():
        logger.warning("No donor_id mapping available")
        return pd.DataFrame()

    grouped = df.groupby("donor_id").agg(
        n_slides=("slide_id", "count"),
        total_tp=(f"band{b}_tp", "sum"),
        total_fp=(f"band{b}_fp", "sum"),
        total_fn=(f"band{b}_fn", "sum"),
        median_f1=(f"band{b}_f1", "median"),
    ).reset_index()

    grouped["micro_precision"] = grouped["total_tp"] / (
        grouped["total_tp"] + grouped["total_fp"]).clip(lower=1)
    grouped["micro_recall"] = grouped["total_tp"] / (
        grouped["total_tp"] + grouped["total_fn"]).clip(lower=1)
    grouped["micro_f1"] = (
        2 * grouped["micro_precision"] * grouped["micro_recall"]
        / (grouped["micro_precision"] + grouped["micro_recall"]).clip(lower=1e-9)
    )

    return grouped


# ---------------------------------------------------------------------------
# Classification analysis
# ---------------------------------------------------------------------------

def classification_summary(nuclei_df):
    """Compute classification metrics from step 5 labeled nuclei.

    Compares the step 5 classifier's predictions against GT labels.
    If HoVer-Net PanNuke type predictions are available, also computes
    their accuracy against the binary osteoblast/osteocyte GT.

    Args:
        nuclei_df (pd.DataFrame): Step 5 labeled_nuclei.csv with columns
            gt_label, predicted_label, and optionally hovernet_type.

    Returns:
        dict: Keys: n_nuclei, accuracy, balanced_accuracy,
            per_class (dict of class → {precision, recall, f1, support}),
            and optionally hovernet_type_distribution.
    """
    if "gt_label" not in nuclei_df.columns:
        raise ValueError("nuclei_df must have a 'gt_label' column")

    result = {"n_nuclei": len(nuclei_df)}

    # Step 5 classifier performance
    if "predicted_label" in nuclei_df.columns:
        correct = (nuclei_df["gt_label"] == nuclei_df["predicted_label"]).sum()
        result["accuracy"] = round(correct / max(len(nuclei_df), 1), 4)

        # Per-class metrics
        per_class = {}
        for label in nuclei_df["gt_label"].unique():
            mask_gt = nuclei_df["gt_label"] == label
            mask_pred = nuclei_df["predicted_label"] == label
            tp = (mask_gt & mask_pred).sum()
            fp = (~mask_gt & mask_pred).sum()
            fn = (mask_gt & ~mask_pred).sum()
            prec = tp / max(tp + fp, 1)
            rec = tp / max(tp + fn, 1)
            f1 = 2 * prec * rec / max(prec + rec, 1e-9)
            per_class[label] = {
                "precision": round(float(prec), 4),
                "recall": round(float(rec), 4),
                "f1": round(float(f1), 4),
                "support": int(mask_gt.sum()),
            }
        result["per_class"] = per_class

    # HoVer-Net PanNuke type distribution (if available)
    if "hovernet_type" in nuclei_df.columns:
        type_counts = nuclei_df["hovernet_type"].value_counts().to_dict()
        result["hovernet_type_distribution"] = {
            int(k): int(v) for k, v in type_counts.items()
            if not (isinstance(k, float) and np.isnan(k))
        }

    return result


def classification_by_donor(nuclei_df, counts_df):
    """Compute per-donor classification accuracy and AUC.

    Args:
        nuclei_df (pd.DataFrame): Step 5 labeled nuclei with gt_label,
            predicted_label, and optionally bone_surface_dist_um columns.
        counts_df (pd.DataFrame): Step 6 counts with donor_id mapping.

    Returns:
        pd.DataFrame: One row per donor with accuracy, AUC, n_nuclei, and
            per-class counts.
    """
    from sklearn.metrics import roc_auc_score

    donor_map = counts_df[["slide_id", "donor_id"]].drop_duplicates()
    df = nuclei_df.merge(donor_map, on="slide_id", how="left")

    if "donor_id" not in df.columns or df["donor_id"].isna().all():
        return pd.DataFrame()

    rows = []
    for donor_id, group in df.groupby("donor_id"):
        correct = (group["gt_label"] == group["predicted_label"]).sum()
        row = {
            "donor_id": donor_id,
            "n_nuclei": len(group),
            "n_correct": int(correct),
            "accuracy": round(correct / max(len(group), 1), 4),
            "n_osteocyte_gt": int((group["gt_label"] == "osteocyte").sum()),
            "n_osteoblast_gt": int((group["gt_label"] == "osteoblast").sum()),
        }

        # Per-donor AUC (requires both classes present)
        try:
            y_binary = (group["gt_label"] == "osteoblast").astype(int)
            if y_binary.nunique() == 2 and "bone_surface_dist_um" in group.columns:
                # Osteoblasts sit on/near the bone surface (LOW distance),
                # osteocytes are embedded deeper (HIGH distance). With
                # osteoblast as the positive class, the score must be
                # inversely related to distance — use -distance.
                auc = roc_auc_score(y_binary, -group["bone_surface_dist_um"])
                row["auc"] = round(float(auc), 4)
            else:
                row["auc"] = float("nan")
        except Exception:
            row["auc"] = float("nan")

        rows.append(row)

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Detection by cell type
# ---------------------------------------------------------------------------

def detection_by_cell_type(eval_df, nuclei_df, counts_df, band_um=20.0):
    """Compute detection sensitivity per cell type (osteocyte vs osteoblast).

    Uses the matched nuclei from step 5 to determine which GT cell types
    were successfully detected by HoVer-Net within each band.

    Args:
        eval_df (pd.DataFrame): Step 4 evaluation results.
        nuclei_df (pd.DataFrame): Step 5 labeled nuclei with gt_label.
        counts_df (pd.DataFrame): Step 6 counts.
        band_um (float): Bone-proximity band.

    Returns:
        pd.DataFrame: One row per cell type with detection count,
            GT count, and sensitivity.
    """
    # GT counts per type from step 6
    rows = []
    for cell_type in ["osteocyte", "osteoblast"]:
        # From labeled nuclei (matched detections)
        matched = nuclei_df[nuclei_df["gt_label"] == cell_type]
        n_detected = len(matched)

        # Total GT from step 6
        col_map = {"osteocyte": "Osteocytes", "osteoblast": "Osteoblasts"}
        gt_col = col_map.get(cell_type)
        n_gt_total = int(counts_df[gt_col].sum()) if gt_col in counts_df.columns else 0

        sensitivity = n_detected / max(n_gt_total, 1)

        rows.append({
            "cell_type": cell_type,
            "n_detected": n_detected,
            "n_gt_total": n_gt_total,
            "sensitivity": round(sensitivity, 4),
        })

    return pd.DataFrame(rows)


def fp_rate_per_mm2(eval_df, counts_df, band_um=20.0):
    """Compute false positive rate per mm² of bone area.

    Args:
        eval_df (pd.DataFrame): Step 4 evaluation with band TP/FP columns.
        counts_df (pd.DataFrame): Step 6 with bone_area_mm2.

    Returns:
        pd.DataFrame: One row per slide with fp_count, bone_area_mm2,
            fp_per_mm2.
    """
    b = int(band_um)
    fp_col = f"band{b}_fp"
    if fp_col not in eval_df.columns:
        return pd.DataFrame()

    df = eval_df[~eval_df["qc1_exclude"].astype(bool)].copy()
    merged = df[["slide_id", fp_col]].merge(
        counts_df[["slide_id", "bone_area_mm2"]],
        on="slide_id", how="inner",
    )
    merged["fp_per_mm2"] = merged[fp_col] / merged["bone_area_mm2"].clip(lower=0.01)
    merged.rename(columns={fp_col: "fp_count"}, inplace=True)

    return merged


# ---------------------------------------------------------------------------
# GEE comparison: GT counts vs classifier-predicted counts
# ---------------------------------------------------------------------------

def gee_comparison(counts_df, predictions_csv_path, exclusion=None):
    """Compare sex/age GEE results using GT vs classifier-predicted counts.

    Fits the same Negative Binomial GEE model as step 6 on both the GT
    annotation counts and the step 5 classifier predictions, then returns
    both sets of rate ratios side-by-side for comparison.

    This answers the key question: does the automated pipeline reproduce
    the human-observed biological findings (e.g. the osteoblast sex effect)?

    Args:
        counts_df (pd.DataFrame): Step 6 compiled counts (GT annotations)
            with columns: slide_id, donor_id, sex, age, block_id,
            bone_area_mm2, Osteocytes, Osteoblasts.
        predictions_csv_path (str or Path): Path to step 5
            predicted_cell_counts.csv with columns: slide_id,
            n_osteocyte, n_osteoblast.
        exclusion (slide_exclusion.SlideExclusion or None): slides to
            leave out of both the counts and the re-read predictions
            (see ``pipeline/slide_exclusion.py``). Default None keeps
            every slide, as before.

    Returns:
        pd.DataFrame: Comparison table. Columns (verified against the
            implementation 2026-05-01 — earlier docstring versions
            said `CI_lo` / `CI_hi`, which was wrong):
                cell_type, source (GT / classifier),
                RR_sex_F, CI_lo_sex, CI_hi_sex, p_sex,
                RR_age_10y, CI_lo_age, CI_hi_age, p_age,
                n_slides, converged.
            Schema is pinned by
            `pipeline/step6_statistics/test_gee_comparison.py::
            test_schema_matches_validate_gee_refit_contract` —
            renaming a column here without updating the contract
            (and the consumers in `scripts/release/`) will fail CI.
            Returns empty DataFrame if statsmodels is not available
            or predictions CSV doesn't exist.
    """
    sm, GEE, NegativeBinomial, Exchangeable = _safe_import_statsmodels()
    if sm is None:
        logger.warning("statsmodels not available — skipping GEE comparison")
        return pd.DataFrame()

    predictions_csv_path = Path(predictions_csv_path)
    if not predictions_csv_path.exists() or str(predictions_csv_path) == "":
        logger.warning("Step 5 predictions CSV not found: %s", predictions_csv_path)
        return pd.DataFrame()

    pred_df = pd.read_csv(predictions_csv_path)
    logger.info("Step 5 predictions: %d slides loaded", len(pred_df))
    # This function re-reads the predictions itself, so it applies the
    # exclusion list here as well (to both tables).
    pred_df, _ = slide_exclusion.filter_frame(
        exclusion, pred_df, "step 6 GEE Set B (predictions CSV)", require="all_or_none")
    counts_df, _ = slide_exclusion.filter_frame(
        exclusion, counts_df, "step 6 GEE Set B (counts)", require="all_or_none")

    # Merge predictions with donor metadata and bone area
    merged = pred_df.merge(
        counts_df[["slide_id", "donor_id", "sex", "age", "block_id", "bone_area_mm2"]],
        on="slide_id", how="inner",
    )
    if merged.empty:
        logger.warning("No overlapping slides between predictions and counts")
        return pd.DataFrame()

    rows = []
    cell_types = [
        ("Osteocytes", "n_osteocyte"),
        ("Osteoblasts", "n_osteoblast"),
    ]

    for ct_name, pred_col in cell_types:
        gt_col = ct_name

        for source, count_col, source_df in [
            ("GT", gt_col, counts_df),
            ("classifier", pred_col, merged),
        ]:
            if count_col not in source_df.columns:
                continue

            try:
                df = source_df.copy() if source == "GT" else merged.copy()
                df["cell_count"] = df[count_col].astype(float)
                df["log_area"] = np.log(df["bone_area_mm2"].clip(lower=0.01))
                df["sex"] = pd.Categorical(df["sex"], categories=["M", "F"])

                # Fit GEE
                formula = "cell_count ~ sex + age"
                model = GEE.from_formula(
                    formula,
                    groups="donor_id",
                    data=df,
                    family=NegativeBinomial(alpha=1.0),
                    cov_struct=Exchangeable(),
                    offset=df["log_area"],
                )
                result = model.fit(maxiter=200)

                # Extract rate ratios
                params = result.params
                bse = result.bse

                rr_sex = np.exp(params.get("sex[T.F]", 0))
                ci_lo_sex = np.exp(params.get("sex[T.F]", 0) - 1.96 * bse.get("sex[T.F]", 0))
                ci_hi_sex = np.exp(params.get("sex[T.F]", 0) + 1.96 * bse.get("sex[T.F]", 0))
                p_sex = float(result.pvalues.get("sex[T.F]", 1.0))

                rr_age = np.exp(params.get("age", 0) * 10)
                ci_lo_age = np.exp((params.get("age", 0) - 1.96 * bse.get("age", 0)) * 10)
                ci_hi_age = np.exp((params.get("age", 0) + 1.96 * bse.get("age", 0)) * 10)
                p_age = float(result.pvalues.get("age", 1.0))

                rows.append({
                    "cell_type": ct_name,
                    "source": source,
                    "RR_sex_F": round(rr_sex, 4),
                    "CI_lo_sex": round(ci_lo_sex, 4),
                    "CI_hi_sex": round(ci_hi_sex, 4),
                    "p_sex": round(p_sex, 4),
                    "RR_age_10y": round(rr_age, 4),
                    "CI_lo_age": round(ci_lo_age, 4),
                    "CI_hi_age": round(ci_hi_age, 4),
                    "p_age": round(p_age, 4),
                    "n_slides": len(df),
                    "converged": result.converged,
                })

            except Exception as exc:
                logger.error("GEE failed for %s (%s): %s", ct_name, source, exc)
                rows.append({
                    "cell_type": ct_name,
                    "source": source,
                    "error": str(exc),
                })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Timing analysis
# ---------------------------------------------------------------------------

def timing_summary(timing_df):
    """Summarise HoVer-Net inference timing by GPU type.

    Args:
        timing_df (pd.DataFrame): Step 3 timing CSV.

    Returns:
        pd.DataFrame: One row per GPU type with median/min/max inference
            time, total slides, and total GPU-hours.
    """
    if timing_df.empty:
        return pd.DataFrame()

    df = timing_df[timing_df["status"] == "OK"].copy()
    df["infer_min"] = df["infer_sec"] / 60.0

    rows = []
    for gpu, group in df.groupby("gpu"):
        rows.append({
            "gpu": gpu,
            "n_slides": len(group),
            "median_min": round(group["infer_min"].median(), 1),
            "min_min": round(group["infer_min"].min(), 1),
            "max_min": round(group["infer_min"].max(), 1),
            "total_hours": round(group["infer_min"].sum() / 60, 1),
            "median_nuclei": int(group["n_nuclei"].median()),
        })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Density comparison (GT counts vs HoVer-Net detection counts)
# ---------------------------------------------------------------------------

def density_comparison(eval_df, counts_df):
    """Compare HoVer-Net detection counts to GT annotation counts per slide.

    Joins step 4 detection counts with step 6 GT counts to show how
    HoVer-Net's generic nuclear detection relates to expert-annotated
    osteocyte/osteoblast counts.

    Args:
        eval_df (pd.DataFrame): Step 4 evaluation with n_pred_total column.
        counts_df (pd.DataFrame): Step 6 with Osteocytes, Osteoblasts columns.

    Returns:
        pd.DataFrame: One row per slide with gt_total, hovernet_total,
            ratio, bone_area_mm2, and donor metadata.
    """
    counts = counts_df.copy()
    counts["gt_total"] = counts.get("Osteocytes", 0) + counts.get("Osteoblasts", 0)

    merged = eval_df[["slide_id", "n_pred_total"]].merge(
        counts[["slide_id", "gt_total", "bone_area_mm2", "donor_id", "sex", "age"]],
        on="slide_id",
        how="inner",
    )
    merged.rename(columns={"n_pred_total": "hovernet_total"}, inplace=True)
    merged["ratio"] = merged["hovernet_total"] / merged["gt_total"].clip(lower=1)
    merged["gt_density"] = merged["gt_total"] / merged["bone_area_mm2"].clip(lower=0.01)
    merged["hovernet_density"] = merged["hovernet_total"] / merged["bone_area_mm2"].clip(lower=0.01)

    return merged


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run_comparison(config):
    """Run the full step 6 comparison analysis.

    Loads all upstream outputs, computes detection and classification
    summaries, and writes result CSVs and figures to the output directory.

    Args:
        config (dict): Configuration from load_config().

    Returns:
        dict: Summary statistics including detection_summary,
            classification_summary, timing_summary DataFrames.
    """
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    eval_df = load_step4_eval(config["step4_eval_csv"])
    nuclei_df = load_step5_nuclei(config["step5_nuclei_csv"])
    counts_df = load_step6_counts(config["step6_counts_csv"])

    timing_df = pd.DataFrame()
    if config.get("timing_csv"):
        timing_df = load_timing(config["timing_csv"])

    # Exclusion list (config key excluded_slides). Each input may come from
    # an upstream run that already applied it, so "all or none" of the listed
    # slides may be present in each table.
    exclusion = slide_exclusion.from_config(config)
    excl_infos = {}
    eval_df, excl_infos["step4_eval_csv"] = slide_exclusion.filter_frame(
        exclusion, eval_df, "step 6 comparison (step4_eval_csv)")
    nuclei_df, excl_infos["step5_nuclei_csv"] = slide_exclusion.filter_frame(
        exclusion, nuclei_df, "step 6 comparison (step5_nuclei_csv)")
    counts_df, excl_infos["step6_counts_csv"] = slide_exclusion.filter_frame(
        exclusion, counts_df, "step 6 comparison (step6_counts_csv)")
    if not timing_df.empty and "slide_id" in timing_df.columns:
        # Timing has one row per run (a slide can have several), not per slide.
        timing_df, excl_infos["timing_csv"] = slide_exclusion.filter_frame(
            exclusion, timing_df, "step 6 comparison (timing_csv)")

    bands = config.get("bands_um", [20.0, 40.0])

    # Detection analysis
    det_summary = detection_summary(eval_df, bands_um=bands)
    det_summary.to_csv(output_dir / "detection_summary.csv", index=False)
    logger.info("Detection summary:\n%s", det_summary.to_string(index=False))

    det_donor = detection_by_donor(eval_df, counts_df, band_um=bands[0])
    if not det_donor.empty:
        det_donor.to_csv(output_dir / "detection_by_donor.csv", index=False)

    # Classification analysis
    class_summary = classification_summary(nuclei_df)
    logger.info("Classification: n=%d, accuracy=%.4f",
                class_summary["n_nuclei"],
                class_summary.get("accuracy", 0))

    class_donor = classification_by_donor(nuclei_df, counts_df)
    if not class_donor.empty:
        class_donor.to_csv(output_dir / "classification_by_donor.csv", index=False)

    # Timing analysis
    time_summary = pd.DataFrame()
    if not timing_df.empty:
        time_summary = timing_summary(timing_df)
        time_summary.to_csv(output_dir / "timing_summary.csv", index=False)
        logger.info("Timing summary:\n%s", time_summary.to_string(index=False))

    # Detection by cell type
    det_by_type = detection_by_cell_type(eval_df, nuclei_df, counts_df, band_um=bands[0])
    if not det_by_type.empty:
        det_by_type.to_csv(output_dir / "detection_by_cell_type.csv", index=False)
        logger.info("Detection by cell type:\n%s", det_by_type.to_string(index=False))

    # False positive rate per mm²
    fp_df = fp_rate_per_mm2(eval_df, counts_df, band_um=bands[0])
    if not fp_df.empty:
        fp_df.to_csv(output_dir / "fp_rate_per_mm2.csv", index=False)
        logger.info("Median FP/mm²: %.1f", fp_df["fp_per_mm2"].median())

    # Density comparison
    density_df = density_comparison(eval_df, counts_df)
    if not density_df.empty:
        density_df.to_csv(output_dir / "density_comparison.csv", index=False)

    # GEE comparison: GT counts vs classifier-predicted counts
    gee_df = pd.DataFrame()
    if config.get("step5_predictions_csv"):
        gee_df = gee_comparison(counts_df, config["step5_predictions_csv"],
                                exclusion=exclusion)
        if not gee_df.empty:
            gee_df.to_csv(output_dir / "gee_comparison.csv", index=False)
            logger.info("GEE comparison:\n%s", gee_df.to_string(index=False))

    # Provenance sidecar beside every CSV written above.
    record = slide_exclusion.provenance_record(
        "pipeline/step6_statistics/step6_utils.run_comparison", exclusion,
        slides_in=excl_infos["step6_counts_csv"]["slides_in"],
        slides_out=excl_infos["step6_counts_csv"]["slides_out"],
        excluded=excl_infos["step6_counts_csv"]["excluded"],
        config_path=config.get("_config_path"),
        extra={"per_input": excl_infos},
    )
    written = {  # only files this call wrote, not leftovers of an earlier run
        "detection_summary.csv": True,
        "detection_by_donor.csv": not det_donor.empty,
        "classification_by_donor.csv": not class_donor.empty,
        "timing_summary.csv": not time_summary.empty,
        "detection_by_cell_type.csv": not det_by_type.empty,
        "fp_rate_per_mm2.csv": not fp_df.empty,
        "density_comparison.csv": not density_df.empty,
        "gee_comparison.csv": not gee_df.empty,
    }
    for name, was_written in written.items():
        if was_written and (output_dir / name).exists():
            slide_exclusion.write_provenance(output_dir / name, record)

    return {
        "detection_summary": det_summary,
        "detection_by_donor": det_donor,
        "detection_by_cell_type": det_by_type,
        "fp_rate_per_mm2": fp_df,
        "classification_summary": class_summary,
        "classification_by_donor": class_donor,
        "timing_summary": time_summary,
        "density_comparison": density_df,
        "gee_comparison": gee_df,
    }
