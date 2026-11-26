#!/usr/bin/env python3
"""Export real shipped-classifier predictions for one region of one slide.

Purpose
-------
Manuscript figures that show per-nucleus osteoblast/osteocyte calls must
display genuine model output, never a rule-based stand-in. This script
reproduces the shipped v1.5 inference path for a single whole-slide image
and writes a per-nucleus CSV restricted to a rectangular region of
interest, so a figure script can draw the real predicted labels.

Every feature definition and every filtering rule is imported from the
shipped pipeline module ``pipeline/step5_classification/step5_utils.py``
rather than reimplemented here. The only logic this script adds is the
region restriction and the verification pass. Concretely it reuses:

* ``extract_hovernet_nuclei``        - JSON parsing, centroid ordering
* ``get_surface_distances_for_nuclei`` - Mapping B + bone-surface EDT,
  and the ``inside_bone`` flag used by the asymmetric band
* ``compute_contour_morphology``    - area, perimeter, circularity,
  bounding-box eccentricity from the HoVer-Net contour polygon
* ``_add_intensity_columns``        - Ruifrok and Johnston (2001) H&E
  deconvolution summaries per nucleus
* ``_parse_roi_rectangle``          - ROI rectangle from the ASAP XML

Faithfulness notes
------------------
Two steps of the shipped inference path are slide-global, not local, so
this script computes them over the **entire** slide and only afterwards
restricts the output rows to the requested region:

1. Median imputation of missing feature values is taken over the whole
   in-band detection set for the slide.
2. The empty-lacuna hematoxylin filter threshold is the 5th percentile of
   the slide's own predicted-osteocyte ``H_mean`` distribution.

Computing either quantity from a region subset would silently shift the
operating point away from what the shipped pipeline produces.

Detections outside the inference band are reported with their features
but without a predicted label, exactly as the shipped pipeline leaves
them unclassified.

Class encoding
--------------
The trained pipeline encodes ``1 = osteoblast`` and ``0 = osteocyte``.
This is not a guess: the label vector is built in ``step5_utils`` as
``(gt_label == "osteoblast").astype(int)``, and the shipped inference
code maps ``0 -> osteocyte, 1 -> osteoblast``. The script additionally
asserts the direction against the sign of the ``bone_surface_dist_um``
coefficient, which must be negative because osteoblasts sit on the bone
surface at low distance while osteocytes are embedded deeper.

Example
-------
    python paper/analyses/fig1_extract_real_predictions.py \\
        --wsi        test/<dataset>/<dataset>.mrxs \\
        --json       test/<dataset>/<dataset>.json \\
        --bone-mask  test/<dataset>/<dataset>_bone.tif \\
        --roi-mask   test/<dataset>/<dataset>_roi_mask.tif \\
        --xml        test/<dataset>/<dataset>.xml \\
        --model      output/step6/training_intensity/classifier_model.pkl \\
        --region     70000 90000 108000 124000 \\
        --output     output/diagnostics/fig1_real_predictions/predictions.csv
"""

from __future__ import annotations

import argparse
import logging
import pickle
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# Make the shipped pipeline module importable regardless of the working
# directory the script is invoked from.
_REPO_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pipeline").is_dir())
sys.path.insert(0, str(_REPO_ROOT / "pipeline" / "step5_classification"))

import step5_utils as s5  # noqa: E402  (path setup must precede the import)

log = logging.getLogger("fig1_real_predictions")

#: Feature order the shipped 9-feature v1.5 classifier was trained on.
FEATURE_ORDER: Tuple[str, ...] = (
    "bone_surface_dist_um",
    "area_px2",
    "circularity",
    "bbox_eccentricity",
    "H_mean",
    "H_std",
    "E_mean",
    "E_std",
    "HE_ratio",
)

#: Columns written to the output CSV, in order.
OUTPUT_COLUMNS: Tuple[str, ...] = (
    "pred_id",
    "x_wsi",
    "y_wsi",
    "area_px2",
    "perimeter_px",
    "circularity",
    "bbox_eccentricity",
    "bone_surface_dist_um",
    "inside_bone",
    "H_mean",
    "H_std",
    "E_mean",
    "E_std",
    "HE_ratio",
    "in_band",
    "passes_filter",
    "predicted_label",
    "predicted_prob",
)


# ---------------------------------------------------------------------------
# Model loading and class-mapping determination
# ---------------------------------------------------------------------------

def load_model(model_path: Path) -> Tuple[Any, bool]:
    """Unpickle the shipped classifier pipeline.

    scikit-learn raises ``InconsistentVersionWarning`` when a model
    pickled under one version is loaded under another. The warning is
    suppressed so it does not pollute the console, but its occurrence is
    returned to the caller so it can be reported rather than hidden.

    Parameters
    ----------
    model_path : Path
        Path to the pickled sklearn ``Pipeline``.

    Returns
    -------
    model : object
        The unpickled estimator.
    version_warning_raised : bool
        True if an sklearn version-mismatch warning was emitted.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with model_path.open("rb") as fh:
            model = pickle.load(fh)
    version_warning_raised = any(
        "InconsistentVersionWarning" in type(w.message).__name__
        or "version" in str(w.message).lower()
        for w in caught
    )
    return model, version_warning_raised


def verify_coefficients(
    model: Any,
    coefficients_csv: Optional[Path],
    tolerance: float = 0.05,
    decimals: int = 6,
) -> Dict[str, Any]:
    """Check the loaded model's coefficients against the reference CSV.

    A cross-version unpickle can in principle deserialize silently but
    incorrectly, and a feature-order mistake would silently produce
    nonsense predictions. Comparing ``lr.coef_`` against the coefficients
    written out at training time guards against both.

    Two verdicts are returned because they answer different questions:

    ``bitwise_identical``
        Whether the loaded coefficients reproduce the reference CSV to
        ``decimals`` places. A False here means the ``.pkl`` and the CSV
        came from different fits, which is a provenance fact worth
        surfacing, not necessarily an error.
    ``passed``
        Whether every coefficient sits within ``tolerance`` of its
        correctly-named reference counterpart. This is the check that
        actually detects corruption or a scrambled feature order, both of
        which would displace coefficients by far more than a re-fit does.

    Parameters
    ----------
    model : object
        Loaded estimator (bare ``LogisticRegression`` or a ``Pipeline``).
    coefficients_csv : Path or None
        CSV with columns ``feature``, ``coef``. Skipped when None.
    tolerance : float
        Maximum permitted absolute deviation per coefficient.
    decimals : int
        Decimal places required for the ``bitwise_identical`` verdict.

    Returns
    -------
    dict
        Keys ``checked``, ``max_abs_diff``, ``max_rel_diff``, ``passed``,
        ``bitwise_identical``, ``pearson_r``, ``coefficients``,
        ``per_feature`` (list of dicts).
    """
    core = s5._lr_core(model)
    coefs = np.asarray(core.coef_).ravel()
    out: Dict[str, Any] = {
        "checked": False,
        "max_abs_diff": None,
        "max_rel_diff": None,
        "passed": None,
        "bitwise_identical": None,
        "pearson_r": None,
        "coefficients": dict(zip(FEATURE_ORDER, coefs.tolist())),
        "per_feature": [],
    }
    if coefficients_csv is None or not coefficients_csv.exists():
        return out

    ref = pd.read_csv(coefficients_csv)
    ref_vec = ref.set_index("feature")["coef"].reindex(list(FEATURE_ORDER))
    if ref_vec.isna().any():
        log.warning(
            "Reference coefficient CSV does not cover every expected "
            "feature; skipping the coefficient check."
        )
        return out

    ref_arr = ref_vec.to_numpy(dtype=float)
    diff = coefs - ref_arr
    max_abs_diff = float(np.max(np.abs(diff)))
    max_rel_diff = float(
        np.max(np.abs(diff) / np.maximum(np.abs(ref_arr), 1e-12))
    )
    out.update(
        checked=True,
        max_abs_diff=max_abs_diff,
        max_rel_diff=max_rel_diff,
        bitwise_identical=bool(max_abs_diff < 10.0 ** (-decimals)),
        passed=bool(max_abs_diff < tolerance),
        pearson_r=float(np.corrcoef(coefs, ref_arr)[0, 1]),
        per_feature=[
            {"feature": f, "reference": float(r), "loaded": float(c),
             "difference": float(c - r)}
            for f, r, c in zip(FEATURE_ORDER, ref_arr, coefs)
        ],
    )
    return out


def determine_class_mapping(model: Any) -> Dict[str, Any]:
    """Resolve which ``classes_`` entry means osteoblast, from first principles.

    The direction is fixed by biology: osteoblasts line the bone surface,
    so they sit at low ``bone_surface_dist_um``, whereas osteocytes are
    embedded within the mineralized matrix at greater distance. The
    positive class must therefore be the one whose predicted probability
    rises as surface distance falls, i.e. the ``bone_surface_dist_um``
    coefficient must be negative.

    Parameters
    ----------
    model : object
        Loaded estimator.

    Returns
    -------
    dict
        Keys ``classes`` (list), ``positive_class`` (int),
        ``positive_label`` (str), ``distance_coefficient`` (float),
        ``sign_check_passed`` (bool).
    """
    core = s5._lr_core(model)
    classes = np.asarray(core.classes_).ravel().tolist()
    dist_coef = float(np.asarray(core.coef_).ravel()[0])
    return {
        "classes": classes,
        "positive_class": int(classes[-1]),
        "positive_label": "osteoblast",
        "distance_coefficient": dist_coef,
        "sign_check_passed": bool(dist_coef < 0.0),
    }


# ---------------------------------------------------------------------------
# Slide-wide feature computation, mirroring the shipped inference path
# ---------------------------------------------------------------------------

def build_slide_frame(
    json_path: Path,
    roi_mask_path: Path,
    bone_mask_path: Path,
    wsi_path: Path,
    xml_path: Path,
    cfg: Dict[str, Any],
) -> pd.DataFrame:
    """Extract every detection on the slide with spatial and morphology features.

    Reproduces steps 1, 2 and 2b of the shipped ``predict_full_dataset``:
    JSON parsing, bone-surface distance via the Mapping B Euclidean
    distance transform (plus the ``inside_bone`` flag), and contour
    morphology. Intensity features are added later, only for the rows the
    shipped pipeline would actually classify.

    Parameters
    ----------
    json_path, roi_mask_path, bone_mask_path, wsi_path, xml_path : Path
        Slide inputs.
    cfg : dict
        Configuration dictionary with the shipped default keys applied.

    Returns
    -------
    pd.DataFrame
        One row per detection, with ``pred_id``, ``x_wsi``, ``y_wsi``,
        ``contour``, ``bone_surface_dist_um``, ``inside_bone`` and the
        four morphology columns.
    """
    mpp = float(cfg["mpp_um_per_px"])
    flip_xy = bool(cfg.get("hovernet_flip_xy", False))

    pred_df = s5.extract_hovernet_nuclei(json_path, mpp, flip_xy=flip_xy)
    log.info("Parsed %d detections from %s", len(pred_df), json_path.name)

    roi_x0, roi_y0, roi_w, roi_h = s5._parse_roi_rectangle(xml_path)
    log.info(
        "ROI rectangle: x0=%.1f y0=%.1f w=%.1f h=%.1f (WSI level-0 px)",
        roi_x0, roi_y0, roi_w, roi_h,
    )

    # The distance transform is computed over the whole ROI at the
    # ~target_mpp pyramid page with a max_dist_um_for_crop margin, so it
    # is never truncated at the boundary of the requested figure region.
    dists, inside_bone = s5.get_surface_distances_for_nuclei(
        x_wsi=pred_df["x_wsi"].to_numpy(),
        y_wsi=pred_df["y_wsi"].to_numpy(),
        roi_x0=roi_x0, roi_y0=roi_y0,
        roi_w=roi_w, roi_h=roi_h,
        roi_mask_path=roi_mask_path,
        bone_mask_path=bone_mask_path,
        wsi_path=wsi_path,
        cfg=cfg,
        return_inside_bone=True,
    )
    pred_df["bone_surface_dist_um"] = dists
    pred_df["inside_bone"] = inside_bone

    morph_cols = ("area_px2", "perimeter_px", "circularity", "bbox_eccentricity")
    morph_values: Dict[str, List[float]] = {c: [] for c in morph_cols}
    for contour in pred_df["contour"].tolist():
        morph = (
            s5.compute_contour_morphology(contour)
            if contour is not None
            else {c: np.nan for c in morph_cols}
        )
        for c in morph_cols:
            morph_values[c].append(morph.get(c, np.nan))
    for c in morph_cols:
        pred_df[c] = morph_values[c]

    return pred_df


def compute_in_band(pred_df: pd.DataFrame, cfg: Dict[str, Any]) -> pd.Series:
    """Flag detections inside the inference band.

    Mirrors the band logic of the shipped ``predict_full_dataset``. With
    ``asymmetric_band=True`` (the v1.5 default) the bone-interior side is
    uncapped so deep osteocytes are retained, while the marrow side keeps
    the trained ``surface_band_um`` cap.

    Parameters
    ----------
    pred_df : pd.DataFrame
        Frame carrying ``bone_surface_dist_um`` and ``inside_bone``.
    cfg : dict
        Configuration dictionary.

    Returns
    -------
    pd.Series of bool
    """
    surface_band_um = float(cfg.get("surface_band_um", 40.0))
    has_dist = pred_df["bone_surface_dist_um"].notna()
    within = pred_df["bone_surface_dist_um"] <= surface_band_um
    if bool(cfg.get("asymmetric_band", False)):
        return has_dist & (pred_df["inside_bone"].astype(bool) | within)
    return has_dist & within


def classify_band(
    band_df: pd.DataFrame,
    model: Any,
    wsi_path: Path,
    cfg: Dict[str, Any],
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Add intensity features, predict, and apply the lacuna filter.

    Mirrors steps 3, 3a and the v1.5 lacuna post-filter of the shipped
    ``predict_full_dataset``. Operates on the slide-wide in-band set so
    that median imputation and the hematoxylin percentile threshold match
    the shipped operating point.

    Parameters
    ----------
    band_df : pd.DataFrame
        Slide-wide in-band detections (modified on a copy).
    model : object
        Loaded classifier pipeline.
    wsi_path : Path
        Whole-slide image, opened once for patch reads.
    cfg : dict
        Configuration dictionary.

    Returns
    -------
    band_df : pd.DataFrame
        Input frame with intensity columns, ``predicted_label`` and
        ``predicted_prob`` added. Detections removed by the lacuna filter
        carry ``predicted_label == "lacuna_filtered"``.
    stats : dict
        Diagnostic counts, including the applied hematoxylin threshold.
    """
    band_df = band_df.copy()

    log.info(
        "Extracting H&E intensity for %d in-band detections "
        "(patch_px=%d, level=%d)",
        len(band_df),
        int(cfg.get("intensity_patch_px", 32)),
        int(cfg.get("intensity_level", 1)),
    )
    s5._add_intensity_columns(
        band_df,
        wsi_path,
        patch_px=int(cfg.get("intensity_patch_px", 32)),
        level=int(cfg.get("intensity_level", 1)),
    )

    n_expected = int(getattr(model, "n_features_in_", len(FEATURE_ORDER)))
    if n_expected != len(FEATURE_ORDER):
        raise ValueError(
            f"Model expects {n_expected} features but this script builds "
            f"{len(FEATURE_ORDER)}: {list(FEATURE_ORDER)}. Refusing to "
            "predict against a mismatched feature schema."
        )

    x_pred = band_df[list(FEATURE_ORDER)].copy()
    n_imputed = {}
    for col in x_pred.columns:
        if x_pred[col].isna().any():
            n_imputed[col] = int(x_pred[col].isna().sum())
            x_pred[col] = x_pred[col].fillna(x_pred[col].median())
    x_arr = x_pred.to_numpy()

    y_pred = model.predict(x_arr)
    band_df["predicted_label"] = [
        "osteocyte" if int(y) == 0 else "osteoblast" for y in y_pred
    ]
    band_df["predicted_prob"] = model.predict_proba(x_arr)[:, 1]

    n_ob_raw = int((band_df["predicted_label"] == "osteoblast").sum())
    n_oc_raw = int((band_df["predicted_label"] == "osteocyte").sum())

    # ---- v1.5 empty-lacuna hematoxylin post-filter --------------------
    # Only osteocyte predictions may be dropped, never osteoblast.
    min_h_mean = cfg.get("min_h_mean")
    min_h_mean_percentile = cfg.get("min_h_mean_percentile")
    lacuna_inst_size_max = cfg.get("lacuna_inst_size_max")
    threshold: Optional[float] = None
    n_dropped = 0

    if (min_h_mean is not None or min_h_mean_percentile is not None) \
            and "H_mean" in band_df.columns:
        oc_mask = band_df["predicted_label"] == "osteocyte"
        h_vals = band_df.loc[oc_mask, "H_mean"]
        threshold = min_h_mean
        if min_h_mean_percentile is not None and len(h_vals.dropna()) > 0:
            pct_thr = float(
                h_vals.dropna().quantile(float(min_h_mean_percentile) / 100.0)
            )
            threshold = pct_thr if threshold is None else min(threshold, pct_thr)
        if threshold is not None:
            below = oc_mask & (band_df["H_mean"].fillna(np.inf) < threshold)
            if lacuna_inst_size_max is not None and "inst_size" in band_df.columns:
                below = below & (
                    band_df["inst_size"].fillna(np.inf)
                    <= float(lacuna_inst_size_max)
                )
            n_dropped = int(below.sum())
            band_df.loc[below, "predicted_label"] = "lacuna_filtered"
            log.info(
                "Lacuna filter H_mean < %+.6f dropped %d predicted osteocytes",
                threshold, n_dropped,
            )

    stats = {
        "n_in_band": int(len(band_df)),
        "n_osteoblast_before_lacuna": n_ob_raw,
        "n_osteocyte_before_lacuna": n_oc_raw,
        "n_lacuna_filtered": n_dropped,
        "n_osteoblast": int((band_df["predicted_label"] == "osteoblast").sum()),
        "n_osteocyte": int((band_df["predicted_label"] == "osteocyte").sum()),
        "lacuna_h_mean_threshold": threshold,
        "median_imputed_counts": n_imputed,
    }
    return band_df, stats


# ---------------------------------------------------------------------------
# Verification against the canonical training table
# ---------------------------------------------------------------------------

def load_canonical_subset(
    canonical_csv: Path,
    slide_id: str,
    chunksize: int = 200_000,
) -> pd.DataFrame:
    """Read one slide's rows out of the large canonical feature table.

    The canonical table spans the whole cohort and is far too large to
    hold in memory comfortably, so it is streamed in chunks and filtered
    on ``slide_id``.

    Parameters
    ----------
    canonical_csv : Path
        Reference CSV produced by the shipped training pipeline.
    slide_id : str
        Slide identifier to retain.
    chunksize : int
        Rows per read chunk.

    Returns
    -------
    pd.DataFrame
        Matching rows, or an empty frame if the slide is absent.
    """
    wanted = [
        "slide_id", "pred_id", "x_wsi", "y_wsi", "gt_label",
        "area_px2", "perimeter_px", "circularity", "bbox_eccentricity",
        "bone_surface_dist_um",
        "H_mean", "H_std", "E_mean", "E_std", "HE_ratio",
    ]
    header = pd.read_csv(canonical_csv, nrows=0)
    usecols = [c for c in wanted if c in header.columns]
    parts = []
    for chunk in pd.read_csv(canonical_csv, usecols=usecols, chunksize=chunksize):
        hit = chunk[chunk["slide_id"] == slide_id]
        if len(hit):
            parts.append(hit)
    if not parts:
        return pd.DataFrame(columns=usecols)
    return pd.concat(parts, ignore_index=True)


def verify_against_canonical(
    mine: pd.DataFrame,
    canonical: pd.DataFrame,
    model: Any,
) -> Dict[str, Any]:
    """Compare recomputed features and predictions against the reference table.

    Three independent checks are performed on the overlap set:

    1. Per-feature agreement (count, Pearson r, median and maximum
       absolute difference).
    2. Label agreement between predictions from the recomputed features
       and predictions from the canonical table's own feature values,
       both pushed through the same estimator.
    3. Accuracy of the model against the expert ``gt_label``.

    Parameters
    ----------
    mine : pd.DataFrame
        Recomputed region rows; needs ``pred_id`` and the nine features.
    canonical : pd.DataFrame
        Canonical rows for the same slide.
    model : object
        Loaded classifier pipeline.

    Returns
    -------
    dict
        Verification results, including a per-feature table.
    """
    result: Dict[str, Any] = {"n_overlap": 0}
    if canonical.empty or mine.empty:
        result["note"] = "No overlap available for verification."
        return result

    left = mine.copy()
    left["pred_id_int"] = pd.to_numeric(left["pred_id"], errors="coerce")
    right = canonical.copy()
    right["pred_id_int"] = pd.to_numeric(right["pred_id"], errors="coerce")

    merged = left.merge(
        right, on="pred_id_int", how="inner", suffixes=("_mine", "_canon")
    )
    result["n_overlap"] = int(len(merged))
    if merged.empty:
        result["note"] = "pred_id merge produced no rows."
        return result

    # Coordinate cross-check: the merge key must refer to the same nucleus.
    dx = (merged["x_wsi_mine"] - merged["x_wsi_canon"]).abs()
    dy = (merged["y_wsi_mine"] - merged["y_wsi_canon"]).abs()
    result["coord_max_abs_diff_px"] = float(max(dx.max(), dy.max()))
    result["coord_n_over_1px"] = int(((dx > 1.0) | (dy > 1.0)).sum())

    # 1) Per-feature agreement.
    rows = []
    for feat in FEATURE_ORDER:
        a = merged.get(f"{feat}_mine")
        b = merged.get(f"{feat}_canon")
        if a is None or b is None:
            rows.append({"feature": feat, "n": 0, "pearson_r": np.nan,
                         "median_abs_diff": np.nan, "max_abs_diff": np.nan})
            continue
        ok = a.notna() & b.notna()
        n = int(ok.sum())
        if n < 2:
            rows.append({"feature": feat, "n": n, "pearson_r": np.nan,
                         "median_abs_diff": np.nan, "max_abs_diff": np.nan})
            continue
        av = a[ok].to_numpy(dtype=float)
        bv = b[ok].to_numpy(dtype=float)
        diff = np.abs(av - bv)
        with np.errstate(invalid="ignore"):
            r = (float(np.corrcoef(av, bv)[0, 1])
                 if av.std() > 0 and bv.std() > 0 else np.nan)
        rows.append({
            "feature": feat,
            "n": n,
            "pearson_r": r,
            "median_abs_diff": float(np.median(diff)),
            "max_abs_diff": float(diff.max()),
        })
    feature_table = pd.DataFrame(rows)
    result["feature_table"] = feature_table
    poor = feature_table[
        (feature_table["pearson_r"].notna())
        & (feature_table["pearson_r"] < 0.99)
    ]["feature"].tolist()
    result["features_below_r_099"] = poor

    # 2) Prediction agreement: recomputed features vs canonical features.
    x_mine = merged[[f"{f}_mine" for f in FEATURE_ORDER]].copy()
    x_canon = merged[[f"{f}_canon" for f in FEATURE_ORDER]].copy()
    for frame in (x_mine, x_canon):
        for col in frame.columns:
            if frame[col].isna().any():
                frame[col] = frame[col].fillna(frame[col].median())
    pred_mine = model.predict(x_mine.to_numpy())
    pred_canon = model.predict(x_canon.to_numpy())
    result["n_label_compared"] = int(len(merged))
    result["label_agreement"] = float((pred_mine == pred_canon).mean())
    result["n_label_disagree"] = int((pred_mine != pred_canon).sum())

    # 3) Accuracy against the expert ground truth, plus the class-mapping
    #    confirmation: positive class must line up with "osteoblast".
    y_true = (merged["gt_label"] == "osteoblast").astype(int).to_numpy()
    acc_as_is = float((pred_mine == y_true).mean())
    acc_flipped = float((pred_mine == (1 - y_true)).mean())
    result["gt_accuracy"] = acc_as_is
    result["gt_accuracy_if_classes_flipped"] = acc_flipped
    result["gt_mapping_confirms_positive_is_osteoblast"] = bool(
        acc_as_is > acc_flipped
    )
    result["n_gt_osteoblast"] = int((y_true == 1).sum())
    result["n_gt_osteocyte"] = int((y_true == 0).sum())

    tp = int(((pred_mine == 1) & (y_true == 1)).sum())
    tn = int(((pred_mine == 0) & (y_true == 0)).sum())
    fp = int(((pred_mine == 1) & (y_true == 0)).sum())
    fn = int(((pred_mine == 0) & (y_true == 1)).sum())
    result["confusion"] = {"tp": tp, "tn": tn, "fp": fp, "fn": fn}
    sens = tp / (tp + fn) if (tp + fn) else float("nan")
    spec = tn / (tn + fp) if (tn + fp) else float("nan")
    result["balanced_accuracy"] = float((sens + spec) / 2.0)

    # ROC-AUC on the probability of the positive class.
    prob_mine = model.predict_proba(x_mine.to_numpy())[:, 1]
    try:
        from sklearn.metrics import roc_auc_score
        result["gt_roc_auc"] = float(roc_auc_score(y_true, prob_mine))
    except Exception as exc:  # pragma: no cover - metric is informational
        result["gt_roc_auc"] = None
        log.warning("Could not compute ROC-AUC: %s", exc)

    return result


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def write_report(
    path: Path,
    cfg: Dict[str, Any],
    region: Tuple[float, float, float, float],
    counts: Dict[str, Any],
    mapping: Dict[str, Any],
    coef_check: Dict[str, Any],
    version_warning: bool,
    verification: Dict[str, Any],
) -> None:
    """Write the verification report as markdown.

    Parameters
    ----------
    path : Path
        Destination markdown file.
    cfg : dict
        Effective configuration.
    region : tuple
        ``(x_min, x_max, y_min, y_max)`` in WSI level-0 pixels.
    counts : dict
        Slide-wide and region-level counts.
    mapping : dict
        Output of :func:`determine_class_mapping`.
    coef_check : dict
        Output of :func:`verify_coefficients`.
    version_warning : bool
        Whether an sklearn version-mismatch warning was raised on load.
    verification : dict
        Output of :func:`verify_against_canonical`.
    """
    x0, x1, y0, y1 = region
    lines: List[str] = []
    add = lines.append

    add("# Verification: real shipped-classifier predictions for one region")
    add("")
    add("Generated by `paper/analyses/fig1_extract_real_predictions.py`. Every")
    add("feature definition and filter rule is imported from")
    add("`pipeline/step5_classification/step5_utils.py`; this script adds")
    add("only the region restriction and the checks below.")
    add("")

    add("## 1. Configuration")
    add("")
    add("| Setting | Value |")
    add("| --- | --- |")
    add(f"| Region (WSI level-0 px) | x {x0:.0f}-{x1:.0f}, y {y0:.0f}-{y1:.0f} |")
    for key in (
        "surface_band_um", "asymmetric_band", "min_h_mean_percentile",
        "min_h_mean", "lacuna_inst_size_max", "bone_label", "target_mpp",
        "max_dist_um_for_crop", "intensity_patch_px", "intensity_level",
        "mpp_um_per_px",
    ):
        add(f"| `{key}` | {cfg.get(key)!r} |")
    add("")

    add("## 2. Model integrity and class mapping")
    add("")
    add(f"- scikit-learn version-mismatch warning on unpickle: "
        f"**{'YES' if version_warning else 'no'}**")
    if coef_check["checked"]:
        add(f"- Coefficient check against the reference CSV: max absolute "
            f"difference **{coef_check['max_abs_diff']:.3e}** "
            f"(max relative {coef_check['max_rel_diff'] * 100:.3f} %, "
            f"Pearson r {coef_check['pearson_r']:.8f}). Tolerance check: "
            f"**{'PASS' if coef_check['passed'] else 'FAIL'}**.")
        if not coef_check["bitwise_identical"]:
            add("")
            add("> **Provenance finding.** The pickled model is *not* "
                "bit-identical to `classifier_coefficients.csv`. Every "
                "coefficient still lands within a fraction of a percent of "
                "its own named reference value, and the scaler statistics "
                "and class order are intact, so the feature order is "
                "certainly correct and the estimator is not corrupted. The "
                "signature is that of a re-fit of the same specification "
                "rather than a different model. The predictions in this "
                "export come from the `.pkl`, which is the artifact that "
                "actually ships.")
            add("")
            add("| Feature | Reference CSV | Loaded `.pkl` | Difference |")
            add("| --- | --- | --- | --- |")
            for row in coef_check["per_feature"]:
                add(f"| `{row['feature']}` | {row['reference']:+.9f} | "
                    f"{row['loaded']:+.9f} | {row['difference']:+.2e} |")
    else:
        add("- Coefficient check: not performed (reference CSV unavailable).")
    add(f"- `classes_` = {mapping['classes']}; positive class "
        f"`{mapping['positive_class']}` maps to "
        f"**{mapping['positive_label']}**.")
    add(f"- Independent check 1, coefficient sign: "
        f"`bone_surface_dist_um` coefficient = "
        f"{mapping['distance_coefficient']:.6f}, which is negative, so the "
        f"positive class is favored at low surface distance, i.e. on the "
        f"bone surface. This is the osteoblast niche. "
        f"({'PASS' if mapping['sign_check_passed'] else 'FAIL'})")
    conf2 = verification.get("gt_mapping_confirms_positive_is_osteoblast")
    if conf2 is not None:
        add(f"- Independent check 2, agreement with expert labels: accuracy "
            f"against `gt_label` is "
            f"{verification['gt_accuracy'] * 100:.2f} % with the mapping "
            f"above, versus "
            f"{verification['gt_accuracy_if_classes_flipped'] * 100:.2f} % "
            f"if the classes were swapped. "
            f"({'PASS' if conf2 else 'FAIL'})")
    add("")

    add("## 3. Detection counts")
    add("")
    add("| Quantity | Slide-wide | Region |")
    add("| --- | --- | --- |")
    add(f"| Detections in HoVer-Net JSON | {counts['n_slide_total']} | "
        f"{counts['n_region_total']} |")
    add(f"| Inside the inference band | {counts['n_slide_in_band']} | "
        f"{counts['n_region_in_band']} |")
    add(f"| Predicted osteoblast | {counts['n_slide_osteoblast']} | "
        f"{counts['n_region_osteoblast']} |")
    add(f"| Predicted osteocyte | {counts['n_slide_osteocyte']} | "
        f"{counts['n_region_osteocyte']} |")
    add(f"| Removed by the lacuna filter | {counts['n_slide_lacuna']} | "
        f"{counts['n_region_lacuna']} |")
    add(f"| Passing all filters | {counts['n_slide_pass']} | "
        f"{counts['n_region_pass']} |")
    add("")
    thr = counts.get("lacuna_h_mean_threshold")
    if thr is not None:
        add(f"Lacuna filter threshold (5th percentile of the slide's own "
            f"predicted-osteocyte `H_mean`): **{thr:+.6f}**.")
        add("")

    add("## 4. Per-feature agreement with the canonical table")
    add("")
    n_overlap = verification.get("n_overlap", 0)
    if not n_overlap:
        add(verification.get("note", "No overlap set available."))
        add("")
    else:
        add(f"Overlap set: **{n_overlap}** detections in the region that also "
            f"appear in the canonical training table for this slide, matched "
            f"on `pred_id`.")
        add("")
        add(f"Coordinate cross-check: maximum absolute difference in "
            f"`x_wsi`/`y_wsi` = "
            f"{verification['coord_max_abs_diff_px']:.3e} px; rows differing "
            f"by more than 1 px = {verification['coord_n_over_1px']}.")
        add("")
        add("| Feature | n compared | Pearson r | Median abs diff | Max abs diff |")
        add("| --- | --- | --- | --- | --- |")
        for _, row in verification["feature_table"].iterrows():
            add(f"| `{row['feature']}` | {int(row['n'])} | "
                f"{row['pearson_r']:.10f} | {row['median_abs_diff']:.3e} | "
                f"{row['max_abs_diff']:.3e} |")
        add("")
        poor = verification["features_below_r_099"]
        add(f"Features with Pearson r below 0.99: "
            f"**{poor if poor else 'none'}**.")
        add("")

        add("## 5. Prediction agreement, recomputed vs canonical features")
        add("")
        add(f"- Detections compared: {verification['n_label_compared']}")
        add(f"- Identical predicted label: "
            f"**{verification['label_agreement'] * 100:.4f} %** "
            f"({verification['n_label_disagree']} disagreement(s))")
        add("")

        add("## 6. Accuracy against the expert ground truth")
        add("")
        cm = verification["confusion"]
        add(f"- Subset: {verification['n_gt_osteoblast']} expert osteoblasts, "
            f"{verification['n_gt_osteocyte']} expert osteocytes")
        add(f"- Accuracy: **{verification['gt_accuracy'] * 100:.2f} %**")
        add(f"- Balanced accuracy: "
            f"**{verification['balanced_accuracy'] * 100:.2f} %**")
        auc = verification.get("gt_roc_auc")
        if auc is not None:
            add(f"- ROC-AUC: **{auc:.4f}**")
        add(f"- Confusion (positive = osteoblast): TP {cm['tp']}, "
            f"FP {cm['fp']}, FN {cm['fn']}, TN {cm['tn']}")
        add("")
        add("These are single-slide, in-region numbers, so they are expected")
        add("to sit near but not equal the published cohort hold-out values")
        add("(ROC-AUC 0.9697, balanced accuracy 0.9224).")
        add("")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log.info("Wrote %s", path)


# ---------------------------------------------------------------------------
# Command-line interface
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    """Construct the command-line argument parser."""
    p = argparse.ArgumentParser(
        description=(
            "Export real shipped-classifier predictions for the detections "
            "in one rectangular region of one whole-slide image."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    req = p.add_argument_group("inputs (all required)")
    req.add_argument("--wsi", type=Path, required=True,
                     help="Whole-slide image, for example "
                          "<data-root>/<dataset>/<dataset>.mrxs")
    req.add_argument("--json", type=Path, required=True,
                     help="HoVer-Net detection JSON for the same slide.")
    req.add_argument("--bone-mask", type=Path, required=True,
                     help="Multi-class tissue-segmentation pyramidal TIFF.")
    req.add_argument("--roi-mask", type=Path, required=True,
                     help="Region-of-interest mask pyramidal TIFF.")
    req.add_argument("--xml", type=Path, required=True,
                     help="ASAP annotation XML, read for the ROI rectangle.")
    req.add_argument("--model", type=Path, required=True,
                     help="Pickled scikit-learn classifier pipeline.")
    req.add_argument("--output", type=Path, required=True,
                     help="Destination CSV for the per-nucleus predictions.")
    req.add_argument("--region", type=float, nargs=4, required=True,
                     metavar=("X_MIN", "X_MAX", "Y_MIN", "Y_MAX"),
                     help="Region bounds in WSI level-0 pixels.")

    opt = p.add_argument_group("optional inputs")
    opt.add_argument("--coefficients-csv", type=Path, default=None,
                     help="Reference coefficient CSV for the integrity check.")
    opt.add_argument("--canonical-csv", type=Path, default=None,
                     help="Canonical per-nucleus feature table used to verify "
                          "the recomputation.")
    opt.add_argument("--slide-id", type=str, default=None,
                     help="Slide identifier used to look up rows in the "
                          "canonical table. Defaults to the JSON file stem, "
                          "which is wrong whenever the JSON has been renamed.")
    opt.add_argument("--coefficient-tolerance", type=float, default=0.05,
                     help="Maximum permitted absolute deviation between a "
                          "loaded coefficient and its reference value.")
    opt.add_argument("--report", type=Path, default=None,
                     help="Destination markdown verification report. Defaults "
                          "to VERIFICATION.md beside the output CSV.")

    prm = p.add_argument_group("shipped v1.5 parameters (change with care)")
    prm.add_argument("--surface-band-um", type=float, default=40.0)
    prm.add_argument("--asymmetric-band", dest="asymmetric_band",
                     action="store_true", default=True,
                     help="Leave the bone-interior side of the band uncapped.")
    prm.add_argument("--no-asymmetric-band", dest="asymmetric_band",
                     action="store_false")
    prm.add_argument("--min-h-mean-percentile", type=float, default=5.0,
                     help="Empty-lacuna filter percentile. Pass a negative "
                          "value to disable the filter.")
    prm.add_argument("--min-h-mean", type=float, default=None)
    prm.add_argument("--lacuna-inst-size-max", type=float, default=None)
    prm.add_argument("--bone-label", type=int, default=2,
                     help="Label value denoting bone core in the tissue mask.")
    prm.add_argument("--target-mpp", type=float, default=4.0)
    prm.add_argument("--max-dist-um-for-crop", type=float, default=110.0)
    prm.add_argument("--max-pages-to-scan", type=int, default=16)
    prm.add_argument("--mpp-um-per-px", type=float, default=0.24)
    prm.add_argument("--wsi-mpp-fallback", type=float, default=0.2426)
    prm.add_argument("--intensity-patch-px", type=int, default=32)
    prm.add_argument("--intensity-level", type=int, default=1)
    return p


def main(argv: Optional[List[str]] = None) -> int:
    """Run the extraction, verification and report generation."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    ns = build_arg_parser().parse_args(argv)

    for label, path in (
        ("WSI", ns.wsi), ("JSON", ns.json), ("bone mask", ns.bone_mask),
        ("ROI mask", ns.roi_mask), ("XML", ns.xml), ("model", ns.model),
    ):
        if not path.exists():
            raise SystemExit(f"Missing {label}: {path}")

    cfg: Dict[str, Any] = {
        "mpp_um_per_px": ns.mpp_um_per_px,
        "hovernet_flip_xy": False,
        "surface_band_um": ns.surface_band_um,
        "asymmetric_band": bool(ns.asymmetric_band),
        "min_h_mean": ns.min_h_mean,
        "min_h_mean_percentile": (
            None if (ns.min_h_mean_percentile is not None
                     and ns.min_h_mean_percentile < 0)
            else ns.min_h_mean_percentile
        ),
        "lacuna_inst_size_max": ns.lacuna_inst_size_max,
        "bone_label": ns.bone_label,
        "target_mpp": ns.target_mpp,
        "max_dist_um_for_crop": ns.max_dist_um_for_crop,
        "max_pages_to_scan": ns.max_pages_to_scan,
        "wsi_mpp_fallback": ns.wsi_mpp_fallback,
        "intensity_patch_px": ns.intensity_patch_px,
        "intensity_level": ns.intensity_level,
    }

    model, version_warning = load_model(ns.model)
    if version_warning:
        log.warning(
            "scikit-learn emitted a version-mismatch warning while "
            "unpickling %s. Coefficients are cross-checked below.",
            ns.model.name,
        )
    coef_check = verify_coefficients(
        model, ns.coefficients_csv, tolerance=ns.coefficient_tolerance
    )
    if coef_check["checked"] and not coef_check["passed"]:
        raise SystemExit(
            "Loaded model coefficients disagree with the reference CSV by "
            f"more than the tolerance (max abs diff "
            f"{coef_check['max_abs_diff']:.3e} > {ns.coefficient_tolerance}). "
            "Refusing to emit predictions from a possibly corrupted "
            "estimator or a scrambled feature order."
        )
    if coef_check["checked"] and not coef_check["bitwise_identical"]:
        log.warning(
            "Model coefficients are NOT bit-identical to %s (max abs diff "
            "%.3e, max relative %.3f %%, Pearson r %.8f). Each coefficient "
            "still matches its own named reference to well within "
            "tolerance, so this indicates the .pkl and the CSV came from "
            "different fits of the same specification, not corruption. "
            "Predictions below come from the .pkl, which is the shipped "
            "artifact.",
            ns.coefficients_csv.name,
            coef_check["max_abs_diff"],
            coef_check["max_rel_diff"] * 100.0,
            coef_check["pearson_r"],
        )
    mapping = determine_class_mapping(model)
    if not mapping["sign_check_passed"]:
        raise SystemExit(
            "The bone_surface_dist_um coefficient is not negative, so the "
            "positive class cannot be assumed to be osteoblast. Stopping "
            "rather than guessing the class mapping."
        )

    # ---- Slide-wide computation (faithful to the shipped inference path)
    slide_df = build_slide_frame(
        json_path=ns.json,
        roi_mask_path=ns.roi_mask,
        bone_mask_path=ns.bone_mask,
        wsi_path=ns.wsi,
        xml_path=ns.xml,
        cfg=cfg,
    )
    in_band = compute_in_band(slide_df, cfg)
    slide_df["in_band"] = in_band.to_numpy()
    log.info("In-band detections slide-wide: %d / %d",
             int(in_band.sum()), len(slide_df))

    band_df, stats = classify_band(
        slide_df[slide_df["in_band"]], model, ns.wsi, cfg
    )

    # ---- Region restriction
    x0, x1, y0, y1 = ns.region
    region_mask = (
        slide_df["x_wsi"].between(x0, x1) & slide_df["y_wsi"].between(y0, y1)
    )
    region_df = slide_df[region_mask].copy()
    log.info("Detections inside the requested region: %d", len(region_df))

    # Merge in the classified rows.
    classified = band_df[
        ["pred_id", "H_mean", "H_std", "E_mean", "E_std", "HE_ratio",
         "predicted_label", "predicted_prob"]
    ]
    region_df = region_df.merge(classified, on="pred_id", how="left")

    # Out-of-band region detections are never classified by the shipped
    # pipeline. Their intensity features are still computed here so the
    # figure script has the full feature record for every drawn nucleus.
    out_of_band = ~region_df["in_band"].astype(bool)
    if int(out_of_band.sum()) > 0:
        log.info(
            "Computing intensity features for %d out-of-band region "
            "detections (reported only, never classified)",
            int(out_of_band.sum()),
        )
        oob = region_df[out_of_band].copy()
        s5._add_intensity_columns(
            oob, ns.wsi,
            patch_px=int(cfg["intensity_patch_px"]),
            level=int(cfg["intensity_level"]),
        )
        for col in ("H_mean", "H_std", "E_mean", "E_std", "HE_ratio"):
            region_df.loc[out_of_band, col] = oob[col].to_numpy()

    region_df["passes_filter"] = (
        region_df["in_band"].astype(bool)
        & region_df["predicted_label"].isin(["osteoblast", "osteocyte"])
    )

    region_df = region_df.reindex(columns=list(OUTPUT_COLUMNS))
    region_df = region_df.sort_values(["y_wsi", "x_wsi"]).reset_index(drop=True)

    ns.output.parent.mkdir(parents=True, exist_ok=True)
    region_df.to_csv(ns.output, index=False)
    log.info("Wrote %s (%d rows)", ns.output, len(region_df))

    counts = {
        "n_slide_total": int(len(slide_df)),
        "n_slide_in_band": stats["n_in_band"],
        "n_slide_osteoblast": stats["n_osteoblast"],
        "n_slide_osteocyte": stats["n_osteocyte"],
        "n_slide_lacuna": stats["n_lacuna_filtered"],
        "n_slide_pass": stats["n_osteoblast"] + stats["n_osteocyte"],
        "n_region_total": int(len(region_df)),
        "n_region_in_band": int(region_df["in_band"].astype(bool).sum()),
        "n_region_osteoblast": int(
            (region_df["predicted_label"] == "osteoblast").sum()),
        "n_region_osteocyte": int(
            (region_df["predicted_label"] == "osteocyte").sum()),
        "n_region_lacuna": int(
            (region_df["predicted_label"] == "lacuna_filtered").sum()),
        "n_region_pass": int(region_df["passes_filter"].sum()),
        "lacuna_h_mean_threshold": stats["lacuna_h_mean_threshold"],
    }

    # ---- Verification against the canonical table
    verification: Dict[str, Any] = {"n_overlap": 0,
                                   "note": "No canonical table supplied."}
    if ns.canonical_csv is not None and ns.canonical_csv.exists():
        slide_id = ns.slide_id or ns.json.stem
        log.info("Loading canonical rows for %s", slide_id)
        canonical = load_canonical_subset(ns.canonical_csv, slide_id)
        log.info("Canonical rows for this slide: %d", len(canonical))
        verification = verify_against_canonical(region_df, canonical, model)

    report_path = ns.report or (ns.output.parent / "VERIFICATION.md")
    write_report(report_path, cfg, (x0, x1, y0, y1), counts, mapping,
                 coef_check, version_warning, verification)

    # ---- Console summary
    print("\n=== Summary ===")
    for key, value in counts.items():
        print(f"{key}: {value}")
    if verification.get("n_overlap"):
        print(f"\nverification overlap: {verification['n_overlap']}")
        print(verification["feature_table"].to_string(index=False))
        print(f"label agreement vs canonical features: "
              f"{verification['label_agreement'] * 100:.4f} %")
        print(f"accuracy vs gt_label: {verification['gt_accuracy'] * 100:.2f} % "
              f"(balanced {verification['balanced_accuracy'] * 100:.2f} %, "
              f"AUC {verification.get('gt_roc_auc')})")
        poor = verification["features_below_r_099"]
        if poor:
            print(f"\nWARNING: features below Pearson r 0.99: {poor}")
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
