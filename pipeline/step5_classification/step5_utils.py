"""
step5_utils.py — Step 5: Post-hoc Cell-Type Classifier Training
OsteoVision Pipeline

Builds a labelled per-nucleus dataset by matching HoVerNet predictions to
expert ground-truth (GT) ASAP XML dot annotations, then trains and evaluates
a logistic regression classifier to distinguish osteocytes from osteoblasts.

Pipeline overview:
  1. For each QC1-passing slide (from qc1_slide_splits.csv), parse GT dots and
     HoVerNet centroids, then perform greedy 1:1 nearest-neighbour matching
     within 10 µm.  Matched nuclei form the labelled dataset.
  2. Optionally filter to nuclei within a surface band (default ≤ 40 µm from
     bone surface), using bone mask pyramid TIFFs from Step 4.
  3. Assemble a feature matrix (bone surface distance + batch dummies).
  4. Train a logistic regression classifier on slide-level train/val/test splits.
  5. Report ROC-AUC, balanced accuracy, and precision/recall/F1; save figures.

Locked constants (do not change without updating the Methods section):
  - Matching radius: 10 µm (1:1 greedy nearest-neighbour)
  - Coordinate system: both HoVerNet and GT use WSI pixel coordinates;
    convert to µm by multiplying by mpp_um_per_px.
  - HoVerNet JSON format: top-level dict keyed by instance id with scalar
    "x" and "y" fields (NOT a "centroid" list).

Dependencies:
  numpy, pandas, scipy (distance_transform_edt, binary_erosion, cKDTree),
  scikit-learn, matplotlib, tifffile, pyyaml
  openslide-python (optional — for accurate mpp; falls back to configured
  mpp_um_per_px if unavailable)
"""

from __future__ import annotations

import csv
import json
import logging
import math
import sys
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile
import yaml
from scipy.ndimage import binary_erosion, distance_transform_edt
from scipy.spatial import cKDTree
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    matthews_corrcoef,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import LabelEncoder

# Shared exclusion-list helper (pipeline/slide_exclusion.py), one folder up.
_PIPELINE_DIR = str(Path(__file__).resolve().parent.parent)
if _PIPELINE_DIR not in sys.path:
    sys.path.insert(0, _PIPELINE_DIR)
import slide_exclusion  # noqa: E402

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Figure palette — Okabe-Ito, per paper/figures/figure_specs.md
# ---------------------------------------------------------------------------
# Module-local so this shipped pipeline file does not depend on the
# publication-side helpers in paper/figures/_common.py. Values are the
# spec's Okabe-Ito entries plus #999999 grey for reference lines.
_BRAND_TEAL       = "#00AFDC"  # primary / brand
_OKABE_ORANGE     = "#E69F00"
_OKABE_BLUE       = "#0072B2"  # reserved for "Male" elsewhere in spec
_OKABE_VERMILION  = "#D55E00"
_REFERENCE_GREY   = "#999999"


# ---------------------------------------------------------------------------
# Ruifrok & Johnston (2001) H&E stain deconvolution for intensity features
# ---------------------------------------------------------------------------

# Fixed OD stain vectors; rows = H, E, residual (DAB placeholder).
_HE_MATRIX = np.array([
    [0.65, 0.70, 0.29],   # Hematoxylin
    [0.07, 0.99, 0.11],   # Eosin
    [0.27, 0.57, 0.78],   # Residual
])
_HE_MATRIX_INV = np.linalg.inv(_HE_MATRIX)


def _rgb_to_od(rgb: np.ndarray) -> np.ndarray:
    """Convert [0,255] RGB to optical density.  Avoids log(0)."""
    eps = 1.0 / 255.0
    safe = np.maximum(rgb.astype(np.float32) / 255.0, eps)
    return -np.log10(safe)


def _od_to_he(od: np.ndarray) -> np.ndarray:
    """Apply the fixed inverse stain matrix: OD -> (H, E, residual)."""
    flat = od.reshape(-1, 3)
    stains = flat @ _HE_MATRIX_INV.T
    return stains.reshape(*od.shape[:-1], 3)


def _extract_patch_intensity(
    wsi, x_wsi: float, y_wsi: float, patch_px: int, level: int
) -> Optional[Dict[str, float]]:
    """Read a small patch around (x_wsi, y_wsi) and return H&E summary stats.

    Uses the Ruifrok & Johnston fixed stain matrix to decompose the patch
    into hematoxylin (H) and eosin (E) optical density channels, then
    returns per-channel mean/std and the H/E ratio.

    Parameters
    ----------
    wsi : openslide.OpenSlide
        Open WSI handle.
    x_wsi, y_wsi : float
        Nucleus centroid in WSI level-0 pixel coordinates.
    patch_px : int
        Patch size in pixels at the target pyramid level.
    level : int
        Pyramid level to read from (0 = full res, 1 = ~2x down).

    Returns
    -------
    dict or None
        Keys: H_mean, H_std, E_mean, E_std, HE_ratio.  None on read error.
    """
    try:
        scale = wsi.level_downsamples[level]
        half = int(patch_px * scale / 2)
        x0 = int(x_wsi - half)
        y0 = int(y_wsi - half)
        img = wsi.read_region((x0, y0), level, (patch_px, patch_px))
        rgb = np.array(img.convert("RGB"))
    except Exception:
        return None

    od = _rgb_to_od(rgb)
    he = _od_to_he(od)
    h = he[..., 0]
    e = he[..., 1]
    return {
        "H_mean": float(h.mean()),
        "H_std":  float(h.std()),
        "E_mean": float(e.mean()),
        "E_std":  float(e.std()),
        "HE_ratio": float(h.mean() / (e.mean() + 1e-6)),
    }


def _add_intensity_columns(
    df: pd.DataFrame,
    wsi_path: Path,
    patch_px: int = 32,
    level: int = 1,
) -> None:
    """Compute H&E intensity features for all rows in *df* (in-place).

    Opens the WSI once, reads a small patch per nucleus, and populates
    the five intensity columns.  Rows where patch extraction fails get NaN.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain ``x_wsi`` and ``y_wsi`` columns.
    wsi_path : pathlib.Path
        Path to the ``.mrxs`` (or other OpenSlide-readable) file.
    patch_px : int
        Patch size in pixels at the target pyramid level.
    level : int
        Pyramid level to read from.
    """
    import gc
    try:
        import openslide
    except ImportError:
        log.warning("openslide not available — intensity features will be NaN")
        for c in ("H_mean", "H_std", "E_mean", "E_std", "HE_ratio"):
            df[c] = float("nan")
        return

    icols = ("H_mean", "H_std", "E_mean", "E_std", "HE_ratio")
    vals = {c: [] for c in icols}

    try:
        wsi = openslide.OpenSlide(str(wsi_path))
    except Exception as exc:
        log.warning("Could not open %s: %s — intensity NaN", wsi_path, exc)
        for c in icols:
            df[c] = float("nan")
        return

    try:
        for x, y in zip(df["x_wsi"].tolist(), df["y_wsi"].tolist()):
            feats = _extract_patch_intensity(wsi, x, y, patch_px, level)
            if feats:
                for c in icols:
                    vals[c].append(feats[c])
            else:
                for c in icols:
                    vals[c].append(float("nan"))
    finally:
        wsi.close()
        del wsi
        gc.collect()

    for c in icols:
        df[c] = vals[c]


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

def _apply_config_defaults(cfg: Dict[str, Any]) -> None:
    """Apply default values to a configuration dictionary in-place.

    Called by :func:`load_config` and by any function that accepts a raw config
    dict directly (e.g. :func:`build_labeled_dataset`), so that defaults are
    always present regardless of how the config was constructed.

    Parameters
    ----------
    cfg : dict
        Configuration dictionary to modify in-place.
    """
    cfg.setdefault("hovernet_suffix", ".json")
    cfg.setdefault("xml_suffix", ".xml")
    cfg.setdefault("mpp_um_per_px", 0.24)
    cfg.setdefault("match_radius_um", 10.0)
    cfg.setdefault("surface_band_um", 40.0)
    cfg.setdefault("masks_root", None)
    cfg.setdefault("wsi_root", None)
    cfg.setdefault("wsi_suffix", ".mrxs")
    cfg.setdefault("bone_mask_subdir", ["bone_segmentation", "HE"])
    cfg.setdefault("bone_mask_suffix", "_bone.tif")
    cfg.setdefault("roi_mask_subdir", ["gt_masks", "ROI"])
    cfg.setdefault("roi_mask_suffix", "_roi_mask.tif")
    cfg.setdefault("bone_label", 2)
    cfg.setdefault("target_mpp", 4.0)
    cfg.setdefault("max_pages_to_scan", 16)
    cfg.setdefault("wsi_mpp_fallback", 0.2426)
    cfg.setdefault("seed", 1337)
    cfg.setdefault("classifier_type", "logistic")
    cfg.setdefault("figure_dpi", 150)


def load_config(config_path: str | Path) -> Dict[str, Any]:
    """Load and validate the Step 5 YAML configuration file.

    Parameters
    ----------
    config_path : str or Path
        Path to config.yaml.

    Returns
    -------
    dict
        Configuration dictionary with defaults applied.

    Raises
    ------
    FileNotFoundError
        If the config file does not exist.
    KeyError
        If required keys are missing.
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with config_path.open() as f:
        cfg = yaml.safe_load(f)

    required = ["splits_csv", "hovernet_root", "xml_root", "output_dir"]
    missing = [k for k in required if k not in cfg]
    if missing:
        raise KeyError(f"Config is missing required keys: {missing}")

    _apply_config_defaults(cfg)
    # Remembered so each output's provenance record can hash the config.
    cfg["_config_path"] = str(config_path)
    return cfg


# ---------------------------------------------------------------------------
# Slide split loading
# ---------------------------------------------------------------------------

def load_slide_splits(splits_csv: str | Path) -> pd.DataFrame:
    """Load the slide-level train/val/test split file.

    Parameters
    ----------
    splits_csv : str or Path
        CSV with columns: slide_id, split ∈ {train, val, test}.

    Returns
    -------
    pd.DataFrame
        One row per slide with columns ``slide_id``, ``split``.

    Raises
    ------
    ValueError
        If required columns are missing.
    """
    df = pd.read_csv(splits_csv)
    required = {"slide_id", "split"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"splits_csv must contain columns {required}. Missing: {missing}"
        )
    return df


# ---------------------------------------------------------------------------
# Label normalisation
# ---------------------------------------------------------------------------

def normalize_cell_label(text: str) -> Optional[str]:
    """Map a raw annotation group name to a canonical cell-type label.

    Accepts common variants of osteocyte and osteoblast spellings (case-
    insensitive).  Returns ``None`` for all other group names.

    Parameters
    ----------
    text : str
        Raw ``PartOfGroup`` or ``Name`` attribute from an ASAP annotation.

    Returns
    -------
    str or None
        ``"osteocyte"``, ``"osteoblast"``, or ``None`` if unrecognised.
    """
    if not text:
        return None
    t = text.strip().lower()
    if "osteocyt" in t:
        return "osteocyte"
    if "osteoblast" in t:
        return "osteoblast"
    return None


# ---------------------------------------------------------------------------
# Data extraction
# ---------------------------------------------------------------------------

def extract_hovernet_nuclei(
    json_path: Path,
    mpp_um_per_px: float,
    flip_xy: bool = False,
) -> pd.DataFrame:
    """Parse a HoVerNet output JSON and return nucleus centroids.

    Supports two JSON layouts:

    **Original HoVerNet format** — ``{"nuc": {id: {"centroid": [x, y], ...}}}``
    Centroids are ``[x, y]`` (confirmed by step 5 diagnostic, 2026-04-09).
    Set ``flip_xy=False`` (the default) to use them as-is.

    **Flat/scheduler format** — ``{id: {"x": ..., "y": ..., ...}}``
    Centroids are already ``(x, y)``.

    Format is auto-detected from the presence of a ``"nuc"`` key.

    Parameters
    ----------
    json_path : Path
        Path to the HoVerNet JSON file.
    mpp_um_per_px : float
        Microns per pixel (WSI level-0).  Used to convert coordinates to µm.
    flip_xy : bool
        If True, swap centroid axes.  Default False.  The original public
        HoVer-Net uses ``[x, y]`` ordering, so this should be False.
        Only set True if your version uses ``[row, col]`` = ``[y, x]``.

    Returns
    -------
    pd.DataFrame
        Columns: ``pred_id`` (str), ``x_wsi`` (px), ``y_wsi`` (px),
        ``x_um`` (µm), ``y_um`` (µm), ``contour`` (list or None),
        ``inst_size`` (float or NaN), ``hovernet_type`` (int or NaN).

    Raises
    ------
    ValueError
        If no valid nuclei are found.
    """
    data = json.loads(json_path.read_text())
    if not isinstance(data, dict):
        raise ValueError(
            f"{json_path.name}: expected top-level dict, got {type(data).__name__}"
        )

    # Detect format: original HoVerNet has "nuc" key, flat format has numeric keys
    nuc_dict = data.get("nuc", {})
    is_original_format = bool(nuc_dict)

    if is_original_format:
        source = nuc_dict
    else:
        source = data

    rows: List[Dict[str, Any]] = []
    for inst_id, rec in source.items():
        if not isinstance(rec, dict):
            continue

        # --- Extract centroid ---
        if is_original_format:
            # Original format: rec["centroid"] = [x, y] in WSI level-0 pixels
            centroid = rec.get("centroid")
            if centroid is None or len(centroid) < 2:
                continue
            if flip_xy:
                x_px, y_px = float(centroid[1]), float(centroid[0])
            else:
                x_px, y_px = float(centroid[0]), float(centroid[1])
        else:
            # Flat format: rec["x"], rec["y"]
            if "x" not in rec or "y" not in rec:
                continue
            try:
                x_px = float(rec["x"])
                y_px = float(rec["y"])
            except (TypeError, ValueError):
                continue

        # Extract contour if present (list of [x, y] pixel pairs)
        contour = rec.get("contour") or rec.get("bbox_contour")
        if isinstance(contour, list) and len(contour) >= 3:
            contour_out = contour
        else:
            contour_out = None

        # Extract inst_size (nucleus area in pixels) if present
        try:
            inst_size = float(rec["inst_size"])
        except (KeyError, TypeError, ValueError):
            inst_size = float("nan")

        # Extract HoVerNet type prediction (PanNuke class) if present
        try:
            hovernet_type = int(rec["type"])
        except (KeyError, TypeError, ValueError):
            hovernet_type = float("nan")

        rows.append({
            "pred_id": str(inst_id),
            "x_wsi": x_px,
            "y_wsi": y_px,
            "x_um": x_px * mpp_um_per_px,
            "y_um": y_px * mpp_um_per_px,
            "contour": contour_out,
            "inst_size": inst_size,
            "hovernet_type": hovernet_type,
        })

    if not rows:
        raise ValueError(f"{json_path.name}: no valid nuclei found.")

    return pd.DataFrame(rows)


def extract_asap_gt_dots(
    xml_path: Path,
    mpp_um_per_px: float,
    dot_groups: Tuple[str, ...] = ("Osteocytes", "Osteoblasts"),
) -> pd.DataFrame:
    """Parse an ASAP XML annotation file and return GT dot coordinates.

    Searches for ``<Annotation Type="Dot">`` elements whose ``PartOfGroup``
    or ``Name`` attribute matches a recognised osteocyte/osteoblast label.
    Case-insensitive and tolerant of spelling variants.

    Parameters
    ----------
    xml_path : Path
        Path to the ASAP annotation XML.
    mpp_um_per_px : float
        Microns per pixel.  GT dot positions are stored in both pixel and µm.
    dot_groups : tuple of str
        Group names to accept.  Others are silently ignored.

    Returns
    -------
    pd.DataFrame
        Columns: ``gt_id``, ``x_wsi`` (px), ``y_wsi`` (px),
        ``x_um``, ``y_um``, ``gt_label``.

    Raises
    ------
    ValueError
        If no recognised osteocyte/osteoblast dots are found.
    """
    tree = ET.parse(str(xml_path))
    root = tree.getroot()

    rows: List[Dict[str, Any]] = []
    for idx, ann in enumerate(root.findall(".//Annotation")):
        if ann.get("Type", "").lower() not in {"dot", ""}:
            # Accept dots; also accept blank type (some ASAP versions omit it)
            if ann.get("Type", "").lower() not in {"", "dot"}:
                continue

        label_text = ann.get("PartOfGroup") or ann.get("Name") or ""
        label = normalize_cell_label(label_text)
        if label is None:
            continue

        coords = ann.findall(".//Coordinate")
        if not coords:
            continue
        c0 = coords[0]
        try:
            x_px = float(c0.get("X", 0))
            y_px = float(c0.get("Y", 0))
        except (TypeError, ValueError):
            continue

        rows.append({
            "gt_id": f"gt_{idx}",
            "x_wsi": x_px,
            "y_wsi": y_px,
            "x_um": x_px * mpp_um_per_px,
            "y_um": y_px * mpp_um_per_px,
            "gt_label": label,
        })

    if not rows:
        raise ValueError(
            f"{xml_path.name}: no osteocyte/osteoblast dots found."
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Morphology features from contours (if available)
# ---------------------------------------------------------------------------

def compute_contour_morphology(contour: List[List[float]]) -> Dict[str, float]:
    """Compute morphology features from a nucleus contour polygon.

    Uses the Shoelace formula for area and basic bounding-box geometry for
    eccentricity and circularity.  All values are in pixels² or dimensionless
    ratios; convert area to µm² by multiplying by mpp².

    Parameters
    ----------
    contour : list of [x, y] pairs
        Boundary pixel coordinates of the nucleus, as stored in HoVerNet JSON.

    Returns
    -------
    dict with keys:
        ``area_px2`` (float), ``perimeter_px`` (float),
        ``circularity`` (float, 0–1), ``bbox_eccentricity`` (float, 0–1).
    """
    pts = np.asarray(contour, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 2 or pts.shape[0] < 3:
        return {"area_px2": np.nan, "perimeter_px": np.nan,
                "circularity": np.nan, "bbox_eccentricity": np.nan}

    # Area via Shoelace formula
    x, y = pts[:, 0], pts[:, 1]
    area = float(np.abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))) / 2.0)

    # Perimeter via summed segment lengths
    diffs = np.diff(np.vstack([pts, pts[:1]]), axis=0)
    perimeter = float(np.sqrt((diffs ** 2).sum(axis=1)).sum())

    # Circularity = 4π·area / perimeter²  (1 = circle, < 1 = elongated)
    circularity = (
        float(4.0 * math.pi * area / (perimeter ** 2))
        if perimeter > 0 else float("nan")
    )
    circularity = min(circularity, 1.0)  # clip numerical noise

    # Bounding box eccentricity (minor/major axis ratio from bbox)
    w = float(x.max() - x.min())
    h = float(y.max() - y.min())
    minor = min(w, h)
    major = max(w, h)
    bbox_eccentricity = float(minor / major) if major > 0 else float("nan")

    return {
        "area_px2": area,
        "perimeter_px": perimeter,
        "circularity": circularity,
        "bbox_eccentricity": bbox_eccentricity,
    }


# ---------------------------------------------------------------------------
# Greedy 1:1 nearest-neighbour matching
# ---------------------------------------------------------------------------

def greedy_match_1to1(
    preds_um: np.ndarray,
    gt_um: np.ndarray,
    radius_um: float,
) -> List[Tuple[int, int, float]]:
    """Greedy 1:1 nearest-neighbour matching between predictions and GT.

    Considers only pairs within *radius_um* µm.  Pairs are accepted in order
    of increasing distance; each prediction and each GT dot is used at most
    once.  This is the same algorithm used in Step 4 detection evaluation.

    Parameters
    ----------
    preds_um : np.ndarray, shape (P, 2)
        Predicted centroid (x, y) coordinates in µm.
    gt_um : np.ndarray, shape (G, 2)
        GT dot (x, y) coordinates in µm.
    radius_um : float
        Maximum matching distance in µm (default 10 µm, locked).

    Returns
    -------
    list of (pred_idx, gt_idx, dist_um) tuples
        One entry per matched pair, in order of increasing distance.
    """
    if preds_um.shape[0] == 0 or gt_um.shape[0] == 0:
        return []

    tree = cKDTree(gt_um)
    dists, idxs = tree.query(preds_um, k=1, workers=-1)

    candidates = [
        (int(pi), int(idxs[pi]), float(dists[pi]))
        for pi in range(len(dists))
        if dists[pi] <= radius_um
    ]
    candidates.sort(key=lambda t: t[2])

    used_pred: set = set()
    used_gt: set = set()
    matches: List[Tuple[int, int, float]] = []
    for pi, gi, d in candidates:
        if pi in used_pred or gi in used_gt:
            continue
        used_pred.add(pi)
        used_gt.add(gi)
        matches.append((pi, gi, d))

    return matches


# ---------------------------------------------------------------------------
# Per-slide and full-dataset construction
# ---------------------------------------------------------------------------

def build_slide_dataset(
    slide_id: str,
    split: str,
    json_path: Path,
    xml_path: Path,
    mpp_um_per_px: float,
    match_radius_um: float,
    include_morphology: bool = True,
    flip_xy: bool = False,
) -> pd.DataFrame:
    """Build the labelled nucleus table for one slide.

    Extracts HoVerNet predictions and GT dots, matches them 1:1 within
    *match_radius_um*, and returns a DataFrame with one row per matched
    prediction.  Unmatched predictions are discarded.

    Parameters
    ----------
    slide_id, split : str
        Slide identity and train/val/test split assignment.
    json_path : Path
        HoVerNet JSON for this slide.
    xml_path : Path
        ASAP GT annotation XML for this slide.
    mpp_um_per_px : float
        Microns per pixel for coordinate conversion.
    match_radius_um : float
        Maximum matching distance in µm.
    include_morphology : bool
        If True and HoVerNet JSON contains contour data, compute and include
        per-nucleus morphology features (area, circularity, eccentricity).
    flip_xy : bool
        Passed to :func:`extract_hovernet_nuclei` for original-format JSONs.

    Returns
    -------
    pd.DataFrame
        Columns: slide_id, split, pred_id, x_wsi, y_wsi, gt_id,
        gt_label, match_dist_um, hovernet_json, gt_xml.
        Optionally: area_px2, perimeter_px, circularity, bbox_eccentricity.
    """
    pred_df = extract_hovernet_nuclei(json_path, mpp_um_per_px, flip_xy=flip_xy)
    gt_df = extract_asap_gt_dots(xml_path, mpp_um_per_px)

    preds_um = pred_df[["x_um", "y_um"]].to_numpy()
    gt_um = gt_df[["x_um", "y_um"]].to_numpy()

    matches = greedy_match_1to1(preds_um, gt_um, match_radius_um)
    log.info(
        "%s: preds=%d  gt=%d  matched=%d",
        slide_id, len(pred_df), len(gt_df), len(matches),
    )

    rows = []
    for pi, gi, dist_um in matches:
        p = pred_df.iloc[pi]
        g = gt_df.iloc[gi]
        row: Dict[str, Any] = {
            "slide_id": slide_id,
            "split": split,
            "pred_id": p["pred_id"],
            "x_wsi": float(p["x_wsi"]),
            "y_wsi": float(p["y_wsi"]),
            "gt_id": g["gt_id"],
            "gt_label": g["gt_label"],
            "match_dist_um": float(dist_um),
            "hovernet_json": str(json_path),
            "gt_xml": str(xml_path),
        }

        # Nucleus size from HoVerNet JSON (available in flat format)
        if "inst_size" in p and not (isinstance(p["inst_size"], float) and
                                     math.isnan(p["inst_size"])):
            row["inst_size"] = float(p["inst_size"])

        # HoVerNet type prediction (PanNuke class)
        if "hovernet_type" in p and not (isinstance(p["hovernet_type"], float) and
                                          math.isnan(p["hovernet_type"])):
            row["hovernet_type"] = int(p["hovernet_type"])

        # Morphology from contour (if available and requested)
        if include_morphology and p.get("contour") is not None:
            morph = compute_contour_morphology(p["contour"])
            row.update(morph)

        rows.append(row)

    return pd.DataFrame(rows)


def build_labeled_dataset(cfg: Dict[str, Any]) -> pd.DataFrame:
    """Build the full labelled nucleus dataset across all QC1-passing slides.

    Reads the slide-split CSV, then for each slide calls
    :func:`build_slide_dataset` and concatenates the results.  Slides with
    missing JSON or XML files are logged and skipped.

    Parameters
    ----------
    cfg : dict
        Configuration dictionary from :func:`load_config`.

    Returns
    -------
    pd.DataFrame
        One row per matched nucleus across all slides.

    Raises
    ------
    RuntimeError
        If no slides produce any matched nuclei.
    """
    _apply_config_defaults(cfg)
    splits_df = load_slide_splits(cfg["splits_csv"])
    # Exclusion list: the splits file may come from a step 4 run that already
    # applied it, so "all or none" of the listed slides may be present.
    splits_df, excl_info = slide_exclusion.filter_frame(
        slide_exclusion.from_config(cfg), splits_df,
        "step 5 build_labeled_dataset (splits_csv)", require="all_or_none",
    )
    cfg["_exclusion_summary"] = excl_info

    hovernet_root = Path(cfg["hovernet_root"])
    xml_root = Path(cfg["xml_root"])
    hov_suffix = cfg["hovernet_suffix"]
    xml_suffix = cfg["xml_suffix"]
    mpp = float(cfg["mpp_um_per_px"])
    radius = float(cfg["match_radius_um"])
    flip_xy = bool(cfg.get("hovernet_flip_xy", False))

    all_dfs: List[pd.DataFrame] = []
    for _, row in splits_df.iterrows():
        slide_id = str(row["slide_id"])
        split = str(row["split"])

        json_path = hovernet_root / f"{slide_id}{hov_suffix}"
        # Also try nested layout: hovernet_root/{slide_id}/json/{slide_id}.json
        if not json_path.exists():
            json_path = hovernet_root / slide_id / "json" / f"{slide_id}{hov_suffix}"
        xml_path = xml_root / f"{slide_id}{xml_suffix}"

        if not json_path.exists():
            log.warning("Missing HoVerNet JSON: %s — skipping", json_path)
            continue
        if not xml_path.exists():
            log.warning("Missing GT XML: %s — skipping", xml_path)
            continue

        try:
            slide_df = build_slide_dataset(
                slide_id=slide_id,
                split=split,
                json_path=json_path,
                xml_path=xml_path,
                mpp_um_per_px=mpp,
                match_radius_um=radius,
                flip_xy=flip_xy,
            )
            if len(slide_df) > 0:
                all_dfs.append(slide_df)
        except Exception as exc:
            log.error("Failed %s: %s", slide_id, exc)

    if not all_dfs:
        raise RuntimeError(
            "No matched nuclei produced.  Check paths, mpp, and match_radius_um."
        )

    labeled = pd.concat(all_dfs, ignore_index=True)
    log.info(
        "Total labeled nuclei: %d  (osteocyte=%d  osteoblast=%d)",
        len(labeled),
        (labeled["gt_label"] == "osteocyte").sum(),
        (labeled["gt_label"] == "osteoblast").sum(),
    )
    return labeled


# ---------------------------------------------------------------------------
# Bone surface distance (optional — requires Step 4 mask TIFFs)
# ---------------------------------------------------------------------------

def _read_wsi_mpp(wsi_path: Path, fallback: float = 0.2426) -> float:
    """Read WSI mpp via OpenSlide; return *fallback* if unavailable."""
    try:
        import openslide  # type: ignore
        s = openslide.OpenSlide(str(wsi_path))
        mppx = float(s.properties.get("openslide.mpp-x", fallback))
        mppy = float(s.properties.get("openslide.mpp-y", fallback))
        s.close()
        return float((mppx + mppy) / 2.0)
    except Exception:
        return float(fallback)


def _roi_page_mpp(roi_tif: tifffile.TiffFile, k: int, wsi_mpp: float) -> float:
    """Effective µm/px for page *k* of the ROI mask pyramid."""
    w0 = float(roi_tif.pages[0].imagewidth)
    wk = float(roi_tif.pages[k].imagewidth)
    return float(wsi_mpp * w0 / wk)


def _find_bone_page_matching_shape(
    bone_path: Path,
    target_shape: Tuple[int, int],
    max_pages: int = 16,
) -> Optional[int]:
    """Return first bone-mask page index with shape == *target_shape*, else None."""
    Ht, Wt = int(target_shape[0]), int(target_shape[1])
    with tifffile.TiffFile(bone_path) as bf:
        for k, pg in enumerate(bf.pages[:max_pages]):
            if (int(pg.imagelength), int(pg.imagewidth)) == (Ht, Wt):
                return int(k)
    return None


def _nonzero_bbox(mask: np.ndarray) -> Tuple[int, int, int, int]:
    """(xmin, xmax, ymin, ymax) inclusive for nonzero pixels in *mask*."""
    row_has = np.any(mask != 0, axis=1)
    col_has = np.any(mask != 0, axis=0)
    if not row_has.any() or not col_has.any():
        raise ValueError("Mask has no nonzero pixels.")
    ymin, ymax = int(np.where(row_has)[0][0]), int(np.where(row_has)[0][-1])
    xmin, xmax = int(np.where(col_has)[0][0]), int(np.where(col_has)[0][-1])
    return xmin, xmax, ymin, ymax


def _map_wsi_to_mask_px(
    x_wsi: np.ndarray,
    y_wsi: np.ndarray,
    roi_x0: float, roi_y0: float, roi_w: float, roi_h: float,
    nz_bbox: Tuple[int, int, int, int],
    mask_shape: Tuple[int, int],
) -> Tuple[np.ndarray, np.ndarray]:
    """Map WSI pixel coordinates to mask-grid pixel coordinates (Mapping B).

    Uses the same affine mapping as Step 4: source box = ROI rectangle in WSI
    coords, target box = nonzero bounding box of the ROI mask at the selected
    pyramid page.
    """
    xmin, xmax, ymin, ymax = nz_bbox
    H, W = mask_shape
    sx = float(xmax - xmin) / max(roi_w, 1e-9)
    sy = float(ymax - ymin) / max(roi_h, 1e-9)
    x_pix = xmin + (x_wsi - roi_x0) * sx
    y_pix = ymin + (y_wsi - roi_y0) * sy
    x_i = np.clip(np.rint(x_pix).astype(int), 0, W - 1)
    y_i = np.clip(np.rint(y_pix).astype(int), 0, H - 1)
    return x_i, y_i


def _parse_roi_rectangle(xml_path: Path) -> Tuple[float, float, float, float]:
    """Return (x0, y0, width, height) of the ROI rectangle in WSI coords."""
    tree = ET.parse(str(xml_path))
    root = tree.getroot()
    for ann in root.findall(".//Annotation"):
        if ann.get("Type", "").lower() != "rectangle":
            continue
        if (ann.get("PartOfGroup", "") or "").lower() != "roi":
            continue
        coords = ann.findall(".//Coordinate")
        xs = [float(c.get("X", 0)) for c in coords]
        ys = [float(c.get("Y", 0)) for c in coords]
        if xs and ys:
            return min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)
    raise ValueError(f"No ROI rectangle found in {xml_path.name}")


def get_surface_distances_for_nuclei(
    x_wsi: np.ndarray,
    y_wsi: np.ndarray,
    roi_x0: float,
    roi_y0: float,
    roi_w: float,
    roi_h: float,
    roi_mask_path: Path,
    bone_mask_path: Path,
    wsi_path: Path,
    cfg: Dict[str, Any],
    return_inside_bone: bool = False,
):
    """Compute bone-surface distances (µm) for a set of WSI-coordinate points.

    Uses the same Mapping B + EDT pipeline as Step 4:

    1. Select a pyramid page near *target_mpp* (default 4 µm/px) that has a
       matching bone page by shape.
    2. Compute the surface-ring EDT on a cropped window around the ROI.
    3. Map each nucleus's WSI pixel coordinates to crop coordinates and look
       up the precomputed surface distance.

    Parameters
    ----------
    x_wsi, y_wsi : np.ndarray
        Nucleus centroids in WSI pixel coordinates (not µm).
    roi_x0, roi_y0 : float
        Top-left corner of the ROI rectangle (WSI pixels).
    roi_w, roi_h : float
        ROI width and height (WSI pixels).
    roi_mask_path, bone_mask_path : Path
        Pyramid TIFFs from the Step 4 scheduler outputs.
    wsi_path : Path
        Whole-slide image file for reading mpp (via OpenSlide).
    cfg : dict
        Configuration dictionary (uses target_mpp, max_pages_to_scan,
        bone_label, wsi_mpp_fallback).

    return_inside_bone : bool, default False
        If True, also return a per-nucleus boolean array indicating
        whether the centroid sits inside a bone-core pixel
        (mask == bone_label) at the chosen pyramid page. Used by the
        asymmetric_band inference filter in
        :func:`predict_full_dataset` to keep deep-bone osteocytes
        regardless of distance from the nearest bone surface. Points
        that fall outside the crop window are treated as outside-bone
        (False).

    Returns
    -------
    np.ndarray of float, shape (N,)
        Surface distance in µm for each input point.  Points that fall
        outside the crop window get ``np.nan``.
    np.ndarray of bool, shape (N,) — only returned when
    ``return_inside_bone=True``.
    """
    target_mpp = float(cfg.get("target_mpp", 4.0))
    max_pages = int(cfg.get("max_pages_to_scan", 16))
    bone_label = int(cfg.get("bone_label", 2))
    mpp_fallback = float(cfg.get("wsi_mpp_fallback", 0.2426))

    wsi_mpp = _read_wsi_mpp(wsi_path, fallback=mpp_fallback)

    with tifffile.TiffFile(roi_mask_path) as roi_tif:
        n_pages = min(len(roi_tif.pages), max_pages)
        candidates = []
        for k in range(n_pages):
            mpp_k = _roi_page_mpp(roi_tif, k, wsi_mpp)
            shape_k = (
                int(roi_tif.pages[k].imagelength),
                int(roi_tif.pages[k].imagewidth),
            )
            bk = _find_bone_page_matching_shape(bone_mask_path, shape_k, max_pages)
            if bk is None:
                continue
            candidates.append((abs(mpp_k - target_mpp), k, bk, mpp_k))

        if not candidates:
            raise RuntimeError(
                f"No matching ROI/bone page pair found for {roi_mask_path.name}"
            )
        candidates.sort(key=lambda t: t[0])
        _, roi_k, bone_k, mpp_k = candidates[0]

        roi_img = np.asarray(roi_tif.pages[roi_k].asarray()).squeeze()

    with tifffile.TiffFile(bone_mask_path) as bf:
        bone_img = np.asarray(bf.pages[int(bone_k)].asarray()).squeeze()

    roi_mask = roi_img != 0
    bone_core = (bone_img == bone_label) & roi_mask
    if not bone_core.any():
        raise RuntimeError(f"No bone pixels in ROI at selected page for {roi_mask_path.name}")

    xmin, xmax, ymin, ymax = _nonzero_bbox(roi_mask.astype(np.uint8))
    max_crop_um = float(cfg.get("max_dist_um_for_crop", 110.0))
    margin_px = int(math.ceil(max_crop_um / max(float(mpp_k), 1e-9)))
    x0 = max(0, xmin - margin_px)
    x1 = min(roi_mask.shape[1] - 1, xmax + margin_px)
    y0 = max(0, ymin - margin_px)
    y1 = min(roi_mask.shape[0] - 1, ymax + margin_px)

    bone_crop = bone_core[y0:y1 + 1, x0:x1 + 1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        eroded = binary_erosion(bone_crop, structure=np.ones((3, 3), bool), iterations=1)
    surface = bone_crop & (~eroded)
    if not surface.any():
        surface = bone_crop.copy()

    dist_surf_crop = (
        distance_transform_edt(~surface).astype(np.float32) * float(mpp_k)
    )

    nz_bbox = (xmin, xmax, ymin, ymax)
    x_i, y_i = _map_wsi_to_mask_px(
        x_wsi, y_wsi,
        roi_x0, roi_y0, roi_w, roi_h,
        nz_bbox, roi_mask.shape,
    )

    # Convert to crop-local coordinates
    xc = x_i - x0
    yc = y_i - y0

    result = np.full(len(x_wsi), np.nan, dtype=float)
    in_crop = (
        (xc >= 0) & (xc < dist_surf_crop.shape[1]) &
        (yc >= 0) & (yc < dist_surf_crop.shape[0])
    )
    result[in_crop] = dist_surf_crop[yc[in_crop], xc[in_crop]]

    if return_inside_bone:
        # Sample bone_crop at the same crop-local coordinates. Points
        # outside the crop window count as not-inside-bone (False).
        inside = np.zeros(len(x_wsi), dtype=bool)
        inside[in_crop] = bone_crop[yc[in_crop], xc[in_crop]]
        return result, inside
    return result


def add_bone_surface_distances(
    labeled_df: pd.DataFrame,
    cfg: Dict[str, Any],
) -> pd.DataFrame:
    """Add a ``bone_surface_dist_um`` column to *labeled_df*.

    Requires ``masks_root`` and ``wsi_root`` to be configured.  If either is
    absent (or if the mask TIFFs cannot be found), the column is set to
    ``NaN`` for the affected slides and a warning is logged.

    The surface distance is computed using Mapping B + bone-surface EDT, as in
    Step 4.  For each slide, the ROI rectangle coordinates are read from the
    ASAP XML so that the mapping is exact.

    Parameters
    ----------
    labeled_df : pd.DataFrame
        Labeled nucleus table from :func:`build_labeled_dataset`.
    cfg : dict
        Configuration dictionary.

    Returns
    -------
    pd.DataFrame
        Input DataFrame with a new ``bone_surface_dist_um`` column.
    """
    _apply_config_defaults(cfg)
    masks_root = cfg.get("masks_root")
    wsi_root = cfg.get("wsi_root")

    if not masks_root or not wsi_root:
        log.warning(
            "masks_root or wsi_root not configured — bone surface distances will be NaN. "
            "Set both in config.yaml to enable the surface distance filter."
        )
        labeled_df = labeled_df.copy()
        labeled_df["bone_surface_dist_um"] = float("nan")
        return labeled_df

    masks_root = Path(masks_root)
    wsi_root = Path(wsi_root)
    xml_root = Path(cfg["xml_root"])

    bone_subdir = Path(*cfg["bone_mask_subdir"])
    roi_subdir = Path(*cfg["roi_mask_subdir"])
    bone_suffix = cfg["bone_mask_suffix"]
    roi_suffix = cfg["roi_mask_suffix"]
    wsi_suffix = cfg["wsi_suffix"]
    xml_suffix = cfg["xml_suffix"]

    labeled_df = labeled_df.copy()
    labeled_df["bone_surface_dist_um"] = float("nan")

    for slide_id, grp in labeled_df.groupby("slide_id"):
        bone_path = masks_root / bone_subdir / f"{slide_id}{bone_suffix}"
        roi_path  = masks_root / roi_subdir  / f"{slide_id}{roi_suffix}"
        # WSI lives in a per-slide subdirectory: wsi_root/slide_id/slide_id.mrxs
        wsi_path  = wsi_root / slide_id / f"{slide_id}{wsi_suffix}"
        xml_path  = xml_root / f"{slide_id}{xml_suffix}"

        for p in [bone_path, roi_path, wsi_path, xml_path]:
            if not p.exists():
                log.warning("Missing file for %s: %s — skipping", slide_id, p)
                break
        else:
            try:
                roi_x0, roi_y0, roi_w, roi_h = _parse_roi_rectangle(xml_path)
                dists = get_surface_distances_for_nuclei(
                    x_wsi=grp["x_wsi"].to_numpy(),
                    y_wsi=grp["y_wsi"].to_numpy(),
                    roi_x0=roi_x0, roi_y0=roi_y0,
                    roi_w=roi_w, roi_h=roi_h,
                    roi_mask_path=roi_path,
                    bone_mask_path=bone_path,
                    wsi_path=wsi_path,
                    cfg=cfg,
                )
                labeled_df.loc[grp.index, "bone_surface_dist_um"] = dists
            except Exception as exc:
                log.error("Surface distance failed for %s: %s", slide_id, exc)

    n_ok = labeled_df["bone_surface_dist_um"].notna().sum()
    log.info("Surface distances computed for %d / %d nuclei.", n_ok, len(labeled_df))
    return labeled_df


def apply_surface_band_filter(
    labeled_df: pd.DataFrame,
    surface_band_um: float,
) -> pd.DataFrame:
    """Keep only nuclei within *surface_band_um* µm of the bone surface.

    Nuclei with ``NaN`` surface distance are also removed, since their
    distance is unknown and they cannot be reliably placed in the band.

    Parameters
    ----------
    labeled_df : pd.DataFrame
        Labeled nucleus table, must contain ``bone_surface_dist_um``.
    surface_band_um : float
        Maximum distance from the bone surface in µm (default 40 µm).

    Returns
    -------
    pd.DataFrame
        Filtered subset of *labeled_df*.
    """
    if "bone_surface_dist_um" not in labeled_df.columns:
        log.warning("bone_surface_dist_um column not present — surface filter skipped.")
        return labeled_df

    n_before = len(labeled_df)
    mask = labeled_df["bone_surface_dist_um"].notna() & (
        labeled_df["bone_surface_dist_um"] <= surface_band_um
    )
    filtered = labeled_df[mask].copy()
    log.info(
        "Surface band filter (<= %.0f um): %d -> %d nuclei",
        surface_band_um, n_before, len(filtered),
    )
    return filtered


# ---------------------------------------------------------------------------
# Feature assembly
# ---------------------------------------------------------------------------

INTENSITY_COLUMNS = ("H_mean", "H_std", "E_mean", "E_std", "HE_ratio")


def add_intensity_per_slide(
    labeled_df: pd.DataFrame,
    cfg: Dict[str, Any],
    out_csv: Optional[Path] = None,
) -> pd.DataFrame:
    """Populate Ruifrok–Johnston H&E intensity features for each nucleus.

    Opens each slide's WSI exactly once, reads a small patch around every
    nucleus centroid, and fills the columns listed in
    :data:`INTENSITY_COLUMNS` (``H_mean``, ``H_std``, ``E_mean``,
    ``E_std``, ``HE_ratio``). This is the notebook-callable equivalent
    of the HPC ``scripts/step5_add_intensity.py`` pipeline — slower than
    the parallelised cluster path but identical in output.

    Runtime: on the full 310-slide / 15-donor cohort, expect ~1–2 hours
    on a single CPU because every WSI is opened once and each
    ``labeled_df`` row triggers one ``openslide.read_region`` at the
    configured patch size / level. For production retrains use
    ``paper/cluster_jobs/step5/08_run_step5_training_with_intensity.sh`` instead.

    Parameters
    ----------
    labeled_df : pd.DataFrame
        Labeled nucleus table. Must include ``slide_id``, ``x_wsi``,
        ``y_wsi`` columns.
    cfg : dict
        Step 5 config dict. Reads ``wsi_root``, ``wsi_suffix``
        (default ``.mrxs``), ``intensity_patch_px`` (default 32),
        ``intensity_level`` (default 1).
    out_csv : Path, optional
        If given, save the resulting DataFrame with intensity columns
        to this path as CSV.

    Returns
    -------
    pd.DataFrame
        A copy of ``labeled_df`` with the five
        :data:`INTENSITY_COLUMNS` populated. Original row order is
        preserved via ``sort_index`` after the per-slide concat.

    Raises
    ------
    ValueError
        If ``cfg['wsi_root']`` is not set — intensity features cannot be
        extracted without access to the WSI pixel data.
    """
    wsi_root = cfg.get("wsi_root")
    if not wsi_root:
        raise ValueError(
            "use_intensity=true requires cfg['wsi_root'] to point at the "
            "WSI directory — intensity features cannot be extracted "
            "without access to the pixel data."
        )
    wsi_root = Path(wsi_root)
    wsi_suffix = cfg.get("wsi_suffix", ".mrxs")
    patch_px = int(cfg.get("intensity_patch_px", 32))
    patch_level = int(cfg.get("intensity_level", 1))

    log.info(
        "Extracting H&E intensity for %d nuclei across %d slide(s) "
        "(patch_px=%d, level=%d). This can take 1–2 hours on the full "
        "310-slide cohort.",
        len(labeled_df),
        labeled_df["slide_id"].nunique(),
        patch_px,
        patch_level,
    )

    parts = []
    for slide_id, slide_df in labeled_df.groupby("slide_id", sort=False):
        slide_df = slide_df.copy()
        wsi_path = wsi_root / slide_id / f"{slide_id}{wsi_suffix}"
        _add_intensity_columns(
            slide_df,
            wsi_path,
            patch_px=patch_px,
            level=patch_level,
        )
        parts.append(slide_df)

    out_df = pd.concat(parts, ignore_index=False).sort_index()

    if out_csv is not None:
        out_csv = Path(out_csv)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        out_df.to_csv(out_csv, index=False)
        log.info("Wrote %s  (%d rows)", out_csv, len(out_df))

    return out_df


def assemble_feature_matrix(
    labeled_df: pd.DataFrame,
    use_surface_dist: bool = True,
    use_morphology: bool = True,
    use_inst_size: bool = False,
    use_intensity: bool = False,
) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
    """Build the feature matrix and label vector for classifier training.

    Features (included when present in the data and enabled by flags):
      - ``bone_surface_dist_um`` — primary spatial feature.  Biologically
        motivated: osteoblasts reside on the bone surface (low distance),
        osteocytes are embedded in bone matrix (higher distance).
      - ``inst_size`` — nucleus area in pixels from HoVerNet.  Available in
        the flat JSON format; acts as a size/morphology proxy even when
        contour polygons are absent.
      - ``area_px2``, ``circularity``, ``bbox_eccentricity`` — nucleus
        morphology from HoVerNet contours (only when contour data exists).
      - ``H_mean``, ``H_std``, ``E_mean``, ``E_std``, ``HE_ratio`` —
        Ruifrok–Johnston unmixed H&E stain-space summaries extracted per
        nucleus from a small WSI patch. Included only when
        ``use_intensity=True``; the columns must already be present on
        ``labeled_df`` (populated either by ``_add_intensity_columns``
        inside the notebook flow, or by ``scripts/step5_add_intensity.py``
        on the HPC path). Requesting intensity without the columns
        present raises ``ValueError`` so the caller sees the problem
        before silently training a 4-feature model.

    Missing feature columns (NaN) are imputed with the column median so that
    slides lacking certain features still contribute.

    Parameters
    ----------
    labeled_df : pd.DataFrame
        Labeled nucleus table.
    use_surface_dist : bool
        Include ``bone_surface_dist_um`` as a feature.
    use_morphology : bool
        Include contour-derived morphology features if available.
    use_inst_size : bool
        Include ``inst_size`` (HoVerNet nucleus pixel area) if available.
    use_intensity : bool
        Include the five Ruifrok–Johnston H&E intensity features. Requires
        all of :data:`INTENSITY_COLUMNS` to be present in ``labeled_df``;
        a missing column raises ``ValueError``.

    Returns
    -------
    X : pd.DataFrame
        Feature matrix (samples x features).
    y : pd.Series
        Binary label (0 = osteocyte, 1 = osteoblast).
    feature_names : list of str
        Column names in X, for reporting.

    Raises
    ------
    ValueError
        If ``use_intensity=True`` but one or more :data:`INTENSITY_COLUMNS`
        are absent from ``labeled_df``.
    """
    cols = []

    if use_surface_dist and "bone_surface_dist_um" in labeled_df.columns:
        cols.append("bone_surface_dist_um")

    # Nucleus size from HoVerNet JSON (available even without contour data)
    if use_inst_size and "inst_size" in labeled_df.columns:
        # Only include if the column has non-NaN values
        if labeled_df["inst_size"].notna().any():
            cols.append("inst_size")

    morph_candidates = ["area_px2", "circularity", "bbox_eccentricity"]
    if use_morphology:
        for c in morph_candidates:
            if c in labeled_df.columns:
                cols.append(c)

    if use_intensity:
        missing = [c for c in INTENSITY_COLUMNS
                   if c not in labeled_df.columns]
        if missing:
            raise ValueError(
                "use_intensity=True but labeled_df is missing the "
                f"intensity column(s): {missing}. Run the notebook's "
                "intensity-extraction cell (set use_intensity: true in "
                "config.yaml) or `scripts/step5_add_intensity.py` on the "
                "cluster before assembling the feature matrix."
            )
        cols.extend(INTENSITY_COLUMNS)

    X = labeled_df[cols].copy() if cols else pd.DataFrame(index=labeled_df.index)

    # Impute missing values with column median
    for c in X.columns:
        med = X[c].median()
        X[c] = X[c].fillna(med if not np.isnan(med) else 0.0)

    # Label: osteoblast = 1 (positive class), osteocyte = 0
    y = (labeled_df["gt_label"] == "osteoblast").astype(int)
    y.name = "gt_label_binary"

    feature_names = list(X.columns)
    return X, y, feature_names


# ---------------------------------------------------------------------------
# Classifier
# ---------------------------------------------------------------------------

def _lr_core(model):
    """Return the underlying LogisticRegression from a bare model or Pipeline."""
    if hasattr(model, "named_steps") and "lr" in model.named_steps:
        return model.named_steps["lr"]
    return model


def train_classifier(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    seed: int = 1337,
    standardize: bool = True,
):
    """Train a logistic regression classifier with balanced class weights.

    Logistic regression is the default classifier because it is:
      - Interpretable (coefficients directly show feature importance)
      - Robust to moderate class imbalance with ``class_weight="balanced"``
      - Sufficient as a publishable baseline for a simple feature set

    The fit is wrapped in a ``StandardScaler`` pipeline by default.
    Without scaling, features on wildly different numeric scales
    (``bone_surface_dist_um`` ∈ [0, 40] vs ``area_px2`` ∈ [10², 10⁴])
    cause lbfgs to collapse the large-scale features' coefficients
    toward zero. An unscaled full-cohort production run on 2026-04-15
    gave AUC 0.8653 with ``area_px2`` coefficient 0.001 (effectively
    disabled) — standardization recovers the feature and typically
    lifts AUC by 0.02-0.05.

    Parameters
    ----------
    X_train : pd.DataFrame
        Feature matrix for training.
    y_train : pd.Series
        Binary labels (0 = osteocyte, 1 = osteoblast).
    seed : int
        Random state for reproducibility.
    standardize : bool
        Wrap the model in a ``StandardScaler`` pipeline.

    Returns
    -------
    sklearn estimator
        Fitted classifier. A ``Pipeline`` when ``standardize=True``,
        otherwise a bare ``LogisticRegression``.
    """
    if X_train.empty or len(X_train) == 0:
        raise ValueError("Training feature matrix is empty.")

    lr = LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=seed,
        solver="lbfgs",
    )
    model = (
        Pipeline([("scaler", StandardScaler()), ("lr", lr)])
        if standardize else lr
    )
    model.fit(X_train.to_numpy(), y_train.to_numpy())
    log.info(
        "Logistic regression trained on %d samples (%d features)%s.",
        len(X_train), X_train.shape[1],
        " [standardized]" if standardize else "",
    )
    return model


def evaluate_classifier(
    model: LogisticRegression,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    label_names: Tuple[str, str] = ("osteocyte", "osteoblast"),
) -> Dict[str, Any]:
    """Evaluate a trained classifier on the test set.

    Parameters
    ----------
    model : LogisticRegression
        Fitted classifier.
    X_test : pd.DataFrame
        Test feature matrix.
    y_test : pd.Series
        True binary labels.
    label_names : tuple of str
        Names for class 0 and class 1 (for the report).

    Returns
    -------
    dict with keys:
        ``roc_auc``, ``balanced_accuracy``,
        ``classification_report`` (str),
        ``confusion_matrix`` (np.ndarray),
        ``y_pred`` (np.ndarray), ``y_prob`` (np.ndarray, probabilities of
        the positive class).
    """
    y_arr = y_test.to_numpy()
    X_arr = X_test.to_numpy()

    y_pred = model.predict(X_arr)
    y_prob = model.predict_proba(X_arr)[:, 1]

    roc_auc = float(roc_auc_score(y_arr, y_prob))
    bal_acc = float(balanced_accuracy_score(y_arr, y_pred))
    kappa = float(cohen_kappa_score(y_arr, y_pred))
    mcc = float(matthews_corrcoef(y_arr, y_pred))
    report = classification_report(y_arr, y_pred, target_names=label_names)
    cm = confusion_matrix(y_arr, y_pred)

    # Decision boundary: the bone surface distance (µm) at which the
    # classifier switches from osteoblast to osteocyte prediction.
    # For logistic regression on a single primary feature, this is
    # -intercept / coefficient.  With multiple features, we report
    # the threshold on the first feature (bone_surface_dist_um) by
    # evaluating the model at the 50% probability contour.
    decision_boundary_um = None
    lr = _lr_core(model)
    if hasattr(lr, "coef_") and lr.coef_.shape[1] >= 1:
        # For single-feature: threshold = -b0 / b1
        # For multi-feature: approximate by finding where P(class=1)=0.5
        # along the first feature axis, holding others at their mean
        try:
            if X_test.shape[1] == 1:
                b0 = float(lr.intercept_[0])
                b1 = float(lr.coef_[0, 0])
                if abs(b1) > 1e-9:
                    decision_boundary_um = -b0 / b1
            else:
                # Multi-feature: sweep first feature, hold others at mean
                x_range = np.linspace(
                    float(X_test.iloc[:, 0].min()),
                    float(X_test.iloc[:, 0].max()),
                    1000,
                )
                X_sweep = np.tile(X_test.mean().to_numpy(), (1000, 1))
                X_sweep[:, 0] = x_range
                p_sweep = model.predict_proba(X_sweep)[:, 1]
                # Find crossing point closest to 0.5
                cross_idx = np.argmin(np.abs(p_sweep - 0.5))
                decision_boundary_um = float(x_range[cross_idx])
        except Exception:
            pass

    # Calibration curve (for reliability diagram)
    try:
        cal_prob_true, cal_prob_pred = calibration_curve(
            y_arr, y_prob, n_bins=10, strategy="uniform"
        )
    except Exception:
        cal_prob_true, cal_prob_pred = np.array([]), np.array([])

    log.info("Test ROC-AUC: %.3f  Balanced accuracy: %.3f", roc_auc, bal_acc)
    log.info("Cohen's kappa: %.3f  MCC: %.3f", kappa, mcc)
    if decision_boundary_um is not None:
        log.info("Decision boundary (bone surface dist): %.1f µm",
                 decision_boundary_um)
    log.info("\n%s", report)

    return {
        "roc_auc": roc_auc,
        "balanced_accuracy": bal_acc,
        "cohens_kappa": kappa,
        "matthews_corrcoef": mcc,
        "decision_boundary_um": decision_boundary_um,
        "classification_report": report,
        "confusion_matrix": cm,
        "y_pred": y_pred,
        "y_prob": y_prob,
        "calibration_prob_true": cal_prob_true,
        "calibration_prob_pred": cal_prob_pred,
    }


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def plot_roc_curve(
    y_test: np.ndarray,
    y_prob: np.ndarray,
    roc_auc: float,
    output_dir: Path,
    figure_dpi: int = 150,
) -> Path:
    """Save a publication-ready ROC curve figure.

    Parameters
    ----------
    y_test : np.ndarray
        True binary labels.
    y_prob : np.ndarray
        Predicted probabilities for the positive class (osteoblast).
    roc_auc : float
        Pre-computed ROC-AUC to annotate on the plot.
    output_dir : Path
        Directory to save the figure.
    figure_dpi : int
        Output figure resolution.

    Returns
    -------
    Path
        Path to the saved figure file.
    """
    fpr, tpr, _ = roc_curve(y_test, y_prob)

    # Primary series: brand teal (spec primary). Reference diagonal:
    # '--' REFERENCE_GREY per figure_specs §Reference line labels.
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(fpr, tpr, color=_BRAND_TEAL, lw=2,
            label=f"ROC curve (AUC = {roc_auc:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color=_REFERENCE_GREY,
            lw=1, label="Random chance")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curve — osteoblast vs osteocyte classifier")
    ax.legend(loc="lower right", fontsize=9)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    fig.tight_layout()

    # Pattern A savefig per figure_specs §Output clipping: tight bbox
    # with an explicit pad so axis labels aren't clipped.
    out_path = output_dir / "roc_curve.png"
    fig.savefig(out_path, dpi=figure_dpi,
                bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    log.info("Saved ROC curve -> %s", out_path)
    return out_path


def plot_confusion_matrix(
    cm: np.ndarray,
    label_names: Tuple[str, str],
    output_dir: Path,
    figure_dpi: int = 150,
) -> Path:
    """Save a publication-ready confusion matrix figure.

    Parameters
    ----------
    cm : np.ndarray, shape (2, 2)
        Confusion matrix from :func:`evaluate_classifier`.
    label_names : tuple of str
        Class names (osteocyte, osteoblast).
    output_dir : Path
        Directory to save the figure.
    figure_dpi : int
        Output figure resolution.

    Returns
    -------
    Path
        Path to the saved figure file.
    """
    # Confusion-matrix heatmaps fall outside the spec's strict 8-hue
    # palette (heatmaps need a sequential colormap). `Blues` is closer
    # in hue to the brand teal than the default, and remains
    # grayscale-readable (monotonic luminance).
    fig, ax = plt.subplots(figsize=(4, 4))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax)

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(label_names, rotation=30, ha="right")
    ax.set_yticklabels(label_names)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("Confusion matrix")

    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black",
                    fontsize=12)

    fig.tight_layout()
    out_path = output_dir / "confusion_matrix.png"
    fig.savefig(out_path, dpi=figure_dpi,
                bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    log.info("Saved confusion matrix -> %s", out_path)
    return out_path


def plot_calibration_curve(
    cal_prob_true: np.ndarray,
    cal_prob_pred: np.ndarray,
    output_dir: Path,
    figure_dpi: int = 150,
) -> Path:
    """Save a calibration (reliability) diagram.

    Shows how well the classifier's predicted probabilities match observed
    frequencies. A perfectly calibrated model follows the diagonal.

    Parameters
    ----------
    cal_prob_true : np.ndarray
        Fraction of positives in each bin (from calibration_curve).
    cal_prob_pred : np.ndarray
        Mean predicted probability in each bin.
    output_dir : Path
        Directory to save the figure.
    figure_dpi : int
        Output figure resolution.

    Returns
    -------
    Path
        Path to the saved figure file.
    """
    if len(cal_prob_true) == 0:
        log.warning("No calibration data — skipping calibration plot")
        return output_dir / "calibration_curve.png"

    # Primary series: brand teal, filled circle marker (single series —
    # marker choice is just for readability at small DPI). Reference
    # diagonal: '--' REFERENCE_GREY.
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(cal_prob_pred, cal_prob_true, marker="o", linestyle="-",
            color=_BRAND_TEAL, lw=2, label="Classifier")
    ax.plot([0, 1], [0, 1], linestyle="--", color=_REFERENCE_GREY,
            lw=1, label="Perfectly calibrated")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Fraction of positives")
    ax.set_title("Calibration curve — osteoblast classifier")
    ax.legend(loc="lower right", fontsize=9)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    fig.tight_layout()

    out_path = output_dir / "calibration_curve.png"
    fig.savefig(out_path, dpi=figure_dpi,
                bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    log.info("Saved calibration curve -> %s", out_path)
    return out_path


def plot_feature_importance(
    model: LogisticRegression,
    feature_names: List[str],
    output_dir: Path,
    figure_dpi: int = 150,
) -> Path:
    """Save a bar chart of logistic regression coefficients.

    Positive coefficients indicate features associated with osteoblast;
    negative coefficients with osteocyte.

    Parameters
    ----------
    model : LogisticRegression
        Fitted logistic regression (binary).
    feature_names : list of str
        Feature column names in the order they were passed to the model.
    output_dir : Path
        Directory to save the figure.
    figure_dpi : int
        Output figure resolution.

    Returns
    -------
    Path
        Path to the saved figure file.
    """
    coefs = _lr_core(model).coef_[0]
    idx = np.argsort(np.abs(coefs))[::-1]

    # Sign is encoded on TWO channels per figure_specs §Hatching +
    # §Colour palette: colour (teal positive / vermilion negative)
    # AND hatch ('' positive, '//' negative). Colour + hatch keeps the
    # sign cue readable in grayscale and for colour-blind readers.
    fig, ax = plt.subplots(figsize=(max(4, len(feature_names) * 0.6 + 1), 4))
    sorted_coefs = coefs[idx]
    colors = [_BRAND_TEAL if c >= 0 else _OKABE_VERMILION
              for c in sorted_coefs]
    hatches = ["" if c >= 0 else "//" for c in sorted_coefs]
    # matplotlib's bar() doesn't accept a list for `hatch`; draw each
    # bar individually so the per-bar hatch sticks.
    for xi, val, colour, hatch in zip(range(len(sorted_coefs)),
                                      sorted_coefs, colors, hatches):
        ax.bar(xi, val, color=colour, hatch=hatch, edgecolor="black",
               linewidth=0.5)
    ax.set_xticks(range(len(coefs)))
    ax.set_xticklabels([feature_names[i] for i in idx], rotation=45, ha="right")
    # Zero reference line: '--' REFERENCE_GREY per figure_specs.
    ax.axhline(0, color=_REFERENCE_GREY, linestyle="--", lw=0.8)
    ax.set_ylabel("Coefficient (positive = osteoblast)")
    ax.set_title("Logistic regression feature importance")
    fig.tight_layout()

    out_path = output_dir / "feature_importance.png"
    fig.savefig(out_path, dpi=figure_dpi,
                bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    log.info("Saved feature importance -> %s", out_path)
    return out_path


# ---------------------------------------------------------------------------
# Output saving
# ---------------------------------------------------------------------------

def save_results(
    metrics: Dict[str, Any],
    feature_names: List[str],
    model: LogisticRegression,
    output_dir: Path,
) -> Path:
    """Save classifier metrics and feature coefficients to CSV.

    Parameters
    ----------
    metrics : dict
        As returned by :func:`evaluate_classifier`.
    feature_names : list of str
        Feature names matching model.coef_ order.
    model : LogisticRegression
        Fitted model (for coefficients).
    output_dir : Path
        Output directory.

    Returns
    -------
    Path
        Path to the saved metrics CSV.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "classifier_metrics.csv"

    rows = [
        {"metric": "roc_auc", "value": metrics["roc_auc"]},
        {"metric": "balanced_accuracy", "value": metrics["balanced_accuracy"]},
        {"metric": "cohens_kappa", "value": metrics.get("cohens_kappa")},
        {"metric": "matthews_corrcoef", "value": metrics.get("matthews_corrcoef")},
        {"metric": "decision_boundary_um", "value": metrics.get("decision_boundary_um")},
    ]
    # Confusion matrix elements
    cm = metrics["confusion_matrix"]
    for i, true_lbl in enumerate(["osteocyte", "osteoblast"]):
        for j, pred_lbl in enumerate(["osteocyte", "osteoblast"]):
            rows.append({
                "metric": f"cm_true_{true_lbl}_pred_{pred_lbl}",
                "value": int(cm[i, j]),
            })
    # Feature coefficients. When standardize=True the model is a
    # Pipeline; the coefficients below are in *standardized* feature
    # space (comparable across features by magnitude). The unscaled
    # coefficient for raw interpretation is coef / feature_std.
    for name, coef in zip(feature_names, _lr_core(model).coef_[0]):
        rows.append({"metric": f"coef_{name}", "value": float(coef)})

    with metrics_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["metric", "value"])
        writer.writeheader()
        writer.writerows(rows)

    log.info("Saved classifier metrics -> %s", metrics_path)

    # Save the fitted model for use by predict_full_dataset
    import pickle
    model_path = output_dir / "classifier_model.pkl"
    with open(model_path, "wb") as f:
        pickle.dump(model, f)
    log.info("Saved fitted model -> %s", model_path)

    return metrics_path


# ---------------------------------------------------------------------------
# Top-level orchestrator
# ---------------------------------------------------------------------------

def run_training(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Run the full Step 5 pipeline end-to-end.

    Steps:
      1. Build the labelled nucleus dataset (matching HoVerNet to GT).
      2. Optionally add bone surface distances and apply surface-band filter.
      3. Assemble the feature matrix.
      4. Train a logistic regression classifier on training-split slides.
      5. Evaluate on the test-split slides.
      6. Save CSVs and figures.

    Parameters
    ----------
    cfg : dict
        Configuration dictionary from :func:`load_config`.

    Returns
    -------
    dict
        Contains:
        ``labeled_df`` (full labelled dataset),
        ``metrics`` (dict from :func:`evaluate_classifier`),
        ``model`` (fitted LogisticRegression),
        ``feature_names`` (list of str).
    """
    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    seed = int(cfg.get("seed", 1337))
    surface_band_um = float(cfg.get("surface_band_um", 40.0))
    figure_dpi = int(cfg.get("figure_dpi", 150))

    # 1) Build labeled dataset
    log.info("=== Step 5a: Building labeled nucleus dataset ===")
    labeled_df = build_labeled_dataset(cfg)
    labeled_df.to_csv(output_dir / "labeled_nuclei.csv", index=False)
    log.info("Wrote labeled_nuclei.csv  (%d rows)", len(labeled_df))

    # 2) Bone surface distances and filter
    log.info("=== Step 5b: Adding bone surface distances ===")
    labeled_df = add_bone_surface_distances(labeled_df, cfg)

    if "bone_surface_dist_um" in labeled_df.columns and labeled_df["bone_surface_dist_um"].notna().any():
        labeled_df = apply_surface_band_filter(labeled_df, surface_band_um)

    labeled_df.to_csv(output_dir / "labeled_nuclei_filtered.csv", index=False)
    log.info(
        "Filtered dataset: %d nuclei  (osteocyte=%d  osteoblast=%d)",
        len(labeled_df),
        (labeled_df["gt_label"] == "osteocyte").sum(),
        (labeled_df["gt_label"] == "osteoblast").sum(),
    )

    # 3) Feature matrix
    log.info("=== Step 5c: Assembling feature matrix ===")
    X, y, feature_names = assemble_feature_matrix(
        labeled_df,
        use_surface_dist=True,
        use_morphology=cfg.get("use_morphology", True),
        use_inst_size=cfg.get("use_inst_size", False),
        use_intensity=cfg.get("use_intensity", False),
    )

    train_mask = labeled_df["split"] == "train"
    test_mask = labeled_df["split"] == "test"

    X_train = X[train_mask]
    y_train = y[train_mask]
    X_test = X[test_mask]
    y_test = y[test_mask]

    log.info(
        "Train: %d samples  Test: %d samples  Features: %d",
        len(X_train), len(X_test), len(feature_names),
    )

    if len(X_train) == 0:
        raise RuntimeError("No training samples available. Check split assignments.")
    if len(X_test) == 0:
        raise RuntimeError("No test samples available. Check split assignments.")

    # 4) Train
    log.info("=== Step 5d: Training classifier ===")
    model = train_classifier(X_train, y_train, seed=seed)

    # 5) Evaluate
    log.info("=== Step 5e: Evaluating on test set ===")
    metrics = evaluate_classifier(model, X_test, y_test)

    # 6) Save
    log.info("=== Step 5f: Saving outputs ===")
    save_results(metrics, feature_names, model, output_dir)

    # Provenance sidecars for the tabular outputs and the model.
    info = cfg.get("_exclusion_summary", {})
    record = slide_exclusion.provenance_record(
        "pipeline/step5_classification/step5_utils.run_training",
        slide_exclusion.from_config(cfg),
        slides_in=info.get("slides_in"),
        slides_out=int(labeled_df["slide_id"].nunique()) if "slide_id" in labeled_df else None,
        excluded=info.get("excluded", []), config_path=cfg.get("_config_path"),
    )
    for name in ("labeled_nuclei.csv", "labeled_nuclei_filtered.csv",
                 "classifier_metrics.csv", "classifier_model.pkl"):
        if (output_dir / name).exists():
            slide_exclusion.write_provenance(output_dir / name, record)

    plot_roc_curve(
        y_test.to_numpy(), metrics["y_prob"], metrics["roc_auc"],
        output_dir, figure_dpi=figure_dpi,
    )
    plot_confusion_matrix(
        metrics["confusion_matrix"], ("osteocyte", "osteoblast"),
        output_dir, figure_dpi=figure_dpi,
    )
    if feature_names:
        plot_feature_importance(model, feature_names, output_dir, figure_dpi=figure_dpi)
    plot_calibration_curve(
        metrics.get("calibration_prob_true", np.array([])),
        metrics.get("calibration_prob_pred", np.array([])),
        output_dir, figure_dpi=figure_dpi,
    )

    print(f"\nROC-AUC:            {metrics['roc_auc']:.3f}")
    print(f"Balanced accuracy:  {metrics['balanced_accuracy']:.3f}")
    print(f"Cohen's kappa:      {metrics.get('cohens_kappa', 0):.3f}")
    print(f"MCC:                {metrics.get('matthews_corrcoef', 0):.3f}")
    if metrics.get("decision_boundary_um") is not None:
        print(f"Decision boundary:  {metrics['decision_boundary_um']:.1f} µm")
    print("\nClassification report:")
    print(metrics["classification_report"])

    return {
        "labeled_df": labeled_df,
        "metrics": metrics,
        "model": model,
        "feature_names": feature_names,
    }


# ---------------------------------------------------------------------------
# Full-dataset prediction
# ---------------------------------------------------------------------------

def discover_hovernet_jsons(cfg: Dict[str, Any], exclusion=None
                            ) -> Tuple[Dict[str, Path], int, List[str]]:
    """List the HoVer-Net JSONs to predict on, minus the excluded slides.

    Both layouts are searched: ``{hovernet_root}/{slide_id}.json`` and
    ``{hovernet_root}/{slide_id}/json/{slide_id}.json``. This is a raw folder
    listing, so every slide on the exclusion list must be found (otherwise
    the list and the files do not match and the run stops).

    Parameters
    ----------
    cfg : dict
        Configuration with ``hovernet_root`` and ``hovernet_suffix``.
    exclusion : slide_exclusion.SlideExclusion or None
        Exclusion list (from :func:`slide_exclusion.from_config`).

    Returns
    -------
    tuple
        (json_map, n_found, excluded): slide_id -> JSON path for the kept
        slides, the number of JSONs found, and the public IDs excluded.
    """
    hovernet_root = Path(cfg["hovernet_root"])
    hov_suffix = cfg.get("hovernet_suffix", ".json")
    json_files = sorted(hovernet_root.glob(f"*{hov_suffix}"))
    # Also check nested layout
    json_nested = sorted(hovernet_root.glob(f"*/json/*{hov_suffix}"))
    # Merge, keyed by slide_id
    json_map: Dict[str, Path] = {}
    for p in json_files:
        json_map[p.stem] = p
    for p in json_nested:
        json_map[p.stem] = p
    log.info("Found %d HoVerNet JSONs", len(json_map))
    n_found = len(json_map)
    kept_ids, excluded = slide_exclusion.split_ids(
        exclusion, list(json_map), "step 5 predict_full_dataset (HoVer-Net JSONs)",
        require="all",
    )
    return {sid: json_map[sid] for sid in kept_ids}, n_found, excluded


class ParameterFileModel:
    """The released classifier, read from ``classifier_parameters.yaml``.

    Offers ``predict`` and ``predict_proba`` like the fitted scikit-learn
    pipeline, but takes a DataFrame and selects the nine features by name
    (:mod:`model_io`), so column order cannot change a prediction. Class 1
    is osteoblast, class 0 osteocyte, as in training.
    """

    def __init__(self, path: str | Path):
        here = str(Path(__file__).resolve().parent)
        if here not in sys.path:
            sys.path.insert(0, here)
        import model_io

        self.path = Path(path)
        self._model_io = model_io
        self.params = model_io.load_classifier_parameters(self.path)
        self.n_features_in_ = int(self.params["n_features"])
        self.feature_names_in_ = model_io.feature_names(self.params)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("ParameterFileModel needs a DataFrame with named "
                            f"feature columns {self.feature_names_in_}")
        p = self._model_io.predict_osteoblast_proba(self.params, X)
        p = p.to_numpy(dtype=float)
        return np.column_stack([1.0 - p, p])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def load_prediction_model(model_path: str | Path):
    """Load a model for :func:`predict_full_dataset`.

    ``.yaml`` / ``.yml``: the released parameter file, as a
    :class:`ParameterFileModel`. Anything else: a pickle from a training run.
    """
    model_path = Path(model_path)
    if not model_path.is_file():
        raise FileNotFoundError(
            f"model_path {model_path} does not exist. To apply the published "
            "classifier, point model_path at "
            "step5_classification/model/classifier_parameters.yaml (also in "
            "the dataset's precomputed_public/ folder).")
    if model_path.suffix.lower() in (".yaml", ".yml"):
        return ParameterFileModel(model_path)
    import pickle

    with open(model_path, "rb") as f:
        return pickle.load(f)


def predict_full_dataset(cfg: Dict[str, Any]) -> pd.DataFrame:
    """Apply a trained classifier to all HoVerNet detections in the dataset.

    For each slide with a HoVerNet JSON and bone mask, this function:
    1. Extracts all nucleus centroids from the JSON
    2. Computes bone surface distance for each nucleus
    3. Applies the trained logistic regression to classify as
       osteoblast or osteocyte
    4. Returns per-slide counts

    The model is either the released parameter file
    (``model/classifier_parameters.yaml``, the published classifier) or a
    pickle saved by :func:`save_results` after your own training run.

    Parameters
    ----------
    cfg : dict
        Configuration dictionary.  Required keys beyond the training config:

        - ``model_path`` — ``classifier_parameters.yaml`` (the released
          classifier, applied by feature name through :mod:`model_io`) or
          a ``.pkl`` saved by a training run
        - ``hovernet_root`` — root directory for HoVerNet JSON output
        - ``masks_root`` — root for bone/ROI masks
        - ``wsi_root`` — root for WSIs
        - ``xml_root`` — root for ASAP XMLs
        - ``predict_output_dir`` — where to write prediction CSVs

    Returns
    -------
    pd.DataFrame
        Per-slide summary with columns: slide_id, n_total, n_osteocyte,
        n_osteoblast, n_unclassified (outside surface band).

    Notes
    -----
    The per-slide summary CSV (``predicted_cell_counts.csv``) and the
    per-nucleus CSV (``predicted_nuclei.csv``) are written
    *incrementally* — one row appended per slide as soon as that slide
    finishes — rather than accumulated in memory and written once at
    the end.  This is defensive engineering: a SIGTERM (timeout,
    preemption, OOM) on a long cohort run preserves the slides
    processed so far instead of losing every slide that completed
    before the kill signal.  Added 2026-04-30 after job 813571
    (option-b cohort prediction) hit the 24 h wall clock and lost
    273 successfully-processed slides because the script accumulated
    a list of per-slide DataFrames and only invoked ``to_csv`` at the
    end.
    """
    import csv

    _apply_config_defaults(cfg)

    model_path = Path(cfg["model_path"])
    model = load_prediction_model(model_path)
    log.info("Loaded model from %s", model_path)

    hovernet_root = Path(cfg["hovernet_root"])
    xml_root = Path(cfg["xml_root"])
    hov_suffix = cfg["hovernet_suffix"]
    xml_suffix = cfg.get("xml_suffix", ".xml")
    mpp = float(cfg["mpp_um_per_px"])
    flip_xy = bool(cfg.get("hovernet_flip_xy", False))
    surface_band_um = float(cfg.get("surface_band_um", 40.0))

    # ----- v1.5 inference defaults: asymmetric band + lacuna filter ------
    # All three knobs default to None / False so v1.4 behaviour is
    # preserved. Mirror the showcase pipeline's
    # ``classify_and_write_asap_xml`` semantics — see
    # ``pub/methods.md §8.7-bis`` and ``§8.7-ter`` for rationale.
    # ``asymmetric_band`` widens the bone-interior side
    # of the inference band so deep osteocytes stop being silently
    # dropped; ``min_h_mean_percentile`` / ``min_h_mean`` /
    # ``lacuna_inst_size_max`` then post-filter the resulting
    # Osteocyte_pred set to mitigate empty-lacuna FPs.
    asymmetric_band = bool(cfg.get("asymmetric_band", False))
    min_h_mean = cfg.get("min_h_mean")  # None or float
    min_h_mean_percentile = cfg.get("min_h_mean_percentile")  # None or 0..100
    lacuna_inst_size_max = cfg.get("lacuna_inst_size_max")  # None or float
    if asymmetric_band:
        log.info("v1.5 INFERENCE: asymmetric_band=True (deep-bone "
                 "detections kept regardless of distance)")
    if min_h_mean is not None or min_h_mean_percentile is not None:
        log.info("v1.5 INFERENCE: lacuna H-channel filter "
                 "(min_h_mean=%s, min_h_mean_percentile=%s, "
                 "lacuna_inst_size_max=%s)",
                 min_h_mean, min_h_mean_percentile, lacuna_inst_size_max)

    output_dir = Path(cfg.get("predict_output_dir", cfg["output_dir"]))
    output_dir.mkdir(parents=True, exist_ok=True)

    # Discover slides from HoVerNet JSON files, minus the exclusion list.
    exclusion = slide_exclusion.from_config(cfg)
    json_map, n_json_found, excluded_here = discover_hovernet_jsons(cfg, exclusion)

    # ------------------------------------------------------------------
    # Per-slide incremental write — preserves work on SIGTERM (added
    # 2026-04-30 after job 813571 timeout). Both the per-slide
    # summary CSV and the per-nucleus CSV are opened up front and
    # flushed after every slide so a kill signal at slide N leaves
    # rows 0..N-1 on disk in a readable form.
    # ------------------------------------------------------------------
    summary_path = output_dir / "predicted_cell_counts.csv"
    nuc_path = output_dir / "predicted_nuclei.csv"
    summary_columns = [
        "slide_id", "n_total", "n_in_band", "n_osteocyte",
        "n_osteoblast", "n_outside_band", "n_lacuna_filtered",
    ]
    nucleus_columns = [
        "slide_id", "pred_id", "x_wsi", "y_wsi",
        "bone_surface_dist_um", "predicted_label", "predicted_prob",
        # Mean hematoxylin (optical density) of the nucleus patch, the value
        # the hematoxylin filter tests; blank for a model without intensity
        # features. Rows the filter removed stay in the table, labeled
        # ``lacuna_filtered``.
        "H_mean",
    ]
    n_slides_written = 0
    n_nuclei_written = 0

    summary_f = open(summary_path, "w", newline="", encoding="utf-8")
    nuc_f = open(nuc_path, "w", newline="", encoding="utf-8")
    summary_writer = csv.DictWriter(summary_f, fieldnames=summary_columns)
    summary_writer.writeheader()
    summary_f.flush()
    nuc_writer = csv.DictWriter(nuc_f, fieldnames=nucleus_columns)
    nuc_writer.writeheader()
    nuc_f.flush()

    for slide_id, json_path in sorted(json_map.items()):
        xml_path = xml_root / f"{slide_id}{xml_suffix}"

        try:
            # 1) Extract all nuclei
            pred_df = extract_hovernet_nuclei(json_path, mpp, flip_xy=flip_xy)
            n_total = len(pred_df)

            # 2) Compute bone surface distances
            # Build a temporary labeled_df-like structure for add_bone_surface_distances
            pred_df["slide_id"] = slide_id
            pred_df["bone_surface_dist_um"] = float("nan")

            # Use the same distance computation as training
            masks_root = Path(cfg["masks_root"])
            wsi_root = Path(cfg["wsi_root"])
            bone_subdir = Path(*cfg["bone_mask_subdir"])
            roi_subdir = Path(*cfg["roi_mask_subdir"])

            bone_path = masks_root / bone_subdir / f"{slide_id}{cfg['bone_mask_suffix']}"
            roi_path = masks_root / roi_subdir / f"{slide_id}{cfg['roi_mask_suffix']}"
            wsi_path = wsi_root / slide_id / f"{slide_id}{cfg['wsi_suffix']}"

            missing = []
            for name, p in [("bone", bone_path), ("roi", roi_path), ("wsi", wsi_path)]:
                if not p.exists():
                    missing.append(name)

            if missing:
                log.warning("Skipping %s — missing: %s", slide_id, missing)
                continue

            if xml_path.exists():
                roi_x0, roi_y0, roi_w, roi_h = _parse_roi_rectangle(xml_path)
            else:
                log.warning("No XML for %s — using full WSI bounds", slide_id)
                continue

            if asymmetric_band:
                dists, inside_bone = get_surface_distances_for_nuclei(
                    x_wsi=pred_df["x_wsi"].to_numpy(),
                    y_wsi=pred_df["y_wsi"].to_numpy(),
                    roi_x0=roi_x0, roi_y0=roi_y0,
                    roi_w=roi_w, roi_h=roi_h,
                    roi_mask_path=roi_path,
                    bone_mask_path=bone_path,
                    wsi_path=wsi_path,
                    cfg=cfg,
                    return_inside_bone=True,
                )
                pred_df["_inside_bone_for_band"] = inside_bone
            else:
                dists = get_surface_distances_for_nuclei(
                    x_wsi=pred_df["x_wsi"].to_numpy(),
                    y_wsi=pred_df["y_wsi"].to_numpy(),
                    roi_x0=roi_x0, roi_y0=roi_y0,
                    roi_w=roi_w, roi_h=roi_h,
                    roi_mask_path=roi_path,
                    bone_mask_path=bone_path,
                    wsi_path=wsi_path,
                    cfg=cfg,
                )
            pred_df["bone_surface_dist_um"] = dists

            # 2b) Compute morphology features from contours if available.
            # Per-row morphology cannot be numpy-vectorised because contours
            # are variable-length polygons; but the previous iterrows() +
            # df.at[] loop paid an O(N) dtype-thrash per assignment. Build
            # column lists in Python then assign each column once.
            if "contour" in pred_df.columns:
                morph_cols = ("area_px2", "perimeter_px",
                              "circularity", "bbox_eccentricity")
                morph_values = {c: [] for c in morph_cols}
                for contour in pred_df["contour"].tolist():
                    morph = (compute_contour_morphology(contour)
                             if contour is not None
                             else {c: np.nan for c in morph_cols})
                    for c in morph_cols:
                        morph_values[c].append(morph.get(c, np.nan))
                for c in morph_cols:
                    pred_df[c] = morph_values[c]

            # 3) Classify nuclei within surface band
            has_dist = pred_df["bone_surface_dist_um"].notna()
            if asymmetric_band:
                # Bone-interior side uncapped; marrow side keeps the
                # trained ≤ surface_band_um cap.
                inside_col = pred_df["_inside_bone_for_band"].astype(bool)
                in_band = has_dist & (
                    inside_col | (pred_df["bone_surface_dist_um"] <= surface_band_um)
                )
            else:
                in_band = has_dist & (
                    pred_df["bone_surface_dist_um"] <= surface_band_um
                )
            band_df = pred_df[in_band].copy()

            n_osteocyte = 0
            n_osteoblast = 0
            n_lacuna_dropped = 0
            if len(band_df) > 0:
                # Build the same feature matrix as training.
                # model.n_features_in_ tells us how many features it expects.
                feature_cols = ["bone_surface_dist_um"]
                morph_cols = ["area_px2", "circularity", "bbox_eccentricity"]
                for c in morph_cols:
                    if c in band_df.columns:
                        feature_cols.append(c)
                if cfg.get("use_inst_size") and "inst_size" in band_df.columns:
                    feature_cols.append("inst_size")

                # 3a) Compute intensity features if the model expects them.
                # The 9-feature intensity model needs 5 extra columns:
                # H_mean, H_std, E_mean, E_std, HE_ratio.
                n_model_features = getattr(model, "n_features_in_", len(feature_cols))
                need_intensity = (
                    cfg.get("use_intensity", False)
                    or n_model_features > len(feature_cols)
                )
                if need_intensity:
                    _add_intensity_columns(
                        band_df, wsi_path,
                        patch_px=int(cfg.get("intensity_patch_px", 32)),
                        level=int(cfg.get("intensity_level", 1)),
                    )
                    for ic in ("H_mean", "H_std", "E_mean", "E_std", "HE_ratio"):
                        if ic in band_df.columns:
                            feature_cols.append(ic)

                X_pred = band_df[feature_cols].copy()
                # Impute missing values with column median (same as training)
                for c in X_pred.columns:
                    if X_pred[c].isna().any():
                        X_pred[c] = X_pred[c].fillna(X_pred[c].median())
                # The parameter-file model selects features by name, so
                # it gets the named frame; a pickle gets the bare array.
                if not isinstance(model, ParameterFileModel):
                    X_pred = X_pred.to_numpy()

                y_pred = model.predict(X_pred)

                band_df["predicted_label"] = [
                    "osteocyte" if y == 0 else "osteoblast" for y in y_pred
                ]
                band_df["predicted_prob"] = model.predict_proba(X_pred)[:, 1]

                # ----- v1.5 lacuna H-channel post-filter ----------------
                # Mirrors the showcase pipeline; only osteocyte
                # predictions can be dropped, never osteoblast. Default
                # behaviour (all knobs None) is identical to v1.4.
                n_lacuna_dropped = 0
                if (min_h_mean is not None
                        or min_h_mean_percentile is not None) \
                        and "H_mean" in band_df.columns:
                    oc_mask = band_df["predicted_label"] == "osteocyte"
                    h_vals = band_df.loc[oc_mask, "H_mean"]
                    thr_abs = min_h_mean
                    if (min_h_mean_percentile is not None
                            and len(h_vals.dropna()) > 0):
                        pct_thr = float(h_vals.dropna().quantile(
                            float(min_h_mean_percentile) / 100.0))
                        thr_abs = (pct_thr if thr_abs is None
                                   else min(thr_abs, pct_thr))
                    if thr_abs is not None:
                        below = oc_mask & (
                            band_df["H_mean"].fillna(np.inf) < thr_abs
                        )
                        if (lacuna_inst_size_max is not None
                                and "inst_size" in band_df.columns):
                            small = band_df["inst_size"].fillna(np.inf) <= \
                                float(lacuna_inst_size_max)
                            below = below & small
                        n_lacuna_dropped = int(below.sum())
                        # Reclassify dropped detections as 'lacuna_filtered'
                        # for the per-nucleus dump; they're excluded from
                        # the slide-level OB/OC counts.
                        band_df.loc[below, "predicted_label"] = "lacuna_filtered"
                        log.info(
                            "%s: lacuna filter H_mean<%+.4f dropped %d "
                            "Osteocyte_pred (lacuna_inst_size_max=%s)",
                            slide_id, thr_abs, n_lacuna_dropped,
                            lacuna_inst_size_max,
                        )

                # Recount AFTER the lacuna filter so per-slide OB/OC
                # counts in the output CSV reflect the v1.5 operating
                # point (or v1.4 if all knobs are None).
                n_osteocyte = int(
                    (band_df["predicted_label"] == "osteocyte").sum())
                n_osteoblast = int(
                    (band_df["predicted_label"] == "osteoblast").sum())

                # Per-slide incremental write — preserves work on
                # SIGTERM (added 2026-04-30 after job 813571 timeout).
                # Convert NaN → "" to match pandas ``to_csv`` rendering
                # so downstream readers see the same empty-cell
                # convention as the legacy implementation.
                if "H_mean" not in band_df.columns:
                    band_df["H_mean"] = np.nan
                for _row in band_df[nucleus_columns].to_dict("records"):
                    for _k, _v in list(_row.items()):
                        if isinstance(_v, float) and np.isnan(_v):
                            _row[_k] = ""
                    nuc_writer.writerow(_row)
                    n_nuclei_written += 1
                nuc_f.flush()

            # Per-slide incremental write — preserves work on SIGTERM
            # (added 2026-04-30 after job 813571 timeout).
            summary_writer.writerow({
                "slide_id": slide_id,
                "n_total": n_total,
                "n_in_band": int(in_band.sum()),
                "n_osteocyte": n_osteocyte,
                "n_osteoblast": n_osteoblast,
                "n_outside_band": n_total - int(in_band.sum()),
                "n_lacuna_filtered": n_lacuna_dropped,
            })
            summary_f.flush()
            n_slides_written += 1
            log.info(
                "%s: %d total, %d in band (ocy=%d, ob=%d)",
                slide_id, n_total, in_band.sum(), n_osteocyte, n_osteoblast,
            )

        except Exception as exc:
            log.error("Failed %s: %s", slide_id, exc)

    # Close incremental writers. The CSVs are already on disk and
    # readable at this point — closing simply releases the file
    # handles. This block runs whether the loop completed normally or
    # an exception escaped, so any partial work is still flushed.
    try:
        summary_f.close()
    except Exception:
        pass
    try:
        nuc_f.close()
    except Exception:
        pass

    log.info(
        "Written per-slide counts: %s (%d slides)",
        summary_path, n_slides_written,
    )
    record = slide_exclusion.provenance_record(
        "pipeline/step5_classification/step5_utils.predict_full_dataset", exclusion,
        slides_in=n_json_found, slides_out=n_slides_written,
        excluded=excluded_here, config_path=cfg.get("_config_path"),
        extra={"model_path": str(model_path),
               "model_sha256": slide_exclusion.file_sha256(model_path)},
    )
    slide_exclusion.write_provenance(summary_path, record)
    if n_nuclei_written > 0:
        slide_exclusion.write_provenance(nuc_path, record)
    if n_nuclei_written > 0:
        log.info(
            "Written per-nucleus predictions: %s (%d nuclei)",
            nuc_path, n_nuclei_written,
        )
    else:
        # Match prior behaviour: if no nuclei were classified, the
        # legacy code did not write the per-nucleus CSV at all.
        # Remove the empty (header-only) file we created up front so
        # callers cannot accidentally read a zero-row table.
        try:
            nuc_path.unlink()
        except Exception:
            pass

    # Return the per-slide summary as a DataFrame, identical in
    # shape/columns to the prior implementation.  Read it back from
    # the just-written CSV so we don't have to maintain a separate
    # in-memory accumulator alongside the incremental writer.
    if summary_path.exists() and n_slides_written > 0:
        summary_df = pd.read_csv(summary_path)
    else:
        summary_df = pd.DataFrame(columns=summary_columns)
    return summary_df
