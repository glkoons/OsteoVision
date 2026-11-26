"""
step4_utils.py — Step 4: Pretrained HoVerNet Baseline Evaluation
OsteoVision Pipeline

Evaluates the performance of a pretrained (generic) HoVerNet nucleus detector
against expert ground-truth (GT) ASAP XML annotations in bone histology ROIs.

Design decisions (locked — do not change without updating the Methods section):
  - QC1 and QC2 use **distance to bone core**: every pixel inside bone has
    distance 0 µm by construction of the distance transform.
  - Band restriction (20 µm / 40 µm) uses **distance to bone surface**
    (outer 1-pixel ring of bone core), not core distance.  This keeps nuclei
    deep inside thick trabeculae in the "near bone" pool for QC while still
    capturing the biologically meaningful peri-surface zone for detection.
  - GT and HoVerNet coordinates are both treated as **WSI coordinates**, mapped
    to the working pyramid page via **Mapping B**:
      source box = ROI rectangle from ASAP XML (WSI coords)
      target box = nonzero bounding box of the ROI mask at the selected page
  - The working pyramid page is chosen to be near **target_mpp** (default 4 µm/px)
    using OpenSlide WSI mpp + ROI page width ratios.  A shape-matching bone page
    is also required.  This avoids the "identical 20 vs 40 µm metrics" bug that
    occurs when an overly coarse page is selected.
  - EDT is computed on a **cropped window** (ROI bbox + margin) to keep memory
    and runtime manageable for large slides.
  - Detection matching is **greedy 1:1 nearest-neighbour within 10 µm**.

Dependencies:
  numpy, scipy (distance_transform_edt, binary_erosion, cKDTree),
  tifffile, pyyaml
  openslide (optional — falls back to wsi_mpp_fallback if not installed)
  tqdm (optional — falls back to plain iteration)
"""

from __future__ import annotations

import csv
import json
import logging
import math
import sys
import time
import warnings
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import tifffile as tiff
import yaml
from scipy.ndimage import binary_erosion, distance_transform_edt
from scipy.spatial import cKDTree

try:
    from tqdm import tqdm as _tqdm
except ImportError:
    _tqdm = None  # tqdm is optional; falls back to plain list

# Shared exclusion-list helper (pipeline/slide_exclusion.py), one folder up.
_PIPELINE_DIR = str(Path(__file__).resolve().parent.parent)
if _PIPELINE_DIR not in sys.path:
    sys.path.insert(0, _PIPELINE_DIR)
import slide_exclusion  # noqa: E402

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class ROI:
    """ROI rectangle in WSI coordinate space (full-slide pixel units).

    Attributes
    ----------
    x0, x1 : float
        Left and right x coordinates (WSI pixels).
    y0, y1 : float
        Top and bottom y coordinates (WSI pixels).
    """

    x0: float
    x1: float
    y0: float
    y1: float

    @property
    def w(self) -> float:
        """Width of the ROI in WSI pixels."""
        return float(self.x1 - self.x0)

    @property
    def h(self) -> float:
        """Height of the ROI in WSI pixels."""
        return float(self.y1 - self.y0)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

def _apply_config_defaults(cfg: Dict[str, Any]) -> None:
    """Apply default values to a config dict in-place."""
    cfg.setdefault("bone_label", 2)
    cfg.setdefault("roi_group_name", "roi")
    cfg.setdefault("dot_groups", ["Osteocytes", "Osteoblasts"])
    cfg.setdefault("bone_mask_subdir", ["bone_segmentation", "HE"])
    cfg.setdefault("bone_mask_suffix", "_bone.tif")
    cfg.setdefault("roi_mask_subdir", ["gt_masks", "ROI"])
    cfg.setdefault("roi_mask_suffix", "_roi_mask.tif")
    cfg.setdefault("hovernet_subdir", ["hovernet", "HE"])
    cfg.setdefault("hovernet_suffix", ".json")
    cfg.setdefault("wsi_suffix", ".mrxs")
    cfg.setdefault("target_mpp", 4.0)
    cfg.setdefault("max_pages_to_scan", 16)
    cfg.setdefault("max_dist_um_for_crop", 110.0)
    cfg.setdefault("qc1_min_fraction", 0.80)
    cfg.setdefault("qc2_min_fraction", 0.20)
    cfg.setdefault("bands_um", [20.0, 40.0])
    cfg.setdefault("match_radius_um", 10.0)
    cfg.setdefault("wsi_mpp_fallback", 0.2426)


def load_config(config_path: str | Path) -> Dict[str, Any]:
    """Load and validate the YAML configuration file.

    Parameters
    ----------
    config_path : str or Path
        Path to config.yaml (or the template copy you have filled in).

    Returns
    -------
    dict
        Configuration dictionary with all keys from the YAML file.

    Raises
    ------
    FileNotFoundError
        If *config_path* does not exist.
    KeyError
        If required keys are missing.
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with config_path.open() as f:
        cfg = yaml.safe_load(f)

    required = ["xml_root", "masks_root", "wsi_root", "output_dir"]
    missing = [k for k in required if k not in cfg]
    if missing:
        raise KeyError(f"Config is missing required keys: {missing}")

    _apply_config_defaults(cfg)
    # Remembered so each output's provenance record can hash the config.
    cfg["_config_path"] = str(config_path)
    return cfg


# ---------------------------------------------------------------------------
# Slide discovery
# ---------------------------------------------------------------------------

def discover_slides(cfg: Dict[str, Any]) -> List[Dict[str, Path]]:
    """Find all processable slides by scanning GT XML directories.

    Walks ``xml_root / batch / *.xml`` for each batch listed in config and
    builds the expected paths for the matching ROI mask, bone mask, HoVerNet
    JSON, and WSI file.  Slides that are missing any required file are
    logged as warnings and excluded from the returned list.

    Slides on the exclusion list (config key ``excluded_slides``, see
    ``pipeline/slide_exclusion.py``) are removed first. Every listed slide
    must be among the XMLs found, otherwise the run stops. The counts are
    stored in ``cfg["_exclusion_summary"]`` for the provenance records.

    Parameters
    ----------
    cfg : dict
        Configuration dictionary from :func:`load_config`.

    Returns
    -------
    list of dict
        One dict per processable slide with keys:
        ``batch``, ``slide_id``, ``xml_path``, ``roi_mask_path``,
        ``bone_mask_path``, ``hovernet_json_path``, ``wsi_path``.
    """
    _apply_config_defaults(cfg)

    xml_root = Path(cfg["xml_root"])
    masks_root = Path(cfg["masks_root"])
    wsi_root = Path(cfg["wsi_root"])

    bone_subdir = Path(*cfg["bone_mask_subdir"])
    roi_subdir = Path(*cfg["roi_mask_subdir"])
    hov_subdir = Path(*cfg["hovernet_subdir"])

    slides = []
    xml_files = sorted(xml_root.glob("*.xml"))
    log.info("Found %d XML files in %s", len(xml_files), xml_root)

    # Exclusion list: drop the listed slides before any per-slide work.
    exclusion = slide_exclusion.from_config(cfg)
    kept_ids, excluded = slide_exclusion.split_ids(
        exclusion, [p.stem for p in xml_files],
        "step 4 discover_slides (annotation XMLs)", require="all",
    )
    kept = set(kept_ids)
    cfg["_exclusion_summary"] = {
        "slides_in": len(xml_files),
        "excluded": excluded,
        "slides_after_exclusion": len(kept),
    }
    xml_files = [p for p in xml_files if p.stem in kept]

    for xml_path in xml_files:
        sid = xml_path.stem

        roi_mask_path  = masks_root / roi_subdir  / f"{sid}{cfg['roi_mask_suffix']}"
        bone_mask_path = masks_root / bone_subdir / f"{sid}{cfg['bone_mask_suffix']}"
        # HoVerNet JSON: try flat layout first, then nested {SLIDE_ID}/json/
        hov_path       = masks_root / hov_subdir  / f"{sid}{cfg['hovernet_suffix']}"
        if not hov_path.exists():
            hov_path   = masks_root / hov_subdir  / sid / "json" / f"{sid}{cfg['hovernet_suffix']}"
        # WSI lives in a per-slide subdirectory: wsi_root/slide_id/slide_id.mrxs
        wsi_path       = wsi_root / sid / f"{sid}{cfg['wsi_suffix']}"

        missing = []
        if not roi_mask_path.exists():
            missing.append("roi_mask")
        if not bone_mask_path.exists():
            missing.append("bone_mask")
        if not hov_path.exists():
            missing.append("hovernet_json")
        if not wsi_path.exists():
            missing.append("wsi")

        if missing:
            log.warning("Skipping %s — missing: %s", sid, missing)
            continue

        slides.append({
            "slide_id": sid,
            "xml_path": xml_path,
            "roi_mask_path": roi_mask_path,
            "bone_mask_path": bone_mask_path,
            "hovernet_json_path": hov_path,
            "wsi_path": wsi_path,
        })

    log.info("Total processable slides: %d", len(slides))
    return slides


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------

def ensure_2d(arr: np.ndarray) -> np.ndarray:
    """Squeeze singleton dimensions so that a TIFF page becomes shape (H, W).

    Parameters
    ----------
    arr : np.ndarray
        Array read from a TIFF page, possibly with extra singleton axes.

    Returns
    -------
    np.ndarray
        2-D array of shape (H, W).

    Raises
    ------
    ValueError
        If the result is not 2-D after squeezing.
    """
    arr = np.asarray(arr)
    if arr.ndim > 2:
        arr = arr.squeeze()
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array after squeeze; got shape {arr.shape}")
    return arr


def safe_float(x: Any, default: float = float("nan")) -> float:
    """Convert *x* to float, returning *default* on any error.

    Parameters
    ----------
    x : any
        Value to convert.
    default : float
        Value to return on conversion failure.

    Returns
    -------
    float
    """
    try:
        return float(x)
    except Exception:
        return float(default)


def nonzero_bbox(mask: np.ndarray) -> Tuple[int, int, int, int]:
    """Return the inclusive bounding box of non-zero pixels in *mask*.

    Parameters
    ----------
    mask : np.ndarray
        2-D integer or boolean array.

    Returns
    -------
    (xmin, xmax, ymin, ymax) : tuple of int
        Inclusive column and row indices of the nonzero region.

    Raises
    ------
    ValueError
        If *mask* contains no nonzero pixels.
    """
    mask = ensure_2d(mask)
    row_has = np.any(mask != 0, axis=1)
    col_has = np.any(mask != 0, axis=0)
    if not row_has.any() or not col_has.any():
        raise ValueError("Mask has no nonzero pixels — cannot compute bounding box.")
    ymin, ymax = int(np.where(row_has)[0][0]), int(np.where(row_has)[0][-1])
    xmin, xmax = int(np.where(col_has)[0][0]), int(np.where(col_has)[0][-1])
    return xmin, xmax, ymin, ymax


# ---------------------------------------------------------------------------
# WSI / pyramid page utilities
# ---------------------------------------------------------------------------

def read_wsi_mpp(wsi_path: Path, fallback: float = 0.2426) -> float:
    """Read the microns-per-pixel (mpp) of a whole-slide image using OpenSlide.

    This is needed to convert pyramid page widths into real-world spacing.
    If OpenSlide is not installed or the WSI lacks mpp metadata, *fallback*
    is returned instead (default 0.2426 µm/px is typical for 40× MRXS files).

    Parameters
    ----------
    wsi_path : Path
        Path to the WSI file (e.g. .mrxs, .svs, .ndpi).
    fallback : float
        µm/px to use when OpenSlide is unavailable or metadata is missing.

    Returns
    -------
    float
        Mean of x and y mpp values, or *fallback*.
    """
    try:
        import openslide  # type: ignore
        s = openslide.OpenSlide(str(wsi_path))
        mppx = float(s.properties.get("openslide.mpp-x", fallback))
        mppy = float(s.properties.get("openslide.mpp-y", fallback))
        s.close()
        return float((mppx + mppy) / 2.0)
    except Exception:
        log.debug("OpenSlide unavailable or mpp missing for %s; using fallback %.4f", wsi_path, fallback)
        return float(fallback)


def roi_page_mpp_from_wsi(
    roi_tif: tiff.TiffFile,
    page_idx: int,
    wsi_mpp: float,
) -> float:
    """Compute the effective µm/px for pyramid page *page_idx* of the ROI mask.

    The ROI mask pyramid stores the full-slide at successively coarser
    resolutions.  Page 0 corresponds to the WSI level-0 pixel grid, so:

        mpp_k = wsi_mpp × (W₀ / Wₖ)

    where W₀ is the page-0 width and Wₖ is the width at page k.

    Parameters
    ----------
    roi_tif : tifffile.TiffFile
        Open TiffFile object for the ROI mask.
    page_idx : int
        Index of the pyramid page to evaluate.
    wsi_mpp : float
        Level-0 mpp from the WSI (µm/px).

    Returns
    -------
    float
        Effective µm/px for the selected page.
    """
    w0 = float(roi_tif.pages[0].imagewidth)
    wk = float(roi_tif.pages[page_idx].imagewidth)
    return float(wsi_mpp * (w0 / wk))


def find_bone_page_matching_shape(
    bone_tif_path: Path,
    target_shape: Tuple[int, int],
    max_pages: int = 16,
) -> Optional[int]:
    """Find the first bone-mask pyramid page whose shape equals *target_shape*.

    Uses TIFF metadata only (no pixel decoding) so it is fast even for large
    files.

    Parameters
    ----------
    bone_tif_path : Path
        Path to the bone segmentation pyramid TIFF.
    target_shape : (H, W) tuple of int
        The height and width to match.
    max_pages : int
        Maximum number of pages to inspect.

    Returns
    -------
    int or None
        Page index of the first match, or None if no page matches.
    """
    Ht, Wt = int(target_shape[0]), int(target_shape[1])
    with tiff.TiffFile(bone_tif_path) as bone_tif:
        for k, page in enumerate(bone_tif.pages[:max_pages]):
            if (int(page.imagelength), int(page.imagewidth)) == (Ht, Wt):
                return int(k)
    return None


# ---------------------------------------------------------------------------
# ASAP XML parsing
# ---------------------------------------------------------------------------

def parse_asap_roi_and_dots(
    xml_path: Path,
    roi_group_name: str = "roi",
    dot_groups: Tuple[str, ...] = ("Osteocytes", "Osteoblasts"),
) -> Tuple[ROI, np.ndarray, np.ndarray, np.ndarray]:
    """Parse an ASAP XML annotation file and extract the ROI rectangle and GT dots.

    The ROI is identified by a ``<Annotation Type="Rectangle">`` element
    whose ``PartOfGroup`` matches *roi_group_name* (case-insensitive).
    GT dots are ``<Annotation Type="Dot">`` elements in any of the groups
    listed in *dot_groups*.

    All coordinates are in the full-slide WSI coordinate system.

    Parameters
    ----------
    xml_path : Path
        Path to the ASAP annotation XML.
    roi_group_name : str
        Group name for the ROI rectangle (case-insensitive).  Default "roi".
    dot_groups : tuple of str
        Annotation group names treated as GT cell dots.
        Default ("Osteocytes", "Osteoblasts").

    Returns
    -------
    roi : ROI
        Bounding rectangle of the region of interest (WSI coords).
    x_wsi : np.ndarray, shape (N,)
        X coordinates of GT dots (WSI pixels).
    y_wsi : np.ndarray, shape (N,)
        Y coordinates of GT dots (WSI pixels).
    classes : np.ndarray of str, shape (N,)
        Group name of each dot (e.g. "Osteocytes", "Osteoblasts").

    Raises
    ------
    ValueError
        If no ROI rectangle or no GT dots are found.
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()

    # --- ROI rectangle ---
    roi_ann = None
    for ann in root.findall(".//Annotation"):
        if ann.get("Type") != "Rectangle":
            continue
        group = (ann.get("PartOfGroup", "") or "").lower()
        if group == roi_group_name.lower():
            roi_ann = ann
            break
    if roi_ann is None:
        raise ValueError(
            f"[{xml_path.stem}] No Rectangle annotation with "
            f"PartOfGroup='{roi_group_name}' found."
        )

    coords_el = roi_ann.find("Coordinates")
    if coords_el is None:
        raise ValueError(f"[{xml_path.stem}] ROI rectangle has no <Coordinates> element.")
    xs = [float(c.get("X", 0)) for c in coords_el.findall("Coordinate")]
    ys = [float(c.get("Y", 0)) for c in coords_el.findall("Coordinate")]
    roi = ROI(x0=min(xs), x1=max(xs), y0=min(ys), y1=max(ys))
    if roi.w <= 0 or roi.h <= 0:
        raise ValueError(
            f"[{xml_path.stem}] Degenerate ROI rectangle: "
            f"w={roi.w:.1f}, h={roi.h:.1f}"
        )

    # --- GT dot annotations ---
    x_list: List[float] = []
    y_list: List[float] = []
    cls_list: List[str] = []
    for ann in root.findall(".//Annotation"):
        if ann.get("Type") != "Dot":
            continue
        group = ann.get("PartOfGroup", "")
        if group not in dot_groups:
            continue
        coords_dot = ann.find("Coordinates")
        if coords_dot is None:
            continue
        c = coords_dot.find("Coordinate")
        if c is None:
            continue
        x_list.append(float(c.get("X", 0)))
        y_list.append(float(c.get("Y", 0)))
        cls_list.append(str(group))

    if not x_list:
        raise ValueError(
            f"[{xml_path.stem}] No Dot annotations found in groups {dot_groups}."
        )

    return (
        roi,
        np.asarray(x_list, dtype=float),
        np.asarray(y_list, dtype=float),
        np.asarray(cls_list, dtype=str),
    )


# ---------------------------------------------------------------------------
# Coordinate mapping  — Mapping B
# ---------------------------------------------------------------------------

def map_wsi_points_to_mask_pixels_mappingB(
    x_wsi: np.ndarray,
    y_wsi: np.ndarray,
    roi: ROI,
    roi_nonzero_bbox: Tuple[int, int, int, int],
    mask_shape: Tuple[int, int],
) -> Tuple[np.ndarray, np.ndarray]:
    """Map WSI-coordinate points onto the working mask grid using Mapping B.

    Mapping B defines an affine scaling from the ROI rectangle (WSI coords)
    to the nonzero bounding box of the ROI mask page (mask pixels):

        x_pix = xmin + (x_wsi - roi.x0) * (bbox_width / roi.w)
        y_pix = ymin + (y_wsi - roi.y0) * (bbox_height / roi.h)

    This was validated by hypothesis sweep and visual overlay checks, and is
    the authoritative mapping for both GT dots and HoVerNet centroids.

    Parameters
    ----------
    x_wsi, y_wsi : np.ndarray, shape (N,)
        Point coordinates in the full-slide WSI pixel system.
    roi : ROI
        The ROI rectangle in WSI coordinates (source box for the mapping).
    roi_nonzero_bbox : (xmin, xmax, ymin, ymax) of int
        Nonzero bounding box of the ROI mask at the selected pyramid page
        (target box for the mapping), as returned by :func:`nonzero_bbox`.
    mask_shape : (H, W) tuple of int
        Full shape of the mask page, used to clip coordinates in-bounds.

    Returns
    -------
    x_i, y_i : np.ndarray of int, shape (N,)
        Pixel column and row indices on the mask grid (clipped to valid range).
    """
    xmin, xmax, ymin, ymax = roi_nonzero_bbox
    H, W = int(mask_shape[0]), int(mask_shape[1])

    sx = float(xmax - xmin) / max(roi.w, 1e-9)
    sy = float(ymax - ymin) / max(roi.h, 1e-9)

    x_pix = xmin + (x_wsi - roi.x0) * sx
    y_pix = ymin + (y_wsi - roi.y0) * sy

    x_i = np.clip(np.rint(x_pix).astype(int), 0, W - 1)
    y_i = np.clip(np.rint(y_pix).astype(int), 0, H - 1)
    return x_i, y_i


# ---------------------------------------------------------------------------
# HoVerNet JSON loading
# ---------------------------------------------------------------------------

def load_hovernet_centroids_wsi(json_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Load nucleus centroid coordinates from a HoVerNet output JSON file.

    Supports two layouts observed in HoVerNet output:
      1. ``{"0": {"x": float, "y": float, ...}, ...}``  (a group-internal flat JSON format)
      2. ``{"mag": 20, "nuc": {"1": {"centroid": [x, y], ...}, ...}}``
         (original public HoVerNet format from ``run_infer.py``)

    The returned coordinates are in **WSI level-0 pixel units**, matching
    the coordinate system used by ROI rectangles and dot annotations in
    the ASAP XML.

    Centroid format note (CRITICAL — corrected 2026-04-09):
        The original public HoVerNet writes centroids as ``[x, y]``
        (column-row ordering, with the x coordinate first). An earlier
        attempted fix on 2026-04-08-b incorrectly swapped them to
        ``[y, x]``, which produced the symptom that all predictions
        appeared rotated/transposed and missed every ROI in the
        2026-04-09 step 5 production run (n_pred=0 for all 32 slides).

        The 2026-04-09 diagnostic
        (``paper/cluster_jobs/step5/diagnose_coordinates.sh BONE_0199``) confirmed
        the correct interpretation:
            ROI bbox       x: 41660-74734    y: 97949-131659
            centroid c[0]  range 42957-71903 → matches ROI x ✓
            centroid c[1]  range 99563-129350 → matches ROI y ✓
        So ``c[0]`` is the x coordinate, ``c[1]`` is the y coordinate.
        No scale correction is needed — coordinates are already in WSI
        level-0 pixel space (run_infer.py upscales internally before
        writing the JSON).

    Parameters
    ----------
    json_path : Path
        Path to the HoVerNet JSON file.

    Returns
    -------
    x_wsi, y_wsi : np.ndarray of float, shape (N,)
        Centroid X and Y coordinates in WSI level-0 pixel units.

    Raises
    ------
    ValueError
        If the file is not a dict or contains no valid centroids.
    """
    data = json.loads(json_path.read_text())
    if not isinstance(data, dict):
        raise ValueError(
            f"{json_path.name}: expected top-level dict, got {type(data).__name__}"
        )

    # Original HoVerNet format wraps nuclei in a "nuc" key:
    #   {"mag": 20, "nuc": {"1": {"centroid": [x, y], ...}, ...}}
    # Flat format (group-internal) has nuclei at the top level:
    #   {"0": {"x": float, "y": float, ...}, ...}
    if "nuc" in data and isinstance(data["nuc"], dict):
        nuclei = data["nuc"]
        is_original = True
    else:
        nuclei = data
        is_original = False

    xs: List[float] = []
    ys: List[float] = []
    for _inst_id, inst in nuclei.items():
        if not isinstance(inst, dict):
            continue
        # Flat format: scalar x, y keys (unambiguous)
        if "x" in inst and "y" in inst:
            try:
                xs.append(float(inst["x"]))
                ys.append(float(inst["y"]))
            except (TypeError, ValueError):
                continue
        else:
            # Original format: centroid is [x, y] (col-row ordering).
            # See the docstring "Centroid format note" for the diagnostic
            # that confirmed this on 2026-04-09.
            c = inst.get("centroid") or inst.get("center") or inst.get("centre")
            if isinstance(c, (list, tuple)) and len(c) >= 2:
                try:
                    xs.append(float(c[0]))
                    ys.append(float(c[1]))
                except (TypeError, ValueError):
                    continue

    if not xs:
        raise ValueError(f"{json_path.name}: extracted 0 valid centroids.")

    fmt = "original (nuc wrapper, centroid=[x,y])" if is_original else "flat (x/y keys)"
    log.info(f"Loaded {len(xs)} centroids from {json_path.name} [{fmt}]")

    return np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)


# ---------------------------------------------------------------------------
# Detection matching
# ---------------------------------------------------------------------------

def greedy_match_counts(
    gt_xy_um: np.ndarray,
    pred_xy_um: np.ndarray,
    thresh_um: float,
) -> Tuple[int, int, int]:
    """Greedy 1:1 nearest-neighbour matching between GT and predicted centroids.

    Each predicted nucleus is allowed to match at most one GT nucleus, and vice
    versa.  Pairs are accepted in order of increasing distance, up to
    *thresh_um*.  Any unmatched GT is a false negative (FN); any unmatched
    prediction is a false positive (FP).

    Parameters
    ----------
    gt_xy_um : np.ndarray, shape (G, 2)
        GT centroid coordinates in µm.  Rows are (x, y).
    pred_xy_um : np.ndarray, shape (P, 2)
        Predicted centroid coordinates in µm.
    thresh_um : float
        Maximum distance in µm to consider a pair a match (default 10 µm).

    Returns
    -------
    tp, fp, fn : int
        True positives, false positives, false negatives.
    """
    if gt_xy_um.shape[0] == 0:
        return 0, int(pred_xy_um.shape[0]), 0
    if pred_xy_um.shape[0] == 0:
        return 0, 0, int(gt_xy_um.shape[0])

    tree = cKDTree(pred_xy_um)
    dists, idxs = tree.query(gt_xy_um, k=1, workers=-1)

    # Collect candidate pairs within threshold, sorted by distance
    pairs = [
        (int(gi), int(idxs[gi]), float(dists[gi]))
        for gi in range(len(dists))
        if dists[gi] <= thresh_um
    ]
    pairs.sort(key=lambda t: t[2])

    used_pred: set = set()
    tp = 0
    for _gi, pj, _d in pairs:
        if pj in used_pred:
            continue
        used_pred.add(pj)
        tp += 1

    fn = int(gt_xy_um.shape[0]) - tp
    fp = int(pred_xy_um.shape[0]) - tp
    return tp, fp, fn


def compute_prf(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
    """Compute precision, recall, and F1 score from counts.

    Parameters
    ----------
    tp, fp, fn : int
        True positives, false positives, false negatives.

    Returns
    -------
    precision, recall, f1 : float
        Values in [0, 1].  Returns 0.0 when the denominator is zero.
    """
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return float(precision), float(recall), float(f1)


# ---------------------------------------------------------------------------
# Distance maps
# ---------------------------------------------------------------------------

def get_distance_maps_for_slide(
    *,
    roi_mask_path: Path,
    bone_mask_path: Path,
    wsi_path: Path,
    target_mpp: float = 4.0,
    max_pages_to_scan: int = 16,
    max_dist_um_for_crop: float = 110.0,
    bone_label: int = 2,
    wsi_mpp_fallback: float = 0.2426,
    force_roi_page: Optional[int] = None,
) -> Dict[str, Any]:
    """Select a working pyramid page and compute bone core and surface distance maps.

    **Page selection** — scans up to *max_pages_to_scan* pages of the ROI mask
    pyramid, computes the effective µm/px for each, and selects the page whose
    mpp is closest to *target_mpp* and that also has a shape-matching bone page.
    Choosing a page near 4 µm/px is essential: a coarser page (e.g. 128 µm/px)
    makes 20 µm and 40 µm thresholds indistinguishable.

    **Core distance map** — Euclidean distance transform of the complement of
    bone-core pixels (label == *bone_label*), restricted to the ROI footprint.
    Pixels inside bone have distance 0.  Used for QC1, QC2, and GT coverage.

    **Surface distance map** — Euclidean distance transform of the complement
    of the 1-pixel outer ring of the bone core.  Used only for band restriction
    (20 µm / 40 µm).  Separating this from the core distance ensures that
    nuclei deep inside thick trabeculae are correctly handled: they have
    core distance 0 (pass QC) but possibly large surface distance (may be
    outside the peri-surface band).

    **Crop** — EDT is computed on a crop around the ROI bbox plus a margin of
    ``ceil(max_dist_um_for_crop / mpp_k)`` pixels.  This is much faster than
    running EDT on the full (potentially >18 000 × 17 000 pixel) page.

    Parameters
    ----------
    roi_mask_path : Path
        Pyramid TIFF of the ROI footprint mask (nonzero = inside ROI).
    bone_mask_path : Path
        Pyramid TIFF of the bone segmentation label mask.
    wsi_path : Path
        WSI file for reading mpp via OpenSlide.
    target_mpp : float
        Target working resolution in µm/px.  Default 4.0.
    max_pages_to_scan : int
        Maximum number of pyramid pages to inspect.
    max_dist_um_for_crop : float
        Crop margin in µm; must be ≥ the largest band threshold (100 µm for QC1).
    bone_label : int
        Label value for bone in the bone mask.  Default 2.
    wsi_mpp_fallback : float
        mpp to use when OpenSlide is unavailable.
    force_roi_page : int or None
        If set, skip page-selection and use this page index directly.

    Returns
    -------
    dict with keys:
        ``roi_page_index``, ``bone_page_index``, ``mpp_k``
        ``roi_mask_page`` (bool H×W full page)
        ``bone_core_in_roi_page`` (bool H×W full page)
        ``nz_bbox`` (xmin, xmax, ymin, ymax)
        ``crop_origin`` (x0, y0)
        ``crop_box`` (x0, x1, y0, y1)
        ``dist_core_um_crop`` (float32, cropped)
        ``dist_surf_um_crop`` (float32, cropped)

    Raises
    ------
    RuntimeError
        If no suitable ROI/bone page pair is found, or if the ROI has no bone.
    """
    wsi_mpp = read_wsi_mpp(wsi_path, fallback=wsi_mpp_fallback)

    with tiff.TiffFile(roi_mask_path) as roi_tif:
        n_pages = min(len(roi_tif.pages), max_pages_to_scan)

        if force_roi_page is not None:
            # Use the forced page; validate it has a matching bone page.
            if force_roi_page >= n_pages:
                raise ValueError(
                    f"force_roi_page={force_roi_page} but ROI TIFF has only {n_pages} pages."
                )
            roi_k = int(force_roi_page)
            mpp_k = roi_page_mpp_from_wsi(roi_tif, roi_k, wsi_mpp)
            shape_k = (
                int(roi_tif.pages[roi_k].imagelength),
                int(roi_tif.pages[roi_k].imagewidth),
            )
            bone_k = find_bone_page_matching_shape(bone_mask_path, shape_k, max_pages_to_scan)
            if bone_k is None:
                raise RuntimeError(
                    f"Forced ROI page {roi_k} (shape {shape_k}) has no shape-matching bone page."
                )
            roi_img = ensure_2d(roi_tif.pages[roi_k].asarray())
        else:
            # Score each page by |mpp - target_mpp|, require matching bone page.
            candidates = []
            for k in range(n_pages):
                mpp = roi_page_mpp_from_wsi(roi_tif, k, wsi_mpp)
                shape_k = (
                    int(roi_tif.pages[k].imagelength),
                    int(roi_tif.pages[k].imagewidth),
                )
                bk = find_bone_page_matching_shape(bone_mask_path, shape_k, max_pages_to_scan)
                if bk is None:
                    continue
                candidates.append((abs(mpp - target_mpp), k, bk, mpp, shape_k))

            if not candidates:
                raise RuntimeError(
                    "No ROI pyramid page had a shape-matching bone page — "
                    "check that ROI and bone TIFFs are from the same pipeline run."
                )

            candidates.sort(key=lambda t: t[0])
            _, roi_k, bone_k, mpp_k, _ = candidates[0]
            roi_img = ensure_2d(roi_tif.pages[roi_k].asarray())

    # Load the matching bone page
    with tiff.TiffFile(bone_mask_path) as bone_tif:
        bone_img = ensure_2d(bone_tif.pages[int(bone_k)].asarray())

    # Boolean masks
    roi_mask = roi_img != 0
    bone_core = bone_img == bone_label

    # Restrict bone to ROI footprint — bone outside the ROI is irrelevant
    bone_core_in_roi = bone_core & roi_mask
    if not bone_core_in_roi.any():
        raise RuntimeError(
            "No bone pixels (label {bone_label}) found inside the ROI at the "
            "selected pyramid page.  Check bone_label in config or page selection."
        )

    # ROI bounding box + crop window with margin
    xmin, xmax, ymin, ymax = nonzero_bbox(roi_mask.astype(np.uint8))
    margin_px = int(math.ceil(max_dist_um_for_crop / max(float(mpp_k), 1e-9)))

    x0 = max(0, xmin - margin_px)
    x1 = min(roi_mask.shape[1] - 1, xmax + margin_px)
    y0 = max(0, ymin - margin_px)
    y1 = min(roi_mask.shape[0] - 1, ymax + margin_px)

    roi_crop = roi_mask[y0:y1 + 1, x0:x1 + 1]
    bone_crop = bone_core_in_roi[y0:y1 + 1, x0:x1 + 1]

    # ---- Core distance map: distance to nearest bone-core pixel ----
    # All bone-core pixels have distance 0; pixels outside bone have distance > 0.
    # Used for QC1 (fraction within 100 µm) and GT coverage summaries.
    dist_core_um_crop = (
        distance_transform_edt(~bone_crop).astype(np.float32) * float(mpp_k)
    )

    # ---- Surface distance map: distance to nearest bone-surface pixel ----
    # Surface = 1-pixel outer ring of bone core (bone & ~eroded_bone).
    # If bone is tiny at this resolution and erosion removes it entirely,
    # fall back to treating all bone as surface (conservative, not wrong).
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        eroded = binary_erosion(bone_crop, structure=np.ones((3, 3), dtype=bool), iterations=1)
    surface = bone_crop & (~eroded)
    if not surface.any():
        surface = bone_crop.copy()  # fallback: all bone pixels are "surface"
    dist_surf_um_crop = (
        distance_transform_edt(~surface).astype(np.float32) * float(mpp_k)
    )

    return {
        "roi_page_index": int(roi_k),
        "bone_page_index": int(bone_k),
        "mpp_k": float(mpp_k),
        "roi_mask_page": roi_mask,
        "bone_core_in_roi_page": bone_core_in_roi,
        "nz_bbox": (xmin, xmax, ymin, ymax),
        "crop_origin": (x0, y0),
        "crop_box": (x0, x1, y0, y1),
        "dist_core_um_crop": dist_core_um_crop,
        "dist_surf_um_crop": dist_surf_um_crop,
    }


# ---------------------------------------------------------------------------
# Per-slide processing
# ---------------------------------------------------------------------------

# Percentile list for per-slide GT core-distance reporting
_PERCENTILES = [0, 50, 90, 95, 99, 100]

# Core-distance coverage thresholds to report
_COVERAGE_BANDS_UM = [10, 20, 30, 40, 50, 60, 80, 100]


def process_one_slide(
    xml_path: Path,
    roi_mask_path: Path,
    bone_mask_path: Path,
    hovernet_json_path: Path,
    wsi_path: Path,
    cfg: Dict[str, Any],
) -> Dict[str, Any]:
    """Process one slide end-to-end and return a metrics row.

    Steps:
      1. Parse ROI rectangle and GT dot coordinates from ASAP XML.
      2. Select working pyramid page; compute core and surface distance maps.
      3. Map GT and HoVerNet coordinates onto the working grid (Mapping B).
      4. Compute QC1 (fraction of GT within 100 µm of bone core) and
         QC2 (fraction of GT landing on bone label).
      5. For each surface band, restrict GT and predictions then compute
         TP/FP/FN and precision/recall/F1 via greedy matching.

    Parameters
    ----------
    xml_path : Path
        ASAP XML annotation file for this slide.
    roi_mask_path : Path
        Pyramid TIFF of the ROI mask.
    bone_mask_path : Path
        Pyramid TIFF of the bone segmentation mask.
    hovernet_json_path : Path
        HoVerNet nucleus detection JSON.
    wsi_path : Path
        WSI file for reading mpp.
    cfg : dict
        Configuration dictionary from :func:`load_config`.

    Returns
    -------
    dict
        One row of the evaluation CSV.  Keys include slide_id,
        ROI coordinates, working grid info, QC metrics, GT coverage
        percentiles, and per-band detection metrics.
    """
    t0 = time.time()
    slide_id = xml_path.stem
    slide_key = slide_id

    dot_groups = tuple(cfg.get("dot_groups", ["Osteocytes", "Osteoblasts"]))
    roi_group_name = str(cfg.get("roi_group_name", "roi"))
    bone_label = int(cfg.get("bone_label", 2))
    qc1_min_frac = float(cfg.get("qc1_min_fraction", 0.80))
    qc2_min_frac = float(cfg.get("qc2_min_fraction", 0.20))
    bands_um = [float(b) for b in cfg.get("bands_um", [20.0, 40.0])]
    match_radius_um = float(cfg.get("match_radius_um", 10.0))
    target_mpp = float(cfg.get("target_mpp", 4.0))
    max_pages = int(cfg.get("max_pages_to_scan", 16))
    max_crop_um = float(cfg.get("max_dist_um_for_crop", 110.0))
    mpp_fallback = float(cfg.get("wsi_mpp_fallback", 0.2426))

    # 1) Parse ROI rectangle and GT dots (WSI coordinates)
    roi, x_gt_wsi, y_gt_wsi, gt_cls = parse_asap_roi_and_dots(
        xml_path,
        roi_group_name=roi_group_name,
        dot_groups=dot_groups,
    )

    # 2) Compute distance maps on a working-resolution crop
    maps = get_distance_maps_for_slide(
        roi_mask_path=roi_mask_path,
        bone_mask_path=bone_mask_path,
        wsi_path=wsi_path,
        target_mpp=target_mpp,
        max_pages_to_scan=max_pages,
        max_dist_um_for_crop=max_crop_um,
        bone_label=bone_label,
        wsi_mpp_fallback=mpp_fallback,
    )

    roi_k = int(maps["roi_page_index"])
    bone_k = int(maps["bone_page_index"])
    mpp_k = float(maps["mpp_k"])

    roi_mask_full = maps["roi_mask_page"]           # bool, full pyramid page
    bone_core_in_roi_full = maps["bone_core_in_roi_page"]  # bool, full page

    nz_bbox = maps["nz_bbox"]                       # xmin, xmax, ymin, ymax
    crop_x0, crop_y0 = maps["crop_origin"]
    crop_box = maps["crop_box"]                     # x0, x1, y0, y1

    dist_core_um_crop = maps["dist_core_um_crop"]   # core distance, cropped
    dist_surf_um_crop = maps["dist_surf_um_crop"]   # surface distance, cropped

    # 3a) Map GT WSI coords → full-page grid pixels (Mapping B)
    x_gt_i, y_gt_i = map_wsi_points_to_mask_pixels_mappingB(
        x_gt_wsi, y_gt_wsi, roi, nz_bbox, roi_mask_full.shape
    )

    # Convert to crop-local indices
    xg_c = x_gt_i - int(crop_x0)
    yg_c = y_gt_i - int(crop_y0)

    # Discard GT points that fall outside the crop window
    # (this should not happen with an adequate margin, but is a safety guard)
    ok_gt = (
        (xg_c >= 0) & (xg_c < dist_core_um_crop.shape[1]) &
        (yg_c >= 0) & (yg_c < dist_core_um_crop.shape[0])
    )
    if not np.all(ok_gt):
        n_dropped = int((~ok_gt).sum())
        log.warning(
            "%s: %d GT point(s) fell outside the crop window — "
            "consider increasing max_dist_um_for_crop.",
            slide_key, n_dropped,
        )
        x_gt_i, y_gt_i = x_gt_i[ok_gt], y_gt_i[ok_gt]
        x_gt_wsi, y_gt_wsi = x_gt_wsi[ok_gt], y_gt_wsi[ok_gt]
        gt_cls = gt_cls[ok_gt]
        xg_c, yg_c = xg_c[ok_gt], yg_c[ok_gt]

    # 4) GT distances and QC metrics
    gt_core_dist_um = dist_core_um_crop[yg_c, xg_c]  # QC uses core distance
    gt_surf_dist_um = dist_surf_um_crop[yg_c, xg_c]  # bands use surface distance

    # QC2: fraction of GT dots landing directly on a bone-core pixel
    gt_on_bone = bone_core_in_roi_full[y_gt_i, x_gt_i]
    frac_on_bone = float(gt_on_bone.mean())
    qc2_flag = bool(frac_on_bone < qc2_min_frac)

    # QC1: fraction of GT dots within 100 µm of bone core
    frac_within_100 = float((gt_core_dist_um <= 100.0).mean())
    qc1_exclude = bool(frac_within_100 < qc1_min_frac)

    # 3b) Map HoVerNet WSI coords → working grid
    x_pred_wsi, y_pred_wsi = load_hovernet_centroids_wsi(hovernet_json_path)
    x_pr_i, y_pr_i = map_wsi_points_to_mask_pixels_mappingB(
        x_pred_wsi, y_pred_wsi, roi, nz_bbox, roi_mask_full.shape
    )

    # Crop-local indices for predictions; discard out-of-crop points
    xp_c = x_pr_i - int(crop_x0)
    yp_c = y_pr_i - int(crop_y0)
    ok_pr = (
        (xp_c >= 0) & (xp_c < dist_core_um_crop.shape[1]) &
        (yp_c >= 0) & (yp_c < dist_core_um_crop.shape[0])
    )
    x_pr_i, y_pr_i = x_pr_i[ok_pr], y_pr_i[ok_pr]
    xp_c, yp_c = xp_c[ok_pr], yp_c[ok_pr]
    pr_surf_dist_um = dist_surf_um_crop[yp_c, xp_c]

    # 5) Band-level detection metrics (surface-distance restriction + greedy matching)
    # µm coordinates on the working grid for matching
    gt_xy_um = (
        np.column_stack([x_gt_i, y_gt_i]).astype(np.float32) * float(mpp_k)
    )
    pr_xy_um_all = (
        np.column_stack([x_pr_i, y_pr_i]).astype(np.float32) * float(mpp_k)
    )

    band_metrics: Dict[str, Any] = {}
    for band_um in bands_um:
        band_um_f = float(band_um)
        gt_in_band = gt_surf_dist_um <= band_um_f
        pr_in_band = pr_surf_dist_um <= band_um_f

        tp, fp, fn = greedy_match_counts(
            gt_xy_um[gt_in_band], pr_xy_um_all[pr_in_band], match_radius_um
        )
        precision, recall, f1 = compute_prf(tp, fp, fn)

        key = f"band{int(band_um_f)}"
        band_metrics.update({
            f"{key}_n_gt": int(gt_in_band.sum()),
            f"{key}_n_pred": int(pr_in_band.sum()),
            f"{key}_tp": int(tp),
            f"{key}_fp": int(fp),
            f"{key}_fn": int(fn),
            f"{key}_precision": float(precision),
            f"{key}_recall": float(recall),
            f"{key}_f1": float(f1),
        })

    # 6) Assemble the output row
    xmin, xmax, ymin, ymax = nz_bbox
    row: Dict[str, Any] = {
        "slide_id": slide_id,
        "slide_key": slide_key,

        # File paths (for provenance)
        "xml_path": str(xml_path),
        "roi_mask_path": str(roi_mask_path),
        "bone_mask_path": str(bone_mask_path),
        "hovernet_json_path": str(hovernet_json_path),
        "wsi_path": str(wsi_path),

        # ROI rectangle (WSI coordinates)
        "roi_x0_wsi": float(roi.x0),
        "roi_x1_wsi": float(roi.x1),
        "roi_y0_wsi": float(roi.y0),
        "roi_y1_wsi": float(roi.y1),

        # Working grid
        "roi_page_index": int(roi_k),
        "bone_page_index": int(bone_k),
        "mask_h": int(roi_mask_full.shape[0]),
        "mask_w": int(roi_mask_full.shape[1]),
        "mask_spacing_um_per_px": float(mpp_k),

        # ROI bbox and crop window (mask-pixel coordinates)
        "roi_nonzero_bbox_xmin": int(xmin),
        "roi_nonzero_bbox_xmax": int(xmax),
        "roi_nonzero_bbox_ymin": int(ymin),
        "roi_nonzero_bbox_ymax": int(ymax),
        "crop_x0": int(crop_box[0]),
        "crop_x1": int(crop_box[1]),
        "crop_y0": int(crop_box[2]),
        "crop_y1": int(crop_box[3]),

        # Counts
        "n_gt_total": int(len(x_gt_wsi)),
        "n_pred_total": int(len(x_pred_wsi)),
        "n_pred_used_in_crop": int(len(x_pr_i)),

        # QC metrics
        "qc1_threshold_min_frac": float(qc1_min_frac),
        "qc1_frac_gt_within_100um_core": float(frac_within_100),
        "qc1_exclude": bool(qc1_exclude),
        "qc2_threshold_min_frac": float(qc2_min_frac),
        "qc2_frac_gt_on_bone_label2": float(frac_on_bone),
        "qc2_flag": bool(qc2_flag),

        # Processing time
        "elapsed_s": float(time.time() - t0),
    }

    # GT core-distance percentiles (distribution summary)
    for p in _PERCENTILES:
        row[f"gt_core_dist_p{p}_um"] = float(np.percentile(gt_core_dist_um, p))

    # GT core-distance coverage fractions at standard thresholds
    for b in _COVERAGE_BANDS_UM:
        row[f"gt_core_frac_le_{b}um"] = float((gt_core_dist_um <= float(b)).mean())

    # Per-class core-distance percentiles (e.g. Osteocytes vs Osteoblasts)
    for cls in dot_groups:
        d = gt_core_dist_um[gt_cls == cls]
        if d.size > 0:
            for p in _PERCENTILES:
                row[f"gt_core_dist_{cls}_p{p}_um"] = float(np.percentile(d, p))

    row.update(band_metrics)
    return row


# ---------------------------------------------------------------------------
# CSV output
# ---------------------------------------------------------------------------

def write_csv_rows(csv_path: Path, rows: List[Dict[str, Any]]) -> None:
    """Write a list of dicts to a CSV file.

    Column order is alphabetical for reproducibility.  The parent directory
    is created if it does not exist.

    Parameters
    ----------
    csv_path : Path
        Destination file path.
    rows : list of dict
        Rows to write.  All rows must share the same key space (missing keys
        are written as empty strings by DictWriter).
    """
    if not rows:
        log.warning("No rows to write to %s", csv_path)
        return
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({k for row in rows for k in row.keys()})
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    log.info("Wrote %d rows -> %s", len(rows), csv_path)


# ---------------------------------------------------------------------------
# Dataset summary
# ---------------------------------------------------------------------------

def compute_dataset_summary(
    rows_all: List[Dict[str, Any]],
    bands_um: Optional[List[float]] = None,
) -> Dict[str, Any]:
    """Compute dataset-level summary statistics from all processed slide rows.

    Parameters
    ----------
    rows_all : list of dict
        All rows from :func:`process_one_slide`, including QC-excluded slides.
    bands_um : list of float or None
        Band thresholds to report.  Defaults to [20.0, 40.0].

    Returns
    -------
    dict
        Summary dictionary with keys:
        ``n_slides``, ``n_qc1_excluded``, ``n_qc2_flagged``,
        per-band micro-averaged TP/FP/FN and P/R/F1,
        per-band slide-level P/R/F1 medians (QC1-pass only),
        GT core-distance coverage medians.
    """
    if bands_um is None:
        bands_um = [20.0, 40.0]

    n = len(rows_all)
    if n == 0:
        return {"n_slides": 0}

    qc1_excluded = [r for r in rows_all if bool(r.get("qc1_exclude", False))]
    qc2_flagged = [r for r in rows_all if bool(r.get("qc2_flag", False))]
    rows_qc1_pass = [r for r in rows_all if not bool(r.get("qc1_exclude", False))]

    summary: Dict[str, Any] = {
        "n_slides": n,
        "n_qc1_excluded": len(qc1_excluded),
        "n_qc2_flagged": len(qc2_flagged),
        "n_qc1_pass": len(rows_qc1_pass),
    }

    # GT core-distance coverage (all slides)
    for b in (20, 40, 100):
        vals = np.array(
            [safe_float(r.get(f"gt_core_frac_le_{b}um", np.nan)) for r in rows_all],
            dtype=float,
        )
        vals = vals[np.isfinite(vals)]
        if vals.size:
            summary[f"gt_core_coverage_le_{b}um_median"] = float(np.median(vals))
            summary[f"gt_core_coverage_le_{b}um_p10"] = float(np.percentile(vals, 10))
            summary[f"gt_core_coverage_le_{b}um_p90"] = float(np.percentile(vals, 90))
            summary[f"gt_core_coverage_le_{b}um_min"] = float(np.min(vals))

    # Per-band metrics (QC1-pass only)
    for band_um in bands_um:
        b = int(band_um)
        key = f"band{b}"

        # Micro-averaged (pooled TP / FP / FN across all QC1-pass slides)
        TP = int(sum(int(r.get(f"{key}_tp", 0)) for r in rows_qc1_pass))
        FP = int(sum(int(r.get(f"{key}_fp", 0)) for r in rows_qc1_pass))
        FN = int(sum(int(r.get(f"{key}_fn", 0)) for r in rows_qc1_pass))
        micro_p, micro_r, micro_f1 = compute_prf(TP, FP, FN)

        summary.update({
            f"{key}_micro_tp": TP,
            f"{key}_micro_fp": FP,
            f"{key}_micro_fn": FN,
            f"{key}_micro_precision": micro_p,
            f"{key}_micro_recall": micro_r,
            f"{key}_micro_f1": micro_f1,
        })

        # Slide-level distribution (median, IQR)
        for metric in ("precision", "recall", "f1"):
            vals = np.array(
                [safe_float(r.get(f"{key}_{metric}", np.nan)) for r in rows_qc1_pass],
                dtype=float,
            )
            vals = vals[np.isfinite(vals)]
            if vals.size:
                summary[f"{key}_slide_{metric}_median"] = float(np.median(vals))
                summary[f"{key}_slide_{metric}_p25"] = float(np.percentile(vals, 25))
                summary[f"{key}_slide_{metric}_p75"] = float(np.percentile(vals, 75))

    return summary


def print_dataset_summary(summary: Dict[str, Any], bands_um: Optional[List[float]] = None) -> None:
    """Print a human-readable dataset summary to stdout.

    Parameters
    ----------
    summary : dict
        As returned by :func:`compute_dataset_summary`.
    bands_um : list of float or None
        Band thresholds to report.  Defaults to [20.0, 40.0].
    """
    if bands_um is None:
        bands_um = [20.0, 40.0]

    n = summary.get("n_slides", 0)
    if n == 0:
        print("[RESULT] No slides processed.", flush=True)
        return

    n_ex = summary.get("n_qc1_excluded", 0)
    n_fl = summary.get("n_qc2_flagged", 0)
    n_pass = summary.get("n_qc1_pass", 0)

    qc1_thresh = summary.get("qc1_threshold_min_frac", 0.80)
    qc2_thresh = summary.get("qc2_threshold_min_frac", 0.20)

    print("\n================= DATASET SUMMARY =================", flush=True)
    print(f"Slides processed:  {n}", flush=True)
    print(f"QC1 excluded:      {n_ex}/{n}  ({n_ex/n:.3f})", flush=True)
    print(f"QC2 flagged:       {n_fl}/{n}  ({n_fl/n:.3f})", flush=True)
    print(f"QC1-pass:          {n_pass}", flush=True)

    print("\nGT core-distance coverage (all slides):", flush=True)
    for b in (20, 40, 100):
        med = summary.get(f"gt_core_coverage_le_{b}um_median", float("nan"))
        p10 = summary.get(f"gt_core_coverage_le_{b}um_p10", float("nan"))
        mn = summary.get(f"gt_core_coverage_le_{b}um_min", float("nan"))
        print(
            f"  <= {b:3d} µm: median={med:.3f}, P10={p10:.3f}, min={mn:.3f}",
            flush=True,
        )

    if n_pass == 0:
        print("\nNo QC1-passing slides for HoVerNet metrics.", flush=True)
    else:
        print("\nHoVerNet slide-level metrics (QC1-pass, distribution):", flush=True)
        for band_um in bands_um:
            b = int(band_um)
            key = f"band{b}"
            for metric in ("precision", "recall", "f1"):
                med = summary.get(f"{key}_slide_{metric}_median", float("nan"))
                p25 = summary.get(f"{key}_slide_{metric}_p25", float("nan"))
                p75 = summary.get(f"{key}_slide_{metric}_p75", float("nan"))
                print(
                    f"  Band {b}µm {metric.capitalize():10s}: "
                    f"median={med:.3f}, P25={p25:.3f}, P75={p75:.3f}",
                    flush=True,
                )

        print("\nHoVerNet micro-averaged (pooled TP/FP/FN, QC1-pass):", flush=True)
        for band_um in bands_um:
            b = int(band_um)
            key = f"band{b}"
            TP = summary.get(f"{key}_micro_tp", 0)
            FP = summary.get(f"{key}_micro_fp", 0)
            FN = summary.get(f"{key}_micro_fn", 0)
            mp = summary.get(f"{key}_micro_precision", float("nan"))
            mr = summary.get(f"{key}_micro_recall", float("nan"))
            mf = summary.get(f"{key}_micro_f1", float("nan"))
            print(
                f"  Band {b}µm  TP={TP:,}  FP={FP:,}  FN={FN:,}  "
                f"P={mp:.3f}  R={mr:.3f}  F1={mf:.3f}",
                flush=True,
            )

    print("==================================================\n", flush=True)


# ---------------------------------------------------------------------------
# Slide split generation (required by Step 5)
# ---------------------------------------------------------------------------

def generate_slide_splits(
    rows_qc1_pass: List[Dict[str, Any]],
    donor_id_csv: str | Path,
    output_path: str | Path,
    train_frac: float = 0.70,
    val_frac: float   = 0.15,
    random_seed: int  = 42,
) -> Path:
    """Assign QC1-passing slides to train / val / test splits at donor level.

    Splits are assigned **by donor**, not by slide, to prevent data leakage:
    all slides from the same donor end up in the same split.  The test
    fraction is implicitly ``1 - train_frac - val_frac``.

    A CSV mapping slide_id → donor_id must be supplied.  If a slide is not
    present in that CSV it is silently omitted from the output.

    Parameters
    ----------
    rows_qc1_pass : list of dict
        QC1-passing slide rows from :func:`run_evaluation`.  Each dict must
        contain a ``"slide_id"`` key.
    donor_id_csv : str or Path
        CSV file with at least two columns: ``slide_id`` and ``donor_id``.
    output_path : str or Path
        Destination path for ``qc1_slide_splits.csv``.
    train_frac : float
        Fraction of donors to assign to the training set.  Default: 0.70.
    val_frac : float
        Fraction of donors to assign to the validation set.  Default: 0.15.
        The remainder (``1 - train_frac - val_frac``) goes to test.
    random_seed : int
        Random seed for reproducible donor shuffling.  Default: 42.

    Returns
    -------
    Path
        Path to the written CSV (same as ``output_path``).

    Raises
    ------
    FileNotFoundError
        If ``donor_id_csv`` does not exist.
    ValueError
        If ``donor_id_csv`` lacks the required columns, or if
        ``train_frac + val_frac >= 1.0``.
    """
    donor_id_csv = Path(donor_id_csv)
    output_path  = Path(output_path)

    if not donor_id_csv.exists():
        raise FileNotFoundError(f"donor_id_csv not found: {donor_id_csv}")
    if train_frac + val_frac >= 1.0:
        raise ValueError(
            f"train_frac ({train_frac}) + val_frac ({val_frac}) must be < 1.0 "
            "to leave room for a test split."
        )

    # Load donor mapping
    import csv as _csv
    donor_map: Dict[str, str] = {}
    with open(donor_id_csv, newline="", encoding="utf-8") as fh:
        reader = _csv.DictReader(fh)
        if reader.fieldnames is None or not {"slide_id", "donor_id"}.issubset(set(reader.fieldnames)):
            raise ValueError(
                f"donor_id_csv must contain columns 'slide_id' and 'donor_id'. "
                f"Found: {reader.fieldnames}"
            )
        for row in reader:
            donor_map[row["slide_id"].strip()] = row["donor_id"].strip()

    # Build list of (slide_id, donor_id) for QC1-passing slides
    slide_donor_pairs = []
    for r in rows_qc1_pass:
        sid = str(r.get("slide_id", ""))
        did = donor_map.get(sid)
        if did is None:
            log.warning("slide_id %s not found in donor_id_csv — excluded from splits.", sid)
            continue
        slide_donor_pairs.append((sid, did))

    if not slide_donor_pairs:
        log.warning("No slides could be matched to a donor — qc1_slide_splits.csv not written.")
        return output_path

    # Unique donors in a reproducible shuffled order
    rng = np.random.default_rng(random_seed)
    donors = sorted({did for _, did in slide_donor_pairs})
    rng.shuffle(donors)

    n_donors = len(donors)
    n_train  = max(1, round(train_frac * n_donors))
    n_val    = max(1, round(val_frac   * n_donors))
    # Ensure train + val does not exceed n_donors - 1 (leave at least 1 for test)
    if n_train + n_val >= n_donors:
        n_val = max(0, n_donors - n_train - 1)

    train_donors = set(donors[:n_train])
    val_donors   = set(donors[n_train:n_train + n_val])
    # test = all remaining donors

    def _split(did: str) -> str:
        if did in train_donors:
            return "train"
        if did in val_donors:
            return "val"
        return "test"

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="", encoding="utf-8") as fh:
        writer = _csv.DictWriter(fh, fieldnames=["slide_id", "donor_id", "split"])
        writer.writeheader()
        for sid, did in slide_donor_pairs:
            writer.writerow({"slide_id": sid, "donor_id": did, "split": _split(did)})

    split_counts = {s: 0 for s in ("train", "val", "test")}
    for _, did in slide_donor_pairs:
        split_counts[_split(did)] += 1

    log.info(
        "qc1_slide_splits.csv: %d slides -> train=%d, val=%d, test=%d  (%d donors)",
        len(slide_donor_pairs),
        split_counts["train"], split_counts["val"], split_counts["test"],
        n_donors,
    )
    return output_path


def _write_step4_provenance(cfg: Dict[str, Any], output_dir: Path,
                            rows_all: List[Dict[str, Any]],
                            rows_pass: List[Dict[str, Any]],
                            rows_excluded: List[Dict[str, Any]]) -> None:
    """Write a provenance sidecar beside each step 4 output CSV.

    Records the job, commit, config hash, exclusion list hash and the slide
    counts in and out (see ``pipeline/slide_exclusion.py``).

    Parameters
    ----------
    cfg : dict
        Configuration used for the run (after :func:`discover_slides`).
    output_dir : Path
        Folder holding the outputs.
    rows_all, rows_pass, rows_excluded : list of dict
        Per-slide rows written to the three evaluation CSVs.
    """
    exclusion = slide_exclusion.from_config(cfg)
    info = cfg.get("_exclusion_summary", {})
    outputs = {
        "hovernet_eval_ALL.csv": rows_all,
        "hovernet_eval_FILTERED_QC1pass.csv": rows_pass,
        "hovernet_eval_EXCLUDED_QC1fail.csv": rows_excluded,
    }
    if cfg.get("donor_id_csv"):  # splits are written only in this case
        outputs["qc1_slide_splits.csv"] = rows_pass
    for name, rows in outputs.items():
        path = output_dir / name
        if not path.exists():
            continue
        record = slide_exclusion.provenance_record(
            "pipeline/step4_detection_eval/step4_utils.run_evaluation", exclusion,
            slides_in=info.get("slides_in"),
            slides_out=len({str(r.get("slide_id")) for r in rows}),
            excluded=info.get("excluded", []),
            config_path=cfg.get("_config_path"),
        )
        slide_exclusion.write_provenance(path, record)


# ---------------------------------------------------------------------------
# Top-level evaluation runner
# ---------------------------------------------------------------------------

def run_evaluation(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Run the full pretrained HoVerNet evaluation pipeline.

    Discovers all processable slides in the configured batches, processes
    each one end-to-end, writes three CSV output files (ALL / QC1-pass /
    QC1-excluded), prints a dataset summary, and returns the summary dict.

    Parameters
    ----------
    cfg : dict
        Configuration dictionary from :func:`load_config`.

    Returns
    -------
    dict
        Dataset-level summary as returned by :func:`compute_dataset_summary`.
        Also contains ``"rows_all"``, ``"rows_qc1_pass"``, ``"rows_excluded"``
        keys with the full per-slide row lists.
    """
    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    bands_um = [float(b) for b in cfg.get("bands_um", [20.0, 40.0])]

    # --- Discover slides ---
    slides = discover_slides(cfg)
    if not slides:
        log.warning("No processable slides found — check xml_root and masks_root in config.")
        return {"n_slides": 0, "rows_all": [], "rows_qc1_pass": [], "rows_excluded": []}

    # --- Process each slide ---
    rows_all: List[Dict[str, Any]] = []
    iterator = (
        _tqdm(slides, desc="Evaluating slides", total=len(slides))
        if _tqdm is not None
        else slides
    )

    for slide_info in iterator:
        slide_id = slide_info["slide_id"]
        log.info("Processing %s", slide_id)

        try:
            row = process_one_slide(
                xml_path=slide_info["xml_path"],
                roi_mask_path=slide_info["roi_mask_path"],
                bone_mask_path=slide_info["bone_mask_path"],
                hovernet_json_path=slide_info["hovernet_json_path"],
                wsi_path=slide_info["wsi_path"],
                cfg=cfg,
            )
            rows_all.append(row)
            log.info("Done %s  elapsed=%.1fs", slide_id, row.get("elapsed_s", 0))
        except Exception as exc:
            log.error("FAILED %s: %s", slide_id, exc)

    # --- Split into pass / excluded ---
    rows_pass = [r for r in rows_all if not bool(r.get("qc1_exclude", False))]
    rows_excluded = [r for r in rows_all if bool(r.get("qc1_exclude", False))]

    # --- Write CSVs ---
    write_csv_rows(output_dir / "hovernet_eval_ALL.csv", rows_all)
    write_csv_rows(output_dir / "hovernet_eval_FILTERED_QC1pass.csv", rows_pass)
    write_csv_rows(output_dir / "hovernet_eval_EXCLUDED_QC1fail.csv", rows_excluded)

    # --- Slide splits (required by Step 5) ---
    if cfg.get("donor_id_csv"):
        splits_path = generate_slide_splits(
            rows_qc1_pass   = rows_pass,
            donor_id_csv    = cfg["donor_id_csv"],
            output_path     = output_dir / "qc1_slide_splits.csv",
            train_frac      = cfg.get("split_train_frac", 0.70),
            val_frac        = cfg.get("split_val_frac",   0.15),
            random_seed     = cfg.get("split_random_seed", 42),
        )
        log.info("Slide splits written to %s", splits_path)
    else:
        log.warning(
            "donor_id_csv not set in config — qc1_slide_splits.csv was NOT written. "
            "Add donor_id_csv to config.yaml and re-run, or create the splits manually."
        )

    # --- Provenance sidecars (<output>.provenance.json) ---
    _write_step4_provenance(cfg, output_dir, rows_all, rows_pass, rows_excluded)

    # --- Summary ---
    summary = compute_dataset_summary(rows_all, bands_um=bands_um)
    summary["rows_all"] = rows_all
    summary["rows_qc1_pass"] = rows_pass
    summary["rows_excluded"] = rows_excluded

    print_dataset_summary(summary, bands_um=bands_um)
    return summary
