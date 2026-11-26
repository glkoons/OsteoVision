"""
step3_hovernet_eval.py — HoVer-Net Prediction Evaluation
OsteoVision Pipeline — Step 3

Evaluates pretrained HoVer-Net nuclear-detection predictions against
ground-truth ASAP XML annotations, restricted to nuclei within a defined
bone-proximity band.

The main challenge is that HoVer-Net outputs centroid coordinates in
*ROI-local* pixel space (the crop that was fed to the model), not in WSI
or bone-mask space.  The functions here handle:

  1. Loading and parsing HoVer-Net JSON output (centroid coordinates).
  2. Transforming those coordinates into bone-mask pixel space by applying
     the ROI origin offset, HoVer-Net pixel spacing, and bone-mask spacing.
  3. Matching predicted centroids to ground-truth centroids within a
     tolerance radius (greedy nearest-neighbour).
  4. Computing per-slide TP / FP / FN, precision, recall, and F1, restricted
     to nuclei within a configurable bone-proximity distance band.
  5. A coordinate grid-search helper that tries all plausible combinations
     of spacing and axis convention — useful for diagnosing a zero-TP problem
     before committing to a fixed transformation.

Outputs
-------
hovernet_eval.csv  — one row per slide with detection metrics.
step3_hovernet.log — processing log with version information.

Dependencies
------------
scipy >= 1.7
tifffile >= 2021.0
numpy >= 1.24
pyyaml >= 6.0
"""

import csv
import json
import logging
import platform
import sys
from pathlib import Path

import numpy as np
import tifffile
import yaml
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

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
        "xml_root", "bone_root", "roi_alignment_csv",
        "hovernet_json_root", "output_dir",
    ]
    missing = [k for k in required if k not in config]
    if missing:
        raise ValueError(
            f"Config is missing required keys: {missing}\n"
            "See config_template.yaml for the complete list."
        )

    # Fail fast on missing directories so the user gets a clear error
    # at config load, not minutes later during slide discovery.
    for dir_key in ("hovernet_json_root", "bone_root", "xml_root"):
        p = Path(config[dir_key])
        if not p.exists():
            raise FileNotFoundError(
                f"{dir_key} directory does not exist: {p}\n"
                "Check the path in your config.yaml."
            )

    return config


# ---------------------------------------------------------------------------
# HoVer-Net JSON loading
# ---------------------------------------------------------------------------

def load_hovernet_json(json_path):
    """Load nuclear centroids from a HoVer-Net inference JSON file.

    Supports two JSON layouts:

    **Standard HoVer-Net format** — results under ``"nuc"`` key, each
    nucleus has a ``"centroid"`` field ``[x, y]`` in ROI-local pixel space::

        {"nuc": {"1": {"centroid": [100, 200], ...}, ...}}

    **Flat/scheduler format** — numeric keys at the top level, each
    nucleus has ``"x"`` and ``"y"`` fields (typically in WSI level-0 pixel
    space)::

        {"0": {"x": 80071, "y": 89552, "type": 2, ...}, ...}

    The returned array contains raw coordinates as stored in the file.
    The caller must apply the appropriate coordinate transformation
    (see ``hovernet_to_bone_coords``).  For the flat format, coordinates
    are already in WSI space, so set ``add_roi_offset=False`` and
    ``hovernet_mpp`` equal to ``wsi_mpp`` to skip the ROI-local-to-WSI
    conversion.

    Args:
        json_path (str or Path): Path to the HoVer-Net ``.json`` output
            file for one slide.

    Returns:
        np.ndarray: Shape ``(N, 2)`` float32 array of ``(x, y)``
            coordinates.  Returns an empty ``(0, 2)`` array if the file
            contains no nuclei.

    Raises:
        FileNotFoundError: If the JSON file does not exist.
    """
    json_path = Path(json_path)
    if not json_path.exists():
        raise FileNotFoundError(f"HoVer-Net JSON not found: {json_path}")

    with open(json_path, encoding="utf-8") as fh:
        data = json.load(fh)

    # --- Standard HoVer-Net format: data["nuc"][id]["centroid"] -----------
    nuc_dict = data.get("nuc", {})
    if nuc_dict:
        centroids = []
        for nucleus in nuc_dict.values():
            c = nucleus.get("centroid")
            if c is not None and len(c) >= 2:
                centroids.append([float(c[0]), float(c[1])])
        if centroids:
            arr = np.array(centroids, dtype=np.float32)
            logger.debug(f"Loaded {len(arr)} nuclei from {json_path.name} (standard format)")
            return arr

    # --- Flat / scheduler format: data[id]["x"], data[id]["y"] -----------
    centroids = []
    for key, val in data.items():
        if isinstance(val, dict) and "x" in val and "y" in val:
            centroids.append([float(val["x"]), float(val["y"])])

    if centroids:
        arr = np.array(centroids, dtype=np.float32)
        logger.debug(f"Loaded {len(arr)} nuclei from {json_path.name} (flat format)")
        return arr

    logger.warning(f"No nuclei found in {json_path.name}")
    return np.empty((0, 2), dtype=np.float32)


# ---------------------------------------------------------------------------
# Coordinate transformation
# ---------------------------------------------------------------------------

def hovernet_to_bone_coords(
    centroids_roi,
    roi_x0_wsi,
    roi_y0_wsi,
    hovernet_mpp,
    wsi_mpp,
    bone_mpp,
    flip_xy=False,
):
    """Transform HoVer-Net ROI-local centroids to bone-mask pixel coordinates.

    Applies the full three-step transformation chain:

        (1)  ROI-local pixel  →  WSI level-0 pixel
             wsi_x = roi_x0_wsi  +  roi_x  *  (hovernet_mpp / wsi_mpp)

        (2)  WSI level-0 pixel  →  bone-mask pixel
             bone_x = wsi_x  *  (wsi_mpp / bone_mpp)

    Combined: bone_x = (roi_x0_wsi + roi_x * hovernet_mpp / wsi_mpp) * wsi_mpp / bone_mpp

    If ``flip_xy=True``, the input centroid columns are swapped before
    applying the transformation.  The original public HoVer-Net uses
    ``[x, y]`` ordering (confirmed 2026-04-09), so ``flip_xy=False`` is
    correct for standard output.

    Args:
        centroids_roi (np.ndarray): Shape ``(N, 2)`` array of HoVer-Net
            centroids in ROI-local pixel space.
        roi_x0_wsi (float): X coordinate of the ROI top-left corner in
            WSI level-0 pixel space.
        roi_y0_wsi (float): Y coordinate of the ROI top-left corner in
            WSI level-0 pixel space.
        hovernet_mpp (float): Resolution at which HoVer-Net was run, in
            µm/px.  Typically 0.24 µm/px for the group's pipeline.
        wsi_mpp (float): WSI level-0 resolution in µm/px.
        bone_mpp (float): Bone mask working resolution in µm/px.
        flip_xy (bool): If True, swap the x and y columns of the input
            centroids before transforming.  Default: False.

    Returns:
        np.ndarray: Shape ``(N, 2)`` float32 array of centroid coordinates
            in bone-mask pixel space.
    """
    xy = centroids_roi.astype(np.float64)

    if flip_xy:
        xy = xy[:, ::-1].copy()

    # Step (1): ROI-local → WSI level-0
    scale_roi_to_wsi = hovernet_mpp / wsi_mpp
    wsi_x = roi_x0_wsi + xy[:, 0] * scale_roi_to_wsi
    wsi_y = roi_y0_wsi + xy[:, 1] * scale_roi_to_wsi

    # Step (2): WSI level-0 → bone mask
    scale_wsi_to_bone = wsi_mpp / bone_mpp
    bone_x = wsi_x * scale_wsi_to_bone
    bone_y = wsi_y * scale_wsi_to_bone

    return np.column_stack([bone_x, bone_y]).astype(np.float32)


# ---------------------------------------------------------------------------
# Nuclear matching
# ---------------------------------------------------------------------------

def match_nuclei(pred_xy, gt_xy, match_radius_px):
    """Match predicted nuclear centroids to ground-truth centroids.

    Uses a greedy nearest-neighbour strategy: GT nuclei are considered in
    order of increasing distance to their nearest predicted neighbour.  For
    each GT nucleus, if the nearest unmatched predicted nucleus is within
    ``match_radius_px``, it is counted as a True Positive (TP).  Unmatched
    predicted nuclei are False Positives (FP); unmatched GT nuclei are False
    Negatives (FN).

    This matches the evaluation protocol used in the HoVer-Net paper
    (Graham et al., 2019).

    Args:
        pred_xy (np.ndarray): Shape ``(P, 2)`` array of predicted centroids
            in some consistent pixel space.
        gt_xy (np.ndarray): Shape ``(G, 2)`` array of ground-truth centroids
            in the same pixel space.
        match_radius_px (float): Maximum distance (in pixels) for a match.

    Returns:
        tuple: ``(tp, fp, fn)`` — counts of True Positives, False Positives,
            and False Negatives.
    """
    n_pred = len(pred_xy)
    n_gt   = len(gt_xy)

    if n_pred == 0:
        return 0, 0, n_gt
    if n_gt == 0:
        return 0, n_pred, 0

    tree = cKDTree(pred_xy)
    dists, pred_idxs = tree.query(gt_xy, k=1)

    matched_pred = set()
    tp = 0

    # Process GT nuclei in ascending distance order (greedy — shortest match first)
    for i in np.argsort(dists):
        if dists[i] <= match_radius_px and pred_idxs[i] not in matched_pred:
            tp += 1
            matched_pred.add(pred_idxs[i])

    fp = n_pred - len(matched_pred)
    fn = n_gt   - tp
    return int(tp), int(fp), int(fn)


def detection_metrics(tp, fp, fn):
    """Compute precision, recall, and F1 from TP / FP / FN counts.

    Args:
        tp (int): True Positive count.
        fp (int): False Positive count.
        fn (int): False Negative count.

    Returns:
        dict: Keys ``precision``, ``recall``, ``f1``.  Values are float or
            ``float('nan')`` when the denominator is zero.
    """
    precision = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
    recall    = tp / (tp + fn) if (tp + fn) > 0 else float("nan")

    # F1 is NaN only when precision itself is undefined (no predictions).
    # When TP=0 but FP>0 and FN>0, precision=0 and recall=0 → F1=0 (standard
    # convention: a predictor that always misses has F1=0, not undefined).
    if np.isnan(precision) or np.isnan(recall):
        f1 = float("nan")
    elif precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)

    return {"precision": precision, "recall": recall, "f1": f1}


# ---------------------------------------------------------------------------
# Per-slide distance sampling (bone distance for predictions)
# ---------------------------------------------------------------------------

def _sample_bone_distance(coords_xy, bone_crop, bx0, by0, bone_mpp,
                          bone_label=2):
    """Sample bone-proximity distances for a list of bone-mask coordinates.

    For each coordinate, looks up the Euclidean distance to the nearest
    bone pixel in the pre-computed distance transform of ``bone_crop``.

    Args:
        coords_xy (np.ndarray): Shape ``(N, 2)`` float32 array of
            ``(x, y)`` coordinates in bone-mask pixel space.
        bone_crop (np.ndarray): 2D array of bone-label values for the ROI.
        bx0 (int): X offset of the crop in the full bone mask.
        by0 (int): Y offset of the crop in the full bone mask.
        bone_mpp (float): Resolution of the bone mask in µm/px.
        bone_label (int): Label value identifying bone pixels.  Use 2 for
            multi-class tissue masks or 255 for binary bone-only masks.
            Default: 2.

    Returns:
        tuple: ``(dists_um, mask_in)`` where
            ``dists_um`` is an ndarray of distances in µm for in-crop points,
            ``mask_in`` is a boolean mask of length N (True = point is in crop).
    """
    dist_px_map = distance_transform_edt(bone_crop != bone_label)
    crop_h, crop_w = bone_crop.shape

    dists_um = []
    mask_in  = []

    for x, y in coords_xy:
        cx = int(round(x)) - bx0
        cy = int(round(y)) - by0
        if 0 <= cy < crop_h and 0 <= cx < crop_w:
            dists_um.append(float(dist_px_map[cy, cx]) * bone_mpp)
            mask_in.append(True)
        else:
            mask_in.append(False)

    return np.array(dists_um, dtype=np.float64), np.array(mask_in, dtype=bool)


# ---------------------------------------------------------------------------
# Per-slide evaluation
# ---------------------------------------------------------------------------

def evaluate_slide(
    slide_id,
    json_path,
    xml_path,
    bone_tif_path,
    alignment_row,
    bone_base_mpp=0.5,
    target_mpp=4.0,
    hovernet_mpp=None,
    bone_band_um=20.0,
    match_radius_um=10.0,
    flip_xy=False,
    add_roi_offset=False,
    bone_label=2,
):
    """Evaluate HoVer-Net nuclear detection on one slide within a bone band.

    Pipeline for a single slide:

    1. Parse GT osteoblast and osteocyte centroids from the ASAP XML.
    2. Transform GT coordinates to bone-mask pixel space (via roi_alignment).
    3. Load and parse the HoVer-Net JSON centroid file.
    4. Transform HoVer-Net centroids to bone-mask pixel space.
    5. Load the bone mask at the target resolution; crop to the ROI.
    6. Compute a Euclidean distance transform from bone pixels.
    7. Sample bone-proximity distances for GT and predicted nuclei.
    8. Restrict both sets to those within ``bone_band_um`` µm of bone.
    9. Match filtered predictions to filtered GT centroids.
    10. Return per-slide TP / FP / FN and derived metrics.

    Args:
        slide_id (str): Slide identifier for logging.
        json_path (str or Path): Path to the HoVer-Net JSON file.
        xml_path (str or Path): Path to the ASAP XML annotation file.
        bone_tif_path (str or Path): Path to the bone segmentation TIFF.
        alignment_row (dict): Row from roi_alignment.csv for this slide
            (as returned by step3_utils.load_roi_alignment).
        bone_base_mpp (float): Level-0 resolution of bone TIFFs in µm/px.
            Default: 0.5.
        target_mpp (float): Working resolution for the distance transform.
            Default: 4.0.
        hovernet_mpp (float): Resolution at which HoVer-Net was run (µm/px).
            Default: None (auto-derive from the slide's alignment ``wsi_mpp``),
            which is correct for the published osteovision-celldetect Docker
            where JSON coordinates are in WSI level-0 pixels.  Pass a float
            only for non-standard HoVer-Net runs at a fixed ROI-local mpp.
        bone_band_um (float): Maximum distance from bone (µm) for a nucleus
            to be included in the evaluation.  Default: 20.0.
        match_radius_um (float): Matching tolerance radius in µm.
            Default: 10.0 (project-locked, validated in steps 5 and 6).
        flip_xy (bool): If True, swap x/y in HoVer-Net centroid array before
            transforming.  The original public HoVer-Net uses ``[x, y]``
            ordering, so this should be False for standard output.
            Default: False.
        add_roi_offset (bool): If True, apply the ROI origin offset when
            converting HoVer-Net coordinates to WSI space.  Default: False
            (correct for the published Docker, where JSON coordinates are
            already in WSI level-0 pixel space).  Set to True only for
            non-standard HoVer-Net JSON where coordinates are ROI-local.

    Returns:
        dict: Per-slide evaluation record with keys:
            slide_id, n_pred, n_gt_in_band, tp, fp, fn,
            precision, recall, f1, bone_band_um, match_radius_um,
            hovernet_mpp, flip_xy.
    """
    from step3_utils import (
        parse_cell_annotations,
        derive_wsi_mpp,
        select_bone_mask_level,
        read_bone_mask_level,
        wsi_to_bone_coords,
    )

    # --- GT annotations ---
    annotations = parse_cell_annotations(xml_path)
    gt_points = annotations["osteoblasts"] + annotations["osteocytes"]

    # --- Coordinate setup ---
    wsi_mpp = derive_wsi_mpp(alignment_row)
    level_idx, bone_mpp = select_bone_mask_level(bone_tif_path, bone_base_mpp, target_mpp)

    # Auto-derive hovernet_mpp from alignment when set to None.
    # This is correct when the JSON stores coordinates in WSI level-0 pixels
    # (flat/scheduler format), because the ROI-to-WSI scaling factor is 1.0.
    if hovernet_mpp is None:
        hovernet_mpp = wsi_mpp

    # --- Crop bone mask to ROI ---
    x0_wsi = alignment_row["x0_wsi"]
    y0_wsi = alignment_row["y0_wsi"]
    x1_wsi = alignment_row["x1_wsi"]
    y1_wsi = alignment_row["y1_wsi"]

    bx0, by0 = wsi_to_bone_coords(x0_wsi, y0_wsi, wsi_mpp, bone_mpp)
    bx1, by1 = wsi_to_bone_coords(x1_wsi, y1_wsi, wsi_mpp, bone_mpp)

    full_mask = read_bone_mask_level(bone_tif_path, level_idx)
    mask_h, mask_w = full_mask.shape

    bx0 = max(0, bx0);  by0 = max(0, by0)
    bx1 = min(mask_w, bx1);  by1 = min(mask_h, by1)

    if bx1 <= bx0 or by1 <= by0:
        raise ValueError(
            f"{slide_id}: ROI crop is empty after clamping "
            f"(bx0={bx0}, bx1={bx1}, by0={by0}, by1={by1})"
        )

    bone_crop = full_mask[by0:by1, bx0:bx1]
    del full_mask

    # --- GT coords in bone-mask space ---
    gt_bone_xy = np.array(
        [wsi_to_bone_coords(x, y, wsi_mpp, bone_mpp) for x, y in gt_points],
        dtype=np.float32,
    ) if gt_points else np.empty((0, 2), dtype=np.float32)

    # --- GT bone distances ---
    if len(gt_bone_xy) > 0:
        gt_dists_um, gt_in = _sample_bone_distance(gt_bone_xy, bone_crop, bx0, by0, bone_mpp, bone_label)
        gt_bone_xy_in = gt_bone_xy[gt_in]
        gt_filtered = gt_bone_xy_in[gt_dists_um <= bone_band_um]
    else:
        gt_filtered = np.empty((0, 2), dtype=np.float32)

    # --- HoVer-Net predictions ---
    pred_roi_xy = load_hovernet_json(json_path)
    n_pred_total = len(pred_roi_xy)

    if n_pred_total > 0:
        roi_x0 = x0_wsi if add_roi_offset else 0.0
        roi_y0 = y0_wsi if add_roi_offset else 0.0
        pred_bone_xy = hovernet_to_bone_coords(
            centroids_roi = pred_roi_xy,
            roi_x0_wsi    = roi_x0,
            roi_y0_wsi    = roi_y0,
            hovernet_mpp  = hovernet_mpp,
            wsi_mpp       = wsi_mpp,
            bone_mpp      = bone_mpp,
            flip_xy       = flip_xy,
        )

        # Pred bone distances
        pred_dists_um, pred_in = _sample_bone_distance(
            pred_bone_xy, bone_crop, bx0, by0, bone_mpp, bone_label
        )
        pred_bone_xy_in = pred_bone_xy[pred_in]
        pred_filtered = pred_bone_xy_in[pred_dists_um <= bone_band_um]
    else:
        pred_filtered = np.empty((0, 2), dtype=np.float32)

    # --- Match ---
    match_radius_px = match_radius_um / bone_mpp
    tp, fp, fn = match_nuclei(pred_filtered, gt_filtered, match_radius_px)
    metrics = detection_metrics(tp, fp, fn)

    def _fmt(v):
        return "" if np.isnan(v) else round(float(v), 4)

    return {
        "slide_id":        slide_id,
        "n_pred":          n_pred_total,
        "n_gt_in_band":    len(gt_filtered),
        "n_pred_in_band":  len(pred_filtered),
        "tp":              tp,
        "fp":              fp,
        "fn":              fn,
        "precision":       _fmt(metrics["precision"]),
        "recall":          _fmt(metrics["recall"]),
        "f1":              _fmt(metrics["f1"]),
        "bone_band_um":    bone_band_um,
        "match_radius_um": match_radius_um,
        "hovernet_mpp":    hovernet_mpp,
        "flip_xy":         flip_xy,
    }


# ---------------------------------------------------------------------------
# Diagnostic: coordinate grid search
# ---------------------------------------------------------------------------

def coordinate_grid_search(
    slide_id,
    json_path,
    xml_path,
    bone_tif_path,
    alignment_row,
    bone_base_mpp=0.5,
    target_mpp=4.0,
    bone_band_um=20.0,
    match_radius_um=10.0,
    hovernet_mpp_candidates=(0.24, 0.5),
    flip_xy_candidates=(False, True),
    add_roi_offset_candidates=(True, False),
    bone_label=2,
):
    """Brute-force search over plausible HoVer-Net coordinate transformations.

    This diagnostic function tests all combinations of the parameters most
    likely to cause a coordinate-system mismatch, and returns a ranked list
    of results.  Use it on a single slide to identify the correct
    transformation before running the full dataset.

    The search space is the Cartesian product of:

    - ``hovernet_mpp_candidates``: pixel spacing values to try
    - ``flip_xy_candidates``:      whether to swap x/y in the JSON
    - ``add_roi_offset_candidates``: whether to add the ROI origin offset
      (set to False to test the hypothesis that coords are already in WSI space)

    Args:
        slide_id (str): Slide identifier for logging.
        json_path (str or Path): Path to the HoVer-Net JSON file.
        xml_path (str or Path): Path to the ASAP XML annotation file.
        bone_tif_path (str or Path): Path to the bone segmentation TIFF.
        alignment_row (dict): Row from roi_alignment.csv for this slide.
        bone_base_mpp (float): Level-0 bone TIFF resolution in µm/px.
        target_mpp (float): Working resolution for distance transform.
        bone_band_um (float): Bone-proximity band for evaluation (µm).
        match_radius_um (float): Matching tolerance (µm). Default: 10.0
            (project-locked, validated in steps 5 and 6).
        hovernet_mpp_candidates (tuple): Spacing values to test (µm/px).
        flip_xy_candidates (tuple): Boolean values to try for xy-swap.
        add_roi_offset_candidates (tuple): Boolean values to try for ROI offset.

    Returns:
        list of dict: One dict per combination, sorted by F1 (descending).
            Each dict has keys: hovernet_mpp, flip_xy, add_roi_offset,
            tp, fp, fn, precision, recall, f1, n_pred_in_band, n_gt_in_band.
    """
    from step3_utils import (
        parse_cell_annotations,
        derive_wsi_mpp,
        select_bone_mask_level,
        read_bone_mask_level,
        wsi_to_bone_coords,
    )

    logger.info(f"[grid_search] {slide_id}: loading inputs …")

    annotations  = parse_cell_annotations(xml_path)
    gt_points    = annotations["osteoblasts"] + annotations["osteocytes"]
    wsi_mpp      = derive_wsi_mpp(alignment_row)
    level_idx, bone_mpp = select_bone_mask_level(bone_tif_path, bone_base_mpp, target_mpp)

    x0_wsi = alignment_row["x0_wsi"]
    y0_wsi = alignment_row["y0_wsi"]
    x1_wsi = alignment_row["x1_wsi"]
    y1_wsi = alignment_row["y1_wsi"]

    bx0, by0 = wsi_to_bone_coords(x0_wsi, y0_wsi, wsi_mpp, bone_mpp)
    bx1, by1 = wsi_to_bone_coords(x1_wsi, y1_wsi, wsi_mpp, bone_mpp)

    full_mask = read_bone_mask_level(bone_tif_path, level_idx)
    mask_h, mask_w = full_mask.shape
    bx0 = max(0, bx0);  by0 = max(0, by0)
    bx1 = min(mask_w, bx1);  by1 = min(mask_h, by1)
    bone_crop = full_mask[by0:by1, bx0:bx1]
    del full_mask

    # GT in bone space + filter to band
    gt_bone_xy = np.array(
        [wsi_to_bone_coords(x, y, wsi_mpp, bone_mpp) for x, y in gt_points],
        dtype=np.float32,
    ) if gt_points else np.empty((0, 2), dtype=np.float32)

    if len(gt_bone_xy) > 0:
        gt_dists_um, gt_in = _sample_bone_distance(gt_bone_xy, bone_crop, bx0, by0, bone_mpp, bone_label)
        gt_filtered = gt_bone_xy[gt_in][gt_dists_um <= bone_band_um]
    else:
        gt_filtered = np.empty((0, 2), dtype=np.float32)

    pred_roi_xy = load_hovernet_json(json_path)
    match_radius_px = match_radius_um / bone_mpp

    results = []
    for hv_mpp in hovernet_mpp_candidates:
        for flip in flip_xy_candidates:
            for add_offset in add_roi_offset_candidates:
                roi_x0 = x0_wsi if add_offset else 0.0
                roi_y0 = y0_wsi if add_offset else 0.0

                if len(pred_roi_xy) > 0:
                    pred_bone = hovernet_to_bone_coords(
                        pred_roi_xy, roi_x0, roi_y0, hv_mpp, wsi_mpp, bone_mpp, flip_xy=flip
                    )
                    pred_dists_um, pred_in = _sample_bone_distance(
                        pred_bone, bone_crop, bx0, by0, bone_mpp, bone_label
                    )
                    pred_filtered = pred_bone[pred_in][pred_dists_um <= bone_band_um]
                else:
                    pred_filtered = np.empty((0, 2), dtype=np.float32)

                tp, fp, fn = match_nuclei(pred_filtered, gt_filtered, match_radius_px)
                m = detection_metrics(tp, fp, fn)

                def _fmt(v):
                    return float("nan") if np.isnan(v) else round(float(v), 4)

                results.append({
                    "hovernet_mpp":    hv_mpp,
                    "flip_xy":         flip,
                    "add_roi_offset":  add_offset,
                    "n_gt_in_band":    len(gt_filtered),
                    "n_pred_in_band":  len(pred_filtered),
                    "tp":              tp,
                    "fp":              fp,
                    "fn":              fn,
                    "precision":       _fmt(m["precision"]),
                    "recall":          _fmt(m["recall"]),
                    "f1":              _fmt(m["f1"]),
                })

                logger.info(
                    f"  mpp={hv_mpp:.2f}  flip={str(flip):<5}  "
                    f"offset={str(add_offset):<5}  →  "
                    f"TP={tp:4d}  FP={fp:4d}  FN={fn:4d}  "
                    f"F1={_fmt(m['f1'])}"
                )

    # Sort by F1 descending (NaN sorts last)
    results.sort(
        key=lambda r: r["f1"] if not np.isnan(r["f1"]) else -1,
        reverse=True,
    )
    return results


# ---------------------------------------------------------------------------
# Slide discovery
# ---------------------------------------------------------------------------

def discover_slides(
    xml_root,
    bone_root,
    json_root,
    roi_alignment,
    xml_suffix=".xml",
    bone_suffix="_bone.tif",
    json_suffix=".json",
):
    """Find slides ready for HoVer-Net evaluation.

    A slide is included if it has an XML annotation file, a bone mask TIFF,
    a HoVer-Net JSON prediction file, AND an entry in roi_alignment.

    Expected directory layouts::

        xml_root  / slide_id + xml_suffix
        bone_root / slide_id + bone_suffix
        json_root / slide_id + json_suffix

    Args:
        xml_root (str or Path): Directory containing ASAP XML files.
        bone_root (str or Path): Directory containing bone mask TIFFs.
        json_root (str or Path): Directory containing HoVer-Net JSON files.
        roi_alignment (dict): Slide-keyed alignment dict from
            step3_utils.load_roi_alignment().
        xml_suffix (str): XML file extension. Default: ``.xml``.
        bone_suffix (str): Bone mask filename suffix. Default: ``_bone.tif``.
        json_suffix (str): HoVer-Net JSON filename suffix. Default: ``.json``.

    Returns:
        list of dict: Each dict has slide_id, xml_path, bone_tif_path,
            json_path, and alignment_row.
    """
    xml_root  = Path(xml_root)
    bone_root = Path(bone_root)
    json_root = Path(json_root)

    slides = []
    for xml_file in sorted(xml_root.glob(f"*{xml_suffix}")):
        slide_id = xml_file.stem

        bone_tif  = bone_root / f"{slide_id}{bone_suffix}"
        json_file = json_root / f"{slide_id}{json_suffix}"

        missing = []
        if not bone_tif.exists():
            missing.append(f"bone mask ({bone_tif.name})")
        if not json_file.exists():
            missing.append(f"HoVer-Net JSON ({json_file.name})")
        if slide_id not in roi_alignment:
            missing.append("roi_alignment entry")

        if missing:
            logger.warning(
                f"[SKIP] {slide_id} — missing: {', '.join(missing)}"
            )
            continue

        slides.append({
            "slide_id":      slide_id,
            "xml_path":      xml_file,
            "bone_tif_path": bone_tif,
            "json_path":     json_file,
            "alignment_row": roi_alignment[slide_id],
        })

    logger.info(f"Slides ready for HoVer-Net evaluation: {len(slides)}")
    return slides


# ---------------------------------------------------------------------------
# Main pipeline entry point
# ---------------------------------------------------------------------------

def run_hovernet_evaluation(config):
    """Run HoVer-Net evaluation for all slides in the config.

    For each slide:

    1. Parses GT nuclei from ASAP XML.
    2. Loads HoVer-Net JSON predictions.
    3. Transforms both sets of coordinates to bone-mask pixel space.
    4. Filters to nuclei within the configured bone-proximity band.
    5. Matches predictions to GT with a tolerance radius.
    6. Records TP / FP / FN and derived metrics.

    Results are written to ``hovernet_eval.csv`` in ``output_dir``.

    Args:
        config (dict): Configuration dictionary from ``load_config()``.

    Returns:
        list of dict: One dict per successfully processed slide.
    """
    from step3_utils import load_roi_alignment

    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    # File logging
    log_path = output_dir / "step3_hovernet.log"
    file_handler = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    file_handler.setFormatter(
        logging.Formatter("%(asctime)s  %(levelname)-8s  %(message)s")
    )
    logging.getLogger().addHandler(file_handler)
    logging.getLogger().setLevel(logging.INFO)

    logger.info("=" * 70)
    logger.info("Step 3 — HoVer-Net Evaluation")
    logger.info(f"Python    {sys.version}")
    logger.info(f"Platform  {platform.platform()}")
    import scipy
    logger.info(f"numpy     {np.__version__}")
    logger.info(f"scipy     {scipy.__version__}")
    logger.info(f"tifffile  {tifffile.__version__}")
    logger.info("=" * 70)

    roi_alignment = load_roi_alignment(config["roi_alignment_csv"])

    slides = discover_slides(
        xml_root      = config["xml_root"],
        bone_root     = config["bone_root"],
        json_root     = config["hovernet_json_root"],
        roi_alignment = roi_alignment,
        xml_suffix    = config.get("xml_suffix",        ".xml"),
        bone_suffix   = config.get("bone_suffix",       "_bone.tif"),
        json_suffix   = config.get("hovernet_json_suffix", ".json"),
    )

    bone_base_mpp  = config.get("bone_base_mpp",    0.5)
    target_mpp     = config.get("target_mpp",        4.0)
    bone_band_um   = config.get("bone_band_eval_um", 20.0)
    match_radius_um = config.get("match_radius_um",  10.0)
    flip_xy        = config.get("hovernet_flip_xy",  False)

    # hovernet_mpp: "wsi" (default) auto-derives from alignment per slide,
    # which is correct for the published osteovision-celldetect Docker where
    # JSON coordinates are already in WSI level-0 pixels.  A float value is
    # only for non-standard HoVer-Net runs at a fixed ROI-local mpp.
    hovernet_mpp_cfg = config.get("hovernet_mpp", "wsi")
    auto_mpp = (isinstance(hovernet_mpp_cfg, str)
                and hovernet_mpp_cfg.lower() == "wsi")
    hovernet_mpp = None if auto_mpp else float(hovernet_mpp_cfg)

    # add_roi_offset: whether HoVer-Net coordinates need the ROI origin added.
    # False (default) for the published Docker (coords already in WSI space).
    add_roi_offset = config.get("hovernet_add_roi_offset", False)
    bone_label     = config.get("bone_label", 2)

    if auto_mpp:
        logger.info("hovernet_mpp=wsi: will use per-slide wsi_mpp from alignment")
    if not add_roi_offset:
        logger.info("hovernet_add_roi_offset=false: JSON coords in WSI space")

    records  = []
    n_failed = 0

    for i, slide in enumerate(slides, start=1):
        sid = slide["slide_id"]
        logger.info(f"[{i}/{len(slides)}] {sid}")
        try:
            record = evaluate_slide(
                slide_id        = sid,
                json_path       = slide["json_path"],
                xml_path        = slide["xml_path"],
                bone_tif_path   = slide["bone_tif_path"],
                alignment_row   = slide["alignment_row"],
                bone_base_mpp   = bone_base_mpp,
                target_mpp      = target_mpp,
                hovernet_mpp    = hovernet_mpp,
                bone_band_um    = bone_band_um,
                match_radius_um = match_radius_um,
                flip_xy         = flip_xy,
                add_roi_offset  = add_roi_offset,
                bone_label      = bone_label,
            )
            records.append(record)
            logger.info(
                f"  [OK] TP={record['tp']}  FP={record['fp']}  FN={record['fn']}  "
                f"F1={record['f1']}"
            )
        except Exception as exc:
            logger.error(f"  [FAIL] {sid}: {exc}", exc_info=True)
            n_failed += 1

    if records:
        csv_path = output_dir / "hovernet_eval.csv"
        fieldnames = list(records[0].keys())
        with open(csv_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(records)
        logger.info(f"Written: {csv_path}  ({len(records)} rows)")
    else:
        logger.warning("No records produced. hovernet_eval.csv was not written.")

    logger.info("=" * 70)
    logger.info(
        f"Finished. Processed: {len(records)}, Failed: {n_failed}"
    )
    return records
