"""
step3_utils.py — GT Nucleus Distance Mapping Utilities
OsteoVision Pipeline — Step 3

For each slide, maps ground-truth (GT) osteoblast and osteocyte annotations
from ASAP XML files into bone mask pixel space, computes the Euclidean
distance from each nucleus to the nearest bone pixel (label 2), and
summarises per-slide statistics.

Outputs GT_nucdistmap.csv — one row per slide — which drives:
  • spatial filtering (distance-band thresholds)
  • slide-level quality control (QC1/QC2 flags)
  • bone area normalisation for density calculations

Dependencies
------------
scipy >= 1.7
tifffile >= 2021.0
numpy >= 1.24
pyyaml >= 6.0
"""

import csv
import logging
import platform
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import tifffile
import yaml
from scipy.ndimage import distance_transform_edt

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

    required = ["xml_root", "bone_root", "roi_alignment_csv", "output_dir"]
    missing = [k for k in required if k not in config]
    if missing:
        raise ValueError(
            f"Config is missing required keys: {missing}\n"
            "See config_template.yaml for the complete list of settings."
        )

    return config


# ---------------------------------------------------------------------------
# ROI alignment lookup
# ---------------------------------------------------------------------------

def load_roi_alignment(csv_path):
    """Load roi_alignment.csv (produced by Step 1) as a slide-keyed dictionary.

    Each row provides the coordinate-mapping parameters that convert WSI
    annotation coordinates into the bone mask pixel space used in this step.

    Args:
        csv_path (str or Path): Path to roi_alignment.csv.

    Returns:
        dict: Maps slide_id (str) → dict of alignment parameters.
            Keys per slide: slide_id, x0_wsi, y0_wsi, x1_wsi, y1_wsi,
            scale_x, scale_y, mask_mpp, and others from Step 1 output.

    Raises:
        FileNotFoundError: If the CSV file does not exist.
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"roi_alignment.csv not found: {csv_path}\n"
            "Run Step 1 first to generate this file."
        )

    alignment = {}
    with open(csv_path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            # Cast numeric fields
            for key in ("x0_wsi", "y0_wsi", "x1_wsi", "y1_wsi",
                        "x0_mask", "y0_mask", "scale_x", "scale_y",
                        "mask_width", "mask_height", "mask_mpp"):
                if key in row:
                    row[key] = float(row[key])
            if "mask_page_index" in row:
                row["mask_page_index"] = int(row["mask_page_index"])
            alignment[row["slide_id"]] = dict(row)

    logger.info(f"Loaded roi_alignment.csv: {len(alignment)} slides.")
    return alignment


# ---------------------------------------------------------------------------
# XML annotation parsing
# ---------------------------------------------------------------------------

def parse_cell_annotations(xml_path):
    """Parse cell dot annotations from an ASAP XML file.

    Reads all Annotation elements of Type "Dot" and groups them by cell type
    according to the PartOfGroup attribute. Matching is case-insensitive, and
    common alternative group names ("osteoblast", "ob", "ocy", etc.) are
    recognised.

    Args:
        xml_path (str or Path): Path to the ASAP annotation XML file.

    Returns:
        dict: Keys 'osteoblasts' and 'osteocytes', each a list of (x, y)
            tuples in WSI level-0 pixel coordinates.

    Raises:
        FileNotFoundError: If the XML file does not exist.
    """
    xml_path = Path(xml_path)
    if not xml_path.exists():
        raise FileNotFoundError(f"Annotation XML not found: {xml_path}")

    tree = ET.parse(str(xml_path))
    root = tree.getroot()

    # Group name aliases (lower-cased for matching)
    OB_NAMES  = {"osteoblasts", "osteoblast", "ob"}
    OCY_NAMES = {"osteocytes",  "osteocyte",  "ocy"}

    osteoblasts = []
    osteocytes  = []

    for annotation in root.iter("Annotation"):
        ann_type = annotation.get("Type", "").strip()
        if ann_type != "Dot":
            continue

        group = annotation.get("PartOfGroup", "").strip().lower()
        coords_elem = annotation.find("Coordinates")
        if coords_elem is None:
            continue

        coord_list = coords_elem.findall("Coordinate")
        if not coord_list:
            continue

        # A Dot annotation has exactly one coordinate
        coord = coord_list[0]
        x = float(coord.get("X", 0))
        y = float(coord.get("Y", 0))

        if group in OB_NAMES:
            osteoblasts.append((x, y))
        elif group in OCY_NAMES:
            osteocytes.append((x, y))

    return {"osteoblasts": osteoblasts, "osteocytes": osteocytes}


# ---------------------------------------------------------------------------
# Bone mask reading and level selection
# ---------------------------------------------------------------------------

def get_bone_level_mpp(bone_base_mpp, level_index):
    """Compute the effective pixel resolution for one level of a bone mask pyramid.

    The pyramid is assumed to have been created by halving the resolution at
    each successive level (nearest-neighbour 2× downsampling).

    Args:
        bone_base_mpp (float): Resolution of level 0 in µm/px (e.g. 0.5).
        level_index (int): Zero-based pyramid level index.

    Returns:
        float: Effective resolution of the chosen level in µm/px.
    """
    return bone_base_mpp * (2 ** level_index)


def select_bone_mask_level(bone_tif_path, bone_base_mpp, target_mpp):
    """Select the bone mask pyramid level whose resolution is closest to target_mpp.

    Args:
        bone_tif_path (str or Path): Path to the bone segmentation TIFF.
        bone_base_mpp (float): Resolution of the TIFF's level 0 in µm/px,
            used only when the TIFF has no resolution tags.
        target_mpp (float): Desired working resolution in µm/px.

    Returns:
        tuple: (level_index, actual_mpp) — the selected level and its
               effective resolution in µm/px.
    """
    with tifffile.TiffFile(str(bone_tif_path)) as tif:
        n_levels = len(tif.pages)
        base = _tiff_level0_mpp(tif.pages[0])
        widths = [pg.shape[1] for pg in tif.pages]

    if base is None:
        mpp_per_level = [get_bone_level_mpp(bone_base_mpp, k) for k in range(n_levels)]
    else:
        # The TIFF records its own resolution (Step 2 writes the slide's
        # level-1 spacing, about 0.485 µm/px, not exactly read_mpp); each
        # level's spacing follows from its width relative to level 0.
        mpp_per_level = [base * widths[0] / w for w in widths]
    best = min(range(n_levels), key=lambda k: abs(mpp_per_level[k] - target_mpp))
    return best, mpp_per_level[best]


def _tiff_level0_mpp(page):
    """Level-0 spacing in µm/px from the TIFF resolution tags, or None."""
    xr, unit = page.tags.get("XResolution"), page.tags.get("ResolutionUnit")
    if xr is None or unit is None:
        return None
    num, den = xr.value
    if not num or not den:
        return None
    per_unit = {2: 25400.0, 3: 10000.0}.get(int(unit.value))   # inch, centimetre
    return per_unit / (num / den) if per_unit else None


def read_bone_mask_level(bone_tif_path, level_index):
    """Read one resolution level from a pyramidal bone segmentation TIFF.

    Args:
        bone_tif_path (str or Path): Path to the bone segmentation TIFF.
        level_index (int): Zero-based pyramid level to read.

    Returns:
        np.ndarray: 2D uint8 array of class labels. Label 2 = bone core.

    Raises:
        IndexError: If level_index is out of range.
    """
    with tifffile.TiffFile(str(bone_tif_path)) as tif:
        n_pages = len(tif.pages)
        if level_index >= n_pages:
            raise IndexError(
                f"Level {level_index} out of range — "
                f"TIFF has only {n_pages} pages: {bone_tif_path}"
            )
        data = tif.pages[level_index].asarray()

    # Squeeze any trailing singleton dimensions (e.g. shape (H, W, 1) → (H, W))
    if data.ndim > 2:
        data = data.squeeze()
    if data.ndim != 2:
        raise ValueError(
            f"Expected a 2D label array at level {level_index}, "
            f"got shape {data.shape} from {bone_tif_path}"
        )

    return data


# ---------------------------------------------------------------------------
# Coordinate mapping
# ---------------------------------------------------------------------------

def derive_wsi_mpp(alignment_row):
    """Derive the WSI level-0 pixel resolution from roi_alignment.csv parameters.

    Step 1 stores scale_x = (mask_pixels per WSI_pixel) and
    mask_mpp = µm per mask_pixel.  Their product gives µm per WSI_pixel:
        wsi_mpp = scale_x × mask_mpp

    Args:
        alignment_row (dict): One row from roi_alignment.csv (as loaded by
            load_roi_alignment).

    Returns:
        float: WSI level-0 resolution in µm/px.
    """
    return alignment_row["scale_x"] * alignment_row["mask_mpp"]


def wsi_to_bone_coords(x_wsi, y_wsi, wsi_mpp, bone_mpp):
    """Convert a WSI level-0 coordinate to bone mask pixel coordinates.

    The bone mask covers the entire WSI, with pixel (0, 0) corresponding to
    WSI pixel (0, 0).  The scale factor is wsi_mpp / bone_mpp.

    Args:
        x_wsi (float): X coordinate in WSI level-0 pixels.
        y_wsi (float): Y coordinate in WSI level-0 pixels.
        wsi_mpp (float): WSI resolution in µm/px.
        bone_mpp (float): Bone mask resolution in µm/px.

    Returns:
        tuple: (x_bone, y_bone) as integer pixel coordinates.
    """
    scale = wsi_mpp / bone_mpp
    return int(round(x_wsi * scale)), int(round(y_wsi * scale))


# ---------------------------------------------------------------------------
# Per-slide computation
# ---------------------------------------------------------------------------

def compute_slide_stats(
    slide_id,
    xml_path,
    bone_tif_path,
    alignment_row,
    bone_base_mpp=0.5,
    target_mpp=4.0,
    distance_bands_um=(20, 40),
    qc1_min_fraction=0.8,
    qc1_max_dist_um=100.0,
    bone_label=2,
):
    """Compute distance-to-bone statistics for all GT nuclei on one slide.

    Steps:
    1. Parse osteoblast and osteocyte dot annotations from the XML file.
    2. Derive WSI pixel resolution from the roi_alignment.csv row.
    3. Select the bone mask pyramid level closest to target_mpp.
    4. Crop the bone mask to the annotated ROI region (efficient: avoids
       computing a full-slide distance transform).
    5. Compute a Euclidean distance transform on the cropped bone mask.
       Each pixel receives the distance (in pixels) to the nearest bone
       pixel (label == 2).
    6. Map each annotation to a position in the crop and sample its distance.
    7. Convert pixel distances to micrometres.
    8. Compute per-cell-type distance percentiles and band counts.
    9. Compute bone area from label-2 pixel count.
    10. Apply QC1: require ≥ qc1_min_fraction of all nuclei within
        qc1_max_dist_um µm of bone.

    Args:
        slide_id (str): Slide identifier.
        xml_path (str or Path): Path to the ASAP XML annotation file.
        bone_tif_path (str or Path): Path to the bone segmentation TIFF.
        alignment_row (dict): Row from roi_alignment.csv for this slide.
        bone_base_mpp (float): Level-0 resolution of bone TIFFs in µm/px.
            Default: 0.5.
        target_mpp (float): Desired working resolution in µm/px for the
            distance computation. Default: 4.0.
        distance_bands_um (tuple of float): Distance thresholds (µm) for
            counting cells.  Default: (20, 40).
        qc1_min_fraction (float): Minimum fraction of nuclei within
            qc1_max_dist_um µm required to pass QC1.  Default: 0.8.
        qc1_max_dist_um (float): Distance threshold (µm) used for the QC1
            fraction calculation.  Default: 100.0.
        bone_label (int): Label value identifying bone pixels in the mask.
            Use 2 for multi-class tissue masks (labels 0–6) or 255 for
            binary bone-only masks (0/255).  Default: 2.

    Returns:
        dict: Per-slide statistics.  Keys include slide_id, n_ob,
            n_ocy, n_total, bone_area_mm2, qc1_pass, and per-band counts
            and distance percentiles for each cell type.

    Raises:
        ValueError: If the bone mask has no bone pixels in the ROI crop.
    """
    # --- Parse annotations ---
    annotations = parse_cell_annotations(xml_path)
    obs  = annotations["osteoblasts"]
    ocys = annotations["osteocytes"]

    # --- Coordinate setup ---
    wsi_mpp = derive_wsi_mpp(alignment_row)

    # Select bone mask level closest to target_mpp
    level_idx, bone_mpp = select_bone_mask_level(
        bone_tif_path, bone_base_mpp, target_mpp
    )
    logger.debug(
        f"  {slide_id}: bone mask level {level_idx}, "
        f"mpp={bone_mpp:.3f} µm/px (target={target_mpp} µm/px)"
    )

    # --- Crop bone mask to ROI region ---
    x0_wsi = alignment_row["x0_wsi"]
    y0_wsi = alignment_row["y0_wsi"]
    x1_wsi = alignment_row["x1_wsi"]
    y1_wsi = alignment_row["y1_wsi"]

    # ROI corners in bone mask pixel space
    bx0, by0 = wsi_to_bone_coords(x0_wsi, y0_wsi, wsi_mpp, bone_mpp)
    bx1, by1 = wsi_to_bone_coords(x1_wsi, y1_wsi, wsi_mpp, bone_mpp)

    # Load full mask at this level and crop
    full_mask = read_bone_mask_level(bone_tif_path, level_idx)
    mask_h, mask_w = full_mask.shape

    # Clamp crop to mask bounds
    bx0 = max(0, bx0);  by0 = max(0, by0)
    bx1 = min(mask_w, bx1);  by1 = min(mask_h, by1)

    if bx1 <= bx0 or by1 <= by0:
        raise ValueError(
            f"{slide_id}: ROI crop is empty after clamping "
            f"(bx0={bx0}, bx1={bx1}, by0={by0}, by1={by1})"
        )

    crop = full_mask[by0:by1, bx0:bx1]
    del full_mask  # release memory

    # --- Bone area ---
    bone_pixels = int(np.sum(crop == bone_label))
    pixel_area_mm2 = (bone_mpp * 1e-3) ** 2  # (µm → mm)²
    bone_area_mm2 = bone_pixels * pixel_area_mm2

    # --- Distance transform ---
    # distance_transform_edt(mask != bone_label) gives the Euclidean distance
    # (in pixels) from each pixel to the nearest bone pixel.
    # Pixels that ARE bone get distance 0.
    dist_px = distance_transform_edt(crop != bone_label)

    def _sample_distances(points):
        """Map a list of WSI-space (x, y) points to distance values (µm)."""
        dists_um = []
        n_oob = 0
        for x_wsi, y_wsi in points:
            bx, by = wsi_to_bone_coords(x_wsi, y_wsi, wsi_mpp, bone_mpp)
            # Position relative to crop origin
            cx = bx - bx0
            cy = by - by0
            if 0 <= cy < crop.shape[0] and 0 <= cx < crop.shape[1]:
                dists_um.append(float(dist_px[cy, cx]) * bone_mpp)
            else:
                n_oob += 1
        if n_oob > 0:
            logger.warning(
                f"  {slide_id}: {n_oob} annotations fell outside the bone "
                "mask crop and were excluded from distance statistics."
            )
        return np.array(dists_um, dtype=np.float64)

    dists_ob  = _sample_distances(obs)
    dists_ocy = _sample_distances(ocys)

    all_points = obs + ocys
    dists_all  = _sample_distances(all_points)

    def _percentiles(arr, pcts=(50, 90, 95)):
        if len(arr) == 0:
            return {p: float("nan") for p in pcts}
        return {p: float(np.percentile(arr, p)) for p in pcts}

    def _count_within(arr, thresholds):
        return {t: int(np.sum(arr <= t)) for t in thresholds}

    # --- QC1 ---
    # n_total counts all annotations in the XML (including any outside the crop).
    # frac_within_100um is computed only over cells that landed inside the crop.
    n_total = len(obs) + len(ocys)
    n_sampled = len(dists_all)
    frac_within_100um = (
        float(np.sum(dists_all <= qc1_max_dist_um) / n_sampled)
        if n_sampled > 0 else float("nan")
    )
    qc1_pass = (n_sampled > 0) and (frac_within_100um >= qc1_min_fraction)

    # --- Assemble result row ---
    pcts_ob  = _percentiles(dists_ob)
    pcts_ocy = _percentiles(dists_ocy)
    pcts_all = _percentiles(dists_all)

    counts_ob  = _count_within(dists_ob,  distance_bands_um)
    counts_ocy = _count_within(dists_ocy, distance_bands_um)
    counts_all = _count_within(dists_all, distance_bands_um)

    record = {
        "slide_id":       slide_id,
        "n_ob":           len(obs),
        "n_ocy":          len(ocys),
        "n_total":        n_total,
        "bone_area_mm2":  round(bone_area_mm2, 6),
        "frac_within_100um": round(frac_within_100um, 4) if not np.isnan(frac_within_100um) else "",
        "qc1_pass":       qc1_pass,
    }

    # Per-cell-type distance percentiles
    for label, pcts in [("ob", pcts_ob), ("ocy", pcts_ocy), ("total", pcts_all)]:
        for pct, val in pcts.items():
            key = f"dist_{label}_p{pct}_um"
            record[key] = "" if np.isnan(val) else round(val, 2)

    # Per-cell-type band counts
    for label, counts in [("ob", counts_ob), ("ocy", counts_ocy), ("total", counts_all)]:
        for band_um, count in counts.items():
            key = f"n_{label}_within_{band_um}um"
            record[key] = count

    return record


# ---------------------------------------------------------------------------
# Slide discovery
# ---------------------------------------------------------------------------

def discover_slides(
    xml_root,
    bone_root,
    roi_alignment,
    xml_suffix=".xml",
    bone_suffix="_bone.tif",
):
    """Find slides ready for distance analysis.

    A slide is included if it has an XML annotation file, a bone mask TIFF,
    AND an entry in roi_alignment (meaning Step 1 completed successfully).

    Expected directory layout:

        xml_root  / slide_id + xml_suffix
        bone_root / slide_id + bone_suffix

    Args:
        xml_root (str or Path): Directory containing ASAP XML annotation files.
        bone_root (str or Path): Directory containing bone segmentation TIFFs
            (output of Step 2).
        roi_alignment (dict): Slide-keyed alignment dict from
            load_roi_alignment().
        xml_suffix (str): XML file extension. Default: ".xml".
        bone_suffix (str): Suffix appended to slide_id for bone mask files.
            Default: "_bone.tif".

    Returns:
        list of dict: Each dict has slide_id, xml_path, bone_tif_path,
            and alignment_row.
    """
    xml_root  = Path(xml_root)
    bone_root = Path(bone_root)

    slides = []
    for xml_file in sorted(xml_root.glob(f"*{xml_suffix}")):
        slide_id = xml_file.stem

        bone_tif = bone_root / f"{slide_id}{bone_suffix}"
        if not bone_tif.exists():
            logger.warning(
                f"[SKIP] {slide_id} — bone mask not found: {bone_tif}"
            )
            continue

        if slide_id not in roi_alignment:
            logger.warning(
                f"[SKIP] {slide_id} — not in roi_alignment.csv "
                "(Step 1 may not have processed this slide)"
            )
            continue

        slides.append({
            "slide_id":      slide_id,
            "xml_path":      xml_file,
            "bone_tif_path": bone_tif,
            "alignment_row": roi_alignment[slide_id],
        })

    logger.info(f"Slides ready for distance analysis: {len(slides)}")
    return slides


# ---------------------------------------------------------------------------
# Main pipeline entry point
# ---------------------------------------------------------------------------

def run_distance_analysis(config):
    """Run bone-proximity distance analysis for all slides in the config.

    For each slide:
    1. Parses GT osteoblast and osteocyte annotations from ASAP XML.
    2. Loads the bone mask at the target resolution and crops to the ROI.
    3. Computes a Euclidean distance transform from bone pixels.
    4. Samples and records the distance of each annotated nucleus to bone.
    5. Applies QC1 flagging and accumulates per-slide statistics.

    Results are written to GT_nucdistmap.csv in output_dir.
    Progress and errors are logged to step3_distance.log.

    Args:
        config (dict): Configuration dictionary from load_config().

    Returns:
        list of dict: One dict per successfully processed slide.
    """
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    # Set up file logging
    log_path = output_dir / "step3_distance.log"
    file_handler = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    file_handler.setFormatter(
        logging.Formatter("%(asctime)s  %(levelname)-8s  %(message)s")
    )
    logging.getLogger().addHandler(file_handler)
    logging.getLogger().setLevel(logging.INFO)

    logger.info("=" * 70)
    logger.info("Step 3 — GT Nucleus Distance Mapping")
    logger.info(f"Python    {sys.version}")
    logger.info(f"Platform  {platform.platform()}")
    logger.info(f"numpy     {np.__version__}")
    logger.info(f"tifffile  {tifffile.__version__}")
    import scipy
    logger.info(f"scipy     {scipy.__version__}")
    logger.info("=" * 70)

    # Load roi_alignment.csv from Step 1
    roi_alignment = load_roi_alignment(config["roi_alignment_csv"])

    # Find slides to process
    slides = discover_slides(
        xml_root      = config["xml_root"],
        bone_root     = config["bone_root"],
        roi_alignment = roi_alignment,
        xml_suffix    = config.get("xml_suffix",  ".xml"),
        bone_suffix   = config.get("bone_suffix", "_bone.tif"),
    )

    # Processing parameters
    bone_base_mpp     = config.get("bone_base_mpp",     0.5)
    target_mpp        = config.get("target_mpp",        4.0)
    distance_bands_um = config.get("distance_bands_um", [20, 40])
    qc1_min_fraction  = config.get("qc1_min_fraction",  0.8)
    qc1_max_dist_um   = config.get("qc1_max_dist_um",   100.0)
    bone_label        = config.get("bone_label",        2)

    records = []
    n_failed = 0

    for i, slide in enumerate(slides, start=1):
        slide_id = slide["slide_id"]
        logger.info(f"[{i}/{len(slides)}] {slide_id}")

        try:
            record = compute_slide_stats(
                slide_id         = slide_id,
                xml_path         = slide["xml_path"],
                bone_tif_path    = slide["bone_tif_path"],
                alignment_row    = slide["alignment_row"],
                bone_base_mpp    = bone_base_mpp,
                target_mpp       = target_mpp,
                distance_bands_um = distance_bands_um,
                qc1_min_fraction = qc1_min_fraction,
                qc1_max_dist_um  = qc1_max_dist_um,
                bone_label       = bone_label,
            )
            records.append(record)
            logger.info(
                f"  [OK] n_ob={record['n_ob']}, n_ocy={record['n_ocy']}, "
                f"bone_area={record['bone_area_mm2']:.4f} mm², "
                f"qc1={'PASS' if record['qc1_pass'] else 'FAIL'}"
            )
        except Exception as exc:
            logger.error(f"  [FAIL] {slide_id}: {exc}", exc_info=True)
            n_failed += 1

    # Write output CSV
    if records:
        csv_path = output_dir / "GT_nucdistmap.csv"
        fieldnames = list(records[0].keys())
        with open(csv_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(records)
        logger.info(f"Written: {csv_path}  ({len(records)} rows)")
    else:
        logger.warning("No records produced. GT_nucdistmap.csv was not written.")

    logger.info("=" * 70)
    logger.info(
        f"Finished. Processed: {len(records)}, Failed: {n_failed}, "
        f"QC1 passed: {sum(1 for r in records if r['qc1_pass'])}"
    )

    return records
