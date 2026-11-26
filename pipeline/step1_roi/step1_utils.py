"""
step1_utils.py
==============
Utility functions for Step 1 of the OsteoVision pipeline.

Step 1 has two halves:

  1. **ROI mask generation** — rasterise the ASAP XML ROI annotation
     into a pyramidal TIFF using ``wholeslidedata.write_mask``. Entry
     point: :func:`generate_roi_mask`. The CLI wrapper at
     ``tools/make_roi_mask.py`` is a thin argparse layer over this
     function; the HPC scripts ``examples/slurm/step1_roi_mask.sh`` and
     ``paper/cluster_jobs/step1/02_run_roi_mask_full.sh``
     currently keep their own HEREDOC (they target the legacy
     ``an older analysis`` container, whose wholeslidedata predates
     0.0.15's ``write_mask`` signature change).
  2. **Alignment** — compute the WSI ↔ ROI-mask coordinate transform
     written to ``roi_alignment.csv``. Entry point:
     :func:`run_alignment` (and the per-slide helper
     :func:`compute_alignment_for_slide`).

Both halves read the same ASAP XML and ROI-mask TIFF files, but only
the alignment half needs OpenSlide and tifffile; the mask-generation
half goes through ASAP / wholeslidedata, which are imported lazily so
this module still loads on workstations that lack them.

This module computes the spatial mapping between ASAP XML annotation
coordinates (whole-slide image / WSI space) and the pixel coordinates
of the ROI mask TIFFs made in Step 1 (generate_roi_mask). The resulting alignment
parameters are written to roi_alignment.csv, which is consumed by all
downstream steps.

The canonical coordinate transform (Mapping B) is defined as:

    x_mask = x0_mask + (x_wsi - x0_wsi) * scale_x
    y_mask = y0_mask + (y_wsi - y0_wsi) * scale_y

Where:
    (x_wsi, y_wsi)   -- point in WSI level-0 pixel coordinates
    (x_mask, y_mask) -- corresponding pixel in the ROI mask at the
                        working pyramid level
    x0_wsi, y0_wsi   -- top-left corner of the ROI rectangle (WSI space)
    x0_mask, y0_mask -- top-left corner of the ROI nonzero region (mask space)
    scale_x, scale_y -- scaling factors converting WSI pixels to mask pixels

All input coordinates (ASAP XML annotations, HoVer-Net output JSON)
are in WSI level-0 pixel units. To convert to physical distances in
micrometres, multiply by the scanner's microns-per-pixel (MPP) value.
MPP is 0.24 µm/px for the scanner used in this study; read it from the
WSI file via OpenSlide for full generality.
"""

import csv
import importlib
import logging
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import openslide
import tifffile
import yaml


# ---------------------------------------------------------------------------
# Configuration loading
# ---------------------------------------------------------------------------

def load_config(config_path):
    """
    Load the pipeline configuration from a YAML file.

    Args:
        config_path (str or Path): Path to the config.yaml file.

    Returns:
        dict: Configuration parameters as a Python dictionary.

    Raises:
        FileNotFoundError: If the config file does not exist.
        yaml.YAMLError: If the file is not valid YAML.
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(
            f"Configuration file not found: {config_path}\n"
            "Copy config_template.yaml to a new file, fill in your paths, "
            "and update config_path in the first notebook cell."
        )
    with open(config_path) as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# XML parsing
# ---------------------------------------------------------------------------

def parse_roi_from_xml(xml_path):
    """
    Extract the ROI bounding rectangle from an ASAP annotation XML file.

    ASAP annotation files may contain multiple annotation types (dots for
    osteocytes/osteoblasts, polygons for osteoclasts, rectangles for grid
    overlays, etc.).  This function locates the single Rectangle whose
    PartOfGroup is "ROI" (case-insensitive) and returns its axis-aligned
    bounds, ignoring all other annotations.

    The coordinates are in WSI level-0 pixel space — the same coordinate
    system used by ASAP dot annotations and HoVer-Net output JSON files.

    Args:
        xml_path (str or Path): Path to the ASAP .xml annotation file.

    Returns:
        tuple: (x0, y0, x1, y1) as floats — left, top, right, bottom
               edges of the ROI rectangle in WSI level-0 pixels.

    Raises:
        ValueError: If no ROI rectangle is found in the file, or if the
                    rectangle contains fewer than 2 coordinate points.
    """
    tree = ET.parse(str(xml_path))
    root = tree.getroot()

    roi_annotation = None
    for ann in root.findall(".//Annotation"):
        # Only consider rectangle-type annotations whose group is "ROI"
        if ann.get("Type") != "Rectangle":
            continue
        # PartOfGroup is case-insensitive; other rectangles (e.g. "grid overlay")
        # are ignored so that mixed annotation files work correctly.
        group = (ann.get("PartOfGroup") or "").lower()
        if group == "roi":
            roi_annotation = ann
            break

    if roi_annotation is None:
        raise ValueError(
            f"No ROI rectangle found in: {xml_path}\n"
            "Expected an Annotation with Type='Rectangle' and "
            "PartOfGroup='ROI' (case-insensitive)."
        )

    coords = roi_annotation.findall(".//Coordinate")
    if len(coords) < 2:
        raise ValueError(
            f"ROI rectangle in {xml_path} has fewer than 2 coordinate points "
            f"({len(coords)} found); at least 2 are required to define a bounding box."
        )

    xs = [float(c.get("X")) for c in coords]
    ys = [float(c.get("Y")) for c in coords]

    return min(xs), min(ys), max(xs), max(ys)


# ---------------------------------------------------------------------------
# Mask pyramid helpers
# ---------------------------------------------------------------------------

def _get_mask_level_shapes(mask_tif_path):
    """
    Return the (height, width) of each pyramid level in a TIFF mask file.

    Tries the tifffile series API first (recommended for pyramidal TIFFs
    such as those written by ASAP or WholeSlideMaskWriter), then falls
    back to reading individual pages if the series API is unavailable.

    Args:
        mask_tif_path (str or Path): Path to the pyramidal TIFF mask file.

    Returns:
        list of tuple: [(height_0, width_0), (height_1, width_1), ...]
                       one entry per pyramid level, finest to coarsest.
    """
    with tifffile.TiffFile(str(mask_tif_path)) as tif:
        # Prefer the modern series-based pyramid API (tifffile >= 2021).
        # Only trust it when the series genuinely has multiple levels — a
        # flat multi-page TIFF can produce several single-level series, which
        # would cause us to return only the first level's shape.
        try:
            series = tif.series[0]
            if len(series.levels) > 1:
                return [
                    (int(lvl.shape[-2]), int(lvl.shape[-1]))
                    for lvl in series.levels
                ]
        except (IndexError, AttributeError):
            pass

        # Fallback: treat each IFD (page) as one pyramid level.
        # Works for flat multi-page TIFFs where each page is a separate level.
        # For tiled TIFFs, page.shape gives the full level dimensions,
        # not the individual tile dimensions.
        shapes = []
        for page in tif.pages:
            s = page.shape
            if len(s) >= 2:
                shapes.append((int(s[0]), int(s[1])))
        return shapes


def _read_mask_level(mask_tif_path, level_index):
    """
    Read one pyramid level from a TIFF mask file as a 2-D NumPy array.

    Args:
        mask_tif_path (str or Path): Path to the pyramidal TIFF mask file.
        level_index (int): 0-based index of the pyramid level to read
                           (0 = finest / highest resolution).

    Returns:
        np.ndarray: 2-D integer array of shape (height, width) containing
                    the pixel label values at the selected pyramid level.
    """
    with tifffile.TiffFile(str(mask_tif_path)) as tif:
        try:
            arr = tif.series[0].levels[level_index].asarray()
        except (IndexError, AttributeError):
            arr = tif.pages[level_index].asarray()

    # Squeeze to 2-D if an extra singleton channel dimension is present
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[:, :, 0]

    return arr


def select_mask_level(mask_tif_path, wsi_path, target_mpp):
    """
    Select the pyramid level in a TIFF mask closest to a target resolution.

    The ROI mask TIFFs are multi-resolution pyramids. This function
    identifies which level is closest to the desired resolution in
    micrometres per pixel (µm/px).

    The effective resolution of each mask level is estimated from the
    whole-slide image base resolution:

        mpp_at_level_k = wsi_mpp * (wsi_level0_width / mask_level_k_width)

    This formula is valid because the mask covers the same physical region
    as the WSI at level 0, so the ratio of widths gives the downsampling
    factor, which converts base mpp to level mpp.

    Args:
        mask_tif_path (str or Path): Path to the pyramidal TIFF mask file.
        wsi_path (str or Path): Path to the corresponding WSI (.mrxs etc.),
            used to read the base microns-per-pixel via OpenSlide.
        target_mpp (float): Desired resolution in µm/px (recommended: 4.0).
            A value around 4 µm/px is coarse enough for fast computation
            while preserving cell-scale spatial detail.

    Returns:
        tuple: (level_index, actual_mpp)
               level_index -- 0-based index of the selected pyramid level
               actual_mpp  -- effective resolution at that level (µm/px)

    Raises:
        RuntimeError: If the WSI cannot be opened or lacks mpp metadata.
        ValueError: If the mask TIFF contains no readable pyramid levels.
    """
    # Read WSI base microns-per-pixel and level-0 pixel width via OpenSlide
    try:
        wsi = openslide.OpenSlide(str(wsi_path))
        wsi_mpp = float(wsi.properties.get("openslide.mpp-x", 0))
        wsi_w0 = wsi.dimensions[0]  # full-resolution width in pixels
        wsi.close()
    except Exception as exc:
        raise RuntimeError(
            f"Could not open WSI {wsi_path}: {exc}\n"
            "Check that the file exists and is a valid whole-slide image."
        )

    if wsi_mpp <= 0:
        raise RuntimeError(
            f"WSI {wsi_path} does not contain 'openslide.mpp-x' metadata. "
            "Cannot compute mask resolution. Ensure the WSI file is valid."
        )

    # Get (height, width) for each pyramid level in the mask
    level_shapes = _get_mask_level_shapes(mask_tif_path)
    if not level_shapes:
        raise ValueError(
            f"No readable pyramid levels found in mask: {mask_tif_path}"
        )

    # Compute effective µm/px for each level and find the closest to target
    mpps = [wsi_mpp * (wsi_w0 / shape[1]) for shape in level_shapes]
    best_idx = int(np.argmin([abs(m - target_mpp) for m in mpps]))

    return best_idx, mpps[best_idx]


# ---------------------------------------------------------------------------
# Nonzero bounding box
# ---------------------------------------------------------------------------

def get_mask_nonzero_bbox(mask_tif_path, level_index):
    """
    Find the bounding box of the foreground region in a mask pyramid level.

    The ROI mask is 0 outside the region of interest and non-zero inside.
    This function finds the smallest axis-aligned rectangle that contains
    all non-zero pixels, identifying the pixel location of the ROI within
    the mask image at the selected resolution level.

    Args:
        mask_tif_path (str or Path): Path to the pyramidal TIFF mask file.
        level_index (int): Pyramid level to read (as returned by
                           select_mask_level).

    Returns:
        tuple: (x0, y0, x1, y1, width, height)
               x0, y0 -- pixel column and row of the top-left corner
               x1, y1 -- pixel column and row of the bottom-right corner
               width  -- x1 - x0 (in mask pixels)
               height -- y1 - y0 (in mask pixels)

    Raises:
        ValueError: If the selected level contains no non-zero pixels,
                    which would indicate a corrupted or empty mask file.
    """
    mask_arr = _read_mask_level(mask_tif_path, level_index)

    nonzero_rows, nonzero_cols = np.where(mask_arr > 0)

    if len(nonzero_cols) == 0:
        raise ValueError(
            f"Mask level {level_index} in {mask_tif_path} contains no "
            "non-zero pixels. The mask may be empty or the wrong level "
            "was selected."
        )

    x0 = int(np.min(nonzero_cols))
    x1 = int(np.max(nonzero_cols))
    y0 = int(np.min(nonzero_rows))
    y1 = int(np.max(nonzero_rows))

    return x0, y0, x1, y1, x1 - x0, y1 - y0


# ---------------------------------------------------------------------------
# Per-slide alignment
# ---------------------------------------------------------------------------

def compute_alignment_for_slide(slide_id, xml_path, mask_tif_path,
                                wsi_path, target_mpp):
    """
    Compute the full ROI alignment record for a single slide.

    This is the core computation of Step 1. It produces all parameters
    needed to apply Mapping B — the canonical coordinate transform used
    throughout the OsteoVision pipeline:

        x_mask = x0_mask + (x_wsi - x0_wsi) * scale_x
        y_mask = y0_mask + (y_wsi - y0_wsi) * scale_y

    The four steps are:
        1. Parse the ROI rectangle from the XML annotation to get bounds
           in WSI level-0 pixel coordinates.
        2. Select the mask pyramid level closest to target_mpp.
        3. Find the nonzero bounding box of the ROI within that level,
           giving the mask-space anchor point (x0_mask, y0_mask).
        4. Compute scale factors from the ratio of mask pixels to WSI pixels
           across the ROI.

    Args:
        slide_id (str): Unique slide identifier (e.g. 'BONE_0247').
        xml_path (str or Path): Path to the ASAP XML annotation file.
        mask_tif_path (str or Path): Path to the ROI mask TIFF pyramid.
        wsi_path (str or Path): Path to the whole-slide image file.
        target_mpp (float): Target mask resolution in µm/px (default: 4.0).

    Returns:
        dict: Alignment record with the following keys:
            slide_id        -- slide identifier
            x0_wsi          -- ROI left edge in WSI level-0 pixels
            y0_wsi          -- ROI top edge in WSI level-0 pixels
            x1_wsi          -- ROI right edge in WSI level-0 pixels
            y1_wsi          -- ROI bottom edge in WSI level-0 pixels
            x0_mask         -- ROI left edge in mask pixels (nonzero bbox)
            y0_mask         -- ROI top edge in mask pixels (nonzero bbox)
            scale_x         -- WSI-to-mask x scaling factor
            scale_y         -- WSI-to-mask y scaling factor
            mask_width      -- width of the ROI nonzero region in mask pixels
            mask_height     -- height of the ROI nonzero region in mask pixels
            mask_page_index -- pyramid level index selected
            mask_mpp        -- effective resolution of selected level (µm/px)

    Raises:
        ValueError: If the ROI rectangle is missing or has zero/negative size.
        RuntimeError: If the WSI cannot be opened or lacks mpp metadata.
    """
    # Step 1: Get ROI bounds in WSI coordinate space
    x0_wsi, y0_wsi, x1_wsi, y1_wsi = parse_roi_from_xml(xml_path)

    roi_w = x1_wsi - x0_wsi
    roi_h = y1_wsi - y0_wsi

    if roi_w <= 0 or roi_h <= 0:
        raise ValueError(
            f"ROI in {xml_path} has zero or negative dimensions "
            f"(width={roi_w:.1f} px, height={roi_h:.1f} px). "
            "Check the annotation file."
        )

    # Step 2: Select the mask pyramid level closest to target_mpp
    page_idx, actual_mpp = select_mask_level(mask_tif_path, wsi_path,
                                             target_mpp)

    # Step 3: Find the nonzero bounding box in the selected mask level
    x0_mask, y0_mask, x1_mask, y1_mask, mask_w, mask_h = \
        get_mask_nonzero_bbox(mask_tif_path, page_idx)

    # Step 4: Compute scale factors
    # scale_x converts a distance in WSI pixels (along x) to mask pixels.
    # Derived from the ratio of the ROI extent in each coordinate system.
    scale_x = mask_w / roi_w
    scale_y = mask_h / roi_h

    return {
        "slide_id":        slide_id,
        "x0_wsi":          x0_wsi,
        "y0_wsi":          y0_wsi,
        "x1_wsi":          x1_wsi,
        "y1_wsi":          y1_wsi,
        "x0_mask":         x0_mask,
        "y0_mask":         y0_mask,
        "scale_x":         round(scale_x, 6),
        "scale_y":         round(scale_y, 6),
        "mask_width":      mask_w,
        "mask_height":     mask_h,
        "mask_page_index": page_idx,
        "mask_mpp":        round(actual_mpp, 4),
    }


# ---------------------------------------------------------------------------
# Slide discovery
# ---------------------------------------------------------------------------

def discover_slides(xml_root, mask_root, wsi_root,
                    xml_suffix=".xml", mask_suffix="_roi_mask.tif",
                    wsi_suffix=".mrxs"):
    """
    Find all slides that have matching XML annotation, ROI mask, and WSI files.

    Scans the annotation directory for XML files and verifies that each
    slide also has a corresponding ROI mask TIFF and WSI file. Slides
    missing any required file are logged as warnings and skipped.

    Expected directory layout:

        xml_root  / slide_id + xml_suffix
        mask_root / slide_id + mask_suffix
        wsi_root  / slide_id / slide_id + wsi_suffix

    The WSI lives inside a per-slide subdirectory (as for the
    3DHISTECH MIRAX .mrxs format, where each slide has a folder of the same name containing
    the .mrxs file and its companion data folder).

    Args:
        xml_root (str or Path): Directory containing ASAP XML annotation files.
        mask_root (str or Path): Directory containing ROI mask TIFF files.
        wsi_root (str or Path): Root directory for WSI files. Each slide has a
            subdirectory named after the slide_id containing the .mrxs file.
        xml_suffix (str): File extension for annotation files (default: '.xml').
        mask_suffix (str): Suffix appended to slide_id for ROI mask files
                           (default: '_roi_mask.tif').
        wsi_suffix (str): File extension for WSI files (default: '.mrxs').

    Returns:
        list of dict: One entry per valid slide, each with keys:
            slide_id, xml_path, mask_tif_path, wsi_path.
    """
    xml_root  = Path(xml_root)
    mask_root = Path(mask_root)
    wsi_root  = Path(wsi_root)

    slides = []

    for xml_file in sorted(xml_root.glob(f"*{xml_suffix}")):
        slide_id = xml_file.stem

        mask_path = mask_root / f"{slide_id}{mask_suffix}"
        # WSI lives in a per-slide subdirectory: wsi_root/slide_id/slide_id.mrxs
        wsi_path  = wsi_root / slide_id / f"{slide_id}{wsi_suffix}"

        missing = []
        if not mask_path.exists():
            missing.append(f"ROI mask: {mask_path}")
        if not wsi_path.exists():
            missing.append(f"WSI: {wsi_path}")

        if missing:
            logging.warning(
                f"Skipping {slide_id}: missing — {'; '.join(missing)}"
            )
            continue

        slides.append({
            "slide_id":      slide_id,
            "xml_path":      str(xml_file),
            "mask_tif_path": str(mask_path),
            "wsi_path":      str(wsi_path),
        })

    return slides


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run_alignment(config):
    """
    Process all slides and write roi_alignment.csv.

    This is the main function called by the Step 1 notebook. It:
        1. Sets up logging to the console and to step1_roi.log.
        2. Discovers all slides with valid XML, ROI mask, and WSI files.
        3. Computes alignment parameters for each slide.
        4. Writes all records to roi_alignment.csv in the output directory.

    Any slide that fails (e.g. missing ROI rectangle, corrupted mask) is
    logged as an error and skipped; processing continues for remaining slides.

    Args:
        config (dict): Configuration dictionary from load_config(). Required
            keys: xml_root, mask_root, wsi_root, output_dir.
            Optional keys (with defaults): target_mpp (4.0), xml_suffix
            ('.xml'), mask_suffix ('_roi_mask.tif'), wsi_suffix ('.mrxs').

    Returns:
        list of dict: Alignment records for all successfully processed slides.
    """
    # ---- output directory and logging ----------------------------------------
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "step1_roi.log"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)s  %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(str(log_path), mode="w"),
        ],
        force=True,
    )

    logging.info("=" * 60)
    logging.info("Step 1: ROI Alignment — OsteoVision Pipeline")
    logging.info("=" * 60)

    # Log software versions for reproducibility
    for pkg_name in ("numpy", "tifffile", "openslide", "yaml"):
        try:
            mod = importlib.import_module(pkg_name)
            ver = getattr(mod, "__version__", "unknown")
        except ImportError:
            ver = "not installed"
        logging.info(f"  {pkg_name}: {ver}")
    logging.info(f"  Python: {sys.version.split()[0]}")
    logging.info("")

    # ---- discover slides -------------------------------------------------------
    slides = discover_slides(
        xml_root    = config["xml_root"],
        mask_root   = config["mask_root"],
        wsi_root    = config["wsi_root"],
        xml_suffix  = config.get("xml_suffix",  ".xml"),
        mask_suffix = config.get("mask_suffix", "_roi_mask.tif"),
        wsi_suffix  = config.get("wsi_suffix",  ".mrxs"),
    )
    logging.info(f"Found {len(slides)} slides with all required input files.\n")

    # ---- process each slide ---------------------------------------------------
    target_mpp = float(config.get("target_mpp", 4.0))
    records    = []
    n_failed   = 0

    for i, slide in enumerate(slides):
        slide_id = slide["slide_id"]
        try:
            record = compute_alignment_for_slide(
                slide_id      = slide_id,
                xml_path      = slide["xml_path"],
                mask_tif_path = slide["mask_tif_path"],
                wsi_path      = slide["wsi_path"],
                target_mpp    = target_mpp,
            )
            records.append(record)
            logging.info(
                f"[{i+1:3d}/{len(slides)}] {slide_id}  "
                f"scale=({record['scale_x']:.4f}, {record['scale_y']:.4f})  "
                f"mpp={record['mask_mpp']:.2f} µm/px  "
                f"page={record['mask_page_index']}"
            )
        except Exception as exc:
            n_failed += 1
            logging.error(
                f"[{i+1:3d}/{len(slides)}] FAILED {slide_id}: {exc}"
            )

    # ---- write CSV ------------------------------------------------------------
    csv_path = output_dir / "roi_alignment.csv"
    if records:
        fieldnames = list(records[0].keys())
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(records)
        logging.info(f"\nWrote {len(records)} records to {csv_path}")
    else:
        logging.warning("No records written — all slides failed.")

    logging.info(
        f"\nSummary: {len(records)} succeeded, {n_failed} failed "
        f"out of {len(slides)} slides."
    )
    logging.info(f"Full log saved to: {log_path}")

    return records


# ---------------------------------------------------------------------------
# ROI mask generation (the second half of Step 1)
# ---------------------------------------------------------------------------
#
# Everything below this line covers rasterising an ASAP XML ROI annotation
# into a pyramidal TIFF ``_roi_mask.tif``. The CLI entry point in
# ``tools/make_roi_mask.py`` is a thin wrapper over
# :func:`generate_roi_mask`.

# Standard spacing ladder supported by the ASAP and wholeslidedata pyramidal writers.
# ``"auto"`` picks the closest entry to the WSI's native level-0 spacing.
STANDARD_SPACINGS_UM = [0.25, 0.5, 1, 2, 4, 8, 16, 32, 64]

# ASAP annotation types that rasterise cleanly via wholeslidedata.
# Dots (cell centroids), Measurements, and other non-polygon types are
# filtered out before the writer ever sees them; ``Rectangle`` is rewritten
# to ``Polygon`` because wholeslidedata's XML reader handles only the
# latter.
POLYGON_TYPES = {"Polygon", "Rectangle", "Spline"}


def _import_shapely_shim():
    """Monkey-patch shapely 2.x for wholeslidedata 0.0.15 compatibility.

    wholeslidedata 0.0.15's annotation parser calls
    ``shapely.geometry.Polygon(coordinates=...)``, a kwarg shapely 2.x
    removed. The shim module lives at ``tools/_shapely2_shim.py`` and
    is a no-op on shapely 1.x. Called internally by
    :func:`generate_roi_mask` before the lazy wholeslidedata import.

    No arguments, no return value. Silently continues if the shim module
    cannot be located — wholeslidedata will then raise its own error if
    the runtime really is on an incompatible shapely.
    """
    import sys as _sys
    scripts_dir = (Path(__file__).resolve().parents[2] / "tools/_shapely2_shim.py").parent
    if str(scripts_dir) not in _sys.path:
        _sys.path.insert(0, str(scripts_dir))
    try:
        import _shapely2_shim  # noqa: F401
    except ImportError:
        pass


def filter_xml_to_roi_polygons(src_xml, dst_xml, label_map):
    """Strip an ASAP XML file to ROI polygons/rectangles only.

    Real ASAP annotation files typically contain a mix of:
      - ``Dot`` annotations (cell centroids),
      - ``Measurement`` annotations (ruler overlays),
      - ``Polygon``/``Rectangle``/``Spline`` annotations in various groups.

    wholeslidedata's parser rejects the first two types, so this helper
    writes a filtered copy containing only annotations whose
    ``PartOfGroup`` matches an entry in ``label_map`` (case-insensitive)
    AND whose ``Type`` is in :data:`POLYGON_TYPES`. ``Rectangle`` is
    rewritten to ``Polygon`` because wholeslidedata's XML reader handles
    only polygons.

    Args:
        src_xml (str or Path): Input ASAP XML file.
        dst_xml (str or Path): Path to write the filtered copy. Overwrites
            any existing file.
        label_map (dict): Mapping from ASAP group name -> integer label.
            Only the keys are used here (to identify which groups are the
            ROI); the integer values matter only to wholeslidedata later.

    Returns:
        int: Number of annotations kept in ``dst_xml``.

    Raises:
        ValueError: If ``src_xml`` is not a valid ASAP XML (no
            ``<Annotations>`` element), or if no ROI annotations matching
            ``label_map`` survive the filter.
    """
    tree = ET.parse(str(src_xml))
    root = tree.getroot()
    annotations_el = root.find(".//Annotations")
    if annotations_el is None:
        raise ValueError(
            f"No <Annotations> element in {src_xml}; not a valid ASAP XML."
        )

    roi_groups = {k.lower() for k in label_map}
    to_remove = []
    for ann in annotations_el.findall("Annotation"):
        group = (ann.get("PartOfGroup") or "").lower()
        atype = ann.get("Type", "")
        if group not in roi_groups or atype not in POLYGON_TYPES:
            to_remove.append(ann)
        elif atype == "Rectangle":
            # wholeslidedata's XML reader handles Polygon; convert
            # Rectangle into the equivalent Polygon so both are accepted.
            ann.set("Type", "Polygon")
    for ann in to_remove:
        annotations_el.remove(ann)

    kept = len(annotations_el.findall("Annotation"))
    if kept == 0:
        raise ValueError(
            f"No ROI annotations found in {src_xml} "
            f"(looked for group(s): {sorted(roi_groups)}). "
            "Draw a rectangle in ASAP, set its group to 'ROI', and save."
        )

    tree.write(str(dst_xml))
    return kept


def resolve_spacing(spacing_arg, native_spacing):
    """Convert a user-facing spacing value into a numeric µm/px.

    Args:
        spacing_arg: Either the literal string ``"auto"`` (pick the
            closest entry from :data:`STANDARD_SPACINGS_UM` to
            ``native_spacing``) or any value accepted by ``float(...)``.
        native_spacing (float): The WSI's native level-0 spacing in µm/px,
            used only when ``spacing_arg == "auto"``.

    Returns:
        float: The resolved spacing in µm/px.

    Raises:
        ValueError: If ``spacing_arg`` is neither ``"auto"`` nor a number.
    """
    if spacing_arg == "auto":
        return float(
            min(STANDARD_SPACINGS_UM,
                key=lambda s: abs(s - native_spacing))
        )
    try:
        return float(spacing_arg)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"spacing must be 'auto' or a number, got {spacing_arg!r}"
        ) from exc


def _build_roi_label_map(group_name):
    """Return a case-variant label map for a single ROI group name.

    wholeslidedata does case-sensitive group matching, so every reasonable
    case variant of the user-specified group name is mapped to label 1.
    ``Polygon`` annotations in any of those variants will rasterise to
    foreground; everything else is filtered out by
    :func:`filter_xml_to_roi_polygons` before the writer runs.

    Args:
        group_name (str): The ``PartOfGroup`` value the user expects
            (e.g. ``"ROI"``). Only used to generate case variants.

    Returns:
        dict: ``{group_name: 1, group_name.lower(): 1,
                 group_name.upper(): 1, group_name.capitalize(): 1}``.
    """
    return {
        group_name: 1,
        group_name.lower(): 1,
        group_name.upper(): 1,
        group_name.capitalize(): 1,
    }


def generate_roi_mask(
    slide,
    annotation,
    output,
    spacing="auto",
    roi_group="ROI",
    cleanup_filtered_xml=True,
):
    """Rasterise an ASAP ROI annotation into a pyramidal TIFF mask.

    This is the library-level entry point for Step 1's mask generation
    half. The CLI at ``tools/make_roi_mask.py`` is a thin argparse
    layer over this function.

    The heavy lifting is done by
    ``wholeslidedata.accessories.asap.imagewriter.write_mask`` (older
    wholeslidedata installs expose the same writer at the legacy
    ``interoperability.asap.imagewriter`` path; we try both). wholeslidedata
    delegates to ASAP's TIFF writer so the output is guaranteed
    ASAP-readable. Masks written by generic ``tifffile`` writers cannot
    be re-opened by ASAP, so the dedicated ASAP writer must be used here.

    Args:
        slide (str or Path): Path to the WSI file (``.mrxs`` / ``.ndpi``
            / ``.svs`` / ``.tif``). For MRXS the sidecar directory next
            to the ``.mrxs`` file must also exist — OpenSlide reads pixel
            data from it.
        annotation (str or Path): ASAP XML annotation file containing
            the ROI polygon(s).
        output (str or Path): Destination pyramidal TIFF path. The parent
            directory is created if missing.
        spacing: Output mask spacing in µm/px. Either ``"auto"`` (pick
            the closest entry from :data:`STANDARD_SPACINGS_UM` to the
            WSI's native level-0 spacing — the recommended default) or a
            number.
        roi_group (str): ``PartOfGroup`` name to rasterise
            (case-insensitive). Defaults to ``"ROI"``.
        cleanup_filtered_xml (bool): If True (default), delete the
            intermediate filtered XML file after the mask is written.
            Set False if you want to inspect which polygons were kept.

    Returns:
        Path: The resolved absolute path of the written mask.

    Raises:
        FileNotFoundError: If the slide or annotation file is missing,
            or if an MRXS sidecar directory is missing.
        ValueError: Propagated from :func:`filter_xml_to_roi_polygons`
            when no matching ROI annotations are present, and from
            :func:`resolve_spacing` for a bad spacing argument.
        RuntimeError: If wholeslidedata reports success but no output
            file materialises (defensive guard — should never happen in
            practice on a healthy install).
    """
    slide = Path(slide)
    annotation = Path(annotation)
    output = Path(output)

    if not slide.is_file():
        raise FileNotFoundError(f"Slide not found: {slide}")
    if not annotation.is_file():
        raise FileNotFoundError(f"Annotation not found: {annotation}")
    if slide.suffix.lower() == ".mrxs":
        sidecar = slide.with_suffix("")
        if not sidecar.is_dir():
            raise FileNotFoundError(
                f"MRXS sidecar directory missing: {sidecar}\n"
                "The scanner produces a folder next to the .mrxs file "
                "containing the tile data. Both must be present."
            )
    output.parent.mkdir(parents=True, exist_ok=True)

    # Lazy imports so this module can be loaded in environments that lack
    # wholeslidedata / ASAP (e.g. notebook-test workstations). The shapely
    # shim MUST run before any wholeslidedata import — wholeslidedata
    # 0.0.15 calls Polygon(coordinates=...) at parse time.
    _import_shapely_shim()
    from wholeslidedata.annotation.wholeslideannotation import (
        WholeSlideAnnotation,
    )
    from wholeslidedata.image.wholeslideimage import WholeSlideImage
    try:
        from wholeslidedata.accessories.asap.imagewriter import write_mask
    except ImportError:  # pragma: no cover — fallback for older wholeslidedata
        from wholeslidedata.interoperability.asap.imagewriter import write_mask

    slide_id = slide.stem
    label_map = _build_roi_label_map(roi_group)

    # Filter the annotation XML into a sibling of the output mask. The
    # filtered file is small; keeping it next to the mask keeps the
    # write_mask output-path derivation (see below) local and simplifies
    # cleanup.
    filtered_xml = output.with_suffix(".filtered.xml")
    n_kept = filter_xml_to_roi_polygons(annotation, filtered_xml, label_map)

    wsi = WholeSlideImage(str(slide), backend="asap")
    native_spacing = float(wsi.spacings[0])
    wsa = WholeSlideAnnotation(str(filtered_xml), labels=label_map)
    target_spacing = resolve_spacing(spacing, native_spacing)

    # wholeslidedata 0.0.15's write_mask derives its output path from
    # ``wsa.path`` by string-replacing ``.xml`` with ``suffix`` — there
    # is no separate output_folder kwarg. (Earlier 0.0.x releases had
    # one; git history carries the details.) We mirror that derivation
    # here so we can verify the file materialised and rename it to the
    # caller's requested output path.
    staging_suffix = f".__staging_{slide_id}_roi_mask.tif"
    staged = Path(str(filtered_xml).replace(".xml", staging_suffix))
    write_mask(
        wsi=wsi,
        wsa=wsa,
        spacing=target_spacing,
        suffix=staging_suffix,
    )
    if not staged.is_file():
        raise RuntimeError(
            f"write_mask reported success but produced no file at {staged}. "
            "Check the container logs for ASAP errors."
        )
    staged.replace(output)

    if cleanup_filtered_xml:
        try:
            filtered_xml.unlink()
        except OSError:
            pass

    _report = (
        f"[step1] {slide_id}: kept {n_kept} ROI annotation(s), "
        f"output spacing = {target_spacing} µm/px "
        f"(native {native_spacing:.4f} µm/px), wrote {output.name} "
        f"({output.stat().st_size / (1024 * 1024):.1f} MB)"
    )
    logging.getLogger(__name__).info(_report)

    return output
