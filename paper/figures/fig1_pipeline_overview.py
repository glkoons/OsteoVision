"""Figure 1: OsteoVision pipeline overview, nine panels in three rows.

Rebuilt 2026-10 for a reader who is a bone researcher rather than a
computer scientist (author decision of 2026-10-09). The figure follows one
hematoxylin and eosin (H&E) whole-slide image from input to output:

    row 1, input:     A whole-slide image  B region (wide)     C detail field
    row 2, pipeline:  D bone mask (step 2) E detections (3)    F classification (5)
    row 3, output:    G expert annotation  H OsteoVision output I quantification

A shows the region of interest (ROI) with a border; its black box is the
region of B, whose box is the detail field of C. Dashed lines join each
box to its enlarged panel (A to B, B to C, D to E). D shows the bone mask
and the inference zone edge (40 µm into marrow) on the same region as B; E to H show the detail
field. G sits in a dashed box marking it as part of this study (training
and validation), not something a user supplies. Each row has its own key
at the right, listing only that row's symbols. Arrows join the rows.

Design rules this script implements:

* **Physical size first.** The figure is declared at exactly 190 mm wide
  and every text size is a literal point size at that width.
  ``bbox_inches="tight"`` is deliberately NOT used, because it silently
  rescales the output. The saved raster is verified against the declared
  width before the script exits.
* **Colour encodes cell type and nothing else.** Osteoblast is a navy
  square and osteocyte a yellow circle in every panel (palette in
  ``_common.CELL_STYLE``); expert against classifier is carried by fill
  state (filled expert, open classifier), not by colour. Shape is kept
  redundant with colour so the figure survives grayscale and colour-vision
  deficiency.
* **The bone mask is a contour, not a fill**, so the tissue stays visible.
* **Panels F and H show the real classifier**, read from a prediction table
  written by the shipped model, never from a rule-based stand-in.
* **Guards refuse to export** a key wider than its column, a panel title
  wider than its panel, or a line of panel I outside its frame.

Every input is supplied on the command line: there are no hard-coded data
paths and no cohort constants, so the same command renders the figure for
anyone's slide. ``<dataset>`` below is the reader's own data root.

Usage on your own data::

    python paper/figures/fig1_pipeline_overview.py \\
        --wsi <dataset>/images/<slide>/<slide>.mrxs \\
        --bone-mask <step2>/tissue_masks/<slide>_bone.tif \\
        --hovernet-json <step3>/hovernet/<slide>.json \\
        --predictions <predictions>/region_predictions.csv \\
        --wide-xy <x> <y> --wide-size <px> \\
        --tight-xy <x> <y> --tight-size <px> \\
        [--xml <dataset>/annotations/<slide>.xml] \\
        --output fig1_pipeline_overview.png

``--predictions`` is the per-nucleus table written by
``paper/analyses/fig1_extract_real_predictions.py`` for a region covering both
fields. Pick the two fields with ``paper/analyses/fig1_field_scan.py``.

``--xml`` is **optional**. With it, panel A outlines the region of
interest (the ASAP group named by ``--roi-group``, default ``ROI``) and
panel G shows the expert dot annotations. Without it, panel A shows the
whole slide and panel G says that none were supplied; the other panels are
pipeline output and never need annotations.

The published Figure 1 is this command with public slide BONE_0235, wide
field ``--wide-xy 53778 70134 --wide-size 9000`` and detail field
``--tight-xy 57866 74222 --tight-size 825`` (all other flags at their
defaults). The field was chosen in 2026-10 for a detail field whose 40 µm
band holds no marrow nuclei and whose classifier calls agree with the
expert annotation.
``--wide-scalebar-pad`` lifts the wide-panel scale bars when an ROI edge
would run under them. ``test_histology_figures.py`` checks that the
command reproduces the published PNG byte for byte, once its fixture
manifest carries the new md5.

The HoVer-Net JSON must be the original public Hover-Net format, which
carries contour polygons::

    {"mag": 20, "nuc": {id: {"centroid": [x, y], "contour": [...], ...}}}

The group-internal flat format (``{id: {"x": ..., "y": ...}}``) has no
contours and therefore cannot support the morphology features the shipped
classifier needs. This script rejects it rather than degrading silently.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import xml.etree.ElementTree as ET

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

# ---------------------------------------------------------------------------
# Shared marker and export system
# ---------------------------------------------------------------------------
# Both this figure and Supplementary S4 draw expert annotations and model
# output on tissue, so the palette, the marker treatments and the export
# contract live in one module they both import. That is deliberate: the
# instruction for these two figures requires them to be built together so
# their marker system cannot drift apart, and a shared import enforces
# that where a copied constant block would only hope for it.
#
# The palette itself is ``_common.CELL_STYLE`` (osteoblast navy #08306B
# square, osteocyte yellow #FFD92F circle; set-wide migration completed
# 2026-08-11). ``_marker_system`` reads it from ``_common`` and adds the
# marker treatments and export contract, so this figure takes all three
# through that one import.

from _marker_system import resolved_font  # noqa: E402
from _marker_system import (CELL_COLOR, CELL_MARKER, COLOR_BOX,
                            COLOR_CONTOUR, COLOR_NEUTRAL, COLOR_OSTEOBLAST,
                            COLOR_OSTEOCYTE, CONTRAST, FINAL_WIDTH_IN,
                            FINAL_WIDTH_MM, MARKER_S,
                            MIN_RASTER_PX, MIN_TEXT_PT, MM_PER_INCH,
                            PT_KEY, PT_PANEL_TITLE, PT_SCALEBAR,
                            add_scalebar, apply_rc_params, draw_expert,
                            draw_model, expert_handle, model_handle,
                            print_export_report, save_exact)

PT_ROW_LABEL = 10.0            # the row labels (input, pipeline, output)
COLOR_ZOOM = "#4D4D4D"         # dashed lines from a zoom box to its panel

# ---------------------------------------------------------------------------
# Field geometry
# ---------------------------------------------------------------------------
# There are no default fields: the wide and detail fields are required on
# the command line, because a default would be one slide's coordinates
# silently applied to another. Choose fields on your own slide with
# ``paper/analyses/fig1_field_scan.py``.
#
# The detail field carries one constraint that is easy to miss: panels E
# and F must not be identical. F restricts E to the analysis band, so a
# field lying entirely within the band makes F redundant. The field scan
# reports the in-band and out-of-band detection counts for that reason.

# Pipeline parameters, not cohort constants. Both are the shipped v1.5
# defaults and both can be overridden on the command line.
BAND_UM = 40.0                 # peri-surface inference band
BONE_LABEL = 2                 # only label 2 is bone core; never > 0

SCALEBAR_WIDE_UM = 500
SCALEBAR_TIGHT_UM = 50

# Region-of-interest (ROI) boundary, panel A. The expert annotated cells
# only inside the ROI rectangle of the ASAP file, so drawing its edge
# shows where the step 1 selection ends (author decision 2026-10-05).
# Vermilion is an Okabe-Ito colour used by no other element of the
# figure set: navy and yellow are reserved for cell type, bluish green
# is the bone-mask contour, black is the detail box and #4D4D4D is
# "no cell type". Dash-dot separates it from the solid and dashed
# contours of panel C in a grayscale reproduction; the white underlay
# keeps the line visible on eosin-pink tissue.
COLOR_ROI = "#D55E00"
ROI_GROUP = "ROI"

# Detections that carry no cell type (panel D before classification,
# panel E not classified) are drawn as crosses. Circle and square are
# reserved for osteocyte and osteoblast in every figure of the set
# (figure_specs.md, "Cell-type markers"), and the cross ("x") is not
# assigned to any class or series there (author decision 2026-10-05).
MARKER_NO_CLASS = "x"


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def slide_mpp(slide, mpp_override=None):
    """Return microns per level-0 pixel from the slide's own metadata.

    There is deliberately no built-in fallback value: one scanner's pixel
    spacing applied to another slide would mis-size every scale bar and
    the analysis band without any visible symptom.

    Args:
        slide: An open ``openslide.OpenSlide``.
        mpp_override: Value from ``--mpp``, used only when the slide does
            not record its own spacing.

    Raises:
        SystemExit: If neither the slide nor ``--mpp`` gives a spacing.
    """
    raw = slide.properties.get("openslide.mpp-x")
    if raw is not None:
        return float(raw)
    if mpp_override is not None:
        return float(mpp_override)
    raise SystemExit("the slide records no openslide.mpp-x; pass --mpp "
                     "from the scanner's metadata")


def read_wsi_crop(wsi_path, x0, y0, size, target_px=1200, level=None,
                  mpp_override=None):
    """Read a square region of a whole-slide image as an RGB array.

    Chooses the pyramid level whose native resolution is closest to
    ``target_px`` across the requested region without going below it, so
    the panel is never upsampled from a coarser level than necessary.

    Args:
        wsi_path: Path to the whole-slide image.
        x0, y0: Top-left corner of the region, in level-0 pixels.
        size: Region edge length, in level-0 pixels.
        target_px: Desired output edge length, in pixels.
        level: Pyramid level to read; ``None`` chooses it from
            ``target_px`` as described above.
        mpp_override: Pixel spacing to use if the slide records none.

    Returns:
        Tuple of (RGB uint8 array, microns per pixel at level 0).
    """
    import openslide

    slide = openslide.OpenSlide(wsi_path)
    mpp = slide_mpp(slide, mpp_override)

    if level is None:
        level = 0
        for lvl, down in enumerate(slide.level_downsamples):
            if size / down >= target_px:
                level = lvl
            else:
                break
    if not 0 <= level < len(slide.level_downsamples):
        raise SystemExit(f"pyramid level {level} does not exist; the slide "
                         f"has {len(slide.level_downsamples)} levels")
    down = int(round(slide.level_downsamples[level]))
    out = max(1, size // down)
    img = slide.read_region((int(x0), int(y0)), level, (out, out))
    arr = np.array(img.convert("RGB"))
    slide.close()
    return arr, mpp


def read_bone_binary(mask_path, x0, y0, size, margin=0,
                     bone_label=BONE_LABEL):
    """Read the bone label from a multi-class tissue mask.

    The mask is a multi-class pyramidal TIFF in which **only label 2 is
    bone core**. Label 6 is trabecular edge and is excluded; ``mask > 0``
    would wrongly include marrow and artifact classes.

    Reads the highest-resolution pyramid page, windowed, rather than the
    coarsest acceptable one. An earlier version accepted a page as coarse
    as 1/25 of level 0 and nearest-neighbour upsampled it, which made the
    mask boundary visibly blocky. The boundary is this figure's subject,
    so resolution matters here.

    Args:
        mask_path: Path to the multi-class tissue mask TIFF.
        x0, y0: Top-left corner, in level-0 whole-slide pixels.
        size: Region edge length, in level-0 whole-slide pixels.
        margin: Extra level-0 pixels read on every side, so a distance
            transform computed on the result is not truncated at the
            region edge.
        bone_label: Mask value denoting bone core (``--bone-label``).

    Returns:
        Tuple of (bool array, scale, origin), where ``scale`` converts a
        level-0 pixel to a mask pixel and ``origin`` is the (x, y) level-0
        coordinate of the array's top-left corner.
    """
    import tifffile
    import zarr

    # The mask's base page is itself a fixed downsample of whole-slide
    # level 0, so caller coordinates must be scaled before indexing. The
    # factor is measured once by ``init_mask_scale`` rather than assumed.
    scale = _MASK_SCALE_CACHE.get(mask_path)
    if scale is None:
        raise RuntimeError(
            "mask scale not initialised; call init_mask_scale() first")

    with tifffile.TiffFile(mask_path) as tif:
        page = tif.pages[0]
        page_h, page_w = page.shape[0], page.shape[1]
        arr = zarr.open(page.aszarr(), mode="r")

        mx0 = int(math.floor((x0 - margin) * scale))
        my0 = int(math.floor((y0 - margin) * scale))
        ms = int(math.ceil((size + 2 * margin) * scale))
        mx0 = max(0, mx0)
        my0 = max(0, my0)
        mx1 = min(page_w, mx0 + ms)
        my1 = min(page_h, my0 + ms)
        block = np.asarray(arr[my0:my1, mx0:mx1])

    origin = (mx0 / scale, my0 / scale)
    return block == bone_label, scale, origin


_MASK_SCALE_CACHE = {}


def init_mask_scale(mask_path, wsi_path):
    """Record the mask-to-level-0 scale for later windowed reads.

    Args:
        mask_path: Path to the multi-class tissue mask TIFF.
        wsi_path: Path to the whole-slide image the mask was computed on.
    """
    import openslide
    import tifffile

    slide = openslide.OpenSlide(wsi_path)
    wsi_w = slide.level_dimensions[0][0]
    slide.close()
    with tifffile.TiffFile(mask_path) as tif:
        page_w = tif.pages[0].shape[1]
    _MASK_SCALE_CACHE[mask_path] = page_w / wsi_w
    return _MASK_SCALE_CACHE[mask_path]


def parse_expert_dots(xml_path, ob_group="Osteoblasts",
                      oc_group="Osteocytes"):
    """Parse expert ground-truth dot annotations from an ASAP XML file.

    Only single-coordinate annotations in the osteoblast and osteocyte
    groups are dots; polygons in those groups are a different annotation
    class and are ignored.

    Args:
        xml_path: Path to the ASAP annotation XML.
        ob_group, oc_group: ASAP ``PartOfGroup`` names of the osteoblast
            and osteocyte dots (``--ob-group`` / ``--oc-group``).

    Returns:
        Dict mapping "osteoblast"/"osteocyte" to an (N, 2) float array of
        level-0 pixel coordinates.
    """
    group_map = {ob_group: "osteoblast", oc_group: "osteocyte"}
    out = {"osteoblast": [], "osteocyte": []}
    for ann in ET.parse(xml_path).iter("Annotation"):
        key = group_map.get(ann.get("PartOfGroup"))
        if key is None:
            continue
        coords = ann.findall(".//Coordinate")
        if len(coords) != 1:
            continue
        out[key].append((float(coords[0].get("X")),
                         float(coords[0].get("Y"))))
    return {k: np.asarray(v, dtype=float).reshape(-1, 2)
            for k, v in out.items()}


def parse_roi(xml_path, roi_group=ROI_GROUP):
    """Parse the region-of-interest polygons from an ASAP XML file.

    Args:
        xml_path: Path to the ASAP annotation XML.
        roi_group: ASAP ``PartOfGroup`` name of the ROI (``--roi-group``).

    Returns:
        List of (N, 2) float arrays of level-0 vertex coordinates, one per
        ROI annotation with at least three vertices; empty if none.
    """
    rois = []
    for ann in ET.parse(xml_path).iter("Annotation"):
        if ann.get("PartOfGroup") != roi_group:
            continue
        coords = sorted(ann.findall(".//Coordinate"),
                        key=lambda c: int(c.get("Order", 0)))
        if len(coords) < 3:
            continue
        rois.append(np.asarray([(float(c.get("X")), float(c.get("Y")))
                                for c in coords], dtype=float))
    return rois


def roi_edges_in_field(rois, x0, y0, size, samples=2000):
    """Return the ROI polygons whose outline passes through the field.

    A field can lie wholly inside an ROI, in which case no edge is drawn
    and the key must not list one. Each edge is sampled along its length
    and tested against the field square.

    Args:
        rois: Polygons from :func:`parse_roi`.
        x0, y0, size: The wide field, in level-0 pixels.
        samples: Points sampled per edge.

    Returns:
        The polygons with at least one sampled edge point in the field.
    """
    hit = []
    t = np.linspace(0.0, 1.0, samples)[:, None]
    for poly in rois:
        closed = np.vstack([poly, poly[:1]])
        pts = np.concatenate([a + t * (b - a)
                              for a, b in zip(closed[:-1], closed[1:])])
        inside = ((pts[:, 0] >= x0) & (pts[:, 0] <= x0 + size)
                  & (pts[:, 1] >= y0) & (pts[:, 1] <= y0 + size))
        if inside.any():
            hit.append(poly)
    return hit


def draw_roi(ax, rois):
    """Draw ROI boundaries as closed dash-dot lines over a white underlay.

    Matplotlib clips each polygon to the panel, so only the edges that
    cross the field are visible.
    """
    for poly in rois:
        closed = np.vstack([poly, poly[:1]])
        ax.plot(closed[:, 0], closed[:, 1], color="white", linewidth=2.6,
                solid_capstyle="butt", zorder=4)
        ax.plot(closed[:, 0], closed[:, 1], color=COLOR_ROI, linewidth=1.4,
                linestyle="-.", zorder=4.5)


def load_detections(json_path):
    """Load nucleus centroids from an original-format Hover-Net JSON.

    Centroids are ``[x, y]`` in level-0 pixel space: the original public
    Hover-Net upscales internally before writing, so no flip and no
    offset correction is applied. This is a project-locked convention.

    Args:
        json_path: Path to the Hover-Net JSON.

    Returns:
        (N, 2) float array of level-0 centroid coordinates.

    Raises:
        ValueError: If the file is the group-internal flat format, which
            lacks the contour polygons the shipped classifier requires.
    """
    with open(json_path, "r") as handle:
        data = json.load(handle)
    if "nuc" not in data:
        raise ValueError(
            f"{json_path} is not original Hover-Net format (no 'nuc' key). "
            "The group-internal flat format has no contour polygons and "
            "cannot support the shipped classifier's morphology features. "
            "Use the published-pipeline JSON instead.")
    nuc = data["nuc"]
    return np.asarray([n["centroid"] for n in nuc.values()], dtype=float)


def load_predictions(csv_path):
    """Load real classifier predictions for the figure region.

    Args:
        csv_path: CSV with columns ``x_wsi``, ``y_wsi``,
            ``predicted_label``, ``in_band`` and ``passes_filter``.

    Returns:
        pandas DataFrame.

    Raises:
        ValueError: If required columns are missing.
    """
    import pandas as pd

    frame = pd.read_csv(csv_path)
    required = {"x_wsi", "y_wsi", "predicted_label",
                "in_band", "passes_filter"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(
            f"{csv_path} lacks required columns: {sorted(missing)}")
    return frame


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------

def setup_panel(ax, x0, y0, size, title):
    """Configure a panel's axes to level-0 pixel coordinates.

    Using level-0 coordinates as the axes' data space means every overlay
    (markers, contours, boxes) can be plotted in slide coordinates with no
    per-panel conversion, which removes a whole class of offset bug.

    Args:
        ax: Matplotlib axes.
        x0, y0: Top-left corner of the panel's field, in level-0 pixels.
        size: Field edge length, in level-0 pixels.
        title: Panel title, already carrying its letter.
    """
    ax.set_xlim(x0, x0 + size)
    ax.set_ylim(y0 + size, y0)          # image convention, y increases down
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_linewidth(0.5)
        spine.set_color("#666666")
    ax.set_title(title, fontsize=PT_PANEL_TITLE, fontweight="bold",
                 loc="left", pad=3)


def show_he(ax, arr, x0, y0, size):
    """Draw an H&E crop filling a panel, in level-0 coordinates."""
    ax.imshow(arr, extent=(x0, x0 + size, y0 + size, y0),
              interpolation="antialiased", zorder=1)


def draw_detections(ax, pts, size_scale=1.0, zorder=5, marker=MARKER_NO_CLASS):
    """Draw detections that carry no cell type as neutral grey crosses.

    Used for panel D (class not yet assigned) and, smaller, for the
    detections panel E leaves unclassified. The marker must not read as
    either cell type, so it is neither a circle nor a square and neither
    reserved colour. A wider white cross beneath keeps the grey cross
    visible on dark nuclei, the same double-stroke treatment the open
    cell-type markers use.
    """
    if len(pts) == 0:
        return
    s = MARKER_S * size_scale
    ax.scatter(pts[:, 0], pts[:, 1], s=s, marker=marker,
               c="white", linewidths=1.9 * size_scale ** 0.5,
               zorder=zorder)
    ax.scatter(pts[:, 0], pts[:, 1], s=s, marker=marker,
               c=COLOR_NEUTRAL, linewidths=0.9 * size_scale ** 0.5,
               zorder=zorder + 0.1)


def draw_bone_contours(ax, bone, scale, origin, mpp, band_um=BAND_UM):
    """Draw the bone-mask boundary and the peri-surface band as contours.

    The boundary is a solid line and the band is a dashed line offset from
    it, both in the same hue, leaving the underlying H&E fully visible. A
    contour carries no fill for a reader to mistake for tissue, which is
    the defect this replaces.

    Args:
        ax: Matplotlib axes in level-0 coordinates.
        bone: Bool array, True inside bone.
        scale: Mask pixels per level-0 pixel.
        origin: (x, y) level-0 coordinate of the array's top-left corner.
        mpp: Microns per level-0 pixel.
        band_um: Band width in microns.

    Returns:
        Dict of diagnostic counts for the caller to report.
    """
    from scipy.ndimage import distance_transform_edt, gaussian_filter

    if not bone.any():
        return {"bone_frac": 0.0, "band_px_mask": 0.0}

    # Distance is computed on the mask grid, so convert the band width
    # into mask pixels rather than level-0 pixels.
    mpp_mask = mpp / scale
    band_px_mask = band_um / mpp_mask
    edt_outside = distance_transform_edt(~bone)

    h, w = bone.shape
    xs = origin[0] + (np.arange(w) + 0.5) / scale
    ys = origin[1] + (np.arange(h) + 0.5) / scale
    grid_x, grid_y = np.meshgrid(xs, ys)

    # Contouring the raw binary mask traces its pixel grid, which at the
    # detail field's magnification reads as a visible staircase. A
    # sub-pixel Gaussian smooths the drawn line only; every number this
    # figure reports is computed from the unsmoothed mask above.
    bone_smooth = gaussian_filter(bone.astype(float), sigma=1.0)
    ax.contour(grid_x, grid_y, bone_smooth, levels=[0.5],
               colors=[COLOR_CONTOUR], linewidths=1.5, linestyles="solid",
               zorder=3)
    ax.contour(grid_x, grid_y, edt_outside, levels=[band_px_mask],
               colors=[COLOR_CONTOUR], linewidths=1.1, linestyles="dashed",
               zorder=3)
    return {"bone_frac": float(bone.mean()), "band_px_mask": band_px_mask}


def draw_detail_box(ax, tight_xy, tight_size):
    """Outline the detail field on a wide-field panel.

    Drawn as a double stroke for the same reason the expert markers are:
    a single stroke in any one colour disappears against part of an H&E
    field. The colour is deliberately neither a marker colour nor the
    contour colour, so it cannot be misread as data.
    """
    x0, y0 = tight_xy
    for lw, color in ((2.6, "#FFFFFF"), (1.3, COLOR_BOX)):
        ax.add_patch(Rectangle((x0, y0), tight_size, tight_size,
                               fill=False, edgecolor=color, linewidth=lw,
                               zorder=7))


def read_overview(wsi_path, x0, y0, size, target_px, mpp_override=None):
    """Read a square region that may extend past the slide edge.

    Pixels outside the scanned area come back transparent from openslide;
    they are composited onto white so the border of panel A reads as page,
    not as black.

    Returns:
        Tuple of (RGB uint8 array, microns per level-0 pixel).
    """
    import openslide
    from PIL import Image

    slide = openslide.OpenSlide(wsi_path)
    mpp = slide_mpp(slide, mpp_override)
    level = 0
    for lvl, down in enumerate(slide.level_downsamples):
        if size / down >= target_px:
            level = lvl
        else:
            break
    down = slide.level_downsamples[level]
    out = max(1, int(size // down))
    img = slide.read_region((int(x0), int(y0)), level, (out, out)).convert("RGBA")
    slide.close()
    page = Image.new("RGB", img.size, "white")
    page.paste(img, mask=img.split()[3])
    return np.array(page), mpp


def overview_field(wsi_path, rois, border):
    """Square field for panel A: the ROI with a border, or the whole slide.

    Args:
        wsi_path: Path to the whole-slide image.
        rois: All ROI polygons of the annotation file (may be empty).
        border: Extra margin on each side, as a fraction of the ROI extent.

    Returns:
        Tuple (x0, y0, size) in level-0 pixels.
    """
    if rois:
        pts = np.vstack(rois)
        x_lo, y_lo = pts.min(axis=0)
        x_hi, y_hi = pts.max(axis=0)
    else:
        import openslide
        slide = openslide.OpenSlide(wsi_path)
        x_hi, y_hi = slide.level_dimensions[0]
        slide.close()
        x_lo = y_lo = 0.0
    side = max(x_hi - x_lo, y_hi - y_lo) * (1.0 + 2.0 * border)
    cx, cy = (x_lo + x_hi) / 2.0, (y_lo + y_hi) / 2.0
    return int(round(cx - side / 2.0)), int(round(cy - side / 2.0)), int(round(side))


def bone_area_in_field_mm2(bone, scale, origin, mpp, xy, size):
    """Bone (label 2) area inside a square field, in mm².

    The mask read carries a margin around the field for the distance
    transform, so the area is taken only from mask pixels whose centres
    fall inside the field itself.
    """
    h, w = bone.shape
    xs = origin[0] + (np.arange(w) + 0.5) / scale
    ys = origin[1] + (np.arange(h) + 0.5) / scale
    in_x = (xs >= xy[0]) & (xs < xy[0] + size)
    in_y = (ys >= xy[1]) & (ys < xy[1] + size)
    n = int(bone[np.ix_(in_y, in_x)].sum())
    px_um = mpp / scale                 # one mask pixel, in microns
    return n * px_um * px_um / 1e6


def zoom_lines(fig, ax_src, box_xy, box_size, ax_dst):
    """Dashed lines from a zoom box's right corners to the next panel's left corners.

    Each line is drawn in two parts. Inside the source panel it is an
    ordinary line of that panel, layered above the tissue but beneath the
    scale bar, so a line that crosses the bar's corner passes behind its
    white label backing instead of through the label. From the panel's
    right edge to the next panel it is a figure-level connector.
    """
    from matplotlib.patches import ConnectionPatch

    bx, by = box_xy
    style = dict(linestyle=(0, (3, 2)), linewidth=0.7, color=COLOR_ZOOM)
    edge_x = ax_src.transAxes.transform((1.0, 0.0))[0]
    for (xa, ya), (xb, yb) in (((bx + box_size, by), (0.0, 1.0)),
                               ((bx + box_size, by + box_size), (0.0, 0.0))):
        pa = np.asarray(ax_src.transData.transform((xa, ya)))
        pb = np.asarray(ax_dst.transAxes.transform((xb, yb)))
        t = (edge_x - pa[0]) / (pb[0] - pa[0])
        pe = ax_src.transData.inverted().transform(pa + t * (pb - pa))
        ax_src.plot([xa, pe[0]], [ya, pe[1]], zorder=5.5, clip_on=False,
                    **style)
        con = ConnectionPatch(xyA=(pe[0], pe[1]), coordsA=ax_src.transData,
                              xyB=(xb, yb), coordsB=ax_dst.transAxes,
                              zorder=8, **style)
        con.set_clip_on(False)
        fig.add_artist(con)


def add_row_key(fig, rect, entries, max_w_in):
    """Draw one row's key beside the row, listing only that row's symbols.

    Args:
        fig: The figure.
        rect: [left, bottom, width, height] of the key axes, figure fractions.
        entries: List of (handle, label).
        max_w_in: Width available to the key, in inches.

    Raises:
        SystemExit: If the drawn key is wider than its column.
    """
    from matplotlib.legend_handler import HandlerTuple

    ax = fig.add_axes(rect)
    ax.set_axis_off()
    legend = ax.legend([h for h, _ in entries], [t for _, t in entries],
                       loc="upper left", bbox_to_anchor=(0.0, 1.0),
                       frameon=False, fontsize=PT_KEY, handlelength=1.5,
                       handletextpad=0.5, labelspacing=0.6, borderpad=0.0,
                       borderaxespad=0.0,
                       handler_map={tuple: HandlerTuple(ndivide=1)})
    fig.canvas.draw()
    width_in = legend.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi
    if width_in > max_w_in + 1e-6:
        msg = (f"row key is {width_in * MM_PER_INCH:.1f} mm wide, "
               f"wider than its {max_w_in * MM_PER_INCH:.1f} mm column")
        if _fallback_font():
            # Widths are calibrated for Arial; another font (for example
            # DejaVu Sans on a CI runner) only gives a draft render.
            print(f"WARNING: {msg} (font {resolved_font()} instead of Arial; draft only)")
        else:
            raise SystemExit(msg + "; shorten a label")
    return ax


def _fallback_font():
    """True when matplotlib resolved to a font other than Arial.

    The width checks are calibrated for Arial. Without it (for example on a
    CI runner with DejaVu Sans only) a render is a draft: overflows warn
    instead of stopping the build.
    """
    return resolved_font() != "Arial"


def check_text_fits(fig, artist, max_w_in, what):
    """Refuse to export a text element wider than its slot."""
    fig.canvas.draw()
    width_in = artist.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi
    if width_in > max_w_in + 1e-6:
        msg = (f"{what} is {width_in * MM_PER_INCH:.1f} mm wide, "
               f"wider than its {max_w_in * MM_PER_INCH:.1f} mm slot")
        if _fallback_font():
            print(f"WARNING: {msg} (font {resolved_font()} instead of Arial; draft only)")
        else:
            raise SystemExit(msg)


def draw_quantification(fig, ax, ob_n, oc_n, bone_mm2, width_in):
    """Panel I: what the toolkit reports for the field shown in panel H."""
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_linewidth(0.5)
        spine.set_color("#666666")
    texts = [ax.text(0.07, 0.90, "This field (panel H)", fontsize=PT_KEY + 1,
                     fontweight="bold", va="center", color="#1A1A1A")]
    for y, n, label in ((0.70, ob_n, "osteoblast"), (0.44, oc_n, "osteocyte")):
        draw_model(ax, np.array([[0.13, y]]), label, marker_scale=2.2)
        texts.append(ax.text(0.40, y, f"{n:,}", ha="right", va="center",
                             fontsize=16, fontweight="bold", color="#1A1A1A"))
        texts.append(ax.text(0.44, y, f"{label}{'' if n == 1 else 's'}",
                             ha="left", va="center", fontsize=PT_PANEL_TITLE,
                             color="#1A1A1A"))
        if bone_mm2 > 0:
            texts.append(ax.text(0.27, y - 0.11,
                                 f"{n / bone_mm2:,.0f} per mm² bone",
                                 ha="left", va="center", fontsize=PT_KEY,
                                 color="#4D4D4D"))
    texts.append(ax.text(0.07, 0.13, f"Bone area: {bone_mm2:.3f} mm²",
                         ha="left", va="center", fontsize=PT_KEY,
                         color="#4D4D4D"))
    # Every line must lie inside the panel frame, not merely be shorter
    # than it: a right-aligned start can still run past the edge.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    frame = ax.get_window_extent(renderer)
    pad = 0.02 * frame.width
    for t in texts:
        box = t.get_window_extent(renderer)
        if box.x0 < frame.x0 + pad or box.x1 > frame.x1 - pad:
            raise SystemExit(f"panel I text {t.get_text()!r} runs outside "
                             "the panel; move or shorten it")


# ---------------------------------------------------------------------------
# Figure assembly
# ---------------------------------------------------------------------------

def build_figure(args):
    """Render the 3 x 3 figure (input, pipeline, output) and its diagnostics."""
    from matplotlib.patches import FancyArrowPatch, Patch

    apply_rc_params()

    wide_xy = tuple(args.wide_xy)
    tight_xy = tuple(args.tight_xy)
    wide, tight = args.wide_size, args.tight_size

    init_mask_scale(args.bone_mask, args.wsi)

    # --- geometry, in inches: a portrait page, three rows of three panels
    # and a key column at the right of each row -------------------------
    W = FINAL_WIDTH_IN
    margin_l, margin_r = 0.06, 0.04
    key_w, key_gap, col_gap = 1.58, 0.09, 0.13
    panel = (W - margin_l - margin_r - key_w - key_gap - 2 * col_gap) / 3.0
    row_label_h, title_h, arrow_h = 0.22, 0.19, 0.30
    sub_h = 0.50                       # the training note under panel G (three lines)
    margin_top, margin_bottom = 0.04, 0.05
    fig_h = (margin_top + 3 * (row_label_h + title_h + panel) + 2 * arrow_h
             + sub_h + margin_bottom)
    fig = plt.figure(figsize=(W, fig_h))

    def row_top(r):
        return margin_top + r * (row_label_h + title_h + panel + arrow_h)

    def panel_top(r):
        return row_top(r) + row_label_h + title_h

    def col_left(c):
        return margin_l + c * (panel + col_gap)

    def axes_at(r, c):
        return fig.add_axes([col_left(c) / W, 1 - (panel_top(r) + panel) / fig_h,
                             panel / W, panel / fig_h])

    key_left = col_left(2) + panel + key_gap

    def key_rect(r):
        return [key_left / W, 1 - (panel_top(r) + panel) / fig_h,
                key_w / W, panel / fig_h]

    # --- data ----------------------------------------------------------
    he_wide, mpp = read_wsi_crop(args.wsi, *wide_xy, wide,
                                 target_px=args.panel_px,
                                 level=args.wide_level, mpp_override=args.mpp)
    he_tight, _ = read_wsi_crop(args.wsi, *tight_xy, tight,
                                target_px=args.panel_px,
                                level=args.tight_level, mpp_override=args.mpp)
    expert = (parse_expert_dots(args.xml, args.ob_group, args.oc_group)
              if args.xml else None)
    rois_all = parse_roi(args.xml, args.roi_group) if args.xml else []
    rois_wide = roi_edges_in_field(rois_all, *wide_xy, wide)
    ov_x, ov_y, ov_size = overview_field(args.wsi, rois_all, args.overview_border)
    he_ov, _ = read_overview(args.wsi, ov_x, ov_y, ov_size, args.panel_px,
                             mpp_override=args.mpp)
    detections = load_detections(args.hovernet_json)
    preds = load_predictions(args.predictions)

    band_um = args.band_um
    band_margin = int(math.ceil(2.5 * band_um / mpp))
    bone_wide, scale_w, org_w = read_bone_binary(
        args.bone_mask, *wide_xy, wide, margin=band_margin,
        bone_label=args.bone_label)
    bone_tight, scale_t, org_t = read_bone_binary(
        args.bone_mask, *tight_xy, tight, margin=band_margin,
        bone_label=args.bone_label)
    bar_wide, bar_tight = args.scalebar_wide_um, args.scalebar_tight_um

    def clip(pts, xy, size):
        if len(pts) == 0:
            return pts
        x0, y0 = xy
        keep = ((pts[:, 0] >= x0) & (pts[:, 0] < x0 + size)
                & (pts[:, 1] >= y0) & (pts[:, 1] < y0 + size))
        return pts[keep]

    diag = {"mpp_um_px": mpp, "wide_field_um": wide * mpp,
            "tight_field_um": tight * mpp, "overview_field_mm": ov_size * mpp / 1000.0,
            "roi_polygons_overview": len(rois_all),
            "roi_polygons_wide": len(rois_wide)}

    titles = []

    def panel_setup(ax, x0, y0, size, title):
        setup_panel(ax, x0, y0, size, title)
        titles.append((ax.title, title))

    # --- row labels and the arrows between rows --------------------------
    row_names = ("Input", "Pipeline", "Output")
    for r, name in enumerate(row_names):
        t = fig.text(col_left(0) / W, 1 - (row_top(r) + row_label_h * 0.45) / fig_h,
                     name, fontsize=PT_ROW_LABEL, fontweight="bold",
                     color="#1A1A1A", va="center", ha="left")
        check_text_fits(fig, t, 3 * panel + 2 * col_gap, f"row label {name!r}")
    x_arrow = (col_left(1) + panel / 2.0) / W
    for r in (0, 1):
        y0 = 1 - (panel_top(r) + panel + 0.05) / fig_h
        y1 = 1 - (row_top(r + 1) + row_label_h * 0.9) / fig_h
        fig.add_artist(FancyArrowPatch((x_arrow, y0), (x_arrow, y1),
                                       transform=fig.transFigure,
                                       arrowstyle="-|>", mutation_scale=11,
                                       linewidth=1.3, color="#4D4D4D"))

    # --- row 1: input ----------------------------------------------------
    ax_a = axes_at(0, 0)
    panel_setup(ax_a, ov_x, ov_y, ov_size, "A.  Whole-slide image")
    show_he(ax_a, he_ov, ov_x, ov_y, ov_size)
    draw_roi(ax_a, rois_all)
    draw_detail_box(ax_a, wide_xy, wide)
    # The ROI edge runs about a border's width inside panel A's frame, so
    # the bar sits further in than on the other panels to stay off it.
    # Bottom right, as on every other panel; the zoom line that crosses
    # this corner runs beneath the bar's white label backing.
    add_scalebar(ax_a, ov_x, ov_y, ov_size, args.scalebar_overview_um, mpp,
                 pad_frac=args.overview_border * 1.9)

    ax_b = axes_at(0, 1)
    # The fields are square, so both sides are given: a single length could
    # be read as a diagonal or an area (author decision 2026-11-06).
    wide_mm = wide * mpp / 1000.0
    panel_setup(ax_b, *wide_xy, wide, f"B.  Region, {wide_mm:.1f} × {wide_mm:.1f} mm")
    show_he(ax_b, he_wide, *wide_xy, wide)
    draw_roi(ax_b, rois_wide)
    draw_detail_box(ax_b, tight_xy, tight)
    add_scalebar(ax_b, *wide_xy, wide, bar_wide, mpp,
                 pad_frac=args.wide_scalebar_pad)

    ax_c = axes_at(0, 2)
    tight_um = tight * mpp
    panel_setup(ax_c, *tight_xy, tight, f"C.  Detail, {tight_um:.0f} × {tight_um:.0f} µm")
    show_he(ax_c, he_tight, *tight_xy, tight)
    add_scalebar(ax_c, *tight_xy, tight, bar_tight, mpp)

    zoom_lines(fig, ax_a, wide_xy, wide, ax_b)
    zoom_lines(fig, ax_b, tight_xy, tight, ax_c)

    row1 = []
    if rois_all:
        row1.append((Line2D([], [], color=COLOR_ROI, linewidth=1.4,
                           linestyle="-."), "Region of interest"))
    row1 += [(Patch(facecolor="none", edgecolor=COLOR_BOX, linewidth=1.3),
              "Zoomed area"),
             (Line2D([], [], color=COLOR_ZOOM, linewidth=0.7,
                     linestyle=(0, (3, 2))), "Zoom lines")]
    add_row_key(fig, key_rect(0), row1, key_w)

    # --- row 2: pipeline -------------------------------------------------
    ax_d = axes_at(1, 0)
    panel_setup(ax_d, *wide_xy, wide, "D.  Bone mask (step 2)")
    show_he(ax_d, he_wide, *wide_xy, wide)
    dgw = draw_bone_contours(ax_d, bone_wide, scale_w, org_w, mpp, band_um)
    draw_detail_box(ax_d, tight_xy, tight)
    add_scalebar(ax_d, *wide_xy, wide, bar_wide, mpp,
                 pad_frac=args.wide_scalebar_pad)

    det_t = clip(detections, tight_xy, tight)
    ax_e = axes_at(1, 1)
    panel_setup(ax_e, *tight_xy, tight, "E.  Detections (step 3)")
    show_he(ax_e, he_tight, *tight_xy, tight)
    draw_detections(ax_e, det_t, marker="+")
    add_scalebar(ax_e, *tight_xy, tight, bar_tight, mpp)
    zoom_lines(fig, ax_d, tight_xy, tight, ax_e)

    ax_f = axes_at(1, 2)
    panel_setup(ax_f, *tight_xy, tight, "F.  Classification (step 5)")
    show_he(ax_f, he_tight, *tight_xy, tight)
    dg = draw_bone_contours(ax_f, bone_tight, scale_t, org_t, mpp, band_um)
    # Detections the classifier never labels (beyond the band on the
    # marrow side, or removed by the lacuna filter) are drawn as small
    # crosses, so panel F shows why panel H holds fewer cells than E.
    excluded = preds[~preds.predicted_label.isin(("osteoblast", "osteocyte"))]
    exc_pts = clip(excluded[["x_wsi", "y_wsi"]].to_numpy(float), tight_xy, tight)
    draw_detections(ax_f, exc_pts, size_scale=0.42, zorder=4)
    for lab in ("osteoblast", "osteocyte"):
        pts = clip(preds.loc[preds.predicted_label == lab,
                             ["x_wsi", "y_wsi"]].to_numpy(float), tight_xy, tight)
        draw_model(ax_f, pts, lab)
        diag[f"model_{lab}_tight_all"] = int(len(pts))
    add_scalebar(ax_f, *tight_xy, tight, bar_tight, mpp)
    diag["detections_tight"] = int(len(det_t))
    diag["excluded_from_classification_tight"] = int(len(exc_pts))
    diag["bone_frac_wide_read"] = dgw["bone_frac"]
    diag["bone_frac_tight_read"] = dg["bone_frac"]

    row2 = [(Line2D([], [], color=COLOR_CONTOUR, linewidth=1.5), "Bone surface\n(segmented)"),
            (Line2D([], [], color=COLOR_CONTOUR, linewidth=1.1, linestyle="dashed"),
             f"Inference zone edge\n({band_um:g} µm into marrow)"),
            (Patch(facecolor="none", edgecolor=COLOR_BOX, linewidth=1.3), "Zoomed area"),
            (Line2D([], [], linestyle="none", marker="+",
                    markeredgecolor=COLOR_NEUTRAL, markeredgewidth=0.9,
                    markersize=math.sqrt(MARKER_S) * 1.25), "Detected nucleus"),
            (model_handle("osteoblast"), "Predicted osteoblast"),
            (model_handle("osteocyte"), "Predicted osteocyte"),
            (Line2D([], [], linestyle="none", marker=MARKER_NO_CLASS,
                    markeredgecolor=COLOR_NEUTRAL, markeredgewidth=0.6,
                    markersize=math.sqrt(MARKER_S) * 0.81), "Not classified")]
    add_row_key(fig, key_rect(1), row2, key_w)

    # --- row 3: output ---------------------------------------------------
    ax_g = axes_at(2, 0)
    if expert is not None:
        panel_setup(ax_g, *tight_xy, tight, "G.  Expert annotation")
        show_he(ax_g, he_tight, *tight_xy, tight)
        ob_t = clip(expert["osteoblast"], tight_xy, tight)
        oc_t = clip(expert["osteocyte"], tight_xy, tight)
        draw_expert(ax_g, ob_t, "osteoblast")
        draw_expert(ax_g, oc_t, "osteocyte")
        diag["expert_osteoblast_tight"] = int(len(ob_t))
        diag["expert_osteocyte_tight"] = int(len(oc_t))
    else:
        panel_setup(ax_g, *tight_xy, tight, "G.  Expert annotation")
        show_he(ax_g, he_tight, *tight_xy, tight)
        ax_g.text(0.5, 0.5, "none supplied", transform=ax_g.transAxes,
                  ha="center", va="center", fontsize=PT_KEY,
                  bbox=dict(facecolor="white", edgecolor="none", pad=2))
        diag["expert_annotations"] = "none supplied"
    add_scalebar(ax_g, *tight_xy, tight, bar_tight, mpp)
    # The dashed box marks the expert panel as part of this study, not of
    # what a user supplies (author decision 2026-10-09).
    note = fig.text(col_left(0) / W, 1 - (panel_top(2) + panel + 0.05) / fig_h,
                    "For training and evaluation\nduring toolkit development;\nnot needed by users",
                    fontsize=PT_KEY, style="italic", color="#4D4D4D",
                    va="top", ha="left", linespacing=1.15)
    check_text_fits(fig, note, panel, "training note")
    box_l = col_left(0) - 0.045
    box_t = panel_top(2) - title_h - 0.01
    box_b = panel_top(2) + panel + sub_h - 0.01
    fig.patches.append(Rectangle(
        (box_l / W, 1 - box_b / fig_h), (panel + 0.09) / W,
        (box_b - box_t) / fig_h, transform=fig.transFigure, fill=False,
        edgecolor="#4D4D4D", linewidth=0.9, linestyle=(0, (4, 2.5)), zorder=9))

    analysed = preds[preds.in_band.astype(bool) & preds.passes_filter.astype(bool)
                     & preds.predicted_label.notna()]
    ax_h = axes_at(2, 1)
    panel_setup(ax_h, *tight_xy, tight, "H.  OsteoVision output")
    show_he(ax_h, he_tight, *tight_xy, tight)
    counts = {}
    for lab in ("osteoblast", "osteocyte"):
        pts = clip(analysed.loc[analysed.predicted_label == lab,
                                ["x_wsi", "y_wsi"]].to_numpy(float), tight_xy, tight)
        draw_model(ax_h, pts, lab)
        counts[lab] = int(len(pts))
        diag[f"model_{lab}_tight_analysed"] = counts[lab]
    add_scalebar(ax_h, *tight_xy, tight, bar_tight, mpp)

    bone_mm2 = bone_area_in_field_mm2(bone_tight, scale_t, org_t, mpp, tight_xy, tight)
    diag["bone_area_tight_mm2"] = bone_mm2
    diag["bone_frac_tight"] = bone_mm2 / ((tight * mpp / 1000.0) ** 2)
    ax_i = axes_at(2, 2)
    ax_i.set_title("I.  Quantification", fontsize=PT_PANEL_TITLE,
                   fontweight="bold", loc="left", pad=3)
    titles.append((ax_i.title, "I.  Quantification"))
    draw_quantification(fig, ax_i, counts["osteoblast"], counts["osteocyte"],
                        bone_mm2, panel)

    row3 = []
    if expert is not None:
        row3 += [(expert_handle("osteoblast"), "Expert osteoblast"),
                 (expert_handle("osteocyte"), "Expert osteocyte")]
    row3 += [(model_handle("osteoblast"), "Predicted osteoblast"),
             (model_handle("osteocyte"), "Predicted osteocyte")]
    add_row_key(fig, key_rect(2), row3, key_w)

    for artist, text in titles:
        check_text_fits(fig, artist, panel + col_gap * 0.8, f"panel title {text!r}")
    return fig, diag, fig_h


def parse_args(argv=None):
    """Build the command-line interface."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    io = p.add_argument_group("inputs (pipeline outputs for one slide)")
    io.add_argument("--wsi", required=True,
                    help="Whole-slide image for the H&E panels")
    io.add_argument("--bone-mask", required=True,
                    help="Step 2 multi-class tissue mask TIFF")
    io.add_argument("--hovernet-json", required=True,
                    help="Step 3 original-format HoVer-Net JSON (with "
                         "contours)")
    io.add_argument("--predictions", required=True,
                    help="Per-nucleus CSV from "
                         "paper/analyses/fig1_extract_real_predictions.py covering "
                         "both fields")
    io.add_argument("--xml", default=None,
                    help="Optional ASAP XML with expert dot annotations. "
                         "Without it, panel B shows the plain detail field.")
    io.add_argument("--output", required=True, help="Output raster path")
    geo = p.add_argument_group("fields (level-0 pixels; no defaults, see "
                               "paper/analyses/fig1_field_scan.py)")
    geo.add_argument("--wide-xy", type=int, nargs=2, required=True,
                     metavar=("X", "Y"),
                     help="Wide-field top-left corner")
    geo.add_argument("--wide-size", type=int, required=True,
                     help="Wide-field edge length")
    geo.add_argument("--tight-xy", type=int, nargs=2, required=True,
                     metavar=("X", "Y"),
                     help="Detail-field top-left corner")
    geo.add_argument("--tight-size", type=int, required=True,
                     help="Detail-field edge length")
    geo.add_argument("--panel-px", type=int, default=1300,
                     help="Target pixel edge for each panel's image read; "
                          "picks the pyramid level")
    geo.add_argument("--wide-level", type=int, default=None,
                     help="Force the pyramid level of the wide-field read")
    geo.add_argument("--tight-level", type=int, default=None,
                     help="Force the pyramid level of the detail-field read")
    prm = p.add_argument_group("parameters")
    prm.add_argument("--mpp", type=float, default=None,
                     help="Microns per level-0 pixel, used only if the slide "
                          "records none (there is no built-in fallback)")
    prm.add_argument("--band-um", type=float, default=BAND_UM,
                     help="Peri-surface band width drawn on panels C and F "
                          "(shipped v1.5 value)")
    prm.add_argument("--bone-label", type=int, default=BONE_LABEL,
                     help="Mask value denoting bone core")
    prm.add_argument("--ob-group", default="Osteoblasts",
                     help="ASAP group name of the osteoblast dots")
    prm.add_argument("--oc-group", default="Osteocytes",
                     help="ASAP group name of the osteocyte dots")
    prm.add_argument("--roi-group", default=ROI_GROUP,
                     help="ASAP group name of the region of interest drawn "
                          "in panel A (nothing is drawn if the group is "
                          "absent or --xml is not given)")
    prm.add_argument("--wide-scalebar-pad", type=float, default=0.045,
                     help="Inset of the wide-panel scale bars from the "
                          "bottom-right corner, as a fraction of the field; "
                          "raise it if an ROI edge runs under the bar")
    prm.add_argument("--scalebar-overview-um", type=float, default=2000.0,
                     help="Scale-bar length on the whole-slide panel A")
    prm.add_argument("--overview-border", type=float, default=0.06,
                     help="Margin around the region of interest in panel A, as "
                          "a fraction of its extent on each side")
    prm.add_argument("--scalebar-wide-um", type=float,
                     default=SCALEBAR_WIDE_UM,
                     help="Scale-bar length on the wide panels")
    prm.add_argument("--scalebar-tight-um", type=float,
                     default=SCALEBAR_TIGHT_UM,
                     help="Scale-bar length on the detail panels")
    return p.parse_args(argv)


def main(argv=None):
    """Render Figure 1 and report its verification numbers."""
    args = parse_args(argv)
    for flag in ("wsi", "xml", "bone_mask", "hovernet_json", "predictions"):
        path = getattr(args, flag)
        if path is not None and not os.path.exists(path):
            raise SystemExit(f"missing input for --{flag.replace('_','-')}: "
                             f"{path}")

    fig, diag, fig_h = build_figure(args)
    info = save_exact(fig, args.output, FINAL_WIDTH_IN)
    plt.close(fig)

    print_export_report("Figure 1", info, fig_h,
                        min(PT_PANEL_TITLE, PT_SCALEBAR, PT_KEY,
                            PT_ROW_LABEL))
    for key in sorted(diag):
        value = diag[key]
        if isinstance(value, float):
            print(f"{key:34s}: {value:.4f}")
        else:
            print(f"{key:34s}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
