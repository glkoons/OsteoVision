#!/usr/bin/env python3
"""Graphical abstract: H&E in, classified bone cells out.

Rebuilt 2026-08-11, replacing a six-panel version in which four panels
showed the same field under different overlays. A co-author reported that
the five histology images "all seem quite similar"; measured at the
required display size each panel was about 17 mm across, so the overlays
that distinguished them were invisible. The old version also reproduced
Figure 1, set its title near 5.7 pt and its panel labels near 2.9 pt at
13 cm, and carried two messages at once.

This version carries **one** message, in three elements on a single row:
a raw hematoxylin and eosin (H&E) field, the same field with the model's
per-nucleus classification, and the headline number. Two histology
images, not five.

Deliberately absent, each considered and rejected:

* **Pipeline steps and the bone mask.** Figure 1 does that job, at a size
  where the overlays are legible.
* **An expert-versus-model comparison.** In a representative field the
  expert marks roughly a dozen cells while the model marks over a
  hundred, because the detector finds nuclei of all types while the
  ground truth covers only two. The manuscript explains that at length
  in Results section 3.2. A graphical abstract has no room for the
  explanation, so the comparison would mislead at a glance.
* **The sex finding.** It is the second message.

**The field comes from a different donor than Figure 1's**, which quietly
shows the tool works beyond the single field the paper illustrates, and
removes any chance the two figures read as the same picture twice.

**The two-entry key on panel B is mandatory and must not be moved to the
caption.** A graphical abstract runs in the journal table of contents
detached from its caption, so a reader meets the markers with no caption
available. The version this replaces had no key of any kind.

Markers follow the set-wide system in ``_marker_system``: colour encodes
cell type and nothing else, shape is redundant with colour on purpose,
and fill state carries expert against model. Panel B is model output, so
its markers are **open**, which also lets the tissue read through in a
densely marked panel.

Usage on your own data
----------------------
    python paper/figures/graphical_abstract.py \\
        --wsi <dataset>/images/<slide>/<slide>.mrxs \\
        --predictions <predictions>/region_predictions.csv \\
        --crop-xy <x0> <y0> --crop-size <w> <h> \\
        --counts-csv <results>/cell_counts_compiled.csv \\
        --headline-kind {expert,model} \\
        --output graphical_abstract.png

The headline (the number, the slide count and the donor count) is never a
constant of this script: it comes from your own results, by any of three
routes, highest precedence first:

1. ``--headline-n``, ``--headline-slides``, ``--headline-donors``;
2. ``--values-json``, a VALUES.json with the keys ``ga.headline_n``,
   ``ga.headline_kind``, ``ga.n_slides`` and ``ga.n_donors`` (nested
   ``{"ga": {...}}`` or flat dotted keys);
3. ``--counts-csv``, a per-slide count table such as the
   ``cell_counts_compiled.csv`` written by
   ``pipeline/step6_statistics/compile_cell_counts.py``: the headline is
   the sum of ``--count-columns`` (default ``Osteoblasts Osteocytes``),
   the slide count its number of rows, and the donor count the number of
   distinct values in ``--donor-column`` (default ``donor_id``).

``--headline-kind`` says what the number counts and so which caption the
figure prints under it: ``expert`` for expert-annotated cells, ``model``
for cells classified by the pipeline. It has no default, because the two
are different claims. ``--headline-donors`` is optional; without it the
figure prints only the slide count.

The published graphical abstract is this command with public slide
BONE_0230, ``--crop-xy 232228 94096 --crop-size 1030 1030``, the canonical
re-extracted prediction table for that slide, ``--result-block field``
(the field's own counts, 10 osteoblasts and 16 osteocytes) and the
dataset line 754,042 expert-annotated cells over 310 slides and 15
donors (``--headline-kind expert``, read with ``--counts-csv`` from the
compiled count table of the 310-slide cohort). The scale bars go to the corner that covers no
drawn marker (top left on this field). ``test_histology_figures.py``
checks that the command reproduces the published PNG byte for byte,
once its fixture manifest carries the new md5. The field was found with
``paper/analyses/gabstract_field_scan.py``.

``--predictions`` must be output of
``paper/analyses/fig1_extract_real_predictions.py``, which reproduces the shipped nine-feature inference
path and verifies itself against the canonical feature table. Do not
pass a prediction table whose morphology columns are NaN: that indicates
the flat-format group-internal detector, which carries no contour
polygons, and its labels cannot have come from the shipped model.

**The shipped lacuna filter is applied here, not assumed.** Only rows
whose ``passes_filter`` is true are drawn. A detection that the shipped
pipeline drops must not appear in a figure that claims to show shipped
output, and the drop is not cosmetic: the filter removes roughly three
per cent of detections cohort-wide.

``--image`` is an alternative to ``--wsi`` for the case where the
read-only slide archive is not mounted on the rendering machine. It
takes a lossless crop already read from level 0 of that same slide, and
it is deliberately strict: the file's pixel dimensions must equal
``--crop-size`` exactly, and ``--mpp`` must be supplied from the slide's
own metadata, because a crop carries no pixel spacing of its own. It is
not a way to feed the figure an arbitrary picture, and it is never a
route to synthetic data.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _marker_system import (MARKER_S, MM_PER_INCH,  # noqa: E402
                            apply_rc_params, draw_model, model_handle,
                            resolved_font)

# ---------------------------------------------------------------------------
# Export contract, from the journal's graphical-abstract specification
# ---------------------------------------------------------------------------

FINAL_W_MM = 130.0
FINAL_H_MM = 50.0
TARGET_DPI = 500
MIN_RASTER_PX = 2559          # 130 mm at 500 dpi
MIN_TEXT_PT = 9.0             # set-wide floor; the journal's hard floor is 7

# Point sizes, literal at final printed size.
PT_STRAPLINE = 12.0
PT_PANEL_LABEL = 10.0
PT_KEY = 9.0
PT_HEADLINE = 16.0            # the number itself, the one thing to see first
PT_HEADLINE_SUB = 9.5

# Element widths in mm, laid out left to right on one row.
#
# The specification proposed 42 mm panels, 8 mm arrows and a 26 mm text
# block. The text block is 2 mm wider than that here, taken from the two
# arrows, because "15 human donors" sets 26.3 mm at the 9.5 pt
# sub-headline size and overflowed a 26 mm block. The alternative was to
# drop the word "human", which is load-bearing in a paper about human
# donor tissue. The arrows lose nothing at 7 mm.
#
# 42 mm is a CEILING, not a fixed width. Panel width is derived from the
# field's own aspect ratio in ``layout()`` so that the histology is never
# stretched and never letterboxed. A panel is only 42 mm wide if the
# field is 5:4 or wider; a square field is displayed square, which on a
# 50 mm page means 33.6 mm. See ``layout()`` for the arithmetic and for
# what happens to the width a square field does not use.
MAX_W_PANEL_MM = 42.0
W_ARROW_MM = 7.0
W_TEXT_MM = 28.0
MIN_MARGIN_MM = 2.0

# The headline is read from the user's results (see ``resolve_headline``),
# never stored here. For the published abstract it is the expert dot total
# of the compiled count table, 485,552 osteocyte plus 268,490 osteoblast
# dots = 754,042 over 310 slides and 15 donors.
# A total near 334,000 counts nuclei of all types rather than the two
# target cells and is NOT this number.
HEADLINE_LABELS = {
    "expert": "expert-annotated\nosteoblasts\nand osteocytes",
    "model": "classified\nosteoblasts\nand osteocytes",
}
DONOR_NOUN = "human donors"

# The strapline mirrors the paper title reduced to its verbs and its
# material. It must be re-checked against the final title before every
# render: at 130 mm the full title sets around 7 pt or wraps to two
# lines, which is what broke the version this replaces.
#
# It must also be re-MEASURED, not just re-read. The specification's own
# proposed wording sets 143.5 mm wide at the mandated 12 pt bold, against
# 126 mm of available width, so it overflowed the page by 17.5 mm.
# Dropping to a size that fits would have meant abandoning the 12 pt
# requirement, and wrapping to two lines is the exact defect this rebuild
# exists to fix.
#
# The wording below is that proposal with two words struck. "Automated"
# went first, because it is the one word the figure already says without
# text: the labeled arrow between the two panels carries it. That alone
# was not enough, since the proposal still sets 128.0 mm without it. The
# adjective the proposal placed before "H&E" went second, on the author's
# standing rule that no such qualifier may be applied to material
# obtained from surgery or donation. This cohort is anonymized surgical
# waste from total hip arthroplasty, so the word was factually wrong
# rather than merely stylistic, and removing it is not reversible for
# fit. What remains measures 105.3 mm at 12 pt bold, leaving 20.7 mm of
# margin against the 126 mm slot. Both verbs and the material survive,
# which is what the strapline is for.
#
# The strapline follows the title ("... automated bone cell identification
# in human histology images"). It stays a command-line parameter
# (``--strapline``) whose default is this constant; ``check_fits`` still
# refuses a line that does not fit at 12 pt.
STRAPLINE = "Bone cell identification from H&E"
STRAPLINE_MAX_MM = 126.0  # FINAL_W_MM minus both margins


# Marker size is specified in millimeters at final print, 1.5 to 2 mm,
# the same band Figure 1 uses. It is stated here as a length and
# converted, rather than carried as a bare scale factor, because a scale
# factor only means 1.5 mm on the panel geometry it was tuned against.
# The shared ``MARKER_S`` is an area in points squared, so the conversion
# runs through the square of the side.
#
# 1.5 mm rather than the middle of the band: this field draws 85 markers
# across 33.6 mm, roughly three times the density the band was set for,
# and at 2 mm neighbouring markers merge into each other. The bottom of
# the band is the compliant choice that keeps individual cells countable.
MARKER_TARGET_MM = 1.5
MARKER_SCALE = (MARKER_TARGET_MM / MM_PER_INCH * 72.0) ** 2 / MARKER_S


def read_wsi_crop(wsi_path, x0, y0, width, height, mpp_override=None):
    """Read a level-0 RGB crop and report the slide's pixel spacing.

    Args:
        wsi_path: Path to the whole-slide image.
        x0, y0: Crop origin in level-0 pixels.
        width, height: Crop size in level-0 pixels.
        mpp_override: Pixel spacing (``--mpp``), used only if the slide
            records none. There is no built-in fallback value: another
            scanner's spacing would silently mis-size the scale bar.

    Returns:
        Tuple of the RGB array and the microns-per-pixel scale.
    """
    import openslide

    slide = openslide.OpenSlide(str(wsi_path))
    try:
        raw = slide.properties.get("openslide.mpp-x")
        if raw is not None:
            mpp = float(raw)
        elif mpp_override is not None:
            mpp = float(mpp_override)
        else:
            raise SystemExit("the slide records no openslide.mpp-x; pass "
                             "--mpp from the scanner's metadata")
        img = slide.read_region((int(x0), int(y0)), 0,
                                (int(width), int(height))).convert("RGB")
    finally:
        slide.close()
    return np.asarray(img), mpp


def load_predictions(csv_path, x0, y0, width, height):
    """Load shipped-classifier predictions and restrict them to the crop.

    Two gates are applied, both taken from the table rather than
    reimplemented here. ``in_band`` marks the detections that fell inside
    the asymmetric inference band, and ``passes_filter`` marks those that
    survived the shipped lacuna filter as well. Only rows passing both
    are drawn, because a detection the shipped pipeline discards must not
    appear in a panel captioned as shipped output.

    Args:
        csv_path: Prediction CSV from ``fig1_extract_real_predictions.py``.
        x0, y0: Crop origin in level-0 pixels.
        width, height: Crop size in level-0 pixels.

    Returns:
        Tuple of (osteoblast points, osteocyte points, accounting dict),
        with points as (N, 2) arrays in crop-local pixel coordinates. The
        dict reports how many detections fell in the crop and how many
        each gate removed.

    Raises:
        SystemExit: If the morphology columns are entirely missing values,
            which means the table came from the flat-format internal
            detector and its labels cannot be shipped-model output; or if
            the gate columns are absent, which means the table predates
            the shipped filter and cannot be shown as its output.
    """
    import pandas as pd

    df = pd.read_csv(csv_path)

    morphology = ["area_px2", "circularity", "bbox_eccentricity"]
    missing = [c for c in morphology if c not in df.columns]
    if missing:
        raise SystemExit(
            f"{csv_path}: missing morphology columns {missing}. The shipped "
            "nine-feature classifier needs them; a table without them came "
            "from the flat-format internal detector.")
    if df[morphology].isna().all().any():
        raise SystemExit(
            f"{csv_path}: morphology columns are entirely empty. That is "
            "the signature of the flat-format internal detector, which "
            "carries no contour polygons. Re-extract from the "
            "original-format production JSON.")

    gates = [c for c in ("in_band", "passes_filter") if c not in df.columns]
    if gates:
        raise SystemExit(
            f"{csv_path}: missing gate columns {gates}. Without them the "
            "shipped lacuna filter cannot be applied, and an unfiltered "
            "overlay must not be captioned as shipped output. Re-extract "
            "with paper/analyses/fig1_extract_real_predictions.py.")

    inside = ((df.x_wsi >= x0) & (df.x_wsi < x0 + width)
              & (df.y_wsi >= y0) & (df.y_wsi < y0 + height))
    local = df[inside].copy()
    local["x_local"] = local.x_wsi - x0
    local["y_local"] = local.y_wsi - y0

    in_band = local[local.in_band.astype(bool)]
    kept = in_band[in_band.passes_filter.astype(bool)]

    def points(label):
        sub = kept[kept.predicted_label == label]
        return sub[["x_local", "y_local"]].to_numpy(float)

    ob = points("osteoblast")
    oc = points("osteocyte")

    other = sorted(set(kept.predicted_label.dropna())
                   - {"osteoblast", "osteocyte"})
    if other:
        raise SystemExit(
            f"{csv_path}: rows passing every filter carry labels {other}, "
            "which are neither of the two classes this figure draws. The "
            "table's gate columns and its labels disagree.")

    accounting = {
        "in_crop": int(len(local)),
        "outside_band": int(len(local) - len(in_band)),
        "lacuna_filtered": int(len(in_band) - len(kept)),
        "drawn": int(len(ob) + len(oc)),
    }
    return ob, oc, accounting


SCALEBAR_CORNERS = ("bottom-right", "bottom-left", "top-left", "top-right")


def scalebar_box(corner, width_px, height_px, mpp, bar_um):
    """Return (x0, x1, y_bar, y_top) of the scale bar and its label.

    The label sits above the bar; for a top corner the bar is lowered by
    the label's height so both stay inside the panel.
    """
    bar_px = bar_um / mpp
    pad = width_px * 0.045
    label_h = height_px * 0.11
    if corner.endswith("right"):
        x1 = width_px - pad
        x0 = x1 - bar_px
    else:
        x0 = pad
        x1 = x0 + bar_px
    y_bar = height_px - pad if corner.startswith("bottom") else pad + label_h
    return x0, x1, y_bar, y_bar - label_h


def choose_scalebar_corner(points, width_px, height_px, mpp, bar_um):
    """Pick the corner whose bar and label cover the fewest drawn markers.

    The counts in the result block are the markers in panel B, so no
    marker may sit under the scale bar's white label backing. Bottom
    right wins ties, which keeps the conventional place when it is free.
    """
    margin = width_px * 0.03
    best = None
    for corner in SCALEBAR_CORNERS:
        x0, x1, y_bar, y_top = scalebar_box(corner, width_px, height_px,
                                            mpp, bar_um)
        hits = int(((points[:, 0] >= x0 - margin) & (points[:, 0] <= x1 + margin)
                    & (points[:, 1] >= y_top - margin)
                    & (points[:, 1] <= y_bar + margin)).sum()) if len(points) else 0
        if best is None or hits < best[1]:
            best = (corner, hits)
    return best


def add_scalebar(ax, width_px, height_px, mpp, bar_um,
                 corner="bottom-right"):
    """Draw a scale bar in one corner of the panel.

    The bar length is recomputed from the microns-per-pixel scale of the
    field being drawn, never carried over from another render.

    Args:
        ax: Axes whose data coordinates are crop-local pixels.
        width_px, height_px: Panel extent in those pixels.
        mpp: Microns per pixel.
        bar_um: Bar length in microns.
        corner: One of ``SCALEBAR_CORNERS``.
    """
    z = 6.0
    x_start, x_end, y_bar, _ = scalebar_box(corner, width_px, height_px,
                                            mpp, bar_um)
    ax.plot([x_start, x_end], [y_bar, y_bar], color="white", linewidth=3.2,
            solid_capstyle="butt", zorder=z)
    ax.plot([x_start, x_end], [y_bar, y_bar], color="black", linewidth=1.9,
            solid_capstyle="butt", zorder=z + 0.5)
    ax.text((x_start + x_end) / 2, y_bar - height_px * 0.02,
            f"{bar_um:g} µm", ha="center", va="bottom", fontsize=PT_KEY,
            color="black", zorder=z + 0.5,
            bbox=dict(facecolor="white", edgecolor="none", pad=1.0,
                      alpha=0.85))


def draw_arrow(fig, x_mm, y_mm, w_mm, h_mm, label=None):
    """Draw one of the two flow arrows, optionally labeled.

    Args:
        fig: The figure.
        x_mm, y_mm: Lower-left corner of the arrow's own axes, in mm.
        w_mm, h_mm: Extent of those axes, in mm.
        label: Text drawn above the arrow, or None for a plain arrow.
    """
    ax = fig.add_axes([x_mm / FINAL_W_MM, y_mm / FINAL_H_MM,
                       w_mm / FINAL_W_MM, h_mm / FINAL_H_MM])
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.annotate("", xy=(0.92, 0.5), xytext=(0.08, 0.5),
                arrowprops=dict(arrowstyle="-|>", linewidth=1.6,
                                color="#4D4D4D", mutation_scale=11))
    if label:
        ax.text(0.5, 0.63, label, ha="center", va="bottom",
                fontsize=PT_PANEL_LABEL, style="italic", color="#4D4D4D")
    return ax


def check_fits(fig, artist, max_mm, what):
    """Fail the render if a text element is wider than its slot.

    Point sizes on this figure are mandated rather than chosen, so a
    string that is too long cannot be quietly shrunk to fit. It has to
    be shortened, which is an editorial decision. This check forces that
    decision to be made rather than discovered later on a proof.

    The failure it guards against is not hypothetical: the strapline
    wording originally specified for this figure set 143.5 mm wide at
    the mandated 12 pt, against 126 mm of available width.

    Args:
        fig: The figure, needed for its renderer.
        artist: A drawn text artist.
        max_mm: Maximum permitted width in millimeters.
        what: Name of the element, for the error message.

    Raises:
        SystemExit: If the element is wider than ``max_mm``.
    """
    renderer = fig.canvas.get_renderer()
    width_mm = (artist.get_window_extent(renderer=renderer).width
                / fig.dpi * MM_PER_INCH)
    if width_mm > max_mm:
        raise SystemExit(
            f"{what} is {width_mm:.1f} mm wide at "
            f"{artist.get_fontsize():.1f} pt, but only {max_mm:.1f} mm is "
            f"available. Shorten the text; do not reduce the point size, "
            f"which is fixed by the journal specification, and do not "
            f"wrap to two lines.")
    return width_mm


def layout(image_aspect):
    """Solve the one-row layout for a field of the given aspect ratio.

    Vertical budget first, because the page is 50 mm tall and the
    furniture on it is fixed: a strapline band, the panel-label row, the
    panels, the key strip and a bottom margin. What is left over is the
    panel height, and the panel height is the binding constraint.

    Panel *width* then follows from the field's own aspect ratio, capped
    at the specification's 42 mm. A field is never stretched to fill 42 mm
    and never letterboxed inside it. A 5:4 field reaches the cap exactly;
    a square field is displayed square at 33.6 mm, because a 42 mm square
    panel would need 42 mm of height and only 33.6 mm exists once the
    strapline, the labels and the key have been paid for. The key strip
    is not negotiable: it is the one element that survives the figure
    being reproduced in a table of contents without its caption.

    Width a square field leaves unused is spent rather than banked as
    margin, one sixth to each arrow and two thirds to the text block. A
    figure whose strapline is wider than everything beneath it reads as a
    mistake, and pushing the margins out to 10 mm a side would do exactly
    that.

    Args:
        image_aspect: Field width divided by field height, in pixels.

    Returns:
        Dict of millimeter measurements for every element.

    Raises:
        SystemExit: If the elements cannot fit across the page.
    """
    strapline_h = 6.0
    label_h = 4.2
    key_h = 4.6
    bottom_margin = 1.6

    available_h = FINAL_H_MM - strapline_h - label_h - key_h - bottom_margin
    panel_w = min(MAX_W_PANEL_MM, available_h * image_aspect)
    # Height follows from the width so the drawn axes has exactly the
    # field's aspect ratio. A field wider than 5:4 hits the width cap and
    # gets a shorter panel; the slack falls under the strapline, because
    # the panels are anchored to the key strip beneath them.
    panel_h = panel_w / image_aspect

    spare = (FINAL_W_MM - 2 * MIN_MARGIN_MM - 2 * panel_w
             - 2 * W_ARROW_MM - W_TEXT_MM)
    if spare < 0:
        raise SystemExit(
            f"layout: the row is {-spare:.1f} mm wider than the "
            f"{FINAL_W_MM:.0f} mm page at a panel width of {panel_w:.1f} mm. "
            "Narrow the field or reduce the text block; do not shrink the "
            "margins below the minimum.")

    return {
        "strapline_h": strapline_h,
        "label_h": label_h,
        "key_h": key_h,
        "bottom_margin": bottom_margin,
        "available_h": available_h,
        "panel_h": panel_h,
        "panel_w": panel_w,
        "panel_y": bottom_margin + key_h,
        "arrow_w": W_ARROW_MM + spare / 6.0,
        "text_w": W_TEXT_MM + 2.0 * spare / 3.0,
        "margin": MIN_MARGIN_MM,
    }


def draw_field_result(fig, ax_text, ob_n, oc_n, headline, text_w):
    """Draw the result block as this field's own counts (``--result-block field``).

    The block shows what a reader would get from running the toolkit on
    this one image patch: the number of osteoblasts and osteocytes the
    classifier found in it, each beside its marker. The counts are the
    markers drawn in panel B, so the two cannot disagree. When cohort
    numbers are supplied, one small line underneath names the dataset the
    figure comes from; without them the line is omitted.

    Args:
        fig: The figure, for the width checks.
        ax_text: Axes of the text block, limits 0 to 1 on both axes.
        ob_n, oc_n: Osteoblasts and osteocytes drawn in panel B.
        headline: Dict from ``resolve_headline``, or None.
        text_w: Width of the text block in mm.
    """
    title = ax_text.text(0.0, 1.0, "This field", transform=ax_text.transAxes,
                         ha="left", va="bottom", fontsize=PT_PANEL_LABEL,
                         fontweight="bold", color="#1A1A1A")
    check_fits(fig, title, text_w, "result title")
    for y, n, label in ((0.74, ob_n, "osteoblast"), (0.48, oc_n, "osteocyte")):
        draw_model(ax_text, np.array([[0.08, y]]), label,
                   marker_scale=MARKER_SCALE * 2.2)
        number = ax_text.text(0.50, y, f"{n:,}", ha="right", va="center",
                              fontsize=PT_HEADLINE, fontweight="bold",
                              color="#1A1A1A")
        noun = ax_text.text(0.54, y, f"{label}{'' if n == 1 else 's'}",
                            ha="left", va="center", fontsize=PT_HEADLINE_SUB,
                            color="#1A1A1A")
        for artist, what in ((number, "count"), (noun, "count label")):
            check_fits(fig, artist, text_w, f"result {what} {label}")
    if headline is not None:
        kind = {"expert": "expert-annotated", "model": "classified"}[headline["kind"]]
        scope = f"{headline['slides']} slides"
        if headline["donors"] is not None:
            scope += f", {headline['donors']} donors"
        dataset = ax_text.text(
            0.0, 0.10, f"Dataset: {headline['n']:,}\n{kind} cells;\n{scope}",
            ha="left", va="center", fontsize=MIN_TEXT_PT, color="#4D4D4D",
            linespacing=1.2)
        check_fits(fig, dataset, text_w, "dataset line")


def build(image, ob, oc, mpp, bar_um, headline, strapline_text=STRAPLINE,
          result_block="cohort"):
    """Assemble the whole figure at its final physical size.

    Physical size is set first and point sizes second, so dpi affects
    only the raster. ``bbox_inches`` is never passed on save, because a
    tight bounding box rescales the output and silently breaks the
    contract between declared and printed point sizes.

    Args:
        image: RGB array for both panels.
        ob: (N, 2) osteoblast points in crop-local pixels.
        oc: (N, 2) osteocyte points in crop-local pixels.
        mpp: Microns per pixel of the crop.
        bar_um: Scale-bar length in microns.
        headline: Dict from ``resolve_headline``: ``n``, ``slides``,
            ``donors`` (or None), ``kind`` and ``donor_noun``.
        strapline_text: The 12 pt line across the top (``--strapline``).
        result_block: "cohort" draws the dataset headline; "field" draws
            this field's own counts (``--result-block``).

    Returns:
        Tuple of the figure and the resolved layout dict.
    """
    apply_rc_params()
    fig = plt.figure(figsize=(FINAL_W_MM / MM_PER_INCH,
                              FINAL_H_MM / MM_PER_INCH))
    fig.patch.set_facecolor("white")

    height_px, width_px = image.shape[:2]

    # The key sits in its own strip directly beneath panel B rather than
    # inside it. The specification asks for the key "on the classification
    # panel", and the reason it gives is that a graphical abstract runs in
    # the table of contents detached from its caption, so the reader must
    # meet the markers with no caption available. A strip fastened to the
    # panel satisfies that reason exactly, and drawn inside the panel the
    # key covered a corner of the very classification it explains.
    lay = layout(width_px / height_px)
    strapline_h = lay["strapline_h"]
    key_h = lay["key_h"]
    bottom_margin = lay["bottom_margin"]
    panel_h = lay["panel_h"]
    panel_w = lay["panel_w"]
    panel_y = lay["panel_y"]
    arrow_w = lay["arrow_w"]
    text_w = lay["text_w"]

    strapline = fig.text(0.5, 1.0 - (strapline_h * 0.62) / FINAL_H_MM,
                         strapline_text, ha="center", va="center",
                         fontsize=PT_STRAPLINE, fontweight="bold",
                         color="#1A1A1A")
    check_fits(fig, strapline, STRAPLINE_MAX_MM, "strapline")

    x = lay["margin"]
    panels = []
    for index, title in enumerate(("H&E", "OsteoVision output")):
        ax = fig.add_axes([x / FINAL_W_MM, panel_y / FINAL_H_MM,
                           panel_w / FINAL_W_MM, panel_h / FINAL_H_MM])
        # ``aspect="auto"`` is safe only because ``layout`` sized the axes
        # to the field's own aspect ratio; the assertion below is what
        # makes that safety explicit rather than assumed.
        ax.imshow(image, interpolation="bilinear", aspect="auto")
        ax.set_xlim(0, width_px)
        ax.set_ylim(height_px, 0)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_linewidth(0.5)
            spine.set_color("#4D4D4D")
        ax.text(0.0, 1.0, title, transform=ax.transAxes, ha="left",
                va="bottom", fontsize=PT_PANEL_LABEL, fontweight="bold",
                color="#1A1A1A")
        panels.append(ax)
        x += panel_w
        if index == 0:
            # The specification asked for this arrow to be labeled
            # "OsteoVision". It cannot be: the word sets about 19 mm wide
            # at the 10 pt panel-label size and the arrow's slot is 8 mm,
            # so the label ran across panel B. Dropping it loses nothing,
            # because panel B is titled "OsteoVision output" immediately
            # to its right, and an unlabeled arrow between a raw field
            # and a classified one reads unambiguously.
            draw_arrow(fig, x, panel_y, arrow_w, panel_h)
            x += arrow_w

    # Panel B: the classification, drawn as open markers because it is
    # model output.
    draw_model(panels[1], ob, "osteoblast", marker_scale=MARKER_SCALE)
    draw_model(panels[1], oc, "osteocyte", marker_scale=MARKER_SCALE)
    # Both panels put the bar in the same corner: the one that covers no
    # drawn marker, so every counted cell stays visible.
    points = np.vstack([ob.reshape(-1, 2), oc.reshape(-1, 2)])
    corner, covered = choose_scalebar_corner(points, width_px, height_px,
                                             mpp, bar_um)
    lay["scalebar_corner"] = corner
    lay["scalebar_covered"] = covered
    for ax in panels:
        add_scalebar(ax, width_px, height_px, mpp, bar_um, corner=corner)

    # The key, in its own strip fastened under panel B. Mandatory on this
    # figure and never caption-only, for the reason given above.
    panel_b_x = lay["margin"] + panel_w + arrow_w
    ax_key = fig.add_axes([panel_b_x / FINAL_W_MM,
                           bottom_margin / FINAL_H_MM,
                           panel_w / FINAL_W_MM, key_h / FINAL_H_MM])
    ax_key.set_axis_off()
    ax_key.legend(
        [model_handle("osteoblast", scale=0.95),
         model_handle("osteocyte", scale=0.95)],
        ["Osteoblast", "Osteocyte"],
        loc="center", ncol=2, frameon=False, fontsize=PT_KEY,
        handlelength=1.1, handletextpad=0.4, columnspacing=1.6,
        borderpad=0.0)

    # Second arrow, plain: the classification leads to the number.
    draw_arrow(fig, x, panel_y, arrow_w, panel_h)
    x += arrow_w

    ax_text = fig.add_axes([x / FINAL_W_MM, panel_y / FINAL_H_MM,
                            text_w / FINAL_W_MM, panel_h / FINAL_H_MM])
    ax_text.set_axis_off()
    ax_text.set_xlim(0, 1)
    ax_text.set_ylim(0, 1)
    if result_block == "field":
        draw_field_result(fig, ax_text, len(ob), len(oc), headline, text_w)
        closing = FINAL_W_MM - (x + text_w)
        if abs(closing - lay["margin"]) > 0.05:
            raise SystemExit(
                f"layout: the row closes {closing:.2f} mm from the right edge "
                f"but opens {lay['margin']:.2f} mm from the left.")
        return fig, lay
    # Every string in this block is checked against the block's width.
    # "expert-annotated osteoblasts and osteocytes" on two lines put
    # "osteocytes" off the right edge of the page, which no export check
    # would have caught; the line breaks below are therefore load-bearing
    # rather than cosmetic.
    slides = headline["slides"]
    scope = f"{slides} slide{'' if slides == 1 else 's'}"
    if headline["donors"] is not None:
        noun = headline["donor_noun"]
        if headline["donors"] == 1 and noun.endswith("s"):
            noun = noun[:-1]
        scope += f"\n{headline['donors']} {noun}"
    for y, text, size, weight, color in (
            (0.66, f"{headline['n']:,}", PT_HEADLINE, "bold", "#08306B"),
            (0.44, HEADLINE_LABELS[headline["kind"]],
             PT_HEADLINE_SUB, "normal", "#1A1A1A"),
            (0.15, scope,
             PT_HEADLINE_SUB, "normal", "#4D4D4D")):
        artist = ax_text.text(0.5, y, text, ha="center", va="center",
                              fontsize=size, fontweight=weight,
                              color=color, linespacing=1.3)
        check_fits(fig, artist, text_w, f"headline line {text!r}")

    # The row must close on the right-hand margin, not merely fit. A
    # rounding error in the slack distribution would otherwise show up as
    # an off-center figure that no other check reports.
    closing = FINAL_W_MM - (x + text_w)
    if abs(closing - lay["margin"]) > 0.05:
        raise SystemExit(
            f"layout: the row closes {closing:.2f} mm from the right edge "
            f"but opens {lay['margin']:.2f} mm from the left.")
    return fig, lay


def save(fig, output_path):
    """Save the raster, the vector PDF, the TIFF and a preview.

    Args:
        fig: The assembled figure.
        output_path: Destination for the PNG raster.

    Returns:
        Dict with the achieved dpi, pixel size and printed width in mm.
    """
    fig_w_in = FINAL_W_MM / MM_PER_INCH
    dpi = TARGET_DPI
    while int(round(fig_w_in * dpi)) < MIN_RASTER_PX:
        dpi += 1

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    fig.savefig(output_path, dpi=dpi, facecolor="white")
    stem, _ = os.path.splitext(output_path)
    # Pass the dpi to the vector files as well: matplotlib resamples the
    # images to it, and without it the histology is embedded at 100 dpi.
    fig.savefig(stem + ".pdf", dpi=dpi, facecolor="white")
    fig.savefig(stem + ".svg", dpi=dpi, facecolor="white")

    from PIL import Image
    with Image.open(output_path) as img:
        px_w, px_h = img.size
        # The journal accepts TIFF; write one from the same raster rather
        # than re-rendering, so the two cannot disagree.
        img.convert("RGB").save(stem + ".tif", format="TIFF",
                                compression="tiff_lzw", dpi=(dpi, dpi))
        preview = img.copy()
    preview.thumbnail((1800, 1800), Image.LANCZOS)
    # Two names for one downsample. ``_preview`` is what the rest of the
    # 2026-08 histology set writes; ``_thumb`` is the repository-wide
    # convention for "safe to open inline". Writing both keeps a stale
    # copy of either from outliving the render it belongs to.
    preview.save(stem + "_preview.png")
    preview.save(stem + "_thumb.png")

    return {"dpi": dpi, "px": (px_w, px_h),
            "printed_mm": px_w / dpi * MM_PER_INCH,
            "smallest_pt": min(PT_KEY, PT_PANEL_LABEL, PT_HEADLINE_SUB)}


def read_exported_crop(image_path, width, height, mpp):
    """Load a crop already exported from level 0 of the slide.

    This path exists for the case where the read-only slide archive is
    not mounted on the machine doing the rendering, and the crop had to
    be read on a machine that can see it. It is checked rather than
    trusted: a file of the wrong size is the signature of a downsampled
    or re-cropped image, and pixel spacing cannot be recovered from a
    crop, so it has to be supplied from the slide's own metadata.

    Args:
        image_path: Lossless RGB crop read at level 0.
        width, height: Crop size in level-0 pixels, from ``--crop-size``.
        mpp: Microns per level-0 pixel, from the slide's metadata.

    Returns:
        Tuple of the RGB array and the microns-per-pixel scale.

    Raises:
        SystemExit: If the file's dimensions disagree with ``--crop-size``.
    """
    from PIL import Image

    with Image.open(image_path) as img:
        got = img.size
        arr = np.asarray(img.convert("RGB"))
    if got != (int(width), int(height)):
        raise SystemExit(
            f"{image_path} is {got[0]} x {got[1]} px but --crop-size says "
            f"{int(width)} x {int(height)}. A mismatch means the file is "
            "not a level-0 crop of the requested field; re-export it.")
    return arr, float(mpp)


def _lookup(values, key):
    """Read ``ga.<key>`` from a VALUES.json, nested or flat-dotted."""
    if f"ga.{key}" in values:
        return values[f"ga.{key}"]
    return values.get("ga", {}).get(key)


def resolve_headline(args):
    """Resolve the headline from the user's results.

    Precedence, per value: explicit command-line flag, then
    ``--values-json``, then ``--counts-csv``. No value ever falls back to
    a constant of this script.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Dict with ``n``, ``slides``, ``donors`` (None when unknown),
        ``kind`` and ``donor_noun``.

    Raises:
        SystemExit: If the number, the slide count or the kind is missing
            from every source, or the kind is unknown.
    """
    found = {"n": None, "slides": None, "donors": None, "kind": None}
    if args.counts_csv:
        import pandas as pd
        table = pd.read_csv(args.counts_csv)
        missing = [c for c in args.count_columns if c not in table.columns]
        if missing:
            raise SystemExit(f"{args.counts_csv}: no column(s) {missing}; "
                             "set --count-columns")
        found["n"] = int(table[args.count_columns].sum().sum())
        found["slides"] = int(len(table))
        if args.donor_column in table.columns:
            found["donors"] = int(table[args.donor_column].nunique())
    if args.values_json:
        import json
        with open(args.values_json, encoding="utf-8") as handle:
            values = json.load(handle)
        for key, name in (("n", "headline_n"), ("slides", "n_slides"),
                          ("donors", "n_donors"), ("kind", "headline_kind")):
            value = _lookup(values, name)
            if value is not None:
                found[key] = value
    for key, flag in (("n", "headline_n"), ("slides", "headline_slides"),
                      ("donors", "headline_donors"),
                      ("kind", "headline_kind")):
        value = getattr(args, flag)
        if value is not None:
            found[key] = value
    absent = [k for k in ("n", "slides", "kind") if found[k] is None]
    if absent:
        raise SystemExit(
            f"headline incomplete, missing {absent}. Give --counts-csv, "
            "--values-json or the --headline-* flags, and --headline-kind; "
            "this script carries no cohort numbers of its own.")
    if found["kind"] not in HEADLINE_LABELS:
        raise SystemExit(f"--headline-kind must be one of "
                         f"{sorted(HEADLINE_LABELS)}, not {found['kind']!r}")
    found["n"] = int(found["n"])
    found["slides"] = int(found["slides"])
    if found["donors"] is not None:
        found["donors"] = int(found["donors"])
    found["donor_noun"] = args.donor_noun
    return found


def parse_args(argv=None):
    """Build the command-line interface."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--wsi",
                        help="Whole-slide image for the chosen field.")
    source.add_argument("--image",
                        help="Lossless level-0 crop of that same field, for "
                             "use when the slide archive is not mounted. "
                             "Requires --mpp.")
    p.add_argument("--mpp", type=float,
                   help="Microns per level-0 pixel, from the slide's own "
                        "metadata. Required with --image; with --wsi, used "
                        "only if the slide records none.")
    p.add_argument("--predictions", required=True,
                   help="Per-nucleus CSV from "
                        "paper/analyses/fig1_extract_real_predictions.py.")
    p.add_argument("--crop-xy", type=int, nargs=2, required=True,
                   metavar=("X", "Y"),
                   help="Crop origin in level-0 pixels.")
    p.add_argument("--crop-size", type=int, nargs=2, required=True,
                   metavar=("W", "H"),
                   help="Crop width and height in level-0 pixels.")
    p.add_argument("--scalebar-um", type=float, default=50.0,
                   help="Scale-bar length in microns (default 50).")
    p.add_argument("--output", required=True, help="Output raster path.")
    p.add_argument("--strapline", default=STRAPLINE,
                   help="The 12 pt line across the top; it mirrors the "
                        "paper title and must fit 126 mm "
                        f"(default {STRAPLINE!r}).")
    p.add_argument("--result-block", choices=("cohort", "field"),
                   default="cohort",
                   help="What the right-hand block shows: 'cohort', the "
                        "dataset headline below (default); or 'field', the "
                        "osteoblast and osteocyte counts of this field, with "
                        "the dataset as one small line if headline values "
                        "are given.")
    head = p.add_argument_group(
        "headline (from your own results; no built-in values)")
    head.add_argument("--counts-csv",
                      help="Per-slide count table, e.g. "
                           "cell_counts_compiled.csv from step 6.")
    head.add_argument("--count-columns", nargs="+",
                      default=["Osteoblasts", "Osteocytes"],
                      help="Columns of --counts-csv summed for the headline.")
    head.add_argument("--donor-column", default="donor_id",
                      help="Column of --counts-csv naming the donor.")
    head.add_argument("--values-json",
                      help="VALUES.json with ga.headline_n, "
                           "ga.headline_kind, ga.n_slides, ga.n_donors.")
    head.add_argument("--headline-n", type=int,
                      help="The headline number.")
    head.add_argument("--headline-slides", type=int,
                      help="Number of slides behind the headline.")
    head.add_argument("--headline-donors", type=int,
                      help="Number of donors (optional line).")
    head.add_argument("--headline-kind", choices=sorted(HEADLINE_LABELS),
                      help="What the number counts: expert-annotated or "
                           "model-classified cells. No default.")
    head.add_argument("--donor-noun", default=DONOR_NOUN,
                      help=f"Noun after the donor count "
                           f"(default {DONOR_NOUN!r}).")
    return p.parse_args(argv)


def main(argv=None):
    """Render the graphical abstract and print its verification report."""
    args = parse_args(argv)
    # In field mode the cohort numbers are optional: without any headline
    # source the dataset line is simply left out.
    no_source = not (args.counts_csv or args.values_json
                     or args.headline_n is not None)
    headline = (None if args.result_block == "field" and no_source
                else resolve_headline(args))

    x0, y0 = args.crop_xy
    width, height = args.crop_size

    if args.image:
        if args.mpp is None:
            raise SystemExit("--image requires --mpp; a crop carries no "
                             "pixel spacing of its own.")
        image, mpp = read_exported_crop(args.image, width, height, args.mpp)
        source_note = f"exported level-0 crop, {args.mpp:g} µm/px declared"
    else:
        image, mpp = read_wsi_crop(args.wsi, x0, y0, width, height,
                                   mpp_override=args.mpp)
        source_note = "read from the whole-slide image"
    ob, oc, counts = load_predictions(args.predictions, x0, y0, width, height)

    fig, lay = build(image, ob, oc, mpp, args.scalebar_um, headline,
                     strapline_text=args.strapline,
                     result_block=args.result_block)
    info = save(fig, args.output)
    plt.close(fig)

    field_w_um = width * mpp
    magnification = lay["panel_w"] * 1000.0 / field_w_um

    print("--- graphical abstract render report ---")
    print(f"figure size        : {FINAL_W_MM:.1f} x {FINAL_H_MM:.1f} mm")
    print(f"raster             : {info['px'][0]} x {info['px'][1]} px "
          f"at {info['dpi']} dpi")
    print(f"printed width      : {info['printed_mm']:.2f} mm "
          f"(declared {FINAL_W_MM:.1f})")
    print(f"raster >= {MIN_RASTER_PX} px  : "
          f"{'PASS' if info['px'][0] >= MIN_RASTER_PX else 'FAIL'}")
    print(f"smallest text      : {info['smallest_pt']:.1f} pt "
          f"({'PASS' if info['smallest_pt'] >= MIN_TEXT_PT else 'FAIL'} "
          f">= {MIN_TEXT_PT})")
    print(f"font resolved to   : {resolved_font()}")
    print(f"panels             : {lay['panel_w']:.2f} x "
          f"{lay['panel_h']:.2f} mm, arrows {lay['arrow_w']:.2f} mm, "
          f"text block {lay['text_w']:.2f} mm, margins "
          f"{lay['margin']:.2f} mm")
    print(f"image source       : {source_note}")
    print(f"field              : {field_w_um:.1f} x {height * mpp:.1f} µm "
          f"at ({x0}, {y0}), {mpp:.4f} µm/px")
    print(f"magnification      : {magnification:.0f}x, so a 10 µm lacuna "
          f"prints {10.0 * magnification / 1000.0:.2f} mm")
    marker_mm = (MARKER_S * MARKER_SCALE) ** 0.5 / 72.0 * MM_PER_INCH
    print(f"marker size        : {marker_mm:.2f} mm "
          f"({'PASS' if 1.5 <= marker_mm <= 2.0 else 'FAIL'} 1.5-2.0 mm)")
    print(f"scale bar corner   : {lay['scalebar_corner']} "
          f"(markers under bar or label: {lay['scalebar_covered']})")
    print(f"detections in field: {counts['in_crop']}")
    print(f"  outside band     : {counts['outside_band']}")
    print(f"  lacuna-filtered  : {counts['lacuna_filtered']}")
    print(f"  drawn            : {counts['drawn']}")
    print(f"classified         : osteoblast {len(ob)}, osteocyte {len(oc)}")
    print(f"result block       : {args.result_block}")
    if headline is not None:
        print(f"headline           : {headline['n']:,} ({headline['kind']}), "
              f"{headline['slides']} slides, {headline['donors']} donors")
    print(f"strapline          : {args.strapline!r}"
          f"{' (default constant)' if args.strapline == STRAPLINE else ''}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
