"""Shared marker and export system for the 2026-08 histology figures.

Figure 1 and Supplementary S4 both draw expert annotations and model
output on hematoxylin and eosin (H&E) tissue, so they must use one
definition of what a marker means and one definition of how the figure
is exported. This module holds both, so the two figures cannot drift
apart.

**Where the palette lives.** In ``_common.CELL_STYLE``, not here. This
module briefly carried its own pair, because at the time the shared
constant still held the retired orange/teal values and changing it would
have restyled figures outside this rebuild. The set-wide migration landed
on 2026-08-11, so the palette section below now reads from ``_common``
and there is one definition again. Two definitions of which colour means
which cell type is precisely how an inversion gets in, and an inversion
is invisible to every other check in the repository. See
``test_marker_assignment.py``, which pins the mapping by name.

The system, in one sentence: **colour encodes cell type and nothing
else; expert against model is carried by fill state; shape is redundant
with colour on purpose.**

**Fill state, inverted 2026-08-11.** Expert ground truth is now drawn
**filled** and model output **open**, reversing the earlier convention.
The reason is legibility measured on the delivered figures rather than
taste: Figure 1 panel B carries 14 expert dots while panels E and F
carry 128 and 94 model markers, so open markers on the dense panels let
tissue read through and the solid markers are the sparse fourteen.
Supplementary S4 works out at roughly 216 markers per mm² against
Figure 1's tight panels at roughly 3200 per mm², so filled costs nothing
there. It also unifies Figure 5, whose two panels move from
circle-versus-square to all circles with the same filled-versus-open
distinction, reducing what marker shape means across the paper from
three things to two.
"""

from __future__ import annotations

import math
import os
import sys

import matplotlib
import matplotlib.font_manager  # noqa: F401  (registers system fonts)
from matplotlib.lines import Line2D

# ``_common`` sits beside this file. Insert the directory so the palette
# import below resolves however the caller reached this module.
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

# ---------------------------------------------------------------------------
# Export contract (journal artwork requirements)
# ---------------------------------------------------------------------------

MM_PER_INCH = 25.4
FINAL_WIDTH_MM = 190.0                     # 2-column (double-column)
FINAL_WIDTH_IN = FINAL_WIDTH_MM / MM_PER_INCH
MIN_RASTER_PX = 3741                       # 500 dpi at 190 mm, rounded up
MIN_TEXT_PT = 9.0                          # set-wide floor

# 190 mm is 7.48031 in, so 500 dpi is 3740.16 px. A file of exactly
# 3740 px measures 499.98 dpi and can fail a boundary check, hence the
# round up to 3741 and the dpi search in ``save_exact``.

# ---------------------------------------------------------------------------
# Palette
# ---------------------------------------------------------------------------

from _common import (  # noqa: E402  (palette lives in one place)
    CELL_CONTRAST,
    CELL_COLOR_OSTEOBLAST,
    CELL_COLOR_OSTEOCYTE,
    CELL_STYLE,
)

COLOR_OSTEOBLAST = CELL_COLOR_OSTEOBLAST   # navy #08306B
COLOR_OSTEOCYTE = CELL_COLOR_OSTEOCYTE     # yellow #FFD92F
COLOR_NEUTRAL = "#4D4D4D"      # no cell-type distinction drawn
COLOR_CONTOUR = "#009E73"      # bluish green, bone mask and band
COLOR_BOX = "#000000"          # detail-region box

# Contrast strokes are measured, not asserted, and the binding is not
# interchangeable: navy against white is 12.76:1 and against black only
# 1.65:1, while yellow against black is 15.22:1 and against white only
# 1.38:1. Reversing either would make the stroke nearly invisible. The
# pair itself measures 9.25:1 in grayscale, more than double the retired
# pair's 4.12:1, and separates at 88.3 CAM02-UCS under simulated
# deuteranopia. Shape is nonetheless kept redundant with colour, because
# the grayscale check is on shape and the figure must survive a
# single-channel reproduction.
CONTRAST = dict(CELL_CONTRAST)

CELL_MARKER = {"osteoblast": CELL_STYLE["OB"]["marker"],
               "osteocyte": CELL_STYLE["OC"]["marker"]}
CELL_COLOR = {"osteoblast": COLOR_OSTEOBLAST, "osteocyte": COLOR_OSTEOCYTE}

# Marker area in points squared; sqrt(MARKER_S) is the marker size in
# points, so 25 gives 5 pt = 1.76 mm at final print, inside the 1.5-2 mm
# target. Sized against the final physical figure, never against pixels.
MARKER_S = 25.0
# Line widths are named for the fill state they belong to, not for the
# role that currently uses them. The expert-versus-model binding was
# inverted once already; naming these LW_EXPERT_* would have made that
# change silently misleading.
LW_OPEN_COLOR = 0.8            # cell-type stroke on an open marker
LW_OPEN_CONTRAST = 1.7         # wider contrast stroke beneath it
LW_FILLED_EDGE = 0.4           # thin edge on a filled marker

# Point sizes, literal at final printed size. All >= MIN_TEXT_PT.
PT_PANEL_TITLE = 9.5
PT_SCALEBAR = 9.0
PT_KEY = 9.0
PT_ANNOTATION = 9.0


def apply_rc_params():
    """Set the font and vector-output rc parameters both figures share.

    Journal artwork rules accept Arial or Helvetica. ``pdf.fonttype = 42`` embeds
    TrueType so text stays selectable text rather than outlines, which
    the lettering-compliance check depends on.
    """
    matplotlib.pyplot.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def resolved_font():
    """Return the font family matplotlib actually resolved to.

    Matplotlib falls back silently when a requested font is missing, so
    a figure can claim Arial and ship in DejaVu Sans. Callers should
    print this in their render report.
    """
    return matplotlib.font_manager.FontProperties(
        family=matplotlib.pyplot.rcParams["font.sans-serif"][0]).get_name()


# ---------------------------------------------------------------------------
# Marker drawing
# ---------------------------------------------------------------------------

def draw_expert(ax, pts, label, marker_scale=1.0):
    """Draw expert ground-truth markers as solid filled shapes.

    Filled means expert since 2026-08-11. Expert annotations are the
    sparse series on every panel that carries both, so they can afford
    to be solid, and being solid is what makes fourteen dots findable
    against tissue.

    Args:
        ax: Matplotlib axes, in the same coordinate space as ``pts``.
        pts: (N, 2) array of coordinates.
        label: "osteoblast" or "osteocyte".
        marker_scale: Multiplier on the shared marker area.
    """
    if len(pts) == 0:
        return
    color = CELL_COLOR[label]
    ax.scatter(pts[:, 0], pts[:, 1], s=MARKER_S * marker_scale,
               marker=CELL_MARKER[label], facecolors=color,
               edgecolors=CONTRAST[color], linewidths=LW_FILLED_EDGE,
               zorder=5)


def draw_model(ax, pts, label, marker_scale=1.0):
    """Draw model output as open, double-stroked shapes.

    Open means model since 2026-08-11. Model output is the dense series,
    often over a hundred markers in a 200 micron field, and leaving the
    markers unfilled is what lets the tissue underneath stay readable.

    An open marker has no fill, so its stroke and its contrasting edge
    are the same line. The treatment is therefore two concentric
    strokes: the cell-type colour on top, a wider contrasting stroke
    beneath. On a filled marker the contrast edge is thin; on an open
    marker it must be *wider* than the colour stroke or it is invisible.

    Args:
        ax: Matplotlib axes, in the same coordinate space as ``pts``.
        pts: (N, 2) array of coordinates.
        label: "osteoblast" or "osteocyte".
        marker_scale: Multiplier on the shared marker area.
    """
    if len(pts) == 0:
        return
    color = CELL_COLOR[label]
    size = MARKER_S * marker_scale
    ax.scatter(pts[:, 0], pts[:, 1], s=size, marker=CELL_MARKER[label],
               facecolors="none", edgecolors=CONTRAST[color],
               linewidths=LW_OPEN_CONTRAST, zorder=4)
    ax.scatter(pts[:, 0], pts[:, 1], s=size, marker=CELL_MARKER[label],
               facecolors="none", edgecolors=color,
               linewidths=LW_OPEN_COLOR, zorder=5)


def expert_handle(label, scale=1.25):
    """Legend handle matching :func:`draw_expert`, so filled."""
    color = CELL_COLOR[label]
    return Line2D([], [], linestyle="none", marker=CELL_MARKER[label],
                  markerfacecolor=color, markeredgecolor=CONTRAST[color],
                  markeredgewidth=LW_FILLED_EDGE,
                  markersize=math.sqrt(MARKER_S) * scale)


def model_handle(label, scale=1.25):
    """Legend handle matching :func:`draw_model`, so open and double-stroked.

    Returns a (contrast stroke, colour stroke) pair, which matplotlib's
    legend overlays by default (``HandlerTuple``). A single coloured
    stroke left the open yellow osteocyte at 1.38:1 against the white key
    strip and unlike the black-edged circle drawn on the tissue (author
    decision 2026-10-08, audit proposal P1).
    """
    color = CELL_COLOR[label]
    size = math.sqrt(MARKER_S) * scale
    under = Line2D([], [], linestyle="none", marker=CELL_MARKER[label],
                   markerfacecolor="none", markeredgecolor=CONTRAST[color],
                   markeredgewidth=LW_OPEN_CONTRAST + 0.4, markersize=size)
    top = Line2D([], [], linestyle="none", marker=CELL_MARKER[label],
                 markerfacecolor="none", markeredgecolor=color,
                 markeredgewidth=LW_OPEN_COLOR + 0.4, markersize=size)
    return (under, top)


def add_scalebar(ax, x0, y0, size, bar_um, mpp, pad_frac=0.045,
                 side="right"):
    """Draw a scale bar with its label, sized in microns.

    The bar length is recomputed from the microns-per-pixel scale of the
    field being drawn, never carried over from a previous render at a
    different resolution.

    Args:
        ax: Matplotlib axes whose data coordinates are image pixels.
        x0, y0: Field origin, in the axes' pixel coordinates.
        size: Field edge length, in the same pixels.
        bar_um: Bar length in microns.
        mpp: Microns per pixel for those coordinates.
        pad_frac: Inset from the panel's bottom corner.
        side: "right" (default) or "left": which bottom corner.
    """
    bar_px = bar_um / mpp
    pad = size * pad_frac
    if side == "left":
        x_start = x0 + pad
        x_end = x_start + bar_px
    else:
        x_end = x0 + size - pad
        x_start = x_end - bar_px
    y_bar = y0 + size - pad
    ax.plot([x_start, x_end], [y_bar, y_bar], color="white", linewidth=3.6,
            solid_capstyle="butt", zorder=7)
    ax.plot([x_start, x_end], [y_bar, y_bar], color="black", linewidth=2.2,
            solid_capstyle="butt", zorder=8)
    # Lengths of a millimetre or more read as mm ("2 mm", not "2000 µm").
    label = (f"{bar_um / 1000.0:g} mm" if bar_um >= 1000.0
             else f"{bar_um:g} µm")
    ax.text((x_start + x_end) / 2, y_bar - size * 0.012,
            label, ha="center", va="bottom",
            fontsize=PT_SCALEBAR, color="black",
            bbox=dict(facecolor="white", edgecolor="none", pad=1.0,
                      alpha=0.85), zorder=6)


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------

def save_exact(fig, output_path, fig_w_in=FINAL_WIDTH_IN,
               min_px=MIN_RASTER_PX, emit_vector=True):
    """Save at a dpi that guarantees the raster clears the pixel floor.

    ``bbox_inches`` is deliberately not passed. A tight bounding box
    rescales the output, which silently breaks the contract between the
    declared point sizes and the printed point sizes; that is the defect
    this whole export path exists to avoid. Point sizes are physical, so
    dpi affects only the raster, and the dpi is raised until the pixel
    width clears the floor rather than padding the figure to a round
    pixel count.

    Args:
        fig: Matplotlib figure, already sized in inches.
        output_path: Destination path for the raster.
        fig_w_in: Declared figure width in inches.
        min_px: Minimum acceptable raster width in pixels.
        emit_vector: Also write PDF and SVG beside the raster.

    Returns:
        Dict with the achieved dpi, pixel size, printed width in mm, and
        the effective dpi at the declared final width.
    """
    import matplotlib.pyplot as plt  # noqa: F401  (backend already set)

    dpi = int(math.ceil(min_px / fig_w_in))
    while int(round(fig_w_in * dpi)) < min_px:
        dpi += 1

    out_dir = os.path.dirname(os.path.abspath(output_path))
    os.makedirs(out_dir, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, facecolor="white")

    stem, _ = os.path.splitext(output_path)
    if emit_vector:
        # The dpi matters for vector output too: matplotlib resamples every
        # image to it, so without it the H&E photographs in the PDF and SVG
        # are embedded at the figure's default 100 dpi, below the journal's
        # 300 dpi floor for photographs. Text and lines stay vector.
        for ext in (".pdf", ".svg"):
            fig.savefig(stem + ext, dpi=dpi, facecolor="white")

    from PIL import Image
    with Image.open(output_path) as img:
        px_w, px_h = img.size
        preview = img.copy()
    preview.thumbnail((1800, 1800), Image.LANCZOS)
    preview.save(stem + "_preview.png")

    return {"dpi": dpi, "px": (px_w, px_h),
            "printed_mm": px_w / dpi * MM_PER_INCH,
            "dpi_at_final_width": px_w / fig_w_in}


def print_export_report(name, info, fig_h_in, smallest_pt):
    """Print the export-contract check every figure in this set reports.

    Args:
        name: Figure name for the header.
        info: Dict returned by :func:`save_exact`.
        fig_h_in: Figure height in inches.
        smallest_pt: Smallest literal point size drawn.
    """
    print(f"--- {name} render report ---")
    print(f"figure size        : {FINAL_WIDTH_MM:.1f} x "
          f"{fig_h_in * MM_PER_INCH:.1f} mm")
    print(f"raster             : {info['px'][0]} x {info['px'][1]} px "
          f"at {info['dpi']} dpi")
    print(f"printed width      : {info['printed_mm']:.2f} mm "
          f"(declared {FINAL_WIDTH_MM:.1f})")
    ok_dpi = info["dpi_at_final_width"] >= 500
    print(f"dpi at 190 mm      : {info['dpi_at_final_width']:.1f} "
          f"({'PASS' if ok_dpi else 'FAIL'} >= 500)")
    print(f"raster >= {MIN_RASTER_PX} px  : "
          f"{'PASS' if info['px'][0] >= MIN_RASTER_PX else 'FAIL'}")
    print(f"smallest text      : {smallest_pt:.1f} pt "
          f"({'PASS' if smallest_pt >= MIN_TEXT_PT else 'FAIL'} "
          f">= {MIN_TEXT_PT})")
    print(f"font resolved to   : {resolved_font()}")
