"""Supplementary Figure S4 — one H&E field at low magnification, with cell markers.

Two panels of hematoxylin and eosin (H&E) at one field:

    A. Raw H&E.
    B. The same field with expert ground-truth dot annotations (``--xml``),
       or, for a slide with no ground truth, with the model's classified
       cells (``--predictions``) drawn as open markers.

The scientific content is unchanged from the 2026-06-10 render; this is a
re-export, not a rebuild. What changed, and why:

* **Marker system.** The previous render used the retired orange/teal
  pair. Osteoblast is now a navy (#08306B) **square**, osteocyte a
  yellow (#FFD92F) **circle**, matching Figure 1 and the set-wide rule
  that colour encodes cell type and nothing else (palette in
  ``_common.CELL_STYLE``). Expert annotations are drawn **filled** and
  classifier output **open** with a double stroke, as in Figure 1 (see
  ``_marker_system.py``).
* **Export.** The figure is declared at exactly 190 mm and every text
  size is a literal point size at that width. The previous render passed
  ``bbox_inches="tight"``, which rescaled a figure declared at 12 inches
  down to 10.79 and dragged every point size below the floor with it.
  That is why all five text elements measured under 9 pt, and three under
  the journal's 7 pt hard floor.
* **Scale bars on both panels.** Both panels show the same field at the
  same scale, and the caption said "Scale bar, 200 µm" without
  restricting it to one panel, so the render disagreed with the caption.
* **The counts on the artwork are field-specific.** The previous render
  printed a bare ``OB:OC = 1.9:1``, which reads as the donor's ratio
  rather than this field's. The Discussion's donor-level ratio is a
  different number computed over a different population, so the artwork
  now names the field explicitly.

Every input is given on the command line; there are no default fields
and no cohort constants. ``<dataset>`` below is the reader's own data root.

Usage on your own data::

    python paper/figures/figS4_field.py \\
        --wsi <dataset>/images/<slide>/<slide>.mrxs \\
        [--xml <dataset>/annotations/<slide>.xml] \\
        [--predictions <predictions>/region_predictions.csv] \\
        --crop-x <x> --crop-y <y> --crop-size <px> [--level <n>] \\
        --output figS4.png

At least one of ``--xml`` and ``--predictions`` is required. With
``--xml`` panel B shows the expert annotations (filled markers); with
only ``--predictions`` (a slide with no ground truth) it shows the
model's classified cells (open markers). ``--predictions`` is the
per-nucleus table from ``paper/analyses/fig1_extract_real_predictions.py``, and
only rows that pass both of its gates (``in_band`` and
``passes_filter``) are drawn, as in the graphical abstract.

The published S4 uses ``--xml``, ``--crop-size 2400`` (582 µm, read at
level 0) and ``--scalebar-um 100``. The field was chosen by a grid search
for the window with the most expert osteoblast annotations and then
cropped to center the bone. The slide and crop origin of the published
field are not part of the public release. ``test_histology_figures.py``
checks that the published command reproduces the published PNG byte for
byte when given a private fixture manifest.
"""

from __future__ import annotations

import argparse
import os
import sys
import xml.etree.ElementTree as ET

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from _marker_system import (FINAL_WIDTH_IN, MM_PER_INCH,
                            PT_ANNOTATION, PT_KEY, PT_PANEL_TITLE,
                            PT_SCALEBAR, add_scalebar, apply_rc_params,
                            draw_expert, draw_model, expert_handle,
                            model_handle, print_export_report, save_exact)

# No default crop: a default would be one slide's coordinates silently
# applied to another.

SCALEBAR_UM = 200


def parse_expert_dots(xml_path, ob_group="Osteoblasts",
                      oc_group="Osteocytes"):
    """Parse expert osteoblast and osteocyte dots from an ASAP XML file.

    Only single-coordinate annotations are dots; polygons in the same
    groups are a different annotation class and are ignored.

    Args:
        xml_path: Path to the ASAP annotation XML.
        ob_group, oc_group: ASAP ``PartOfGroup`` names of the two dot
            groups (``--ob-group`` / ``--oc-group``).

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


def load_model_points(csv_path):
    """Load classified cells from a shipped-classifier prediction table.

    Only rows passing both gates the table carries, ``in_band`` and
    ``passes_filter``, are returned, so a detection the shipped pipeline
    discards is never drawn as model output.

    Args:
        csv_path: CSV from ``paper/analyses/fig1_extract_real_predictions.py``.

    Returns:
        Dict mapping "osteoblast"/"osteocyte" to an (N, 2) float array of
        level-0 pixel coordinates.

    Raises:
        SystemExit: If a required column is missing.
    """
    import pandas as pd

    frame = pd.read_csv(csv_path)
    required = {"x_wsi", "y_wsi", "predicted_label", "in_band",
                "passes_filter"}
    missing = required - set(frame.columns)
    if missing:
        raise SystemExit(f"{csv_path} lacks required columns: "
                         f"{sorted(missing)}")
    kept = frame[frame.in_band.astype(bool)
                 & frame.passes_filter.astype(bool)]
    return {lab: kept.loc[kept.predicted_label == lab,
                          ["x_wsi", "y_wsi"]].to_numpy(float).reshape(-1, 2)
            for lab in ("osteoblast", "osteocyte")}


def read_crop(wsi_path, x0, y0, size, target_px, level=None,
              mpp_override=None):
    """Read the figure's field from a whole-slide image.

    Picks the pyramid level whose native resolution still meets
    ``target_px`` across the field, so the panel is not upsampled from a
    coarser level than necessary. The previous render read this field at
    a fixed level 2, giving 1000 px for a panel far wider than that.

    Args:
        wsi_path: Path to the whole-slide image.
        x0, y0: Field origin, in level-0 pixels.
        size: Field edge length, in level-0 pixels.
        target_px: Desired output edge length, in pixels.
        level: Pyramid level to read (``--level``); ``None`` chooses it
            from ``target_px`` as described above.
        mpp_override: Pixel spacing (``--mpp``), used only if the slide
            records none. There is no built-in fallback value.

    Returns:
        Tuple of (RGB uint8 array, microns per level-0 pixel, level used).
    """
    import openslide

    slide = openslide.OpenSlide(wsi_path)
    raw = slide.properties.get("openslide.mpp-x")
    if raw is not None:
        mpp = float(raw)
    elif mpp_override is not None:
        mpp = float(mpp_override)
    else:
        raise SystemExit("the slide records no openslide.mpp-x; pass --mpp "
                         "from the scanner's metadata")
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
    return arr, mpp, level


def setup_panel(ax, x0, y0, size, title):
    """Configure a panel's axes to level-0 pixel coordinates."""
    ax.set_xlim(x0, x0 + size)
    ax.set_ylim(y0 + size, y0)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_linewidth(0.5)
        spine.set_color("#666666")
    ax.set_title(title, fontsize=PT_PANEL_TITLE, fontweight="bold",
                 loc="left", pad=3)


def build_figure(args):
    """Render the two-panel figure and return it with its diagnostics."""
    apply_rc_params()

    x0, y0, size = args.crop_x, args.crop_y, args.crop_size

    margin_x = 0.06
    gap_x = 0.12
    panel_w = (FINAL_WIDTH_IN - 2 * margin_x - gap_x) / 2.0
    panel_h = panel_w
    title_h = 0.20
    key_h = 0.72
    margin_top = 0.04
    margin_bottom = 0.06
    fig_h = margin_top + title_h + panel_h + key_h + margin_bottom

    target_px = int(panel_w * 520)      # a little above the export dpi
    img, mpp, level = read_crop(args.wsi, x0, y0, size, target_px,
                                level=args.level, mpp_override=args.mpp)
    # Panel B: expert annotations when supplied, otherwise model output.
    if args.xml:
        source = "expert"
        points = parse_expert_dots(args.xml, args.ob_group, args.oc_group)
    else:
        source = "model"
        points = load_model_points(args.predictions)

    def clip(pts):
        if len(pts) == 0:
            return pts
        keep = ((pts[:, 0] >= x0) & (pts[:, 0] < x0 + size)
                & (pts[:, 1] >= y0) & (pts[:, 1] < y0 + size))
        return pts[keep]

    ob = clip(points["osteoblast"])
    oc = clip(points["osteocyte"])
    if source == "expert":
        draw, handle = draw_expert, expert_handle
        title_b, noun = "B.  Expert ground truth", "Expert"
        counts_lead = "Counts in this field only"
    else:
        draw, handle = draw_model, model_handle
        title_b, noun = "B.  OsteoVision output", "Classifier"
        counts_lead = "Classifier counts in this field only"

    fig = plt.figure(figsize=(FINAL_WIDTH_IN, fig_h))

    def panel_axes(col):
        left = (margin_x + col * (panel_w + gap_x)) / FINAL_WIDTH_IN
        bottom = 1.0 - (margin_top + title_h + panel_h) / fig_h
        return fig.add_axes([left, bottom, panel_w / FINAL_WIDTH_IN,
                             panel_h / fig_h])

    ax_a = panel_axes(0)
    setup_panel(ax_a, x0, y0, size, "A.  H&E")
    ax_a.imshow(img, extent=(x0, x0 + size, y0 + size, y0),
                interpolation="antialiased", zorder=1)
    add_scalebar(ax_a, x0, y0, size, args.scalebar_um, mpp)

    ax_b = panel_axes(1)
    setup_panel(ax_b, x0, y0, size, title_b)
    ax_b.imshow(img, extent=(x0, x0 + size, y0 + size, y0),
                interpolation="antialiased", zorder=1)
    draw(ax_b, ob, "osteoblast")
    draw(ax_b, oc, "osteocyte")
    # Both panels show the same field at the same scale, so both carry a
    # bar rather than leaving the reader to infer it.
    add_scalebar(ax_b, x0, y0, size, args.scalebar_um, mpp)

    ratio = len(ob) / len(oc) if len(oc) else float("nan")

    key_ax = fig.add_axes([0.0, (margin_bottom + key_h * 0.42) / fig_h,
                           1.0, key_h * 0.58 / fig_h])
    key_ax.set_axis_off()
    key_ax.legend([handle("osteoblast"), handle("osteocyte")],
                  [f"{noun} osteoblast", f"{noun} osteocyte"],
                  loc="center", ncol=2, frameon=False, fontsize=PT_KEY,
                  handlelength=1.6, columnspacing=2.2, handletextpad=0.5,
                  borderpad=0.0)

    # The counts name their field explicitly, because a bare ratio reads
    # as the donor's ratio, which is a different number computed over a
    # different population. They sit below the panels rather than inside
    # panel B: at 9 pt this string spans most of the panel width, and
    # placed in the image it overlapped and hid the scale bar.
    # Kept short enough to fit 190 mm at 9 pt; the caption carries the
    # rest, namely that donor- and cohort-level ratios are computed over a
    # different population and differ from this value.
    fig.text(0.5, (margin_bottom + key_h * 0.10) / fig_h,
             f"{counts_lead}: {len(ob)} osteoblasts, "
             f"{len(oc)} osteocytes ({ratio:.2f}:1)",
             ha="center", va="bottom", fontsize=PT_ANNOTATION,
             color="#333333")

    diag = {"mpp_um_px": mpp, "pyramid_level_read": level,
            "field_um": size * mpp, "panel_b_source": source,
            f"{source}_osteoblast": int(len(ob)),
            f"{source}_osteocyte": int(len(oc)), "ratio_this_field": ratio,
            "image_px": img.shape[1]}
    return fig, diag, fig_h


def parse_args(argv=None):
    """Build the command-line interface."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--wsi", required=True,
                   help="Whole-slide image for the H&E field")
    p.add_argument("--xml", default=None,
                   help="ASAP XML with expert dot annotations (panel B)")
    p.add_argument("--predictions", default=None,
                   help="Per-nucleus CSV from "
                        "paper/analyses/fig1_extract_real_predictions.py; drawn in "
                        "panel B as model output when no --xml is given")
    p.add_argument("--output", required=True, help="Output raster path")
    p.add_argument("--crop-x", type=int, required=True,
                   help="Field origin x, level-0 pixels")
    p.add_argument("--crop-y", type=int, required=True,
                   help="Field origin y, level-0 pixels")
    p.add_argument("--crop-size", type=int, required=True,
                   help="Field edge length, level-0 pixels")
    p.add_argument("--level", type=int, default=None,
                   help="Pyramid level to read (default: the coarsest level "
                        "that still fills the panel at export resolution)")
    p.add_argument("--mpp", type=float, default=None,
                   help="Microns per level-0 pixel, used only if the slide "
                        "records none")
    p.add_argument("--scalebar-um", type=float, default=SCALEBAR_UM,
                   help="Scale-bar length in microns")
    p.add_argument("--ob-group", default="Osteoblasts",
                   help="ASAP group name of the osteoblast dots")
    p.add_argument("--oc-group", default="Osteocytes",
                   help="ASAP group name of the osteocyte dots")
    args = p.parse_args(argv)
    if not args.xml and not args.predictions:
        p.error("panel B needs --xml (expert annotations) or --predictions "
                "(model output); a second copy of panel A is not a figure")
    return args


def main(argv=None):
    """Render Supplementary Figure S4 and report its verification numbers."""
    args = parse_args(argv)
    for flag in ("wsi", "xml", "predictions"):
        path = getattr(args, flag)
        if path is not None and not os.path.exists(path):
            raise SystemExit(f"missing input for --{flag}: {path}")

    fig, diag, fig_h = build_figure(args)
    info = save_exact(fig, args.output)
    plt.close(fig)

    print_export_report("Supplementary S4", info, fig_h,
                        min(PT_PANEL_TITLE, PT_SCALEBAR, PT_KEY,
                            PT_ANNOTATION))
    for key in sorted(diag):
        value = diag[key]
        if isinstance(value, float):
            print(f"{key:22s}: {value:.4f}")
        else:
            print(f"{key:22s}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
