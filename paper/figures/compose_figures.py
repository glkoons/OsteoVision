"""Assemble the multi-panel OsteoVision figures from the panel drawing code.

Figures 2, 3, 4 and 5 are built as one Matplotlib
figure each, in the illustrator's arrangement (``composites`` in
``panel_layouts.yaml``), with bold panel letters. Each panel is drawn by
the same function ``plot_panels.py`` uses for the stand-alone panel, into
its cell of the composite at final print size. Nothing is scaled after
drawing, so the 9 pt text of a panel is 9 pt on the page (v6 item 3).

Outputs per figure, in ``--out``:

- ``<Figure>.pdf``: vector, TrueType fonts embedded (journal artwork rules: vector
  drawings as EPS or PDF with the font embedded);
- ``<Figure>.png`` and ``<Figure>.tif``: raster at ``export.composite_dpi``
  (1000 dpi, the usual journal minimum for bitmapped line drawings);
- ``<Figure>_thumb.png``: a preview at most ``export.thumb_max_px`` on the
  long side, for viewing tools with an image-size limit.

Command line::

    python paper/figures/compose_figures.py --data DIR --values VALUES.json --out OUT
    python paper/figures/compose_figures.py --data DIR --values VALUES.json --out OUT --figures Figure3
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import matplotlib.pyplot as plt  # noqa: E402

import plot_panels as pp  # noqa: E402

COMPOSITE_IDS = ("Figure2", "Figure3", "Figure4", "Figure5", "FigureS3", "FigureS2")


def composite_geometry(name, layout):
    """Cell rectangles (mm, from the lower left) and the figure size.

    Column widths are the widest panel in each column, row heights the
    tallest panel in each row; every panel is drawn to fill its cell so
    the axes line up across rows.

    Returns:
        (fig_w_mm, fig_h_mm, cells) with ``cells`` a list of
        ``(panel_id, letter, x0, y0, w, h, letter_x, letter_y)``.
    """
    comp = layout["composites"][name]
    geo = layout["composites"]["layout"]
    rows = comp["rows"]
    letters = comp.get("letters") or [[p[-1] for p in r] for r in rows]
    sizes = layout["panels"]
    ncol = max(len(r) for r in rows)
    col_w = [max(sizes[r[c]]["size_mm"][0] for r in rows if c < len(r)) for c in range(ncol)]
    row_h = [max(sizes[p]["size_mm"][1] for p in r) for r in rows]
    m, hg, vg = geo["margin_mm"], geo["hgap_mm"], geo["vgap_mm"]
    # A single-panel figure has no letter, so it may drop the letter band.
    band = comp.get("letter_band_mm", geo["letter_band_mm"])
    fig_w = 2 * m + sum(col_w) + hg * (ncol - 1)
    fig_h = 2 * m + sum(h + band for h in row_h) + vg * (len(rows) - 1)
    cells = []
    top = fig_h - m
    for r, row in enumerate(rows):
        x = m
        for c, panel in enumerate(row):
            y0 = top - band - row_h[r]
            cells.append((panel, letters[r][c], x, y0, col_w[c], row_h[r], x, top))
            x += col_w[c] + hg
        top -= band + row_h[r] + vg
    return fig_w, fig_h, cells


def build_composite(name, data_dir, values, layout):
    """Draw composite ``name``; return the figure and the per-panel outputs."""
    pp.apply_style(layout)
    fig_w, fig_h, cells = composite_geometry(name, layout)
    fig = plt.figure(figsize=(fig_w * pp.MM, fig_h * pp.MM))
    outs = {}
    for panel, letter, x0, y0, w, h, lx, ly in cells:
        frame = pp.Frame(fig, x0, y0, w, h)
        outs[panel] = pp.draw_panel_into(frame, panel, data_dir, values, layout)
        if not letter:
            continue
        lt = fig.text(lx / fig_w, ly / fig_h, letter, ha="left", va="top", fontweight="bold",
                      fontsize=layout["style"]["letter_pt"], gid=f"letter|{letter}")
        title = layout["panels"][panel].get("title")
        if title:
            # Panel title on the letter's baseline, centred over the plot
            # area, naming the question the panel answers.
            bb = lt.get_window_extent(fig.canvas.get_renderer())
            _, y = fig.transFigure.inverted().transform((bb.x1, bb.y0))
            pos = outs[panel].axes[0].get_position()
            fig.text((pos.x0 + pos.x1) / 2, y, title, ha="center", va="baseline", fontweight="bold",
                     fontsize=layout["style"]["font_pt"], gid=f"title|{letter}")
    return fig, outs


def save_composite(fig, out_dir, name, layout):
    """Write PDF, PNG, TIFF and a thumbnail; return their paths."""
    from PIL import Image

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dpi = layout["export"]["composite_dpi"]
    paths = {ext: out_dir / f"{name}.{ext}" for ext in ("pdf", "png", "tif")}
    fig.savefig(paths["pdf"], facecolor="white", metadata=pp.PDF_METADATA)
    fig.savefig(paths["png"], dpi=dpi, facecolor="white")
    fig.savefig(paths["tif"], dpi=dpi, facecolor="white",
                pil_kwargs={"compression": "tiff_lzw"})
    with Image.open(paths["png"]) as im:
        thumb = im.convert("RGB")
    thumb.thumbnail((layout["export"]["thumb_max_px"],) * 2, Image.LANCZOS)
    paths["thumb"] = out_dir / f"{name}_thumb.png"
    thumb.save(paths["thumb"])
    return paths


def compose_all(data_dir, values_path, out_dir, layout_path=None, figures=None):
    """Build every requested composite whose panel CSVs are all present."""
    layout = pp.load_layout(layout_path)
    values = pp.load_values(values_path)
    report = []
    for name in figures or COMPOSITE_IDS:
        panels = [p for row in layout["composites"][name]["rows"] for p in row]
        missing = [p for p in panels
                   if pp.find_panel_csv(data_dir, layout["panels"][p]["stem"], required=False) is None]
        if missing:
            report.append((name, f"skipped: no CSV for {missing}"))
            continue
        fig, _ = build_composite(name, data_dir, values, layout)
        w_mm, h_mm = fig.get_figwidth() * 25.4, fig.get_figheight() * 25.4
        paths = save_composite(fig, out_dir, name, layout)
        plt.close(fig)
        report.append((name, f"{w_mm:.1f} x {h_mm:.1f} mm -> "
                             + ", ".join(p.name for p in paths.values())))
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", required=True, help="folder of per-panel CSV files")
    ap.add_argument("--values", required=True, help="VALUES.json from panel_data.py")
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--layout", default=None, help="panel_layouts.yaml (default: beside this file)")
    ap.add_argument("--figures", default=None, help="comma-separated, e.g. Figure3,FigureS3")
    args = ap.parse_args(argv)
    figures = args.figures.split(",") if args.figures else None
    for name, msg in compose_all(args.data, args.values, args.out, args.layout, figures):
        print(f"{name:9s} {msg}")


if __name__ == "__main__":
    main()
