"""Render a single contact sheet of candidate graphical-abstract fields.

Each tile is a level-0 crop of the whole-slide image with the shipped
classifier's predictions overlaid using the Round 2 marker system: an open
navy square for a predicted osteoblast and an open yellow circle for a
predicted osteocyte. One sheet is produced rather than one image per
candidate, so that reviewing twelve fields costs one image view.

Usage on your own data::

    python paper/analyses/gabstract_contact_sheet.py \\
        --candidates <scan>/finalists.csv \\
        --nuclei-csv <step5>/predicted_nuclei.csv \\
        --wsi-root <dataset> \\
        --mpp <microns per level-0 pixel of your scanner> \\
        --output <scan>/contact_sheet.png

Slides are opened as ``<wsi-root>/images/<slide_id>/<slide_id>.mrxs``, the
layout of the dataset deposit; ``--wsi-template`` changes it. Until
2026-10 this script defaulted to a spacing of 0.2426 µm per pixel; the
spacing is now required.

The sheet is a screening aid, not a publication figure. Palette compliance
with ``paper/figures/figure_specs.md`` is deliberately not attempted beyond
the marker colors, which are kept identical so that the shortlist is judged
on the markers that will actually ship.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import openslide
from PIL import Image, ImageDraw

OB_COLOR = (8, 48, 107)
OC_COLOR = (255, 217, 47)


def build_arg_parser() -> argparse.ArgumentParser:
    """Construct the command-line interface.

    Returns:
        Configured ``argparse.ArgumentParser``.
    """
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--candidates", type=Path, required=True,
                   help="CSV with slide_id,x0,y0 columns.")
    p.add_argument("--nuclei-csv", type=Path, required=True,
                   help="Cohort-wide predicted-nuclei table.")
    p.add_argument("--wsi-root", type=Path, required=True,
                   help="Root of the whole-slide image archive.")
    p.add_argument("--wsi-template", type=str,
                   default="images/{slide_id}/{slide_id}.mrxs",
                   help="Slide path under --wsi-root; {slide_id} is replaced.")
    p.add_argument("--field-um", type=float, default=250.0)
    p.add_argument("--mpp", type=float, required=True,
                   help="Microns per level-0 pixel of the whole-slide images.")
    p.add_argument("--tile-px", type=int, default=430,
                   help="Rendered tile edge in pixels.")
    p.add_argument("--cols", type=int, default=4)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--stats-out", type=Path, default=None,
                   help="Optional CSV of per-tile tissue statistics.")
    return p


def load_candidates(path: Path) -> list[dict]:
    """Read the candidate table.

    Args:
        path: CSV with at least ``slide_id``, ``x0`` and ``y0``.

    Returns:
        List of candidate dictionaries.
    """
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh))


def nuclei_index(path: Path, slides: set[str]) -> dict[str, np.ndarray]:
    """Load per-nucleus coordinates and labels for the given slides.

    Args:
        path: Cohort-wide predicted-nuclei CSV.
        slides: Slide identifiers to retain.

    Returns:
        Mapping from slide identifier to an ``(N, 3)`` array of
        ``x, y, is_osteoblast``.
    """
    import pandas as pd

    parts: dict[str, list] = {}
    for chunk in pd.read_csv(path, chunksize=500_000):
        sub = chunk[chunk["slide_id"].isin(slides)]
        for sid, g in sub.groupby("slide_id"):
            arr = np.column_stack([
                g["x_wsi"].to_numpy(),
                g["y_wsi"].to_numpy(),
                (g["predicted_label"].to_numpy() == "osteoblast").astype(float),
            ])
            parts.setdefault(sid, []).append(arr)
    return {k: np.vstack(v) for k, v in parts.items()}


def tissue_fraction(rgb: np.ndarray) -> tuple[float, float]:
    """Estimate how much of a tile is tissue and how much is eosinophilic.

    Args:
        rgb: ``(H, W, 3)`` uint8 array.

    Returns:
        Tuple of (tissue fraction, eosin-dominant fraction of the tile).
        Tissue is anything darker than a near-white background; the eosin
        proxy flags pixels whose red channel clearly exceeds green, which
        is what dense mineralized matrix looks like in H&E.
    """
    arr = rgb.astype(np.int16)
    lum = arr.mean(axis=2)
    tissue = lum < 220
    eosin = tissue & ((arr[..., 0] - arr[..., 1]) > 18)
    n = float(tissue.size)
    return float(tissue.sum()) / n, float(eosin.sum()) / n


def main(argv: list[str] | None = None) -> int:
    """Entry point.

    Args:
        argv: Optional argument vector for testing.

    Returns:
        Process exit status.
    """
    args = build_arg_parser().parse_args(argv)
    cands = load_candidates(args.candidates)
    slides = {c["slide_id"] for c in cands}
    nuc = nuclei_index(args.nuclei_csv, slides)

    field_px = int(round(args.field_um / args.mpp))
    scale = args.tile_px / field_px

    label_h = 26
    cols = args.cols
    rows = (len(cands) + cols - 1) // cols
    sheet = Image.new("RGB",
                      (cols * (args.tile_px + 6) + 6,
                       rows * (args.tile_px + label_h + 6) + 6),
                      (255, 255, 255))
    draw_sheet = ImageDraw.Draw(sheet)
    stats = []

    for i, c in enumerate(cands):
        sid = c["slide_id"]
        x0, y0 = int(float(c["x0"])), int(float(c["y0"]))
        wsi_path = args.wsi_root / args.wsi_template.format(slide_id=sid)
        slide = openslide.OpenSlide(str(wsi_path))
        tile = slide.read_region((x0, y0), 0,
                                 (field_px, field_px)).convert("RGB")
        slide.close()

        tf, ef = tissue_fraction(np.asarray(tile))
        tile = tile.resize((args.tile_px, args.tile_px), Image.LANCZOS)
        d = ImageDraw.Draw(tile)

        pts = nuc.get(sid)
        n_ob = n_oc = 0
        if pts is not None:
            sel = ((pts[:, 0] >= x0) & (pts[:, 0] < x0 + field_px) &
                   (pts[:, 1] >= y0) & (pts[:, 1] < y0 + field_px))
            for px, py, ob in pts[sel]:
                cx = (px - x0) * scale
                cy = (py - y0) * scale
                if ob > 0.5:
                    n_ob += 1
                    d.rectangle([cx - 4, cy - 4, cx + 4, cy + 4],
                                outline=OB_COLOR, width=2)
                else:
                    n_oc += 1
                    d.ellipse([cx - 4, cy - 4, cx + 4, cy + 4],
                              outline=OC_COLOR, width=2)

        col, row = i % cols, i // cols
        ox = 6 + col * (args.tile_px + 6)
        oy = 6 + row * (args.tile_px + label_h + 6)
        sheet.paste(tile, (ox, oy))
        caption = (f"[{i + 1}] {c.get('public_id', sid)}  "
                   f"OB {n_ob} / OC {n_oc}  tissue {tf:.0%} eosin {ef:.0%}")
        draw_sheet.text((ox + 2, oy + args.tile_px + 6), caption,
                        fill=(0, 0, 0))
        stats.append({
            "idx": i + 1, "slide_id": sid,
            "public_id": c.get("public_id", ""),
            "x0": x0, "y0": y0,
            "field_um": args.field_um,
            "n_ob": n_ob, "n_oc": n_oc, "n_total": n_ob + n_oc,
            "tissue_frac": round(tf, 4), "eosin_frac": round(ef, 4),
        })
        print(f"[{i + 1}] {sid} ({x0},{y0}) OB={n_ob} OC={n_oc} "
              f"tissue={tf:.3f} eosin={ef:.3f}", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.output)
    print(f"sheet: {sheet.size[0]} x {sheet.size[1]} -> {args.output}")

    if args.stats_out:
        with args.stats_out.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(stats[0].keys()))
            w.writeheader()
            w.writerows(stats)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
