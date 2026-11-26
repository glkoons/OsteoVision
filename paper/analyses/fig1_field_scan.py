#!/usr/bin/env python3
"""Find candidate Figure 1 fields on one slide from the pipeline's own outputs.

Figure 1 (``paper/figures/fig1_pipeline_overview.py``) shows one slide at two
scales: a *detail* field (about 200 µm) in panels B, D, E and F, and a
*wide* field (about 2 mm) in panels A and C that contains it. This script
does the measuring that precedes choosing them. It reads only pipeline
outputs and annotations, never the whole-slide image, unless you ask for
the optional tissue measurement of the wide field.

Three subcommands, run in this order:

``grid``
    Scores every detail-sized window of a stride grid over a search region
    on bone fraction, bone-surface length, HoVer-Net detection count and
    expert dot counts, writes the full table, and prints the windows that
    pass the stage-1 constraints ranked by the stage-1 score.

``differ``
    Re-scans the same grid against the shipped-classifier prediction table
    and keeps only windows in which panels E and F of Figure 1 visibly
    differ (enough detections fall outside the analysis band), then ranks
    them. This is the stage that chose the published detail field.

``wide``
    Measures candidate wide-field placements around a chosen detail field:
    bone fraction from the mask, the detail box's clearance from the wide
    field's left and right edges, and (with ``--wsi --tissue-level``) the
    tissue fraction read from the slide.

The final choice among the top candidates is a human one, made by looking
at them: the scans narrow the field, they do not pick it.

Provenance. This script is a faithful, parameterized rewrite of two in-line
scans run on 2026-08-11 that were never saved to the repository. With the
published inputs and the default thresholds it reproduces the published
scan table ``fig1_tight_scan.csv`` byte for byte (stage 1, ``grid``) and
the published six-candidate shortlist (stage 2, ``differ``). Two
behaviours are kept on purpose for that reason: the bone-surface length
counts boundary pixels with periodic wrap-around (``numpy.roll``), and the
mask window edge is ``int(field_px * mask_scale)`` rather than a rounded
value.

Usage on your own data::

    python paper/analyses/fig1_field_scan.py grid \\
        --bone-mask <step2>/tissue_masks/<slide>_bone.tif \\
        --hovernet-json <step3>/hovernet/<slide>.json \\
        [--xml <dataset>/annotations/<slide>.xml] \\
        --wsi <dataset>/images/<slide>/<slide>.mrxs \\
        --region <x_min> <x_max> <y_min> <y_max> \\
        --output <scan>/fig1_tight_scan.csv

    python paper/analyses/fig1_field_scan.py differ  (same inputs) \\
        --predictions <predictions>/region_predictions.csv \\
        --output <scan>/fig1_differ_candidates.csv

    python paper/analyses/fig1_field_scan.py wide \\
        --bone-mask ... --wsi ... \\
        --tight-xy <x> <y> --tight-size <px> --wide-size <px> \\
        --y0 <y> --x0 <x1> <x2> ... [--tissue-level 3] \\
        --output <scan>/fig1_wide_candidates.csv

``--wsi`` is used only to read the slide's pixel spacing and level-0
width (for the mask scale); pass ``--mpp`` and ``--mask-scale`` instead on
a machine that cannot open the slide. ``--region`` bounds the search; a
region a few hundred micrometres across around the area you want to
illustrate keeps the scan fast. Without ``--xml`` the expert-dot columns,
constraints and score terms are dropped, so the scan works on a slide with
no ground truth. ``--predictions`` is the per-nucleus table written by
``paper/analyses/fig1_extract_real_predictions.py`` for a region covering the
search region.
"""

from __future__ import annotations

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# inputs
# ---------------------------------------------------------------------------

def slide_geometry(args):
    """Return (mpp, mask_scale) from the CLI, opening the slide if needed.

    Args:
        args: Parsed arguments with ``wsi``, ``mpp``, ``mask_scale`` and
            ``bone_mask``.

    Returns:
        Tuple of microns per level-0 pixel and mask pixels per level-0
        pixel.

    Raises:
        SystemExit: If neither the slide nor the flags give a value.
    """
    mpp, scale = args.mpp, args.mask_scale
    if (mpp is None or scale is None) and args.wsi:
        import openslide
        import tifffile
        slide = openslide.OpenSlide(str(args.wsi))
        try:
            if mpp is None and "openslide.mpp-x" in slide.properties:
                mpp = float(slide.properties["openslide.mpp-x"])
            wsi_w = slide.level_dimensions[0][0]
        finally:
            slide.close()
        if scale is None:
            with tifffile.TiffFile(str(args.bone_mask)) as tif:
                scale = tif.pages[0].shape[1] / wsi_w
    if mpp is None or scale is None:
        raise SystemExit("need the pixel spacing and the mask scale: pass "
                         "--wsi, or --mpp and --mask-scale")
    return float(mpp), float(scale)


def read_mask_region(mask_path, x0, x1, y0, y1, scale):
    """Read a window of mask page 0 covering level-0 [x0, x1) x [y0, y1)."""
    import tifffile
    import zarr
    with tifffile.TiffFile(str(mask_path)) as tif:
        z = zarr.open(tif.pages[0].aszarr(), mode="r")
        return np.asarray(z[int(y0 * scale):int(y1 * scale),
                            int(x0 * scale):int(x1 * scale)])


def expert_dots(xml_path, ob_group, oc_group):
    """Single-coordinate ASAP annotations of the two dot groups."""
    gt = {ob_group: [], oc_group: []}
    for ann in ET.parse(str(xml_path)).iter("Annotation"):
        group = ann.get("PartOfGroup")
        if group in gt:
            coords = ann.findall(".//Coordinate")
            if len(coords) == 1:
                gt[group].append((float(coords[0].get("X")),
                                  float(coords[0].get("Y"))))
    return (np.array(gt[ob_group]).reshape(-1, 2),
            np.array(gt[oc_group]).reshape(-1, 2))


def detections(json_path):
    """Centroids from an original-format HoVer-Net JSON (``nuc`` key)."""
    with open(json_path, "r") as handle:
        data = json.load(handle)
    if "nuc" not in data:
        raise SystemExit(f"{json_path}: not original-format HoVer-Net "
                         "output (no 'nuc' key)")
    return np.array([v["centroid"] for v in data["nuc"].values()],
                    dtype=float).reshape(-1, 2)


def count_in(points, x0, y0, size):
    """Points in the half-open square [x0, x0+size) x [y0, y0+size)."""
    if len(points) == 0:
        return 0
    return int(((points[:, 0] >= x0) & (points[:, 0] < x0 + size)
                & (points[:, 1] >= y0) & (points[:, 1] < y0 + size)).sum())


def field_px(args, mpp):
    """Detail-field edge in level-0 pixels (``--field-px`` or ``--field-um``)."""
    return int(args.field_px) if args.field_px else int(round(args.field_um
                                                              / mpp))


def windows(region, size, stride):
    """Window origins in raster order (rows of y, then x), as published."""
    rx0, rx1, ry0, ry1 = region
    for y0 in range(ry0, ry1 - size, stride):
        for x0 in range(rx0, rx1 - size, stride):
            yield x0, y0


def normalized(col):
    """Column divided by its maximum, as in the published score."""
    return col / col.max()


# ---------------------------------------------------------------------------
# stage 1: grid
# ---------------------------------------------------------------------------

def run_grid(args):
    """Score the stride grid and write the full table."""
    mpp, scale = slide_geometry(args)
    size = field_px(args, mpp)
    stride = args.stride_px or max(1, size // 5)
    rx0, rx1, ry0, ry1 = args.region
    bone = read_mask_region(args.bone_mask, rx0, rx1, ry0, ry1,
                            scale) == args.bone_label
    det = detections(args.hovernet_json)
    have_gt = bool(args.xml)
    if have_gt:
        ob, oc = expert_dots(args.xml, args.ob_group, args.oc_group)
    ms = int(size * scale)
    rows = []
    for x0, y0 in windows(args.region, size, stride):
        mx0 = int((x0 - rx0) * scale)
        my0 = int((y0 - ry0) * scale)
        sub = bone[my0:my0 + ms, mx0:mx0 + ms]
        if sub.shape != (ms, ms):
            continue
        edge = int((sub ^ np.roll(sub, 1, 0)).sum()
                   + (sub ^ np.roll(sub, 1, 1)).sum())
        row = [x0, y0, float(sub.mean()), edge, count_in(det, x0, y0, size)]
        if have_gt:
            row += [count_in(ob, x0, y0, size), count_in(oc, x0, y0, size)]
        rows.append(tuple(row))
    cols = ["x0", "y0", "bone_frac", "surface_px", "n_det"]
    if have_gt:
        cols += ["n_ob", "n_oc"]
    table = pd.DataFrame(rows, columns=cols)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False)

    keep = ((table.bone_frac > args.bone_min) & (table.bone_frac < args.bone_max)
            & (table.n_det >= args.min_det))
    if have_gt:
        keep &= (table.n_ob >= args.min_ob) & (table.n_oc >= args.min_oc)
    sel = table[keep].copy()
    print(f"field {size} px ({size * mpp:.1f} µm), stride {stride} px, "
          f"{len(table)} windows scanned, {len(sel)} pass stage 1")
    if len(sel):
        # Term order matches the published scan, so the floating-point sums
        # (and therefore any near-ties) are identical.
        if have_gt:
            sel["score"] = (normalized(sel.n_det) + normalized(sel.n_ob)
                            + normalized(sel.surface_px))
        else:
            sel["score"] = normalized(sel.n_det) + normalized(sel.surface_px)
        sel = sel.sort_values("score", ascending=False)
        print(sel.head(args.top).to_string(index=False))
        if args.shortlist:
            sel.to_csv(args.shortlist, index=False)
    return 0


# ---------------------------------------------------------------------------
# stage 2: panels E and F must differ
# ---------------------------------------------------------------------------

def run_differ(args):
    """Keep windows in which panel F visibly drops detections from panel E."""
    mpp, scale = slide_geometry(args)
    size = field_px(args, mpp)
    stride = args.stride_px or max(1, size // 5)
    rx0, rx1, ry0, ry1 = args.region
    bone = read_mask_region(args.bone_mask, rx0, rx1, ry0, ry1,
                            scale) == args.bone_label
    have_gt = bool(args.xml)
    if have_gt:
        ob, oc = expert_dots(args.xml, args.ob_group, args.oc_group)
    pred = pd.read_csv(args.predictions)
    for col in ("x_wsi", "y_wsi", "in_band", "predicted_label"):
        if col not in pred.columns:
            raise SystemExit(f"{args.predictions}: no column {col!r}")
    px = pred.x_wsi.to_numpy()
    py = pred.y_wsi.to_numpy()
    inb = pred.in_band.astype(bool).to_numpy()
    lab = pred.predicted_label.fillna("none").to_numpy()
    ms = int(size * scale)
    rows = []
    for x0, y0 in windows(args.region, size, stride):
        m = (px >= x0) & (px < x0 + size) & (py >= y0) & (py < y0 + size)
        n = int(m.sum())
        if n < args.min_det:
            continue
        nin = int(inb[m].sum())
        nout = n - nin
        if nout / n < args.min_frac_out:
            continue
        if have_gt:
            nob, noc = count_in(ob, x0, y0, size), count_in(oc, x0, y0, size)
            if nob < args.min_ob or noc < args.min_oc:
                continue
        mx0 = int((x0 - rx0) * scale)
        my0 = int((y0 - ry0) * scale)
        sub = bone[my0:my0 + ms, mx0:mx0 + ms]
        if sub.shape != (ms, ms):
            continue
        bf = float(sub.mean())
        if not args.bone_min < bf < args.bone_max:
            continue
        pl = lab[m]
        row = [x0, y0, bf, n, nin, nout, round(nout / n, 3)]
        if have_gt:
            row += [nob, noc]
        row += [int((pl == "osteoblast").sum()), int((pl == "osteocyte").sum())]
        rows.append(tuple(row))
    cols = ["x0", "y0", "bone_frac", "n_det", "n_in_band", "n_out_band",
            "frac_out"]
    if have_gt:
        cols += ["gt_ob", "gt_oc"]
    cols += ["pred_ob", "pred_oc"]
    table = pd.DataFrame(rows, columns=cols)
    print(f"field {size} px ({size * mpp:.1f} µm), stride {stride} px: "
          f"{len(table)} windows meet every constraint")
    if len(table):
        score = normalized(table.n_det)
        if have_gt:
            score = score + normalized(table.gt_ob) + normalized(table.gt_oc)
        table["score"] = (score + normalized(table.frac_out)
                          + table.pred_oc / max(table.pred_oc.max(), 1))
        table = table.sort_values("score", ascending=False,
                                  kind="mergesort").reset_index(drop=True)
        table.insert(0, "rank", np.arange(1, len(table) + 1))
        print(table.head(args.top).to_string(index=False))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False)
    return 0


# ---------------------------------------------------------------------------
# wide field
# ---------------------------------------------------------------------------

def run_wide(args):
    """Measure candidate wide-field placements around a detail field."""
    mpp, scale = slide_geometry(args)
    tx, ty = args.tight_xy
    size, tsize = args.wide_size, args.tight_size
    slide = None
    if args.tissue_level is not None:
        if not args.wsi:
            raise SystemExit("--tissue-level reads the slide; pass --wsi")
        import openslide
        slide = openslide.OpenSlide(str(args.wsi))
    rows = []
    for x0 in args.x0:
        y0 = args.y0
        m = read_mask_region(args.bone_mask, x0, x0 + size, y0, y0 + size,
                             scale)
        row = {"x0": x0, "y0": y0, "size_px": size,
               "size_mm": round(size * mpp / 1000.0, 3),
               "bone_frac": round(float((m == args.bone_label).mean()), 4),
               "margin_left_px": tx - x0,
               "margin_right_px": (x0 + size) - (tx + tsize),
               "margin_top_px": ty - y0,
               "margin_bottom_px": (y0 + size) - (ty + tsize)}
        if slide is not None:
            down = int(slide.level_downsamples[args.tissue_level])
            rgb = np.array(slide.read_region(
                (x0, y0), args.tissue_level,
                (size // down, size // down)).convert("RGB"))
            gray = rgb.mean(axis=2)
            row["tissue_frac"] = round(float(((gray >= 40)
                                              & (gray < 205)).mean()), 4)
        row["contains_detail"] = min(row["margin_left_px"],
                                     row["margin_right_px"],
                                     row["margin_top_px"],
                                     row["margin_bottom_px"]) >= 0
        rows.append(row)
    if slide is not None:
        slide.close()
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(args.output, index=False)
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser():
    """Construct the command-line interface with three subcommands."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--bone-mask", type=Path, required=True,
                        help="Step 2 multi-class tissue mask TIFF")
        sp.add_argument("--wsi", type=Path, default=None,
                        help="Slide, read for pixel spacing and width only")
        sp.add_argument("--mpp", type=float, default=None,
                        help="Microns per level-0 pixel (instead of --wsi)")
        sp.add_argument("--mask-scale", type=float, default=None,
                        help="Mask page-0 pixels per level-0 pixel "
                             "(instead of --wsi)")
        sp.add_argument("--bone-label", type=int, default=2,
                        help="Mask value denoting bone core")
        sp.add_argument("--output", type=Path, required=True,
                        help="Destination CSV")

    def grid_inputs(sp):
        sp.add_argument("--xml", type=Path, default=None,
                        help="Optional ASAP XML with expert dots")
        sp.add_argument("--ob-group", default="Osteoblasts")
        sp.add_argument("--oc-group", default="Osteocytes")
        sp.add_argument("--region", type=int, nargs=4, required=True,
                        metavar=("X_MIN", "X_MAX", "Y_MIN", "Y_MAX"),
                        help="Search region, level-0 pixels")
        sp.add_argument("--field-um", type=float, default=200.0,
                        help="Detail-field edge in µm")
        sp.add_argument("--field-px", type=int, default=None,
                        help="Detail-field edge in level-0 px "
                             "(overrides --field-um)")
        sp.add_argument("--stride-px", type=int, default=None,
                        help="Grid stride (default: field / 5)")
        sp.add_argument("--top", type=int, default=10,
                        help="Rows to print")

    g = sub.add_parser("grid", help="stage 1: score the stride grid")
    common(g)
    grid_inputs(g)
    g.add_argument("--hovernet-json", type=Path, required=True,
                   help="Step 3 original-format HoVer-Net JSON")
    g.add_argument("--bone-min", type=float, default=0.30)
    g.add_argument("--bone-max", type=float, default=0.70)
    g.add_argument("--min-det", type=int, default=35)
    g.add_argument("--min-ob", type=int, default=4)
    g.add_argument("--min-oc", type=int, default=6)
    g.add_argument("--shortlist", type=Path, default=None,
                   help="Optional CSV of the ranked stage-1 passes")
    g.set_defaults(func=run_grid)

    d = sub.add_parser("differ", help="stage 2: panels E and F must differ")
    common(d)
    grid_inputs(d)
    d.add_argument("--predictions", type=Path, required=True,
                   help="Per-nucleus CSV from "
                        "paper/analyses/fig1_extract_real_predictions.py")
    d.add_argument("--bone-min", type=float, default=0.15)
    d.add_argument("--bone-max", type=float, default=0.60)
    d.add_argument("--min-det", type=int, default=50)
    d.add_argument("--min-frac-out", type=float, default=0.15,
                   help="Minimum share of detections outside the band")
    d.add_argument("--min-ob", type=int, default=4)
    d.add_argument("--min-oc", type=int, default=4)
    d.set_defaults(func=run_differ)

    w = sub.add_parser("wide", help="measure wide-field placements")
    common(w)
    w.add_argument("--tight-xy", type=int, nargs=2, required=True,
                   metavar=("X", "Y"))
    w.add_argument("--tight-size", type=int, required=True)
    w.add_argument("--wide-size", type=int, required=True)
    w.add_argument("--y0", type=int, required=True,
                   help="Wide-field top edge (level-0 px)")
    w.add_argument("--x0", type=int, nargs="+", required=True,
                   help="Candidate wide-field left edges (level-0 px)")
    w.add_argument("--tissue-level", type=int, default=None,
                   help="Also measure tissue fraction at this pyramid level "
                        "(reads the slide)")
    w.set_defaults(func=run_wide)
    return p


def main(argv=None):
    """Entry point."""
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
