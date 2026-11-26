"""Screen candidate graphical-abstract fields from a per-nucleus prediction table.

Scores a sliding grid of square fields on every slide of a per-nucleus
prediction table (one row per classified nucleus, with columns
``slide_id``, ``x_wsi``, ``y_wsi``, ``predicted_label`` and
``bone_surface_dist_um``), and writes a ranked shortlist. It needs no
whole-slide image and no expert annotation.

What a field must show, and how this screen measures it
-------------------------------------------------------
The graphical abstract shows one H&E field and the same field with the
model's per-nucleus classification. The field criteria, from the
2026-08-11 rebuild specification, are, in priority order:

1. visible osteocyte lacunae in bone matrix;
2. a trabecular surface with osteoblasts along it;
3. at least 40 classified cells, both classes represented;
4. a field width of about 200 to 300 µm;
5. not dominated by marrow or by empty slide.

Criteria 1 and 2 are histological, so this screen measures proxies built
from the classifier's own spatial feature, the distance to the bone
surface. How each criterion is implemented here:

1. an osteocyte at least ``--deep-um`` (12 µm) from the surface counts as
   embedded in matrix; at least ``--min-deep-oc`` (5) are required, and
   their count scores up to 40 at weight 0.30;
2. an osteoblast within ``--surface-um`` (8 µm) of the surface counts as
   lining it; at least ``--min-surface-ob`` (5) are required, scored up
   to 40 at weight 0.30;
3. ``--min-cells`` (40) classified cells and ``--min-per-class`` (8) of
   each class are required;
4. ``--field-um`` (250 µm) sets the field width;
5. **not measured here**: it needs the bone mask, and the refinement pass
   (``paper/analyses/gabstract_field_refine.py``) and the visual step cover it.

Two score terms go beyond the specification: class balance,
``min(n_ob, n_oc) / n_total`` at weight 100 (a field that is 95 % one
class reads as one class), and density, ``min(n_total, 200)`` at weight
0.20. Overlapping fields are suppressed per slide (origins at least one
field width apart) and at most ``--per-slide-cap`` fields survive per
slide. Fields are ranked by score with a deterministic tie-break.

This is a *screening* pass only: the classification it reads may be an
older table without the morphology columns or the shipped lacuna filter.
Re-extract every shortlisted field with
``paper/analyses/fig1_extract_real_predictions.py`` before rendering it, so that
the shipped nine-feature model, the morphology columns and the
verification report all come from the canonical path. The final choice
among the verified finalists is a human one made by looking at them; the
published field was not the screen's top candidate.

Usage on your own data::

    python paper/analyses/gabstract_field_scan.py \\
        --nuclei-csv <step5>/predicted_nuclei.csv \\
        --mpp <microns per level-0 pixel of your scanner> \\
        [--slide-donor-csv <results>/cell_counts_compiled.csv \\
         --donors 3,4,5] [--slides SLIDE_A,SLIDE_B] \\
        --output <scan>/ga_candidates.csv

``--slide-donor-csv`` is any table with a slide column and a donor column
(by default ``slide_id`` and ``donor_id``, as in the compiled count table
of step 6). With it, ``--donors`` restricts the screen to those donors and
the output gains a ``donor`` column; without it every slide in the
prediction table is screened. Donor numbers are matched as text, so they
must be written exactly as in that table.

Args are documented in ``build_arg_parser``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED = ("x_wsi", "y_wsi", "predicted_label", "bone_surface_dist_um")


def build_arg_parser() -> argparse.ArgumentParser:
    """Construct the command-line interface.

    Returns:
        Configured ``argparse.ArgumentParser``.
    """
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--nuclei-csv", type=Path, required=True,
                   help="Per-nucleus prediction table (all slides).")
    p.add_argument("--mpp", type=float, required=True,
                   help="Level-0 microns per pixel of the slides. No "
                        "default: it is a property of your scanner.")
    p.add_argument("--slide-column", default="slide_id",
                   help="Slide column of --nuclei-csv.")
    p.add_argument("--slides", type=str, default=None,
                   help="Comma-separated slide identifiers to restrict to.")
    p.add_argument("--slide-donor-csv", type=Path, default=None,
                   help="Table mapping slides to donors, e.g. the compiled "
                        "count table.")
    p.add_argument("--donor-column", default="donor_id",
                   help="Donor column of --slide-donor-csv.")
    p.add_argument("--donors", type=str, default=None,
                   help="Comma-separated donors to restrict to (needs "
                        "--slide-donor-csv).")
    p.add_argument("--field-um", type=float, default=250.0,
                   help="Square field width in microns.")
    p.add_argument("--stride-frac", type=float, default=0.25,
                   help="Grid stride as a fraction of the field width.")
    p.add_argument("--min-cells", type=int, default=40,
                   help="Minimum classified cells in the field.")
    p.add_argument("--min-per-class", type=int, default=8,
                   help="Minimum cells of each class in the field.")
    p.add_argument("--deep-um", type=float, default=12.0,
                   help="Surface distance above which an osteocyte counts "
                        "as embedded in matrix (lacuna proxy).")
    p.add_argument("--surface-um", type=float, default=8.0,
                   help="Surface distance below which an osteoblast counts "
                        "as lining a trabecular surface.")
    p.add_argument("--min-deep-oc", type=int, default=5,
                   help="Minimum embedded osteocytes in the field.")
    p.add_argument("--min-surface-ob", type=int, default=5,
                   help="Minimum surface-lining osteoblasts in the field.")
    p.add_argument("--top", type=int, default=40,
                   help="Rows to keep in the output table.")
    p.add_argument("--per-slide-cap", type=int, default=2,
                   help="Maximum surviving fields per slide, to spread the "
                        "shortlist across slides rather than clustering it.")
    p.add_argument("--output", type=Path, required=True,
                   help="Destination CSV for the ranked shortlist.")
    return p


def slide_filter(args: argparse.Namespace):
    """Build the slide restriction and the slide-to-donor map.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Tuple of (set of slides to keep, or None for all; dict mapping a
        slide to its donor as text, or None).

    Raises:
        SystemExit: If ``--donors`` is given without a mapping table.
    """
    keep = None
    if args.slides:
        keep = {x.strip() for x in args.slides.split(",") if x.strip()}
    donor_of = None
    if args.slide_donor_csv is not None:
        table = pd.read_csv(args.slide_donor_csv,
                            usecols=[args.slide_column, args.donor_column],
                            dtype=str)
        donor_of = dict(zip(table[args.slide_column].str.strip(),
                            table[args.donor_column].str.strip()))
    if args.donors:
        if donor_of is None:
            raise SystemExit("--donors needs --slide-donor-csv, a table "
                             "mapping each slide to its donor")
        wanted = {d.strip() for d in args.donors.split(",")}
        by_donor = {sl for sl, d in donor_of.items() if d in wanted}
        keep = by_donor if keep is None else keep & by_donor
    return keep, donor_of


def scan_slide(df: pd.DataFrame, field_px: float, stride_px: float,
               args: argparse.Namespace) -> pd.DataFrame:
    """Score every grid field on one slide.

    Args:
        df: Per-nucleus rows for a single slide.
        field_px: Field width in level-0 pixels.
        stride_px: Grid stride in level-0 pixels.
        args: Parsed command-line arguments.

    Returns:
        A frame of scored fields, possibly empty.
    """
    x = df["x_wsi"].to_numpy()
    y = df["y_wsi"].to_numpy()
    is_ob = (df["predicted_label"].to_numpy() == "osteoblast")
    dist = df["bone_surface_dist_um"].to_numpy()

    # Cell-level flags used by the histological proxies.
    deep_oc = (~is_ob) & (dist >= args.deep_um)
    surf_ob = is_ob & (dist <= args.surface_um)

    x0s = np.arange(x.min(), x.max() - field_px, stride_px)
    y0s = np.arange(y.min(), y.max() - field_px, stride_px)
    if x0s.size == 0 or y0s.size == 0:
        return pd.DataFrame()

    # Bin every nucleus onto the stride grid once, then accumulate each
    # field from the stride cells it covers. This keeps the scan linear in
    # the number of nuclei rather than quadratic in the grid size.
    nx, ny = x0s.size, y0s.size
    cells_per_field = int(round(field_px / stride_px))

    ix = np.floor((x - x0s[0]) / stride_px).astype(int)
    iy = np.floor((y - y0s[0]) / stride_px).astype(int)
    keep = (ix >= 0) & (ix < nx + cells_per_field) & \
           (iy >= 0) & (iy < ny + cells_per_field)

    shape = (nx + cells_per_field, ny + cells_per_field)

    def grid(mask: np.ndarray) -> np.ndarray:
        """Accumulate a boolean cell mask onto the stride grid."""
        sel = keep & mask
        out = np.zeros(shape, dtype=np.int32)
        np.add.at(out, (ix[sel], iy[sel]), 1)
        return out

    g_ob = grid(is_ob)
    g_oc = grid(~is_ob)
    g_deep = grid(deep_oc)
    g_surf = grid(surf_ob)

    def boxsum(g: np.ndarray) -> np.ndarray:
        """Sliding-window sum over ``cells_per_field`` stride cells."""
        c = np.cumsum(np.cumsum(g, axis=0), axis=1)
        c = np.pad(c, ((1, 0), (1, 0)))
        k = cells_per_field
        return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k])[:nx, :ny]

    s_ob, s_oc = boxsum(g_ob), boxsum(g_oc)
    s_deep, s_surf = boxsum(g_deep), boxsum(g_surf)
    total = s_ob + s_oc

    ok = ((total >= args.min_cells) & (s_ob >= args.min_per_class) &
          (s_oc >= args.min_per_class) & (s_deep >= args.min_deep_oc) &
          (s_surf >= args.min_surface_ob))
    if not ok.any():
        return pd.DataFrame()

    ii, jj = np.nonzero(ok)
    out = pd.DataFrame({
        "slide_id": df[args.slide_column].iloc[0],
        "x0": x0s[ii].astype(int),
        "y0": y0s[jj].astype(int),
        "n_ob": s_ob[ii, jj],
        "n_oc": s_oc[ii, jj],
        "n_total": total[ii, jj],
        "n_deep_oc": s_deep[ii, jj],
        "n_surface_ob": s_surf[ii, jj],
    })
    # Balance rewards fields in which both classes are well represented;
    # a field that is 95 % osteocytes reads as one class to a reader.
    out["balance"] = np.minimum(out["n_ob"], out["n_oc"]) / out["n_total"]
    out["score"] = (out["balance"] * 100.0
                    + np.minimum(out["n_total"], 200) * 0.20
                    + np.minimum(out["n_deep_oc"], 40) * 0.30
                    + np.minimum(out["n_surface_ob"], 40) * 0.30)
    return out


def rank(frame: pd.DataFrame) -> pd.DataFrame:
    """Sort fields best first, with a deterministic tie-break.

    The 2026-08 screens sorted on ``score`` alone with numpy's default
    sort, which orders tied scores in an implementation-defined way (it
    differs between numpy builds), so the published tables are
    reproducible as a set of rows but not in their order among ties.
    Ties are broken here by more cells, then slide, then position.

    Args:
        frame: Scored fields.

    Returns:
        The frame, sorted.
    """
    return frame.sort_values(["score", "n_total", "slide_id", "y0", "x0"],
                             ascending=[False, False, True, True, True],
                             kind="mergesort")


def main(argv: list[str] | None = None) -> int:
    """Entry point.

    Args:
        argv: Optional argument vector for testing.

    Returns:
        Process exit status.
    """
    args = build_arg_parser().parse_args(argv)
    keep, donor_of = slide_filter(args)

    field_px = args.field_um / args.mpp
    stride_px = field_px * args.stride_frac

    print(f"field {args.field_um} um = {field_px:.1f} px, "
          f"stride {stride_px:.1f} px", file=sys.stderr)

    frames = []
    reader = pd.read_csv(args.nuclei_csv, chunksize=500_000)
    buckets: dict[str, list[pd.DataFrame]] = {}
    for chunk in reader:
        missing = [c for c in (args.slide_column,) + REQUIRED
                   if c not in chunk.columns]
        if missing:
            raise SystemExit(f"{args.nuclei_csv}: missing columns {missing}")
        if keep is not None:
            chunk = chunk[chunk[args.slide_column].isin(keep)]
        for sid, sub in chunk.groupby(args.slide_column):
            buckets.setdefault(sid, []).append(sub)

    print(f"{len(buckets)} slides matched the restriction", file=sys.stderr)

    for sid, parts in buckets.items():
        df = pd.concat(parts, ignore_index=True)
        res = scan_slide(df, field_px, stride_px, args)
        if not res.empty:
            res = rank(res)
            # Suppress overlapping fields: keep only origins that are at
            # least one full field away from an already-kept origin.
            kept: list[tuple[int, int]] = []
            rows = []
            for _, r in res.iterrows():
                if any(abs(r.x0 - kx) < field_px and
                       abs(r.y0 - ky) < field_px for kx, ky in kept):
                    continue
                kept.append((r.x0, r.y0))
                rows.append(r)
                if len(rows) >= args.per_slide_cap:
                    break
            frames.append(pd.DataFrame(rows))

    if not frames:
        print("no field passed the gate", file=sys.stderr)
        return 1

    allres = pd.concat(frames, ignore_index=True)
    allres = rank(allres).head(args.top)
    if donor_of is not None:
        allres["donor"] = allres["slide_id"].map(donor_of)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    allres.to_csv(args.output, index=False)
    print(allres.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
