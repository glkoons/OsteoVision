"""Refine candidate graphical-abstract fields against the bone mask.

The first-pass scan ranks fields on classified-cell density alone. That is
not enough, because ``bone_surface_dist_um`` is unsigned: a marrow nucleus
30 microns outside a trabecula and an osteocyte 30 microns inside one carry
the same value, and the shipped classifier calls both osteocyte. This pass
opens the step 2 tissue mask for each candidate field and separates the two
cases, which is what the histological acceptance criteria actually ask for.

Per field it reports:

* the bone (label 2) area fraction, for the marrow-dominance criterion;
* predicted osteocytes whose centroid lies inside bone, for the lacunae
  criterion, plus their density per square millimeter of bone;
* predicted osteoblasts lying outside bone but close to its surface, for
  the trabecular-lining criterion.

Usage on your own data::

    python paper/analyses/gabstract_field_refine.py \\
        --candidates <scan>/ga_candidates.csv \\
        --nuclei-csv <step5>/predicted_nuclei.csv \\
        --mask-root <step2>/tissue_masks \\
        --mpp <microns per level-0 pixel of your scanner> \\
        --mask-downsample <level-0 pixels per mask pixel> \\
        --output <scan>/refined.csv

``--candidates`` is the shortlist of ``paper/analyses/gabstract_field_scan.py``.
The pixel spacing and the mask downsample have no defaults: they belong
to your scanner and your step 2 masks. Step 2 writes its masks at about
0.5 µm per pixel, a downsample of 2 for slides scanned at about 0.25 µm
per pixel. Until 2026-10 this script fixed the downsample at 2 and
defaulted to a spacing of 0.2426 µm per pixel.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import openslide
import pandas as pd
from scipy import ndimage

BONE_LABEL = 2


def build_arg_parser() -> argparse.ArgumentParser:
    """Construct the command-line interface.

    Returns:
        Configured ``argparse.ArgumentParser``.
    """
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--candidates", type=Path, required=True)
    p.add_argument("--nuclei-csv", type=Path, required=True)
    p.add_argument("--mask-root", type=Path, required=True,
                   help="Directory of step 2 tissue masks.")
    p.add_argument("--mask-suffix", type=str, default="_bone.tif")
    p.add_argument("--field-um", type=float, default=250.0)
    p.add_argument("--mpp", type=float, required=True,
                   help="Microns per level-0 pixel of the whole-slide images.")
    p.add_argument("--mask-downsample", type=float, required=True,
                   help="Level-0 slide pixels per tissue-mask pixel (2 for "
                        "masks written at half the level-0 resolution).")
    p.add_argument("--surface-um", type=float, default=10.0,
                   help="Distance outside bone within which an osteoblast "
                        "counts as lining the surface.")
    p.add_argument("--output", type=Path, required=True)
    return p


def mask_scale(mask: openslide.OpenSlide, wsi_w: int) -> float:
    """Return how many level-0 whole-slide pixels one mask pixel spans.

    Args:
        mask: Open tissue-mask handle.
        wsi_w: Level-0 width of the matching whole-slide image.

    Returns:
        The scale factor, normally 2.0.
    """
    return wsi_w / float(mask.level_dimensions[0][0])


def main(argv: list[str] | None = None) -> int:
    """Entry point.

    Args:
        argv: Optional argument vector for testing.

    Returns:
        Process exit status.
    """
    args = build_arg_parser().parse_args(argv)
    cands = pd.read_csv(args.candidates)
    slides = set(cands["slide_id"])

    parts: dict[str, list] = {}
    for chunk in pd.read_csv(args.nuclei_csv, chunksize=500_000):
        sub = chunk[chunk["slide_id"].isin(slides)]
        for sid, g in sub.groupby("slide_id"):
            parts.setdefault(sid, []).append(g)
    nuc = {k: pd.concat(v, ignore_index=True) for k, v in parts.items()}

    field_px = int(round(args.field_um / args.mpp))
    field_mm2 = (args.field_um / 1000.0) ** 2
    rows = []

    for sid, group in cands.groupby("slide_id"):
        mpath = args.mask_root / f"{sid}{args.mask_suffix}"
        if not mpath.exists():
            print(f"skip {sid}: no mask", flush=True)
            continue
        mask = openslide.OpenSlide(str(mpath))
        # Convert level-0 slide coordinates to mask pixels before reading.
        scale = args.mask_downsample
        mw = int(round(field_px / scale))
        df = nuc.get(sid)
        if df is None:
            mask.close()
            continue
        xs = df["x_wsi"].to_numpy()
        ys = df["y_wsi"].to_numpy()
        is_ob = (df["predicted_label"].to_numpy() == "osteoblast")

        for _, c in group.iterrows():
            x0, y0 = int(c["x0"]), int(c["y0"])
            try:
                tile = mask.read_region((int(x0 / scale), int(y0 / scale)),
                                        0, (mw, mw))
            except Exception as exc:  # noqa: BLE001 - one bad tile is not fatal
                print(f"  read failed {sid} ({x0},{y0}): {exc}", flush=True)
                continue
            arr = np.asarray(tile)[..., 0]
            bone = (arr == BONE_LABEL)
            bone_frac = float(bone.mean())
            if bone_frac <= 0.0:
                continue

            # Distance from every non-bone mask pixel to the nearest bone
            # pixel, in microns, used to separate surface-lining cells from
            # cells adrift in the marrow.
            dist_px = ndimage.distance_transform_edt(~bone)
            dist_um = dist_px * (args.mpp * scale)

            sel = ((xs >= x0) & (xs < x0 + field_px) &
                   (ys >= y0) & (ys < y0 + field_px))
            mx = np.clip(((xs[sel] - x0) / scale).astype(int), 0, mw - 1)
            my = np.clip(((ys[sel] - y0) / scale).astype(int), 0, mw - 1)
            inside = bone[my, mx]
            d_out = dist_um[my, mx]
            ob = is_ob[sel]

            n_ob = int(ob.sum())
            n_oc = int((~ob).sum())
            oc_in = int((~ob & inside).sum())
            ob_surf = int((ob & ~inside & (d_out <= args.surface_um)).sum())
            oc_marrow = int((~ob & ~inside).sum())

            bone_mm2 = bone_frac * field_mm2
            oc_density = oc_in / bone_mm2 if bone_mm2 > 0 else 0.0

            rows.append({
                "slide_id": sid, "x0": x0, "y0": y0,
                "n_ob": n_ob, "n_oc": n_oc, "n_total": n_ob + n_oc,
                "bone_frac": round(bone_frac, 4),
                "oc_in_bone": oc_in,
                "oc_in_bone_frac": round(oc_in / max(n_oc, 1), 3),
                "oc_marrow": oc_marrow,
                "ob_on_surface": ob_surf,
                "ob_surface_frac": round(ob_surf / max(n_ob, 1), 3),
                "oc_per_mm2_bone": round(oc_density, 1),
            })
        mask.close()
        print(f"{sid}: {len(group)} fields done", flush=True)

    out = pd.DataFrame(rows)
    if out.empty:
        print("no field survived")
        return 1

    # Acceptance gates, one per criterion in the specification.
    out["c1_lacunae"] = out["oc_in_bone"] >= 15
    out["c2_surface_ob"] = out["ob_on_surface"] >= 12
    out["c3_counts"] = (out["n_total"] >= 40) & (out["n_ob"] >= 10) & \
                       (out["n_oc"] >= 10)
    out["c5_composition"] = (out["bone_frac"] >= 0.20) & \
                            (out["bone_frac"] <= 0.70)
    out["n_pass"] = (out[["c1_lacunae", "c2_surface_ob", "c3_counts",
                          "c5_composition"]].sum(axis=1))
    out["score"] = (out["n_pass"] * 100
                    + np.minimum(out["oc_in_bone"], 60)
                    + np.minimum(out["ob_on_surface"], 60)
                    - (out["oc_marrow"] / np.maximum(out["n_oc"], 1)) * 40)
    out = out.sort_values("score", ascending=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)
    print(out.head(40).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
