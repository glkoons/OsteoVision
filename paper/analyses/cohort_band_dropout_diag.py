"""
Cohort-wide quantification of the symmetric vs asymmetric 40 µm
inference-band trade-off. For every slide in the cohort, count
detections at each filter stage and — for slides with GT osteocyte
dot annotations — measure how often the "deep in-bone" detections
the symmetric band hides actually match a real osteocyte within
10 µm.

Outputs a single CSV at ``--out`` with one row per slide:

    slide_id,donor_id,
    n_total,                # all Hover-Net detections
    n_with_dist,            # centroids with a defined surface dist
                            #   (NaN drops = out-of-mask)
    n_in_bone,              # in_bone == True
    n_marrow,               # in_bone == False (still in mask page)
    n_in_bone_le40,         # in-bone AND dist <= 40 µm (near surface)
    n_in_bone_gt40,         # in-bone AND dist > 40 µm (DEEP — recovered)
    n_marrow_le40,          # marrow AND dist <= 40 µm (kept either way)
    n_marrow_gt40,          # marrow AND dist > 40 µm (dropped either way)
    gt_oc_total,            # total GT Osteocyte dots in the slide
    n_recovered_gt_match,   # of n_in_bone_gt40, how many match a GT
                            #   Osteocyte dot within 10 µm (== TP for OC)
    n_recovered_no_match,   # n_in_bone_gt40 - n_recovered_gt_match
    n_typeprob_lt05,        # detections with type_prob < 0.5 (info)

All counts are over the WHOLE WSI (no viewport restriction).

The recovery metric is the cohort-level evidence the band-asymmetry
decision hinges on: if a high fraction of n_in_bone_gt40 matches a
GT osteocyte dot, the symmetric band is throwing away real
osteocytes; if it doesn't, the asymmetric band is hallucinating
and shouldn't ship.

Designed for one-shot SLURM execution; ~10-30 s per slide,
~1-2 h total over the 310 slides single-threaded.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import openslide
import tifffile
from scipy.ndimage import binary_erosion, distance_transform_edt
from scipy.spatial import cKDTree

BONE_LABEL = 2
SURFACE_BAND_UM = 40.0
TARGET_MPP_UM = 4.0
GT_MATCH_RADIUS_UM = 10.0
TYPE_PROB_THRESHOLD = 0.5


def _pick_page(tif: tifffile.TiffFile, wsi_w0: int, wsi_mpp: float) -> Tuple[int, float]:
    best = (0, abs(wsi_mpp - TARGET_MPP_UM))
    for i, page in enumerate(tif.pages):
        w = page.shape[-1]
        if w == 0:
            continue
        eff = wsi_mpp * (wsi_w0 / w)
        d = abs(eff - TARGET_MPP_UM)
        if d < best[1]:
            best = (i, d)
    w = tif.pages[best[0]].shape[-1]
    return best[0], wsi_mpp * (wsi_w0 / w)


def _parse_hovernet_json(path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (xs, ys, type_probs). Handles both formats."""
    raw = json.loads(path.read_text())
    nuc = raw.get("nuc", raw)
    xs: List[float] = []
    ys: List[float] = []
    tp: List[float] = []
    for rec in nuc.values():
        if not isinstance(rec, dict):
            continue
        if "centroid" in rec:
            x, y = rec["centroid"][0], rec["centroid"][1]
        elif "x" in rec and "y" in rec:
            x, y = rec["x"], rec["y"]
        else:
            continue
        xs.append(x)
        ys.append(y)
        tp.append(rec.get("type_prob", np.nan))
    return (np.asarray(xs, dtype=float),
            np.asarray(ys, dtype=float),
            np.asarray(tp, dtype=float))


def _parse_gt_dots(xml_path: Path, group_names=("Osteocytes",)) -> np.ndarray:
    """Extract dot coordinates for the named groups. Returns Nx2 array."""
    if not xml_path.exists():
        return np.empty((0, 2), dtype=float)
    tree = ET.parse(xml_path)
    pts: List[List[float]] = []
    targets = set(group_names)
    for ann in tree.iter("Annotation"):
        if ann.get("Type") != "Dot":
            continue
        if ann.get("PartOfGroup") not in targets:
            continue
        coord = ann.find("Coordinates/Coordinate")
        if coord is None:
            continue
        try:
            x = float(coord.get("X"))
            y = float(coord.get("Y"))
        except (TypeError, ValueError):
            continue
        pts.append([x, y])
    return (np.asarray(pts, dtype=float)
            if pts else np.empty((0, 2), dtype=float))


def diagnose_slide(
    slide_id: str, donor_id: str,
    json_path: Path, mask_path: Path, wsi_path: Path,
    gt_xml_path: Optional[Path],
) -> Dict[str, object]:
    """Per-slide dropout diagnostic."""
    wsi = openslide.OpenSlide(str(wsi_path))
    try:
        wsi_w0 = int(wsi.level_dimensions[0][0])
        wsi_mpp = float(wsi.properties["openslide.mpp-x"])
    finally:
        wsi.close()

    xs, ys, type_probs = _parse_hovernet_json(json_path)
    n_total = xs.size
    if n_total == 0:
        return {"slide_id": slide_id, "donor_id": donor_id,
                "n_total": 0, "wsi_mpp_um": wsi_mpp, "error": "empty_json"}

    with tifffile.TiffFile(str(mask_path)) as tif:
        page_idx, page_mpp = _pick_page(tif, wsi_w0, wsi_mpp)
        mask_arr = np.asarray(tif.pages[page_idx].asarray()).squeeze()

    bone_bin = (mask_arr == BONE_LABEL)
    if not bone_bin.any():
        return {"slide_id": slide_id, "donor_id": donor_id,
                "n_total": n_total, "wsi_mpp_um": wsi_mpp,
                "error": "no_bone_in_mask"}

    eroded = binary_erosion(bone_bin, structure=np.ones((3, 3), bool))
    surface = bone_bin & (~eroded)
    if not surface.any():
        surface = bone_bin
    dist_map = distance_transform_edt(~surface).astype(np.float32) * float(page_mpp)

    scale = mask_arr.shape[1] / float(wsi_w0)
    xi = np.round(xs * scale).astype(int)
    yi = np.round(ys * scale).astype(int)
    h, w = mask_arr.shape
    in_mask = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)

    dist = np.full(n_total, np.nan, dtype=float)
    in_bone = np.zeros(n_total, dtype=bool)
    dist[in_mask] = dist_map[yi[in_mask], xi[in_mask]]
    in_bone[in_mask] = bone_bin[yi[in_mask], xi[in_mask]]

    has_dist = ~np.isnan(dist)
    in_bone_le = has_dist & in_bone & (dist <= SURFACE_BAND_UM)
    in_bone_gt = has_dist & in_bone & (dist > SURFACE_BAND_UM)
    marrow_le = has_dist & ~in_bone & (dist <= SURFACE_BAND_UM)
    marrow_gt = has_dist & ~in_bone & (dist > SURFACE_BAND_UM)

    # GT match for the recovered (in-bone, dist > 40) detections.
    gt_oc = _parse_gt_dots(gt_xml_path, ("Osteocytes",)) \
        if gt_xml_path is not None else np.empty((0, 2))
    n_gt_oc = gt_oc.shape[0]
    n_recovered = int(in_bone_gt.sum())
    n_recovered_match = 0
    if n_recovered > 0 and n_gt_oc > 0:
        radius_px = GT_MATCH_RADIUS_UM / wsi_mpp
        tree = cKDTree(gt_oc)
        rec_xy = np.column_stack((xs[in_bone_gt], ys[in_bone_gt]))
        d_match, _ = tree.query(rec_xy, k=1)
        n_recovered_match = int((d_match <= radius_px).sum())

    return {
        "slide_id": slide_id,
        "donor_id": donor_id,
        "wsi_mpp_um": round(wsi_mpp, 6),
        "n_total": int(n_total),
        "n_with_dist": int(has_dist.sum()),
        "n_in_bone": int(in_bone.sum()),
        "n_marrow": int((has_dist & ~in_bone).sum()),
        "n_in_bone_le40": int(in_bone_le.sum()),
        "n_in_bone_gt40": int(in_bone_gt.sum()),
        "n_marrow_le40": int(marrow_le.sum()),
        "n_marrow_gt40": int(marrow_gt.sum()),
        "gt_oc_total": int(n_gt_oc),
        "n_recovered_gt_match": int(n_recovered_match),
        "n_recovered_no_match": int(n_recovered - n_recovered_match),
        "n_typeprob_lt05": int((type_probs < TYPE_PROB_THRESHOLD).sum()),
        "error": "",
    }


CSV_COLS = (
    "slide_id", "donor_id", "wsi_mpp_um",
    "n_total", "n_with_dist",
    "n_in_bone", "n_marrow",
    "n_in_bone_le40", "n_in_bone_gt40",
    "n_marrow_le40", "n_marrow_gt40",
    "gt_oc_total",
    "n_recovered_gt_match", "n_recovered_no_match",
    "n_typeprob_lt05",
    "error",
)


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, required=True,
                    help="CSV with columns: slide_id, donor_id "
                         "(extra columns ignored). Drives the loop.")
    ap.add_argument("--json-root", type=Path, required=True,
                    help="Hover-Net JSON root. Looks for "
                         "<root>/<slide_id>/json/<slide_id>.json")
    ap.add_argument("--mask-root", type=Path, required=True,
                    help="Bone mask root. Looks for "
                         "<root>/<slide_id>_bone.tif")
    ap.add_argument("--wsi-root", type=Path, required=True,
                    help="WSI root. Looks for "
                         "<root>/<slide_id>/<slide_id>.mrxs")
    ap.add_argument("--gt-root", type=Path, default=None,
                    help="GT annotation root. Looks for "
                         "<root>/<slide_id>.xml. Optional.")
    ap.add_argument("--out", type=Path, required=True,
                    help="Output CSV path.")
    ap.add_argument("--limit", type=int, default=None,
                    help="Process at most N slides (for smoke testing).")
    args = ap.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)

    # Resume support: if the output CSV already exists, read which
    # slide_ids have already been processed (with no error or with an
    # error worth re-trying). Successful rows are skipped; rows whose
    # error is "missing: ..." are also skipped (data still absent);
    # any other error row is retried.
    done_ok: set = set()
    done_missing: set = set()
    if args.out.exists():
        with args.out.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                sid = (row.get("slide_id") or "").strip()
                if not sid:
                    continue
                err = (row.get("error") or "").strip()
                if not err:
                    done_ok.add(sid)
                elif err.startswith("missing:"):
                    done_missing.add(sid)
        print(f"[resume] {len(done_ok)} slides already completed, "
              f"{len(done_missing)} slides previously skipped (still missing).",
              flush=True)

    write_header = not args.out.exists() or args.out.stat().st_size == 0
    out_fh = args.out.open("a", newline="", encoding="utf-8")
    writer = csv.DictWriter(out_fh, fieldnames=CSV_COLS, extrasaction="ignore")
    if write_header:
        writer.writeheader()
        out_fh.flush()

    n_processed = 0
    try:
        with args.manifest.open(newline="") as f:
            reader = csv.DictReader(f)
            for i, rec in enumerate(reader):
                if args.limit is not None and i >= args.limit:
                    break
                slide_id = rec.get("slide_id") or rec.get("slide") or ""
                donor_id = rec.get("donor_id") or rec.get("donor") or ""
                slide_id = slide_id.strip()
                donor_id = donor_id.strip()
                if not slide_id:
                    continue
                if slide_id in done_ok or slide_id in done_missing:
                    continue

                json_path = args.json_root / slide_id / "json" / f"{slide_id}.json"
                if not json_path.exists():  # flat layout, as in precomputed_public/hovernet_json
                    json_path = args.json_root / f"{slide_id}.json"
                mask_path = args.mask_root / f"{slide_id}_bone.tif"
                wsi_path = args.wsi_root / slide_id / f"{slide_id}.mrxs"
                gt_path = (args.gt_root / f"{slide_id}.xml"
                           if args.gt_root is not None else None)

                missing = [str(p) for p in (json_path, mask_path, wsi_path)
                           if not p.exists()]
                if missing:
                    print(f"[skip] {slide_id}: missing {missing}", flush=True)
                    writer.writerow({
                        "slide_id": slide_id, "donor_id": donor_id,
                        "error": f"missing: {';'.join(missing)}",
                    })
                    out_fh.flush()
                    continue

                print(f"[{i + 1:3d}] {slide_id} ...", end=" ", flush=True)
                try:
                    row = diagnose_slide(
                        slide_id, donor_id,
                        json_path, mask_path, wsi_path, gt_path,
                    )
                    writer.writerow(row)
                    out_fh.flush()
                    n_processed += 1
                    print(
                        f"total={row.get('n_total')} "
                        f"in_bone_gt40={row.get('n_in_bone_gt40')} "
                        f"gt_match={row.get('n_recovered_gt_match')}/"
                        f"{row.get('gt_oc_total')}",
                        flush=True,
                    )
                except Exception as exc:
                    print(f"ERROR {exc}", flush=True)
                    writer.writerow({
                        "slide_id": slide_id, "donor_id": donor_id,
                        "error": f"{type(exc).__name__}: {exc}",
                    })
                    out_fh.flush()
    finally:
        out_fh.close()
    print(f"\nWrote {n_processed} new rows (resumable) to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
