"""Detection recall per expert cell type, and where matched dots end up.

Supplementary analysis for the OsteoVision paper.

Step 4 scores HoVer-Net against the expert dots without regard to dot type.
This script repeats the Step 4 geometry and its greedy one-to-one matching
(10 um radius, surface bands of 20 and 40 um) exactly, but keeps which expert
dot each detection matched, so recall can be split into osteoblasts and
osteocytes. It checks itself against the Step 4 output: per slide and band,
its total matches, dot counts and detection counts must equal those in
hovernet_eval_ALL.csv, and it stops if they do not.

With --predicted-nuclei (the Step 5 per-nucleus output), it also follows each
matched expert dot to its Step 5 label: osteocyte, osteoblast,
lacuna_filtered (removed by the hematoxylin filter), or not classified
(outside the Step 5 zone). A third, unbanded pass matches all expert dots
against all detections in the evaluation crop, and reports how many of the
detections the hematoxylin filter removed inside the annotated region match
no expert dot.

Outputs (pooled over slides, and per slide keyed by public slide ID; no
donor-level values):
  pertype_per_slide.csv   one row per slide x band x dot type
  filter_per_slide.csv    filtered detections inside the region, per slide
  pertype_pooled.csv      pooled counts and recall
  summary.txt             the pooled tables as text

Usage:
  python pertype_recall.py --step4-csv <step4 output>/hovernet_eval_ALL.csv \
      --predicted-nuclei <step5 output>/predicted_nuclei.csv --out-dir <dir>
"""
from __future__ import annotations

import argparse
import os
import sys
import traceback
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

def _default_pipeline() -> Path:
    """The repository's ``pipeline/`` folder: the first parent of this file that
    holds ``pipeline/step4_detection_eval/step4_utils.py``, so the default works
    wherever the script sits in the repository tree."""
    for parent in Path(__file__).resolve().parents:
        cand = parent / "pipeline"
        if (cand / "step4_detection_eval" / "step4_utils.py").is_file():
            return cand
    return Path("pipeline")


DEFAULT_PIPELINE = _default_pipeline()
BANDS = (20.0, 40.0)
RADIUS_UM = 10.0
GEOM = dict(target_mpp=4.0, max_pages_to_scan=16, max_dist_um_for_crop=110.0,
            bone_label=2, wsi_mpp_fallback=0.2426)
TYPES = {"Osteoblasts": "osteoblast", "Osteocytes": "osteocyte"}
FATES = ("osteocyte", "osteoblast", "lacuna_filtered", "not_classified")
s4 = None  # step4_utils, set in _init


def _init(pipeline_dir):
    global s4
    for p in (str(pipeline_dir), str(Path(pipeline_dir) / "step4_detection_eval")):
        if p not in sys.path:
            sys.path.insert(0, p)
    import step4_utils
    s4 = step4_utils


def greedy_match(gt_xy, pr_xy, thresh):
    """step4_utils.greedy_match_counts, returning the detection index each
    expert dot matched (-1 for none)."""
    out = np.full(gt_xy.shape[0], -1, dtype=int)
    if gt_xy.shape[0] == 0 or pr_xy.shape[0] == 0:
        return out
    dists, idxs = cKDTree(pr_xy).query(gt_xy, k=1)
    pairs = sorted(((int(g), int(idxs[g]), float(dists[g])) for g in range(len(dists))
                    if dists[g] <= thresh), key=lambda t: t[2])
    used = set()
    for g, p, _ in pairs:
        if p not in used:
            used.add(p)
            out[g] = p
    return out


def one_slide(args):
    rec, nuc = args
    sid = rec["slide_id"]
    try:
        roi, xg, yg, gcls = s4.parse_asap_roi_and_dots(
            Path(rec["xml_path"]), "roi", tuple(TYPES))
        maps = s4.get_distance_maps_for_slide(
            roi_mask_path=Path(rec["roi_mask_path"]),
            bone_mask_path=Path(rec["bone_mask_path"]),
            wsi_path=Path(rec["wsi_path"]), **GEOM)
        mpp = float(maps["mpp_k"])
        shape = maps["roi_mask_page"].shape
        cx0, cy0 = maps["crop_origin"]
        dsurf = maps["dist_surf_um_crop"]
        H, W = dsurf.shape

        def to_grid(xw, yw):
            xi, yi = s4.map_wsi_points_to_mask_pixels_mappingB(
                xw, yw, roi, maps["nz_bbox"], shape)
            xc, yc = xi - int(cx0), yi - int(cy0)
            ok = (xc >= 0) & (xc < W) & (yc >= 0) & (yc < H)
            return xi, yi, xc, yc, ok

        xi, yi, xc, yc, ok = to_grid(xg, yg)
        xi, yi, xc, yc, gcls = xi[ok], yi[ok], xc[ok], yc[ok], gcls[ok]
        g_surf = dsurf[yc, xc]
        g_xy = np.column_stack([xi, yi]).astype(np.float32) * mpp

        xpw, ypw = s4.load_hovernet_centroids_wsi(Path(rec["hovernet_json_path"]))
        xpw, ypw = np.asarray(xpw, float), np.asarray(ypw, float)
        pxi, pyi, pxc, pyc, pok = to_grid(xpw, ypw)
        pxi, pyi, pxc, pyc = pxi[pok], pyi[pok], pxc[pok], pyc[pok]
        p_wsi = np.column_stack([xpw[pok], ypw[pok]])
        p_surf = dsurf[pyc, pxc]
        p_xy = np.column_stack([pxi, pyi]).astype(np.float32) * mpp

        # Step 5 label of every in-crop detection (joined on WSI coordinates)
        p_label = np.full(len(p_wsi), "not_classified", dtype=object)
        n_join_miss = 0
        if nuc is not None and len(nuc) and len(p_wsi):
            d, j = cKDTree(nuc[["x_wsi", "y_wsi"]].to_numpy()).query(p_wsi, k=1)
            hit = d <= 0.5
            p_label[hit] = nuc["predicted_label"].to_numpy()[j[hit]]
            n_join_miss = int(len(nuc[
                (nuc.x_wsi >= roi.x0) & (nuc.x_wsi <= roi.x1) &
                (nuc.y_wsi >= roi.y0) & (nuc.y_wsi <= roi.y1)]) - hit[
                (p_wsi[:, 0] >= roi.x0) & (p_wsi[:, 0] <= roi.x1) &
                (p_wsi[:, 1] >= roi.y0) & (p_wsi[:, 1] <= roi.y1)].sum())

        rows, checks = [], []
        for band in BANDS + (None,):
            gin = np.ones(len(g_xy), bool) if band is None else g_surf <= band
            pin = np.ones(len(p_xy), bool) if band is None else p_surf <= band
            pidx = np.where(pin)[0]
            m = greedy_match(g_xy[gin], p_xy[pin], RADIUS_UM)
            if band is not None:
                checks.append((int(band), int((m >= 0).sum()), int(gin.sum()), int(pin.sum())))
            cls_in = gcls[gin]
            for grp, t in TYPES.items():
                sel = cls_in == grp
                mm = m[sel]
                fate = p_label[pidx[mm[mm >= 0]]]
                row = dict(slide_id=sid, band="all" if band is None else int(band),
                           type=t, n_dots=int(sel.sum()), tp=int((mm >= 0).sum()))
                for f in FATES:
                    row[f"tp_{f}"] = int((fate == f).sum())
                rows.append(row)
            if band is None:
                # detections the filter removed inside the annotated region
                in_roi = ((p_wsi[:, 0] >= roi.x0) & (p_wsi[:, 0] <= roi.x1) &
                          (p_wsi[:, 1] >= roi.y0) & (p_wsi[:, 1] <= roi.y1))
                matched_det = np.zeros(len(p_xy), bool)
                matched_type = np.full(len(p_xy), "", dtype=object)
                matched_det[pidx[m[m >= 0]]] = True
                matched_type[pidx[m[m >= 0]]] = cls_in[m >= 0]
                filt = in_roi & (p_label == "lacuna_filtered")
                filt_row = dict(
                    slide_id=sid, n_filtered_in_region=int(filt.sum()),
                    n_filtered_no_dot=int((filt & ~matched_det).sum()),
                    n_filtered_osteocyte_dot=int((filt & (matched_type == "Osteocytes")).sum()),
                    n_filtered_osteoblast_dot=int((filt & (matched_type == "Osteoblasts")).sum()),
                    n_step5_rows_not_joined=n_join_miss)
        return rows, filt_row, checks, None
    except Exception:
        return [], None, [], f"{sid}: {traceback.format_exc()}"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--step4-csv", required=True)
    ap.add_argument("--predicted-nuclei")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--pipeline-dir", default=str(DEFAULT_PIPELINE))
    ap.add_argument("--workers", type=int, default=int(os.environ.get("NPROC", "4")))
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    rec = pd.read_csv(a.step4_csv)
    nuc_by = {}
    if a.predicted_nuclei:
        nuc = pd.read_csv(a.predicted_nuclei,
                          usecols=["slide_id", "x_wsi", "y_wsi", "predicted_label"])
        nuc_by = {k: g for k, g in nuc.groupby("slide_id")}
        del nuc
    jobs = [(r, nuc_by.get(r["slide_id"]) if a.predicted_nuclei else None)
            for r in rec.to_dict("records")]

    rows, frows, errs, bad = [], [], [], 0
    r_idx = rec.set_index("slide_id")
    with Pool(a.workers, initializer=_init, initargs=(a.pipeline_dir,)) as pool:
        for i, (r, f, checks, e) in enumerate(pool.imap_unordered(one_slide, jobs)):
            if e:
                errs.append(e)
                print("ERROR", e, flush=True)
                continue
            rows += r
            if f:
                frows.append(f)
            sid = r[0]["slide_id"]
            for band, tp, ngt, npred in checks:
                want = tuple(int(r_idx.at[sid, f"band{band}_{k}"]) for k in ("tp", "n_gt", "n_pred"))
                if (tp, ngt, npred) != want:
                    bad += 1
                    print(f"MISMATCH {sid} band{band}: {(tp, ngt, npred)} vs Step 4 {want}")
            if i % 25 == 0:
                print(f"{i + 1}/{len(jobs)} slides", flush=True)
    print(f"slides={len(jobs)} errors={len(errs)} mismatches_vs_step4={bad}")
    if errs or bad:
        sys.exit("stopped: errors or mismatches against Step 4")

    df = pd.DataFrame(rows).sort_values(["slide_id", "band", "type"], key=lambda s: s.astype(str))
    df.to_csv(out / "pertype_per_slide.csv", index=False)
    fate_cols = [f"tp_{f}" for f in FATES]
    pooled = df.groupby(["band", "type"], sort=False)[["n_dots", "tp"] + fate_cols].sum().reset_index()
    pooled["recall"] = pooled.tp / pooled.n_dots
    for f in FATES:
        pooled[f"share_of_tp_{f}"] = pooled[f"tp_{f}"] / pooled.tp
    pooled.to_csv(out / "pertype_pooled.csv", index=False)

    lines = [f"slides={df.slide_id.nunique()}  (Step 4 check: 0 mismatches)", "",
             "Recall per expert dot type (pooled):"]
    for _, p in pooled.iterrows():
        lines.append(f"  band {p.band!s:>3}  {p.type:10s}  {int(p.tp):7d} / {int(p.n_dots):7d} = {p.recall:.3f}")
    if a.predicted_nuclei:
        lines += ["", "Step 5 label of matched expert dots (share of matched dots):"]
        for _, p in pooled.iterrows():
            lines.append(f"  band {p.band!s:>3}  {p.type:10s}  " + "  ".join(
                f"{f}={int(p[f'tp_{f}'])} ({p[f'share_of_tp_{f}']:.1%})" for f in FATES))
        fd = pd.DataFrame(frows).sort_values("slide_id")
        fd.to_csv(out / "filter_per_slide.csv", index=False)
        n = int(fd.n_filtered_in_region.sum())
        lines += ["", "Detections removed by the hematoxylin filter inside the annotated region:",
                  f"  total {n}; matching no expert dot {int(fd.n_filtered_no_dot.sum())} "
                  f"({fd.n_filtered_no_dot.sum() / max(n, 1):.1%}); matching an osteocyte dot "
                  f"{int(fd.n_filtered_osteocyte_dot.sum())}; matching an osteoblast dot "
                  f"{int(fd.n_filtered_osteoblast_dot.sum())}",
                  f"  (Step 5 rows inside the regions not joined to a detection: "
                  f"{int(fd.n_step5_rows_not_joined.sum())})"]
    txt = "\n".join(lines)
    print(txt)
    (out / "summary.txt").write_text(txt + "\n")


if __name__ == "__main__":
    main()

