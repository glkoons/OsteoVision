"""Descriptive spatial summary of osteoclast annotations.

For each slide with osteoclast annotations, computes:
- Osteoclast polygon centroid distance to bone surface
- Comparison with osteoblast/osteocyte distances on the same slides

Outputs a per-donor summary table and cohort-level statistics for
a supplementary table.

Usage:
    python paper/analyses/osteoclast_spatial_summary.py \
        --xml-root /path/to/annotations \
        --masks-root /path/to/osteovision \
        --wsi-root /path/to/images \
        --output-dir /path/to/output \
        --donor-csv /path/to/donor_metadata.csv

The donor of each slide comes from the donor table (``--donor-csv``, columns
``slide_id`` and ``donor_id``); it is never parsed from the slide name, because
public slide IDs do not encode it.
"""
from __future__ import annotations

import argparse
import logging
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd

# The helpers moved in the 2026-06-03 step renumbering: the ASAP ROI parser
# is now in pipeline/step4_detection_eval/step4_utils.py and the bone-surface
# distance function in pipeline/step5_classification/step5_utils.py.
sys.path.insert(0, str((next(p for p in Path(__file__).resolve().parents if (p / "pipeline").is_dir())) / "pipeline" / "step4_detection_eval"))
sys.path.insert(0, str((next(p for p in Path(__file__).resolve().parents if (p / "pipeline").is_dir())) / "pipeline" / "step5_classification"))
sys.path.insert(0, str((next(p for p in Path(__file__).resolve().parents if (p / "pipeline").is_dir())) / "pipeline"))
import slide_exclusion  # noqa: E402

# The donor lookup lives beside this script (paper/analyses/_donor_table.py).
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _donor_table import DONOR_REQUIRED, donor_for_slides  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)


def parse_osteoclast_centroids(xml_path: Path) -> list[tuple[float, float, int]]:
    """Extract osteoclast polygon centroids from ASAP XML.

    Returns list of (x_wsi, y_wsi, n_vertices) tuples.
    Single-vertex "polygons" are flagged by n_vertices=1.
    """
    tree = ET.parse(xml_path)
    results = []
    for ann in tree.findall(".//Annotation"):
        if ann.get("PartOfGroup", "") != "Osteoclasts":
            continue
        coords = ann.findall(".//Coordinate")
        xs = [float(c.get("X")) for c in coords]
        ys = [float(c.get("Y")) for c in coords]
        if xs:
            cx = sum(xs) / len(xs)
            cy = sum(ys) / len(ys)
            results.append((cx, cy, len(coords)))
    return results


def main(argv=None):
    """Write the per-slide osteoclast summary CSV and print cohort statistics.

    Args:
        argv: command-line arguments (defaults to ``sys.argv[1:]``).
    """
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--xml-root", type=Path, required=True)
    ap.add_argument("--masks-root", type=Path, required=True)
    ap.add_argument("--wsi-root", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--mpp", type=float, default=0.24)
    ap.add_argument("--donor-csv", type=Path, default=None,
                    help="Donor table (columns slide_id, donor_id; layout of "
                         "pipeline/step6_statistics/donor_metadata.csv). "
                         "Required: annotation files carry no donor.")
    slide_exclusion.add_cli_arguments(ap)
    ns = ap.parse_args(argv)
    # Annotation XMLs never carry a donor, so the table is always required.
    # Stop before any slide is processed.
    if ns.donor_csv is None:
        raise SystemExit(DONOR_REQUIRED.format(
            context="The annotation folder (--xml-root)"))

    import step4_utils
    import step5_utils

    ns.output_dir.mkdir(parents=True, exist_ok=True)

    # Find all XMLs with osteoclast annotations
    xml_files = sorted(ns.xml_root.glob("*.xml"))
    n_xml_found = len(xml_files)
    # Exclusion list (--excluded-slides): a raw folder listing, so every
    # listed slide must be found.
    exclusion = slide_exclusion.from_cli(ns)
    kept_ids, excluded_here = slide_exclusion.split_ids(
        exclusion, [x.stem for x in xml_files],
        "osteoclast_spatial_summary.py (annotation XMLs)", require="all")
    kept = set(kept_ids)
    xml_files = [x for x in xml_files if x.stem in kept]
    donor_of = donor_for_slides([x.stem for x in xml_files], ns.donor_csv,
                                "The annotation folder (--xml-root)")
    rows = []
    no_distances = []  # slides with osteoclasts but no distance (missing input or failure)

    for xml_path in xml_files:
        slide_id = xml_path.stem
        centroids = parse_osteoclast_centroids(xml_path)
        if not centroids:
            continue

        n_real = sum(1 for _, _, nv in centroids if nv > 1)
        n_single = sum(1 for _, _, nv in centroids if nv == 1)

        # Try to compute bone surface distances
        bone_path = ns.masks_root / "step2" / "tissue_masks" / f"{slide_id}_bone.tif"
        roi_path = ns.masks_root / "step1" / "roi_masks" / f"{slide_id}_roi_mask.tif"
        wsi_path = ns.wsi_root / slide_id / f"{slide_id}.mrxs"

        dists = []
        if bone_path.exists() and roi_path.exists() and wsi_path.exists():
            try:
                # Use real polygon centroids only (skip single-vertex points)
                real_centroids = [(x, y) for x, y, nv in centroids if nv > 1]
                if not real_centroids:
                    real_centroids = [(x, y) for x, y, nv in centroids]

                xs = np.array([c[0] for c in real_centroids])
                ys = np.array([c[1] for c in real_centroids])

                # Parse ROI (returns ROI dataclass with x0/x1/y0/y1 + w/h props)
                roi_ann = step4_utils.parse_asap_roi_and_dots(
                    xml_path, roi_group_name="roi",
                    dot_groups=["Osteocytes", "Osteoblasts"],
                )
                roi = roi_ann[0]
                roi_x0 = float(roi.x0)
                roi_y0 = float(roi.y0)
                roi_w = float(roi.w)
                roi_h = float(roi.h)

                cfg = {
                    "bone_label": 2,
                    "target_mpp": 4.0,
                    "max_pages_to_scan": 16,
                    "wsi_mpp_fallback": 0.2426,
                    "max_dist_um_for_crop": 110.0,
                    "mpp_um_per_px": ns.mpp,
                }
                d = step5_utils.get_surface_distances_for_nuclei(
                    x_wsi=xs, y_wsi=ys,
                    roi_x0=roi_x0, roi_y0=roi_y0,
                    roi_w=roi_w, roi_h=roi_h,
                    roi_mask_path=roi_path,
                    bone_mask_path=bone_path,
                    wsi_path=wsi_path,
                    cfg=cfg,
                )
                dists = [v for v in d if not np.isnan(v)]
            except Exception as e:
                log.warning("Distance computation failed for %s: %s", slide_id, e)

        row = {
            "slide_id": slide_id,
            "donor_id": donor_of[slide_id],
            "n_osteoclasts_total": len(centroids),
            "n_real_polygons": n_real,
            "n_single_point": n_single,
        }
        if not dists:
            no_distances.append(slide_id)
            if not (bone_path.exists() and roi_path.exists() and wsi_path.exists()):
                log.warning("No distances for %s: missing input (bone mask %s, ROI mask %s, WSI %s)", slide_id,
                            bone_path.exists(), roi_path.exists(), wsi_path.exists())
        if dists:
            row["bone_dist_median_um"] = round(np.median(dists), 1)
            row["bone_dist_p25_um"] = round(np.percentile(dists, 25), 1)
            row["bone_dist_p75_um"] = round(np.percentile(dists, 75), 1)
            row["bone_dist_min_um"] = round(min(dists), 1)
            row["bone_dist_max_um"] = round(max(dists), 1)

        rows.append(row)
        if len(rows) % 10 == 0:
            log.info("Processed %d/%d slides with osteoclasts", len(rows), len(rows))

    df = pd.DataFrame(rows)
    out_path = ns.output_dir / "osteoclast_spatial_summary.csv"
    df.to_csv(out_path, index=False)
    log.info("Written: %s (%d slides)", out_path, len(df))
    slide_exclusion.write_provenance(out_path, slide_exclusion.provenance_record(
        "paper/analyses/osteoclast_spatial_summary.py", exclusion,
        slides_in=n_xml_found, slides_out=len(xml_files), excluded=excluded_here,
        extra={"slides_with_osteoclasts": int(len(df)),
               "slides_without_distances": len(no_distances)}))
    if no_distances:
        log.warning("%d slide(s) with osteoclasts have no distances; see the warnings above.", len(no_distances))

    # Print summary
    print()
    print("=== Osteoclast annotation summary ===")
    print(f"Slides with osteoclasts: {len(df)}")
    print(f"Total polygons: {df['n_osteoclasts_total'].sum()}")
    print(f"  Real polygons: {df['n_real_polygons'].sum()}")
    print(f"  Single-point: {df['n_single_point'].sum()}")

    if "bone_dist_median_um" in df.columns:
        valid = df["bone_dist_median_um"].dropna()
        if len(valid) > 0:
            print()
            print("Bone surface distance (median per slide, real polygons only):")
            print(f"  Cohort median: {valid.median():.1f} um")
            print(f"  IQR: {valid.quantile(0.25):.1f} - {valid.quantile(0.75):.1f} um")
            print(f"  Range: {valid.min():.1f} - {valid.max():.1f} um")

    # Per-donor summary
    donor_df = df.groupby("donor_id").agg(
        n_slides=("slide_id", "count"),
        n_osteoclasts=("n_real_polygons", "sum"),
    ).reset_index()
    print()
    print("Per-donor:")
    print(donor_df.to_string(index=False))


if __name__ == "__main__":
    main()
