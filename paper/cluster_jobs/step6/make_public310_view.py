#!/usr/bin/env python3
"""Build a public-ID view of the Step 1 and Step 2 masks for the 310-slide dataset.

paper/analyses/osteoclast_spatial_summary.py expects <masks-root>/step1/roi_masks/{id}_roi_mask.tif
and <masks-root>/step2/tissue_masks/{id}_bone.tif named like the annotation files.
The published dataset names slides BONE_0001 to BONE_0310 and deposits the Step 2
masks under those names, but not the Step 1 ROI masks, which exist only under the
internal names. This script makes a folder of symbolic links:

    <out>/step2/tissue_masks/BONE_nnnn_bone.tif     -> deposited mask (public name)
    <out>/step1/roi_masks/BONE_nnnn_roi_mask.tif    -> internal ROI mask (via the mapping)

for exactly the slides of the mapping (status "included", 310), and fails if any
target is missing. The mapping never leaves this machine; the view holds links only.

Usage:
    python3 make_public310_view.py --mapping pub/data/private_name_mapping.csv \
        --deposit-masks <public_310>/precomputed_public/tissue_masks \
        --roi-masks <osteovision>/step1/roi_masks --out <view>
"""
import argparse
import csv
import os
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mapping", type=Path, required=True)
    ap.add_argument("--deposit-masks", type=Path, required=True)
    ap.add_argument("--roi-masks", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ns = ap.parse_args()

    with open(ns.mapping, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r.get("status", "included") == "included"]
    tm = ns.out / "step2" / "tissue_masks"
    rm = ns.out / "step1" / "roi_masks"
    tm.mkdir(parents=True, exist_ok=True)
    rm.mkdir(parents=True, exist_ok=True)
    missing = []
    for r in rows:
        pub, internal = r["new_name"], r["old_name"]
        pairs = [(ns.deposit_masks / f"{pub}_bone.tif", tm / f"{pub}_bone.tif"),
                 (ns.roi_masks / f"{internal}_roi_mask.tif", rm / f"{pub}_roi_mask.tif")]
        for target, link in pairs:
            if not target.exists():
                missing.append(f"{pub}: {'deposited mask' if 'bone' in link.name else 'ROI mask'} missing")
                continue
            if link.is_symlink() or link.exists():
                link.unlink()
            os.symlink(target, link)
    if missing:
        sys.exit("ERROR: %d targets missing, e.g. %s" % (len(missing), missing[:3]))
    print(f"View ready: {len(rows)} slides, {len(rows) * 2} links in {ns.out}")


if __name__ == "__main__":
    main()
