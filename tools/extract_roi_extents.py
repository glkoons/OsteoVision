#!/usr/bin/env python3
"""Extract the region-of-interest (ROI) extent of every section from its ASAP XML.

Each section's annotation file carries exactly one ``Rectangle`` annotation in
the group ``ROI``. Other rectangles in the same file belong to the
``Grid Overlay`` group and must NOT be treated as the ROI.

The selection rule here deliberately mirrors
``pipeline/step1_roi/step1_utils.py:126-135`` exactly, so that the ROI reported
by this script is the same rectangle that step 1 rasterized into the ROI mask
that bounded segmentation: the group name is matched case-insensitively, only
``Type="Rectangle"`` annotations qualify
(one file carries two ``Measurement`` annotations mis-assigned to the ROI
group), and the first qualifying annotation wins.

The ROI coordinates are in whole-slide-image level-0 pixel space. This script
records the extent in pixels only; conversion to mm2 happens downstream, using
the per-section base-level pixel spacing recorded in ``bone_area.csv``, so that
the ROI area and the analyzed bone area share one spacing source.

Output CSV columns:
    slide_id        slide identifier (the annotation file name without .xml)
    roi_x0, roi_y0  top-left corner, level-0 pixels
    roi_x1, roi_y1  bottom-right corner, level-0 pixels
    roi_w_px        width in level-0 pixels
    roi_h_px        height in level-0 pixels
    roi_area_px     roi_w_px * roi_h_px
    n_roi_annots    number of annotations found in group "ROI" (expected 1)
"""

import argparse
import csv
import os
import sys
import xml.etree.ElementTree as ET

ROI_GROUP = "roi"


def parse_roi_extent(xml_path):
    """Read the single ROI rectangle from one ASAP annotation file.

    Args:
        xml_path: path to the ``.xml`` annotation file for one section.

    Returns:
        dict with the ROI corner coordinates, width, height, area (all in
        level-0 pixels), and how many rectangles were in the ROI group, or
        ``None`` if the file contains no ROI rectangle.
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()

    # Same filter as step 1: rectangle type, group "roi" case-insensitively.
    roi_rects = [
        a for a in root.findall(".//Annotation")
        if a.get("Type") == "Rectangle"
        and (a.get("PartOfGroup") or "").lower() == ROI_GROUP
    ]
    if not roi_rects:
        return None

    # Step 1 takes the first qualifying rectangle; do the same so the reported
    # extent is the one that actually bounded segmentation.
    xs, ys = [], []
    for coord in roi_rects[0].findall(".//Coordinate"):
        xs.append(float(coord.get("X")))
        ys.append(float(coord.get("Y")))

    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    w, h = x1 - x0, y1 - y0

    return {
        "roi_x0": x0,
        "roi_y0": y0,
        "roi_x1": x1,
        "roi_y1": y1,
        "roi_w_px": w,
        "roi_h_px": h,
        "roi_area_px": w * h,
        "n_roi_annots": len(roi_rects),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations-dir", required=True,
                        help="Directory holding one {slide_id}.xml per section.")
    parser.add_argument("--slide-list", required=True,
                        help="CSV whose first column holds the slide IDs to process "
                             "(bone_area.csv works directly).")
    parser.add_argument("--output", required=True, help="Destination CSV path.")
    args = parser.parse_args()

    with open(args.slide_list, newline="") as handle:
        reader = csv.reader(handle)
        next(reader, None)  # discard header
        slide_ids = [row[0].strip() for row in reader if row and row[0].strip()]

    fields = ["slide_id", "roi_x0", "roi_y0", "roi_x1", "roi_y1",
              "roi_w_px", "roi_h_px", "roi_area_px", "n_roi_annots"]

    rows, missing_file, missing_roi = [], [], []
    for slide_id in slide_ids:
        xml_path = os.path.join(args.annotations_dir, slide_id + ".xml")
        if not os.path.exists(xml_path):
            missing_file.append(slide_id)
            continue
        extent = parse_roi_extent(xml_path)
        if extent is None:
            missing_roi.append(slide_id)
            continue
        extent["slide_id"] = slide_id
        rows.append(extent)

    with open(args.output, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    print("slides requested : %d" % len(slide_ids))
    print("ROI extents found: %d" % len(rows))
    print("missing XML file : %d %s" % (len(missing_file), missing_file[:5]))
    print("no ROI group     : %d %s" % (len(missing_roi), missing_roi[:5]))
    multi = [r["slide_id"] for r in rows if r["n_roi_annots"] != 1]
    print("not exactly 1 ROI: %d %s" % (len(multi), multi[:5]))
    print("wrote %s" % args.output)

    return 0 if not missing_file and not missing_roi else 1


if __name__ == "__main__":
    sys.exit(main())
