#!/usr/bin/env python3
"""Write the Step 5 cell-type predictions as ASAP annotation files.

Three ASAP XML files per slide, read by ASAP's "Load" button in the Annotations
panel, with one dot per classified nucleus at its level-0 pixel position.
The dots are grouped so each class can be shown, hidden, or recolored on
its own in ASAP:

=====================================================  =========  ====================
Group                                                  Color      Step 5 label
=====================================================  =========  ====================
Predicted osteoblasts                                  #e69f00    ``osteoblast``
Predicted osteocytes                                   #56b4e9    ``osteocyte``
Predicted osteocytes removed by hematoxylin filter     #999999    ``lacuna_filtered``
=====================================================  =========  ====================

The group names say "Predicted" so the dots are never mistaken for the
expert annotations, whose groups are ``Osteoblasts`` (#ffff00) and
``Osteocytes`` (#0000ff). The colors are from the Okabe-Ito palette and
differ from the expert colors.

Detections outside the inference zone are not classified, so Step 5 does
not write them to ``predicted_nuclei.csv`` and they are not exported. To
find them, take the HoVer-Net detections of the slide
(``precomputed_public/hovernet_json/<slide_id>.json``, or your own Step 3
output) and remove those in the table: ``pred_id`` in the table is the
detection's id in the JSON (the key of its entry under ``"nuc"``). Every
group is declared in each file, even when empty, so the Annotations panel
lists the same groups for every slide.

Input: ``<output>/step5_classification/predictions/predicted_nuclei.csv``
(columns ``slide_id``, ``x_wsi``, ``y_wsi``, ``predicted_label``; written by
the Step 5 notebook or by ``run_cpu_path.py``).
Output, three files per slide in ``<output>/step5_classification/asap/``:

* ``<slide_id>_predictions.xml``: all three groups;
* ``<slide_id>_osteoblasts.xml``: "Predicted osteoblasts" only;
* ``<slide_id>_osteocytes.xml``: "Predicted osteocytes" and "Predicted
  osteocytes removed by hematoxylin filter".

Load the one you want in ASAP; there is no need to delete groups by hand.

Usage, inside the analysis container::

    python3 /app/scripts/export_to_asap.py --output-dir /output --slide BONE_0235

Leave out ``--slide`` to write every slide in the table. ``--slide`` can be
given more than once. Needs only Python 3 and pandas.
"""
from __future__ import annotations

import argparse
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

PREDICTIONS = Path("step5_classification") / "predictions" / "predicted_nuclei.csv"
ASAP_DIR = Path("step5_classification") / "asap"

# (group name, color, Step 5 predicted_label), in the order ASAP lists them.
GROUPS = (
    ("Predicted osteoblasts", "#e69f00", "osteoblast"),
    ("Predicted osteocytes", "#56b4e9", "osteocyte"),
    ("Predicted osteocytes removed by hematoxylin filter", "#999999", "lacuna_filtered"),
)
REQUIRED = ("slide_id", "x_wsi", "y_wsi", "predicted_label")
# The three files written per slide: file-name suffix and the Step 5 labels
# each holds. The osteocyte file keeps both osteocyte groups, so the
# hematoxylin filter's removals stay visible.
FILES = {
    "predictions": ("osteoblast", "osteocyte", "lacuna_filtered"),
    "osteoblasts": ("osteoblast",),
    "osteocytes": ("osteocyte", "lacuna_filtered"),
}


def build_xml(slide_rows: pd.DataFrame, labels=FILES["predictions"]) -> ET.ElementTree:
    """Return the ASAP annotation tree for one slide's prediction rows."""
    root = ET.Element("ASAP_Annotations")
    anns = ET.SubElement(root, "Annotations")
    groups = ET.SubElement(root, "AnnotationGroups")
    n = 0
    for name, color, label in GROUPS:
        if label not in labels:
            continue
        pts = slide_rows.loc[slide_rows["predicted_label"] == label, ["x_wsi", "y_wsi"]]
        for x, y in pts.itertuples(index=False, name=None):
            n += 1
            a = ET.SubElement(anns, "Annotation", {
                "Name": f"Annotation {n}", "Type": "Dot",
                "PartOfGroup": name, "Color": color})
            c = ET.SubElement(a, "Coordinates")
            ET.SubElement(c, "Coordinate", {"Order": "0", "X": f"{float(x):.2f}", "Y": f"{float(y):.2f}"})
        g = ET.SubElement(groups, "Group", {"Name": name, "PartOfGroup": "None", "Color": color})
        ET.SubElement(g, "Attributes")
    ET.indent(root)
    return ET.ElementTree(root)


def export(predictions_csv: Path, out_dir: Path, slides: list[str] | None) -> list[Path]:
    """Write three XMLs per slide (see FILES); return the written paths."""
    if not predictions_csv.is_file():
        raise SystemExit(f"Predictions table not found: {predictions_csv}\n"
                         "Run Step 5 first (notebook or run_cpu_path.py).")
    df = pd.read_csv(predictions_csv, dtype={"slide_id": str})
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise SystemExit(f"{predictions_csv} lacks column(s): {', '.join(missing)}")
    known = {g[2] for g in GROUPS}
    other = sorted(set(df["predicted_label"].dropna().astype(str)) - known)
    if other:
        print(f"Note: labels without a group are not written: {', '.join(other)}", file=sys.stderr)
    wanted = slides or sorted(df["slide_id"].unique())
    absent = [s for s in wanted if s not in set(df["slide_id"])]
    if absent:
        raise SystemExit(f"Slide(s) not in {predictions_csv}: {', '.join(absent)}")
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for sid in wanted:
        rows = df[df["slide_id"] == sid]
        for suffix, labels in FILES.items():
            path = out_dir / f"{sid}_{suffix}.xml"
            build_xml(rows, labels).write(path, encoding="utf-8", xml_declaration=True)
            written.append(path)
        counts = ", ".join(f"{(rows['predicted_label'] == lab).sum()} {lab}" for _, _, lab in GROUPS)
        print(f"{sid}: {', '.join(p.name for p in written[-len(FILES):])}  ({counts})")
    return written


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Per slide, three files in step5_classification/asap/:\n"
               "  <slide_id>_predictions.xml  all three groups\n"
               "  <slide_id>_osteoblasts.xml  Predicted osteoblasts\n"
               "  <slide_id>_osteocytes.xml   Predicted osteocytes, and Predicted osteocytes\n"
               "                              removed by hematoxylin filter\n"
               "Detections outside the inference zone are not exported: they are the\n"
               "HoVer-Net JSON detections whose id is not a pred_id in predicted_nuclei.csv.")
    p.add_argument("--output-dir", type=Path, required=True,
                   help="The pipeline output folder (the notebooks' /output).")
    p.add_argument("--slide", action="append", dest="slides", metavar="SLIDE_ID",
                   help="Slide to export; repeat for more. Default: every slide.")
    p.add_argument("--predictions-csv", type=Path,
                   help=f"Override the input table (default: <output-dir>/{PREDICTIONS.as_posix()}).")
    p.add_argument("--asap-dir", type=Path,
                   help=f"Override the output folder (default: <output-dir>/{ASAP_DIR.as_posix()}).")
    a = p.parse_args(argv)
    export(a.predictions_csv or a.output_dir / PREDICTIONS,
           a.asap_dir or a.output_dir / ASAP_DIR, a.slides)
    return 0


if __name__ == "__main__":
    sys.exit(main())
