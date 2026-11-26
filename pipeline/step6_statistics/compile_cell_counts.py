"""
compile_cell_counts.py — Assemble cell_counts_compiled.csv for the OsteoVision Pipeline

Reads three data sources and joins them into the input CSV that Step 6
(statistics / GEE analysis) expects:

1. **XML annotations** — Dot annotations per slide, counted by group
   (e.g. Osteocytes, Osteoblasts). These are the ground-truth cell
   annotations made by a pathologist in ASAP.

2. **Bone masks** — Multi-class pyramidal TIFFs from Step 2. Label 2
   (bone core) pixel count is converted to bone area in mm².

3. **Donor metadata** — donor_metadata.csv with donor_id, sex, age,
   block_id, section_id per slide.

Usage
-----
    python compile_cell_counts.py \\
        --xml_dir       /path/to/annotations \\
        --bone_mask_dir /path/to/tissue_masks \\
        --donor_csv     /path/to/donor_metadata.csv \\
        --output        /path/to/cell_counts_compiled.csv \\
        [--bone_label 2] \\
        [--bone_mask_page 4] \\
        [--dot_groups Osteocytes Osteoblasts] \\
        [--excluded_slides pipeline/excluded_slides.csv] \\
        [--slide_id_mapping_csv /path/to/mapping.csv]

The script skips slides that lack either an XML or a bone mask, so it
can be run while Step 2 is still in progress — re-run later to pick up
newly completed bone masks.
"""

import argparse
import csv
import logging
import sys
from collections import Counter
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import tifffile

# Shared exclusion-list helper (pipeline/slide_exclusion.py), one folder up.
_PIPELINE_DIR = str(Path(__file__).resolve().parent.parent)
if _PIPELINE_DIR not in sys.path:
    sys.path.insert(0, _PIPELINE_DIR)
import slide_exclusion  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    stream=sys.stdout,
)
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# XML dot counting
# ---------------------------------------------------------------------------

def count_dots_by_group(xml_path):
    """Count Dot annotations per PartOfGroup in an ASAP XML file.

    Args:
        xml_path (str or Path): Path to the ASAP annotation XML.

    Returns:
        dict: {group_name: count} for all Dot-type annotations.
            Example: {"Osteocytes": 369, "Osteoblasts": 569}
    """
    tree = ET.parse(str(xml_path))
    counts = Counter()
    for ann in tree.iter("Annotation"):
        if ann.get("Type") == "Dot":
            group = ann.get("PartOfGroup", "unknown")
            counts[group] += 1
    return dict(counts)


# ---------------------------------------------------------------------------
# Bone area from mask
# ---------------------------------------------------------------------------

def compute_bone_area_mm2(bone_mask_path, bone_label=2, page_index=4):
    """Compute bone area in mm² from a multi-class pyramidal TIFF.

    Reads a specific pyramid page (default page 4, 16x downsampled) and
    counts pixels matching the bone label. Converts to mm² using the
    TIFF resolution metadata.

    Args:
        bone_mask_path (str or Path): Path to the bone mask TIFF.
        bone_label (int): Pixel value for bone core (default 2).
        page_index (int): Pyramid page to read. Lower pages are higher
            resolution but slower to read. Page 4 is a good balance
            (16x downsampled, fast to load, accurate enough for area).

    Returns:
        float: Bone area in mm². Returns 0.0 if no bone pixels found.
    """
    with tifffile.TiffFile(str(bone_mask_path)) as tif:
        if page_index >= len(tif.pages):
            page_index = len(tif.pages) - 1
        page = tif.pages[page_index]
        arr = page.asarray()

        # Get resolution from TIFF tags (ResolutionUnit=3 means cm)
        x_res_tag = page.tags.get("XResolution")
        if x_res_tag is None:
            raise ValueError(
                f"No XResolution tag in {bone_mask_path} page {page_index}. "
                "Cannot compute area without resolution metadata."
            )
        num, denom = x_res_tag.value
        px_per_cm = num / denom
        um_per_px = 10000.0 / px_per_cm
        mm_per_px = um_per_px / 1000.0

    bone_px = int((arr == bone_label).sum())
    area_mm2 = bone_px * mm_per_px * mm_per_px
    return area_mm2


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def load_bone_area_csv(bone_area_csv):
    """Load pre-computed bone areas from Step 2's bone_area.csv.

    Args:
        bone_area_csv (str or Path): Path to bone_area.csv with columns
            slide_id, bone_area_mm2.

    Returns:
        dict: {slide_id: bone_area_mm2} mapping.
    """
    areas = {}
    with open(bone_area_csv, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            areas[row["slide_id"]] = float(row["bone_area_mm2"])
    return areas


def discover_annotation_xmls(xml_dir, exclusion=None):
    """List the annotation XMLs to compile, minus the excluded slides.

    This is a raw folder listing, so every slide on the exclusion list must
    be found (otherwise the list and the files do not match and the run
    stops).

    Args:
        xml_dir (str or Path): Directory containing {SLIDE_ID}.xml files.
        exclusion (slide_exclusion.SlideExclusion or None): exclusion list.

    Returns:
        tuple: (xml_files, n_found, excluded): the kept XML paths (sorted),
            the number of XMLs found, and the public IDs excluded.
    """
    xml_files = sorted(Path(xml_dir).glob("*.xml"))
    log.info("Found %d XML files in %s", len(xml_files), xml_dir)
    kept_ids, excluded = slide_exclusion.split_ids(
        exclusion, [p.stem for p in xml_files],
        "step 6 compile_cell_counts (annotation XMLs)", require="all",
    )
    kept = set(kept_ids)
    return [p for p in xml_files if p.stem in kept], len(xml_files), excluded


def compile_cell_counts(
    xml_dir,
    donor_csv,
    output_path,
    bone_area_csv=None,
    bone_mask_dir=None,
    bone_label=2,
    bone_mask_page=4,
    dot_groups=("Osteocytes", "Osteoblasts"),
    bone_mask_suffix="_bone.tif",
    exclusion=None,
):
    """Assemble cell_counts_compiled.csv from annotations, masks, and metadata.

    Bone area can come from two sources (in priority order):
    1. ``bone_area_csv`` — pre-computed by Step 2 (fast, no tifffile needed)
    2. ``bone_mask_dir`` — computed on the fly from mask TIFFs (needs tifffile)

    At least one of these must be provided.

    Args:
        xml_dir (str or Path): Directory containing {SLIDE_ID}.xml files.
        donor_csv (str or Path): Path to donor_metadata.csv.
        output_path (str or Path): Where to write the compiled CSV.
        bone_area_csv (str or Path or None): Path to bone_area.csv from Step 2.
        bone_mask_dir (str or Path or None): Directory with bone mask TIFFs.
        bone_label (int): Label for bone core in the mask (default 2).
        bone_mask_page (int): Pyramid page index for area computation.
        dot_groups (tuple): Annotation groups to count as cell types.
        bone_mask_suffix (str): Suffix for bone mask files.
        exclusion (slide_exclusion.SlideExclusion or None): slides to leave
            out (see ``pipeline/slide_exclusion.py``). Every listed slide must
            be among the XMLs found. A provenance sidecar
            ``<output>.provenance.json`` is written beside the output.

    Returns:
        int: Number of rows written.
    """
    if bone_area_csv is None and bone_mask_dir is None:
        raise ValueError("Provide either --bone_area_csv or --bone_mask_dir")

    xml_dir = Path(xml_dir)
    output_path = Path(output_path)

    # Load pre-computed bone areas if available
    precomputed_areas = {}
    if bone_area_csv is not None:
        bone_area_csv = Path(bone_area_csv)
        if bone_area_csv.exists():
            precomputed_areas = load_bone_area_csv(bone_area_csv)
            log.info("Loaded pre-computed bone areas: %d slides", len(precomputed_areas))

    if bone_mask_dir is not None:
        bone_mask_dir = Path(bone_mask_dir)

    # Load donor metadata
    donors = {}
    with open(donor_csv, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            donors[row["slide_id"]] = row
    log.info("Loaded donor metadata: %d slides", len(donors))

    # Discover XMLs with dot annotations, minus the exclusion list.
    xml_files, n_xml_found, excluded_here = discover_annotation_xmls(xml_dir, exclusion)

    fieldnames = [
        "slide_id", "donor_id", "sex", "age", "block_id", "section_id",
        "bone_area_mm2",
    ] + list(dot_groups)

    rows = []
    skipped_no_mask = 0
    skipped_no_donor = 0
    skipped_no_dots = 0

    for xml_path in xml_files:
        slide_id = xml_path.stem

        # Check donor metadata
        if slide_id not in donors:
            skipped_no_donor += 1
            continue

        # Count dot annotations
        dot_counts = count_dots_by_group(xml_path)
        if not any(dot_counts.get(g, 0) > 0 for g in dot_groups):
            skipped_no_dots += 1
            continue

        # Get bone area: prefer pre-computed CSV, fall back to mask
        bone_area = precomputed_areas.get(slide_id)
        if bone_area is None and bone_mask_dir is not None:
            bone_mask_path = bone_mask_dir / f"{slide_id}{bone_mask_suffix}"
            if not bone_mask_path.exists():
                bone_mask_path = bone_mask_dir / slide_id / f"{slide_id}{bone_mask_suffix}"
            if bone_mask_path.exists():
                try:
                    bone_area = compute_bone_area_mm2(
                        bone_mask_path, bone_label=bone_label, page_index=bone_mask_page,
                    )
                except Exception as exc:
                    log.warning("Failed bone area for %s: %s", slide_id, exc)

        if bone_area is None:
            skipped_no_mask += 1
            continue

        if bone_area <= 0:
            log.warning("Zero bone area for %s — skipping", slide_id)
            continue

        # Assemble row
        donor = donors[slide_id]
        row = {
            "slide_id": slide_id,
            "donor_id": donor["donor_id"],
            "sex": donor["sex"],
            "age": donor["age"],
            "block_id": donor["block_id"],
            "section_id": donor["section_id"],
            "bone_area_mm2": f"{bone_area:.6f}",
        }
        for g in dot_groups:
            row[g] = dot_counts.get(g, 0)
        rows.append(row)

    # Sort by donor_id, block_id, section_id
    # Whole numbers sort numerically, as before; text labels (for example
    # "D07") are accepted too and sort after the numbers.
    def _id_key(v):
        s = str(v).strip()
        return (0, int(s), "") if s.lstrip("-").isdigit() else (1, 0, s)
    rows.sort(key=lambda r: (_id_key(r["donor_id"]), _id_key(r["block_id"]), _id_key(r["section_id"])))

    # Write CSV
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    log.info("Written %d rows to %s", len(rows), output_path)
    slide_exclusion.write_provenance(output_path, slide_exclusion.provenance_record(
        "pipeline/step6_statistics/compile_cell_counts.py", exclusion,
        slides_in=n_xml_found, slides_out=len(rows), excluded=excluded_here,
        extra={"donor_csv_sha256": slide_exclusion.file_sha256(donor_csv)},
    ))
    log.info("Skipped: %d no bone mask, %d no donor, %d no dots",
             skipped_no_mask, skipped_no_donor, skipped_no_dots)
    return len(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compile cell counts CSV for the OsteoVision pipeline"
    )
    parser.add_argument("--xml_dir", required=True,
                        help="Directory with ASAP annotation XMLs")
    parser.add_argument("--donor_csv", required=True,
                        help="Path to donor_metadata.csv")
    parser.add_argument("--output", required=True,
                        help="Output CSV path")
    parser.add_argument("--bone_area_csv", default=None,
                        help="Pre-computed bone_area.csv from Step 2 (preferred)")
    parser.add_argument("--bone_mask_dir", default=None,
                        help="Directory with bone mask TIFFs (fallback if no bone_area_csv)")
    parser.add_argument("--bone_label", type=int, default=2,
                        help="Bone core label in mask (default: 2)")
    parser.add_argument("--bone_mask_page", type=int, default=4,
                        help="Pyramid page for area calculation (default: 4)")
    parser.add_argument("--dot_groups", nargs="+",
                        default=["Osteocytes", "Osteoblasts"],
                        help="Annotation groups to count (default: Osteocytes Osteoblasts)")
    slide_exclusion.add_cli_arguments(parser, underscore=True)
    args = parser.parse_args()

    compile_cell_counts(
        xml_dir=args.xml_dir,
        donor_csv=args.donor_csv,
        output_path=args.output,
        bone_area_csv=args.bone_area_csv,
        bone_mask_dir=args.bone_mask_dir,
        bone_label=args.bone_label,
        bone_mask_page=args.bone_mask_page,
        dot_groups=tuple(args.dot_groups),
        exclusion=slide_exclusion.from_cli(args),
    )
