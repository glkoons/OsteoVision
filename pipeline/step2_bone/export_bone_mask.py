#!/usr/bin/env python3
"""Export bone-only masks from the Step 2 multi-class tissue masks.

Each tissue mask ``{SLIDE}_bone.tif`` (labels 0 to 6; label 2 is the bone
matrix) becomes ``{SLIDE}_bone_only.tif``: a tiled, zlib-compressed,
pyramidal TIFF with the same levels, size and pixel spacing as the input,
where 1 marks bone and 0 marks everything else. Every level is thresholded
from the matching level of the input, so the output agrees with
``tissue_mask == bone_label`` pixel for pixel at every level.

The masks are streamed one tile row at a time with tifffile alone, so memory
stays small even for 150,000 x 150,000 pixel slides. Runs on a CPU, about one
minute per slide.

With ``--bone-area-csv`` each output is checked against the published bone
areas (``bone_area.csv``, written by ``paper/cluster_jobs/step2/04_compute_bone_area.sh``):
the bone pixels counted in the output at the CSV's ``read_level``, scaled by
4**read_level, must equal the CSV's ``bone_pixels`` exactly. The command
exits with status 1 if any slide fails or is missing from the CSV.

Usage (inside the osteovision-analysis container, or any Python 3.8+ with
numpy and tifffile)::

    python3 pipeline/step2_bone/export_bone_mask.py \\
        --tissue-masks precomputed_public/tissue_masks \\
        --output-dir bone_only_masks \\
        --bone-area-csv precomputed_public/bone_area.csv

``--tissue-masks`` takes a folder (every ``*_bone.tif`` in it) or one or more
files. Existing outputs are skipped unless ``--overwrite`` is given; a skipped
output is still checked when ``--bone-area-csv`` is given.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import tifffile

TILE = 512
INPUT_SUFFIX = "_bone.tif"
OUTPUT_SUFFIX = "_bone_only.tif"


def slide_id_of(mask_path: Path) -> str:
    name = Path(mask_path).name
    if not name.endswith(INPUT_SUFFIX):
        raise ValueError(f"{name}: expected a tissue mask named <SLIDE>{INPUT_SUFFIX}")
    return name[: -len(INPUT_SUFFIX)]


def _level_page(series, level: int):
    page = series.levels[level].keyframe
    if not page.is_tiled:
        raise ValueError(f"level {level} of {series.parent.filehandle.name} is not tiled")
    return page


def _row_bands(page, bone_label: int):
    """Yield (H_band, W) bool arrays, one per input tile row, top to bottom.

    Tiles are read and decoded one at a time with tifffile alone (no zarr).
    A tile with no data (byte count 0, written for empty regions) is all 0.
    """
    H, W = page.shape[:2]
    th, tw = page.tilelength, page.tilewidth
    across = -(-W // tw)
    down = -(-H // th)
    fh = page.parent.filehandle
    offsets, counts = page.dataoffsets, page.databytecounts
    jpegtables = getattr(page, "jpegtables", None)
    for r in range(down):
        rows = min(th, H - r * th)
        band = np.zeros((rows, W), bool)
        for c in range(across):
            i = r * across + c
            if not counts[i]:
                continue
            fh.seek(offsets[i])
            seg, _, _ = page.decode(fh.read(counts[i]), i, jpegtables=jpegtables)
            if seg is None:
                continue
            seg = np.asarray(seg)
            if seg.ndim >= 3:
                # (..., length, width, samples): first plane, first sample
                seg = seg.reshape(-1, *seg.shape[-3:])[0, :, :, 0]
            x0 = c * tw
            w = min(tw, W - x0)
            band[:, x0:x0 + w] = seg[:rows, :w] == bone_label
        yield band


def _binary_tiles(page, bone_label: int, counter: list):
    """Yield TILE x TILE uint8 tiles (1 = bone) in row-major order.

    Input tile rows are buffered into TILE-row strips, so the input may use
    any tile size.
    """
    H, W = page.shape[:2]
    buf = np.zeros((0, W), bool)
    produced = 0

    def emit(strip):
        out = np.zeros((TILE, -(-W // TILE) * TILE), np.uint8)
        out[: strip.shape[0], :W] = strip
        counter[0] += int(strip.sum())
        for x in range(0, W, TILE):
            yield out[:, x:x + TILE]

    for band in _row_bands(page, bone_label):
        buf = np.concatenate([buf, band]) if buf.size else band
        while buf.shape[0] >= TILE:
            yield from emit(buf[:TILE])
            buf = buf[TILE:]
            produced += TILE
    if produced < H:
        yield from emit(buf)


def _count_level(page, value: int) -> int:
    return int(sum(int(b.sum()) for b in _row_bands(page, value)))


def export_one(mask_path, out_path, bone_label: int = 2) -> dict:
    """Write the bone-only pyramid for one tissue mask.

    Returns a dict with the slide ID, the number of levels, the level-0 shape,
    the bone pixel count at every level, and the wall time.
    """
    mask_path, out_path = Path(mask_path), Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".partial")
    t0 = time.time()
    counts = []
    with tifffile.TiffFile(mask_path) as tif:
        series = tif.series[0]
        levels = series.levels
        with tifffile.TiffWriter(tmp_path, bigtiff=True) as writer:
            for k, lv in enumerate(levels):
                H, W = lv.shape[:2]
                counter = [0]
                kwargs = dict(
                    shape=(H, W),
                    dtype=np.uint8,
                    tile=(TILE, TILE),
                    compression="zlib",
                    photometric="minisblack",
                    subfiletype=0 if k == 0 else 1,
                    metadata=None,
                )
                # Copy each level's own spacing tags from the input level.
                lv_tags = lv.keyframe.tags
                if "XResolution" in lv_tags and "YResolution" in lv_tags:
                    kwargs["resolution"] = (lv_tags["XResolution"].value, lv_tags["YResolution"].value)
                    if "ResolutionUnit" in lv_tags:
                        kwargs["resolutionunit"] = lv_tags["ResolutionUnit"].value
                writer.write(_binary_tiles(_level_page(series, k), bone_label, counter), **kwargs)
                counts.append(counter[0])
    tmp_path.replace(out_path)
    return {
        "slide_id": slide_id_of(mask_path),
        "output": str(out_path),
        "levels": len(counts),
        "shape0": tuple(levels[0].shape[:2]),
        "bone_pixels_per_level": counts,
        "seconds": round(time.time() - t0, 1),
    }


def count_bone_at_level(bone_only_path, level: int) -> int:
    """Count pixels equal to 1 at one level of a bone-only TIFF."""
    with tifffile.TiffFile(bone_only_path) as tif:
        series = tif.series[0]
        level = min(int(level), len(series.levels) - 1)
        return _count_level(_level_page(series, level), 1)


def load_bone_area_csv(path) -> dict:
    with open(path, newline="") as fh:
        rows = {r["slide_id"]: r for r in csv.DictReader(fh)}
    needed = {"bone_pixels", "read_level", "bone_area_mm2", "spacing_um_per_px"}
    if rows:
        missing = needed - set(next(iter(rows.values())).keys())
        if missing:
            raise ValueError(f"{path}: missing column(s) {sorted(missing)}")
    return rows


def check_against_bone_area(bone_only_path, row: dict) -> tuple[bool, str]:
    """Compare one bone-only mask with its bone_area.csv row.

    The CSV counts bone at ``read_level`` and scales by the level downsample
    squared (4**level for a 2x pyramid). The same count from the output must
    reproduce ``bone_pixels`` exactly.
    """
    level = int(row["read_level"])
    n = count_bone_at_level(bone_only_path, level)
    equiv = n * (4 ** level)
    expected = int(row["bone_pixels"])
    spacing_mm = float(row["spacing_um_per_px"]) / 1000.0
    area = equiv * spacing_mm * spacing_mm
    ok = equiv == expected
    msg = (f"level {level}: {n} px -> {equiv} equivalent px "
           f"(bone_area.csv {expected}); area {area:.6f} mm2 "
           f"(bone_area.csv {float(row['bone_area_mm2']):.6f})")
    return ok, msg


def _discover(inputs) -> list[Path]:
    paths: list[Path] = []
    for item in inputs:
        p = Path(item)
        if p.is_dir():
            paths.extend(sorted(p.glob("*" + INPUT_SUFFIX)))
        elif p.is_file():
            paths.append(p)
        else:
            raise FileNotFoundError(f"{p} does not exist")
    return paths


def _job(args):
    mask_path, out_dir, bone_label, overwrite = args
    out_path = Path(out_dir) / (slide_id_of(mask_path) + OUTPUT_SUFFIX)
    if out_path.exists() and not overwrite:
        return {"slide_id": slide_id_of(mask_path), "output": str(out_path), "skipped": True}
    return export_one(mask_path, out_path, bone_label)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tissue-masks", nargs="+", required=True,
                    help="folder of <SLIDE>_bone.tif tissue masks, or the files themselves")
    ap.add_argument("--output-dir", required=True, help="where <SLIDE>_bone_only.tif files are written")
    ap.add_argument("--bone-label", type=int, default=2,
                    help="tissue-mask label exported as bone (default 2, the bone matrix)")
    ap.add_argument("--bone-area-csv", help="bone_area.csv to check every output against")
    ap.add_argument("--workers", type=int, default=1, help="slides processed in parallel (default 1)")
    ap.add_argument("--overwrite", action="store_true", help="rewrite outputs that already exist")
    args = ap.parse_args(argv)

    masks = _discover(args.tissue_masks)
    if not masks:
        print("No *_bone.tif tissue masks found.", file=sys.stderr)
        return 1
    areas = load_bone_area_csv(args.bone_area_csv) if args.bone_area_csv else None
    print(f"{len(masks)} tissue mask(s) -> {args.output_dir} (bone label {args.bone_label})")

    jobs = [(m, args.output_dir, args.bone_label, args.overwrite) for m in masks]
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(_job, jobs))
    else:
        results = [_job(j) for j in jobs]

    failures = 0
    for r in results:
        line = f"{r['slide_id']}: "
        line += "exists, skipped" if r.get("skipped") else (
            f"{r['levels']} levels, level 0 {r['shape0'][1]} x {r['shape0'][0]} px, {r['seconds']} s")
        if areas is not None:
            row = areas.get(r["slide_id"])
            if row is None:
                failures += 1
                line += "; CHECK FAILED: slide not in bone_area.csv"
            else:
                ok, msg = check_against_bone_area(r["output"], row)
                failures += 0 if ok else 1
                line += ("; check passed, " if ok else "; CHECK FAILED, ") + msg
        print(line)
    if areas is not None:
        print(f"Checked {len(results)} slide(s) against {args.bone_area_csv}: "
              f"{len(results) - failures} passed, {failures} failed.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
