#!/usr/bin/env python3
"""Convert one whole-slide image (for example a de-identified MIRAX .mrxs slide) to a pyramidal TIFF.

The TIFF keeps the full level-0 canvas of the source (same width and height in pixels as OpenSlide
reports for level 0) and its pixel size, so coordinates made on the source slide (ASAP annotations,
HoVer-Net detections, OsteoVision outputs) point to the same place in the TIFF. Areas outside the
scanned region, which OpenSlide returns as transparent, are written as white.

The TIFF is written with ASAP's own writer (multiresolutionimageinterface), tiled and JPEG-compressed,
with a full pyramid. ASAP cannot read TIFFs written by the general-purpose tifffile writer, which is why
this script does not use it. ASAP and OpenSlide read the result (tested).

Know before you convert: the scanner stored the tissue as JPEG tiles, and conversion decodes and
re-compresses them. The TIFF is therefore close to, but not exactly, the scanned pixels (the script
reports the difference on a sample; on a test slide, median 0.35 grey levels per tissue tile at full
resolution). The OsteoVision paper analyzed the MIRAX files themselves. Full resolution is slow and large:
the test slide (272,128 x 294,144 px) took 56 minutes on 6 cores and gave a 5.5 GB TIFF from a 0.59 GB
MIRAX slide at the default quality.

Usage
-----
    python convert_mrxs_to_tiff.py SLIDE.mrxs OUT.tif [--quality 90] [--workers 4] [--level 0] [--check 40]

``--level`` converts a lower-resolution pyramid level instead of full resolution (coordinates then
scale by that level's downsample factor, which the script prints). ``--check N`` compares N random
tissue tiles of the TIFF with the source afterwards (0 to skip). Run it in the OsteoVision-Analysis
container, which provides ASAP 2.2, OpenSlide and numpy; see docs/sharing_slides.md.
"""
import argparse
import json
import multiprocessing as mp
import os
import random
import sys
import time

import numpy as np

TILE = 512
_slide = None


def _init(path):
    global _slide
    import openslide
    _slide = openslide.OpenSlide(path)


def _read_row(args):
    """Read one row of tiles at `level`; tiles outside the scanned bounds are skipped (None)."""
    level, y, width, bounds, ds = args
    bx0, by0, bx1, by1 = bounds
    row = []
    for x in range(0, width, TILE):
        # tile footprint in level-0 coordinates
        X0, Y0 = int(x * ds), int(y * ds)
        X1, Y1 = int((x + TILE) * ds), int((y + TILE) * ds)
        if X1 <= bx0 or X0 >= bx1 or Y1 <= by0 or Y0 >= by1:
            row.append(None)
            continue
        rgba = np.asarray(_slide.read_region((X0, Y0), level, (TILE, TILE)))
        alpha = rgba[..., 3:4].astype(np.float32) / 255.0
        rgb = rgba[..., :3].astype(np.float32) * alpha + 255.0 * (1.0 - alpha)  # transparent -> white
        row.append(np.rint(rgb).astype(np.uint8))
    return y, row


def convert(src, dst, quality, workers, level):
    import multiresolutionimageinterface as mir
    import openslide

    s = openslide.OpenSlide(src)
    width, height = s.level_dimensions[level]
    ds = s.level_downsamples[level]
    mpp_x = float(s.properties.get(openslide.PROPERTY_NAME_MPP_X, "nan")) * ds
    mpp_y = float(s.properties.get(openslide.PROPERTY_NAME_MPP_Y, "nan")) * ds
    bx = int(s.properties.get("openslide.bounds-x", 0))
    by = int(s.properties.get("openslide.bounds-y", 0))
    bw = int(s.properties.get("openslide.bounds-width", s.dimensions[0]))
    bh = int(s.properties.get("openslide.bounds-height", s.dimensions[1]))
    bounds = (bx, by, bx + bw, by + bh)
    print(f"source level {level}: {width} x {height} px, downsample {ds:g}, pixel size {mpp_x:.4f} x {mpp_y:.4f} um", flush=True)

    w = mir.MultiResolutionImageWriter()
    w.openFile(dst)
    w.setTileSize(TILE)
    w.setCompression(mir.Compression_JPEG)
    w.setJPEGQuality(quality)
    w.setDataType(mir.DataType_UChar)
    w.setColorType(mir.ColorType_RGB)
    w.setInterpolation(mir.Interpolation_Linear)
    if mpp_x == mpp_x and mpp_y == mpp_y:  # not NaN
        sp = mir.vector_double()
        sp.push_back(mpp_x)
        sp.push_back(mpp_y)
        w.setSpacing(sp)
    w.writeImageInformation(width, height)

    white = np.full((TILE, TILE, 3), 255, dtype=np.uint8).flatten()
    rows = [(level, y, width, bounds, ds) for y in range(0, height, TILE)]
    t0, n_read, n_blank = time.time(), 0, 0
    with mp.Pool(workers, initializer=_init, initargs=(src,)) as pool:
        for i, (y, row) in enumerate(pool.imap(_read_row, rows, chunksize=1)):
            for j, tile in enumerate(row):
                if tile is None:
                    # writeBaseImagePartToLocation needs a numpy uint8 buffer: a Python list is accepted
                    # but silently writes an empty tile
                    w.writeBaseImagePartToLocation(white, j * TILE, y)
                    n_blank += 1
                else:
                    w.writeBaseImagePartToLocation(tile.flatten().astype("uint8"), j * TILE, y)
                    n_read += 1
            if i % 50 == 0:
                print(f"  row {i + 1}/{len(rows)}, {time.time() - t0:.0f} s", flush=True)
    w.finishImage()
    return dict(width=width, height=height, downsample=ds, mpp=[mpp_x, mpp_y], tiles_read=n_read,
                tiles_background=n_blank, seconds=round(time.time() - t0))


def check(src, dst, level, n):
    """Compare n random tissue tiles of the TIFF with the source, through OpenSlide and through ASAP."""
    import multiresolutionimageinterface as mir
    import openslide

    s = openslide.OpenSlide(src)
    t = openslide.OpenSlide(dst)
    out = {"openslide_reads_tiff": True, "tiff_level0_size": list(t.dimensions),
           "size_equal": list(t.dimensions) == list(s.level_dimensions[level]),
           "tiff_levels": t.level_count,
           "tiff_mpp": [t.properties.get(openslide.PROPERTY_NAME_MPP_X), t.properties.get(openslide.PROPERTY_NAME_MPP_Y)]}
    r = mir.MultiResolutionImageReader().open(dst)
    out["asap_reads_tiff"] = r is not None
    if r is not None:
        out["asap_size"] = list(r.getDimensions())
        out["asap_spacing"] = list(r.getSpacing())
    ds = s.level_downsamples[level]
    bx = int(s.properties.get("openslide.bounds-x", 0))
    by = int(s.properties.get("openslide.bounds-y", 0))
    bw = int(s.properties.get("openslide.bounds-width", s.dimensions[0]))
    bh = int(s.properties.get("openslide.bounds-height", s.dimensions[1]))
    rng, diffs, asap_equal, k = random.Random(1), [], 0, 0
    while k < n:
        # sample on the level's pixel grid: an off-grid position would compare pixels shifted by a fraction
        # of a pixel and report a difference that is not in the image
        step = max(1, int(round(ds)))
        X = rng.randint(bx, bx + bw - int(TILE * ds)) // step * step
        Y = rng.randint(by, by + bh - int(TILE * ds)) // step * step
        a = np.asarray(s.read_region((X, Y), level, (TILE, TILE)))
        if a[..., 3].min() < 255 or a[..., :3].mean() > 235:  # skip edges and empty glass: compare tissue
            continue
        x, y = int(X / ds), int(Y / ds)
        b = np.asarray(t.read_region((x, y), 0, (TILE, TILE)))[..., :3].astype(int)
        diffs.append(float(np.abs(a[..., :3].astype(int) - b).mean()))
        if r is not None:
            c = np.asarray(r.getUCharPatch(x, y, TILE, TILE, 0)).reshape(TILE, TILE, 3).astype(int)
            asap_equal += int(np.abs(c - b).mean() < 1.0)
        k += 1
    out["tissue_tiles_compared"] = n
    out["mean_abs_diff_per_tile_max"] = round(max(diffs), 2) if diffs else None
    out["mean_abs_diff_median"] = round(float(np.median(diffs)), 2) if diffs else None
    out["asap_and_openslide_agree_on_tiles"] = f"{asap_equal}/{n}"
    return out


def main():
    ap = argparse.ArgumentParser(description="Convert one whole-slide image to a pyramidal TIFF (see the docstring).")
    ap.add_argument("src", help="input slide (.mrxs or any format OpenSlide reads)")
    ap.add_argument("dst", help="output .tif")
    ap.add_argument("--quality", type=int, default=90, help="JPEG quality of the TIFF tiles (default 90)")
    ap.add_argument("--workers", type=int, default=4, help="reader processes (default 4)")
    ap.add_argument("--level", type=int, default=0, help="source pyramid level to convert (default 0, full resolution)")
    ap.add_argument("--check", type=int, default=40, help="random tissue tiles to compare afterwards (default 40; 0 skips)")
    a = ap.parse_args()
    if os.path.exists(a.dst):
        sys.exit(f"{a.dst} exists; refusing to overwrite")
    report = {"conversion": convert(a.src, a.dst, a.quality, a.workers, a.level)}
    report["output_bytes"] = os.path.getsize(a.dst)
    if a.check:
        report["check"] = check(a.src, a.dst, a.level, a.check)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
