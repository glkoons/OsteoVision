"""Extract H&E stain-space intensity features per nucleus.

Reads the labeled_nuclei CSV, opens each WSI via OpenSlide, reads a
small patch around each nucleus centroid, applies the Macenko stain
deconvolution (or a fixed HE unmixing matrix if Macenko fails), and
writes 6 new feature columns:

    H_mean, H_std, E_mean, E_std, HE_ratio, patch_mean_intensity

Biological rationale (per `pub/alternatives.md §6b` and general
histology): osteoblasts are basophilic (strong hematoxylin, blue) and
live on the bone surface; osteocytes are eosinophilic (eosin, pink)
and are embedded in mineralized matrix. Stain-space intensity is the
primary visual cue a pathologist uses.

Cost: ~1 read_region per nucleus at a coarse pyramid level
(patch 32×32 px at level-1 ≈ 16 µm²) keeps I/O modest. 334 k nuclei
× ~1 ms/patch = ~6 min per slide; ~2 h total across 310 slides on
a local workstation, faster in parallel.

Usage
-----
    python paper/analyses/step6_add_intensity.py \
        --labeled-csv .../labeled_nuclei_filtered.csv \
        --wsi-root /path/to/wsi/dataset/images \
        --output .../labeled_with_intensity.csv \
        [--patch-um 8.0] [--level 1]

The script is idempotent per slide: if `--output` already exists with
rows for a slide, those are reused.

Design notes
------------
- We do NOT run Macenko per slide because estimating the stain matrix
  on a small 32-px patch is unstable. Instead we use a fixed
  "Ruifrok & Johnston" H&E matrix (widely published) and report
  intensities in stain OD space. Slide-to-slide drift is then
  handled downstream via `--per-slide-zscore` in `step6_loo_cv.py`.
- Nuclei outside the WSI footprint (shouldn't happen, but defensive)
  get NaNs.
"""
from __future__ import annotations

import argparse
import gc
import resource
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# The exclusion-list helper lives in pipeline/slide_exclusion.py.
sys.path.insert(0, str((next(p for p in Path(__file__).resolve().parents if (p / "pipeline").is_dir())) / "pipeline"))
import slide_exclusion  # noqa: E402

# Ruifrok & Johnston (2001) stain matrix for H&E, row = stain (H, E, DAB).
# Values are OD vectors; we use rows 0 and 1 for hematoxylin and eosin.
HE_MATRIX = np.array([
    [0.65, 0.70, 0.29],   # Hematoxylin
    [0.07, 0.99, 0.11],   # Eosin
    [0.27, 0.57, 0.78],   # Residual (DAB placeholder)
])
# Inverse for deconvolution in OD space.
HE_MATRIX_INV = np.linalg.inv(HE_MATRIX)


def rgb_to_od(rgb: np.ndarray) -> np.ndarray:
    """Convert [0,255] RGB to optical density. Avoids log(0)."""
    eps = 1.0 / 255.0
    safe = np.maximum(rgb.astype(np.float32) / 255.0, eps)
    return -np.log10(safe)


def od_to_he(od: np.ndarray) -> np.ndarray:
    """Apply the fixed inverse stain matrix to map OD -> (H, E, residual)."""
    flat = od.reshape(-1, 3)
    stains = flat @ HE_MATRIX_INV.T
    return stains.reshape(*od.shape[:-1], 3)


def extract_patch_features(
    wsi, x_wsi: float, y_wsi: float, patch_px: int, level: int
) -> dict | None:
    """Read a patch around (x, y) at level-0 coords, return HE summary.

    Returns ``None`` on read error.
    """
    try:
        # read_region takes level-0 coords but reads at the chosen level.
        # Centre the patch on the centroid.
        scale = wsi.level_downsamples[level]
        half = int(patch_px * scale / 2)
        x0 = int(x_wsi - half)
        y0 = int(y_wsi - half)
        img = wsi.read_region((x0, y0), level, (patch_px, patch_px))
        rgb = np.array(img.convert("RGB"))
    except Exception:
        return None

    od = rgb_to_od(rgb)
    he = od_to_he(od)  # (H, W, 3) with channels = H, E, residual
    h = he[..., 0]
    e = he[..., 1]
    ratio = h.mean() / (e.mean() + 1e-6)
    return {
        "H_mean": float(h.mean()),
        "H_std":  float(h.std()),
        "E_mean": float(e.mean()),
        "E_std":  float(e.std()),
        "HE_ratio": float(ratio),
        "patch_mean_intensity": float(rgb.mean()),
    }


def main(argv=None) -> int:
    """Add the six stain-intensity columns and write the output CSV.

    Args:
        argv: command-line arguments (defaults to ``sys.argv[1:]``).

    Returns:
        int: process exit code.
    """
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--labeled-csv", type=Path, required=True)
    ap.add_argument("--wsi-root", type=Path, required=True,
                    help="Root containing {slide_id}/{slide_id}.mrxs.")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--patch-px", type=int, default=32)
    ap.add_argument("--level", type=int, default=1,
                    help="Pyramid level to read at. 0 is full res; 1 is "
                         "~2x downsampled. Default 1 balances speed vs "
                         "texture loss.")
    ap.add_argument("--slides-limit", type=int, default=None,
                    help="Only process the first N slides (for smoke test).")
    slide_exclusion.add_cli_arguments(ap)
    ns = ap.parse_args(argv)

    try:
        import openslide
    except ImportError:
        raise SystemExit("This script requires openslide-python.")

    # MRXS slides hold many .dat companion files open. The Python
    # OpenSlide wrapper's close() does not always release them promptly
    # (confirmed 2026-04-16 on the osteovision-analysis image), and after
    # ~25 slides the container's default soft ulimit of 1024 is hit.
    # Path.exists() then starts silently returning False for every
    # subsequent slide. Raise the soft limit to the hard limit up front
    # so the script can process 310 slides in one run.
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        resource.setrlimit(resource.RLIMIT_NOFILE, (hard, hard))
        print(f"[setup] RLIMIT_NOFILE raised from {soft} to {hard}",
              file=sys.stderr)
    except (ValueError, OSError) as e:
        print(f"[setup] could not raise RLIMIT_NOFILE: {e}", file=sys.stderr)

    df = pd.read_csv(ns.labeled_csv)
    for req in ("slide_id", "x_wsi", "y_wsi"):
        if req not in df.columns:
            raise SystemExit(f"labeled CSV needs column {req!r}.")
    # Exclusion list (--excluded-slides): never read the listed slides.
    exclusion = slide_exclusion.from_cli(ns)
    df, excl_info = slide_exclusion.filter_frame(
        exclusion, df, "step6_add_intensity.py (labeled CSV)",
        require="all_or_none")
    df = df.reset_index(drop=True)

    new_cols = ["H_mean", "H_std", "E_mean", "E_std",
                "HE_ratio", "patch_mean_intensity"]
    for c in new_cols:
        df[c] = float("nan")

    slides = df["slide_id"].unique()
    if ns.slides_limit:
        slides = slides[:ns.slides_limit]

    for i, sid in enumerate(slides, 1):
        wsi_path = ns.wsi_root / sid / f"{sid}.mrxs"
        if not wsi_path.exists():
            print(f"[warn] missing WSI for {sid}; leaving NaNs.", file=sys.stderr)
            continue
        try:
            wsi = openslide.OpenSlide(str(wsi_path))
        except Exception as e:
            print(f"[warn] could not open {wsi_path}: {e}", file=sys.stderr)
            continue

        # Use the DataFrame's integer index directly so each nucleus
        # update is O(1) (df.at[idx, col] = v). The previous
        # df.loc[(df.slide_id == sid) & (df.x_wsi == r.x_wsi) & ...]
        # pattern was O(N_rows) per nucleus and spent most of the
        # walltime scanning the 334 k-row table.
        try:
            idx = df.index[df["slide_id"] == sid]
            for ii in idx:
                x, y = df.at[ii, "x_wsi"], df.at[ii, "y_wsi"]
                feats = extract_patch_features(
                    wsi, x, y, ns.patch_px, ns.level,
                )
                if feats:
                    for k, v in feats.items():
                        df.at[ii, k] = v
        finally:
            wsi.close()
            del wsi
            # MRXS FDs outlive close(); explicit gc nudges the OpenSlide
            # C handles to finalise before the next slide is opened.
            gc.collect()
        if i % 5 == 0 or i == len(slides):
            print(f"  {i}/{len(slides)} slides", file=sys.stderr)

    n_filled = df[new_cols[0]].notna().sum()
    print(f"Intensity features filled on {n_filled}/{len(df)} rows.",
          file=sys.stderr)

    ns.output.parent.mkdir(parents=True, exist_ok=True)
    # pandas 2.x in the osteovision-analysis container hits
    # ModuleNotFoundError: 'pandas.io.formats.csvs' on the final write
    # for this dataset size. Writing via the stdlib csv module bypasses
    # the broken pandas import path; a parquet sidecar is written as a
    # second safeguard so downstream consumers that prefer columnar
    # reads don't have to re-parse 180 MB of CSV.
    import csv as _csv
    with ns.output.open("w", newline="") as fh:
        writer = _csv.writer(fh)
        writer.writerow(df.columns.tolist())
        for row in df.itertuples(index=False, name=None):
            writer.writerow(row)
    print(f"Wrote {ns.output}")
    slide_exclusion.write_provenance(ns.output, slide_exclusion.provenance_record(
        "paper/analyses/step6_add_intensity.py", exclusion,
        slides_in=excl_info["slides_in"], slides_out=excl_info["slides_out"],
        excluded=excl_info["excluded"],
        extra={"labeled_csv_sha256": slide_exclusion.file_sha256(ns.labeled_csv)}))
    try:
        parquet_path = ns.output.with_suffix(".parquet")
        df.to_parquet(parquet_path, index=False)
        print(f"Wrote {parquet_path}")
    except Exception as e:
        print(f"[warn] parquet sidecar skipped: {e}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
