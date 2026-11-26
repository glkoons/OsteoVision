"""Rasterise an ASAP XML ROI annotation to a pyramidal TIFF mask.

This is the step 1 command-line entrypoint. Given one whole-slide
image (WSI) and its matching ASAP XML annotation, it writes a
pyramidal TIFF whose foreground (label 1) marks the ROI rectangle
drawn by the histologist. The output is what steps 2-6 expect as
their `_roi_mask.tif` input.

The actual work is done by
:func:`pipeline.step1_roi.step1_utils.generate_roi_mask`. This script
is a thin ``argparse`` layer over that function: it validates paths,
parses CLI flags, and surfaces errors as a non-zero exit code. New
call sites (notebooks, tests) should import ``generate_roi_mask``
directly rather than shelling out to this script.

The heavy lifting ultimately flows through
``wholeslidedata.write_mask``, which uses ASAP internally so the
output is guaranteed ASAP-readable. Note: ROI masks written by the
``tifffile`` library cannot be re-opened by ASAP — do NOT substitute
a generic tifffile writer.

Requires the ``osteovision-analysis`` Docker image (or equivalent
environment with ``wholeslidedata`` + ASAP installed). Designed to be
symmetric with step 2's ``applynetwork_multiproc.py`` and step 3's
``run_infer.py``: one command, explicit paths, no config file.

Usage
-----
    python tools/make_roi_mask.py \
        --slide /data/images/BONE_0247/BONE_0247.mrxs \
        --annotation /data/annotations/BONE_0247.xml \
        --output /data/output/step1/BONE_0247_roi_mask.tif

For MRXS slides the sidecar directory (`.../BONE_0247/` next to
the `.mrxs` file) must also exist; OpenSlide reads pixel data from it.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Put this script's folder on sys.path so ``_shapely2_shim`` imports, and put
# ``pipeline/step1_roi/`` on sys.path so ``step1_utils`` imports. The
# shim monkey-patches shapely 2.x and must run before any wholeslidedata
# import; step1_utils also imports the shim lazily inside
# ``generate_roi_mask``, so either order works, but we import it
# eagerly here so the error surfaces early if the shim module is
# missing entirely.
_THIS_DIR = Path(__file__).resolve().parent            # .../scripts
_REPO_ROOT = _THIS_DIR.parent                          # repo root, or /app
sys.path.insert(0, str(_THIS_DIR))
# A clone keeps the steps under pipeline/; the analysis container keeps
# them directly under /app (/app/scripts next to /app/step1_roi).
for _step1 in (_REPO_ROOT / "pipeline" / "step1_roi", _REPO_ROOT / "step1_roi"):
    if _step1.is_dir():
        sys.path.insert(0, str(_step1))
        break

import _shapely2_shim  # noqa: F401,E402

import step1_utils  # noqa: E402


def parse_args(argv: list[str]) -> argparse.Namespace:
    """Parse CLI arguments. Returns an argparse Namespace."""
    parser = argparse.ArgumentParser(
        description=(
            "Rasterise an ASAP ROI annotation into a pyramidal TIFF "
            "mask aligned with the whole-slide image."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Example:\n"
            "  python tools/make_roi_mask.py \\\n"
            "      --slide /data/images/BONE_0247/BONE_0247.mrxs \\\n"
            "      --annotation /data/annotations/BONE_0247.xml \\\n"
            "      --output /data/output/step1/BONE_0247_roi_mask.tif\n"
        ),
    )
    parser.add_argument(
        "--slide",
        type=Path,
        required=True,
        help="Path to the WSI file (.mrxs / .ndpi / .svs / .tif).",
    )
    parser.add_argument(
        "--annotation",
        type=Path,
        required=True,
        help="Path to the ASAP XML annotation file containing the ROI.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help=(
            "Path to write the output pyramidal TIFF mask. Parent "
            "directories are created if missing."
        ),
    )
    parser.add_argument(
        "--spacing",
        default="auto",
        help=(
            "Output mask spacing in micrometres per pixel. 'auto' "
            "(default) picks the closest entry from the standard "
            f"ladder {step1_utils.STANDARD_SPACINGS_UM} to the WSI's "
            "native level-0 spacing. Pass a number (e.g. 0.5) to "
            "override."
        ),
    )
    parser.add_argument(
        "--roi-group",
        default="ROI",
        help=(
            "ASAP annotation PartOfGroup name to rasterise "
            "(case-insensitive). Default: 'ROI'."
        ),
    )
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    """Entry point. Returns a process exit code.

    Path / sidecar validation and the rest of the work all live inside
    :func:`step1_utils.generate_roi_mask`; this shell only translates
    its exceptions into an exit-code-and-stderr-message CLI contract.
    """
    ns = parse_args(argv)
    # Surface step1_utils' progress line (kept/spacing/size) on stderr.
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        stream=sys.stderr,
    )
    try:
        output_path = step1_utils.generate_roi_mask(
            slide=ns.slide,
            annotation=ns.annotation,
            output=ns.output,
            spacing=ns.spacing,
            roi_group=ns.roi_group,
        )
        # Keep the historical one-line confirmation line so existing
        # smoke-test regexes (look for ``[step1] done``) keep matching.
        size_mb = output_path.stat().st_size / (1024 * 1024)
        print(
            f"[step1] done. {output_path.name}  "
            f"{size_mb:.1f} MB"
        )
    except Exception as exc:
        print(f"[step1] ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
