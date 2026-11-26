"""Lacuna false-positive diagnostic for the asymmetric inference band.

The asymmetric_band classifier (commit `d4263ae`, 2026-04-25) recovers
deep in-bone HoVer-Net detections that the locked 40 µm symmetric
band silently dropped. Author observation 2026-04-28: the recovered
set contains both real osteocytes (good) and empty lacunae mistakenly
classified as ``Osteocyte_pred`` (bad).

Mechanism (from the linear-model coefficients):

    predicted ∝ +2.27 · H_mean
              + 2.02 · E_std
              − 1.18 · bone_surface_dist_um
              − 0.99 · HE_ratio
              + …

A real osteocyte and an empty lacuna deep inside bone matrix have
the SAME ``bone_surface_dist_um`` (large), so that feature drives
both toward the osteocyte class. The intensity features should
distinguish them — real nuclei stain with hematoxylin (high
``H_mean``); empty lacunae do not. But if HoVer-Net's contour traces
the surrounding bone matrix rather than the (absent) nucleus, the
H signal is diluted by matrix pixels.

This script dumps the per-detection feature CSV that
``classify_and_write_asap_xml`` produces with the new
``feature_dump_csv`` kwarg, then plots the H_mean distribution
stratified by predicted class and surface-distance regime.

Point ``--wsi-root``, ``--json-root``, ``--mask-root`` and
``--gt-xml-root`` at your copies of the dataset folders.

CLI flags: ``--slide-id``, ``--viewport``, ``--wsi-root``,
``--json-root``, ``--mask-root``, ``--gt-xml-root``,
``--classifier-pkl``, ``--out-csv`` — point at your own slide and
data layout. All default to the internal BONE_0163 layout in
``test/`` so the in-tree workflow keeps working. The
``--viewport`` flag is informational metadata for downstream
``analyze_lacuna_features.py`` (which does the viewport filtering);
``classify_and_write_asap_xml`` itself dumps every detection in the
slide.

**Detector provenance (important).** Every number this script
produces must come from the documented public container
(``osteovision-celldetect:v1.2``), whose JSON is nuc-keyed and
carries contour polygons:
``{"mag": ..., "nuc": {id: {"centroid": [x, y], "contour": [...]}}}``.
The unpublished group-internal detector writes a *flat* JSON
(``{id: {"x": ..., "y": ...}}``) with no contours, a different
detection count, and ``inst_size`` in place of the contour
shoelace area — a reader cannot regenerate it, and the two
disagree materially (33 252 vs 34 977 detections on
BONE_0163; median area 205 px² vs ``inst_size`` 229). The
default resolution below therefore prefers the
``<slide-id>_original_format.json`` sibling when it exists, and a
format guard aborts if the resolved file turns out to be flat.
Pass ``--allow-flat-format`` only for a deliberate
internal-vs-public comparison, never to produce a reported
number. The identical trap was patched in
``scripts/diagnose_panel_f_dropouts.py``.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pipeline").is_dir())
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _showcase_utils as su  # noqa: E402

DEFAULT_SLIDE_ID = "BONE_0163"
DEFAULT_VIEWPORT = (75347, 113151, 77207, 115351)  # Panel F dense-bone viewport
DEFAULT_WSI_ROOT = REPO_ROOT / "test"
DEFAULT_JSON_ROOT = REPO_ROOT / "test"
DEFAULT_MASK_ROOT = REPO_ROOT / "test"
DEFAULT_GT_XML_ROOT = REPO_ROOT / "test"
DEFAULT_CLASSIFIER_PKL = (REPO_ROOT / "output" / "step6"
                          / "training_intensity" / "classifier_model.pkl")
DEFAULT_OUT_CSV = (REPO_ROOT / "output" / "diagnostics"
                   / "lacuna_features_example"
                   / "per_detection_features.csv")


def _resolve_json_path(json_root: Path, slide_id: str) -> Path:
    """Resolve the HoVer-Net JSON for ``slide_id`` under ``json_root``.

    Prefers the ``<slide-id>_original_format.json`` sibling — the
    documented public container's nuc-keyed output, with contour
    polygons — over the bare ``<slide-id>.json``, which in the in-tree
    ``test/`` layout is the unpublished internal detector's flat
    format. On the production cluster layout only ``<slide-id>.json``
    exists and it is already the documented format, so the fallback is
    correct there; the ``_check_json_format`` guard confirms which one
    was actually loaded either way.

    Parameters
    ----------
    json_root : Path
        Directory containing per-slide HoVer-Net JSON subdirectories.
    slide_id : str
        Slide identifier, e.g. ``"BONE_0163"``.

    Returns
    -------
    Path
        The preferred ``_original_format.json`` if it exists on disk,
        otherwise the bare ``<slide-id>.json`` (which may not exist —
        the caller surfaces that).
    """
    slide_dir = json_root / slide_id
    preferred = slide_dir / f"{slide_id}_original_format.json"
    if preferred.exists():
        return preferred
    return slide_dir / f"{slide_id}.json"


def _check_json_format(json_path: Path, allow_flat: bool) -> str:
    """Abort unless ``json_path`` is the documented nuc-keyed format.

    The documented public container writes ``{"nuc": {...}}``; the
    unpublished internal detector writes a flat ``{id: {"x", "y"}}``
    with no contour polygons. Silently accepting the latter is what
    contaminated the original lacuna-feature diagnostic, so make the
    distinction loud rather than implicit.

    Parameters
    ----------
    json_path : Path
        Resolved HoVer-Net JSON path.
    allow_flat : bool
        When True, downgrade the flat-format abort to a warning.

    Returns
    -------
    str
        ``"original"`` (nuc-keyed, documented) or ``"flat"``.

    Raises
    ------
    SystemExit
        If the file is flat format and ``allow_flat`` is False.
    """
    import json as _json

    with json_path.open("r", encoding="utf-8") as fh:
        data = _json.load(fh)
    fmt = "original" if isinstance(data, dict) and data.get("nuc") else "flat"
    n_records = len(data["nuc"]) if fmt == "original" else len(data)
    size_mb = json_path.stat().st_size / 1e6

    print(f"JSON format : {fmt}  ({n_records:,} records, {size_mb:.1f} MB)")
    if fmt == "flat" and not allow_flat:
        raise SystemExit(
            f"\nERROR: {json_path} is the unpublished group-internal FLAT "
            f"HoVer-Net format.\n"
            f"It carries no contour polygons and reports a different "
            f"detection count than the\n"
            f"documented public container, so it must not produce a "
            f"reported number. Point\n"
            f"--json at the documented "
            f"'<slide-id>_original_format.json' output, or pass\n"
            f"--allow-flat-format if you deliberately want the internal "
            f"comparison."
        )
    if fmt == "flat":
        print("WARNING: proceeding with the FLAT internal format "
              "(--allow-flat-format). Numbers from this run are NOT "
              "publishable.")
    return fmt


def main() -> int:
    # The help text contains non-cp1252 characters (e.g. U+221D, U+2212);
    # force UTF-8 so ``--help`` does not raise UnicodeEncodeError on a
    # Windows console. No effect on UTF-8 systems.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--slide-id", type=str, default=DEFAULT_SLIDE_ID,
                    help="Slide identifier; used to construct default "
                         "WSI / JSON / mask / GT-XML paths under each "
                         "respective root.")
    ap.add_argument("--viewport", type=int, nargs=4,
                    metavar=("X_MIN", "Y_MIN", "X_MAX", "Y_MAX"),
                    default=list(DEFAULT_VIEWPORT),
                    help="Viewport bounding box (WSI level-0 pixels) for "
                         "downstream viewport-stratified analysis. "
                         "Recorded as metadata; the per-detection dump "
                         "covers the entire slide.")
    ap.add_argument("--wsi-root", type=Path, default=DEFAULT_WSI_ROOT,
                    help="Directory containing WSI files; default expects "
                         "``<wsi-root>/<slide-id>/<slide-id>.mrxs``.")
    ap.add_argument("--json-root", type=Path, default=DEFAULT_JSON_ROOT,
                    help="Directory containing HoVer-Net JSONs. Resolution "
                         "prefers ``<json-root>/<slide-id>/<slide-id>"
                         "_original_format.json`` (the documented public "
                         "container's nuc-keyed output) and falls back to "
                         "``<json-root>/<slide-id>/<slide-id>.json``.")
    ap.add_argument("--mask-root", type=Path, default=DEFAULT_MASK_ROOT,
                    help="Directory containing tissue/bone masks; default "
                         "expects ``<mask-root>/<slide-id>/<slide-id>"
                         "_bone.tif``.")
    ap.add_argument("--gt-xml-root", type=Path, default=DEFAULT_GT_XML_ROOT,
                    help="Directory containing GT ASAP XML annotations; "
                         "default expects ``<gt-xml-root>/<slide-id>/"
                         "<slide-id>.xml``. Pass an empty path or omit "
                         "the file on disk to skip GT matching.")
    ap.add_argument("--classifier-pkl", type=Path,
                    default=DEFAULT_CLASSIFIER_PKL,
                    help="Trained step 6 classifier .pkl file.")
    ap.add_argument("--out-csv", type=Path, default=DEFAULT_OUT_CSV,
                    help="Output per-detection feature CSV; the ASAP XML "
                         "is written next to this file.")
    # Backward-compatible direct-path overrides (kept so existing
    # callers / wrapper scripts that pass --wsi / --json / --mask /
    # --classifier / --out-dir don't break).
    ap.add_argument("--wsi", type=Path, default=None,
                    help="Override the WSI path resolved from "
                         "``--wsi-root`` + ``--slide-id``.")
    ap.add_argument("--json", dest="json_path", type=Path, default=None,
                    help="Override the HoVer-Net JSON path resolved from "
                         "``--json-root`` + ``--slide-id``.")
    ap.add_argument("--mask", type=Path, default=None,
                    help="Override the bone mask path resolved from "
                         "``--mask-root`` + ``--slide-id``.")
    ap.add_argument("--gt-xml", type=Path, default=None,
                    help="Direct path to the GT ASAP XML annotation "
                         "file. Overrides ``--gt-xml-root`` + "
                         "``--slide-id`` resolution.")
    ap.add_argument("--classifier", type=Path, default=None,
                    help="Alias for ``--classifier-pkl``.")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="Override the output directory (parent of "
                         "``--out-csv``).")
    ap.add_argument("--asymmetric-band", action="store_true", default=True)
    ap.add_argument("--symmetric-band",
                    dest="asymmetric_band", action="store_false")
    ap.add_argument("--min-h-mean", type=float, default=None,
                    help="Absolute H_mean threshold for the lacuna "
                         "post-filter (drop Osteocyte_pred below this).")
    ap.add_argument("--min-h-mean-percentile", type=float, default=None,
                    help="Slide-relative H_mean percentile threshold "
                         "(drop bottom N%% of Osteocyte_pred).")
    ap.add_argument("--lacuna-inst-size-max", type=float, default=None,
                    help="Restrict the H_mean drop to detections "
                         "with HoVer-Net inst_size <= this.")
    ap.add_argument("--layered-osteocyte-groups", action="store_true",
                    help="Split Osteocyte_pred into _confident vs "
                         "_uncertain ASAP groups by H_mean.")
    ap.add_argument("--allow-flat-format", action="store_true",
                    help="Permit the unpublished group-internal FLAT "
                         "HoVer-Net JSON as input. Off by default: the "
                         "flat format has no contour polygons, reports a "
                         "different detection count, and cannot be "
                         "regenerated by a reader, so it must never "
                         "produce a reported number. Use only for a "
                         "deliberate internal-vs-public comparison.")
    args = ap.parse_args()

    # Resolve the four per-slide paths from roots + slide-id, allowing
    # explicit overrides for callers that prefer to pass full paths.
    wsi_path = args.wsi or (args.wsi_root / args.slide_id
                            / f"{args.slide_id}.mrxs")
    json_path = args.json_path or _resolve_json_path(args.json_root,
                                                     args.slide_id)
    mask_path = args.mask or (args.mask_root / args.slide_id
                              / f"{args.slide_id}_bone.tif")
    gt_xml_path = args.gt_xml or (args.gt_xml_root / args.slide_id
                                  / f"{args.slide_id}.xml")
    classifier_path = args.classifier or args.classifier_pkl

    # Output layout: --out-dir overrides --out-csv's parent if given.
    if args.out_dir is not None:
        out_dir = args.out_dir
        csv_path = out_dir / "per_detection_features.csv"
    else:
        csv_path = args.out_csv
        out_dir = csv_path.parent

    out_dir.mkdir(parents=True, exist_ok=True)
    xml_path = out_dir / f"{args.slide_id}_classification.xml"

    print(f"Slide       : {args.slide_id}")
    print(f"Viewport    : {tuple(args.viewport)}")
    print(f"WSI         : {wsi_path}")
    print(f"HoVer-Net   : {json_path}")
    print(f"Bone mask   : {mask_path}")
    print(f"GT XML      : {gt_xml_path}"
          f"{' (not found, GT matching skipped)' if not gt_xml_path.exists() else ''}")
    print(f"Classifier  : {classifier_path}")
    print(f"asymmetric  : {args.asymmetric_band}")
    print(f"XML out     : {xml_path}")
    print(f"Features CSV: {csv_path}")
    _check_json_format(json_path, args.allow_flat_format)
    print()

    su.classify_and_write_asap_xml(
        json_path=json_path,
        bone_mask_path=mask_path,
        wsi_path=wsi_path,
        classifier_path=classifier_path,
        output_path=xml_path,
        asymmetric_band=args.asymmetric_band,
        feature_dump_csv=csv_path,
        min_h_mean=args.min_h_mean,
        min_h_mean_percentile=args.min_h_mean_percentile,
        lacuna_inst_size_max=args.lacuna_inst_size_max,
        layered_osteocyte_groups=args.layered_osteocyte_groups,
    )

    # Quick console summary so the user can confirm the dump landed.
    import pandas as pd
    df = pd.read_csv(csv_path)
    print(f"\nDump summary: {len(df):,} rows, {len(df.columns)} columns")
    if "predicted_label" in df.columns:
        print("Predicted class breakdown:")
        print(df["predicted_label"].fillna("<outside_band>").value_counts())
    if "H_mean" in df.columns and "predicted_label" in df.columns:
        print("\nH_mean by predicted class (mean ± std):")
        for label, sub in df.groupby(
                df["predicted_label"].fillna("<outside_band>")):
            h = sub["H_mean"].dropna()
            if len(h):
                print(f"  {label:25s}  n={len(h):6d}  "
                      f"H_mean = {h.mean():.4f} ± {h.std():.4f}  "
                      f"(median {h.median():.4f}, p5 {h.quantile(0.05):.4f}, "
                      f"p95 {h.quantile(0.95):.4f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
