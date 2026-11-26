"""showcase_utils.py — OsteoVision Pipeline Showcase Figure helpers.

This module supports the companion notebook ``showcase_figure.ipynb``.
Given a single slide's inputs (whole-slide image, multi-class tissue
mask, HoVer-Net detection JSON, and optionally a trained 9-feature
classifier pickle), it produces the ancillary files needed to
recreate the publication showcase figure inside ASAP:

1.  A **bone-only multi-resolution TIFF** — the tissue mask with only
    the bone label (default ``2``) preserved, everything else zeroed.

    Two modes are supported:

    * ``binary`` (default, no Python bindings required) — uses ASAP's
      ``WSIThreshold`` CLI to produce a 0/1 pyramidal TIFF. ASAP's
      default Label LUT maps ``0`` to white, so the user must remove
      the ``0.00`` row from the LUT editor to render zero-pixels
      transparent.
    * ``label_preserving`` — uses ASAP's Python bindings
      (``multiresolutionimageinterface``) to write a 0/``bone_label``
      TIFF tile-by-tile. ASAP's default Label LUT maps ``0`` to
      transparent and the bone label to a discrete colour, so no LUT
      editing is required. Matches the first panel style of the
      publication figure exactly.

    Both modes avoid the three documented write-path traps (``tifffile``
    is ASAP-unreadable; the wholeslidedata polygon round-trip loses
    ~73% of pixels; ``writeBaseImagePartToLocation`` with
    ``list(tobytes())`` silently writes empty tiles). The
    ``label_preserving`` path was validated 2026-04-24 on
    BONE_0163: output is ASAP-readable at ``136 064 × 147 072``
    level-0, ``{0, bone_label}`` as the only pixel values, and
    ``100.0000%`` label-2 pixel retention against the source mask.

2.  A **HoVer-Net detections ASAP XML** — every HoVer-Net nucleus
    centroid emitted as an ``<Annotation Type="Dot">`` in a single
    flat group (``HoVerNet_detections``). Loaded in ASAP as an
    Annotation XML so the "HoVer-Net" panel shows the predicted
    nuclei on top of the H&E, matching the style of the
    ground-truth dots.

3.  A **per-nucleus classification ASAP XML** — run the shipped
    9-feature logistic classifier (bone surface distance + three
    morphology features from HoVer-Net contours + five H&E stain-
    intensity summaries from WSI patches) on every detection, then
    emit one XML file with three groups:
    ``Osteoblast_pred`` (teal), ``Osteocyte_pred`` (orange),
    ``Unclassified_outside_band`` (grey — nuclei beyond the locked
    40 µm surface band). The "classification" panel of the showcase
    figure shows these dots on top of the H&E.

Coordinate system
-----------------
Every XML coordinate is WSI level-0 pixels, matching the convention
already used by the ASAP ground-truth annotations that ship with the
public dataset. No mpp scaling is applied inside the XML.

Design notes
------------
* ``WSIThreshold`` is shipped with every ASAP install
  (``C:\\Program Files\\ASAP 2.2\\bin\\WSIThreshold.exe`` on Windows,
  ``/opt/ASAP/bin/WSIThreshold`` inside the published
  ``osteovision-analysis`` Docker image). Autodetection is attempted;
  override with ``wsithreshold_exe`` in the config if necessary.

* The 9-feature classifier path imports the pipeline's classifier
  utility module (``pipeline/step5_classification/step5_utils.py``,
  named ``pipeline/step6_training/step6_utils.py`` before the
  commit-``5018aac`` reorder). ``_add_pipeline_to_syspath`` locates
  whichever layout is present and primes ``sys.path``, so no package
  install is required.

* The rule-of-thumb surface-distance algorithm mirrors
  ``step6_utils.get_surface_distances_for_nuclei`` but omits the
  ROI-mask intersection — external users running this notebook on
  their own data will generally not have the ASAP-XML ROI
  rectangles that the research cohort ships with. Surface distance
  is unsigned: 0 on the bone surface, positive both inside and
  outside the bone.
"""
from __future__ import annotations

import json
import logging
import math
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import tifffile
import yaml
from scipy.ndimage import binary_erosion, distance_transform_edt

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Palette — matches paper/figures/_common.py CELL_STYLE
# ---------------------------------------------------------------------------
# Migrated 2026-08-11. These constants previously bound teal to
# osteoblast and orange to osteocyte, the inverse of the canonical
# mapping. That inversion mattered more here than anywhere else in the
# repository, because these values are written into exported ASAP
# annotation XML by ``write_asap_dot_xml``, so it escaped into artifacts
# rather than staying inside a figure. The assignment is now pinned by
# ``paper/figures/test_marker_assignment.py``.
ASAP_COLOR_HOVERNET     = "#00AFDC"   # brand teal, detections (no cell type)
ASAP_COLOR_OSTEOBLAST   = "#08306B"   # navy, predicted osteoblast
ASAP_COLOR_OSTEOCYTE    = "#FFD92F"   # yellow, predicted osteocyte
ASAP_COLOR_UNCLASSIFIED = "#999999"   # neutral grey, outside surface band

DEFAULT_BONE_LABEL       = 2
DEFAULT_SURFACE_BAND_UM  = 40.0
DEFAULT_TARGET_MPP_UM    = 4.0
DEFAULT_INTENSITY_PATCH_PX = 32
DEFAULT_INTENSITY_LEVEL    = 1


def safe_mkdir(p: Path) -> None:
    """`mkdir(parents=True, exist_ok=True)` resilient to cluster NFS races.

    Job 812480 (2026-04-28) failed at
    ``RENDER_DIR.mkdir(parents=True, exist_ok=True)`` with a bare
    ``FileExistsError`` because the destination had been ``rm -rf``-ed
    seconds earlier on the SLURM submit host. The compute node's NFS
    attribute cache was still stale, so the path "exists" but
    ``is_dir()`` returned False inside pathlib's exception handler,
    causing pathlib to re-raise.

    Job 812493 (2026-04-28, second attempt) then failed inside the
    first version of this helper for the SAME reason: the
    ``p.is_dir()`` check also reads from the stale attribute cache, so
    even though the path was a directory on the server it reported
    False locally and the helper re-raised. ``os.listdir`` forces a
    server roundtrip (READDIR is not satisfied from the attribute
    cache), which both validates the directory exists AND refreshes
    the cache for subsequent operations on the path.
    """
    import os
    try:
        p.mkdir(parents=True, exist_ok=True)
    except FileExistsError:
        # Bypass NFS attribute cache by forcing a server-side READDIR.
        # If the path is genuinely a directory, listdir succeeds;
        # if it's a regular file or symlink to one, listdir raises
        # NotADirectoryError; if the path actually doesn't exist on
        # the server (i.e. the cache lied the OTHER way), it raises
        # FileNotFoundError. In both error cases we re-raise so the
        # caller notices the real problem.
        try:
            os.listdir(str(p))
        except (NotADirectoryError, FileNotFoundError):
            raise


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------
def load_config(config_path: str | Path) -> Dict[str, Any]:
    """Load showcase_config.yaml and apply defaults.

    Parameters
    ----------
    config_path : str or pathlib.Path
        Path to the user-filled config file (a copy of
        ``showcase_config_template.yaml``).

    Returns
    -------
    dict
        Configuration dictionary with all optional keys filled in
        with sensible defaults.
    """
    p = Path(config_path)
    if not p.exists():
        raise FileNotFoundError(f"Config file not found: {p}")
    with p.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    required = ("wsi_path", "tissue_mask_path", "hovernet_json_path",
                "output_dir")
    missing = [k for k in required if not cfg.get(k)]
    if missing:
        raise KeyError(
            f"Required config keys missing from {p}: {missing}"
        )

    cfg.setdefault("bone_label", DEFAULT_BONE_LABEL)
    cfg.setdefault("surface_band_um", DEFAULT_SURFACE_BAND_UM)
    cfg.setdefault("target_mpp_um", DEFAULT_TARGET_MPP_UM)
    cfg.setdefault("mpp_um_per_px", None)  # autodetect from WSI
    cfg.setdefault("classifier_path", None)
    cfg.setdefault("wsithreshold_exe", None)
    cfg.setdefault("asap_bin_dir", None)
    cfg.setdefault("bone_mask_mode", "label_preserving")
    cfg.setdefault("intensity_patch_px", DEFAULT_INTENSITY_PATCH_PX)
    cfg.setdefault("intensity_level", DEFAULT_INTENSITY_LEVEL)
    cfg.setdefault("hovernet_group_name", "HoVerNet_detections")
    cfg.setdefault("predicted_osteoblast_group", "Osteoblast_pred")
    cfg.setdefault("predicted_osteocyte_group", "Osteocyte_pred")
    cfg.setdefault("unclassified_group", "Unclassified_outside_band")
    # ---- Panel E fidelity knobs (all optional) ----
    cfg.setdefault("include_unclassified_group", True)
    cfg.setdefault("min_hovernet_type_prob", None)
    cfg.setdefault("min_inst_size_px2", None)
    cfg.setdefault("only_gt_matched", False)
    cfg.setdefault("gt_annotation_path", None)
    cfg.setdefault("gt_match_radius_um", 10.0)
    cfg.setdefault("gt_osteoblast_group", "Osteoblasts")
    cfg.setdefault("gt_osteocyte_group", "Osteocytes")
    return cfg


# ---------------------------------------------------------------------------
# Bone-only TIFF via ASAP's WSIThreshold CLI
# ---------------------------------------------------------------------------
def find_wsithreshold(explicit: Optional[str] = None) -> Path:
    """Locate the ``WSIThreshold`` executable shipped with ASAP.

    Search order: the user-supplied path (if any), then ``$PATH`` (for
    the Docker image where ASAP is installed into ``/opt/ASAP/bin``),
    then the default Windows install location.
    """
    if explicit:
        p = Path(explicit)
        if p.exists():
            return p
        raise FileNotFoundError(
            f"Configured wsithreshold_exe does not exist: {p}"
        )

    which = shutil.which("WSIThreshold") or shutil.which("WSIThreshold.exe")
    if which:
        return Path(which)

    candidates = [
        Path(r"C:\Program Files\ASAP 2.2\bin\WSIThreshold.exe"),
        Path(r"C:\Program Files\ASAP 2.1\bin\WSIThreshold.exe"),
        Path("/opt/ASAP/bin/WSIThreshold"),
        Path("/usr/local/bin/WSIThreshold"),
    ]
    for c in candidates:
        try:
            if c.exists():
                return c
        except OSError:
            # Windows-style paths probed on Linux raise OSError(EINVAL).
            continue
    raise FileNotFoundError(
        "Could not locate WSIThreshold. Install ASAP "
        "(https://github.com/computationalpathologygroup/ASAP/releases) "
        "or set wsithreshold_exe in the config."
    )


def extract_bone_only_tiff(
    tissue_mask_path: str | Path,
    output_path: str | Path,
    bone_label: int = DEFAULT_BONE_LABEL,
    wsithreshold_exe: Optional[str] = None,
    overwrite: bool = False,
) -> Path:
    """Isolate a single label from a multi-class mask into a binary TIFF.

    Wraps ASAP's ``WSIThreshold`` CLI. The output TIFF is written by
    ASAP's own MultiResolutionImageWriter, so it is guaranteed
    ASAP-readable with the full pyramid preserved.

    Parameters
    ----------
    tissue_mask_path : str or Path
        Input multi-class mask TIFF (e.g. the ``_bone.tif`` produced
        by Step 2). The file must contain the target label as a
        discrete uint8 value.
    output_path : str or Path
        Where to write the bone-only TIFF.  The output contains value
        ``1`` everywhere the input contained ``bone_label`` and ``0``
        elsewhere.
    bone_label : int
        The label value to isolate. Default 2 (bone core) matches the
        NatureNet convention (label 2 = bone core; see
        ``pipeline/step2_bone/README.md``).
    wsithreshold_exe : str or None
        Absolute path to the ``WSIThreshold`` executable. If None,
        autodetected (see :func:`find_wsithreshold`).
    overwrite : bool
        If True, delete any existing output file first. Default False
        skips the ``WSIThreshold`` call when the output already exists.

    Returns
    -------
    pathlib.Path
        Path to the bone-only TIFF.
    """
    tissue_mask_path = Path(tissue_mask_path)
    output_path = Path(output_path)

    if not tissue_mask_path.exists():
        raise FileNotFoundError(f"Tissue mask not found: {tissue_mask_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.exists():
        if not overwrite:
            log.info(
                "Bone-only TIFF already exists, skipping: %s", output_path
            )
            return output_path
        output_path.unlink()

    exe = find_wsithreshold(wsithreshold_exe)
    # Inclusive bracket around the label value (floats on a uint8 mask).
    lt = float(bone_label) - 0.5
    ut = float(bone_label) + 0.5
    cmd = [
        str(exe),
        "-l", "0", "-c", "0",
        "-lt", f"{lt:.2f}", "-ut", f"{ut:.2f}",
        str(tissue_mask_path),
        str(output_path),
    ]
    log.info("Running WSIThreshold: %s", " ".join(cmd))
    result = subprocess.run(
        cmd, capture_output=True, text=True, check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"WSIThreshold failed (exit {result.returncode}).\n"
            f"STDOUT: {result.stdout}\nSTDERR: {result.stderr}"
        )
    if not output_path.exists():
        raise RuntimeError(
            f"WSIThreshold reported success but output not created: "
            f"{output_path}"
        )
    log.info("Bone-only TIFF -> %s (%.1f MB)",
             output_path, output_path.stat().st_size / 1e6)
    return output_path


# ---------------------------------------------------------------------------
# Bone label-preserving TIFF via ASAP's Python bindings
# ---------------------------------------------------------------------------
_ASAP_BIN_CANDIDATES: Sequence[str] = (
    r"C:\Program Files\ASAP 2.2\bin",
    r"C:\Program Files\ASAP 2.1\bin",
    "/opt/ASAP/bin",
)


def _import_asap_mir(explicit_bin_dir: Optional[str] = None):
    """Import ``multiresolutionimageinterface`` with ASAP's bin dir on sys.path.

    ASAP's SWIG Python bindings live alongside the C++ DLLs in the
    ``bin`` directory (``multiresolutionimageinterface.py`` +
    ``_multiresolutionimageinterface.pyd``), which is NOT on
    ``PYTHONPATH`` by default. This helper prepends a plausible
    ``bin`` directory so the bindings become importable.

    Parameters
    ----------
    explicit_bin_dir : str or None
        User-supplied ASAP bin directory; takes priority over the
        built-in candidates.

    Returns
    -------
    module
        The imported ``multiresolutionimageinterface`` module.

    Raises
    ------
    ImportError
        If the bindings cannot be located or imported. The error
        message lists every path that was tried and reminds the user
        of the (known) ``numpy<2`` requirement.
    """
    tried: List[str] = []
    if explicit_bin_dir:
        tried.append(explicit_bin_dir)
    tried.extend(_ASAP_BIN_CANDIDATES)

    last_err: Optional[Exception] = None
    for candidate in tried:
        p = Path(candidate)
        try:
            exists = p.exists()
        except OSError:
            # Windows-style paths probed on Linux raise OSError(EINVAL)
            # rather than returning False; treat as "not present".
            continue
        if not exists:
            continue
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
        try:
            import multiresolutionimageinterface as mir  # noqa: E402
        except Exception as exc:
            last_err = exc
            continue
        return mir

    raise ImportError(
        "Could not import multiresolutionimageinterface. Tried: "
        f"{tried}. "
        + (f"Last error: {last_err}. " if last_err else "")
        + "Install ASAP (https://github.com/computationalpathologygroup/"
        "ASAP/releases), set asap_bin_dir in the config, or run inside "
        "osteovision-analysis:v1.5.1 where the bindings are pre-wired. "
        "Note: ASAP's SWIG bindings require numpy<2 (pip install 'numpy<2')."
    )


def extract_bone_label_preserving_tiff(
    tissue_mask_path: str | Path,
    output_path: str | Path,
    bone_label: int = DEFAULT_BONE_LABEL,
    asap_bin_dir: Optional[str] = None,
    overwrite: bool = False,
    tile_size: int = 512,
) -> Path:
    """Write a pyramidal TIFF with ``bone_label`` preserved and 0 elsewhere.

    Reads the multi-class tissue mask tile-by-tile via ASAP's
    ``MultiResolutionImageReader``, zeroes out every pixel whose label
    is not ``bone_label`` (preserving the ``bone_label`` value itself,
    not binarising), and writes an ASAP-readable pyramidal TIFF via
    ``MultiResolutionImageWriter``. Matches the source mask's level-0
    dimensions and spacing exactly.

    Why this exists
    ---------------
    The companion ``extract_bone_only_tiff`` (which wraps ASAP's
    ``WSIThreshold`` CLI) produces a 0/1 TIFF. ASAP's default Label
    LUT maps label 0 to an opaque white — so the "bone mask" panel
    of the showcase figure initially renders as a uniform white field
    until the user manually deletes the ``0.00`` entry from the LUT
    editor. This function writes a 0/``bone_label`` TIFF instead:
    ASAP's Label LUT maps label 0 to transparent by default, so the
    bone panel renders correctly without any LUT tweaks.

    Preserving the original label value (``2`` for NatureNet bone
    core) also means the output remains semantically compatible with
    ``step2_utils.get_bone_binary`` — the downstream pipeline still
    reads it with ``mask == 2`` and gets the expected result.

    Write-path safety
    -----------------
    ASAP's ``writeBaseImagePartToLocation`` silently writes empty
    tiles when fed ``list(numpy_array.tobytes())`` or
    ``numpy_array.flatten().tolist()`` (a known ASAP/SWIG
    typemap trap; see project notes).
    We instead pass a contiguous ``numpy.uint8`` 1-D view of the
    tile, which the SWIG typemap handles via the buffer protocol.
    Verified 2026-04-24 on BONE_0163: output has ``{0, 2}`` as
    its only pixel values and 100.0000% label-2 pixel retention
    against the multi-class source.

    Parameters
    ----------
    tissue_mask_path : str or Path
        Input multi-class mask TIFF from Step 2.
    output_path : str or Path
        Destination TIFF path.
    bone_label : int
        The label value to preserve. Default 2 (NatureNet bone core).
    asap_bin_dir : str or None
        Override for the ASAP bin directory (where
        ``multiresolutionimageinterface.py`` lives). Auto-detected if
        None.
    overwrite : bool
        If True, delete any existing output first. Default False
        skips the rewrite when the output already exists.
    tile_size : int
        Tile size for the writer. 512 matches ASAP's default and
        produces a pyramid whose top level fits comfortably in
        memory.

    Returns
    -------
    pathlib.Path
        Path to the label-preserving TIFF.
    """
    tissue_mask_path = Path(tissue_mask_path)
    output_path = Path(output_path)

    if not tissue_mask_path.exists():
        raise FileNotFoundError(f"Tissue mask not found: {tissue_mask_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.exists():
        if not overwrite:
            log.info(
                "Label-preserving TIFF already exists, skipping: %s",
                output_path,
            )
            return output_path
        output_path.unlink()

    mir = _import_asap_mir(asap_bin_dir)

    reader = mir.MultiResolutionImageReader()
    img = reader.open(str(tissue_mask_path))
    if img is None:
        raise RuntimeError(
            f"ASAP could not open {tissue_mask_path}. Is the file an "
            "ASAP-readable pyramidal TIFF?"
        )
    try:
        w, h = img.getDimensions()
        spacing = img.getSpacing()

        writer = mir.MultiResolutionImageWriter()
        if writer.openFile(str(output_path)) != 0:
            raise RuntimeError(
                f"ASAP could not open output for writing: {output_path}"
            )
        writer.setTileSize(int(tile_size))
        writer.setCompression(mir.Compression_LZW)
        writer.setDataType(mir.DataType_UChar)
        writer.setInterpolation(mir.Interpolation_NearestNeighbor)
        writer.setColorType(mir.ColorType_Monochrome)
        if spacing:
            sv = mir.vector_double()
            for s in spacing:
                sv.push_back(float(s))
            writer.setSpacing(sv)
        writer.writeImageInformation(int(w), int(h))

        n_tiles = 0
        for y in range(0, int(h), tile_size):
            for x in range(0, int(w), tile_size):
                tw = min(tile_size, int(w) - x)
                th = min(tile_size, int(h) - y)
                patch = img.getUCharPatch(int(x), int(y), int(tw), int(th), 0)
                arr = np.asarray(patch)
                if arr.ndim == 3:
                    arr = arr[..., 0]
                elif arr.ndim == 1:
                    arr = arr.reshape(th, tw)

                bone_tile = np.where(
                    arr == bone_label, bone_label, 0,
                ).astype(np.uint8)

                if bone_tile.shape != (tile_size, tile_size):
                    padded = np.zeros(
                        (tile_size, tile_size), dtype=np.uint8,
                    )
                    padded[:bone_tile.shape[0], :bone_tile.shape[1]] = bone_tile
                    bone_tile = padded

                # Pass a 1-D numpy.uint8 view (buffer protocol). Avoid
                # list(tobytes()) / tolist() — those silently write
                # empty tiles (ASAP/SWIG typemap trap).
                writer.writeBaseImagePartToLocation(
                    bone_tile.flatten(), int(x), int(y),
                )
                n_tiles += 1
        writer.finishImage()
    finally:
        del img

    log.info(
        "Label-preserving TIFF -> %s (%.1f MB, %d tiles, label=%d preserved)",
        output_path,
        output_path.stat().st_size / 1e6,
        n_tiles,
        bone_label,
    )
    return output_path


# ---------------------------------------------------------------------------
# ASAP XML writer
# ---------------------------------------------------------------------------
def _pretty_print_element(elem: ET.Element, indent: str = "\t") -> None:
    """Add whitespace in-place so the XML matches ASAP's ground-truth style."""
    def _indent(e: ET.Element, level: int = 0) -> None:
        pad = "\n" + level * indent
        if len(e):
            if not e.text or not e.text.strip():
                e.text = pad + indent
            for child in e:
                _indent(child, level + 1)
            if not child.tail or not child.tail.strip():
                child.tail = pad
        if level and (not e.tail or not e.tail.strip()):
            e.tail = pad
    _indent(elem)


def write_asap_dot_xml(
    groups: List[Dict[str, Any]],
    output_path: str | Path,
) -> Path:
    """Write an ASAP annotation XML containing only ``Type="Dot"`` entries.

    Parameters
    ----------
    groups : list of dict
        Each dict describes one annotation group:

        * ``name`` — group name (appears in ASAP's annotation panel),
          used as ``PartOfGroup``.
        * ``color`` — hex RGB string, used as the ``Color`` attribute.
          Applied both to individual annotations and to the
          ``<AnnotationGroup>`` entry that defines the group style.
        * ``points`` — iterable of ``(x, y)`` pairs in WSI level-0
          pixels.

        Groups with zero points are still declared in
        ``AnnotationGroups`` so the group name is visible in ASAP.

    output_path : str or Path
        Destination XML path.

    Returns
    -------
    pathlib.Path
        Absolute path to the written XML.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    root = ET.Element("ASAP_Annotations")
    ann_parent = ET.SubElement(root, "Annotations")
    grp_parent = ET.SubElement(root, "AnnotationGroups")

    ann_idx = 1
    for group in groups:
        name = str(group["name"])
        color = str(group.get("color", "#F4FA58"))
        for x, y in group.get("points", []):
            ann = ET.SubElement(
                ann_parent, "Annotation",
                {
                    "Name": f"Annotation {ann_idx}",
                    "Type": "Dot",
                    "PartOfGroup": name,
                    "Color": color,
                },
            )
            coords = ET.SubElement(ann, "Coordinates")
            ET.SubElement(
                coords, "Coordinate",
                {"Order": "0",
                 "X": f"{float(x):.4f}",
                 "Y": f"{float(y):.4f}"},
            )
            ann_idx += 1

        ET.SubElement(
            grp_parent, "Group",
            {"Name": name, "PartOfGroup": "None", "Color": color},
        )

    _pretty_print_element(root)
    tree = ET.ElementTree(root)
    tree.write(
        output_path, encoding="utf-8",
        xml_declaration=True, short_empty_elements=True,
    )
    log.info("Wrote ASAP XML -> %s (%d dots total)",
             output_path,
             sum(len(list(g.get("points", []))) for g in groups))
    return output_path


# ---------------------------------------------------------------------------
# HoVer-Net JSON -> ASAP XML (single flat group)
# ---------------------------------------------------------------------------
def _load_hovernet_centroids(json_path: Path) -> np.ndarray:
    """Return an ``(N, 2)`` array of WSI level-0 centroids.

    Handles both JSON layouts (original ``{"nuc": {...}}`` and flat
    scheduler format) — see ``step6_utils.extract_hovernet_nuclei``.
    """
    data = json.loads(Path(json_path).read_text())
    entries = data["nuc"].values() if "nuc" in data else data.values()
    xs: List[float] = []
    ys: List[float] = []
    for e in entries:
        if not isinstance(e, dict):
            continue
        if "centroid" in e and len(e["centroid"]) >= 2:
            xs.append(float(e["centroid"][0]))
            ys.append(float(e["centroid"][1]))
        elif "x" in e and "y" in e:
            xs.append(float(e["x"]))
            ys.append(float(e["y"]))
    if not xs:
        raise ValueError(f"No centroids parsed from {json_path}")
    return np.column_stack([xs, ys])


def hovernet_json_to_asap_xml(
    json_path: str | Path,
    output_path: str | Path,
    group_name: str = "HoVerNet_detections",
    color: str = ASAP_COLOR_HOVERNET,
) -> Path:
    """Convert a HoVer-Net detection JSON into ASAP dot annotations.

    All detections are emitted in a single flat group so ASAP renders
    them as a uniform colour (matches the conference-figure style).
    Use :func:`classify_and_write_asap_xml` when per-class colouring
    is desired.

    Parameters
    ----------
    json_path : str or Path
        HoVer-Net output JSON (original or flat format).
    output_path : str or Path
        Destination XML path.
    group_name : str
        ``PartOfGroup`` value written for every dot.
    color : str
        Hex RGB colour (default Okabe-Ito brand teal).

    Returns
    -------
    pathlib.Path
        Path to the written XML.
    """
    centroids = _load_hovernet_centroids(Path(json_path))
    return write_asap_dot_xml(
        [{"name": group_name, "color": color, "points": centroids.tolist()}],
        output_path,
    )


# ---------------------------------------------------------------------------
# Filter helpers for Panel E fidelity
# ---------------------------------------------------------------------------
def _load_hovernet_type_probs(json_path: Path) -> Dict[str, float]:
    """Return ``{pred_id: type_prob}`` for every nucleus in a HoVer-Net JSON.

    ``type_prob`` is the classifier's confidence in its type
    prediction (PanNuke class); missing or unparseable entries map to
    ``NaN``. Supports both the original ``{"nuc": {...}}`` layout and
    the flat scheduler format.
    """
    data = json.loads(Path(json_path).read_text())
    source = data.get("nuc", data)
    out: Dict[str, float] = {}
    for inst_id, rec in source.items():
        if not isinstance(rec, dict):
            continue
        val = rec.get("type_prob")
        try:
            out[str(inst_id)] = float(val) if val is not None else float("nan")
        except (TypeError, ValueError):
            out[str(inst_id)] = float("nan")
    return out


def _load_gt_dots_from_asap_xml(
    xml_path: Path,
    group_names: Sequence[str] = ("Osteoblasts", "Osteocytes"),
) -> np.ndarray:
    """Return an ``(N, 2)`` array of GT dot coordinates from an ASAP XML.

    Parameters
    ----------
    xml_path : Path
        Path to the slide's ground-truth annotation XML (the file that
        ships with the public dataset — same basename as the WSI but
        with ``.xml``).
    group_names : sequence of str
        Only dots whose ``PartOfGroup`` is in this sequence are
        returned. Default keeps osteoblast + osteocyte dots and drops
        the grid-overlay rectangles and osteoclast dots.

    Returns
    -------
    np.ndarray
        Float array of shape ``(N, 2)``; each row is ``(x, y)`` in WSI
        level-0 pixels. Empty array if no matching dots are found.
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()
    keep = set(group_names)
    xs: List[float] = []
    ys: List[float] = []
    for ann in root.iter("Annotation"):
        if ann.get("Type") != "Dot":
            continue
        if ann.get("PartOfGroup") not in keep:
            continue
        for coord in ann.findall(".//Coordinate"):
            try:
                xs.append(float(coord.get("X")))
                ys.append(float(coord.get("Y")))
            except (TypeError, ValueError):
                continue
    if not xs:
        return np.empty((0, 2), dtype=float)
    return np.column_stack([xs, ys])


def _gt_match_mask(
    x_wsi: np.ndarray,
    y_wsi: np.ndarray,
    gt_xy: np.ndarray,
    radius_px: float,
) -> np.ndarray:
    """Boolean mask: True where a HoVer-Net detection matches a GT dot.

    Nearest-neighbour within ``radius_px`` against the GT point set.
    Uses a KDTree so we don't pay O(N·M) at whole-slide scale
    (~30 k detections × ~1.5 k GT dots).
    """
    if gt_xy.shape[0] == 0 or x_wsi.shape[0] == 0:
        return np.zeros(x_wsi.shape[0], dtype=bool)
    try:
        from scipy.spatial import cKDTree  # noqa: PLC0415
    except ImportError as exc:  # pragma: no cover — scipy is a hard dep
        raise ImportError(
            "scipy is required for the only_gt_matched Panel E variant; "
            "install via `pip install scipy`."
        ) from exc
    tree = cKDTree(gt_xy)
    pts = np.column_stack([x_wsi, y_wsi])
    nearest, _ = tree.query(pts, k=1, distance_upper_bound=radius_px)
    return np.isfinite(nearest)


# ---------------------------------------------------------------------------
# 9-feature classifier -> ASAP XML (three groups)
# ---------------------------------------------------------------------------
def _add_pipeline_to_syspath() -> str:
    """Prime ``sys.path`` for the pipeline's classifier utilities and
    return that module's import name.

    The pipeline reorder (commit ``5018aac``, "Pipeline reorder phase 1:
    directory restructuring") renamed
    ``pipeline/step6_training/step6_utils.py`` to
    ``pipeline/step5_classification/step5_utils.py``. The phase-2 pass
    that updated step-number references across the tree missed this
    file, so the 9-feature classifier path raised ``RuntimeError`` on
    any current checkout. Both layouts are accepted, current first, so
    older checkouts keep working.

    Returns
    -------
    str
        Import name of the classifier utility module, ``"step5_utils"``
        on the current layout and ``"step6_utils"`` on a pre-reorder
        checkout.

    Raises
    ------
    RuntimeError
        If neither layout is found in any ancestor directory.
    """
    here = Path(__file__).resolve()
    candidates = (
        ("step5_classification", "step5_utils"),   # current layout
        ("step6_training", "step6_utils"),         # pre-5018aac layout
    )
    for ancestor in here.parents:
        for pkg_dir, mod_name in candidates:
            pkg_path = ancestor / "pipeline" / pkg_dir
            if (pkg_path / f"{mod_name}.py").exists():
                if str(pkg_path) not in sys.path:
                    sys.path.insert(0, str(pkg_path))
                return mod_name
    raise RuntimeError(
        f"Could not locate pipeline/step5_classification/step5_utils.py "
        f"(nor the pre-reorder pipeline/step6_training/step6_utils.py) "
        f"from {here}; make sure this module is imported from inside "
        "the OsteoVision repository, or add the pipeline folder to "
        "PYTHONPATH."
    )


def _read_wsi_mpp(
    wsi_path: Path,
    fallback: float = 0.2426,
) -> float:
    """Return level-0 microns-per-pixel from an OpenSlide WSI."""
    try:
        import openslide
    except ImportError:
        log.warning("openslide not available; using fallback mpp=%.4f",
                    fallback)
        return float(fallback)
    try:
        wsi = openslide.OpenSlide(str(wsi_path))
        try:
            mpp = wsi.properties.get("openslide.mpp-x")
            return float(mpp) if mpp else float(fallback)
        finally:
            wsi.close()
    except Exception as exc:
        log.warning("Could not read mpp from %s (%s); fallback=%.4f",
                    wsi_path, exc, fallback)
        return float(fallback)


def _pick_bone_mask_page(
    tif: tifffile.TiffFile, wsi_w_level0: int, target_mpp_um: float,
    wsi_mpp_um_per_px: float,
) -> Tuple[int, float]:
    """Pick the pyramid page whose mpp is closest to ``target_mpp_um``.

    Returns ``(page_index, page_mpp_um_per_px)``.
    """
    best: Optional[Tuple[float, int, float]] = None
    for i, page in enumerate(tif.pages):
        page_w = int(page.imagewidth)
        if page_w == 0:
            continue
        page_mpp = wsi_mpp_um_per_px * (wsi_w_level0 / page_w)
        err = abs(page_mpp - target_mpp_um)
        if best is None or err < best[0]:
            best = (err, i, page_mpp)
    if best is None:
        raise RuntimeError("Could not pick a bone-mask pyramid page.")
    return best[1], best[2]


def compute_bone_surface_distances(
    bone_mask_path: Path,
    x_wsi: np.ndarray,
    y_wsi: np.ndarray,
    wsi_w_level0: int,
    wsi_mpp_um_per_px: float,
    bone_label: int = DEFAULT_BONE_LABEL,
    target_mpp_um: float = DEFAULT_TARGET_MPP_UM,
) -> np.ndarray:
    """Distance (µm) from each point to the nearest bone-surface pixel.

    Simpler than ``step6_utils.get_surface_distances_for_nuclei``: uses
    the multi-class bone mask directly (no ROI-rectangle constraint).
    Suitable for external users who only have the NatureNet output and
    no companion ROI annotation.

    The distance is unsigned — zero on the surface, positive everywhere
    else (whether inside the bone matrix or outside in the marrow).

    Parameters
    ----------
    bone_mask_path : Path
        Multi-class tissue-mask TIFF pyramid.
    x_wsi, y_wsi : np.ndarray
        Centroid coordinates in WSI level-0 pixels.
    wsi_w_level0 : int
        Width of the WSI at level 0 (used to map pyramid-page pixels
        back to level-0 pixels).
    wsi_mpp_um_per_px : float
        Scanner's microns per pixel at level 0.
    bone_label : int
        Multi-class label for bone (default 2).
    target_mpp_um : float
        Preferred pyramid-page resolution for the distance transform.
        4 µm/px is plenty for osteoblast vs osteocyte discrimination
        and keeps the EDT under a few seconds.

    Returns
    -------
    np.ndarray of float
        ``(N,)`` array of distances in µm, NaN where the centroid
        falls outside the mask page.
    """
    with tifffile.TiffFile(str(bone_mask_path)) as tif:
        page_idx, page_mpp = _pick_bone_mask_page(
            tif, wsi_w_level0, target_mpp_um, wsi_mpp_um_per_px,
        )
        page = tif.pages[page_idx]
        mask_arr = np.asarray(page.asarray()).squeeze()

    bone_bin = (mask_arr == bone_label)
    if not bone_bin.any():
        return np.full(len(x_wsi), np.nan, dtype=float)

    # Surface = bone pixels that border non-bone (one-pixel ring).
    eroded = binary_erosion(
        bone_bin, structure=np.ones((3, 3), bool), iterations=1,
    )
    surface = bone_bin & (~eroded)
    if not surface.any():
        # Pathological case — every bone pixel is interior. Fall back
        # to distance-from-all-bone so the downstream band filter still
        # has meaningful values.
        surface = bone_bin
    dist_map = (
        distance_transform_edt(~surface).astype(np.float32) * float(page_mpp)
    )

    # Map WSI level-0 coords -> page coords via the width ratio.
    scale = mask_arr.shape[1] / float(wsi_w_level0)
    xi = np.round(x_wsi * scale).astype(int)
    yi = np.round(y_wsi * scale).astype(int)
    h, w = mask_arr.shape
    in_mask = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
    result = np.full(len(x_wsi), np.nan, dtype=float)
    result[in_mask] = dist_map[yi[in_mask], xi[in_mask]]
    return result


def compute_bone_surface_distances_with_inside(
    bone_mask_path: Path,
    x_wsi: np.ndarray,
    y_wsi: np.ndarray,
    wsi_w_level0: int,
    wsi_mpp_um_per_px: float,
    bone_label: int = DEFAULT_BONE_LABEL,
    target_mpp_um: float = DEFAULT_TARGET_MPP_UM,
) -> Tuple[np.ndarray, np.ndarray]:
    """Same as ``compute_bone_surface_distances`` but also returns an
    ``inside_bone`` boolean per centroid (``True`` where the centroid
    pixel falls on the bone label, ``False`` for marrow / out-of-mask).

    Used by ``classify_and_write_asap_xml(asymmetric_band=True)`` so the
    inference-time band can be one-sided: keep every detection inside
    bone (deep osteocytes), cap marrow-side detections at the 40 µm
    band the classifier was trained on. Training-time semantics are
    unchanged — only the showcase inference filter consults the
    ``inside_bone`` flag.

    Returns
    -------
    (distances_um, inside_bone) : (np.ndarray, np.ndarray)
        Both length-N arrays. ``distances_um`` is unsigned (NaN
        outside the mask page); ``inside_bone`` is False where
        distance is NaN or the pixel is non-bone.
    """
    with tifffile.TiffFile(str(bone_mask_path)) as tif:
        page_idx, page_mpp = _pick_bone_mask_page(
            tif, wsi_w_level0, target_mpp_um, wsi_mpp_um_per_px,
        )
        page = tif.pages[page_idx]
        mask_arr = np.asarray(page.asarray()).squeeze()

    bone_bin = (mask_arr == bone_label)
    n = len(x_wsi)
    if not bone_bin.any():
        return (np.full(n, np.nan, dtype=float),
                np.zeros(n, dtype=bool))

    eroded = binary_erosion(
        bone_bin, structure=np.ones((3, 3), bool), iterations=1,
    )
    surface = bone_bin & (~eroded)
    if not surface.any():
        surface = bone_bin
    dist_map = (
        distance_transform_edt(~surface).astype(np.float32) * float(page_mpp)
    )

    scale = mask_arr.shape[1] / float(wsi_w_level0)
    xi = np.round(x_wsi * scale).astype(int)
    yi = np.round(y_wsi * scale).astype(int)
    h, w = mask_arr.shape
    in_mask = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)

    distances = np.full(n, np.nan, dtype=float)
    inside_bone = np.zeros(n, dtype=bool)
    distances[in_mask] = dist_map[yi[in_mask], xi[in_mask]]
    inside_bone[in_mask] = bone_bin[yi[in_mask], xi[in_mask]]
    return distances, inside_bone


def classify_and_write_asap_xml(
    json_path: str | Path,
    bone_mask_path: str | Path,
    wsi_path: str | Path,
    classifier_path: str | Path,
    output_path: str | Path,
    *,
    bone_label: int = DEFAULT_BONE_LABEL,
    surface_band_um: float = DEFAULT_SURFACE_BAND_UM,
    target_mpp_um: float = DEFAULT_TARGET_MPP_UM,
    intensity_patch_px: int = DEFAULT_INTENSITY_PATCH_PX,
    intensity_level: int = DEFAULT_INTENSITY_LEVEL,
    mpp_um_per_px: Optional[float] = None,
    osteoblast_group: str = "Osteoblast_pred",
    osteocyte_group: str = "Osteocyte_pred",
    unclassified_group: str = "Unclassified_outside_band",
    include_unclassified_group: bool = True,
    min_hovernet_type_prob: Optional[float] = None,
    min_inst_size_px2: Optional[float] = None,
    only_gt_matched: bool = False,
    gt_annotation_path: Optional[str | Path] = None,
    gt_match_radius_um: float = 10.0,
    gt_group_names: Sequence[str] = ("Osteoblasts", "Osteocytes"),
    asymmetric_band: bool = False,
    feature_dump_csv: Optional[str | Path] = None,
    min_h_mean: Optional[float] = None,
    min_h_mean_percentile: Optional[float] = None,
    lacuna_inst_size_max: Optional[float] = None,
    layered_osteocyte_groups: bool = False,
    osteocyte_confident_group: str = "Osteocyte_pred_confident",
    osteocyte_uncertain_group: str = "Osteocyte_pred_uncertain",
) -> Path:
    """Run the shipped 9-feature classifier and write predictions as ASAP XML.

    Feature matrix assembled the same way as training (see
    ``step6_utils.assemble_feature_matrix``): bone surface distance
    in µm + three morphology features (area, circularity,
    bounding-box eccentricity) + five stain-intensity features
    (H/E mean + std + ratio) extracted from a small patch per
    nucleus.

    HoVer-Net JSONs in the flat scheduler format do not include
    contour polygons; in that case the morphology columns are NaN
    and the per-batch median is substituted (the same fallback used
    by the training pipeline). For the publication figure, prefer an
    original-format JSON produced by ``osteovision-celldetect:v1.2``.

    Parameters
    ----------
    json_path : str or Path
        HoVer-Net output JSON.
    bone_mask_path : str or Path
        Multi-class tissue mask TIFF (label 2 = bone by default).
    wsi_path : str or Path
        Whole-slide image (``.mrxs`` or any OpenSlide-readable format).
    classifier_path : str or Path
        Pickled sklearn ``Pipeline`` (StandardScaler + LogisticRegression)
        produced by ``step6_utils.run_training_pipeline``. Must expose
        ``n_features_in_`` — 9 for the shipped intensity model.
    output_path : str or Path
        Destination ASAP XML.
    bone_label : int
        Bone label in the multi-class mask.
    surface_band_um : float
        Locked 40 µm band; nuclei farther from the bone surface are
        dropped into ``unclassified_group`` instead of being predicted.
    target_mpp_um : float
        Pyramid page to use for the surface-distance EDT.
    intensity_patch_px, intensity_level : int
        Parameters for the Ruifrok-Johnston patch extraction; match
        the locked training-time defaults (32 px at pyramid level 1).
    mpp_um_per_px : float or None
        WSI level-0 mpp. If None, read from OpenSlide.
    osteoblast_group, osteocyte_group, unclassified_group : str
        ASAP ``PartOfGroup`` names for each predicted class.
    include_unclassified_group : bool
        If False (Panel E variant), the grey
        ``Unclassified_outside_band`` group is suppressed and only
        osteoblast/osteocyte predictions are written. Default True
        preserves the original three-group behaviour.
    min_hovernet_type_prob : float or None
        Panel E variant (b). If set, drop in-band detections whose
        HoVer-Net ``type_prob`` is below this threshold before
        classifier inference. Typical values are 0.5 (removes the
        most obvious false positives) or 0.7 (aggressive). ``None``
        disables the filter. Requires per-detection ``type_prob``
        in the JSON (present in both original and flat formats).
    min_inst_size_px2 : float or None
        Opt-in nucleus size floor. If set, drop in-band detections
        whose ``inst_size`` (HoVer-Net instance pixel count) is below
        this threshold. Only the group-internal detector emits
        ``inst_size``; the public container output has no such field,
        so the filter is a no-op on that output. The Panel E variant
        that used this knob was withdrawn 2026-09-29 (see
        ``pub/methods.md`` §8.6).
    only_gt_matched : bool
        Panel E variant (a). If True, restrict classification output
        to in-band detections that match a ground-truth dot within
        ``gt_match_radius_um``. Requires ``gt_annotation_path``.
        Visually cleanest for the figure but tautological — the
        panel shows only nuclei the pathologist has already labelled.
    gt_annotation_path : str or Path or None
        Path to the slide's ASAP ground-truth XML (the one shipping
        with the public dataset, same basename as the WSI but with
        ``.xml``). Required iff ``only_gt_matched`` is True.
    gt_match_radius_um : float
        Radius (µm) for the GT match check. Default 10 µm matches
        the locked Step 5 evaluation radius.
    gt_group_names : sequence of str
        GT annotation groups to pull dots from. Default keeps
        osteoblast + osteocyte dots.
    asymmetric_band : bool
        Inference-time band asymmetry. When False (default), the
        unsigned 40 µm band is applied symmetrically — a deep
        osteocyte > 40 µm from the nearest bone surface is dropped
        into ``unclassified_group`` even though it lives where
        osteocytes belong. When True, the band is applied to the
        marrow side only: every detection inside the bone matrix
        is kept regardless of distance, while marrow-side detections
        keep the same ≤ ``surface_band_um`` cap. The classifier's
        ``bone_surface_dist_um`` feature is still the unsigned
        distance — deep in-bone detections receive feature values
        beyond the trained 0–40 µm domain, but the trained
        coefficient sign already pushes high distance toward the
        osteocyte class, so the extrapolation direction is correct.
        Training-time semantics are unchanged. Off by default to
        preserve the published §8.5/§8.7 numbers; opt in for the
        Panel F render that recovers deep osteocytes hidden by the
        symmetric band.

    Returns
    -------
    pathlib.Path
        Path to the written XML.
    """
    import importlib
    import pickle

    # Bound to the local name ``step6_utils`` regardless of which layout
    # was found, so the call sites below read the same on both.
    step6_utils = importlib.import_module(_add_pipeline_to_syspath())

    # Validate filter kwargs up front so bad configs fail fast.
    if only_gt_matched and gt_annotation_path is None:
        raise ValueError(
            "only_gt_matched=True requires gt_annotation_path to be set."
        )

    json_path = Path(json_path)
    bone_mask_path = Path(bone_mask_path)
    wsi_path = Path(wsi_path)
    classifier_path = Path(classifier_path)
    output_path = Path(output_path)

    for name, p in (("HoVer-Net JSON", json_path),
                    ("bone mask", bone_mask_path),
                    ("WSI", wsi_path),
                    ("classifier", classifier_path)):
        if not p.exists():
            raise FileNotFoundError(f"{name} not found: {p}")

    if mpp_um_per_px is None:
        mpp_um_per_px = _read_wsi_mpp(wsi_path)
    log.info("WSI mpp = %.4f um/px", mpp_um_per_px)

    # ------ 1. Parse HoVer-Net nuclei into a DataFrame ---------------
    df = step6_utils.extract_hovernet_nuclei(
        json_path, mpp_um_per_px, flip_xy=False,
    )
    n_total = len(df)
    log.info("HoVer-Net nuclei loaded: %d", n_total)

    # ------ 1a. Attach type_prob (not emitted by extract_hovernet_nuclei) --
    if min_hovernet_type_prob is not None:
        type_probs = _load_hovernet_type_probs(json_path)
        df["type_prob"] = df["pred_id"].map(type_probs).astype(float)

    # ------ 2. Bone surface distance (µm) ----------------------------
    import openslide
    wsi = openslide.OpenSlide(str(wsi_path))
    try:
        wsi_w, _ = wsi.level_dimensions[0]
    finally:
        wsi.close()

    if asymmetric_band:
        dists, inside_bone = compute_bone_surface_distances_with_inside(
            bone_mask_path,
            df["x_wsi"].to_numpy(),
            df["y_wsi"].to_numpy(),
            wsi_w_level0=int(wsi_w),
            wsi_mpp_um_per_px=mpp_um_per_px,
            bone_label=bone_label,
            target_mpp_um=target_mpp_um,
        )
        df["bone_surface_dist_um"] = dists
        df["_inside_bone_for_band"] = inside_bone
    else:
        dists = compute_bone_surface_distances(
            bone_mask_path,
            df["x_wsi"].to_numpy(),
            df["y_wsi"].to_numpy(),
            wsi_w_level0=int(wsi_w),
            wsi_mpp_um_per_px=mpp_um_per_px,
            bone_label=bone_label,
            target_mpp_um=target_mpp_um,
        )
        df["bone_surface_dist_um"] = dists

    # ------ 3. Morphology from contours (when available) --------------
    # Always allocate the morphology columns: the feature-matrix
    # assembly below needs them present even when contours are
    # absent (flat-format JSONs). Missing values are median-imputed
    # the same way step6_utils.assemble_feature_matrix does it.
    morph_cols = ("area_px2", "perimeter_px",
                  "circularity", "bbox_eccentricity")
    if "contour" in df.columns and df["contour"].notna().any():
        morph_vals: Dict[str, List[float]] = {c: [] for c in morph_cols}
        for contour in df["contour"].tolist():
            m = (step6_utils.compute_contour_morphology(contour)
                 if contour is not None
                 else {c: np.nan for c in morph_cols})
            for c in morph_cols:
                morph_vals[c].append(m.get(c, np.nan))
        for c in morph_cols:
            df[c] = morph_vals[c]
    else:
        log.info("No contour polygons in JSON (flat format); "
                 "morphology features will be median-imputed.")
        for c in morph_cols:
            df[c] = np.nan

    # ------ 4. Intensity features (H&E stain-intensity summaries) -----
    # Only needed if the classifier expects >4 features (the shipped
    # 9-feature model does).
    with open(classifier_path, "rb") as f:
        model = pickle.load(f)
    n_model_features = getattr(model, "n_features_in_", None)
    if n_model_features is None:
        raise RuntimeError(
            f"Classifier at {classifier_path} has no n_features_in_ "
            "attribute; cannot decide whether intensity is required."
        )
    if n_model_features >= 9:
        step6_utils._add_intensity_columns(
            df, wsi_path,
            patch_px=intensity_patch_px, level=intensity_level,
        )
    elif n_model_features not in (1, 4):
        log.warning(
            "Classifier expects %d features — unfamiliar count; "
            "proceeding anyway.", n_model_features,
        )

    # ------ 5. Apply surface-band filter ------------------------------
    has_dist = df["bone_surface_dist_um"].notna()
    if asymmetric_band:
        # Marrow side keeps the trained ≤ surface_band_um cap; bone-
        # interior detections are always classified, regardless of
        # depth. ``_inside_bone_for_band`` is only set on this branch.
        inside_bone_col = df["_inside_bone_for_band"].astype(bool)
        in_band = has_dist & (
            inside_bone_col | (df["bone_surface_dist_um"] <= surface_band_um)
        )
    else:
        in_band = has_dist & (
            df["bone_surface_dist_um"] <= surface_band_um
        )

    # ------ 5a. Panel E fidelity filters ------------------------------
    # Applied on top of the in_band mask so they only shrink the
    # "classified" set — the out-of-band detections still go to the
    # unclassified group (if that group is enabled).
    filter_mask = in_band.copy()
    n_dropped_type_prob = 0
    n_dropped_inst_size = 0
    n_dropped_gt_match = 0

    if min_hovernet_type_prob is not None:
        tp_ok = df["type_prob"].fillna(-1.0) >= float(min_hovernet_type_prob)
        n_dropped_type_prob = int((filter_mask & ~tp_ok).sum())
        filter_mask = filter_mask & tp_ok

    # ``extract_hovernet_nuclei`` always writes an ``inst_size`` column,
    # as NaN when the JSON lacks the field. Public-container JSON has no
    # ``inst_size`` (it emits contour polygons instead), so without the
    # ``notna().any()`` check a set threshold would drop every detection.
    # With it, the filter is a no-op on public-container output. The
    # Panel E variant built on this knob was withdrawn 2026-09-29; see
    # ``pub/methods.md`` §8.6.
    if (min_inst_size_px2 is not None
            and "inst_size" in df.columns
            and df["inst_size"].notna().any()):
        sz_ok = df["inst_size"].fillna(-1.0) >= float(min_inst_size_px2)
        n_dropped_inst_size = int((filter_mask & ~sz_ok).sum())
        filter_mask = filter_mask & sz_ok

    if only_gt_matched:
        # gt_annotation_path presence was validated earlier; this block
        # only runs the match.
        gt_xy = _load_gt_dots_from_asap_xml(
            Path(gt_annotation_path), tuple(gt_group_names),
        )
        if gt_xy.shape[0] == 0:
            log.warning(
                "GT annotation XML %s has no dots in groups %s; "
                "only_gt_matched filter will drop every detection.",
                gt_annotation_path, tuple(gt_group_names),
            )
        radius_px = float(gt_match_radius_um) / float(mpp_um_per_px)
        gt_ok = _gt_match_mask(
            df["x_wsi"].to_numpy(),
            df["y_wsi"].to_numpy(),
            gt_xy, radius_px,
        )
        n_dropped_gt_match = int((filter_mask & ~gt_ok).sum())
        filter_mask = filter_mask & gt_ok

    band_df = df[filter_mask].copy()
    band_df["__orig_idx"] = band_df.index.astype(int)
    oob_df = df[~in_band].copy()
    oob_df["__orig_idx"] = oob_df.index.astype(int)

    # ------ 6. Feature-matrix assembly matching training --------------
    feature_cols: List[str] = ["bone_surface_dist_um"]
    for c in ("area_px2", "circularity", "bbox_eccentricity"):
        if c in band_df.columns:
            feature_cols.append(c)
    if n_model_features >= 9:
        for c in ("H_mean", "H_std", "E_mean", "E_std", "HE_ratio"):
            if c in band_df.columns:
                feature_cols.append(c)

    if len(feature_cols) != n_model_features:
        raise RuntimeError(
            f"Feature-count mismatch: model expects {n_model_features} "
            f"but the following {len(feature_cols)} were assembled: "
            f"{feature_cols}. "
            "Verify the HoVer-Net JSON matches the original-format "
            "(with contour polygons) when using the 9-feature model."
        )

    X_df = band_df[feature_cols].copy()
    # Median imputation — same fallback as assemble_feature_matrix.
    for c in X_df.columns:
        med = X_df[c].median()
        X_df[c] = X_df[c].fillna(med if not np.isnan(med) else 0.0)

    # ------ 7. Predict -----------------------------------------------
    y_pred = model.predict(X_df.to_numpy())
    band_df = band_df.reset_index(drop=True)
    band_df["predicted_label"] = np.where(
        y_pred == 1, "osteoblast", "osteocyte",
    )

    # ------ 7a. Lacuna-FP post-filter (osteocyte side only) -----------
    # The asymmetric_band recovery pulls in deep-bone detections that
    # are dominantly Osteocyte_pred. A subset of those are empty
    # lacunae (matrix cavities with no surviving nucleus) that share
    # the spatial signature of real osteocytes (large
    # bone_surface_dist_um, in_bone=True) but lack hematoxylin
    # staining. Three knobs target this population without touching
    # osteoblast predictions:
    #
    #   - ``min_h_mean`` (absolute): H_mean threshold; below this
    #     counts as a low-confidence osteocyte detection.
    #   - ``min_h_mean_percentile`` (slide-relative, 0..100): same,
    #     but the threshold is a percentile of the slide's own
    #     Osteocyte_pred H_mean distribution. Robust to
    #     stain-normalisation drift across slides. When both knobs
    #     are set the more permissive (lower) value wins.
    #   - ``lacuna_inst_size_max`` (joint): restrict the low-H gate
    #     to detections with HoVer-Net ``inst_size`` at or below this
    #     ceiling — cells in real bone matrix tend to have small
    #     contours; broken-open lacunae are typically larger. ``None``
    #     to apply the H_mean gate regardless of size.
    #
    # The ``layered_osteocyte_groups`` flag controls what happens to
    # low-confidence detections:
    #
    #   * ``False`` (default) — drop them. Moves the row into
    #     ``oob_df`` so it still appears in the unclassified ASAP
    #     group (visible to the reviewer, but not counted as an
    #     osteocyte).
    #   * ``True`` — keep them. Tags ``h_confidence`` as ``"low"``
    #     instead of dropping, so the writer below can emit two
    #     separate ASAP groups (`Osteocyte_pred_confident` /
    #     `Osteocyte_pred_uncertain`) for visual layering.
    #
    # See ``pub/discussion.md`` "Empty-lacuna FP and the H-channel
    # diagnostic" for the per-slide H_mean histogram that motivated
    # these filters.
    band_df["h_confidence"] = "high"
    n_dropped_h_mean = 0
    n_uncertain = 0
    if (min_h_mean is not None or min_h_mean_percentile is not None) \
            and "H_mean" in band_df.columns:
        oc_mask = band_df["predicted_label"] == "osteocyte"
        h_vals = band_df.loc[oc_mask, "H_mean"]
        # Resolve the effective absolute threshold.
        thr_abs = min_h_mean
        if min_h_mean_percentile is not None and len(h_vals.dropna()) > 0:
            pct_thr = float(h_vals.dropna().quantile(
                float(min_h_mean_percentile) / 100.0))
            thr_abs = (pct_thr if thr_abs is None
                       else min(thr_abs, pct_thr))
        if thr_abs is not None:
            below_h = oc_mask & (
                band_df["H_mean"].fillna(np.inf) < thr_abs
            )
            if lacuna_inst_size_max is not None \
                    and "inst_size" in band_df.columns:
                small = band_df["inst_size"].fillna(np.inf) <= float(
                    lacuna_inst_size_max)
                low_conf = below_h & small
            else:
                low_conf = below_h
            if layered_osteocyte_groups:
                # Keep the low-confidence detections; just tag them
                # for the layered XML writer downstream.
                n_uncertain = int(low_conf.sum())
                band_df.loc[low_conf, "h_confidence"] = "low"
                log.info(
                    "Lacuna gate (layered): H_mean threshold = %+.4f -> "
                    "%d Osteocyte_pred tagged as 'uncertain' "
                    "(lacuna_inst_size_max=%s).",
                    thr_abs, n_uncertain, lacuna_inst_size_max,
                )
            else:
                # Drop low-confidence detections to oob_df so they
                # render in the unclassified group rather than vanish.
                n_dropped_h_mean = int(low_conf.sum())
                dropped = band_df[low_conf].copy()
                dropped["predicted_label"] = pd.NA
                dropped["h_confidence"] = "low"
                oob_df = pd.concat([oob_df, dropped],
                                   ignore_index=False, sort=False)
                band_df = band_df[~low_conf].reset_index(drop=True)
                log.info(
                    "Lacuna filter: H_mean threshold = %+.4f -> "
                    "dropped %d Osteocyte_pred detections "
                    "(lacuna_inst_size_max=%s).",
                    thr_abs, n_dropped_h_mean, lacuna_inst_size_max,
                )

    n_ob = int((band_df["predicted_label"] == "osteoblast").sum())
    n_oc = int((band_df["predicted_label"] == "osteocyte").sum())
    n_unc = len(oob_df)
    log.info(
        "Classification: osteoblast=%d  osteocyte=%d  "
        "outside_band=%d  (total=%d)",
        n_ob, n_oc, n_unc, n_total,
    )
    if n_dropped_type_prob or n_dropped_inst_size or n_dropped_gt_match:
        log.info(
            "Panel E filters dropped: type_prob<%s -> %d, "
            "inst_size<%s -> %d, gt_match -> %d",
            min_hovernet_type_prob, n_dropped_type_prob,
            min_inst_size_px2, n_dropped_inst_size,
            n_dropped_gt_match,
        )

    # ------ 7b. Optional feature dump (lacuna-FP diagnostic) ----------
    if feature_dump_csv is not None:
        dump_df = df.copy()
        dump_df["in_band"] = in_band.astype(bool)
        dump_df["passes_filter"] = filter_mask.astype(bool)
        dump_df["predicted_label"] = pd.NA
        dump_df["h_confidence"] = pd.NA
        # Map labels and confidence back via the __orig_idx column so
        # the dump survives any row drops introduced by the lacuna
        # post-filter above.
        if len(band_df) > 0 and "__orig_idx" in band_df.columns:
            label_map = dict(zip(
                band_df["__orig_idx"].astype(int),
                band_df["predicted_label"].to_list(),
            ))
            for orig_i, lbl in label_map.items():
                if orig_i in dump_df.index:
                    dump_df.at[orig_i, "predicted_label"] = lbl
            if "h_confidence" in band_df.columns:
                conf_map = dict(zip(
                    band_df["__orig_idx"].astype(int),
                    band_df["h_confidence"].to_list(),
                ))
                for orig_i, conf in conf_map.items():
                    if orig_i in dump_df.index:
                        dump_df.at[orig_i, "h_confidence"] = conf
        Path(feature_dump_csv).parent.mkdir(parents=True, exist_ok=True)
        dump_df.to_csv(feature_dump_csv, index=False)
        log.info("Per-detection feature dump -> %s (%d rows, %d columns)",
                 feature_dump_csv, len(dump_df), len(dump_df.columns))

    # ------ 8. Write ASAP XML ----------------------------------------
    ob_pts = band_df.loc[
        band_df["predicted_label"] == "osteoblast", ["x_wsi", "y_wsi"],
    ].to_numpy()

    if layered_osteocyte_groups and "h_confidence" in band_df.columns:
        # Two osteocyte sub-groups: high-confidence (passed the H_mean
        # gate) vs uncertain (recovered by asymmetric_band but the
        # gate would have dropped them). Both are kept; the visual
        # distinction lets a reviewer see the two populations side by
        # side. Same fill colour, different opacity (handled by ASAP
        # group LUT) so the legend stays simple.
        oc_high = band_df.loc[
            (band_df["predicted_label"] == "osteocyte")
            & (band_df["h_confidence"] == "high"),
            ["x_wsi", "y_wsi"],
        ].to_numpy()
        oc_low = band_df.loc[
            (band_df["predicted_label"] == "osteocyte")
            & (band_df["h_confidence"] == "low"),
            ["x_wsi", "y_wsi"],
        ].to_numpy()
        groups_to_write: List[Dict[str, Any]] = [
            {"name": osteoblast_group,
             "color": ASAP_COLOR_OSTEOBLAST,
             "points": ob_pts.tolist()},
            {"name": osteocyte_confident_group,
             "color": ASAP_COLOR_OSTEOCYTE,
             "points": oc_high.tolist()},
            {"name": osteocyte_uncertain_group,
             "color": ASAP_COLOR_OSTEOCYTE,
             "points": oc_low.tolist()},
        ]
    else:
        oc_pts = band_df.loc[
            band_df["predicted_label"] == "osteocyte", ["x_wsi", "y_wsi"],
        ].to_numpy()
        groups_to_write: List[Dict[str, Any]] = [
            {"name": osteoblast_group,
             "color": ASAP_COLOR_OSTEOBLAST,
             "points": ob_pts.tolist()},
            {"name": osteocyte_group,
             "color": ASAP_COLOR_OSTEOCYTE,
             "points": oc_pts.tolist()},
        ]
    if include_unclassified_group:
        unc_pts = oob_df[["x_wsi", "y_wsi"]].to_numpy()
        groups_to_write.append(
            {"name": unclassified_group,
             "color": ASAP_COLOR_UNCLASSIFIED,
             "points": unc_pts.tolist()},
        )

    return write_asap_dot_xml(groups_to_write, output_path)


# ---------------------------------------------------------------------------
# Combined overlays XML (one-load-many-panels)
# ---------------------------------------------------------------------------
def write_combined_overlays_xml(
    input_xmls: Sequence[str | Path],
    output_path: str | Path,
) -> Path:
    """Merge multiple ASAP XML files into a single annotations file.

    The output contains every ``Annotation`` and every distinct
    ``Group`` from the inputs, with annotation ``Name`` attributes
    renumbered sequentially. ASAP's annotation panel then shows one
    entry per original group, so the user can toggle group
    visibility between screenshots without reopening the WSI
    (Panels B / D / E of the showcase figure).

    Parameters
    ----------
    input_xmls : sequence of str or Path
        ASAP XML files to merge. Order is preserved, duplicates of
        the same group name are folded into the first occurrence.
        Non-existent files are skipped with a warning.
    output_path : str or Path
        Destination XML.

    Returns
    -------
    pathlib.Path
        Absolute path of the merged XML.
    """
    import copy as _copy  # stdlib; only used here

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    root = ET.Element("ASAP_Annotations")
    ann_parent = ET.SubElement(root, "Annotations")
    grp_parent = ET.SubElement(root, "AnnotationGroups")

    seen_groups: Dict[str, ET.Element] = {}
    ann_idx = 1
    n_sources = 0
    for xml_path in input_xmls:
        p = Path(xml_path)
        if not p.exists():
            log.warning("Combined overlays XML: skipping missing file %s", p)
            continue
        tree = ET.parse(p)
        r = tree.getroot()
        for ann in r.iter("Annotation"):
            new_ann = ET.SubElement(ann_parent, "Annotation", dict(ann.attrib))
            new_ann.set("Name", f"Annotation {ann_idx}")
            for coords in ann.findall("Coordinates"):
                new_ann.append(_copy.deepcopy(coords))
            ann_idx += 1
        for grp in r.iter("Group"):
            name = grp.get("Name", "")
            if name and name not in seen_groups:
                g = ET.SubElement(grp_parent, "Group", dict(grp.attrib))
                seen_groups[name] = g
        n_sources += 1

    _pretty_print_element(root)
    tree = ET.ElementTree(root)
    tree.write(
        output_path, encoding="utf-8",
        xml_declaration=True, short_empty_elements=True,
    )
    log.info(
        "Combined overlays XML -> %s  (%d files merged, %d annotations, "
        "%d groups)",
        output_path, n_sources, ann_idx - 1, len(seen_groups),
    )
    return output_path


# ---------------------------------------------------------------------------
# End-to-end convenience
# ---------------------------------------------------------------------------
def run_all(cfg: Dict[str, Any]) -> Dict[str, Path]:
    """Run every asset the showcase figure needs on a single slide.

    Produces:

    * The bone-only TIFF — binary or label-preserving per
      ``cfg["bone_mask_mode"]`` (default ``"label_preserving"`` so
      ASAP renders zero-pixels transparent by default).
    * The HoVer-Net detections ASAP XML.
    * Up to four per-nucleus classification XMLs (only if
      ``classifier_path`` is set):

      - ``{slide_id}_classification.xml`` — default settings
        (respects the ``include_unclassified_group``,
        ``min_hovernet_type_prob``, etc. keys that may be set in
        the config).
      - ``{slide_id}_classification_gt_matched.xml`` — Panel E
        variant (a): only detections within
        ``gt_match_radius_um`` of a GT dot.
      - ``{slide_id}_classification_type_prob.xml`` — Panel E
        variant (b): only detections with HoVer-Net
        ``type_prob >= 0.5``.

      Every variant drops the ``Unclassified_outside_band`` group
      (the figure-specific Panel E fidelity fix).

    * A combined overlays XML merging the GT + HoVer-Net +
      default-classification XMLs so the user can toggle groups in
      ASAP without reopening the WSI.

    Returns a dictionary of generated output paths keyed by asset
    name. Missing classifier => every ``classification*`` entry is
    skipped; missing ``gt_annotation_path`` in the config => the
    GT-matched variant and combined overlays file are skipped.
    """
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    slide_id = Path(cfg["wsi_path"]).stem

    results: Dict[str, Path] = {}

    mode = str(cfg.get("bone_mask_mode", "label_preserving")).lower()
    if mode == "label_preserving":
        results["bone_only_tiff"] = extract_bone_label_preserving_tiff(
            cfg["tissue_mask_path"],
            out_dir / f"{slide_id}_bone_only.tif",
            bone_label=int(cfg["bone_label"]),
            asap_bin_dir=cfg.get("asap_bin_dir"),
        )
    elif mode == "binary":
        results["bone_only_tiff"] = extract_bone_only_tiff(
            cfg["tissue_mask_path"],
            out_dir / f"{slide_id}_bone_only.tif",
            bone_label=int(cfg["bone_label"]),
            wsithreshold_exe=cfg.get("wsithreshold_exe"),
        )
    else:
        raise ValueError(
            f"Unknown bone_mask_mode: {mode!r}. "
            "Use 'label_preserving' (default) or 'binary'."
        )

    results["hovernet_xml"] = hovernet_json_to_asap_xml(
        cfg["hovernet_json_path"],
        out_dir / f"{slide_id}_hovernet.xml",
        group_name=str(cfg["hovernet_group_name"]),
    )

    if cfg.get("classifier_path"):
        base_kwargs: Dict[str, Any] = dict(
            bone_label=int(cfg["bone_label"]),
            surface_band_um=float(cfg["surface_band_um"]),
            target_mpp_um=float(cfg["target_mpp_um"]),
            intensity_patch_px=int(cfg["intensity_patch_px"]),
            intensity_level=int(cfg["intensity_level"]),
            mpp_um_per_px=cfg.get("mpp_um_per_px"),
            osteoblast_group=str(cfg["predicted_osteoblast_group"]),
            osteocyte_group=str(cfg["predicted_osteocyte_group"]),
            unclassified_group=str(cfg["unclassified_group"]),
        )

        # Default classification XML — honours whatever filters the
        # user set in the config (all default to no-op).
        results["classification_xml"] = classify_and_write_asap_xml(
            cfg["hovernet_json_path"],
            cfg["tissue_mask_path"],
            cfg["wsi_path"],
            cfg["classifier_path"],
            out_dir / f"{slide_id}_classification.xml",
            include_unclassified_group=bool(
                cfg.get("include_unclassified_group", True)),
            min_hovernet_type_prob=cfg.get("min_hovernet_type_prob"),
            min_inst_size_px2=cfg.get("min_inst_size_px2"),
            only_gt_matched=bool(cfg.get("only_gt_matched", False)),
            gt_annotation_path=cfg.get("gt_annotation_path"),
            gt_match_radius_um=float(cfg.get("gt_match_radius_um", 10.0)),
            gt_group_names=tuple(
                [str(cfg.get("gt_osteoblast_group", "Osteoblasts")),
                 str(cfg.get("gt_osteocyte_group", "Osteocytes"))]
            ),
            **base_kwargs,
        )

        # Panel E variant (b) — HoVer-Net type_prob threshold (0.5).
        results["classification_xml_type_prob"] = classify_and_write_asap_xml(
            cfg["hovernet_json_path"],
            cfg["tissue_mask_path"],
            cfg["wsi_path"],
            cfg["classifier_path"],
            out_dir / f"{slide_id}_classification_type_prob.xml",
            include_unclassified_group=False,
            min_hovernet_type_prob=0.5,
            **base_kwargs,
        )

        # Panel E variant (c), an ``inst_size >= 80`` threshold, was
        # emitted here until 2026-09-29. Withdrawn: the public container
        # emits no ``inst_size`` field, and contour polygon area is not
        # an equivalent measure. See ``pub/methods.md`` §8.6. The
        # ``min_inst_size_px2`` config key remains as an opt-in knob.

        # Panel E variant (a) — only GT-matched detections. Needs the
        # GT annotation XML (the file shipping with the public
        # dataset, typically the WSI basename + ``.xml``).
        gt_xml = cfg.get("gt_annotation_path")
        if gt_xml:
            results["classification_xml_gt_matched"] = (
                classify_and_write_asap_xml(
                    cfg["hovernet_json_path"],
                    cfg["tissue_mask_path"],
                    cfg["wsi_path"],
                    cfg["classifier_path"],
                    out_dir / f"{slide_id}_classification_gt_matched.xml",
                    include_unclassified_group=False,
                    only_gt_matched=True,
                    gt_annotation_path=gt_xml,
                    gt_match_radius_um=float(
                        cfg.get("gt_match_radius_um", 10.0)),
                    gt_group_names=tuple(
                        [str(cfg.get("gt_osteoblast_group", "Osteoblasts")),
                         str(cfg.get("gt_osteocyte_group", "Osteocytes"))]
                    ),
                    **base_kwargs,
                )
            )
        else:
            log.info(
                "No gt_annotation_path set in config — skipping the "
                "GT-matched Panel E variant and the combined-overlays "
                "XML. Add gt_annotation_path to enable both."
            )
    else:
        log.info(
            "No classifier_path configured — skipping every "
            "classification XML. Set classifier_path in the config "
            "to enable the 9-feature prediction panels."
        )

    # Combined overlays XML so Panels B/D/E can be captured without
    # reopening the WSI. Assembles only the files that actually exist.
    combined_inputs: List[Path] = []
    gt_xml = cfg.get("gt_annotation_path")
    if gt_xml and Path(gt_xml).exists():
        combined_inputs.append(Path(gt_xml))
    if "hovernet_xml" in results:
        combined_inputs.append(results["hovernet_xml"])
    if "classification_xml" in results:
        combined_inputs.append(results["classification_xml"])
    if len(combined_inputs) >= 2:
        results["combined_overlays_xml"] = write_combined_overlays_xml(
            combined_inputs,
            out_dir / f"{slide_id}_all_overlays.xml",
        )

    return results
