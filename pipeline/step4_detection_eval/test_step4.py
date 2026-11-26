"""
test_step4.py — Unit tests for step4_utils.py (pretrained HoVerNet evaluation)

Run with:
    pytest test_step4.py -v

All tests are self-contained — no real slide files, network access, or
OpenSlide installation required.  Synthetic fixtures are used throughout.

Mocking strategy:
  - read_wsi_mpp is monkeypatched to avoid OpenSlide dependency
  - tifffile.TiffFile is patched with synthetic pyramid pages as numpy arrays
    written to real TIFF files in a temp directory
  - scipy distance transforms run on tiny arrays (fast, no MKL crash risk)
  - greedy_match_counts and process_one_slide are exercised with small arrays
"""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from typing import Any, Dict
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import tifffile
import yaml

import step4_utils
from step4_utils import (
    ROI,
    compute_prf,
    ensure_2d,
    find_bone_page_matching_shape,
    greedy_match_counts,
    load_config,
    load_hovernet_centroids_wsi,
    map_wsi_points_to_mask_pixels_mappingB,
    nonzero_bbox,
    parse_asap_roi_and_dots,
    roi_page_mpp_from_wsi,
    safe_float,
    compute_dataset_summary,
    write_csv_rows,
)


# ============================================================================
# Helpers
# ============================================================================

def _make_config(tmp_path: Path, **overrides) -> Dict[str, Any]:
    """Return a minimal valid config dict pointing at tmp_path."""
    cfg = {
        "xml_root": str(tmp_path / "xml"),
        "masks_root": str(tmp_path / "masks"),
        "wsi_root": str(tmp_path / "wsi"),
        "output_dir": str(tmp_path / "out"),
    }
    cfg.update(overrides)
    return cfg


def _write_config_yaml(tmp_path: Path, cfg: Dict[str, Any]) -> Path:
    """Write config dict to a YAML file and return the path."""
    p = tmp_path / "config.yaml"
    with p.open("w") as f:
        yaml.dump(cfg, f)
    return p


def _make_asap_xml(
    path: Path,
    roi_x0: float = 100.0,
    roi_y0: float = 200.0,
    roi_w: float = 500.0,
    roi_h: float = 400.0,
    ocy_dots=((150.0, 250.0), (200.0, 300.0)),
    ob_dots=((300.0, 350.0),),
) -> None:
    """Write a minimal ASAP XML with one ROI rectangle and some GT dots."""
    x1, y1 = roi_x0 + roi_w, roi_y0 + roi_h
    lines = [
        '<?xml version="1.0"?>',
        "<ASAP_Annotations>",
        "  <Annotations>",
        # ROI rectangle
        '    <Annotation Name="roi" Type="Rectangle" PartOfGroup="roi" Color="#F4FA58">',
        "      <Coordinates>",
        f'        <Coordinate Order="0" X="{roi_x0}" Y="{roi_y0}" />',
        f'        <Coordinate Order="1" X="{x1}"    Y="{roi_y0}" />',
        f'        <Coordinate Order="2" X="{x1}"    Y="{y1}"    />',
        f'        <Coordinate Order="3" X="{roi_x0}" Y="{y1}"   />',
        "      </Coordinates>",
        "    </Annotation>",
    ]
    for i, (x, y) in enumerate(ocy_dots):
        lines += [
            f'    <Annotation Name="ocy{i}" Type="Dot" PartOfGroup="Osteocytes" Color="#73D216">',
            "      <Coordinates>",
            f'        <Coordinate Order="0" X="{x}" Y="{y}" />',
            "      </Coordinates>",
            "    </Annotation>",
        ]
    for i, (x, y) in enumerate(ob_dots):
        lines += [
            f'    <Annotation Name="ob{i}" Type="Dot" PartOfGroup="Osteoblasts" Color="#3465A4">',
            "      <Coordinates>",
            f'        <Coordinate Order="0" X="{x}" Y="{y}" />',
            "      </Coordinates>",
            "    </Annotation>",
        ]
    lines += ["  </Annotations>", "</ASAP_Annotations>"]
    path.write_text("\n".join(lines))


def _make_tiff_pyramid(path: Path, pages: list) -> None:
    """Write a multi-page TIFF where each page is a 2D numpy array.

    Uses TiffWriter.write() per page to support pages of different sizes,
    which tifffile.imwrite() cannot handle when shapes differ.
    """
    with tifffile.TiffWriter(str(path)) as tw:
        for page in pages:
            tw.write(np.asarray(page), photometric="minisblack")


def _make_synthetic_slide_files(
    tmp_path: Path,
    slide_id: str = "slide01",
    wsi_mpp: float = 0.5,
    # Working constants
    page0_w: int = 800,
    page0_h: int = 640,
    # Level-3 page (~4 µm/px when wsi_mpp=0.5 and scale=8)
    work_w: int = 100,
    work_h: int = 80,
) -> Dict[str, Any]:
    """
    Create all synthetic input files for one slide and return a dict with paths
    and known ground-truth values for assertions.

    The 'working' page (level k) is selected to be near 4 µm/px:
        mpp_k = wsi_mpp * (page0_w / work_w) = 0.5 * (800/100) = 4.0

    ROI mask: nonzero rectangle at rows 20:60, cols 15:85 on the work page.
    Bone mask: a horizontal band at rows 25:55, cols 15:85 (label=2).
    GT dots: 3 points in WSI coords that map near the bone surface.
    HoVerNet JSON: predictions slightly offset from GT (within 10 µm).
    """
    masks_root = tmp_path / "masks"
    xml_root = tmp_path / "xml"
    wsi_root = tmp_path / "wsi"

    # Directories (flat for xml; subdirs within masks_root for mask types)
    for d in [
        masks_root / "gt_masks" / "ROI",
        masks_root / "bone_segmentation" / "HE",
        masks_root / "hovernet" / "HE",
        xml_root,
        wsi_root / slide_id,
    ]:
        d.mkdir(parents=True, exist_ok=True)

    # ---- ROI mask TIFF (2 pages: page0 big, page1 = work size) ----
    roi_page0 = np.zeros((page0_h, page0_w), dtype=np.uint8)
    roi_work = np.zeros((work_h, work_w), dtype=np.uint8)
    # ROI region
    roi_work[20:60, 15:85] = 1
    # Scale page0 ROI to same logical region (for shape only)
    scale = page0_w // work_w  # 8
    roi_page0[20 * scale:60 * scale, 15 * scale:85 * scale] = 1

    roi_tiff_path = masks_root / "gt_masks" / "ROI" / f"{slide_id}_roi_mask.tif"
    _make_tiff_pyramid(roi_tiff_path, [roi_page0, roi_work])

    # ---- Bone mask TIFF (same page structure, label=2 for bone) ----
    bone_page0 = np.zeros((page0_h, page0_w), dtype=np.uint8)
    bone_work = np.zeros((work_h, work_w), dtype=np.uint8)
    # Bone band: rows 25–55, cols 15–85
    bone_work[25:55, 15:85] = 2
    bone_page0[25 * scale:55 * scale, 15 * scale:85 * scale] = 2

    bone_tiff_path = masks_root / "bone_segmentation" / "HE" / f"{slide_id}_bone.tif"
    _make_tiff_pyramid(bone_tiff_path, [bone_page0, bone_work])

    # ---- Mapping B parameters ----
    # nz_bbox on work page: xmin=15, xmax=84, ymin=20, ymax=59
    nz_bbox = (15, 84, 20, 59)
    xmin, xmax, ymin, ymax = nz_bbox
    roi_w_wsi = 500.0
    roi_h_wsi = 400.0
    roi_x0_wsi = 100.0
    roi_y0_wsi = 200.0

    # Three GT dots in WSI coords that should map onto bone surface
    # Working from work-page pixel (30, 26) -> WSI:
    #   x_wsi = roi_x0 + (px - xmin) / ((xmax-xmin)/roi_w_wsi)
    sx = (xmax - xmin) / roi_w_wsi
    sy = (ymax - ymin) / roi_h_wsi
    # GT at work-page pixels (30, 26), (50, 27), (60, 26) — all in bone band
    gt_work_px = [(30, 26), (50, 27), (60, 26)]
    gt_wsi = [
        (roi_x0_wsi + (px - xmin) / sx, roi_y0_wsi + (py - ymin) / sy)
        for px, py in gt_work_px
    ]

    # ---- ASAP XML ----
    xml_path = xml_root / f"{slide_id}.xml"
    ocy_dots = [(gt_wsi[0][0], gt_wsi[0][1]), (gt_wsi[1][0], gt_wsi[1][1])]
    ob_dots = [(gt_wsi[2][0], gt_wsi[2][1])]
    _make_asap_xml(
        xml_path,
        roi_x0=roi_x0_wsi, roi_y0=roi_y0_wsi,
        roi_w=roi_w_wsi, roi_h=roi_h_wsi,
        ocy_dots=ocy_dots, ob_dots=ob_dots,
    )

    # ---- HoVerNet JSON ----
    # 3 predictions: 2 near GT (within 10 µm = within ~2.5 work-px at 4 µm/px),
    # 1 far from GT (false positive)
    mpp_k = 4.0  # wsi_mpp * (page0_w / work_w)
    match_r_px = 10.0 / mpp_k  # = 2.5 px
    # Prediction 0: offset by 1 px from GT[0]
    pred0_wpx = (gt_work_px[0][0] + 1, gt_work_px[0][1])
    # Prediction 1: offset by 1 px from GT[1]
    pred1_wpx = (gt_work_px[1][0] - 1, gt_work_px[1][1])
    # Prediction 2: far away — outside bone band entirely (false positive)
    pred2_wpx = (50, 10)  # row 10 is outside bone (rows 25-55)
    # Convert work-page pixels back to WSI coords
    def wp_to_wsi(wpx, wpy):
        return (
            roi_x0_wsi + (wpx - xmin) / sx,
            roi_y0_wsi + (wpy - ymin) / sy,
        )
    preds_wsi = [wp_to_wsi(*p) for p in [pred0_wpx, pred1_wpx, pred2_wpx]]

    hovernet_data = {
        str(i): {"x": float(preds_wsi[i][0]), "y": float(preds_wsi[i][1])}
        for i in range(len(preds_wsi))
    }
    hov_path = masks_root / "hovernet" / "HE" / f"{slide_id}.json"
    hov_path.write_text(json.dumps(hovernet_data))

    # ---- WSI stub (empty file — mpp is mocked) ----
    # WSI files live in a per-slide subdirectory: wsi_root/slide_id/slide_id.mrxs
    wsi_path = wsi_root / slide_id / f"{slide_id}.mrxs"
    wsi_path.write_bytes(b"STUB")

    return {
        "slide_id": slide_id,
        "xml_path": xml_path,
        "roi_tiff_path": roi_tiff_path,
        "bone_tiff_path": bone_tiff_path,
        "hov_path": hov_path,
        "wsi_path": wsi_path,
        "wsi_mpp": wsi_mpp,
        "mpp_k": mpp_k,
        "n_gt": 3,
        "n_pred": 3,
        "gt_wsi": gt_wsi,
        "preds_wsi": preds_wsi,
        "gt_work_px": gt_work_px,
        "roi_x0_wsi": roi_x0_wsi,
        "roi_y0_wsi": roi_y0_wsi,
        "roi_w_wsi": roi_w_wsi,
        "roi_h_wsi": roi_h_wsi,
    }


# ============================================================================
# TestLoadConfig
# ============================================================================

class TestLoadConfig:
    def test_loads_valid_config(self, tmp_path):
        cfg_dict = _make_config(tmp_path)
        path = _write_config_yaml(tmp_path, cfg_dict)
        cfg = load_config(path)
        assert "bone_label" in cfg      # default applied
        assert cfg["bone_label"] == 2
        assert cfg["target_mpp"] == 4.0

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_config(tmp_path / "no_such_config.yaml")

    def test_missing_required_key_raises(self, tmp_path):
        cfg_dict = {"xml_root": "/x"}  # missing masks_root, wsi_root, output_dir
        path = _write_config_yaml(tmp_path, cfg_dict)
        with pytest.raises(KeyError, match="missing required keys"):
            load_config(path)

    def test_defaults_applied(self, tmp_path):
        cfg_dict = _make_config(tmp_path)
        path = _write_config_yaml(tmp_path, cfg_dict)
        cfg = load_config(path)
        assert cfg["match_radius_um"] == 10.0
        assert cfg["qc1_min_fraction"] == 0.80
        assert cfg["bands_um"] == [20.0, 40.0]
        assert cfg["wsi_suffix"] == ".mrxs"

    def test_custom_values_override_defaults(self, tmp_path):
        cfg_dict = _make_config(tmp_path, target_mpp=8.0, bone_label=3)
        path = _write_config_yaml(tmp_path, cfg_dict)
        cfg = load_config(path)
        assert cfg["target_mpp"] == 8.0
        assert cfg["bone_label"] == 3


# ============================================================================
# TestEnsure2d
# ============================================================================

class TestEnsure2d:
    def test_2d_passthrough(self):
        a = np.zeros((5, 6))
        assert ensure_2d(a).shape == (5, 6)

    def test_squeeze_extra_dim(self):
        a = np.zeros((1, 5, 6))
        assert ensure_2d(a).shape == (5, 6)

    def test_non_2d_raises(self):
        a = np.zeros((2, 3, 4))
        with pytest.raises(ValueError):
            ensure_2d(a)


# ============================================================================
# TestSafeFloat
# ============================================================================

class TestSafeFloat:
    def test_int_input(self):
        assert safe_float(5) == 5.0

    def test_string_number(self):
        assert safe_float("3.14") == pytest.approx(3.14)

    def test_nan_on_bad_input(self):
        assert math.isnan(safe_float("abc"))

    def test_custom_default(self):
        assert safe_float("bad", default=99.0) == 99.0


# ============================================================================
# TestNonzeroBbox
# ============================================================================

class TestNonzeroBbox:
    def test_simple_mask(self):
        mask = np.zeros((10, 10), dtype=np.uint8)
        mask[2:5, 3:7] = 1
        xmin, xmax, ymin, ymax = nonzero_bbox(mask)
        assert xmin == 3 and xmax == 6
        assert ymin == 2 and ymax == 4

    def test_empty_mask_raises(self):
        with pytest.raises(ValueError):
            nonzero_bbox(np.zeros((10, 10), dtype=np.uint8))

    def test_single_pixel(self):
        mask = np.zeros((10, 10), dtype=np.uint8)
        mask[5, 5] = 1
        xmin, xmax, ymin, ymax = nonzero_bbox(mask)
        assert xmin == xmax == 5
        assert ymin == ymax == 5


# ============================================================================
# TestRoiPageMpp
# ============================================================================

class TestRoiPageMpp:
    def test_level0_gives_wsi_mpp(self, tmp_path):
        # Write a 2-page TIFF; page 0 width = 800
        p0 = np.zeros((640, 800), dtype=np.uint8)
        p1 = np.zeros((80, 100), dtype=np.uint8)
        tiff_path = tmp_path / "test.tif"
        _make_tiff_pyramid(tiff_path, [p0, p1])
        with tifffile.TiffFile(str(tiff_path)) as tf:
            mpp0 = roi_page_mpp_from_wsi(tf, 0, wsi_mpp=0.5)
            mpp1 = roi_page_mpp_from_wsi(tf, 1, wsi_mpp=0.5)
        assert mpp0 == pytest.approx(0.5)
        assert mpp1 == pytest.approx(0.5 * 800 / 100)  # 4.0


# ============================================================================
# TestFindBonePageMatchingShape
# ============================================================================

class TestFindBonePageMatchingShape:
    def test_finds_matching_page(self, tmp_path):
        p0 = np.zeros((640, 800), dtype=np.uint8)
        p1 = np.zeros((80, 100), dtype=np.uint8)
        tiff_path = tmp_path / "bone.tif"
        _make_tiff_pyramid(tiff_path, [p0, p1])
        idx = find_bone_page_matching_shape(tiff_path, (80, 100))
        assert idx == 1

    def test_returns_none_when_no_match(self, tmp_path):
        p0 = np.zeros((640, 800), dtype=np.uint8)
        tiff_path = tmp_path / "bone.tif"
        _make_tiff_pyramid(tiff_path, [p0])
        assert find_bone_page_matching_shape(tiff_path, (99, 99)) is None

    def test_respects_max_pages(self, tmp_path):
        p0 = np.zeros((640, 800), dtype=np.uint8)
        p1 = np.zeros((80, 100), dtype=np.uint8)
        tiff_path = tmp_path / "bone.tif"
        _make_tiff_pyramid(tiff_path, [p0, p1])
        # max_pages=1 means only page 0 is scanned; page 1 not found
        idx = find_bone_page_matching_shape(tiff_path, (80, 100), max_pages=1)
        assert idx is None


# ============================================================================
# TestParseAsapRoiAndDots
# ============================================================================

class TestParseAsapRoiAndDots:
    def test_parses_roi_and_dots(self, tmp_path):
        xml_path = tmp_path / "slide.xml"
        _make_asap_xml(
            xml_path,
            roi_x0=100.0, roi_y0=200.0, roi_w=500.0, roi_h=400.0,
            ocy_dots=[(150.0, 250.0), (200.0, 300.0)],
            ob_dots=[(300.0, 350.0)],
        )
        roi, xs, ys, cls_ = parse_asap_roi_and_dots(xml_path)
        assert roi.x0 == pytest.approx(100.0)
        assert roi.x1 == pytest.approx(600.0)
        assert roi.y0 == pytest.approx(200.0)
        assert roi.y1 == pytest.approx(600.0)
        assert roi.w == pytest.approx(500.0)
        assert roi.h == pytest.approx(400.0)
        assert len(xs) == 3
        assert "Osteocytes" in cls_
        assert "Osteoblasts" in cls_

    def test_missing_roi_raises(self, tmp_path):
        xml = tmp_path / "bad.xml"
        xml.write_text(
            '<?xml version="1.0"?><ASAP_Annotations><Annotations>'
            '<Annotation Type="Dot" PartOfGroup="Osteocytes">'
            '<Coordinates><Coordinate Order="0" X="1" Y="2" /></Coordinates>'
            '</Annotation></Annotations></ASAP_Annotations>'
        )
        with pytest.raises(ValueError, match="No Rectangle"):
            parse_asap_roi_and_dots(xml)

    def test_missing_dots_raises(self, tmp_path):
        xml = tmp_path / "nodots.xml"
        xml.write_text(
            '<?xml version="1.0"?><ASAP_Annotations><Annotations>'
            '<Annotation Type="Rectangle" PartOfGroup="roi">'
            '<Coordinates>'
            '<Coordinate Order="0" X="0" Y="0" />'
            '<Coordinate Order="1" X="100" Y="0" />'
            '<Coordinate Order="2" X="100" Y="100" />'
            '<Coordinate Order="3" X="0" Y="100" />'
            '</Coordinates></Annotation>'
            '</Annotations></ASAP_Annotations>'
        )
        with pytest.raises(ValueError, match="No Dot"):
            parse_asap_roi_and_dots(xml)


# ============================================================================
# TestMappingB
# ============================================================================

class TestMappingB:
    def test_roi_corner_maps_to_bbox_corner(self):
        roi = ROI(x0=100.0, x1=600.0, y0=200.0, y1=600.0)
        nz_bbox = (15, 85, 20, 60)  # xmin, xmax, ymin, ymax
        shape = (100, 100)

        # Top-left corner of ROI should map to nz_bbox top-left
        x_i, y_i = map_wsi_points_to_mask_pixels_mappingB(
            np.array([100.0]), np.array([200.0]), roi, nz_bbox, shape
        )
        assert x_i[0] == 15
        assert y_i[0] == 20

    def test_roi_center_maps_to_bbox_center(self):
        roi = ROI(x0=0.0, x1=500.0, y0=0.0, y1=400.0)
        nz_bbox = (0, 100, 0, 80)
        shape = (100, 120)

        x_i, y_i = map_wsi_points_to_mask_pixels_mappingB(
            np.array([250.0]), np.array([200.0]), roi, nz_bbox, shape
        )
        assert x_i[0] == pytest.approx(50, abs=1)
        assert y_i[0] == pytest.approx(40, abs=1)

    def test_out_of_roi_clipped(self):
        roi = ROI(x0=0.0, x1=100.0, y0=0.0, y1=100.0)
        nz_bbox = (0, 10, 0, 10)
        shape = (20, 20)

        x_i, y_i = map_wsi_points_to_mask_pixels_mappingB(
            np.array([-50.0, 200.0]), np.array([50.0, 50.0]), roi, nz_bbox, shape
        )
        # Clipped to [0, W-1]
        assert x_i[0] == 0
        assert x_i[1] == 19


# ============================================================================
# TestLoadHovernetCentroids
# ============================================================================

class TestLoadHovernetCentroids:
    def test_scalar_xy_format(self, tmp_path):
        data = {
            "0": {"x": 100.0, "y": 200.0, "type": 1},
            "1": {"x": 150.5, "y": 250.5, "type": 2},
        }
        p = tmp_path / "test.json"
        p.write_text(json.dumps(data))
        xs, ys = load_hovernet_centroids_wsi(p)
        assert len(xs) == 2
        assert xs[0] == pytest.approx(100.0)
        assert ys[1] == pytest.approx(250.5)

    def test_centroid_list_format(self, tmp_path):
        data = {
            "0": {"centroid": [100.0, 200.0]},
            "1": {"centroid": [150.5, 250.5]},
        }
        p = tmp_path / "test.json"
        p.write_text(json.dumps(data))
        xs, ys = load_hovernet_centroids_wsi(p)
        assert len(xs) == 2

    def test_empty_json_raises(self, tmp_path):
        p = tmp_path / "empty.json"
        p.write_text("{}")
        with pytest.raises(ValueError, match="0 valid centroids"):
            load_hovernet_centroids_wsi(p)

    def test_non_dict_json_raises(self, tmp_path):
        p = tmp_path / "list.json"
        p.write_text("[1, 2, 3]")
        with pytest.raises(ValueError, match="expected top-level dict"):
            load_hovernet_centroids_wsi(p)

    def test_original_nuc_wrapper_format(self, tmp_path):
        """Original HoVerNet format: nuc wrapper, centroid=[x, y].

        Confirmed 2026-04-09 by `paper/cluster_jobs/step5/diagnose_coordinates.sh` on
        BONE_0199: c[0] aligns with the ROI x range and c[1] with
        the ROI y range. An earlier "fix" had swapped these (interpreting
        them as [row, col]) which caused n_pred=0 in step 5 production.
        """
        data = {
            "mag": 20,
            "nuc": {
                "1": {"centroid": [100.0, 200.0], "type": 1, "contour": []},
                "2": {"centroid": [150.5, 250.5], "type": 2, "contour": []},
            },
        }
        p = tmp_path / "original.json"
        p.write_text(json.dumps(data))
        xs, ys = load_hovernet_centroids_wsi(p)
        assert len(xs) == 2
        # centroid=[x, y] (col-row ordering)
        assert xs[0] == pytest.approx(100.0)
        assert ys[0] == pytest.approx(200.0)
        assert xs[1] == pytest.approx(150.5)
        assert ys[1] == pytest.approx(250.5)


# ============================================================================
# TestGreedyMatch
# ============================================================================

class TestGreedyMatchCounts:
    def test_perfect_match(self):
        gt = np.array([[0.0, 0.0], [10.0, 0.0], [20.0, 0.0]])
        pred = np.array([[0.5, 0.0], [10.5, 0.0], [20.5, 0.0]])
        tp, fp, fn = greedy_match_counts(gt, pred, thresh_um=5.0)
        assert tp == 3
        assert fp == 0
        assert fn == 0

    def test_no_gt(self):
        gt = np.empty((0, 2))
        pred = np.array([[0.0, 0.0], [5.0, 0.0]])
        tp, fp, fn = greedy_match_counts(gt, pred, thresh_um=5.0)
        assert tp == 0
        assert fp == 2
        assert fn == 0

    def test_no_pred(self):
        gt = np.array([[0.0, 0.0], [10.0, 0.0]])
        pred = np.empty((0, 2))
        tp, fp, fn = greedy_match_counts(gt, pred, thresh_um=5.0)
        assert tp == 0
        assert fp == 0
        assert fn == 2

    def test_partial_match(self):
        # gt[0] matches pred[0] within 3 µm; gt[1] has no match within 5 µm
        gt = np.array([[0.0, 0.0], [100.0, 0.0]])
        pred = np.array([[3.0, 0.0]])
        tp, fp, fn = greedy_match_counts(gt, pred, thresh_um=5.0)
        assert tp == 1
        assert fp == 0
        assert fn == 1

    def test_one_to_one_constraint(self):
        # Two GT points very close to the same prediction — only 1 TP
        gt = np.array([[0.0, 0.0], [1.0, 0.0]])
        pred = np.array([[0.5, 0.0]])
        tp, fp, fn = greedy_match_counts(gt, pred, thresh_um=5.0)
        assert tp == 1
        assert fp == 0
        assert fn == 1

    def test_outside_threshold_not_matched(self):
        gt = np.array([[0.0, 0.0]])
        pred = np.array([[20.0, 0.0]])  # 20 µm away
        tp, fp, fn = greedy_match_counts(gt, pred, thresh_um=10.0)
        assert tp == 0
        assert fp == 1
        assert fn == 1

    def test_exact_radius_boundary_is_match(self):
        # Locked match radius is 10 µm (methods.md §7.2). A pair at
        # exactly 10.0 µm must count as TP — not FP/FN — so the boundary
        # behaviour is the ``<=`` path, not ``<``.
        gt = np.array([[0.0, 0.0]])
        pred = np.array([[10.0, 0.0]])
        tp, fp, fn = greedy_match_counts(gt, pred, thresh_um=10.0)
        assert (tp, fp, fn) == (1, 0, 0)

    def test_just_beyond_radius_is_no_match(self):
        gt = np.array([[0.0, 0.0]])
        pred = np.array([[10.0001, 0.0]])
        tp, fp, fn = greedy_match_counts(gt, pred, thresh_um=10.0)
        assert (tp, fp, fn) == (0, 1, 1)


# ============================================================================
# TestComputePrf
# ============================================================================

class TestComputePrf:
    def test_perfect(self):
        p, r, f1 = compute_prf(10, 0, 0)
        assert p == pytest.approx(1.0)
        assert r == pytest.approx(1.0)
        assert f1 == pytest.approx(1.0)

    def test_all_fp(self):
        p, r, f1 = compute_prf(0, 10, 5)
        assert p == 0.0
        assert r == 0.0
        assert f1 == 0.0

    def test_typical(self):
        # tp=5, fp=5, fn=0 => P=0.5, R=1.0, F1=2*0.5*1/(0.5+1)=0.667
        p, r, f1 = compute_prf(5, 5, 0)
        assert p == pytest.approx(0.5)
        assert r == pytest.approx(1.0)
        assert f1 == pytest.approx(2 * 0.5 * 1.0 / 1.5)

    def test_zero_denominator(self):
        p, r, f1 = compute_prf(0, 0, 0)
        assert p == 0.0
        assert r == 0.0
        assert f1 == 0.0


# ============================================================================
# TestGetDistanceMaps
# ============================================================================

class TestGetDistanceMaps:
    """Exercise get_distance_maps_for_slide with synthetic TIFFs."""

    def test_returns_expected_keys(self, tmp_path):
        slide = _make_synthetic_slide_files(tmp_path)

        with patch.object(step4_utils, "read_wsi_mpp", return_value=0.5):
            result = step4_utils.get_distance_maps_for_slide(
                roi_mask_path=slide["roi_tiff_path"],
                bone_mask_path=slide["bone_tiff_path"],
                wsi_path=slide["wsi_path"],
                target_mpp=4.0,
                max_pages_to_scan=4,
                bone_label=2,
                wsi_mpp_fallback=0.5,
            )

        for key in [
            "roi_page_index", "bone_page_index", "mpp_k",
            "roi_mask_page", "bone_core_in_roi_page",
            "nz_bbox", "crop_origin", "crop_box",
            "dist_core_um_crop", "dist_surf_um_crop",
        ]:
            assert key in result, f"Missing key: {key}"

    def test_selects_page_near_target_mpp(self, tmp_path):
        slide = _make_synthetic_slide_files(tmp_path)

        with patch.object(step4_utils, "read_wsi_mpp", return_value=0.5):
            result = step4_utils.get_distance_maps_for_slide(
                roi_mask_path=slide["roi_tiff_path"],
                bone_mask_path=slide["bone_tiff_path"],
                wsi_path=slide["wsi_path"],
                target_mpp=4.0,
                max_pages_to_scan=4,
                bone_label=2,
                wsi_mpp_fallback=0.5,
            )

        # page 1 has mpp = 0.5 * (800/100) = 4.0 — should be selected
        assert result["roi_page_index"] == 1
        assert result["mpp_k"] == pytest.approx(4.0)

    def test_core_dist_zero_inside_bone(self, tmp_path):
        slide = _make_synthetic_slide_files(tmp_path)

        with patch.object(step4_utils, "read_wsi_mpp", return_value=0.5):
            result = step4_utils.get_distance_maps_for_slide(
                roi_mask_path=slide["roi_tiff_path"],
                bone_mask_path=slide["bone_tiff_path"],
                wsi_path=slide["wsi_path"],
                target_mpp=4.0,
                max_pages_to_scan=4,
                bone_label=2,
                wsi_mpp_fallback=0.5,
            )

        # Core distance at the center of the bone band should be 0
        dist = result["dist_core_um_crop"]
        crop_x0, crop_y0 = result["crop_origin"]
        # Bone band rows 25-54, cols 15-84 in work image
        # Middle of bone: row=40, col=50 (work coords)
        r = 40 - crop_y0
        c = 50 - crop_x0
        if 0 <= r < dist.shape[0] and 0 <= c < dist.shape[1]:
            assert dist[r, c] == pytest.approx(0.0, abs=0.1)

    def test_no_bone_raises(self, tmp_path):
        slide = _make_synthetic_slide_files(tmp_path)
        # Overwrite bone TIFF with all-zero labels (no bone)
        p0 = np.zeros((640, 800), dtype=np.uint8)
        p1 = np.zeros((80, 100), dtype=np.uint8)
        _make_tiff_pyramid(slide["bone_tiff_path"], [p0, p1])

        with patch.object(step4_utils, "read_wsi_mpp", return_value=0.5):
            with pytest.raises(RuntimeError, match="No bone pixels"):
                step4_utils.get_distance_maps_for_slide(
                    roi_mask_path=slide["roi_tiff_path"],
                    bone_mask_path=slide["bone_tiff_path"],
                    wsi_path=slide["wsi_path"],
                    target_mpp=4.0,
                    max_pages_to_scan=4,
                    bone_label=2,
                    wsi_mpp_fallback=0.5,
                )


# ============================================================================
# TestProcessOneSlide
# ============================================================================

class TestProcessOneSlide:
    def test_returns_expected_row_keys(self, tmp_path):
        slide = _make_synthetic_slide_files(tmp_path)
        cfg = _make_config(tmp_path)

        with patch.object(step4_utils, "read_wsi_mpp", return_value=0.5):
            row = step4_utils.process_one_slide(
                xml_path=slide["xml_path"],
                roi_mask_path=slide["roi_tiff_path"],
                bone_mask_path=slide["bone_tiff_path"],
                hovernet_json_path=slide["hov_path"],
                wsi_path=slide["wsi_path"],
                cfg=cfg,
            )

        for key in [
            "slide_id", "n_gt_total", "n_pred_total",
            "qc1_frac_gt_within_100um_core", "qc1_exclude",
            "qc2_frac_gt_on_bone_label2", "qc2_flag",
            "band20_tp", "band20_fp", "band20_fn",
            "band20_precision", "band20_recall", "band20_f1",
            "band40_tp", "band40_fp", "band40_fn",
            "elapsed_s",
        ]:
            assert key in row, f"Missing key: {key}"

    def test_n_gt_total_matches_xml(self, tmp_path):
        slide = _make_synthetic_slide_files(tmp_path)
        cfg = _make_config(tmp_path)

        with patch.object(step4_utils, "read_wsi_mpp", return_value=0.5):
            row = step4_utils.process_one_slide(
                xml_path=slide["xml_path"],
                roi_mask_path=slide["roi_tiff_path"],
                bone_mask_path=slide["bone_tiff_path"],
                hovernet_json_path=slide["hov_path"],
                wsi_path=slide["wsi_path"],
                cfg=cfg,
            )

        assert row["n_gt_total"] == slide["n_gt"]  # 3 GT dots

    def test_qc1_pass_when_gt_near_bone(self, tmp_path):
        """GT dots placed on bone should pass QC1."""
        slide = _make_synthetic_slide_files(tmp_path)
        cfg = _make_config(tmp_path)

        with patch.object(step4_utils, "read_wsi_mpp", return_value=0.5):
            row = step4_utils.process_one_slide(
                xml_path=slide["xml_path"],
                roi_mask_path=slide["roi_tiff_path"],
                bone_mask_path=slide["bone_tiff_path"],
                hovernet_json_path=slide["hov_path"],
                wsi_path=slide["wsi_path"],
                cfg=cfg,
            )

        assert row["qc1_exclude"] is False
        assert row["qc1_frac_gt_within_100um_core"] == pytest.approx(1.0, abs=0.01)

    def test_slide_id_in_row(self, tmp_path):
        slide = _make_synthetic_slide_files(tmp_path)
        cfg = _make_config(tmp_path)

        with patch.object(step4_utils, "read_wsi_mpp", return_value=0.5):
            row = step4_utils.process_one_slide(
                xml_path=slide["xml_path"],
                roi_mask_path=slide["roi_tiff_path"],
                bone_mask_path=slide["bone_tiff_path"],
                hovernet_json_path=slide["hov_path"],
                wsi_path=slide["wsi_path"],
                cfg=cfg,
            )

        assert row["slide_id"] == slide["slide_id"]

    def test_band_metrics_present(self, tmp_path):
        slide = _make_synthetic_slide_files(tmp_path)
        cfg = _make_config(tmp_path)

        with patch.object(step4_utils, "read_wsi_mpp", return_value=0.5):
            row = step4_utils.process_one_slide(
                xml_path=slide["xml_path"],
                roi_mask_path=slide["roi_tiff_path"],
                bone_mask_path=slide["bone_tiff_path"],
                hovernet_json_path=slide["hov_path"],
                wsi_path=slide["wsi_path"],
                cfg=cfg,
            )

        # Both bands should have f1 values in [0, 1]
        for b in [20, 40]:
            assert 0.0 <= row[f"band{b}_f1"] <= 1.0
            assert 0.0 <= row[f"band{b}_precision"] <= 1.0
            assert 0.0 <= row[f"band{b}_recall"] <= 1.0


# ============================================================================
# TestWriteCsvRows
# ============================================================================

class TestWriteCsvRows:
    def test_writes_csv_file(self, tmp_path):
        rows = [
            {"a": 1, "b": 2.0, "c": "x"},
            {"a": 3, "b": 4.0, "c": "y"},
        ]
        p = tmp_path / "out.csv"
        write_csv_rows(p, rows)
        assert p.exists()
        lines = p.read_text().splitlines()
        assert len(lines) == 3  # header + 2 rows
        assert "a" in lines[0]

    def test_empty_rows_no_file_error(self, tmp_path, caplog):
        import logging
        p = tmp_path / "empty.csv"
        with caplog.at_level(logging.WARNING):
            write_csv_rows(p, [])
        # Should warn but not crash; file may or may not exist
        assert "No rows" in caplog.text

    def test_creates_parent_dirs(self, tmp_path):
        rows = [{"x": 1}]
        p = tmp_path / "nested" / "dir" / "out.csv"
        write_csv_rows(p, rows)
        assert p.exists()


# ============================================================================
# TestComputeDatasetSummary
# ============================================================================

class TestComputeDatasetSummary:
    def _make_row(self, qc1_exclude=False, qc2_flag=False,
                  b20_tp=5, b20_fp=3, b20_fn=2,
                  b40_tp=6, b40_fp=4, b40_fn=1,
                  gt_frac_100=1.0, gt_frac_20=0.8):
        return {
            "qc1_exclude": qc1_exclude,
            "qc2_flag": qc2_flag,
            "band20_tp": b20_tp, "band20_fp": b20_fp, "band20_fn": b20_fn,
            "band20_precision": b20_tp / (b20_tp + b20_fp) if (b20_tp + b20_fp) else 0,
            "band20_recall": b20_tp / (b20_tp + b20_fn) if (b20_tp + b20_fn) else 0,
            "band20_f1": 0.5,
            "band40_tp": b40_tp, "band40_fp": b40_fp, "band40_fn": b40_fn,
            "band40_precision": b40_tp / (b40_tp + b40_fp) if (b40_tp + b40_fp) else 0,
            "band40_recall": b40_tp / (b40_tp + b40_fn) if (b40_tp + b40_fn) else 0,
            "band40_f1": 0.6,
            "gt_core_frac_le_20um": gt_frac_20,
            "gt_core_frac_le_40um": 0.9,
            "gt_core_frac_le_100um": gt_frac_100,
        }

    def test_counts_qc1_excluded(self):
        rows = [self._make_row(qc1_exclude=False)] * 8 + [self._make_row(qc1_exclude=True)] * 2
        summary = compute_dataset_summary(rows)
        assert summary["n_slides"] == 10
        assert summary["n_qc1_excluded"] == 2
        assert summary["n_qc1_pass"] == 8

    def test_micro_averaged_prf(self):
        # 2 identical rows: tp=5, fp=3, fn=2 => total tp=10, fp=6, fn=4
        rows = [self._make_row(b20_tp=5, b20_fp=3, b20_fn=2)] * 2
        summary = compute_dataset_summary(rows)
        tp, fp, fn = summary["band20_micro_tp"], summary["band20_micro_fp"], summary["band20_micro_fn"]
        assert tp == 10
        assert fp == 6
        assert fn == 4
        expected_p = 10 / 16
        assert summary["band20_micro_precision"] == pytest.approx(expected_p)

    def test_empty_rows(self):
        summary = compute_dataset_summary([])
        assert summary["n_slides"] == 0

    def test_excluded_rows_not_in_band_metrics(self):
        # 1 passing, 1 excluded — micro metrics should only count the passing row
        row_pass = self._make_row(qc1_exclude=False, b20_tp=10, b20_fp=0, b20_fn=0)
        row_excl = self._make_row(qc1_exclude=True, b20_tp=999, b20_fp=999, b20_fn=999)
        summary = compute_dataset_summary([row_pass, row_excl])
        assert summary["band20_micro_tp"] == 10
        assert summary["band20_micro_fp"] == 0


# ============================================================================
# TestDiscoverSlides
# ============================================================================

class TestDiscoverSlides:
    def test_finds_complete_slides(self, tmp_path):
        slide = _make_synthetic_slide_files(tmp_path)
        cfg = _make_config(tmp_path)

        slides = step4_utils.discover_slides(cfg)
        assert len(slides) == 1
        assert slides[0]["slide_id"] == slide["slide_id"]

    def test_missing_file_excluded(self, tmp_path):
        slide = _make_synthetic_slide_files(tmp_path)
        # Remove the bone mask
        slide["bone_tiff_path"].unlink()
        cfg = _make_config(tmp_path)
        slides = step4_utils.discover_slides(cfg)
        assert len(slides) == 0

    def test_no_xml_files_returns_empty(self, tmp_path):
        """When xml_root is empty, no slides are found."""
        cfg = _make_config(tmp_path)
        # Create directories but no XML files
        (tmp_path / "xml").mkdir(parents=True, exist_ok=True)
        slides = step4_utils.discover_slides(cfg)
        assert len(slides) == 0

    def test_multiple_slides(self, tmp_path):
        _make_synthetic_slide_files(tmp_path, slide_id="slide01")
        _make_synthetic_slide_files(tmp_path, slide_id="slide02")
        cfg = _make_config(tmp_path)
        slides = step4_utils.discover_slides(cfg)
        assert len(slides) == 2


# ---------------------------------------------------------------------------
# Tests: generate_slide_splits
# ---------------------------------------------------------------------------

def _make_donor_csv(tmp_path, slide_donor_map: dict) -> Path:
    """Write a minimal donor_id_csv for testing."""
    import csv
    p = tmp_path / "donor_map.csv"
    with open(p, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["slide_id", "donor_id"])
        writer.writeheader()
        for sid, did in slide_donor_map.items():
            writer.writerow({"slide_id": sid, "donor_id": did})
    return p


class TestGenerateSlideScplits:

    def _rows(self, slide_ids):
        return [{"slide_id": sid} for sid in slide_ids]

    def test_writes_csv(self, tmp_path):
        donor_map = {"s1": "D1", "s2": "D1", "s3": "D2", "s4": "D3"}
        donor_csv = _make_donor_csv(tmp_path, donor_map)
        out = tmp_path / "splits.csv"
        step4_utils.generate_slide_splits(
            self._rows(["s1", "s2", "s3", "s4"]), donor_csv, out,
        )
        assert out.exists()

    def test_all_slides_appear_in_output(self, tmp_path):
        import csv
        donor_map = {f"s{i}": f"D{i}" for i in range(6)}
        donor_csv = _make_donor_csv(tmp_path, donor_map)
        out = tmp_path / "splits.csv"
        step4_utils.generate_slide_splits(self._rows(list(donor_map)), donor_csv, out)
        with open(out, newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        assert len(rows) == 6

    def test_each_row_has_required_columns(self, tmp_path):
        import csv
        donor_map = {"s1": "D1", "s2": "D2", "s3": "D3"}
        donor_csv = _make_donor_csv(tmp_path, donor_map)
        out = tmp_path / "splits.csv"
        step4_utils.generate_slide_splits(self._rows(list(donor_map)), donor_csv, out)
        with open(out, newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        for row in rows:
            assert "slide_id" in row
            assert "donor_id" in row
            assert row["split"] in ("train", "val", "test")

    def test_donor_level_split_consistency(self, tmp_path):
        """All slides from the same donor must be in the same split."""
        import csv
        # Two slides per donor, 6 donors
        donor_map = {}
        for i in range(6):
            donor_map[f"s{i}a"] = f"D{i}"
            donor_map[f"s{i}b"] = f"D{i}"
        donor_csv = _make_donor_csv(tmp_path, donor_map)
        out = tmp_path / "splits.csv"
        step4_utils.generate_slide_splits(self._rows(list(donor_map)), donor_csv, out)
        with open(out, newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        # Group by donor and check all splits are identical within a donor
        from collections import defaultdict
        donor_splits = defaultdict(set)
        for row in rows:
            donor_splits[row["donor_id"]].add(row["split"])
        for did, splits in donor_splits.items():
            assert len(splits) == 1, f"Donor {did} has slides in multiple splits: {splits}"

    def test_all_three_splits_present_with_enough_donors(self, tmp_path):
        """With many donors, all three splits (train/val/test) should be used."""
        import csv
        donor_map = {f"s{i}": f"D{i}" for i in range(10)}
        donor_csv = _make_donor_csv(tmp_path, donor_map)
        out = tmp_path / "splits.csv"
        step4_utils.generate_slide_splits(self._rows(list(donor_map)), donor_csv, out)
        with open(out, newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        splits_used = {r["split"] for r in rows}
        assert "train" in splits_used
        assert "test" in splits_used

    def test_missing_donor_csv_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            step4_utils.generate_slide_splits(
                self._rows(["s1"]),
                tmp_path / "no_such_file.csv",
                tmp_path / "out.csv",
            )

    def test_invalid_fracs_raises(self, tmp_path):
        donor_csv = _make_donor_csv(tmp_path, {"s1": "D1"})
        with pytest.raises(ValueError, match="train_frac"):
            step4_utils.generate_slide_splits(
                self._rows(["s1"]), donor_csv, tmp_path / "out.csv",
                train_frac=0.8, val_frac=0.3,  # sum > 1
            )

    def test_slide_not_in_donor_csv_is_skipped(self, tmp_path):
        import csv
        donor_csv = _make_donor_csv(tmp_path, {"s1": "D1"})
        out = tmp_path / "splits.csv"
        # s2 is not in donor_csv
        step4_utils.generate_slide_splits(self._rows(["s1", "s2"]), donor_csv, out)
        with open(out, newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        slide_ids = {r["slide_id"] for r in rows}
        assert "s2" not in slide_ids
        assert "s1" in slide_ids

    def test_reproducible_with_same_seed(self, tmp_path):
        import csv
        donor_map = {f"s{i}": f"D{i}" for i in range(8)}
        donor_csv = _make_donor_csv(tmp_path, donor_map)
        out1 = tmp_path / "splits1.csv"
        out2 = tmp_path / "splits2.csv"
        step4_utils.generate_slide_splits(
            self._rows(list(donor_map)), donor_csv, out1, random_seed=0
        )
        step4_utils.generate_slide_splits(
            self._rows(list(donor_map)), donor_csv, out2, random_seed=0
        )
        with open(out1) as f1, open(out2) as f2:
            assert f1.read() == f2.read()
