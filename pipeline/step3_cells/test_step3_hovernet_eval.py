"""
test_step3_hovernet_eval.py — Unit tests for step3_hovernet_eval.py

All tests use synthetic fixtures — temporary TIFF files, minimal ASAP XML
strings, minimal HoVer-Net JSON files, and a small roi_alignment.csv —
so no real data is required.

Run with:
    python -m pytest step3_cells/test_step3_hovernet_eval.py -v
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import tifffile

sys.path.insert(0, str(Path(__file__).parent))
import step3_hovernet_eval as heval


# ---------------------------------------------------------------------------
# Shared constants (mirror those in test_step3.py for fixture compatibility)
# ---------------------------------------------------------------------------

ROI_X0, ROI_Y0 = 0.0, 0.0
ROI_X1, ROI_Y1 = 400.0, 320.0

MOCK_SCALE_X  = 0.06
MOCK_MASK_MPP = 4.0          # → wsi_mpp = 0.06 × 4.0 = 0.24
BONE_BASE_MPP = 0.5
BONE_LEVEL    = 3            # 0.5 × 2³ = 4.0 µm/px
FULL_W, FULL_H = 200, 160

# ROI crop at level 3:
#   bx1 = round(400 × 0.24 / 4.0) = 24
#   by1 = round(320 × 0.24 / 4.0) = 19
CROP_W, CROP_H = 24, 19

HOVERNET_MPP = 0.24          # group pipeline default


# ---------------------------------------------------------------------------
# Synthetic fixture helpers
# ---------------------------------------------------------------------------

def _make_bone_tif(tmp_path):
    """Write a synthetic all-bone mask TIFF with 5 pyramid levels."""
    bone_path = tmp_path / "slide_A_bone.tif"
    wsi_mpp   = MOCK_SCALE_X * MOCK_MASK_MPP  # 0.24

    levels = []
    for k in range(5):
        h = max(1, FULL_H >> k)
        w = max(1, FULL_W >> k)
        data = np.zeros((h, w), dtype=np.uint8)
        bone_mpp_k = BONE_BASE_MPP * (2 ** k)
        bx1 = min(w, round(ROI_X1 * wsi_mpp / bone_mpp_k))
        by1 = min(h, round(ROI_Y1 * wsi_mpp / bone_mpp_k))
        if bx1 > 0 and by1 > 0:
            data[:by1, :bx1] = 2
        levels.append(data)

    with tifffile.TiffWriter(str(bone_path)) as tif:
        for k, lvl in enumerate(levels):
            tif.write(lvl, subfiletype=0 if k == 0 else 1)

    return bone_path


def _make_alignment_csv(tmp_path):
    """Write a minimal roi_alignment.csv for one slide."""
    csv_path = tmp_path / "roi_alignment.csv"
    fieldnames = [
        "slide_id",
        "x0_wsi", "y0_wsi", "x1_wsi", "y1_wsi",
        "x0_mask", "y0_mask", "scale_x", "scale_y",
        "mask_width", "mask_height", "mask_page_index", "mask_mpp",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow({
            "slide_id":        "slide_A",
            "x0_wsi":          ROI_X0, "y0_wsi": ROI_Y0,
            "x1_wsi":          ROI_X1, "y1_wsi": ROI_Y1,
            "x0_mask":         0.0,    "y0_mask": 0.0,
            "scale_x":         MOCK_SCALE_X,
            "scale_y":         MOCK_SCALE_X,
            "mask_width":      CROP_W,  "mask_height": CROP_H,
            "mask_page_index": 1,
            "mask_mpp":        MOCK_MASK_MPP,
        })
    return csv_path


import xml.etree.ElementTree as ET

def _make_xml(tmp_path, osteoblasts=None, osteocytes=None):
    """Write a minimal ASAP XML with dot annotations."""
    if osteoblasts is None:
        osteoblasts = [(50.0, 40.0), (100.0, 80.0)]
    if osteocytes is None:
        osteocytes  = [(150.0, 120.0)]

    xml_path = tmp_path / "slide_A.xml"
    root = ET.Element("ASAP_Annotations")
    anns = ET.SubElement(root, "Annotations")

    def add_dot(parent, x, y, group):
        ann = ET.SubElement(parent, "Annotation",
                            Type="Dot", PartOfGroup=group, Color="#F00000")
        coords = ET.SubElement(ann, "Coordinates")
        ET.SubElement(coords, "Coordinate", Order="0", X=str(x), Y=str(y))

    for x, y in osteoblasts:
        add_dot(anns, x, y, "Osteoblasts")
    for x, y in osteocytes:
        add_dot(anns, x, y, "Osteocytes")

    ET.ElementTree(root).write(str(xml_path), encoding="utf-8", xml_declaration=True)
    return xml_path


def _make_hovernet_json(tmp_path, centroids=None):
    """Write a minimal HoVer-Net JSON with given centroids."""
    if centroids is None:
        centroids = [(50.0, 40.0), (100.0, 80.0), (150.0, 120.0)]

    nuc_dict = {}
    for i, (cx, cy) in enumerate(centroids, start=1):
        nuc_dict[str(i)] = {
            "centroid": [cx, cy],
            "bbox": [[cx - 5, cy - 5], [cx + 5, cy + 5]],
            "type": 1,
        }

    json_path = tmp_path / "slide_A.json"
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump({"mag": 40, "nuc": nuc_dict}, fh)
    return json_path


# ---------------------------------------------------------------------------
# Tests: load_hovernet_json
# ---------------------------------------------------------------------------

class TestLoadHoVeRNetJson:

    def test_returns_array_of_correct_shape(self, tmp_path):
        json_path = _make_hovernet_json(tmp_path, [(1.0, 2.0), (3.0, 4.0)])
        arr = heval.load_hovernet_json(json_path)
        assert arr.shape == (2, 2)

    def test_correct_centroid_values(self, tmp_path):
        json_path = _make_hovernet_json(tmp_path, [(10.5, 20.5)])
        arr = heval.load_hovernet_json(json_path)
        assert arr[0, 0] == pytest.approx(10.5)
        assert arr[0, 1] == pytest.approx(20.5)

    def test_empty_nuc_dict_returns_empty(self, tmp_path):
        json_path = tmp_path / "empty.json"
        json_path.write_text(json.dumps({"mag": 40, "nuc": {}}))
        arr = heval.load_hovernet_json(json_path)
        assert arr.shape == (0, 2)

    def test_raises_missing_file(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            heval.load_hovernet_json(tmp_path / "no.json")

    def test_flat_format_loads_xy_keys(self, tmp_path):
        """Flat/scheduler JSON format: top-level numeric keys with x/y fields."""
        data = {
            "0": {"x": 100.0, "y": 200.0, "type": 2},
            "1": {"x": 300.0, "y": 400.0, "type": 3},
        }
        json_path = tmp_path / "flat.json"
        json_path.write_text(json.dumps(data))
        arr = heval.load_hovernet_json(json_path)
        assert arr.shape == (2, 2)
        assert arr[0, 0] == pytest.approx(100.0)
        assert arr[1, 1] == pytest.approx(400.0)

    def test_flat_format_empty_returns_empty(self, tmp_path):
        """Empty flat JSON (no numeric entries) returns (0, 2) array."""
        json_path = tmp_path / "empty_flat.json"
        json_path.write_text(json.dumps({}))
        arr = heval.load_hovernet_json(json_path)
        assert arr.shape == (0, 2)

    def test_standard_format_preferred_over_flat(self, tmp_path):
        """When both 'nuc' key and flat keys exist, standard format wins."""
        data = {
            "nuc": {"1": {"centroid": [10.0, 20.0]}},
            "0": {"x": 999.0, "y": 999.0},
        }
        json_path = tmp_path / "mixed.json"
        json_path.write_text(json.dumps(data))
        arr = heval.load_hovernet_json(json_path)
        assert arr.shape == (1, 2)
        assert arr[0, 0] == pytest.approx(10.0)


# ---------------------------------------------------------------------------
# Tests: hovernet_to_bone_coords
# ---------------------------------------------------------------------------

class TestHovernetToBoneCoords:

    # wsi_mpp = 0.24, bone_mpp = 4.0, hovernet_mpp = 0.24
    # roi_x0_wsi = roi_y0_wsi = 0 (ROI starts at WSI origin)
    # scale_roi_to_wsi = 0.24 / 0.24 = 1.0   →  wsi coords = roi coords
    # scale_wsi_to_bone = 0.24 / 4.0 = 0.06  →  bone = wsi * 0.06

    def test_origin_maps_to_origin(self):
        xy = np.array([[0.0, 0.0]], dtype=np.float32)
        out = heval.hovernet_to_bone_coords(xy, 0, 0, 0.24, 0.24, 4.0)
        assert out[0, 0] == pytest.approx(0.0)
        assert out[0, 1] == pytest.approx(0.0)

    def test_scale_correct(self):
        # roi_x=100, roi_y=200  →  wsi=100,200  →  bone=6,12
        xy = np.array([[100.0, 200.0]], dtype=np.float32)
        out = heval.hovernet_to_bone_coords(xy, 0, 0, 0.24, 0.24, 4.0)
        assert out[0, 0] == pytest.approx(6.0)
        assert out[0, 1] == pytest.approx(12.0)

    def test_roi_offset_applied(self):
        # roi origin at wsi (50, 100)
        # roi_x=0 → wsi_x=50 → bone_x = 50*0.24/4.0 = 3.0
        xy = np.array([[0.0, 0.0]], dtype=np.float32)
        out = heval.hovernet_to_bone_coords(xy, 50.0, 100.0, 0.24, 0.24, 4.0)
        assert out[0, 0] == pytest.approx(3.0)
        assert out[0, 1] == pytest.approx(6.0)

    def test_flip_xy_swaps_axes(self):
        xy = np.array([[10.0, 20.0]], dtype=np.float32)
        out_normal = heval.hovernet_to_bone_coords(xy, 0, 0, 0.24, 0.24, 4.0)
        out_flip   = heval.hovernet_to_bone_coords(xy, 0, 0, 0.24, 0.24, 4.0, flip_xy=True)
        # With flip: x and y are swapped before transform
        assert out_flip[0, 0] == pytest.approx(out_normal[0, 1])
        assert out_flip[0, 1] == pytest.approx(out_normal[0, 0])

    def test_different_spacing(self):
        # hovernet_mpp=0.5 instead of 0.24 → different scale
        xy = np.array([[100.0, 0.0]], dtype=np.float32)
        out = heval.hovernet_to_bone_coords(xy, 0, 0, 0.5, 0.24, 4.0)
        # wsi_x = 100 * (0.5/0.24); bone_x = wsi_x * (0.24/4.0) = 100 * 0.5/4.0 = 12.5
        assert out[0, 0] == pytest.approx(12.5)


# ---------------------------------------------------------------------------
# Tests: match_nuclei
# ---------------------------------------------------------------------------

class TestMatchNuclei:

    def test_perfect_match(self):
        """Identical GT and pred arrays → all TP, no FP or FN."""
        xy = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]], dtype=np.float32)
        tp, fp, fn = heval.match_nuclei(xy, xy, match_radius_px=1.0)
        assert tp == 3
        assert fp == 0
        assert fn == 0

    def test_all_miss(self):
        """Pred far from GT → TP=0, FP=n_pred, FN=n_gt."""
        pred = np.array([[100.0, 100.0]], dtype=np.float32)
        gt   = np.array([[0.0,   0.0  ]], dtype=np.float32)
        tp, fp, fn = heval.match_nuclei(pred, gt, match_radius_px=1.0)
        assert tp == 0
        assert fp == 1
        assert fn == 1

    def test_empty_pred(self):
        """No predictions → TP=0, FP=0, FN=n_gt."""
        gt = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
        tp, fp, fn = heval.match_nuclei(np.empty((0, 2), dtype=np.float32), gt, 1.0)
        assert tp == 0 and fp == 0 and fn == 2

    def test_empty_gt(self):
        """No GT → TP=0, FP=n_pred, FN=0."""
        pred = np.array([[1.0, 2.0]], dtype=np.float32)
        tp, fp, fn = heval.match_nuclei(pred, np.empty((0, 2), dtype=np.float32), 1.0)
        assert tp == 0 and fp == 1 and fn == 0

    def test_one_pred_matches_only_one_gt(self):
        """A single pred close to two GT nuclei should match only one."""
        pred = np.array([[0.5, 0.0]], dtype=np.float32)
        gt   = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.float32)
        tp, fp, fn = heval.match_nuclei(pred, gt, match_radius_px=2.0)
        assert tp == 1 and fp == 0 and fn == 1

    def test_tp_plus_fn_equals_n_gt(self):
        pred = np.random.default_rng(0).random((5, 2)).astype(np.float32) * 10
        gt   = np.random.default_rng(1).random((8, 2)).astype(np.float32) * 10
        tp, fp, fn = heval.match_nuclei(pred, gt, match_radius_px=1.5)
        assert tp + fn == len(gt)

    def test_tp_plus_fp_leq_n_pred(self):
        """Matched pred count can be at most n_pred."""
        pred = np.random.default_rng(2).random((6, 2)).astype(np.float32) * 10
        gt   = np.random.default_rng(3).random((4, 2)).astype(np.float32) * 10
        tp, fp, fn = heval.match_nuclei(pred, gt, match_radius_px=2.0)
        assert tp + fp == len(pred)


# ---------------------------------------------------------------------------
# Tests: detection_metrics
# ---------------------------------------------------------------------------

class TestDetectionMetrics:

    def test_perfect(self):
        m = heval.detection_metrics(10, 0, 0)
        assert m["precision"] == pytest.approx(1.0)
        assert m["recall"]    == pytest.approx(1.0)
        assert m["f1"]        == pytest.approx(1.0)

    def test_zero_tp(self):
        m = heval.detection_metrics(0, 5, 5)
        assert m["precision"] == pytest.approx(0.0)
        assert m["recall"]    == pytest.approx(0.0)
        assert m["f1"]        == pytest.approx(0.0)

    def test_no_pred(self):
        """TP=0, FP=0 → precision undefined (NaN), recall=0."""
        m = heval.detection_metrics(0, 0, 3)
        assert np.isnan(m["precision"])
        assert m["recall"] == pytest.approx(0.0)

    def test_f1_harmonic_mean(self):
        # precision = 0.5, recall = 1.0 → F1 = 2*0.5*1/(0.5+1) = 2/3
        m = heval.detection_metrics(5, 5, 0)
        assert m["f1"] == pytest.approx(2 / 3, rel=1e-5)


# ---------------------------------------------------------------------------
# Tests: evaluate_slide (integration)
# ---------------------------------------------------------------------------

class TestEvaluateSlide:

    @pytest.fixture
    def inputs(self, tmp_path):
        """Fixtures for a well-aligned scenario: HoverNet coords = GT coords."""
        xml_path  = _make_xml(tmp_path,
                              osteoblasts=[(50.0, 40.0), (100.0, 80.0)],
                              osteocytes=[(150.0, 120.0)])
        bone_path = _make_bone_tif(tmp_path)
        csv_path  = _make_alignment_csv(tmp_path)
        from step3_utils import load_roi_alignment
        alignment = load_roi_alignment(csv_path)["slide_A"]

        # HoverNet centroids identical to GT (in ROI-local = WSI space since
        # roi_origin = (0,0) and hovernet_mpp = wsi_mpp = 0.24)
        json_path = _make_hovernet_json(
            tmp_path,
            centroids=[(50.0, 40.0), (100.0, 80.0), (150.0, 120.0)],
        )
        return xml_path, bone_path, json_path, alignment

    def test_returns_dict(self, inputs):
        xml_path, bone_path, json_path, alignment = inputs
        record = heval.evaluate_slide(
            "slide_A", json_path, xml_path, bone_path, alignment,
            bone_base_mpp=BONE_BASE_MPP,
        )
        assert isinstance(record, dict)

    def test_required_keys_present(self, inputs):
        xml_path, bone_path, json_path, alignment = inputs
        record = heval.evaluate_slide(
            "slide_A", json_path, xml_path, bone_path, alignment,
            bone_base_mpp=BONE_BASE_MPP,
        )
        for k in ("slide_id", "n_pred", "n_gt_in_band", "tp", "fp", "fn",
                  "precision", "recall", "f1"):
            assert k in record, f"missing key: {k}"

    def test_perfect_alignment_gives_high_tp(self, inputs):
        """When pred == GT and all on bone, TP should equal n_gt_in_band."""
        xml_path, bone_path, json_path, alignment = inputs
        record = heval.evaluate_slide(
            "slide_A", json_path, xml_path, bone_path, alignment,
            bone_base_mpp=BONE_BASE_MPP,
            hovernet_mpp=HOVERNET_MPP,
            bone_band_um=100.0,   # wide band to include all
            match_radius_um=10.0,   # production lock
        )
        assert record["tp"] == record["n_gt_in_band"]
        assert record["fn"] == 0

    def test_add_roi_offset_false_with_wsi_coords(self, tmp_path):
        """With add_roi_offset=False and hovernet_mpp=None (auto wsi_mpp),
        flat-format JSON coords in WSI space should match GT correctly."""
        # GT annotations at (50, 40) and (100, 80) in WSI space
        xml_path  = _make_xml(tmp_path,
                              osteoblasts=[(50.0, 40.0), (100.0, 80.0)],
                              osteocytes=[])
        bone_path = _make_bone_tif(tmp_path)
        csv_path  = _make_alignment_csv(tmp_path)
        from step3_utils import load_roi_alignment
        alignment = load_roi_alignment(csv_path)["slide_A"]

        # Flat-format JSON: coords already in WSI space (same as GT)
        data = {
            "0": {"x": 50.0, "y": 40.0, "type": 2},
            "1": {"x": 100.0, "y": 80.0, "type": 2},
        }
        json_path = tmp_path / "slide_A.json"
        json_path.write_text(json.dumps(data))

        record = heval.evaluate_slide(
            "slide_A", json_path, xml_path, bone_path, alignment,
            bone_base_mpp=BONE_BASE_MPP,
            hovernet_mpp=None,          # auto-derive from wsi_mpp
            add_roi_offset=False,       # coords are in WSI space
            bone_band_um=100.0,
            match_radius_um=10.0,   # production lock
        )
        # With ROI origin at (0,0) and wsi_mpp matching, should get perfect match
        assert record["tp"] == record["n_gt_in_band"]
        assert record["fn"] == 0

    def test_mismatch_gives_zero_tp(self, tmp_path):
        """Predictions offset far from GT → TP = 0."""
        xml_path  = _make_xml(tmp_path,
                              osteoblasts=[(50.0, 40.0)],
                              osteocytes=[])
        bone_path = _make_bone_tif(tmp_path)
        csv_path  = _make_alignment_csv(tmp_path)
        from step3_utils import load_roi_alignment
        alignment = load_roi_alignment(csv_path)["slide_A"]

        # Predictions placed far away from GT (still inside ROI crop on bone)
        json_path = _make_hovernet_json(
            tmp_path,
            centroids=[(3000.0, 3000.0)],  # way outside ROI
        )
        record = heval.evaluate_slide(
            "slide_A", json_path, xml_path, bone_path, alignment,
            bone_base_mpp=BONE_BASE_MPP,
            hovernet_mpp=HOVERNET_MPP,
            bone_band_um=100.0,
            match_radius_um=10.0,   # production lock
        )
        assert record["tp"] == 0


# ---------------------------------------------------------------------------
# Tests: coordinate_grid_search
# ---------------------------------------------------------------------------

class TestCoordinateGridSearch:

    def test_returns_list(self, tmp_path):
        xml_path  = _make_xml(tmp_path)
        bone_path = _make_bone_tif(tmp_path)
        json_path = _make_hovernet_json(tmp_path)
        csv_path  = _make_alignment_csv(tmp_path)
        from step3_utils import load_roi_alignment
        alignment = load_roi_alignment(csv_path)["slide_A"]

        results = heval.coordinate_grid_search(
            "slide_A", json_path, xml_path, bone_path, alignment,
            bone_base_mpp=BONE_BASE_MPP,
            hovernet_mpp_candidates=(0.24,),
            flip_xy_candidates=(False,),
            add_roi_offset_candidates=(True,),
        )
        assert isinstance(results, list)
        assert len(results) == 1

    def test_result_count_equals_product_of_candidates(self, tmp_path):
        xml_path  = _make_xml(tmp_path)
        bone_path = _make_bone_tif(tmp_path)
        json_path = _make_hovernet_json(tmp_path)
        csv_path  = _make_alignment_csv(tmp_path)
        from step3_utils import load_roi_alignment
        alignment = load_roi_alignment(csv_path)["slide_A"]

        results = heval.coordinate_grid_search(
            "slide_A", json_path, xml_path, bone_path, alignment,
            bone_base_mpp=BONE_BASE_MPP,
            hovernet_mpp_candidates=(0.24, 0.5),
            flip_xy_candidates=(False, True),
            add_roi_offset_candidates=(True, False),
        )
        assert len(results) == 2 * 2 * 2

    def test_results_sorted_by_f1_descending(self, tmp_path):
        xml_path  = _make_xml(tmp_path)
        bone_path = _make_bone_tif(tmp_path)
        json_path = _make_hovernet_json(tmp_path)
        csv_path  = _make_alignment_csv(tmp_path)
        from step3_utils import load_roi_alignment
        alignment = load_roi_alignment(csv_path)["slide_A"]

        results = heval.coordinate_grid_search(
            "slide_A", json_path, xml_path, bone_path, alignment,
            bone_base_mpp=BONE_BASE_MPP,
            hovernet_mpp_candidates=(0.24, 0.5),
            flip_xy_candidates=(False, True),
            add_roi_offset_candidates=(True, False),
        )
        f1_values = [r["f1"] for r in results if not np.isnan(r["f1"])]
        assert f1_values == sorted(f1_values, reverse=True)

    def test_correct_alignment_appears_in_results(self, tmp_path):
        """The combination (0.24, flip=False, offset=True) should give TP > 0
        when GT and HoverNet centroids are identical."""
        obs = [(50.0, 40.0), (100.0, 80.0)]
        xml_path  = _make_xml(tmp_path, osteoblasts=obs, osteocytes=[])
        bone_path = _make_bone_tif(tmp_path)
        json_path = _make_hovernet_json(tmp_path, centroids=obs)
        csv_path  = _make_alignment_csv(tmp_path)
        from step3_utils import load_roi_alignment
        alignment = load_roi_alignment(csv_path)["slide_A"]

        results = heval.coordinate_grid_search(
            "slide_A", json_path, xml_path, bone_path, alignment,
            bone_base_mpp=BONE_BASE_MPP,
            bone_band_um=100.0,
            match_radius_um=10.0,   # production lock
            hovernet_mpp_candidates=(0.24,),
            flip_xy_candidates=(False,),
            add_roi_offset_candidates=(True,),
        )
        assert results[0]["tp"] > 0

    def test_original_format_wsi_coords_path(self, tmp_path):
        """Regression guard for the osteovision-celldetect:v1.2 original-format
        path: centroids written by the public HoVer-Net repo are already in
        WSI level-0 pixel space, [x, y] order.  Correct alignment is therefore
        hovernet_mpp=wsi_mpp (0.24), flip_xy=False, add_roi_offset=False.

        This guards against the 2026-04-08-b style regression where an [x, y]
        vs [y, x] or offset-handling mistake produced n_pred=0 in production
        on 32 slides while the existing flat/offset=True test still passed.
        """
        obs = [(50.0, 40.0), (100.0, 80.0)]
        ocy = [(150.0, 120.0)]
        xml_path  = _make_xml(tmp_path, osteoblasts=obs, osteocytes=ocy)
        bone_path = _make_bone_tif(tmp_path)
        # Standard HoVer-Net JSON with centroids in WSI level-0 pixel space.
        # Since ROI origin = (0, 0) and hovernet_mpp = wsi_mpp, these WSI
        # coordinates equal the ROI-local coordinates numerically — but the
        # semantic being exercised is the original-format / offset=False path.
        json_path = _make_hovernet_json(tmp_path, centroids=obs + ocy)
        csv_path  = _make_alignment_csv(tmp_path)
        from step3_utils import load_roi_alignment
        alignment = load_roi_alignment(csv_path)["slide_A"]

        results = heval.coordinate_grid_search(
            "slide_A", json_path, xml_path, bone_path, alignment,
            bone_base_mpp=BONE_BASE_MPP,
            bone_band_um=100.0,
            match_radius_um=10.0,
            hovernet_mpp_candidates=(HOVERNET_MPP,),   # 0.24 == wsi_mpp
            flip_xy_candidates=(False,),
            add_roi_offset_candidates=(False,),        # original-format path
        )
        assert len(results) == 1
        top = results[0]
        # Locked parameters for the original-format HoVer-Net path
        assert top["hovernet_mpp"] == pytest.approx(HOVERNET_MPP)
        assert top["flip_xy"] is False
        assert top["add_roi_offset"] is False
        # Regression guards: matched count must be positive (catches n_pred=0)
        assert top["n_pred_in_band"] > 0
        assert top["tp"] > 0
        assert top["tp"] == top["n_gt_in_band"]


# ---------------------------------------------------------------------------
# Tests: discover_slides
# ---------------------------------------------------------------------------

class TestDiscoverSlides:

    def _setup(self, tmp_path):
        _make_xml(tmp_path)
        _make_bone_tif(tmp_path)
        _make_hovernet_json(tmp_path)
        csv_path  = _make_alignment_csv(tmp_path)
        from step3_utils import load_roi_alignment
        alignment = load_roi_alignment(csv_path)
        return alignment

    def test_finds_ready_slide(self, tmp_path):
        alignment = self._setup(tmp_path)
        slides = heval.discover_slides(tmp_path, tmp_path, tmp_path, alignment)
        assert len(slides) == 1
        assert slides[0]["slide_id"] == "slide_A"

    def test_skips_missing_json(self, tmp_path):
        _make_xml(tmp_path)
        _make_bone_tif(tmp_path)
        csv_path  = _make_alignment_csv(tmp_path)
        from step3_utils import load_roi_alignment
        alignment = load_roi_alignment(csv_path)
        slides = heval.discover_slides(
            tmp_path, tmp_path, tmp_path / "no_jsons", alignment
        )
        assert len(slides) == 0

    def test_skips_slide_not_in_alignment(self, tmp_path):
        _make_xml(tmp_path)
        _make_bone_tif(tmp_path)
        _make_hovernet_json(tmp_path)
        slides = heval.discover_slides(tmp_path, tmp_path, tmp_path, {})
        assert len(slides) == 0

    def test_result_has_json_path_key(self, tmp_path):
        alignment = self._setup(tmp_path)
        slides = heval.discover_slides(tmp_path, tmp_path, tmp_path, alignment)
        assert "json_path" in slides[0]
