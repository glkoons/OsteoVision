"""
test_step3.py — Unit tests for Step 3: GT Nucleus Distance Mapping

All tests use synthetic fixtures — temporary TIFF files, minimal ASAP XML
strings, and a small roi_alignment.csv — so no real data is required.

Run with:
    python -m pytest step3_cells/test_step3.py -v
"""

import csv
import sys
from pathlib import Path
from xml.etree.ElementTree import tostring
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import tifffile
import yaml

sys.path.insert(0, str(Path(__file__).parent))
import step3_utils

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# WSI ROI rectangle (level-0 pixel coords).
# Starting at the WSI origin keeps bone-mask coordinates small and easy to reason about.
ROI_X0, ROI_Y0 = 0.0, 0.0
ROI_X1, ROI_Y1 = 400.0, 320.0   # 400 × 320 WSI pixels

MOCK_SCALE_X  = 0.06    # mask pixels per WSI pixel = wsi_mpp / mask_mpp
MOCK_SCALE_Y  = 0.06
MOCK_MASK_MPP = 4.0     # µm/px for the ROI mask  → wsi_mpp = 0.06 × 4.0 = 0.24
MOCK_X0_MASK  = 0.0
MOCK_Y0_MASK  = 0.0

BONE_BASE_MPP = 0.5     # level-0 resolution of bone mask TIFFs

# Bone mask level selected for target_mpp=4.0:
#   level 3 → 0.5 × 2³ = 4.0 µm/px  (exact match)
BONE_LEVEL = 3

# ROI crop in bone mask level-3 pixel space:
#   wsi_mpp = 0.24, bone_mpp_3 = 4.0
#   bx1 = round(400 × 0.24 / 4.0) = round(24.0) = 24
#   by1 = round(320 × 0.24 / 4.0) = round(19.2) = 19
CROP_W, CROP_H = 24, 19

# Full bone mask size at level 0.
# Level 3 (÷8): 200//8=25 ≥ CROP_W=24, 160//8=20 ≥ CROP_H=19  ✓
FULL_W, FULL_H = 200, 160


# ---------------------------------------------------------------------------
# Helpers: synthetic fixtures
# ---------------------------------------------------------------------------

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
            "x0_wsi":          ROI_X0,
            "y0_wsi":          ROI_Y0,
            "x1_wsi":          ROI_X1,
            "y1_wsi":          ROI_Y1,
            "x0_mask":         MOCK_X0_MASK,
            "y0_mask":         MOCK_Y0_MASK,
            "scale_x":         MOCK_SCALE_X,
            "scale_y":         MOCK_SCALE_Y,
            "mask_width":      CROP_W,
            "mask_height":     CROP_H,
            "mask_page_index": 1,
            "mask_mpp":        MOCK_MASK_MPP,
        })
    return csv_path


def _make_bone_tif(tmp_path, bone_label_region=None):
    """Write a synthetic bone mask TIFF with 5 pyramid levels.

    The ROI (defined by ROI_X0/Y0/X1/Y1) starts at the WSI origin, so the
    bone crop at each level starts at pixel (0, 0).  By default the entire
    crop region is filled with bone (label 2).

    Pass bone_label_region=(row_slice, col_slice) to restrict the bone
    pixels at level BONE_LEVEL to a specific sub-region.
    """
    bone_path = tmp_path / "slide_A_bone.tif"
    bone_path.parent.mkdir(parents=True, exist_ok=True)

    wsi_mpp = MOCK_SCALE_X * MOCK_MASK_MPP  # 0.06 × 4.0 = 0.24

    levels = []
    for k in range(5):
        h = max(1, FULL_H >> k)
        w = max(1, FULL_W >> k)
        data = np.zeros((h, w), dtype=np.uint8)

        # Fill the ROI crop region with bone at this level
        bone_mpp_k = BONE_BASE_MPP * (2 ** k)
        bx1 = min(w, round(ROI_X1 * wsi_mpp / bone_mpp_k))
        by1 = min(h, round(ROI_Y1 * wsi_mpp / bone_mpp_k))
        if bx1 > 0 and by1 > 0:
            data[:by1, :bx1] = 2

        # Override bone region at BONE_LEVEL if requested
        if k == BONE_LEVEL and bone_label_region is not None:
            data[:] = 0
            rs, cs = bone_label_region
            data[rs, cs] = 2

        levels.append(data)

    with tifffile.TiffWriter(str(bone_path)) as tif:
        for k, lvl in enumerate(levels):
            tif.write(lvl, subfiletype=0 if k == 0 else 1)

    return bone_path, levels[BONE_LEVEL]


def _make_xml(tmp_path, osteoblasts=None, osteocytes=None):
    """Write a minimal ASAP XML with dot annotations."""
    if osteoblasts is None:
        # Two osteoblasts inside the ROI [0,400]×[0,320]
        osteoblasts = [(100.0, 80.0), (200.0, 160.0)]
    if osteocytes is None:
        osteocytes = [(300.0, 240.0)]

    xml_path = tmp_path / "slide_A.xml"

    root = ET.Element("ASAP_Annotations")
    anns = ET.SubElement(root, "Annotations")

    def add_dot(parent, x, y, group):
        ann = ET.SubElement(parent, "Annotation",
                            Type="Dot", PartOfGroup=group, Color="#000000")
        coords = ET.SubElement(ann, "Coordinates")
        ET.SubElement(coords, "Coordinate",
                      Order="0", X=str(x), Y=str(y))

    # Add ROI rectangle (should be ignored by parse_cell_annotations)
    roi = ET.SubElement(anns, "Annotation",
                        Type="Rectangle", PartOfGroup="roi", Color="#000000")
    rc = ET.SubElement(roi, "Coordinates")
    for order, (x, y) in enumerate([(ROI_X0, ROI_Y0), (ROI_X1, ROI_Y0),
                                    (ROI_X1, ROI_Y1), (ROI_X0, ROI_Y1)]):
        ET.SubElement(rc, "Coordinate", Order=str(order), X=str(x), Y=str(y))

    for x, y in osteoblasts:
        add_dot(anns, x, y, "Osteoblasts")
    for x, y in osteocytes:
        add_dot(anns, x, y, "Osteocytes")

    tree = ET.ElementTree(root)
    tree.write(str(xml_path), encoding="utf-8", xml_declaration=True)
    return xml_path


# ---------------------------------------------------------------------------
# Tests: load_config
# ---------------------------------------------------------------------------

class TestLoadConfig:

    def _write(self, tmp_path, cfg):
        p = tmp_path / "config.yaml"
        p.write_text(yaml.dump(cfg), encoding="utf-8")
        return p

    def test_loads_valid_config(self, tmp_path):
        cfg = {
            "xml_root": "/x", "bone_root": "/b",
            "roi_alignment_csv": "/r.csv",
            "output_dir": "/o",
        }
        config = step3_utils.load_config(self._write(tmp_path, cfg))
        assert config["xml_root"] == "/x"

    def test_raises_missing_file(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            step3_utils.load_config(tmp_path / "no.yaml")

    def test_raises_missing_key(self, tmp_path):
        cfg = {"xml_root": "/x", "bone_root": "/b"}
        with pytest.raises(ValueError, match="missing required keys"):
            step3_utils.load_config(self._write(tmp_path, cfg))


# ---------------------------------------------------------------------------
# Tests: load_roi_alignment
# ---------------------------------------------------------------------------

class TestLoadRoiAlignment:

    def test_loads_all_slides(self, tmp_path):
        csv_path = _make_alignment_csv(tmp_path)
        alignment = step3_utils.load_roi_alignment(csv_path)
        assert "slide_A" in alignment

    def test_numeric_fields_cast(self, tmp_path):
        csv_path = _make_alignment_csv(tmp_path)
        alignment = step3_utils.load_roi_alignment(csv_path)
        row = alignment["slide_A"]
        assert isinstance(row["x0_wsi"], float)
        assert isinstance(row["scale_x"], float)
        assert isinstance(row["mask_page_index"], int)

    def test_raises_missing_file(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            step3_utils.load_roi_alignment(tmp_path / "no.csv")


# ---------------------------------------------------------------------------
# Tests: parse_cell_annotations
# ---------------------------------------------------------------------------

class TestParseCellAnnotations:

    def test_parses_osteoblasts(self, tmp_path):
        xml_path = _make_xml(tmp_path, osteoblasts=[(10.0, 20.0), (30.0, 40.0)])
        anns = step3_utils.parse_cell_annotations(xml_path)
        assert len(anns["osteoblasts"]) == 2

    def test_parses_osteocytes(self, tmp_path):
        xml_path = _make_xml(tmp_path, osteocytes=[(50.0, 60.0)])
        anns = step3_utils.parse_cell_annotations(xml_path)
        assert len(anns["osteocytes"]) == 1

    def test_correct_coordinates(self, tmp_path):
        xml_path = _make_xml(tmp_path,
                             osteoblasts=[(123.4, 567.8)],
                             osteocytes=[])
        anns = step3_utils.parse_cell_annotations(xml_path)
        x, y = anns["osteoblasts"][0]
        assert x == pytest.approx(123.4)
        assert y == pytest.approx(567.8)

    def test_rectangle_roi_not_parsed_as_dot(self, tmp_path):
        xml_path = _make_xml(tmp_path, osteoblasts=[], osteocytes=[])
        anns = step3_utils.parse_cell_annotations(xml_path)
        assert anns["osteoblasts"] == []
        assert anns["osteocytes"] == []

    def test_case_insensitive_osteoblast(self, tmp_path):
        """Group name 'osteoblast' (singular) should also match."""
        xml_path = tmp_path / "slide.xml"
        root = ET.Element("ASAP_Annotations")
        anns = ET.SubElement(root, "Annotations")
        ann = ET.SubElement(anns, "Annotation",
                            Type="Dot", PartOfGroup="osteoblast")
        c = ET.SubElement(ann, "Coordinates")
        ET.SubElement(c, "Coordinate", Order="0", X="1.0", Y="2.0")
        ET.ElementTree(root).write(str(xml_path))
        result = step3_utils.parse_cell_annotations(xml_path)
        assert len(result["osteoblasts"]) == 1

    def test_raises_missing_file(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            step3_utils.parse_cell_annotations(tmp_path / "no.xml")


# ---------------------------------------------------------------------------
# Tests: get_bone_level_mpp
# ---------------------------------------------------------------------------

class TestGetBoneLevelMpp:

    def test_level_0(self):
        assert step3_utils.get_bone_level_mpp(0.5, 0) == pytest.approx(0.5)

    def test_level_1(self):
        assert step3_utils.get_bone_level_mpp(0.5, 1) == pytest.approx(1.0)

    def test_level_3(self):
        assert step3_utils.get_bone_level_mpp(0.5, 3) == pytest.approx(4.0)

    def test_level_8(self):
        assert step3_utils.get_bone_level_mpp(0.5, 8) == pytest.approx(128.0)


# ---------------------------------------------------------------------------
# Tests: select_bone_mask_level
# ---------------------------------------------------------------------------

class TestSelectBoneMaskLevel:

    def test_selects_closest_level(self, tmp_path):
        bone_path, _ = _make_bone_tif(tmp_path)
        # 5 levels: 0.5, 1.0, 2.0, 4.0, 8.0 µm/px
        # target 4.0 → level 3 (exact match)
        level, mpp = step3_utils.select_bone_mask_level(bone_path, BONE_BASE_MPP, 4.0)
        assert level == BONE_LEVEL
        assert mpp == pytest.approx(4.0)

    def test_selects_coarsest_for_large_target(self, tmp_path):
        bone_path, _ = _make_bone_tif(tmp_path)
        level, _ = step3_utils.select_bone_mask_level(bone_path, BONE_BASE_MPP, 999.0)
        assert level == 4  # coarsest of 5 levels

    def test_selects_finest_for_small_target(self, tmp_path):
        bone_path, _ = _make_bone_tif(tmp_path)
        level, _ = step3_utils.select_bone_mask_level(bone_path, BONE_BASE_MPP, 0.1)
        assert level == 0


# ---------------------------------------------------------------------------
# Tests: read_bone_mask_level
# ---------------------------------------------------------------------------

class TestReadBoneMaskLevel:

    def test_reads_correct_level(self, tmp_path):
        bone_path, level3_data = _make_bone_tif(tmp_path)
        data = step3_utils.read_bone_mask_level(bone_path, BONE_LEVEL)
        # Shape should match the expected level-3 size (FULL_H//8 × FULL_W//8)
        assert data.ndim == 2

    def test_contains_bone_label(self, tmp_path):
        bone_path, _ = _make_bone_tif(tmp_path)
        data = step3_utils.read_bone_mask_level(bone_path, BONE_LEVEL)
        assert 2 in np.unique(data)

    def test_raises_for_out_of_range_level(self, tmp_path):
        bone_path, _ = _make_bone_tif(tmp_path)
        with pytest.raises(IndexError):
            step3_utils.read_bone_mask_level(bone_path, 99)


# ---------------------------------------------------------------------------
# Tests: derive_wsi_mpp
# ---------------------------------------------------------------------------

class TestDeriveWsiMpp:

    def test_correct_value(self, tmp_path):
        csv_path = _make_alignment_csv(tmp_path)
        alignment = step3_utils.load_roi_alignment(csv_path)
        wsi_mpp = step3_utils.derive_wsi_mpp(alignment["slide_A"])
        # scale_x=0.06, mask_mpp=4.0 → wsi_mpp = 0.24
        assert wsi_mpp == pytest.approx(0.24)


# ---------------------------------------------------------------------------
# Tests: wsi_to_bone_coords
# ---------------------------------------------------------------------------

class TestWsiToBoneCoords:

    def test_origin_maps_to_origin(self):
        x, y = step3_utils.wsi_to_bone_coords(0.0, 0.0, wsi_mpp=0.24, bone_mpp=4.0)
        assert x == 0 and y == 0

    def test_scale_applied(self):
        # wsi_mpp/bone_mpp = 0.24/4.0 = 0.06  → x_wsi=100 → x_bone=6
        x, y = step3_utils.wsi_to_bone_coords(100.0, 200.0, wsi_mpp=0.24, bone_mpp=4.0)
        assert x == 6
        assert y == 12

    def test_rounding(self):
        # x_wsi=1001 → x_bone = round(1001 × 0.06) = round(60.06) = 60
        x, _ = step3_utils.wsi_to_bone_coords(1001.0, 0.0, wsi_mpp=0.24, bone_mpp=4.0)
        assert x == 60


# ---------------------------------------------------------------------------
# Tests: compute_slide_stats
# ---------------------------------------------------------------------------

class TestComputeSlideStats:
    """Integration tests for the per-slide distance computation."""

    @pytest.fixture
    def slide_inputs(self, tmp_path):
        """Create a minimal but realistic set of inputs for one slide."""
        xml_path  = _make_xml(tmp_path)
        bone_path, _ = _make_bone_tif(tmp_path)
        csv_path  = _make_alignment_csv(tmp_path)
        alignment = step3_utils.load_roi_alignment(csv_path)
        return xml_path, bone_path, alignment["slide_A"]

    def test_returns_dict(self, slide_inputs):
        xml_path, bone_path, alignment = slide_inputs
        record = step3_utils.compute_slide_stats(
            "slide_A", xml_path, bone_path, alignment,
            bone_base_mpp=BONE_BASE_MPP,
        )
        assert isinstance(record, dict)

    def test_required_keys_present(self, slide_inputs):
        xml_path, bone_path, alignment = slide_inputs
        record = step3_utils.compute_slide_stats(
            "slide_A", xml_path, bone_path, alignment,
            bone_base_mpp=BONE_BASE_MPP,
        )
        for key in ("slide_id", "n_ob", "n_ocy", "n_total",
                    "bone_area_mm2", "qc1_pass", "frac_within_100um"):
            assert key in record, f"missing key: {key}"

    def test_cell_counts_match_xml(self, tmp_path):
        """n_ob and n_ocy should reflect the number of annotations in the XML."""
        xml_path  = _make_xml(tmp_path,
                              osteoblasts=[(1100.0, 2100.0), (1200.0, 2200.0)],
                              osteocytes=[(1300.0, 2300.0)])
        bone_path, _ = _make_bone_tif(tmp_path)
        csv_path  = _make_alignment_csv(tmp_path)
        alignment = step3_utils.load_roi_alignment(csv_path)["slide_A"]

        record = step3_utils.compute_slide_stats(
            "slide_A", xml_path, bone_path, alignment,
            bone_base_mpp=BONE_BASE_MPP,
        )
        assert record["n_ob"]  == 2
        assert record["n_ocy"] == 1
        assert record["n_total"] == 3

    def test_cells_on_bone_have_zero_distance(self, tmp_path):
        """Cells that land on a bone pixel should get distance = 0 µm."""
        # Place bone everywhere in the crop — all cells should have distance 0
        bone_path, _ = _make_bone_tif(tmp_path)  # crop is already all-bone
        xml_path = _make_xml(tmp_path,
                             osteoblasts=[(50.0, 40.0)],   # well inside ROI, on bone
                             osteocytes=[])
        csv_path  = _make_alignment_csv(tmp_path)
        alignment = step3_utils.load_roi_alignment(csv_path)["slide_A"]

        record = step3_utils.compute_slide_stats(
            "slide_A", xml_path, bone_path, alignment,
            bone_base_mpp=BONE_BASE_MPP,
        )
        assert record["dist_ob_p50_um"] == 0.0

    def test_qc1_passes_when_all_cells_near_bone(self, tmp_path):
        """All cells on bone → 100% within 100 µm → qc1_pass = True."""
        bone_path, _ = _make_bone_tif(tmp_path)
        xml_path = _make_xml(tmp_path)
        csv_path  = _make_alignment_csv(tmp_path)
        alignment = step3_utils.load_roi_alignment(csv_path)["slide_A"]

        record = step3_utils.compute_slide_stats(
            "slide_A", xml_path, bone_path, alignment,
            bone_base_mpp=BONE_BASE_MPP, qc1_min_fraction=0.8,
        )
        assert record["qc1_pass"] is True

    def test_bone_area_positive(self, slide_inputs):
        xml_path, bone_path, alignment = slide_inputs
        record = step3_utils.compute_slide_stats(
            "slide_A", xml_path, bone_path, alignment,
            bone_base_mpp=BONE_BASE_MPP,
        )
        assert record["bone_area_mm2"] > 0.0

    def test_band_count_leq_total(self, slide_inputs):
        """Cells within any band cannot exceed the total cell count."""
        xml_path, bone_path, alignment = slide_inputs
        record = step3_utils.compute_slide_stats(
            "slide_A", xml_path, bone_path, alignment,
            bone_base_mpp=BONE_BASE_MPP, distance_bands_um=(20, 40),
        )
        assert record["n_ob_within_20um"] <= record["n_ob"]
        assert record["n_ob_within_40um"] <= record["n_ob"]
        assert record["n_ocy_within_20um"] <= record["n_ocy"]

    def test_inner_band_leq_outer_band(self, slide_inputs):
        """Cells within 20 µm ≤ cells within 40 µm (every inner band ≤ outer)."""
        xml_path, bone_path, alignment = slide_inputs
        record = step3_utils.compute_slide_stats(
            "slide_A", xml_path, bone_path, alignment,
            bone_base_mpp=BONE_BASE_MPP, distance_bands_um=(20, 40),
        )
        assert record["n_ob_within_20um"]    <= record["n_ob_within_40um"]
        assert record["n_total_within_20um"] <= record["n_total_within_40um"]

    def test_qc1_fails_when_cells_far_from_bone(self, tmp_path):
        """If bone only covers the far edge and cells are near the origin, QC1 fails."""
        # Bone restricted to the rightmost 4 columns of the crop (cols 20–23)
        bone_path, _ = _make_bone_tif(
            tmp_path,
            bone_label_region=(slice(0, CROP_H), slice(20, CROP_W)),
        )
        # Cells at the ROI origin → bone pixel (0,0) → 20 px × 4 µm = 80 µm from bone
        xml_path = _make_xml(tmp_path,
                             osteoblasts=[(1.0, 1.0), (2.0, 2.0), (3.0, 3.0)],
                             osteocytes=[(4.0, 4.0)])
        csv_path  = _make_alignment_csv(tmp_path)
        alignment = step3_utils.load_roi_alignment(csv_path)["slide_A"]

        record = step3_utils.compute_slide_stats(
            "slide_A", xml_path, bone_path, alignment,
            bone_base_mpp=BONE_BASE_MPP,
            qc1_min_fraction=0.8,
            qc1_max_dist_um=1.0,  # very tight threshold to force failure
        )
        assert record["qc1_pass"] is False


# ---------------------------------------------------------------------------
# Tests: discover_slides
# ---------------------------------------------------------------------------

class TestDiscoverSlides:

    def _setup(self, tmp_path):
        xml_path  = _make_xml(tmp_path)
        bone_path, _ = _make_bone_tif(tmp_path)
        csv_path  = _make_alignment_csv(tmp_path)
        alignment = step3_utils.load_roi_alignment(csv_path)
        return xml_path, bone_path, alignment

    def test_finds_ready_slide(self, tmp_path):
        xml_path, _, alignment = self._setup(tmp_path)
        slides = step3_utils.discover_slides(
            xml_root      = tmp_path,
            bone_root     = tmp_path,
            roi_alignment = alignment,
        )
        assert len(slides) == 1
        assert slides[0]["slide_id"] == "slide_A"

    def test_skips_slide_not_in_alignment(self, tmp_path):
        """A slide with XML + bone mask but no entry in roi_alignment is skipped."""
        _make_xml(tmp_path)
        _make_bone_tif(tmp_path)
        slides = step3_utils.discover_slides(
            xml_root      = tmp_path,
            bone_root     = tmp_path,
            roi_alignment = {},   # empty alignment
        )
        assert len(slides) == 0

    def test_skips_slide_missing_bone_mask(self, tmp_path):
        """A slide with XML but no bone mask is skipped with a warning."""
        _make_xml(tmp_path)
        csv_path = _make_alignment_csv(tmp_path)
        alignment = step3_utils.load_roi_alignment(csv_path)
        slides = step3_utils.discover_slides(
            xml_root      = tmp_path,
            bone_root     = tmp_path / "nowhere",
            roi_alignment = alignment,
        )
        assert len(slides) == 0

    def test_result_has_required_keys(self, tmp_path):
        _, _, alignment = self._setup(tmp_path)
        slides = step3_utils.discover_slides(
            xml_root      = tmp_path,
            bone_root     = tmp_path,
            roi_alignment = alignment,
        )
        for key in ("slide_id", "xml_path", "bone_tif_path", "alignment_row"):
            assert key in slides[0]

    def test_slide_id_derived_from_xml_filename(self, tmp_path):
        """slide_id should be the stem of the XML filename."""
        _, _, alignment = self._setup(tmp_path)
        slides = step3_utils.discover_slides(
            xml_root      = tmp_path,
            bone_root     = tmp_path,
            roi_alignment = alignment,
        )
        assert slides[0]["slide_id"] == "slide_A"


# ---------------------------------------------------------------------------
# Tests: run_distance_analysis
# ---------------------------------------------------------------------------

class TestRunDistanceAnalysis:

    def _make_config(self, tmp_path):
        csv_path  = _make_alignment_csv(tmp_path)
        _make_xml(tmp_path)
        _make_bone_tif(tmp_path)

        cfg = {
            "xml_root":         str(tmp_path),
            "bone_root":        str(tmp_path),
            "roi_alignment_csv": str(csv_path),
            "output_dir":       str(tmp_path / "out"),
            "bone_base_mpp":    BONE_BASE_MPP,
            "target_mpp":       4.0,
            "distance_bands_um": [20, 40],
            "qc1_min_fraction": 0.8,
            "qc1_max_dist_um":  100.0,
        }
        config_path = tmp_path / "config.yaml"
        config_path.write_text(yaml.dump(cfg), encoding="utf-8")
        return step3_utils.load_config(config_path)

    def test_produces_records(self, tmp_path):
        config = self._make_config(tmp_path)
        records = step3_utils.run_distance_analysis(config)
        assert len(records) == 1

    def test_writes_csv(self, tmp_path):
        config = self._make_config(tmp_path)
        step3_utils.run_distance_analysis(config)
        csv_out = Path(config["output_dir"]) / "GT_nucdistmap.csv"
        assert csv_out.exists()

    def test_csv_has_correct_number_of_rows(self, tmp_path):
        config = self._make_config(tmp_path)
        step3_utils.run_distance_analysis(config)
        csv_out = Path(config["output_dir"]) / "GT_nucdistmap.csv"
        with open(csv_out, encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        assert len(rows) == 1

    def test_writes_log(self, tmp_path):
        config = self._make_config(tmp_path)
        step3_utils.run_distance_analysis(config)
        log_path = Path(config["output_dir"]) / "step3_distance.log"
        assert log_path.exists()

    def test_record_slide_id_correct(self, tmp_path):
        config = self._make_config(tmp_path)
        records = step3_utils.run_distance_analysis(config)
        assert records[0]["slide_id"] == "slide_A"
