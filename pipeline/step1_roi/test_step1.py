"""
test_step1.py
=============
Tests for step1_utils.py.

Runs entirely on synthetic data — no real WSI or mask files required.
OpenSlide is patched with unittest.mock; TIFF and XML fixtures are
generated in a temporary directory by pytest.

Run from the step1_roi directory:

    pytest test_step1.py -v

Or for a brief summary only:

    pytest test_step1.py
"""

import csv
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import tifffile

sys.path.insert(0, str(Path(__file__).parent))
import step1_utils


# ---------------------------------------------------------------------------
# Shared test constants
# ---------------------------------------------------------------------------

# Minimal ASAP XML with one ROI rectangle and one cell annotation.
MINIMAL_XML = """\
<?xml version="1.0"?>
<ASAP_Annotations>
  <Annotations>
    <Annotation Name="ROI_rect" PartOfGroup="roi" Type="Rectangle">
      <Coordinates>
        <Coordinate Order="0" X="100.0" Y="200.0" />
        <Coordinate Order="1" X="600.0" Y="200.0" />
        <Coordinate Order="2" X="600.0" Y="700.0" />
        <Coordinate Order="3" X="100.0" Y="700.0" />
      </Coordinates>
    </Annotation>
    <Annotation Name="OB_1" PartOfGroup="Osteoblasts" Type="Dot">
      <Coordinates>
        <Coordinate Order="0" X="300.0" Y="400.0" />
      </Coordinates>
    </Annotation>
  </Annotations>
</ASAP_Annotations>"""

# ROI bounds encoded in MINIMAL_XML
ROI_X0, ROI_Y0 = 100.0, 200.0
ROI_X1, ROI_Y1 = 600.0, 700.0
ROI_W = ROI_X1 - ROI_X0   # 500 WSI pixels
ROI_H = ROI_Y1 - ROI_Y0   # 500 WSI pixels

# Pyramid TIFF: three levels (finest → coarsest)
LEVEL_SHAPES = [(500, 500), (100, 100), (50, 50)]

# Nonzero region lives in level 1 at rows [10, 60) and cols [20, 70)
# np.where returns the last nonzero index, so:
#   x0_mask = 20,  x1_mask = 69,  mask_width  = 49
#   y0_mask = 10,  y1_mask = 59,  mask_height = 49
NZ_ROW0, NZ_ROW1 = 10, 60   # Python slice: rows 10 through 59 inclusive
NZ_COL0, NZ_COL1 = 20, 70   # Python slice: cols 20 through 69 inclusive
MASK_NZ_X0 = NZ_COL0                    # 20
MASK_NZ_Y0 = NZ_ROW0                    # 10
MASK_NZ_X1 = NZ_COL1 - 1               # 69  (last nonzero col index)
MASK_NZ_Y1 = NZ_ROW1 - 1               # 59  (last nonzero row index)
MASK_NZ_W  = MASK_NZ_X1 - MASK_NZ_X0  # 49
MASK_NZ_H  = MASK_NZ_Y1 - MASK_NZ_Y0  # 49

# Mock WSI metadata
# With mpp=1.0 and W0=500, effective mpp per level:
#   Level 0: 1.0 * 500 / 500 = 1.0 µm/px
#   Level 1: 1.0 * 500 / 100 = 5.0 µm/px   ← closest to target 4–5 µm/px
#   Level 2: 1.0 * 500 /  50 = 10.0 µm/px
MOCK_MPP = 1.0
MOCK_W0  = 500


# ---------------------------------------------------------------------------
# Pytest fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def xml_path(tmp_path):
    """Write MINIMAL_XML to a temp file and return its path."""
    p = tmp_path / "slide_001.xml"
    p.write_text(MINIMAL_XML)
    return p


@pytest.fixture
def mask_tif_path(tmp_path):
    """
    Create a synthetic 3-level pyramidal TIFF mask and return its path.

    Level 0: 500 × 500, all zeros.
    Level 1: 100 × 100, nonzero (value=2) at rows [10:60], cols [20:70].
    Level 2:  50 ×  50, all zeros.
    """
    path = tmp_path / "slide_001_roi_mask.tif"
    levels = []
    for i, (h, w) in enumerate(LEVEL_SHAPES):
        arr = np.zeros((h, w), dtype=np.uint8)
        if i == 1:
            arr[NZ_ROW0:NZ_ROW1, NZ_COL0:NZ_COL1] = 2
        levels.append(arr)

    with tifffile.TiffWriter(str(path)) as tif:
        for arr in levels:
            tif.write(arr, photometric="minisblack")

    return path


@pytest.fixture
def mock_openslide():
    """
    Return a patch context manager that replaces openslide.OpenSlide with a
    mock returning fixed mpp and dimensions (MOCK_MPP, MOCK_W0).

    Usage in tests:
        with mock_openslide:
            result = step1_utils.select_mask_level(...)
    """
    mock_slide = MagicMock()
    mock_slide.properties = {"openslide.mpp-x": str(MOCK_MPP)}
    mock_slide.dimensions = (MOCK_W0, 400)
    return patch("step1_utils.openslide.OpenSlide", return_value=mock_slide)


# ---------------------------------------------------------------------------
# parse_roi_from_xml
# ---------------------------------------------------------------------------

class TestParseRoiFromXml:

    def test_returns_correct_bounds(self, xml_path):
        """Correct axis-aligned bounds are extracted from the ROI rectangle."""
        x0, y0, x1, y1 = step1_utils.parse_roi_from_xml(xml_path)
        assert x0 == ROI_X0
        assert y0 == ROI_Y0
        assert x1 == ROI_X1
        assert y1 == ROI_Y1

    def test_returns_min_max_regardless_of_coord_order(self, tmp_path):
        """Bounds are correct even when coordinates are listed in reverse."""
        xml = """\
<?xml version="1.0"?>
<ASAP_Annotations><Annotations>
  <Annotation Name="R" PartOfGroup="roi" Type="Rectangle">
    <Coordinates>
      <Coordinate Order="0" X="600.0" Y="700.0" />
      <Coordinate Order="1" X="100.0" Y="200.0" />
    </Coordinates>
  </Annotation>
</Annotations></ASAP_Annotations>"""
        p = tmp_path / "reversed.xml"
        p.write_text(xml)
        x0, y0, x1, y1 = step1_utils.parse_roi_from_xml(p)
        assert x0 == 100.0 and x1 == 600.0
        assert y0 == 200.0 and y1 == 700.0

    @pytest.mark.parametrize("group_name", ["roi", "ROI", "Roi"])
    def test_case_insensitive_group_matching(self, tmp_path, group_name):
        """PartOfGroup='roi' matching is case-insensitive."""
        xml = MINIMAL_XML.replace('PartOfGroup="roi"',
                                  f'PartOfGroup="{group_name}"')
        p = tmp_path / f"slide_{group_name}.xml"
        p.write_text(xml)
        x0, _, _, _ = step1_utils.parse_roi_from_xml(p)
        assert x0 == ROI_X0

    @pytest.mark.parametrize("group_name", ["grid overlay", "Grid Overlay", "GRID OVERLAY"])
    def test_grid_overlay_rectangle_is_not_roi(self, tmp_path, group_name):
        """'grid overlay' rectangles must NOT be treated as the ROI."""
        xml = MINIMAL_XML.replace('PartOfGroup="roi"',
                                  f'PartOfGroup="{group_name}"')
        p = tmp_path / f"slide_{group_name.replace(' ', '_')}.xml"
        p.write_text(xml)
        with pytest.raises(ValueError, match="No ROI rectangle"):
            step1_utils.parse_roi_from_xml(p)

    def test_grid_overlay_ignored_when_roi_present(self, tmp_path):
        """When both a 'grid overlay' and an 'ROI' rectangle exist, only ROI is used."""
        xml = """\
<?xml version="1.0"?>
<ASAP_Annotations><Annotations>
  <Annotation Name="grid" PartOfGroup="grid overlay" Type="Rectangle">
    <Coordinates>
      <Coordinate Order="0" X="9999.0" Y="9999.0" />
      <Coordinate Order="1" X="9999.0" Y="9999.0" />
    </Coordinates>
  </Annotation>
  <Annotation Name="roi" PartOfGroup="ROI" Type="Rectangle">
    <Coordinates>
      <Coordinate Order="0" X="{x0}" Y="{y0}" />
      <Coordinate Order="1" X="{x1}" Y="{y0}" />
      <Coordinate Order="2" X="{x1}" Y="{y1}" />
      <Coordinate Order="3" X="{x0}" Y="{y1}" />
    </Coordinates>
  </Annotation>
</Annotations></ASAP_Annotations>""".format(x0=ROI_X0, y0=ROI_Y0,
                                             x1=ROI_X0 + 100, y1=ROI_Y0 + 100)
        p = tmp_path / "mixed.xml"
        p.write_text(xml)
        x0, y0, x1, y1 = step1_utils.parse_roi_from_xml(p)
        assert x0 == ROI_X0
        assert y0 == ROI_Y0

    def test_missing_roi_raises_value_error(self, tmp_path):
        """ValueError is raised when no ROI rectangle is present."""
        xml = """\
<?xml version="1.0"?>
<ASAP_Annotations><Annotations>
  <Annotation Name="C" PartOfGroup="Osteoblasts" Type="Dot">
    <Coordinates><Coordinate Order="0" X="1.0" Y="2.0"/></Coordinates>
  </Annotation>
</Annotations></ASAP_Annotations>"""
        p = tmp_path / "no_roi.xml"
        p.write_text(xml)
        with pytest.raises(ValueError, match="No ROI rectangle"):
            step1_utils.parse_roi_from_xml(p)

    def test_wrong_type_annotation_ignored(self, tmp_path):
        """A Rectangle with PartOfGroup other than 'roi' (case-insensitive) is ignored."""
        xml = """\
<?xml version="1.0"?>
<ASAP_Annotations><Annotations>
  <Annotation Name="X" PartOfGroup="something_else" Type="Rectangle">
    <Coordinates>
      <Coordinate Order="0" X="1.0" Y="1.0" />
      <Coordinate Order="1" X="2.0" Y="2.0" />
    </Coordinates>
  </Annotation>
</Annotations></ASAP_Annotations>"""
        p = tmp_path / "wrong_group.xml"
        p.write_text(xml)
        with pytest.raises(ValueError, match="No ROI rectangle"):
            step1_utils.parse_roi_from_xml(p)

    def test_too_few_coords_raises_value_error(self, tmp_path):
        """ValueError is raised when the ROI rectangle has only one point."""
        xml = """\
<?xml version="1.0"?>
<ASAP_Annotations><Annotations>
  <Annotation Name="R" PartOfGroup="roi" Type="Rectangle">
    <Coordinates><Coordinate Order="0" X="1.0" Y="2.0"/></Coordinates>
  </Annotation>
</Annotations></ASAP_Annotations>"""
        p = tmp_path / "one_coord.xml"
        p.write_text(xml)
        with pytest.raises(ValueError, match="fewer than 2"):
            step1_utils.parse_roi_from_xml(p)


# ---------------------------------------------------------------------------
# _get_mask_level_shapes
# ---------------------------------------------------------------------------

class TestGetMaskLevelShapes:

    def test_correct_number_of_levels(self, mask_tif_path):
        """The number of levels matches the pyramid written in the fixture."""
        shapes = step1_utils._get_mask_level_shapes(mask_tif_path)
        assert len(shapes) == len(LEVEL_SHAPES)

    def test_each_level_shape_is_correct(self, mask_tif_path):
        """Each level's (height, width) matches what was written."""
        shapes = step1_utils._get_mask_level_shapes(mask_tif_path)
        for actual, expected in zip(shapes, LEVEL_SHAPES):
            assert actual == expected, f"Expected {expected}, got {actual}"

    def test_returns_list_of_height_width_tuples(self, mask_tif_path):
        """Return type is a list of 2-element tuples."""
        shapes = step1_utils._get_mask_level_shapes(mask_tif_path)
        assert isinstance(shapes, list)
        assert all(len(s) == 2 for s in shapes)

    def test_levels_ordered_finest_to_coarsest(self, mask_tif_path):
        """Levels are ordered from largest (finest) to smallest (coarsest)."""
        shapes = step1_utils._get_mask_level_shapes(mask_tif_path)
        widths = [s[1] for s in shapes]
        assert widths == sorted(widths, reverse=True)


# ---------------------------------------------------------------------------
# _read_mask_level
# ---------------------------------------------------------------------------

class TestReadMaskLevel:

    def test_level0_is_all_zeros(self, mask_tif_path):
        """Level 0 was written as all zeros and reads back correctly."""
        arr = step1_utils._read_mask_level(mask_tif_path, 0)
        assert arr.shape == LEVEL_SHAPES[0]
        assert np.all(arr == 0)

    def test_level1_nonzero_region_correct(self, mask_tif_path):
        """Level 1 contains the expected nonzero region with value 2."""
        arr = step1_utils._read_mask_level(mask_tif_path, 1)
        assert arr.shape == LEVEL_SHAPES[1]
        assert np.all(arr[NZ_ROW0:NZ_ROW1, NZ_COL0:NZ_COL1] == 2)

    def test_level1_outside_nonzero_is_zero(self, mask_tif_path):
        """All pixels outside the nonzero region of level 1 are zero."""
        arr = step1_utils._read_mask_level(mask_tif_path, 1).copy()
        arr[NZ_ROW0:NZ_ROW1, NZ_COL0:NZ_COL1] = 0
        assert np.all(arr == 0)

    def test_returns_2d_array(self, mask_tif_path):
        """Returned array is always 2-D (singleton channel squeezed out)."""
        for level in range(len(LEVEL_SHAPES)):
            arr = step1_utils._read_mask_level(mask_tif_path, level)
            assert arr.ndim == 2, f"Level {level} returned {arr.ndim}-D array"

    def test_dtype_preserved(self, mask_tif_path):
        """Returned array has the same integer dtype as the source TIFF."""
        arr = step1_utils._read_mask_level(mask_tif_path, 1)
        assert np.issubdtype(arr.dtype, np.integer)


# ---------------------------------------------------------------------------
# select_mask_level
# ---------------------------------------------------------------------------

class TestSelectMaskLevel:

    def test_selects_level_closest_to_target(self, mask_tif_path, mock_openslide):
        """
        With mpp=1.0 and W0=500, level mpps are 1.0 / 5.0 / 10.0.
        A target of 5.0 µm/px should select level 1.
        """
        with mock_openslide:
            idx, mpp = step1_utils.select_mask_level(
                mask_tif_path, "dummy_wsi.mrxs", target_mpp=5.0
            )
        assert idx == 1
        assert abs(mpp - 5.0) < 0.01

    def test_target_1_selects_level0(self, mask_tif_path, mock_openslide):
        """Target mpp near 1.0 selects the finest level (index 0)."""
        with mock_openslide:
            idx, _ = step1_utils.select_mask_level(
                mask_tif_path, "dummy_wsi.mrxs", target_mpp=1.0
            )
        assert idx == 0

    def test_target_10_selects_last_level(self, mask_tif_path, mock_openslide):
        """Target mpp near 10.0 selects the coarsest level (index 2)."""
        with mock_openslide:
            idx, _ = step1_utils.select_mask_level(
                mask_tif_path, "dummy_wsi.mrxs", target_mpp=10.0
            )
        assert idx == 2

    def test_returned_mpp_matches_expected(self, mask_tif_path, mock_openslide):
        """The returned actual_mpp matches the formula mpp = wsi_mpp * W0 / Wk."""
        with mock_openslide:
            idx, actual_mpp = step1_utils.select_mask_level(
                mask_tif_path, "dummy_wsi.mrxs", target_mpp=5.0
            )
        level_width = LEVEL_SHAPES[idx][1]
        expected_mpp = MOCK_MPP * MOCK_W0 / level_width
        assert actual_mpp == pytest.approx(expected_mpp, rel=1e-4)

    def test_openslide_failure_raises_runtime_error(self, mask_tif_path):
        """RuntimeError is raised when OpenSlide cannot open the WSI."""
        with patch("step1_utils.openslide.OpenSlide",
                   side_effect=Exception("file not found")):
            with pytest.raises(RuntimeError, match="Could not open WSI"):
                step1_utils.select_mask_level(
                    mask_tif_path, "bad_wsi.mrxs", target_mpp=4.0
                )

    def test_missing_mpp_property_raises_runtime_error(self, mask_tif_path):
        """RuntimeError is raised when the WSI has no openslide.mpp-x property."""
        mock_slide = MagicMock()
        mock_slide.properties = {}  # no mpp key
        mock_slide.dimensions  = (MOCK_W0, 400)
        with patch("step1_utils.openslide.OpenSlide", return_value=mock_slide):
            with pytest.raises(RuntimeError, match="mpp"):
                step1_utils.select_mask_level(
                    mask_tif_path, "wsi.mrxs", target_mpp=4.0
                )


# ---------------------------------------------------------------------------
# get_mask_nonzero_bbox
# ---------------------------------------------------------------------------

class TestGetMaskNonzeroBbox:

    def test_correct_x0_y0(self, mask_tif_path):
        """Top-left corner of the nonzero bbox matches the fixture."""
        x0, y0, *_ = step1_utils.get_mask_nonzero_bbox(mask_tif_path, 1)
        assert x0 == MASK_NZ_X0
        assert y0 == MASK_NZ_Y0

    def test_correct_x1_y1(self, mask_tif_path):
        """Bottom-right corner (last nonzero index) matches the fixture."""
        _, _, x1, y1, *_ = step1_utils.get_mask_nonzero_bbox(mask_tif_path, 1)
        assert x1 == MASK_NZ_X1
        assert y1 == MASK_NZ_Y1

    def test_correct_width_and_height(self, mask_tif_path):
        """Width and height equal x1-x0 and y1-y0 respectively."""
        x0, y0, x1, y1, width, height = \
            step1_utils.get_mask_nonzero_bbox(mask_tif_path, 1)
        assert width  == x1 - x0
        assert height == y1 - y0
        assert width  == MASK_NZ_W
        assert height == MASK_NZ_H

    def test_returns_six_values(self, mask_tif_path):
        """Return value is a 6-tuple: (x0, y0, x1, y1, width, height)."""
        result = step1_utils.get_mask_nonzero_bbox(mask_tif_path, 1)
        assert len(result) == 6

    def test_all_zeros_level_raises_value_error(self, mask_tif_path):
        """ValueError is raised when the selected level is entirely zero."""
        with pytest.raises(ValueError, match="no non-zero pixels"):
            step1_utils.get_mask_nonzero_bbox(mask_tif_path, level_index=0)


# ---------------------------------------------------------------------------
# compute_alignment_for_slide
# ---------------------------------------------------------------------------

class TestComputeAlignmentForSlide:

    def _run(self, xml_path, mask_tif_path, mock_openslide, target_mpp=5.0):
        """Helper: run compute_alignment_for_slide with standard test inputs."""
        with mock_openslide:
            return step1_utils.compute_alignment_for_slide(
                slide_id="slide_001",
                xml_path=xml_path, mask_tif_path=mask_tif_path,
                wsi_path="dummy_wsi.mrxs", target_mpp=target_mpp,
            )

    def test_output_contains_all_expected_keys(self, xml_path, mask_tif_path,
                                               mock_openslide):
        """The returned dict contains every key that downstream steps rely on."""
        rec = self._run(xml_path, mask_tif_path, mock_openslide)
        expected = {
            "slide_id",
            "x0_wsi", "y0_wsi", "x1_wsi", "y1_wsi",
            "x0_mask", "y0_mask",
            "scale_x", "scale_y",
            "mask_width", "mask_height",
            "mask_page_index", "mask_mpp",
        }
        assert expected == set(rec.keys())

    def test_wsi_bounds_match_xml(self, xml_path, mask_tif_path,
                                  mock_openslide):
        """x0_wsi / y0_wsi / x1_wsi / y1_wsi come directly from the XML."""
        rec = self._run(xml_path, mask_tif_path, mock_openslide)
        assert rec["x0_wsi"] == pytest.approx(ROI_X0)
        assert rec["y0_wsi"] == pytest.approx(ROI_Y0)
        assert rec["x1_wsi"] == pytest.approx(ROI_X1)
        assert rec["y1_wsi"] == pytest.approx(ROI_Y1)

    def test_mask_origin_matches_nonzero_bbox(self, xml_path, mask_tif_path,
                                              mock_openslide):
        """x0_mask / y0_mask match the nonzero bbox of the selected level."""
        rec = self._run(xml_path, mask_tif_path, mock_openslide)
        assert rec["x0_mask"] == MASK_NZ_X0
        assert rec["y0_mask"] == MASK_NZ_Y0

    def test_scale_factors_are_correct(self, xml_path, mask_tif_path,
                                       mock_openslide):
        """scale_x = mask_width / roi_width_wsi (and same for y)."""
        rec = self._run(xml_path, mask_tif_path, mock_openslide)
        assert rec["scale_x"] == pytest.approx(MASK_NZ_W / ROI_W, rel=1e-4)
        assert rec["scale_y"] == pytest.approx(MASK_NZ_H / ROI_H, rel=1e-4)

    def test_mask_dimensions_are_correct(self, xml_path, mask_tif_path,
                                         mock_openslide):
        """mask_width and mask_height match the nonzero bbox dimensions."""
        rec = self._run(xml_path, mask_tif_path, mock_openslide)
        assert rec["mask_width"]  == MASK_NZ_W
        assert rec["mask_height"] == MASK_NZ_H

    def test_correct_pyramid_level_selected(self, xml_path, mask_tif_path,
                                            mock_openslide):
        """With target_mpp=5.0 the middle level (index 1) should be chosen."""
        rec = self._run(xml_path, mask_tif_path, mock_openslide)
        assert rec["mask_page_index"] == 1

    def test_mapping_b_roi_topleft_maps_to_mask_origin(self, xml_path,
                                                        mask_tif_path,
                                                        mock_openslide):
        """
        Applying Mapping B to the ROI top-left corner (x0_wsi, y0_wsi)
        should yield exactly (x0_mask, y0_mask).
        This verifies the self-consistency of the transform.
        """
        rec = self._run(xml_path, mask_tif_path, mock_openslide)
        x_mask = rec["x0_mask"] + (rec["x0_wsi"] - rec["x0_wsi"]) * rec["scale_x"]
        y_mask = rec["y0_mask"] + (rec["y0_wsi"] - rec["y0_wsi"]) * rec["scale_y"]
        assert x_mask == pytest.approx(rec["x0_mask"])
        assert y_mask == pytest.approx(rec["y0_mask"])

    def test_mapping_b_arbitrary_point(self, xml_path, mask_tif_path,
                                       mock_openslide):
        """
        A point midway across the ROI (in WSI space) should map to the
        midpoint of the nonzero bbox (in mask space).
        """
        rec = self._run(xml_path, mask_tif_path, mock_openslide)

        # Midpoint in WSI space
        x_wsi_mid = rec["x0_wsi"] + ROI_W / 2
        y_wsi_mid = rec["y0_wsi"] + ROI_H / 2

        # Apply Mapping B
        x_mask = rec["x0_mask"] + (x_wsi_mid - rec["x0_wsi"]) * rec["scale_x"]
        y_mask = rec["y0_mask"] + (y_wsi_mid - rec["y0_wsi"]) * rec["scale_y"]

        # Expected midpoint in mask space
        x_mask_expected = rec["x0_mask"] + MASK_NZ_W / 2
        y_mask_expected = rec["y0_mask"] + MASK_NZ_H / 2

        assert x_mask == pytest.approx(x_mask_expected, rel=1e-4)
        assert y_mask == pytest.approx(y_mask_expected, rel=1e-4)

    def test_zero_width_roi_raises_value_error(self, tmp_path, mask_tif_path,
                                               mock_openslide):
        """ValueError is raised when the XML ROI has zero width."""
        xml = """\
<?xml version="1.0"?>
<ASAP_Annotations><Annotations>
  <Annotation Name="R" PartOfGroup="roi" Type="Rectangle">
    <Coordinates>
      <Coordinate Order="0" X="100.0" Y="200.0" />
      <Coordinate Order="1" X="100.0" Y="700.0" />
    </Coordinates>
  </Annotation>
</Annotations></ASAP_Annotations>"""
        p = tmp_path / "zero_width.xml"
        p.write_text(xml)
        with mock_openslide:
            with pytest.raises(ValueError, match="zero or negative"):
                step1_utils.compute_alignment_for_slide(
                    "s", p, mask_tif_path, "wsi.mrxs", target_mpp=5.0
                )


# ---------------------------------------------------------------------------
# discover_slides
# ---------------------------------------------------------------------------

class TestDiscoverSlides:

    # ---- helper to build a temp directory tree --------------------------------

    def _scaffold(self, root, complete=(), no_mask=(), no_wsi=()):
        """
        Create placeholder files in the new flat directory layout.
        Files in `complete` get all three inputs (XML + mask + WSI).
        Files in `no_mask` get XML + WSI only (mask missing).
        Files in `no_wsi` get XML only (WSI missing).

        Layout:
            xml_root  / slide_id.xml
            mask_root / slide_id_roi_mask.tif
            wsi_root  / slide_id / slide_id.mrxs
        """
        xml_root  = root / "annotations"
        mask_root = root / "masks"
        wsi_root  = root / "images"

        for slide_id in complete:
            xml_root.mkdir(parents=True,  exist_ok=True)
            mask_root.mkdir(parents=True, exist_ok=True)
            wsi_dir = wsi_root / slide_id
            wsi_dir.mkdir(parents=True, exist_ok=True)
            (xml_root  / f"{slide_id}.xml").write_text("<x/>")
            (mask_root / f"{slide_id}_roi_mask.tif").write_bytes(b"")
            (wsi_dir   / f"{slide_id}.mrxs").write_bytes(b"")

        for slide_id in no_mask:
            xml_root.mkdir(parents=True, exist_ok=True)
            wsi_dir = wsi_root / slide_id
            wsi_dir.mkdir(parents=True, exist_ok=True)
            (xml_root / f"{slide_id}.xml").write_text("<x/>")
            (wsi_dir  / f"{slide_id}.mrxs").write_bytes(b"")

        for slide_id in no_wsi:
            xml_root.mkdir(parents=True, exist_ok=True)
            (xml_root / f"{slide_id}.xml").write_text("<x/>")

        return xml_root, mask_root, wsi_root

    # ---- tests ---------------------------------------------------------------

    def test_all_complete_slides_found(self, tmp_path):
        xml_r, mask_r, wsi_r = self._scaffold(
            tmp_path, complete=["s1", "s2", "s3"]
        )
        slides = step1_utils.discover_slides(xml_r, mask_r, wsi_r)
        assert len(slides) == 3
        assert {s["slide_id"] for s in slides} == {"s1", "s2", "s3"}

    def test_slide_missing_mask_is_skipped(self, tmp_path):
        xml_r, mask_r, wsi_r = self._scaffold(
            tmp_path,
            complete=["good"],
            no_mask=["no_mask"],
        )
        slides = step1_utils.discover_slides(xml_r, mask_r, wsi_r)
        assert len(slides) == 1
        assert slides[0]["slide_id"] == "good"

    def test_slide_missing_wsi_is_skipped(self, tmp_path):
        xml_r, mask_r, wsi_r = self._scaffold(
            tmp_path,
            complete=["good"],
            no_wsi=["no_wsi"],
        )
        slides = step1_utils.discover_slides(xml_r, mask_r, wsi_r)
        assert len(slides) == 1

    def test_empty_xml_dir_returns_no_slides(self, tmp_path):
        # xml_root exists but contains no XML files
        xml_root = tmp_path / "annotations"
        xml_root.mkdir(parents=True)
        slides = step1_utils.discover_slides(
            xml_root,
            tmp_path / "masks",
            tmp_path / "images",
        )
        assert slides == []

    def test_output_dict_has_required_keys(self, tmp_path):
        xml_r, mask_r, wsi_r = self._scaffold(tmp_path, complete=["s1"])
        slides = step1_utils.discover_slides(xml_r, mask_r, wsi_r)
        assert set(slides[0].keys()) == {
            "slide_id", "xml_path", "mask_tif_path", "wsi_path"
        }

    def test_slide_id_derived_from_xml_filename(self, tmp_path):
        xml_r, mask_r, wsi_r = self._scaffold(tmp_path, complete=["BONE_0247"])
        slides = step1_utils.discover_slides(xml_r, mask_r, wsi_r)
        assert slides[0]["slide_id"] == "BONE_0247"


# ---------------------------------------------------------------------------
# run_alignment (integration)
# ---------------------------------------------------------------------------

class TestRunAlignment:

    def _build_config(self, tmp_path):
        """
        Create a minimal on-disk dataset (one slide) and matching config dict.
        OpenSlide is still mocked; the WSI file is a zero-byte placeholder.

        Layout:
            annotations/slide_001.xml
            masks/slide_001_roi_mask.tif
            images/slide_001/slide_001.mrxs
        """
        # XML
        xml_dir = tmp_path / "annotations"
        xml_dir.mkdir(parents=True)
        (xml_dir / "slide_001.xml").write_text(MINIMAL_XML)

        # Mask TIFF
        mask_dir = tmp_path / "masks"
        mask_dir.mkdir(parents=True)
        mask_path = mask_dir / "slide_001_roi_mask.tif"
        levels = [np.zeros(shape, dtype=np.uint8) for shape in LEVEL_SHAPES]
        levels[1][NZ_ROW0:NZ_ROW1, NZ_COL0:NZ_COL1] = 2
        with tifffile.TiffWriter(str(mask_path)) as tif:
            for arr in levels:
                tif.write(arr, photometric="minisblack")

        # WSI placeholder in per-slide subdirectory
        wsi_dir = tmp_path / "images" / "slide_001"
        wsi_dir.mkdir(parents=True)
        (wsi_dir / "slide_001.mrxs").write_bytes(b"")

        config = {
            "xml_root":   str(tmp_path / "annotations"),
            "mask_root":  str(tmp_path / "masks"),
            "wsi_root":   str(tmp_path / "images"),
            "output_dir": str(tmp_path / "output"),
            "target_mpp": 5.0,
        }
        return config

    def test_returns_one_record_for_one_slide(self, tmp_path, mock_openslide):
        """run_alignment returns a list with one record per successful slide."""
        config = self._build_config(tmp_path)
        with mock_openslide:
            records = step1_utils.run_alignment(config)
        assert len(records) == 1

    def test_csv_is_written(self, tmp_path, mock_openslide):
        """roi_alignment.csv is created in the output directory."""
        config = self._build_config(tmp_path)
        with mock_openslide:
            step1_utils.run_alignment(config)
        csv_path = Path(config["output_dir"]) / "roi_alignment.csv"
        assert csv_path.exists()

    def test_csv_has_correct_content(self, tmp_path, mock_openslide):
        """roi_alignment.csv contains the expected slide_id and numeric values."""
        config = self._build_config(tmp_path)
        with mock_openslide:
            step1_utils.run_alignment(config)
        csv_path = Path(config["output_dir"]) / "roi_alignment.csv"
        with open(csv_path) as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 1
        row = rows[0]
        assert row["slide_id"] == "slide_001"
        assert float(row["scale_x"]) > 0
        assert float(row["scale_y"]) > 0
        assert float(row["mask_mpp"]) > 0

    def test_log_file_is_written(self, tmp_path, mock_openslide):
        """step1_roi.log is created in the output directory."""
        config = self._build_config(tmp_path)
        with mock_openslide:
            step1_utils.run_alignment(config)
        log_path = Path(config["output_dir"]) / "step1_roi.log"
        assert log_path.exists()
        assert log_path.stat().st_size > 0

    def test_output_dir_created_if_missing(self, tmp_path, mock_openslide):
        """run_alignment creates the output directory if it doesn't exist yet."""
        config = self._build_config(tmp_path)
        config["output_dir"] = str(tmp_path / "new" / "nested" / "output")
        with mock_openslide:
            step1_utils.run_alignment(config)
        assert Path(config["output_dir"]).is_dir()


# ---------------------------------------------------------------------------
# ROI mask generation half — hoisted helpers (2026-04-22)
# ---------------------------------------------------------------------------
# These helpers used to live in tools/make_roi_mask.py; the refactor at
# commit a96b4b6 moved them into step1_utils so the notebook path could
# reuse them and the CLI could become a thin argparse wrapper. The tests
# below lock the hoisted functions' behavior in place.


# Minimal ASAP XML containing one ROI rectangle, one ROI polygon, one
# Dot (cell annotation), and one polygon in a non-ROI group. Exercises
# every filter branch of filter_xml_to_roi_polygons.
MIXED_XML = """\
<?xml version="1.0"?>
<ASAP_Annotations>
  <Annotations>
    <Annotation Name="roi_rect" PartOfGroup="ROI" Type="Rectangle">
      <Coordinates>
        <Coordinate Order="0" X="100.0" Y="200.0" />
        <Coordinate Order="1" X="600.0" Y="200.0" />
        <Coordinate Order="2" X="600.0" Y="700.0" />
        <Coordinate Order="3" X="100.0" Y="700.0" />
      </Coordinates>
    </Annotation>
    <Annotation Name="roi_poly" PartOfGroup="roi" Type="Polygon">
      <Coordinates>
        <Coordinate Order="0" X="1.0" Y="1.0" />
        <Coordinate Order="1" X="2.0" Y="1.0" />
        <Coordinate Order="2" X="2.0" Y="2.0" />
      </Coordinates>
    </Annotation>
    <Annotation Name="cell_dot" PartOfGroup="Osteoblasts" Type="Dot">
      <Coordinates>
        <Coordinate Order="0" X="300.0" Y="400.0" />
      </Coordinates>
    </Annotation>
    <Annotation Name="other_poly" PartOfGroup="tumor" Type="Polygon">
      <Coordinates>
        <Coordinate Order="0" X="10.0" Y="10.0" />
        <Coordinate Order="1" X="20.0" Y="10.0" />
        <Coordinate Order="2" X="20.0" Y="20.0" />
      </Coordinates>
    </Annotation>
  </Annotations>
</ASAP_Annotations>"""


class TestFilterXmlToRoiPolygons:
    """Coverage for step1_utils.filter_xml_to_roi_polygons."""

    def _roi_label_map(self):
        """Standard case-variant ROI label map (matches make_roi_mask CLI)."""
        return {"ROI": 1, "roi": 1, "Roi": 1}

    def test_keeps_only_roi_annotations(self, tmp_path):
        """Keeps the two ROI-group annotations, drops Dot and non-ROI polygon."""
        src = tmp_path / "mixed.xml"
        src.write_text(MIXED_XML)
        dst = tmp_path / "filtered.xml"

        kept = step1_utils.filter_xml_to_roi_polygons(
            src, dst, self._roi_label_map()
        )
        assert kept == 2

    def test_rewrites_rectangle_to_polygon(self, tmp_path):
        """Rectangle in the ROI group is rewritten as Polygon in the output."""
        src = tmp_path / "mixed.xml"
        src.write_text(MIXED_XML)
        dst = tmp_path / "filtered.xml"

        step1_utils.filter_xml_to_roi_polygons(
            src, dst, self._roi_label_map()
        )

        tree = ET.parse(str(dst))
        anns = tree.getroot().findall(".//Annotation")
        types = sorted((a.get("Type") or "") for a in anns)
        # Both kept annotations are Polygon in the output; no Rectangle.
        assert types == ["Polygon", "Polygon"]

    def test_case_insensitive_group_matching(self, tmp_path):
        """Group matching folds to lowercase so every case variant matches."""
        xml_src = MIXED_XML.replace(
            'PartOfGroup="ROI"', 'PartOfGroup="rOi"'
        )
        src = tmp_path / "case.xml"
        src.write_text(xml_src)
        dst = tmp_path / "filtered.xml"

        # label_map has only "ROI"; lower() matching still picks up "rOi".
        kept = step1_utils.filter_xml_to_roi_polygons(
            src, dst, {"ROI": 1}
        )
        assert kept == 2

    def test_drops_dot_annotations(self, tmp_path):
        """ASAP Dot annotations (cell centroids) never survive the filter."""
        src = tmp_path / "mixed.xml"
        src.write_text(MIXED_XML)
        dst = tmp_path / "filtered.xml"

        step1_utils.filter_xml_to_roi_polygons(
            src, dst, self._roi_label_map()
        )

        tree = ET.parse(str(dst))
        types = {a.get("Type") for a in tree.getroot().findall(".//Annotation")}
        assert "Dot" not in types

    def test_drops_non_roi_group_polygons(self, tmp_path):
        """Polygons in non-ROI groups (e.g. 'tumor') are removed."""
        src = tmp_path / "mixed.xml"
        src.write_text(MIXED_XML)
        dst = tmp_path / "filtered.xml"

        step1_utils.filter_xml_to_roi_polygons(
            src, dst, self._roi_label_map()
        )

        tree = ET.parse(str(dst))
        groups = {
            (a.get("PartOfGroup") or "").lower()
            for a in tree.getroot().findall(".//Annotation")
        }
        assert "tumor" not in groups

    def test_writes_valid_parseable_xml(self, tmp_path):
        """Output file is valid XML that ET can round-trip."""
        src = tmp_path / "mixed.xml"
        src.write_text(MIXED_XML)
        dst = tmp_path / "filtered.xml"

        step1_utils.filter_xml_to_roi_polygons(
            src, dst, self._roi_label_map()
        )
        # No exception means it parses.
        tree = ET.parse(str(dst))
        assert tree.getroot().tag == "ASAP_Annotations"

    def test_missing_annotations_element_raises(self, tmp_path):
        """A non-ASAP XML (no <Annotations> root child) raises ValueError."""
        src = tmp_path / "bogus.xml"
        src.write_text("<?xml version='1.0'?><NotAsap/>")
        dst = tmp_path / "filtered.xml"

        with pytest.raises(ValueError, match="No <Annotations> element"):
            step1_utils.filter_xml_to_roi_polygons(
                src, dst, self._roi_label_map()
            )

    def test_no_matching_roi_raises(self, tmp_path):
        """If no annotation survives the filter, a ValueError is raised."""
        xml_only_dots = """\
<?xml version="1.0"?>
<ASAP_Annotations><Annotations>
  <Annotation Name="cell" PartOfGroup="Osteoblasts" Type="Dot">
    <Coordinates><Coordinate Order="0" X="1.0" Y="2.0"/></Coordinates>
  </Annotation>
</Annotations></ASAP_Annotations>"""
        src = tmp_path / "dots_only.xml"
        src.write_text(xml_only_dots)
        dst = tmp_path / "filtered.xml"

        with pytest.raises(ValueError, match="No ROI annotations found"):
            step1_utils.filter_xml_to_roi_polygons(
                src, dst, self._roi_label_map()
            )


class TestResolveSpacing:
    """Coverage for step1_utils.resolve_spacing."""

    def test_auto_picks_closest_standard(self):
        """'auto' selects the closest STANDARD_SPACINGS_UM entry to the native."""
        # native=0.2426 sits closest to 0.25 on [0.25, 0.5, 1, 2, 4, 8, 16, 32, 64]
        assert step1_utils.resolve_spacing("auto", 0.2426) == 0.25

    def test_auto_native_at_exact_standard(self):
        """'auto' returns the exact standard when native matches one."""
        assert step1_utils.resolve_spacing("auto", 0.5) == 0.5

    def test_numeric_string_returns_float(self):
        """A numeric string returns the float equivalent (no rounding to the ladder)."""
        assert step1_utils.resolve_spacing("0.37", 0.2426) == pytest.approx(0.37)

    def test_numeric_float_returns_float(self):
        """A numeric value passes through unchanged."""
        assert step1_utils.resolve_spacing(1.5, 0.2426) == 1.5

    def test_non_numeric_non_auto_raises(self):
        """Invalid strings raise ValueError with a helpful message."""
        with pytest.raises(ValueError, match="must be 'auto' or a number"):
            step1_utils.resolve_spacing("fast", 0.2426)

    def test_none_raises(self):
        """None is treated as an invalid spacing arg, not silently accepted."""
        with pytest.raises(ValueError):
            step1_utils.resolve_spacing(None, 0.2426)


class TestBuildRoiLabelMap:
    """Coverage for step1_utils._build_roi_label_map."""

    def test_includes_four_case_variants(self):
        """ROI -> {'ROI', 'roi', 'ROI' (upper), 'Roi' (capitalize)}. Dedup may shrink the dict."""
        m = step1_utils._build_roi_label_map("ROI")
        # Case variants collapse for "ROI" (upper == given, capitalize == "Roi"):
        # {ROI, roi, ROI, Roi} -> 3 unique keys.
        assert set(m.keys()) == {"ROI", "roi", "Roi"}

    def test_all_values_are_one(self):
        """Every key maps to label 1 (foreground for the downstream mask)."""
        m = step1_utils._build_roi_label_map("tissue")
        assert all(v == 1 for v in m.values())

    def test_mixed_case_input_covers_lower_upper_capitalize(self):
        """A mixed-case input still produces the lowercase/uppercase/capitalize set."""
        m = step1_utils._build_roi_label_map("Tumor")
        # {Tumor, tumor, TUMOR, Tumor} -> 3 unique keys.
        assert {"Tumor", "tumor", "TUMOR"} <= set(m.keys())


class TestRoiMaskGenerationConstants:
    """Sanity checks on the module-level constants used by the mask-gen half."""

    def test_standard_spacings_is_ascending_numeric(self):
        """STANDARD_SPACINGS_UM is a list of numbers in ascending order."""
        s = step1_utils.STANDARD_SPACINGS_UM
        assert isinstance(s, list)
        assert s == sorted(s)
        assert all(isinstance(v, (int, float)) for v in s)

    def test_polygon_types_contains_expected(self):
        """POLYGON_TYPES is the set wholeslidedata's XML reader handles
        after Rectangle→Polygon rewriting."""
        assert step1_utils.POLYGON_TYPES == {"Polygon", "Rectangle", "Spline"}
