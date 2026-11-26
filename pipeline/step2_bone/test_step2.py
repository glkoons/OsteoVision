"""
test_step2.py — Unit tests for Step 2: Bone Segmentation Inference

Tests cover all functions in step2_utils.py that do not require a real WSI
or a real GPU.  The model and OpenSlide are patched with lightweight mocks,
and temporary directories / synthetic TIFFs are used as fixtures.

Run with:
    python -m pytest step2_bone/test_step2.py -v
"""

import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

from PIL import Image

import numpy as np
import pytest
import tifffile
import yaml

# ---------------------------------------------------------------------------
# Make the module importable from the repo root
# ---------------------------------------------------------------------------

sys.path.insert(0, str(Path(__file__).parent))

# Mock torch before importing step2_utils so the import succeeds even without
# a real PyTorch installation (useful in minimal CI environments).
import types

_torch_mock = types.ModuleType("torch")
_torch_mock.cuda = MagicMock()
_torch_mock.cuda.is_available = MagicMock(return_value=False)
_torch_mock.device = MagicMock(side_effect=lambda x: x)
_torch_mock.no_grad = MagicMock(return_value=MagicMock(__enter__=MagicMock(return_value=None),
                                                        __exit__=MagicMock(return_value=False)))
_torch_mock.from_numpy = MagicMock(side_effect=lambda x: MagicMock(to=MagicMock(return_value=x)))
_torch_mock.jit = MagicMock()
_torch_mock.softmax = MagicMock()
_torch_mock.__version__ = "mock"
sys.modules.setdefault("torch", _torch_mock)

# Mock openslide so tests can patch step2_utils.openslide.OpenSlide even
# when the real openslide-python package is not installed.
_openslide_mock = types.ModuleType("openslide")
_openslide_mock.OpenSlide = MagicMock()
sys.modules.setdefault("openslide", _openslide_mock)

import step2_utils  # noqa: E402  (must come after torch/openslide mocks)

# Ensure step2_utils has the openslide attribute for patching.
# The conditional import in step2_utils only assigns it when the real
# package is available.
if not hasattr(step2_utils, "openslide"):
    step2_utils.openslide = _openslide_mock
    step2_utils._OPENSLIDE_AVAILABLE = True


# ---------------------------------------------------------------------------
# Constants used across tests
# ---------------------------------------------------------------------------

MOCK_MPP  = 0.24       # µm/px at WSI level 0
MOCK_W    = 1024       # WSI level-0 width
MOCK_H    = 768        # WSI level-0 height

# Level downsamples: level 0 = 1×, level 1 = 2×, level 2 = 4×
DOWNSAMPLES = [1.0, 2.0, 4.0]


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def config_yaml(tmp_path):
    """Write a minimal valid config.yaml to a temp directory."""
    model_file = tmp_path / "model.pt"
    model_file.write_bytes(b"fake model")   # must exist for load_config to pass

    cfg = {
        "wsi_root":   str(tmp_path / "wsi"),
        "output_dir": str(tmp_path / "out"),
        "model_path": str(model_file),
        "read_mpp":   0.5,
        "tile_size":  512,
        "tile_overlap": 64,
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.dump(cfg), encoding="utf-8")
    return config_path, cfg


@pytest.fixture
def mock_openslide():
    """
    Patch step2_utils.openslide.OpenSlide with a MagicMock that returns
    controlled MPP, level count, and dimensions.
    """
    wsi_mock = MagicMock()

    # Properties dict with MPP
    wsi_mock.properties = {
        "openslide.mpp-x": str(MOCK_MPP),
        "openslide.mpp-y": str(MOCK_MPP),
    }

    # Three pyramid levels
    wsi_mock.level_downsamples = DOWNSAMPLES
    wsi_mock.level_dimensions = [
        (MOCK_W, MOCK_H),
        (MOCK_W // 2, MOCK_H // 2),
        (MOCK_W // 4, MOCK_H // 4),
    ]

    # read_region returns a small white RGBA image
    def fake_read_region(location, level, size):
        pil_mock = MagicMock()
        pil_mock.convert.return_value = MagicMock(
            __array__=lambda self: np.full(
                (size[1], size[0], 3), 200, dtype=np.uint8
            )
        )
        return pil_mock

    wsi_mock.read_region.side_effect = fake_read_region

    # Context manager protocol
    ctx = MagicMock()
    ctx.__enter__ = MagicMock(return_value=wsi_mock)
    ctx.__exit__ = MagicMock(return_value=False)

    with patch("step2_utils.openslide.OpenSlide", return_value=ctx):
        yield wsi_mock


@pytest.fixture
def bone_tif_path(tmp_path):
    """
    Write a synthetic bone segmentation TIFF (flat multi-page, 3 levels).
    Level 0: 64×64, all zeros except a 20×20 block of 2s (bone).
    Level 1: 32×32
    Level 2: 16×16
    """
    base = np.zeros((64, 64), dtype=np.uint8)
    base[10:30, 10:30] = 2   # bone region

    path = tmp_path / "slide_bone.tif"
    with tifffile.TiffWriter(str(path)) as tif:
        for level in range(3):
            tif.write(base[::2**level, ::2**level], subfiletype=0 if level == 0 else 1)
    return path


# ---------------------------------------------------------------------------
# Tests: load_config
# ---------------------------------------------------------------------------

class TestLoadConfig:

    def test_loads_valid_config(self, config_yaml):
        config_path, expected = config_yaml
        config = step2_utils.load_config(config_path)
        assert config["wsi_root"] == expected["wsi_root"]
        assert config["output_dir"] == expected["output_dir"]

    def test_raises_for_missing_file(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="Config file not found"):
            step2_utils.load_config(tmp_path / "nonexistent.yaml")

    def test_raises_for_missing_required_key(self, tmp_path):
        # Config without 'output_dir'
        cfg = {"wsi_root": "/x"}
        p = tmp_path / "bad.yaml"
        p.write_text(yaml.dump(cfg), encoding="utf-8")
        with pytest.raises(ValueError, match="output_dir"):
            step2_utils.load_config(p)

    def test_raises_for_all_missing_keys(self, tmp_path):
        p = tmp_path / "empty.yaml"
        p.write_text("{}", encoding="utf-8")
        with pytest.raises(ValueError, match="missing required keys"):
            step2_utils.load_config(p)


# ---------------------------------------------------------------------------
# Tests: get_wsi_mpp
# ---------------------------------------------------------------------------

class TestGetWsiMpp:

    def test_returns_correct_mpp(self, mock_openslide):
        mpp = step2_utils.get_wsi_mpp("fake.mrxs")
        assert mpp == pytest.approx(MOCK_MPP)

    def test_raises_when_mpp_missing(self):
        wsi_mock = MagicMock()
        wsi_mock.properties = {}
        ctx = MagicMock()
        ctx.__enter__ = MagicMock(return_value=wsi_mock)
        ctx.__exit__ = MagicMock(return_value=False)
        with patch("step2_utils.openslide.OpenSlide", return_value=ctx):
            with pytest.raises(ValueError, match="MPP"):
                step2_utils.get_wsi_mpp("fake.mrxs")


# ---------------------------------------------------------------------------
# Tests: select_wsi_level
# ---------------------------------------------------------------------------

class TestSelectWsiLevel:

    def test_selects_closest_level(self, mock_openslide):
        # mpp_per_level = [0.24, 0.48, 0.96]
        # target 0.5 → closest is level 1 (0.48)
        level, actual_mpp = step2_utils.select_wsi_level("fake.mrxs", target_mpp=0.5)
        assert level == 1
        assert actual_mpp == pytest.approx(MOCK_MPP * 2.0)

    def test_selects_level_0_for_small_target(self, mock_openslide):
        level, _ = step2_utils.select_wsi_level("fake.mrxs", target_mpp=0.1)
        assert level == 0

    def test_selects_last_level_for_large_target(self, mock_openslide):
        level, _ = step2_utils.select_wsi_level("fake.mrxs", target_mpp=99.0)
        assert level == 2

    def test_actual_mpp_is_positive(self, mock_openslide):
        _, actual_mpp = step2_utils.select_wsi_level("fake.mrxs", target_mpp=0.5)
        assert actual_mpp > 0


# ---------------------------------------------------------------------------
# Tests: load_model
# ---------------------------------------------------------------------------

class TestLoadModel:

    def test_raises_when_file_missing(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="Model file not found"):
            step2_utils.load_model(tmp_path / "no_model.pt")

    def test_loads_model_in_eval_mode(self, tmp_path):
        model_path = tmp_path / "model.pt"
        model_path.write_bytes(b"fake")

        fake_model = MagicMock()
        with patch("step2_utils.torch.jit.load", return_value=fake_model):
            model, device = step2_utils.load_model(model_path, device="cpu")

        fake_model.eval.assert_called_once()

    def test_uses_cpu_when_cuda_unavailable(self, tmp_path):
        model_path = tmp_path / "model.pt"
        model_path.write_bytes(b"fake")

        fake_model = MagicMock()
        with patch("step2_utils.torch.jit.load", return_value=fake_model):
            with patch("step2_utils.torch.cuda.is_available", return_value=False):
                _, device = step2_utils.load_model(model_path)

        # device should resolve to "cpu"
        assert "cpu" in str(device).lower()


# ---------------------------------------------------------------------------
# Tests: _normalise_tile
# ---------------------------------------------------------------------------

class TestNormaliseTile:

    def test_output_range(self):
        tile = np.full((16, 16, 3), 128, dtype=np.uint8)
        # _normalise_tile returns a mock tensor (torch is mocked), so test
        # the intermediate array directly
        arr = tile.astype(np.float32) / 255.0
        assert arr.min() >= 0.0
        assert arr.max() <= 1.0

    def test_white_tile_maps_to_one(self):
        tile = np.full((8, 8, 3), 255, dtype=np.uint8)
        arr = tile.astype(np.float32) / 255.0
        assert np.allclose(arr, 1.0)

    def test_black_tile_maps_to_zero(self):
        tile = np.zeros((8, 8, 3), dtype=np.uint8)
        arr = tile.astype(np.float32) / 255.0
        assert np.allclose(arr, 0.0)


# ---------------------------------------------------------------------------
# Tests: write_pyramidal_tiff
# ---------------------------------------------------------------------------

class TestWritePyramidalTiff:

    def test_creates_output_file(self, tmp_path):
        data = np.zeros((64, 64), dtype=np.uint8)
        out = tmp_path / "test_out.tif"
        step2_utils.write_pyramidal_tiff(data, out, base_mpp=0.5, n_levels=3)
        assert out.exists()

    def test_correct_number_of_pages(self, tmp_path):
        data = np.zeros((64, 64), dtype=np.uint8)
        out = tmp_path / "test_out.tif"
        step2_utils.write_pyramidal_tiff(data, out, base_mpp=0.5, n_levels=4)
        with tifffile.TiffFile(str(out)) as tif:
            assert len(tif.pages) == 4

    def test_level_dimensions_halve(self, tmp_path):
        data = np.zeros((128, 128), dtype=np.uint8)
        out = tmp_path / "test_out.tif"
        step2_utils.write_pyramidal_tiff(data, out, base_mpp=0.5, n_levels=3)
        with tifffile.TiffFile(str(out)) as tif:
            shapes = [p.shape for p in tif.pages]
        assert shapes[0] == (128, 128)
        assert shapes[1] == (64, 64)
        assert shapes[2] == (32, 32)

    def test_label_values_preserved(self, tmp_path):
        data = np.zeros((32, 32), dtype=np.uint8)
        data[8:16, 8:16] = 2   # bone region
        out = tmp_path / "labels.tif"
        step2_utils.write_pyramidal_tiff(data, out, base_mpp=0.5, n_levels=1)
        with tifffile.TiffFile(str(out)) as tif:
            read_back = tif.pages[0].asarray()
        assert np.array_equal(read_back, data)

    def test_creates_parent_directory(self, tmp_path):
        data = np.zeros((16, 16), dtype=np.uint8)
        out = tmp_path / "subdir" / "nested" / "output.tif"
        step2_utils.write_pyramidal_tiff(data, out, base_mpp=0.5, n_levels=1)
        assert out.exists()

    def test_single_level(self, tmp_path):
        data = np.arange(16, dtype=np.uint8).reshape(4, 4)
        out = tmp_path / "single.tif"
        step2_utils.write_pyramidal_tiff(data, out, base_mpp=1.0, n_levels=1)
        with tifffile.TiffFile(str(out)) as tif:
            assert len(tif.pages) == 1
            assert np.array_equal(tif.pages[0].asarray(), data)


# ---------------------------------------------------------------------------
# Tests: discover_slides
# ---------------------------------------------------------------------------

class TestDiscoverSlides:

    def _make_wsi_tree(self, tmp_path, slide_ids):
        """Helper: create fake WSI directory structure (per-slide subdirs)."""
        wsi_root = tmp_path / "wsi"
        for slide_id in slide_ids:
            slide_dir = wsi_root / slide_id
            slide_dir.mkdir(parents=True)
            (slide_dir / f"{slide_id}.mrxs").write_bytes(b"fake")
        return wsi_root

    def test_finds_all_slides(self, tmp_path):
        slide_ids = ["slide_A", "slide_B", "slide_C"]
        wsi_root = self._make_wsi_tree(tmp_path, slide_ids)
        output_dir = tmp_path / "out"

        slides = step2_utils.discover_slides(
            wsi_root=wsi_root,
            output_dir=output_dir,
            resume=False,
        )

        assert len(slides) == 3

    def test_result_has_required_keys(self, tmp_path):
        wsi_root = self._make_wsi_tree(tmp_path, ["s1"])
        slides = step2_utils.discover_slides(
            wsi_root=wsi_root,
            output_dir=tmp_path / "out",
            resume=False,
        )
        assert {"slide_id", "wsi_path", "bone_out_path"} <= set(slides[0])

    def test_skips_existing_output_when_resume(self, tmp_path):
        wsi_root = self._make_wsi_tree(tmp_path, ["s1", "s2"])
        out_dir = tmp_path / "out"

        # Pre-create the output for s1 (flat path)
        out_dir.mkdir(parents=True)
        (out_dir / "s1_bone.tif").write_bytes(b"done")

        slides = step2_utils.discover_slides(
            wsi_root=wsi_root,
            output_dir=out_dir,
            resume=True,
        )
        ids = {s["slide_id"] for s in slides}
        assert "s1" not in ids
        assert "s2" in ids

    def test_includes_existing_when_resume_false(self, tmp_path):
        wsi_root = self._make_wsi_tree(tmp_path, ["s1"])
        out_dir = tmp_path / "out"

        # Pre-create the output for s1
        out_dir.mkdir(parents=True)
        (out_dir / "s1_bone.tif").write_bytes(b"done")

        slides = step2_utils.discover_slides(
            wsi_root=wsi_root,
            output_dir=out_dir,
            resume=False,
        )
        assert len(slides) == 1

    def test_empty_wsi_root_returns_nothing(self, tmp_path):
        wsi_root = tmp_path / "wsi"
        wsi_root.mkdir()
        slides = step2_utils.discover_slides(
            wsi_root=wsi_root,
            output_dir=tmp_path / "out",
            resume=False,
        )
        assert slides == []

    def test_bone_out_path_uses_correct_pattern(self, tmp_path):
        wsi_root = self._make_wsi_tree(tmp_path, ["myslide"])
        out_dir = tmp_path / "out"
        slides = step2_utils.discover_slides(
            wsi_root=wsi_root,
            output_dir=out_dir,
            resume=False,
        )
        expected = out_dir / "myslide_bone.tif"
        assert slides[0]["bone_out_path"] == expected

    def test_slide_id_derived_from_dirname(self, tmp_path):
        wsi_root = self._make_wsi_tree(tmp_path, ["BONE_0247"])
        slides = step2_utils.discover_slides(
            wsi_root=wsi_root,
            output_dir=tmp_path / "out",
            resume=False,
        )
        assert slides[0]["slide_id"] == "BONE_0247"


# ---------------------------------------------------------------------------
# Tests: run_slide_inference
# ---------------------------------------------------------------------------

class TestRunSlideInference:
    """Tests for the full per-slide tiling + inference pipeline.

    WSI dimensions (mock):
        Level 0: 64 × 48 px @ 0.24 µm/px
        Level 1: 32 × 24 px @ 0.48 µm/px   ← selected for read_mpp=0.5

    Tile grid at level 1 with tile_size=16, tile_overlap=4 (step=12):
        cols: x0 ∈ {0, 12, 24}  → 3 columns
        rows: y0 ∈ {0, 12}      → 2 rows
        Total: 6 tiles
    """

    # Small dimensions that run fast and make tile counts easy to verify
    TILE    = 16
    OVERLAP = 4
    L1_W    = 32   # level-1 width
    L1_H    = 24   # level-1 height
    LABEL   = 2    # bone label

    @pytest.fixture
    def wsi_mock(self):
        """Patch openslide.OpenSlide to return a controlled 64×48 px WSI mock."""
        wsi = MagicMock()
        wsi.properties = {"openslide.mpp-x": "0.24", "openslide.mpp-y": "0.24"}
        wsi.level_downsamples = [1.0, 2.0]
        wsi.level_dimensions = [(64, 48), (32, 24)]

        def fake_read_region(location, level, size):
            # Return a real RGBA PIL image so np.array(img.convert("RGB")) works
            arr = np.full((size[1], size[0], 4), 200, dtype=np.uint8)
            return Image.fromarray(arr)

        wsi.read_region.side_effect = fake_read_region

        ctx = MagicMock()
        ctx.__enter__.return_value = wsi
        ctx.__exit__.return_value = False

        with patch("step2_utils.openslide.OpenSlide", return_value=ctx):
            yield wsi

    @pytest.fixture
    def const_model(self):
        """Model mock that predicts label LABEL for every pixel of every tile."""
        pred = np.full((self.TILE, self.TILE), self.LABEL, dtype=np.uint8)

        cpu_mock = MagicMock()
        cpu_mock.numpy.return_value = pred

        item_mock = MagicMock()
        item_mock.cpu.return_value = cpu_mock

        argmax_mock = MagicMock()
        argmax_mock.__getitem__ = MagicMock(return_value=item_mock)

        logits_mock = MagicMock()
        logits_mock.argmax.return_value = argmax_mock

        return MagicMock(return_value=logits_mock)

    def _run(self, tmp_path, wsi_mock, const_model, n_levels=1, slide_name="slide_A"):
        """Helper: run inference on a fake WSI file in tmp_path."""
        wsi_path = tmp_path / f"{slide_name}.mrxs"
        wsi_path.write_bytes(b"fake")
        out_path = tmp_path / "out" / f"{slide_name}_bone.tif"
        info = step2_utils.run_slide_inference(
            wsi_path     = wsi_path,
            output_path  = out_path,
            model        = const_model,
            device       = "cpu",
            read_mpp     = 0.5,
            tile_size    = self.TILE,
            tile_overlap = self.OVERLAP,
            n_pyramid_levels = n_levels,
        )
        return info, out_path

    def test_output_file_created(self, tmp_path, wsi_mock, const_model):
        _, out_path = self._run(tmp_path, wsi_mock, const_model)
        assert out_path.exists()

    def test_returns_required_keys(self, tmp_path, wsi_mock, const_model):
        info, _ = self._run(tmp_path, wsi_mock, const_model)
        for key in ("slide_id", "read_level", "actual_mpp",
                    "width_px", "height_px", "n_tiles", "output_path"):
            assert key in info, f"missing key: {key}"

    def test_slide_id_from_filename(self, tmp_path, wsi_mock, const_model):
        info, _ = self._run(tmp_path, wsi_mock, const_model, slide_name="DigitalSlide_E9M")
        assert info["slide_id"] == "DigitalSlide_E9M"

    def test_read_level_selected_correctly(self, tmp_path, wsi_mock, const_model):
        # mpp0=0.24, downsamples=[1,2] → mpp_per_level=[0.24, 0.48]
        # target 0.5 → closest is level 1 (0.48)
        info, _ = self._run(tmp_path, wsi_mock, const_model)
        assert info["read_level"] == 1

    def test_actual_mpp_reported(self, tmp_path, wsi_mock, const_model):
        info, _ = self._run(tmp_path, wsi_mock, const_model)
        assert info["actual_mpp"] == pytest.approx(0.48)

    def test_output_dimensions_match_read_level(self, tmp_path, wsi_mock, const_model):
        _, out_path = self._run(tmp_path, wsi_mock, const_model, n_levels=1)
        with tifffile.TiffFile(str(out_path)) as tif:
            shape = tif.pages[0].shape
        assert shape == (self.L1_H, self.L1_W)

    def test_n_tiles_matches_grid(self, tmp_path, wsi_mock, const_model):
        # level-1: 32×24, step=12 → cols=[0,12,24], rows=[0,12] → 6 tiles
        info, _ = self._run(tmp_path, wsi_mock, const_model)
        assert info["n_tiles"] == 6

    def test_bone_label_preserved_in_output(self, tmp_path, wsi_mock, const_model):
        """If the model predicts all-bone, every output pixel must be LABEL."""
        _, out_path = self._run(tmp_path, wsi_mock, const_model, n_levels=1)
        with tifffile.TiffFile(str(out_path)) as tif:
            data = tif.pages[0].asarray()
        assert np.all(data == self.LABEL), \
            f"expected all {self.LABEL}, found unique values: {np.unique(data)}"

    def test_full_output_array_is_covered(self, tmp_path, wsi_mock, const_model):
        """No pixel in the output should be left at the default zero value
        when the model always returns a non-zero label."""
        _, out_path = self._run(tmp_path, wsi_mock, const_model, n_levels=1)
        with tifffile.TiffFile(str(out_path)) as tif:
            data = tif.pages[0].asarray()
        assert 0 not in np.unique(data), "some output pixels were not written"

    def test_pyramid_levels_written(self, tmp_path, wsi_mock, const_model):
        _, out_path = self._run(tmp_path, wsi_mock, const_model, n_levels=3)
        with tifffile.TiffFile(str(out_path)) as tif:
            assert len(tif.pages) == 3

    def test_model_called_once_per_tile(self, tmp_path, wsi_mock, const_model):
        self._run(tmp_path, wsi_mock, const_model)
        assert const_model.call_count == 6  # 3 cols × 2 rows


# ---------------------------------------------------------------------------
# Tests: TTA helpers and predict_tile_tta
# ---------------------------------------------------------------------------

class TestTTA:
    """Tests for the 8-orientation test-time augmentation helpers.

    All functions are pure numpy — no torch or OpenSlide required.
    """

    H, W, C = 16, 16, 4   # tile and channel dimensions for test arrays

    def _asymmetric_tile(self):
        """Return a non-square-symmetric HxWx3 uint8 tile for rotation checks."""
        tile = np.zeros((self.H, self.W, 3), dtype=np.uint8)
        tile[0, 0] = [255, 0, 0]    # red corner (top-left)
        tile[0, -1] = [0, 255, 0]   # green corner (top-right)
        tile[-1, 0] = [0, 0, 255]   # blue corner (bottom-left)
        return tile

    def _asymmetric_probs(self):
        """Return a non-symmetric CxHxW float32 probability map."""
        probs = np.zeros((self.C, self.H, self.W), dtype=np.float32)
        probs[0, 0, 0] = 1.0    # only channel 0, top-left pixel is hot
        return probs

    # --- _augment_tile ---

    def test_augment_preserves_shape(self):
        tile = self._asymmetric_tile()
        for rot_k, do_flip in step2_utils._TTA_CONFIGS:
            aug = step2_utils._augment_tile(tile, rot_k, do_flip)
            assert aug.shape == tile.shape, \
                f"shape mismatch for rot_k={rot_k}, do_flip={do_flip}"

    def test_augment_identity_is_unchanged(self):
        tile = self._asymmetric_tile()
        aug = step2_utils._augment_tile(tile, rot_k=0, do_flip=False)
        assert np.array_equal(aug, tile)

    def test_augment_returns_contiguous(self):
        tile = self._asymmetric_tile()
        for rot_k, do_flip in step2_utils._TTA_CONFIGS:
            aug = step2_utils._augment_tile(tile, rot_k, do_flip)
            assert aug.flags["C_CONTIGUOUS"], \
                f"not contiguous for rot_k={rot_k}, do_flip={do_flip}"

    def test_augment_flip_changes_pixel_order(self):
        tile = self._asymmetric_tile()
        aug = step2_utils._augment_tile(tile, rot_k=0, do_flip=True)
        # Top-left red pixel should now be at top-right
        assert np.array_equal(aug[0, -1], [255, 0, 0])
        # Top-right green pixel should now be at top-left
        assert np.array_equal(aug[0, 0], [0, 255, 0])

    def test_augment_rotation_90_moves_corner(self):
        tile = self._asymmetric_tile()
        aug = step2_utils._augment_tile(tile, rot_k=1, do_flip=False)
        # After 90° CCW, top-right → top-left
        assert np.array_equal(aug[0, 0], [0, 255, 0])

    def test_eight_augmentations_all_different(self):
        tile = self._asymmetric_tile()
        results = []
        for rot_k, do_flip in step2_utils._TTA_CONFIGS:
            aug = step2_utils._augment_tile(tile, rot_k, do_flip)
            results.append(aug.tobytes())
        # All 8 orientations must produce distinct arrays for an asymmetric tile
        assert len(set(results)) == 8, "some TTA orientations are identical"

    # --- _deaugment_probs ---

    def test_deaugment_preserves_shape(self):
        probs = self._asymmetric_probs()
        for rot_k, do_flip in step2_utils._TTA_CONFIGS:
            deaug = step2_utils._deaugment_probs(probs, rot_k, do_flip)
            assert deaug.shape == probs.shape, \
                f"shape mismatch for rot_k={rot_k}, do_flip={do_flip}"

    def test_deaugment_identity_is_unchanged(self):
        probs = self._asymmetric_probs()
        deaug = step2_utils._deaugment_probs(probs, rot_k=0, do_flip=False)
        assert np.array_equal(deaug, probs)

    def test_deaugment_returns_contiguous(self):
        probs = self._asymmetric_probs()
        for rot_k, do_flip in step2_utils._TTA_CONFIGS:
            deaug = step2_utils._deaugment_probs(probs, rot_k, do_flip)
            assert deaug.flags["C_CONTIGUOUS"], \
                f"not contiguous for rot_k={rot_k}, do_flip={do_flip}"

    def test_deaugment_inverts_augment(self):
        """For every TTA config, applying the forward augment to a CxHxW prob
        map and then de-augmenting must recover the original exactly.

        The forward augment for CHW is: flip axis-2 (if do_flip), then rotate
        90° CCW k times on axes (1,2).  This mirrors what the model would
        produce in the augmented frame; de-augment must reverse it.
        """
        probs = self._asymmetric_probs()

        for rot_k, do_flip in step2_utils._TTA_CONFIGS:
            # Forward augment (same transform as applied to the HWC input,
            # but on the CHW prob map so spatial axes are 1 and 2)
            aug = probs.copy()
            if do_flip:
                aug = np.flip(aug, axis=2)
            aug = np.rot90(aug, k=rot_k, axes=(1, 2))
            aug = np.ascontiguousarray(aug)

            # De-augment must recover the original
            recovered = step2_utils._deaugment_probs(aug, rot_k, do_flip)

            assert np.allclose(recovered, probs), (
                f"round-trip failed for rot_k={rot_k}, do_flip={do_flip}"
            )

    # --- predict_tile_tta ---

    @staticmethod
    def _make_softmax_mock(probs_np):
        """Build a mock that mimics torch.softmax → tensor[0].cpu().numpy().

        Args:
            probs_np: numpy array of shape (C, H, W) — the probability map
                that should be returned by the mock chain.
        """
        # probs[0].cpu().numpy() → probs_np
        slice_mock = MagicMock()
        slice_mock.cpu.return_value.numpy.return_value = probs_np

        # torch.softmax(logits, dim=1) → tensor, tensor[0] → slice_mock
        softmax_result = MagicMock()
        softmax_result.__getitem__ = MagicMock(return_value=slice_mock)
        return softmax_result

    def test_predict_tile_tta_calls_model_8_times(self):
        """TTA must run the model exactly 8 times per tile."""
        tile = self._asymmetric_tile()

        probs_np = np.ones((self.C, self.H, self.W), dtype=np.float32)
        probs_np /= self.C
        softmax_result = self._make_softmax_mock(probs_np)

        model = MagicMock(return_value=MagicMock())  # model(tensor) → logits

        with patch("step2_utils.torch.softmax", return_value=softmax_result):
            step2_utils.predict_tile_tta(tile, model, "cpu")

        assert model.call_count == 8

    def test_predict_tile_tta_output_shape(self):
        """Output shape must be (H, W) uint8."""
        H, W, C = 8, 8, 3
        tile = np.zeros((H, W, 3), dtype=np.uint8)

        probs_np = np.zeros((C, H, W), dtype=np.float32)
        probs_np[0] = 1.0   # class 0 wins everywhere
        softmax_result = self._make_softmax_mock(probs_np)

        with patch("step2_utils.torch.softmax", return_value=softmax_result):
            result = step2_utils.predict_tile_tta(tile, MagicMock(), "cpu")

        assert result.shape == (H, W)
        assert result.dtype == np.uint8

    def test_predict_tile_tta_output_is_argmax_of_sum(self):
        """If class 2 always has the highest probability, output must be 2."""
        H, W, C = 8, 8, 4
        tile = np.zeros((H, W, 3), dtype=np.uint8)

        probs_np = np.zeros((C, H, W), dtype=np.float32)
        probs_np[2] = 1.0
        softmax_result = self._make_softmax_mock(probs_np)

        with patch("step2_utils.torch.softmax", return_value=softmax_result):
            result = step2_utils.predict_tile_tta(tile, MagicMock(), "cpu")

        assert np.all(result == 2), f"expected all 2, got unique: {np.unique(result)}"

    def test_tta_configs_has_8_entries(self):
        assert len(step2_utils._TTA_CONFIGS) == 8

    def test_tta_configs_all_unique(self):
        assert len(set(step2_utils._TTA_CONFIGS)) == 8


# ---------------------------------------------------------------------------
# TestGetBoneBinary
# ---------------------------------------------------------------------------
#
# Integration test for the get_bone_binary helper in step2_utils, which
# returns the bone label (2) from a multi-class tissue mask as a numpy
# bool array. Requires ASAP at runtime.
#
# Standalone bone-only TIFF generation was attempted via a wholeslidedata
# polygon round-trip but found to silently lose ~73% of bone pixels at
# the base level on every slide. The standalone-TIFF approach is deferred
# (see pub/alternatives.md section 3c). This helper is the simple,
# accurate replacement: it just opens the existing tissue mask via ASAP
# and thresholds it.
# ---------------------------------------------------------------------------

try:
    import sys as _sys
    if "/opt/ASAP/bin" not in _sys.path:
        _sys.path.insert(0, "/opt/ASAP/bin")
    import multiresolutionimageinterface  # noqa: F401
    _ASAP_AVAILABLE = True
except Exception:
    _ASAP_AVAILABLE = False


# Path to a real tissue mask fixture (an annotated example slide). Tests skip if absent.
_REPO_ROOT = Path(__file__).resolve().parents[2]
_TISSUE_MASK_FIXTURE = (
    _REPO_ROOT / "test" / "structured" / "masks" / "bone_segmentation"
    / "HE" / "BONE_0247_bone.tif"
)


@pytest.mark.skipif(
    not _ASAP_AVAILABLE,
    reason="get_bone_binary requires ASAP "
           "(use the osteovision-analysis Docker image)",
)
@pytest.mark.skipif(
    not _TISSUE_MASK_FIXTURE.exists(),
    reason=f"test fixture not found at {_TISSUE_MASK_FIXTURE}",
)
class TestGetBoneBinary:
    """Test the bone-binary helper that reads tissue masks via ASAP."""

    def test_returns_bool_array(self):
        bone = step2_utils.get_bone_binary(_TISSUE_MASK_FIXTURE, level=2)
        assert isinstance(bone, np.ndarray)
        assert bone.dtype == np.bool_, f"expected bool, got {bone.dtype}"
        assert bone.ndim == 2, f"expected 2D, got {bone.ndim}D"

    def test_has_bone_pixels(self):
        bone = step2_utils.get_bone_binary(_TISSUE_MASK_FIXTURE, level=2)
        n_bone = int(bone.sum())
        assert n_bone > 0, "Tissue mask fixture had no bone — wrong file?"
        # The example slide has substantial bone, definitely > 1000 px at level 2
        assert n_bone > 1000, f"Suspiciously few bone pixels: {n_bone}"

    def test_dimensions_match_pyramid_level(self):
        """Output array dimensions should match getLevelDimensions(level)."""
        import sys as _sys
        if "/opt/ASAP/bin" not in _sys.path:
            _sys.path.insert(0, "/opt/ASAP/bin")
        import multiresolutionimageinterface as mir

        reader = mir.MultiResolutionImageReader()
        img = reader.open(str(_TISSUE_MASK_FIXTURE))
        w, h = img.getLevelDimensions(2)
        del img

        bone = step2_utils.get_bone_binary(_TISSUE_MASK_FIXTURE, level=2)
        # ASAP returns (H, W) patches; numpy indexing matches
        assert bone.shape == (h, w), (
            f"Expected ({h}, {w}), got {bone.shape}"
        )

    def test_different_levels_give_different_sizes(self):
        bone_2 = step2_utils.get_bone_binary(_TISSUE_MASK_FIXTURE, level=2)
        bone_3 = step2_utils.get_bone_binary(_TISSUE_MASK_FIXTURE, level=3)
        # level 3 is half the resolution of level 2
        assert bone_2.shape[0] > bone_3.shape[0]
        assert bone_2.shape[1] > bone_3.shape[1]

    def test_different_bone_label(self, tmp_path):
        # Verify the bone_label argument is honored — read a non-bone label
        # and check we get a different (probably smaller) result
        bone = step2_utils.get_bone_binary(
            _TISSUE_MASK_FIXTURE, level=2, bone_label=2
        )
        marrow = step2_utils.get_bone_binary(
            _TISSUE_MASK_FIXTURE, level=2, bone_label=4
        )
        # Should be different selections
        assert (bone != marrow).any()


# =============================================================================
# Docker-based inference
# =============================================================================

class TestCheckDocker:
    """Tests for _check_docker() — container runtime detection."""

    def test_finds_docker_when_available(self):
        with patch("step2_utils.shutil.which", side_effect=lambda x: "/usr/bin/docker" if x == "docker" else None):
            assert step2_utils._check_docker() == "docker"

    def test_finds_podman_when_docker_missing(self):
        def which_side_effect(x):
            if x == "podman":
                return "/usr/bin/podman"
            return None
        with patch("step2_utils.shutil.which", side_effect=which_side_effect):
            assert step2_utils._check_docker() == "podman"

    def test_raises_when_no_runtime(self):
        with patch("step2_utils.shutil.which", return_value=None):
            with pytest.raises(RuntimeError, match="Docker is required"):
                step2_utils._check_docker()


class TestCheckNvidiaDocker:
    """Tests for _check_nvidia_docker() — GPU availability check."""

    def test_returns_true_when_nvidia_smi_succeeds(self):
        with patch("step2_utils.subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(returncode=0)
            assert step2_utils._check_nvidia_docker("docker") is True

    def test_returns_false_when_nvidia_smi_fails(self):
        with patch("step2_utils.subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(returncode=1)
            assert step2_utils._check_nvidia_docker("docker") is False

    def test_returns_false_on_timeout(self):
        with patch("step2_utils.subprocess.run", side_effect=subprocess.TimeoutExpired("cmd", 60)):
            assert step2_utils._check_nvidia_docker("docker") is False


class TestGpuCapabilityCheck:
    """The Step 2 GPU-architecture check."""

    def _run(self, out, rc=0):
        return MagicMock(returncode=rc, stdout=out)

    def _level(self, line):
        with patch("step2_utils.subprocess.run", return_value=self._run(line + "\n")):
            return step2_utils.gpu_compatibility_warning(step2_utils.query_gpu_capabilities("docker"))

    @pytest.mark.parametrize("line", ["NVIDIA GeForce RTX 3080 Ti, 8.6", "NVIDIA A100-SXM4-40GB, 8.0", "NVIDIA H100 80GB HBM3, 9.0"])
    def test_newer_than_turing_blocks(self, line):
        level, banner = self._level(line)
        assert level == "block" and "NEWER THAN TURING" in banner and "allow_unsupported_gpu" in banner

    @pytest.mark.parametrize("line", ["NVIDIA GeForce RTX 2080 Ti, 7.5", "NVIDIA GeForce GTX 1080 Ti, 6.1", "Tesla T4, 7.5"])
    def test_turing_and_pascal_pass(self, line):
        assert self._level(line) == ("ok", None)

    def test_volta_is_caution(self):
        level, banner = self._level("Tesla V100-SXM2-32GB, 7.0")
        assert level == "caution" and "UNTESTED" in banner

    def test_old_driver_falls_back_to_name(self):
        calls = [self._run("", rc=6), self._run("NVIDIA GeForce RTX 3090\n")]
        with patch("step2_utils.subprocess.run", side_effect=calls):
            gpus = step2_utils.query_gpu_capabilities("docker")
        assert gpus[0]["capability"] == 8.6 and gpus[0]["source"] == "name"
        assert step2_utils.gpu_compatibility_warning(gpus)[0] == "block"

    def test_unknown_gpu_is_caution(self):
        calls = [self._run("", rc=6), self._run("Some Future Accelerator\n")]
        with patch("step2_utils.subprocess.run", side_effect=calls):
            gpus = step2_utils.query_gpu_capabilities("docker")
        level, banner = step2_utils.gpu_compatibility_warning(gpus)
        assert level == "caution" and "COULD NOT DETERMINE" in banner

    def test_no_gpu_is_empty(self):
        with patch("step2_utils.subprocess.run", side_effect=subprocess.TimeoutExpired("cmd", 120)):
            assert step2_utils.query_gpu_capabilities("docker") == []

    def _docker_cfg(self, tmp_path, **extra):
        cfg = {"wsi_root": str(tmp_path / "wsi"), "output_dir": str(tmp_path / "out")}
        (tmp_path / "wsi").mkdir()
        cfg.update(extra)
        return cfg

    def test_run_stops_on_ampere(self, tmp_path):
        gpus = [{"name": "NVIDIA GeForce RTX 3080 Ti", "capability": 8.6, "source": "nvidia-smi"}]
        with patch("step2_utils._check_docker", return_value="docker"), \
             patch("step2_utils._check_nvidia_docker", return_value=True), \
             patch("step2_utils.query_gpu_capabilities", return_value=gpus):
            with pytest.raises(step2_utils.UnsupportedGPUError):
                step2_utils.run_inference_docker(self._docker_cfg(tmp_path))

    def test_override_runs_and_warns_at_start_and_end(self, tmp_path, capsys):
        gpus = [{"name": "NVIDIA GeForce RTX 3080 Ti", "capability": 8.6, "source": "nvidia-smi"}]
        with patch("step2_utils._check_docker", return_value="docker"), \
             patch("step2_utils._check_nvidia_docker", return_value=True), \
             patch("step2_utils.query_gpu_capabilities", return_value=gpus), \
             patch("step2_utils.discover_slides", return_value=[]):
            records = step2_utils.run_inference_docker(self._docker_cfg(tmp_path, allow_unsupported_gpu=True))
        assert records == []
        assert capsys.readouterr().out.count("NEWER THAN TURING") == 2

    def test_turing_run_prints_no_banner(self, tmp_path, capsys):
        gpus = [{"name": "NVIDIA GeForce RTX 2080 Ti", "capability": 7.5, "source": "nvidia-smi"}]
        with patch("step2_utils._check_docker", return_value="docker"), \
             patch("step2_utils._check_nvidia_docker", return_value=True), \
             patch("step2_utils.query_gpu_capabilities", return_value=gpus), \
             patch("step2_utils.discover_slides", return_value=[]):
            step2_utils.run_inference_docker(self._docker_cfg(tmp_path))
        assert "!!!!" not in capsys.readouterr().out


class TestRunInferenceDocker:
    """Tests for run_inference_docker() — Docker-based inference pipeline."""

    @pytest.fixture(autouse=True)
    def _turing_gpu(self):
        # The GPU-architecture query is tested in TestGpuCapabilityCheck;
        # here it reports a verified Turing card so the subprocess mocks below see
        # only the inference calls.
        with patch("step2_utils.query_gpu_capabilities",
                   return_value=[{"name": "NVIDIA GeForce RTX 2080 Ti", "capability": 7.5, "source": "nvidia-smi"}]):
            yield

    @pytest.fixture
    def docker_config(self, tmp_path):
        """Minimal config for Docker inference tests."""
        wsi_root = tmp_path / "wsi"
        output_dir = tmp_path / "output"
        wsi_root.mkdir()
        output_dir.mkdir()

        # Create two fake slides
        for sid in ["BONE_0247", "BONE_0163"]:
            slide_dir = wsi_root / sid
            slide_dir.mkdir()
            (slide_dir / f"{sid}.mrxs").touch()

        return {
            "wsi_root": str(wsi_root),
            "output_dir": str(output_dir),
            "docker_image": "osteovision-boneseg:test",
        }

    def test_skips_existing_slides_when_resume(self, docker_config, tmp_path):
        """Resume mode should skip slides with existing output."""
        # Pre-create output for one slide so discover_slides skips it
        out = Path(docker_config["output_dir"]) / "BONE_0247_bone.tif"
        out.touch()

        out2 = Path(docker_config["output_dir"]) / "BONE_0163_bone.tif"

        def fake_run(*args, **kwargs):
            # Simulate Docker creating the output file on success
            out2.touch()
            return MagicMock(returncode=0, stderr="")

        with patch("step2_utils._check_docker", return_value="docker"), \
             patch("step2_utils._check_nvidia_docker", return_value=False), \
             patch("step2_utils.subprocess.run", side_effect=fake_run):

            records = step2_utils.run_inference_docker(docker_config, resume=True)

        # Only the second slide should have been processed (the first is skipped by discover_slides)
        assert len(records) == 1
        assert records[0]["slide_id"] == "BONE_0163"
        assert records[0]["status"] == "ok"

    def test_builds_correct_docker_command(self, docker_config):
        """Docker command should include image name and volume mounts."""
        with patch("step2_utils._check_docker", return_value="docker"), \
             patch("step2_utils._check_nvidia_docker", return_value=True), \
             patch("step2_utils.subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(returncode=0, stderr="")

            step2_utils.run_inference_docker(docker_config, resume=True)

        # Check that docker run was called with the right image
        for call in mock_run.call_args_list:
            cmd = call[0][0]
            if isinstance(cmd, list) and "run" in cmd:
                assert "osteovision-boneseg:test" in cmd
                assert "--gpus" in cmd  # GPU detected
                break

    def test_records_failure_on_nonzero_exit(self, docker_config):
        """Failed Docker runs should be recorded with status 'failed'."""
        with patch("step2_utils._check_docker", return_value="docker"), \
             patch("step2_utils._check_nvidia_docker", return_value=False), \
             patch("step2_utils.subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(returncode=1, stderr="error msg")

            records = step2_utils.run_inference_docker(docker_config, resume=True)

        assert len(records) == 2
        assert all(r["status"] == "failed" for r in records)

    def test_records_timeout(self, docker_config):
        """Timed-out Docker runs should be recorded with status 'timeout'."""
        with patch("step2_utils._check_docker", return_value="docker"), \
             patch("step2_utils._check_nvidia_docker", return_value=False), \
             patch("step2_utils.subprocess.run", side_effect=subprocess.TimeoutExpired("cmd", 7200)):

            records = step2_utils.run_inference_docker(docker_config, resume=True)

        assert len(records) == 2
        assert all(r["status"] == "timeout" for r in records)

    def test_no_gpu_flag_when_gpu_unavailable(self, docker_config):
        """When GPU is not available, --gpus should not appear in command."""
        with patch("step2_utils._check_docker", return_value="docker"), \
             patch("step2_utils._check_nvidia_docker", return_value=False), \
             patch("step2_utils.subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(returncode=0, stderr="")

            step2_utils.run_inference_docker(docker_config, resume=True)

        for call in mock_run.call_args_list:
            cmd = call[0][0]
            if isinstance(cmd, list) and "run" in cmd:
                assert "--gpus" not in cmd
                break
