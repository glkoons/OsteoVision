"""
step2_utils.py — Bone Segmentation Inference Utilities
OsteoVision Pipeline — Step 2

Runs tile-based bone segmentation on whole-slide images (WSIs) using a
pre-trained TorchScript model. Each slide is processed in overlapping tiles
to avoid boundary artefacts. Output is a multi-resolution pyramidal TIFF
with integer class labels (0–6), where label 2 = bone core.

Model format
------------
The model must be saved as a TorchScript file (.pt) using torch.jit.save().
It must accept a (1, 3, H, W) float32 tensor in [0, 1] range and return a
(1, num_classes, H, W) logit tensor.  See README.md for download instructions.

Dependencies
------------
torch >= 1.11
openslide-python >= 1.3
tifffile >= 2021.0
numpy >= 1.24
pyyaml >= 6.0
"""

import csv
import logging
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import tifffile
import yaml

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Optional dependency imports with actionable error messages
# ---------------------------------------------------------------------------

try:
    import openslide
    _OPENSLIDE_AVAILABLE = True
except ImportError:
    _OPENSLIDE_AVAILABLE = False

try:
    import torch
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

def load_config(config_path):
    """Load and validate the YAML configuration file.

    Args:
        config_path (str or Path): Path to the config.yaml file.

    Returns:
        dict: Validated configuration dictionary.

    Raises:
        FileNotFoundError: If the config file does not exist.
        ValueError: If a required key is missing from the config.
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(
            f"Config file not found: {config_path}\n"
            "Copy config_template.yaml to config.yaml and fill in your paths."
        )

    with open(config_path, encoding="utf-8") as fh:
        config = yaml.safe_load(fh)

    required_keys = ["wsi_root", "output_dir"]
    missing = [k for k in required_keys if k not in config]
    if missing:
        raise ValueError(
            f"Config is missing required keys: {missing}\n"
            "See config_template.yaml for the full list of required settings."
        )

    return config


# ---------------------------------------------------------------------------
# WSI metadata helpers
# ---------------------------------------------------------------------------

def _require_openslide():
    """Raise ImportError if openslide is not available."""
    if not _OPENSLIDE_AVAILABLE:
        raise ImportError(
            "openslide-python is required for WSI operations. "
            "Install via: conda install -c conda-forge openslide-python\n"
            "On Windows, also install the OpenSlide binaries from "
            "https://openslide.org/download/ and add them to PATH."
        )


def get_wsi_mpp(wsi_path):
    """Read the microns-per-pixel (MPP) value from a WSI file.

    MPP describes the physical size of one level-0 pixel.  For the scanner
    used in this study, MPP ≈ 0.24 µm/px.

    Args:
        wsi_path (str or Path): Path to the whole-slide image.

    Returns:
        float: MPP at WSI level 0 (µm/px).

    Raises:
        ValueError: If MPP metadata cannot be read from the file.
    """
    _require_openslide()
    with openslide.OpenSlide(str(wsi_path)) as wsi:
        mpp_str = wsi.properties.get("openslide.mpp-x")
        if mpp_str is None:
            raise ValueError(
                f"Could not read MPP from {wsi_path}. "
                "The file may be missing scanner calibration metadata."
            )
        return float(mpp_str)


def select_wsi_level(wsi_path, target_mpp):
    """Select the WSI pyramid level whose resolution is closest to target_mpp.

    WSI files store the image at multiple downsampled resolutions (a pyramid).
    This function picks the level whose effective µm/px value is nearest to
    target_mpp, which avoids unnecessary upsampling during inference.

    Args:
        wsi_path (str or Path): Path to the WSI file.
        target_mpp (float): Desired resolution in µm/px (e.g. 0.5).

    Returns:
        tuple: (level_index, actual_mpp) — the zero-based index of the chosen
               level and its effective resolution in µm/px.
    """
    _require_openslide()
    with openslide.OpenSlide(str(wsi_path)) as wsi:
        mpp0 = float(wsi.properties.get("openslide.mpp-x", 0.24))
        downsamples = list(wsi.level_downsamples)

    mpp_per_level = [mpp0 * ds for ds in downsamples]
    best = min(range(len(mpp_per_level)),
               key=lambda k: abs(mpp_per_level[k] - target_mpp))
    return best, mpp_per_level[best]


# ---------------------------------------------------------------------------
# Model loading and tile inference
# ---------------------------------------------------------------------------

def load_model(model_path, device=None):
    """Load a TorchScript bone segmentation model from disk.

    The model must have been saved with torch.jit.save().  It should accept
    a (1, 3, H, W) float32 tensor and return (1, num_classes, H, W) logits.

    Args:
        model_path (str or Path): Path to the .pt TorchScript model file.
        device (str or torch.device, optional): Target device ("cuda", "cpu",
            or a torch.device). If None, CUDA is used when available.

    Returns:
        tuple: (model, device) — model in eval mode and the torch.device used.

    Raises:
        FileNotFoundError: If the model file does not exist.
    """
    if not _TORCH_AVAILABLE:
        raise ImportError(
            "PyTorch is required for bone segmentation inference.\n"
            "See https://pytorch.org/get-started/locally/ for installation.\n"
            "Example: conda install pytorch torchvision -c pytorch"
        )

    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}\n"
            "See README.md for instructions on downloading the pre-trained model."
        )

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)

    logger.info(f"Loading model: {model_path}  (device: {device})")
    model = torch.jit.load(str(model_path), map_location=device)
    model.eval()

    return model, device


def _normalise_tile(tile_rgb):
    """Convert an RGB tile to a normalised float32 tensor for model input.

    Converts from uint8 HxWx3 numpy array to float32 1xCxHxW PyTorch tensor
    with pixel values in [0, 1].

    Args:
        tile_rgb (np.ndarray): Shape (H, W, 3), dtype uint8.

    Returns:
        torch.Tensor: Shape (1, 3, H, W), dtype float32.
    """
    arr = tile_rgb.astype(np.float32) / 255.0   # HxWx3 → [0, 1]
    arr = np.transpose(arr, (2, 0, 1))            # 3xHxW
    arr = arr[np.newaxis, ...]                    # 1x3xHxW
    return torch.from_numpy(arr)


def predict_tile(tile_rgb, model, device):
    """Run bone segmentation inference on a single RGB tile.

    Args:
        tile_rgb (np.ndarray): Shape (H, W, 3) uint8 RGB array from the WSI.
        model: Loaded TorchScript model in eval mode.
        device (torch.device): Device to run inference on.

    Returns:
        np.ndarray: Shape (H, W) uint8 label map. Label 2 = bone core.
    """
    tensor = _normalise_tile(tile_rgb).to(device)
    with torch.no_grad():
        logits = model(tensor)          # (1, num_classes, H, W)
    labels = logits.argmax(dim=1)       # (1, H, W)
    return labels[0].cpu().numpy().astype(np.uint8)


# ---------------------------------------------------------------------------
# Test-time augmentation (TTA)
# ---------------------------------------------------------------------------

# All 8 orientation combinations: 4 rotations × 2 flip states.
# Each entry is (rot_k, do_flip) where rot_k is the number of 90° CCW rotations
# and do_flip is whether to flip the tile horizontally before rotating.
_TTA_CONFIGS = [
    (rot_k, do_flip)
    for rot_k in range(4)
    for do_flip in (False, True)
]


def _augment_tile(tile_hwc, rot_k, do_flip):
    """Apply one TTA orientation to an HxWx3 input tile.

    Applies horizontal flip (if do_flip), then rotates 90° CCW rot_k times.
    Returns a contiguous copy (required because np.rot90 returns a view).

    Args:
        tile_hwc (np.ndarray): Shape (H, W, 3) uint8 input tile.
        rot_k (int): Number of 90° CCW rotations (0–3).
        do_flip (bool): If True, flip left-right before rotating.

    Returns:
        np.ndarray: Augmented tile, shape (H, W, 3), contiguous.
    """
    if do_flip:
        tile_hwc = np.fliplr(tile_hwc)
    tile_hwc = np.rot90(tile_hwc, k=rot_k, axes=(0, 1))
    return np.ascontiguousarray(tile_hwc)


def _deaugment_probs(probs_chw, rot_k, do_flip):
    """Invert one TTA orientation on a CxHxW probability map.

    Applies the exact inverse of _augment_tile: rotate -rot_k, then
    un-flip (flip is its own inverse).

    Args:
        probs_chw (np.ndarray): Shape (C, H, W) float32 softmax probability map.
        rot_k (int): The rot_k used in _augment_tile.
        do_flip (bool): The do_flip used in _augment_tile.

    Returns:
        np.ndarray: De-augmented probability map, shape (C, H, W), contiguous.
    """
    probs_chw = np.rot90(probs_chw, k=-rot_k, axes=(1, 2))
    if do_flip:
        probs_chw = np.flip(probs_chw, axis=2)
    return np.ascontiguousarray(probs_chw)


def predict_tile_tta(tile_rgb, model, device):
    """Run bone segmentation with 8-orientation test-time augmentation.

    For each of the 8 orientations (4 rotations × 2 flip states):
      1. Augment the input tile.
      2. Run the model.
      3. Apply softmax to get probabilities.
      4. De-augment the probability map back to the original orientation.
    The final prediction is the argmax of the summed probability maps.

    This typically reduces boundary artefacts and improves label consistency
    at the cost of 8× more model calls per tile.

    Args:
        tile_rgb (np.ndarray): Shape (H, W, 3) uint8 RGB array from the WSI.
        model: Loaded TorchScript model in eval mode.
        device (torch.device): Device to run inference on.

    Returns:
        np.ndarray: Shape (H, W) uint8 label map. Label 2 = bone core.
    """
    accumulated = None

    for rot_k, do_flip in _TTA_CONFIGS:
        aug = _augment_tile(tile_rgb, rot_k, do_flip)
        tensor = _normalise_tile(aug).to(device)

        with torch.no_grad():
            logits = model(tensor)                   # (1, C, H, W)
            # Softmax converts logits to class probabilities
            probs = torch.softmax(logits, dim=1)     # (1, C, H, W)

        probs_np = probs[0].cpu().numpy()            # (C, H, W)
        probs_np = _deaugment_probs(probs_np, rot_k, do_flip)

        if accumulated is None:
            accumulated = probs_np
        else:
            accumulated += probs_np

    labels = np.argmax(accumulated, axis=0)          # (H, W)
    return labels.astype(np.uint8)


# ---------------------------------------------------------------------------
# Pyramidal TIFF output
# ---------------------------------------------------------------------------

def write_pyramidal_tiff(data, output_path, base_mpp, n_levels=9):
    """Write a 2D label array as a multi-resolution pyramidal TIFF.

    Successive pyramid levels are computed by 2× nearest-neighbour
    downsampling, which preserves integer label values.  The base
    resolution is stored in the TIFF metadata so downstream tools can
    read the correct µm/px value for any level.

    Args:
        data (np.ndarray): 2D uint8 label array at the finest resolution.
        output_path (str or Path): Destination file path (will be created).
        base_mpp (float): Pixel size of the base level in µm/px.
        n_levels (int): Total number of pyramid levels to write (including
            the base).  Each level is 2× coarser than the previous.
            Default: 9 (matches the reference bone mask pyramid depth).
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Build pyramid by successive 2× nearest-neighbour downsampling
    levels = [data]
    current = data
    for _ in range(n_levels - 1):
        current = current[::2, ::2]
        levels.append(current)

    write_options = dict(
        tile=(512, 512),
        compression="zlib",
        photometric="minisblack",
    )

    with tifffile.TiffWriter(str(output_path), bigtiff=True) as tif:
        for k, level_data in enumerate(levels):
            level_mpp = base_mpp * (2 ** k)
            pixels_per_um = 1.0 / level_mpp
            # SubFileType 0 = full-resolution page; 1 = reduced-resolution page
            tif.write(
                level_data,
                subfiletype=0 if k == 0 else 1,
                resolution=(pixels_per_um, pixels_per_um),
                resolutionunit="MICROMETER",
                metadata={"axes": "YX"},
                **write_options,
            )


# ---------------------------------------------------------------------------
# Per-slide inference
# ---------------------------------------------------------------------------

def run_slide_inference(
    wsi_path,
    output_path,
    model,
    device,
    read_mpp=0.5,
    tile_size=512,
    tile_overlap=64,
    n_pyramid_levels=9,
    use_tta=False,
):
    """Run tile-based bone segmentation on one whole-slide image.

    The WSI is processed in overlapping tiles to avoid label discontinuities
    at tile boundaries.  The overlap region is taken from the *right* tile on
    horizontal seams and from the *lower* tile on vertical seams, so each
    position in the output comes from exactly one model prediction.

    Processing steps per tile:
    1. Read RGB pixels from the WSI at the chosen pyramid level.
    2. Pad to tile_size×tile_size if the tile is smaller (edge tiles).
    3. Run the segmentation model to obtain a label map (or TTA ensemble).
    4. Write the non-overlapping centre region into the output array.
    5. After all tiles: write the assembled array as a pyramidal TIFF.

    Args:
        wsi_path (str or Path): Input WSI file.
        output_path (str or Path): Output label TIFF path.
        model: Loaded TorchScript model.
        device (torch.device): Device to run inference on.
        read_mpp (float): Resolution to read WSI tiles at (µm/px). Default: 0.5.
        tile_size (int): Tile width and height in pixels. Default: 512.
        tile_overlap (int): Overlap between adjacent tiles in pixels.
            Half the overlap is added on each side of tile boundaries.
            Default: 64.
        n_pyramid_levels (int): Number of pyramid levels in the output TIFF.
            Default: 9.
        use_tta (bool): If True, run 8-orientation test-time augmentation and
            average softmax probabilities before taking argmax.  Improves
            label consistency at the cost of 8× more model calls.  Default: False.

    Returns:
        dict: Processing summary with keys:
            slide_id, read_level, actual_mpp, width_px, height_px,
            n_tiles, output_path.
    """
    wsi_path = Path(wsi_path)
    slide_id = wsi_path.stem

    _require_openslide()
    with openslide.OpenSlide(str(wsi_path)) as wsi:
        mpp0 = float(wsi.properties.get("openslide.mpp-x", 0.24))
        downsamples = list(wsi.level_downsamples)
        mpp_per_level = [mpp0 * ds for ds in downsamples]

        # Pick the WSI pyramid level closest to the requested read_mpp
        read_level = min(range(len(mpp_per_level)),
                         key=lambda k: abs(mpp_per_level[k] - read_mpp))
        actual_mpp = mpp_per_level[read_level]
        level_w, level_h = wsi.level_dimensions[read_level]  # (W, H)
        scale = downsamples[read_level]  # level-0 pixels per level pixel

        logger.info(
            f"  Level {read_level}: {level_w}×{level_h} px "
            f"@ {actual_mpp:.4f} µm/px"
        )

        # Allocate full output array for this slide
        output = np.zeros((level_h, level_w), dtype=np.uint8)

        # Tiling: step = tile_size - overlap so adjacent tiles overlap
        # by tile_overlap pixels on each shared edge.
        step = tile_size - tile_overlap
        cols = list(range(0, level_w, step))
        rows = list(range(0, level_h, step))
        total_tiles = len(cols) * len(rows)
        n_processed = 0

        for row_idx, y0 in enumerate(rows):
            for col_idx, x0 in enumerate(cols):
                # Tile dimensions (may be smaller at right/bottom edges)
                tw = min(tile_size, level_w - x0)
                th = min(tile_size, level_h - y0)

                # Read tile via OpenSlide (location in level-0 pixels)
                tile_pil = wsi.read_region(
                    location=(int(x0 * scale), int(y0 * scale)),
                    level=read_level,
                    size=(tw, th),
                )
                tile_rgb = np.array(tile_pil.convert("RGB"))

                # Pad to full tile_size so the model always gets a fixed
                # input shape (important for most CNN architectures)
                if th < tile_size or tw < tile_size:
                    padded = np.zeros((tile_size, tile_size, 3), dtype=np.uint8)
                    padded[:th, :tw] = tile_rgb
                    tile_rgb = padded

                # Run segmentation model (with or without TTA)
                if use_tta:
                    pred = predict_tile_tta(tile_rgb, model, device)
                else:
                    pred = predict_tile(tile_rgb, model, device)

                # Determine which part of the prediction to write.
                # On tile interiors (not first row/col), discard the left/top
                # overlap half so the output comes from the more-centred tile.
                px_start = tile_overlap // 2 if col_idx > 0 else 0
                py_start = tile_overlap // 2 if row_idx > 0 else 0
                write_x = x0 + px_start
                write_y = y0 + py_start
                write_w = min(tw - px_start, level_w - write_x)
                write_h = min(th - py_start, level_h - write_y)

                output[write_y: write_y + write_h,
                       write_x: write_x + write_w] = \
                    pred[py_start: py_start + write_h,
                         px_start: px_start + write_w]

                n_processed += 1
                if n_processed % max(1, total_tiles // 10) == 0:
                    pct = 100.0 * n_processed / total_tiles
                    logger.info(
                        f"  Progress: {n_processed}/{total_tiles} tiles ({pct:.0f}%)"
                    )

    # Save output as pyramidal TIFF
    write_pyramidal_tiff(output, output_path,
                         base_mpp=actual_mpp, n_levels=n_pyramid_levels)

    return {
        "slide_id": slide_id,
        "read_level": read_level,
        "actual_mpp": actual_mpp,
        "width_px": level_w,
        "height_px": level_h,
        "n_tiles": n_processed,
        "output_path": str(output_path),
    }


# ---------------------------------------------------------------------------
# Slide discovery
# ---------------------------------------------------------------------------

def discover_slides(
    wsi_root,
    output_dir,
    wsi_suffix=".mrxs",
    bone_suffix="_bone.tif",
    resume=True,
):
    """Find slides that are ready to be processed.

    Scans wsi_root for per-slide subdirectories containing WSI files.
    If resume=True, slides whose output bone mask already exists are skipped.

    Expected directory layout:

        wsi_root / slide_id / slide_id + wsi_suffix

    The WSI lives inside a per-slide subdirectory (as for the
    3DHISTECH MIRAX .mrxs format, where each slide has a folder of the same name containing
    the .mrxs file and its companion data folder).

    Output bone masks are written flat into output_dir:

        output_dir / slide_id + bone_suffix

    Args:
        wsi_root (str or Path): Root folder for WSI files.
        output_dir (str or Path): Root folder for output bone masks.
        wsi_suffix (str): WSI file extension. Default: ".mrxs".
        bone_suffix (str): Suffix appended to slide_id for the output filename.
            Default: "_bone.tif".
        resume (bool): If True, exclude slides whose output already exists.
            Default: True.

    Returns:
        list of dict: Each dict has keys:
            slide_id, wsi_path, bone_out_path.
        Only slides that need processing (or all slides if resume=False)
        are included.
    """
    wsi_root = Path(wsi_root)
    output_dir = Path(output_dir)

    all_slides = []
    to_process = []

    # Each slide has its own subdirectory: wsi_root/slide_id/slide_id.mrxs
    for slide_dir in sorted(wsi_root.iterdir()):
        if not slide_dir.is_dir():
            continue
        slide_id = slide_dir.name
        wsi_file = slide_dir / f"{slide_id}{wsi_suffix}"
        if not wsi_file.exists():
            continue

        bone_out = output_dir / f"{slide_id}{bone_suffix}"

        entry = {
            "slide_id": slide_id,
            "wsi_path": wsi_file,
            "bone_out_path": bone_out,
        }
        all_slides.append(entry)

        if resume and bone_out.exists():
            logger.info(f"[SKIP] {slide_id} — output already exists")
        else:
            to_process.append(entry)

    n_total = len(all_slides)
    n_done = n_total - len(to_process)
    logger.info(
        f"Slides found: {n_total} total, {n_done} already done, "
        f"{len(to_process)} to process."
    )

    return to_process


# ---------------------------------------------------------------------------
# Post-processing: bone label extraction
# ---------------------------------------------------------------------------

def get_bone_binary(tissue_mask_path, level=2, bone_label=2):
    """Return the bone-core label as a binary numpy array at a given pyramid level.

    This is the recommended way to get a "bone-only mask" from the
    multi-class tissue segmentation produced by step 2 inference. It
    avoids the (broken) standalone-TIFF round-trip and gives the caller
    a numpy array they can immediately use for visualization or
    computation.

    Why a helper instead of a standalone TIFF?
        Producing an ASAP-readable standalone bone-only pyramidal TIFF
        from a multi-class mask requires a polygon round-trip
        (cv2.findContours → ASAP XML → wholeslidedata.write_mask) which
        was found to silently lose ~73% of bone pixels at the base level
        on every slide tested (2026-04-09). Direct ASAP-writer paths
        (`tifffile.TiffWriter`, `MultiResolutionImageWriter.writeBase
        ImagePartToLocation`) are also broken in our Docker environment.
        The standalone-TIFF path is documented as a deferred future
        improvement in
        `pub/alternatives.md` section 3c.

        In the meantime, this helper does the simple thing: open the
        existing tissue mask via ASAP and threshold it. The result is a
        clean, accurate binary mask with zero data loss.

    Downstream usage notes:
        - Steps 4-6 of the pipeline don't call this function; they read
          the multi-class tissue mask directly with their own ASAP
          reader and threshold inline.
        - Step 4's `compile_cell_counts.py` uses the pre-computed
          `bone_area.csv` from `paper/cluster_jobs/step2/04_compute_bone_area.sh`, which
          is the canonical bone-area input.
        - This helper is for ad-hoc analysis, visualization in Python,
          or as a building block for any future code that wants the
          bone label in a numpy-friendly form.

    Parameters
    ----------
    tissue_mask_path : str or Path
        Path to the multi-class tissue mask TIFF produced by step 2 bone
        segmentation (labels 0-6, where 2 = bone core).
    level : int
        Pyramid level of the input tissue mask to read. Default 2 gives
        ~1.94 µm/px on standard 0.485 µm/px tissue masks, which is more
        than enough resolution for bone histomorphometry. Lower numbers
        give finer resolution at the cost of memory and read time.
    bone_label : int
        Label value for bone core in the multi-class mask. Default 2.

    Returns
    -------
    bone : np.ndarray of bool, shape (H, W)
        Binary mask where True = bone, False = everything else. Read at
        the requested pyramid level of the input mask.

    Raises
    ------
    ImportError
        If ASAP (multiresolutionimageinterface) is not installed.
        Use the ``osteovision-analysis`` Docker image which bundles it.
    RuntimeError
        If ASAP cannot open the input file.

    Examples
    --------
    >>> from step2_utils import get_bone_binary
    >>> bone = get_bone_binary('BONE_0247_bone.tif', level=2)
    >>> bone.shape
    (34016, 36768)
    >>> bone.sum()  # number of bone pixels at this level
    1898588
    >>>
    >>> # Compute bone area in mm² at this level
    >>> spacing_um = 1.94  # level 2 of 0.485 µm/px input
    >>> area_mm2 = bone.sum() * (spacing_um / 1000) ** 2
    >>> print(f"Bone area: {area_mm2:.2f} mm²")
    Bone area: 7.15 mm²
    """
    try:
        import sys as _sys
        if "/opt/ASAP/bin" not in _sys.path:
            _sys.path.insert(0, "/opt/ASAP/bin")
        import multiresolutionimageinterface as mir
    except ImportError as exc:
        raise ImportError(
            "get_bone_binary requires ASAP (multiresolutionimageinterface). "
            "Run inside the osteovision-analysis Docker image, or install "
            "ASAP locally from "
            "https://github.com/computationalpathologygroup/ASAP."
        ) from exc

    tissue_mask_path = Path(tissue_mask_path)

    reader = mir.MultiResolutionImageReader()
    image = reader.open(str(tissue_mask_path))
    if image is None:
        raise RuntimeError(f"ASAP could not open {tissue_mask_path}")

    n_levels = image.getNumberOfLevels()
    read_level = min(int(level), n_levels - 1)
    w, h = image.getLevelDimensions(read_level)
    patch = image.getUCharPatch(0, 0, w, h, read_level)
    bone = (patch[:, :, 0] == int(bone_label))

    # this Docker's ASAP MultiResolutionImage has no .close() method
    del image
    return bone


# ---------------------------------------------------------------------------
# Main pipeline entry point
# ---------------------------------------------------------------------------

def run_inference(config, resume=True):
    """Run bone segmentation inference natively in Python (developer use).

    NOTE: For publication, use run_inference_docker() instead. This function
    writes output via tifffile, which produces TIFFs that ASAP cannot read.
    The Docker-based path uses ASAP's own writer and is the proven
    production approach.

    For each slide:
    1. Reads WSI tiles at the configured resolution.
    2. Runs the TorchScript model tile-by-tile.
    3. Assembles a full-slide label map.
    4. Writes a pyramidal TIFF to output_dir/{slide_id}_bone.tif.

    Progress and any errors are logged to step2_bone.log in output_dir.

    Args:
        config (dict): Configuration dictionary from load_config().
            Requires: wsi_root, output_dir, model_path. Uses torch/openslide.
        resume (bool): Skip slides whose output mask already exists.
            Default: True.

    Returns:
        list of dict: One dict per successfully processed slide, each
            containing slide_id, output_path, and processing info.
    """
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    # Set up file logging (append so previous runs are not lost)
    log_path = output_dir / "step2_bone.log"
    file_handler = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    file_handler.setFormatter(
        logging.Formatter("%(asctime)s  %(levelname)-8s  %(message)s")
    )
    logging.getLogger().addHandler(file_handler)
    logging.getLogger().setLevel(logging.INFO)

    # Log software versions for reproducibility
    logger.info("=" * 70)
    logger.info("Step 2 — Bone Segmentation Inference")
    logger.info(f"Python    {sys.version}")
    logger.info(f"Platform  {platform.platform()}")
    logger.info(f"tifffile  {tifffile.__version__}")
    logger.info(f"torch     {torch.__version__}")
    logger.info(f"CUDA      {'available' if torch.cuda.is_available() else 'NOT available'}")
    if torch.cuda.is_available():
        logger.info(f"GPU       {torch.cuda.get_device_name(0)}")
    logger.info(f"TTA       {'enabled (8 orientations)' if config.get('use_tta') else 'disabled'}")
    logger.info("=" * 70)

    # Load model once (shared across all slides)
    model, device = load_model(
        config["model_path"],
        device=config.get("device", None),
    )

    slides = discover_slides(
        wsi_root    = config["wsi_root"],
        output_dir  = output_dir,
        wsi_suffix  = config.get("wsi_suffix",  ".mrxs"),
        bone_suffix = config.get("bone_suffix", "_bone.tif"),
        resume      = resume,
    )

    records = []
    n_failed = 0

    for i, slide in enumerate(slides, start=1):
        slide_id = slide["slide_id"]
        logger.info(f"[{i}/{len(slides)}] Processing: {slide_id}")

        try:
            info = run_slide_inference(
                wsi_path    = slide["wsi_path"],
                output_path = slide["bone_out_path"],
                model       = model,
                device      = device,
                read_mpp    = config.get("read_mpp",          0.5),
                tile_size   = config.get("tile_size",         512),
                tile_overlap = config.get("tile_overlap",      64),
                n_pyramid_levels = config.get("n_pyramid_levels", 9),
                use_tta     = config.get("use_tta",           False),
            )
            records.append(info)
            logger.info(
                f"[OK] {slide_id}  —  {info['width_px']}×{info['height_px']} px, "
                f"{info['n_tiles']} tiles, mpp={info['actual_mpp']:.4f} µm/px"
            )
        except Exception as exc:
            logger.error(f"[FAIL] {slide_id}: {exc}", exc_info=True)
            n_failed += 1

    logger.info("=" * 70)
    logger.info(
        f"Finished. Processed: {len(records)}, Failed: {n_failed}"
    )

    return records


# ---------------------------------------------------------------------------
# Docker-based inference (publication path)
# ---------------------------------------------------------------------------

def _check_docker():
    """Verify that Docker (or compatible runtime) is available.

    Returns:
        str: The docker executable name ("docker", "podman", etc.)

    Raises:
        RuntimeError: If no container runtime is found.
    """
    for exe in ("docker", "podman"):
        if shutil.which(exe):
            return exe
    raise RuntimeError(
        "Docker is required for bone segmentation but was not found.\n"
        "Install Docker Desktop from https://www.docker.com/products/docker-desktop/\n"
        "On Linux, install via your package manager (e.g. apt install docker.io).\n"
        "Podman (https://podman.io) is also supported as a drop-in alternative."
    )


def _check_nvidia_docker(docker_exe):
    """Check whether the NVIDIA Container Toolkit is available for GPU access.

    Args:
        docker_exe (str): The docker executable name.

    Returns:
        bool: True if --gpus flag is supported, False otherwise.
    """
    try:
        result = subprocess.run(
            [docker_exe, "run", "--rm", "--gpus", "all",
             "nvidia/cuda:11.0.3-base-ubuntu20.04", "nvidia-smi"],
            capture_output=True, timeout=60,
        )
        return result.returncode == 0
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return False


# Newest GPU architecture on which the bone segmentation model gives correct
# masks: Turing, compute capability 7.5. The model's PyTorch 1.2 / CUDA 10.0
# runtime has no kernels for newer architectures (Ampere sm_80 first appears
# in CUDA 11.0). Measured: Turing RTX 2080 Ti and Pascal GTX 1080 Ti give
# identical masks; Ampere RTX 3080 Ti and A100 run without an error but write
# corrupted masks (GPU probe, 2026-10-02).
MAX_COMPUTE_CAPABILITY = 7.5

# Fallback when the driver's nvidia-smi cannot report compute_cap (drivers
# older than 510). Name fragments, matched case-insensitively, most specific
# first. Only architectures whose capability is unambiguous are listed.
_GPU_NAME_CAPABILITY = [
    ("h100", 9.0), ("h200", 9.0), ("gh200", 9.0),
    ("rtx 50", 12.0), ("rtx pro 6000 blackwell", 12.0), ("b200", 10.0),
    ("rtx 40", 8.9), ("l40", 8.9), ("l4", 8.9), ("rtx 6000 ada", 8.9),
    ("a100", 8.0), ("a30", 8.0), ("rtx 30", 8.6), ("a40", 8.6), ("a10", 8.6),
    ("rtx a", 8.6), ("a2", 8.6),
    ("rtx 20", 7.5), ("gtx 16", 7.5), ("titan rtx", 7.5), ("quadro rtx", 7.5),
    ("t4", 7.5), ("v100", 7.0), ("titan v", 7.0),
    ("gtx 10", 6.1), ("titan xp", 6.1), ("p100", 6.0), ("p40", 6.1), ("p4", 6.1),
]


def _capability_from_name(name):
    low = name.lower()
    for frag, cap in _GPU_NAME_CAPABILITY:
        if frag in low:
            return cap
    return None


def query_gpu_capabilities(docker_exe, image="nvidia/cuda:11.0.3-base-ubuntu20.04"):
    """List the GPUs Docker can see, with their compute capability.

    Runs ``nvidia-smi --query-gpu=name,compute_cap`` in a small CUDA image
    (the same image ``_check_nvidia_docker`` uses). If the driver is too old
    to report ``compute_cap``, the capability is looked up from the GPU name;
    it is None when neither works.

    Args:
        docker_exe (str): The docker executable name.
        image (str): Image used only to run nvidia-smi.

    Returns:
        list of dict: ``{"name": str, "capability": float or None,
        "source": "nvidia-smi" | "name" | "unknown"}``; empty if no GPU is
        reachable.
    """
    base = [docker_exe, "run", "--rm", "--gpus", "all", image, "nvidia-smi"]
    try:
        res = subprocess.run(base + ["--query-gpu=name,compute_cap", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=120)
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return []
    gpus = []
    if res.returncode == 0 and res.stdout.strip():
        for line in res.stdout.strip().splitlines():
            name, _, cap = line.rpartition(",")
            name, cap = name.strip(), cap.strip()
            try:
                gpus.append({"name": name, "capability": float(cap), "source": "nvidia-smi"})
            except ValueError:
                c = _capability_from_name(name)
                gpus.append({"name": name, "capability": c, "source": "name" if c else "unknown"})
        return gpus
    try:
        res = subprocess.run(base + ["--query-gpu=name", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=120)
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return []
    if res.returncode != 0:
        return []
    for name in (l.strip() for l in res.stdout.splitlines() if l.strip()):
        c = _capability_from_name(name)
        gpus.append({"name": name, "capability": c, "source": "name" if c else "unknown"})
    return gpus


class UnsupportedGPUError(RuntimeError):
    """A GPU newer than Turing was found; the bone masks would be corrupted."""


# Architectures on which correct masks were measured (GPU probe):
# Turing (7.5) and Pascal (6.0 to 6.2).
VERIFIED_CAPABILITIES = {7.5, 6.0, 6.1, 6.2}


def gpu_compatibility_warning(gpus):
    """Classify the GPUs and return a banner when the user must act.

    Policy: Turing and Pascal are verified
    and pass silently. A GPU newer than Turing is ``"block"``: the model runs
    without an error there but writes corrupted masks. Any other GPU (Volta,
    Maxwell, or an architecture that could not be determined) is
    ``"caution"``: untested, so the run continues with a warning.

    Args:
        gpus (list of dict): Output of ``query_gpu_capabilities``.

    Returns:
        tuple: ``(level, banner)`` with level ``"ok"``, ``"caution"`` or
        ``"block"`` and banner None for ``"ok"``.
    """
    too_new = [g for g in gpus if g["capability"] is not None and g["capability"] > MAX_COMPUTE_CAPABILITY]
    unknown = [g for g in gpus if g["capability"] is None]
    untested = [g for g in gpus if g["capability"] is not None
                and g["capability"] <= MAX_COMPUTE_CAPABILITY and g["capability"] not in VERIFIED_CAPABILITIES]
    if not (too_new or unknown or untested):
        return "ok", None
    bar = "!" * 70
    lines = [bar]
    if too_new:
        lines += [
            "WARNING: GPU NEWER THAN TURING DETECTED: "
            + ", ".join(f"{g['name']} (compute capability {g['capability']:.1f})" for g in too_new),
            "The bone segmentation model needs a Turing (compute capability 7.5) or",
            "older NVIDIA GPU. On this GPU it runs WITHOUT AN ERROR but writes",
            "CORRUPTED, pixelated bone masks. Step 2 stops here unless you set",
            "allow_unsupported_gpu: true in the config (do not use those masks).",
        ]
    if unknown:
        lines += ["CAUTION: COULD NOT DETERMINE THE ARCHITECTURE OF: " + ", ".join(g["name"] for g in unknown),
                  "Check that it is Turing (compute capability 7.5) or older before using the masks."]
    if untested:
        lines += ["CAUTION: UNTESTED GPU ARCHITECTURE: "
                  + ", ".join(f"{g['name']} (compute capability {g['capability']:.1f})" for g in untested),
                  "Correct masks were measured on Turing and Pascal only. Compare a few masks",
                  "with the deposited ones before relying on this GPU."]
    lines += [
        "Use a Turing or Pascal GPU (for example RTX 2080 Ti, Tesla T4, GTX 1080 Ti),",
        "or use the pre-computed Step 2 masks deposited with the dataset.",
        bar,
    ]
    return ("block" if too_new else "caution"), "\n".join(lines)


def _announce_gpu_warning(banner, when):
    """Log the banner and also print it, so it shows in a notebook."""
    logger.warning("GPU check (%s of Step 2):\n%s", when, banner)
    print(banner, flush=True)


def run_inference_docker(config, resume=True):
    """Run bone segmentation via the osteovision-boneseg Docker container.

    This is the publication-ready inference path. Instead of running the
    model directly in Python (which requires PyTorch + a specific tifffile
    version), this function shells out to the pre-built Docker image that
    bundles all dependencies and produces ASAP-compatible pyramidal TIFFs.

    The user needs only Docker installed — no Python ML libraries, no CUDA
    toolkit, no manual environment setup.

    For each slide:
      1. Mounts the WSI directory and output directory into the container.
      2. Runs applynetwork_multiproc.py inside the container.
      3. Reports success/failure and timing.

    Args:
        config (dict): Configuration dictionary from load_config(). Required
            keys: wsi_root, output_dir. Optional: docker_image (default:
            "docker.io/glkoons/osteovision-boneseg:v4.1.1"), roi_mask_dir (for ROI-constrained
            inference), wsi_suffix, bone_suffix.
        resume (bool): Skip slides whose output already exists. Default: True.

    Returns:
        list of dict: One dict per processed slide with keys:
            slide_id, output_path, duration_sec, status ("ok" or "failed").
    """
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    # Set up file logging
    log_path = output_dir / "step2_bone.log"
    file_handler = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    file_handler.setFormatter(
        logging.Formatter("%(asctime)s  %(levelname)-8s  %(message)s")
    )
    root_logger = logging.getLogger()
    root_logger.addHandler(file_handler)
    root_logger.setLevel(logging.INFO)

    # Check Docker
    docker_exe = _check_docker()
    logger.info("=" * 70)
    logger.info("Step 2 — Bone Segmentation (Docker)")
    logger.info(f"Container runtime: {docker_exe}")

    docker_image = config.get("docker_image", "docker.io/glkoons/osteovision-boneseg:v4.1.1")
    logger.info(f"Image: {docker_image}")

    # Check GPU support
    has_gpu = _check_nvidia_docker(docker_exe)
    gpu_banner = None
    if has_gpu:
        logger.info("GPU: available (NVIDIA Container Toolkit detected)")
        gpus = query_gpu_capabilities(docker_exe)
        for g in gpus:
            logger.info("GPU: %s, compute capability %s (from %s)", g["name"],
                        "unknown" if g["capability"] is None else f"{g['capability']:.1f}", g["source"])
        gpu_level, gpu_banner = gpu_compatibility_warning(gpus)
        if gpu_banner:
            _announce_gpu_warning(gpu_banner, "start")
        else:
            logger.info("GPU check: Turing or Pascal, verified architecture.")
        if gpu_level == "block":
            if config.get("allow_unsupported_gpu", False):
                logger.warning("allow_unsupported_gpu is set: continuing on an unsupported GPU. "
                               "The masks of this run are expected to be corrupted.")
            else:
                raise UnsupportedGPUError(
                    "Step 2 stopped: GPU newer than Turing (see the warning above). "
                    "Set allow_unsupported_gpu: true in the config to run anyway.")
    else:
        logger.warning(
            "GPU: NOT detected. Inference will be very slow.\n"
            "Install the NVIDIA Container Toolkit for GPU acceleration:\n"
            "https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/"
        )
    logger.info("=" * 70)

    # Discover slides
    slides = discover_slides(
        wsi_root=config["wsi_root"],
        output_dir=str(output_dir),
        wsi_suffix=config.get("wsi_suffix", ".mrxs"),
        bone_suffix=config.get("bone_suffix", "_bone.tif"),
        resume=resume,
    )

    roi_mask_dir = config.get("roi_mask_dir", "")
    model_path_container = "/app/model/naturenet_level_1_128_dataset_2_best_model.net"

    records = []
    n_failed = 0

    for i, slide in enumerate(slides, start=1):
        slide_id = slide["slide_id"]
        wsi_path = Path(slide["wsi_path"])
        bone_out = Path(slide["bone_out_path"])

        logger.info(f"[{i}/{len(slides)}] Processing: {slide_id}")

        # The WSI directory (contains .mrxs + companion folder)
        wsi_dir = wsi_path.parent

        # Build docker run command
        cmd = [docker_exe, "run", "--rm"]

        if has_gpu:
            cmd += ["--gpus", "all"]

        # Mount the WSI slide directory (read-only) and output dir (read-write)
        cmd += [
            "-v", f"{wsi_dir}:/input/wsi:ro",
            "-v", f"{output_dir}:/output",
        ]

        # Mount ROI mask if provided
        roi_mask_arg = ""
        if roi_mask_dir:
            roi_mask_file = Path(roi_mask_dir) / f"{slide_id}_roi_mask.tif"
            if roi_mask_file.exists():
                cmd += ["-v", f"{roi_mask_file}:/input/roi_mask.tif:ro"]
                roi_mask_arg = "--mask_wsi_path=/input/roi_mask.tif --mask_spacing=3.88"

        cmd += [docker_image]

        # The inference command inside the container
        inference_cmd = (
            f"python3.7 /home/user/source/pathology-fast-inference/scripts/"
            f"applynetwork_multiproc.py"
            f" --model_path={model_path_container}"
            f" --input_wsi_path=/input/wsi/{wsi_path.name}"
            f" --output_wsi_path=/output/{bone_out.name}"
            f" --work_directory=/tmp/work"
            f" --read_spacing=0.5"
            f" --write_spacing=0.5"
            f" --gpu_count={'1' if has_gpu else '0'}"
            f" --tile_size 512"
            f" --output_tile_size 512"
            f" --batch_size 1"
            f" --readers 2 --writers 2"
            f" --augment --overwrite --verbose"
        )
        if roi_mask_arg:
            inference_cmd += f" {roi_mask_arg}"

        cmd += ["bash", "-c", inference_cmd]

        # Run inference
        t0 = time.time()
        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=7200,  # 2 hour timeout per slide
            )
            duration = time.time() - t0

            if result.returncode == 0 and bone_out.exists():
                logger.info(
                    f"[OK] {slide_id}  ({duration / 60:.1f} min)"
                )
                records.append({
                    "slide_id": slide_id,
                    "output_path": str(bone_out),
                    "duration_sec": duration,
                    "status": "ok",
                })
            else:
                logger.error(
                    f"[FAIL] {slide_id}  (exit={result.returncode}, "
                    f"{duration / 60:.1f} min)"
                )
                if result.stderr:
                    logger.error(f"  stderr: {result.stderr[-500:]}")
                n_failed += 1
                records.append({
                    "slide_id": slide_id,
                    "output_path": str(bone_out),
                    "duration_sec": duration,
                    "status": "failed",
                })

        except subprocess.TimeoutExpired:
            duration = time.time() - t0
            logger.error(f"[TIMEOUT] {slide_id}  ({duration / 60:.1f} min)")
            n_failed += 1
            records.append({
                "slide_id": slide_id,
                "output_path": str(bone_out),
                "duration_sec": duration,
                "status": "timeout",
            })

    logger.info("=" * 70)
    n_ok = sum(1 for r in records if r["status"] == "ok")
    logger.info(f"Finished. Processed: {n_ok}, Failed: {n_failed}")
    logger.info("=" * 70)
    if gpu_banner:
        _announce_gpu_warning(gpu_banner, "end")

    return records
