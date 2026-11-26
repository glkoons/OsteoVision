"""Tests for export_bone_mask.py (bone-only mask export).

Synthetic tissue masks are written as tiled pyramidal TIFFs, exported, and
checked level by level against ``mask == 2``, and against a bone_area.csv
row computed the way paper/cluster_jobs/step2/04_compute_bone_area.sh computes it.

Optional real-data check: set OSTEOVISION_TISSUE_MASKS to a folder of
``<SLIDE>_bone.tif`` tissue masks and OSTEOVISION_BONE_AREA_CSV to the
matching bone_area.csv; OSTEOVISION_BONE_EXPORT_N (default 2) slides are then
exported to a temporary folder and must reproduce bone_area.csv exactly.

Run with:
    python -m pytest pipeline/step2_bone/test_export_bone_mask.py -v
"""

import csv
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import tifffile

sys.path.insert(0, str(Path(__file__).parent))

import export_bone_mask as ebm  # noqa: E402

SPACING_UM = 0.4851


def _write_tissue_mask(path, base, n_levels=4, tile=512):
    """Write a 2x nearest-neighbour pyramid the way step2_utils does."""
    levels = [base]
    for _ in range(n_levels - 1):
        levels.append(levels[-1][::2, ::2])
    with tifffile.TiffWriter(str(path), bigtiff=True) as tif:
        for k, lv in enumerate(levels):
            ppu = 1.0 / (SPACING_UM * 2 ** k)
            tif.write(lv, subfiletype=0 if k == 0 else 1, tile=(tile, tile),
                      compression="zlib", photometric="minisblack",
                      resolution=(ppu, ppu), resolutionunit="MICROMETER",
                      metadata=None)
    return levels


def _synthetic_mask(h=1300, w=1100, seed=0):
    rng = np.random.default_rng(seed)
    m = np.zeros((h, w), np.uint8)
    # Blocks of every label, plus scattered noise, plus an all-zero region
    # at the bottom right so some tiles are empty.
    m[100:600, 50:700] = 2
    m[650:900, 200:500] = 6
    m[300:500, 750:1000] = 1
    noise = rng.integers(0, 7, size=(400, 400), dtype=np.uint8)
    m[:400, 650:1050] = noise
    return m


def _bone_area_row(slide, levels, read_level):
    n = int((levels[read_level] == 2).sum())
    equiv = n * 4 ** read_level
    area = equiv * (SPACING_UM / 1000) ** 2
    return {"slide_id": slide, "bone_area_mm2": f"{area:.6f}", "bone_pixels": str(equiv),
            "spacing_um_per_px": f"{SPACING_UM:.4f}", "read_level": str(read_level)}


@pytest.fixture()
def mask(tmp_path):
    base = _synthetic_mask()
    path = tmp_path / "masks" / "BONE_9001_bone.tif"
    path.parent.mkdir()
    levels = _write_tissue_mask(path, base)
    return path, levels


def test_every_level_equals_label_2(mask, tmp_path):
    path, levels = mask
    out = tmp_path / "out" / "BONE_9001_bone_only.tif"
    info = ebm.export_one(path, out)
    assert info["slide_id"] == "BONE_9001"
    assert info["levels"] == len(levels)
    with tifffile.TiffFile(out) as tif:
        s = tif.series[0]
        assert len(s.levels) == len(levels)
        for k, ref in enumerate(levels):
            got = np.asarray(s.levels[k].asarray()).squeeze()
            assert got.dtype == np.uint8
            assert got.shape == ref.shape
            assert set(np.unique(got)) <= {0, 1}
            assert np.array_equal(got.astype(bool), ref == 2), f"level {k} differs"
            assert info["bone_pixels_per_level"][k] == int((ref == 2).sum())


@pytest.mark.parametrize("tile", [256, 1024])
def test_other_input_tile_sizes(tmp_path, tile):
    base = _synthetic_mask(seed=tile)
    path = tmp_path / "BONE_9002_bone.tif"
    levels = _write_tissue_mask(path, base, tile=tile)
    out = tmp_path / "BONE_9002_bone_only.tif"
    ebm.export_one(path, out)
    with tifffile.TiffFile(out) as tif:
        for k, ref in enumerate(levels):
            got = np.asarray(tif.series[0].levels[k].asarray()).squeeze()
            assert np.array_equal(got.astype(bool), ref == 2), f"tile {tile}, level {k}"


def test_spacing_is_copied(mask, tmp_path):
    path, _ = mask
    out = tmp_path / "BONE_9001_bone_only.tif"
    ebm.export_one(path, out)
    with tifffile.TiffFile(path) as a, tifffile.TiffFile(out) as b:
        for la, lb in zip(a.series[0].levels, b.series[0].levels):
            ta, tb = la.keyframe.tags, lb.keyframe.tags
            # tifffile may store the same spacing as a different fraction
            for tag in ("XResolution", "YResolution"):
                na, da = ta[tag].value
                nb, db = tb[tag].value
                assert nb / db == pytest.approx(na / da, rel=1e-6)
            assert ta["ResolutionUnit"].value == tb["ResolutionUnit"].value


def test_other_label(mask, tmp_path):
    path, levels = mask
    out = tmp_path / "x_bone_only.tif"
    ebm.export_one(path, out, bone_label=6)
    with tifffile.TiffFile(out) as tif:
        got = np.asarray(tif.series[0].levels[0].asarray()).squeeze()
    assert np.array_equal(got.astype(bool), levels[0] == 6)


def test_bone_area_check_passes_and_fails(mask, tmp_path):
    path, levels = mask
    out = tmp_path / "BONE_9001_bone_only.tif"
    ebm.export_one(path, out)
    row = _bone_area_row("BONE_9001", levels, read_level=2)
    ok, msg = ebm.check_against_bone_area(out, row)
    assert ok, msg
    bad = dict(row, bone_pixels=str(int(row["bone_pixels"]) + 16))
    ok, _ = ebm.check_against_bone_area(out, bad)
    assert not ok


def test_cli_end_to_end(mask, tmp_path, capsys):
    path, levels = mask
    csv_path = tmp_path / "bone_area.csv"
    row = _bone_area_row("BONE_9001", levels, read_level=3)
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(row))
        w.writeheader()
        w.writerow(row)
    out_dir = tmp_path / "bone_only"
    rc = ebm.main(["--tissue-masks", str(path.parent), "--output-dir", str(out_dir),
                   "--bone-area-csv", str(csv_path)])
    assert rc == 0, capsys.readouterr().out
    assert (out_dir / "BONE_9001_bone_only.tif").exists()
    assert not list(out_dir.glob("*.partial"))
    # Second run skips the existing file but still checks it.
    rc = ebm.main(["--tissue-masks", str(path), "--output-dir", str(out_dir),
                   "--bone-area-csv", str(csv_path)])
    assert rc == 0
    assert "exists, skipped; check passed" in capsys.readouterr().out


def test_cli_fails_on_slide_missing_from_csv(mask, tmp_path):
    path, _ = mask
    csv_path = tmp_path / "bone_area.csv"
    csv_path.write_text("slide_id,bone_area_mm2,bone_pixels,spacing_um_per_px,read_level\n")
    rc = ebm.main(["--tissue-masks", str(path), "--output-dir", str(tmp_path / "o"),
                   "--bone-area-csv", str(csv_path)])
    assert rc == 1


def test_rejects_unexpected_file_name(tmp_path):
    with pytest.raises(ValueError):
        ebm.slide_id_of(tmp_path / "BONE_9001_mask.tif")


@pytest.mark.skipif(not (os.environ.get("OSTEOVISION_TISSUE_MASKS")
                         and os.environ.get("OSTEOVISION_BONE_AREA_CSV")),
                    reason="real tissue masks not configured")
def test_real_masks_match_bone_area_csv(tmp_path):
    masks = sorted(Path(os.environ["OSTEOVISION_TISSUE_MASKS"]).glob("*_bone.tif"))
    n = int(os.environ.get("OSTEOVISION_BONE_EXPORT_N", "2"))
    assert masks, "no tissue masks found"
    rows = ebm.load_bone_area_csv(os.environ["OSTEOVISION_BONE_AREA_CSV"])
    for m in masks[:n]:
        out = tmp_path / (ebm.slide_id_of(m) + ebm.OUTPUT_SUFFIX)
        ebm.export_one(m, out)
        ok, msg = ebm.check_against_bone_area(out, rows[ebm.slide_id_of(m)])
        assert ok, f"{m.name}: {msg}"
