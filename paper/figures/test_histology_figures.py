"""Tests for the three histology figure scripts.

Covers ``fig1_pipeline_overview.py``, ``figS4_field.py`` and
``graphical_abstract.py``.

Two kinds of test live here.

1. **Regression to the published renders** (``test_regression_*``). With
   the canonical inputs and the canonical crop coordinates and headline
   values passed explicitly on the command line, each script must write a
   PNG byte-identical to the published render. No whole-slide image is
   read: ``openslide`` is replaced by a replay stub that serves the exact
   regions read on the cluster (saved as RGBA ``.npy`` arrays), so the
   test runs on a machine without the slide archive. These tests need a
   fixture manifest named by the environment variable
   ``OSTEOVISION_FIG_REGRESSION`` and skip when it is absent. They also
   need Arial installed, because the md5 covers the rasterized text.

2. **Smoke tests on synthetic data** (``test_smoke_*``). CI only. They
   prove that the scripts run on someone else's data, including data with
   no expert annotations at all. The image, detections, mask and
   predictions are generated here from a fixed seed, labeled with the
   generic identifiers ``SLIDE_001`` / ``DONOR_01``, and are never a
   figure: the outputs go to pytest's temporary directory and are
   discarded. Nothing here may be used to render a publication figure.

Run::

    pytest paper/figures/test_histology_figures.py
    OSTEOVISION_FIG_REGRESSION=<fixture>/manifest.json \\
        pytest paper/figures/test_histology_figures.py -k regression

The regression manifest is a JSON file::

    {"mapping_csv": "<optional private mapping CSV>",
     "figures": {"fig1": {"script": "fig1_pipeline_overview.py",
                          "png": "fig1_pipeline_overview.png",
                          "md5": "<published md5>",
                          "argv": [... every input and crop flag ...],
                          "slide": {"properties": {...},
                                    "level_count": n,
                                    "level_dimensions": [[w, h], ...],
                                    "level_downsamples": [...],
                                    "reads": [{"location": [x, y],
                                               "level": l,
                                               "size": [w, h],
                                               "rgba": "<.npy path>"}]}},
                 "s3": {...}, "ga": {..., "headline_argv": [...],
                                     "counts_csv_argv": [...]}}}

A path in ``argv`` may contain ``{research:BONE_nnnn}``; it is resolved
through ``mapping_csv`` at run time and never printed, so the manifest
itself carries no private identifier.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import sys
import types
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
os.environ.setdefault("MPLBACKEND", "Agg")


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _load(name, filename):
    """Import a figure script from this directory as a fresh module."""
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    spec = importlib.util.spec_from_file_location(name, str(HERE / filename))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def _fake_openslide(factory):
    """A module object standing in for ``openslide``."""
    mod = types.ModuleType("openslide")
    mod.OpenSlide = factory
    mod.__version__ = "test-stub"
    return mod


# ---------------------------------------------------------------------------
# 1. regression to the published renders
# ---------------------------------------------------------------------------

_MANIFEST_ENV = "OSTEOVISION_FIG_REGRESSION"


def _manifest():
    path = os.environ.get(_MANIFEST_ENV)
    if not path or not Path(path).is_file():
        pytest.skip(f"{_MANIFEST_ENV} not set; regression fixture absent")
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _resolver(manifest):
    """Return a function that resolves ``{research:BONE_nnnn}`` tokens."""
    table = None

    def resolve(text):
        nonlocal table
        if "{research:" not in text:
            return text
        if table is None:
            import csv
            mp = manifest.get("mapping_csv")
            if not mp or not Path(mp).is_file():
                pytest.skip("mapping CSV needed to resolve fixture paths")
            with open(mp, encoding="utf-8-sig") as handle:
                table = {r["new_name"].strip(): r["old_name"].strip()
                         for r in csv.DictReader(handle)}
        return re.sub(r"\{research:(BONE_\d{4})\}",
                      lambda m: table[m.group(1)], text)

    return resolve


class _ReplaySlide:
    """Serves only the regions recorded in the fixture; anything else fails."""

    spec = None

    def __init__(self, path):
        s = type(self).spec
        self.properties = dict(s["properties"])
        self.level_count = s["level_count"]
        self.level_dimensions = tuple(tuple(d) for d in s["level_dimensions"])
        self.level_downsamples = tuple(s["level_downsamples"])
        self._reads = {(tuple(r["location"]), int(r["level"]),
                        tuple(r["size"])): r["rgba"] for r in s["reads"]}

    def read_region(self, location, level, size):
        from PIL import Image
        key = (tuple(int(v) for v in location), int(level),
               tuple(int(v) for v in size))
        if key not in self._reads:
            raise AssertionError(f"read not in the fixture: {key}")
        return Image.fromarray(np.load(self._reads[key]))

    def close(self):
        pass


def _run_regression(monkeypatch, tmp_path, key, extra_argv=()):
    manifest = _manifest()
    fig = manifest["figures"][key]
    resolve = _resolver(manifest)
    for read in fig["slide"]["reads"]:
        if not Path(read["rgba"]).is_file():
            pytest.skip("replay arrays absent")
    argv = [resolve(a) for a in fig["argv"]] + [resolve(a) for a in extra_argv]
    for flag, value in zip(argv, argv[1:]):
        if flag in ("--wsi", "--xml", "--bone-mask", "--hovernet-json",
                    "--predictions", "--counts-csv", "--values-json") \
                and not Path(value).exists():
            pytest.skip(f"canonical input for {flag} absent on this machine")
    replay = type("Replay", (_ReplaySlide,), {"spec": fig["slide"]})
    monkeypatch.setitem(sys.modules, "openslide", _fake_openslide(replay))
    out = tmp_path / fig["png"]
    # Older manifests name the S4 script by an earlier file name.
    script = "figS4_field.py" if key == "s3" else fig["script"]
    mod = _load(f"_regress_{key}", script)
    assert mod.main(argv + ["--output", str(out)]) == 0
    got = _md5(out)
    assert got == fig["md5"], f"{key}: md5 {got} != published {fig['md5']}"
    return got


def test_regression_fig1(monkeypatch, tmp_path):
    _run_regression(monkeypatch, tmp_path, "fig1")


def test_regression_figS4(monkeypatch, tmp_path):
    _run_regression(monkeypatch, tmp_path, "s3")


def test_regression_graphical_abstract_explicit_headline(monkeypatch,
                                                          tmp_path):
    fig = _manifest()["figures"]["ga"]
    _run_regression(monkeypatch, tmp_path, "ga", fig["headline_argv"])


def test_regression_graphical_abstract_counts_csv(monkeypatch, tmp_path):
    """The headline derived from the compiled count table matches too."""
    fig = _manifest()["figures"]["ga"]
    if "counts_csv_argv" not in fig:
        pytest.skip("no compiled count table in the fixture")
    _run_regression(monkeypatch, tmp_path, "ga", fig["counts_csv_argv"])


def _run_scan(tmp_path, key):
    manifest = _manifest()
    scan = manifest.get("scans", {}).get(key)
    if scan is None:
        pytest.skip(f"no {key} entry in the fixture")
    resolve = _resolver(manifest)
    argv = [resolve(a) for a in scan["argv"]]
    for flag, value in zip(argv, argv[1:]):
        if flag in ("--bone-mask", "--xml", "--hovernet-json",
                    "--predictions") and not Path(value).exists():
            pytest.skip(f"canonical input for {flag} absent on this machine")
    out = tmp_path / scan["csv"]
    mod = _load(f"_scan_{key}", scan["script"])
    assert mod.main(argv + ["--output", str(out)]) == 0
    return scan, out


def test_regression_fig1_grid_scan(tmp_path):
    """Stage 1 reproduces the published fig1_tight_scan.csv byte for byte."""
    scan, out = _run_scan(tmp_path, "fig1_grid")
    assert _md5(out) == scan["md5"]


def test_regression_fig1_differ_scan(tmp_path):
    """Stage 2 ranks the published detail field where the record says."""
    import pandas as pd
    scan, out = _run_scan(tmp_path, "fig1_differ")
    table = pd.read_csv(out)
    want = scan["expect_rank"]
    assert len(table) == want["n_rows"]
    hit = table[(table.x0 == want["x0"]) & (table.y0 == want["y0"])]
    assert hit["rank"].tolist() == [want["rank"]]


# ---------------------------------------------------------------------------
# 2. smoke tests on synthetic data  [CI ONLY, never a figure]
# ---------------------------------------------------------------------------
# Everything below is synthetic. It exists only to prove the scripts run on
# data that is not ours and that has no expert annotations. Generic
# identifiers only (SLIDE_001, DONOR_01); no real slide, donor, sex or age.

SYN_W = SYN_H = 4096           # level-0 size of the synthetic slide
SYN_MPP = 0.25
SYN_DOWNS = (1.0, 2.0, 4.0, 8.0)


class _SyntheticSlide:
    """A procedurally generated slide: pink stroma with purple blobs."""

    def __init__(self, path):
        self.properties = {"openslide.mpp-x": str(SYN_MPP),
                           "openslide.mpp-y": str(SYN_MPP),
                           "openslide.vendor": "synthetic"}
        self.level_downsamples = SYN_DOWNS
        self.level_count = len(SYN_DOWNS)
        self.level_dimensions = tuple((int(SYN_W / d), int(SYN_H / d))
                                      for d in SYN_DOWNS)

    def read_region(self, location, level, size):
        from PIL import Image
        down = SYN_DOWNS[level]
        w, h = size
        xs = location[0] + np.arange(w) * down
        ys = location[1] + np.arange(h) * down
        gx, gy = np.meshgrid(xs, ys)
        wave = 0.5 + 0.5 * np.sin(gx / 37.0) * np.cos(gy / 53.0)
        rgba = np.empty((h, w, 4), dtype=np.uint8)
        rgba[..., 0] = (230 - 90 * wave).astype(np.uint8)
        rgba[..., 1] = (180 - 120 * wave).astype(np.uint8)
        rgba[..., 2] = (210 - 30 * wave).astype(np.uint8)
        rgba[..., 3] = 255
        return Image.fromarray(rgba)

    def close(self):
        pass


@pytest.fixture()
def synthetic(tmp_path, monkeypatch):
    """Write a synthetic data set for SLIDE_001 and stub openslide."""
    import pandas as pd
    import tifffile

    rng = np.random.default_rng(20261002)
    monkeypatch.setitem(sys.modules, "openslide",
                        _fake_openslide(_SyntheticSlide))
    root = tmp_path / "SLIDE_001"
    root.mkdir()
    wsi = root / "SLIDE_001.tif"
    wsi.write_bytes(b"synthetic slide, served by the openslide stub")

    # Bone mask at 1/4 of level 0: a band of label 2 across the middle.
    mh, mw = SYN_H // 4, SYN_W // 4
    mask = np.zeros((mh, mw), dtype=np.uint8)
    mask[mh // 3: 2 * mh // 3, :] = 2
    mask_path = root / "SLIDE_001_tissue.tif"
    tifffile.imwrite(mask_path, mask, tile=(256, 256))

    # Detections: centroids with a small square contour each.
    pts = rng.uniform(200, SYN_W - 200, size=(1500, 2))
    nuc = {str(i + 1): {"centroid": [float(x), float(y)],
                        "contour": [[int(x) - 4, int(y) - 4],
                                    [int(x) + 4, int(y) - 4],
                                    [int(x) + 4, int(y) + 4],
                                    [int(x) - 4, int(y) + 4]],
                        "type": 0}
           for i, (x, y) in enumerate(pts)}
    det_path = root / "SLIDE_001_hovernet.json"
    det_path.write_text(json.dumps({"mag": 20, "nuc": nuc}))

    # Predictions: in band if within 160 level-0 px of the bone band.
    band_lo, band_hi = SYN_H / 3 - 160, 2 * SYN_H / 3 + 160
    in_band = (pts[:, 1] > band_lo) & (pts[:, 1] < band_hi)
    passes = in_band & (rng.uniform(size=len(pts)) > 0.03)
    label = np.where(rng.uniform(size=len(pts)) > 0.5,
                     "osteoblast", "osteocyte").astype(object)
    label[~passes] = None
    pred = pd.DataFrame({
        "slide_id": "SLIDE_001", "x_wsi": pts[:, 0], "y_wsi": pts[:, 1],
        "area_px2": 64.0, "circularity": 0.78, "bbox_eccentricity": 0.0,
        "in_band": in_band, "passes_filter": passes,
        "predicted_label": label})
    pred_path = root / "SLIDE_001_predictions.csv"
    pred.to_csv(pred_path, index=False)

    counts = pd.DataFrame({"slide_id": ["SLIDE_001", "SLIDE_002"],
                           "donor_id": ["DONOR_01", "DONOR_01"],
                           "Osteoblasts": [120, 80],
                           "Osteocytes": [200, 150]})
    counts_path = root / "counts.csv"
    counts.to_csv(counts_path, index=False)
    return {"root": root, "wsi": wsi, "mask": mask_path, "det": det_path,
            "pred": pred_path, "counts": counts_path}


def _min_raster_px():
    """The set-wide raster floor for 190 mm figures, from the shared module."""
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    import _marker_system
    return _marker_system.MIN_RASTER_PX


def _png_size(path):
    from PIL import Image
    with Image.open(path) as img:
        return img.size


def test_smoke_fig1_without_annotations(synthetic, tmp_path):
    mod = _load("_smoke_fig1", "fig1_pipeline_overview.py")
    out = tmp_path / "fig1_synthetic.png"
    rc = mod.main(["--wsi", str(synthetic["wsi"]),
                   "--bone-mask", str(synthetic["mask"]),
                   "--hovernet-json", str(synthetic["det"]),
                   "--predictions", str(synthetic["pred"]),
                   "--wide-xy", "500", "500", "--wide-size", "3000",
                   "--tight-xy", "1500", "1600", "--tight-size", "600",
                   "--panel-px", "300",
                   "--output", str(out)])
    assert rc == 0
    assert _png_size(out)[0] >= _min_raster_px()


def test_smoke_figS4_model_panel_without_annotations(synthetic, tmp_path):
    mod = _load("_smoke_s3", "figS4_field.py")
    out = tmp_path / "figS4_synthetic.png"
    rc = mod.main(["--wsi", str(synthetic["wsi"]),
                   "--predictions", str(synthetic["pred"]),
                   "--crop-x", "800", "--crop-y", "800",
                   "--crop-size", "2400", "--level", "1",
                   "--output", str(out)])
    assert rc == 0
    assert _png_size(out)[0] >= _min_raster_px()


def test_smoke_figS4_needs_some_overlay(synthetic, tmp_path):
    mod = _load("_smoke_s3_none", "figS4_field.py")
    with pytest.raises(SystemExit):
        mod.main(["--wsi", str(synthetic["wsi"]),
                  "--crop-x", "800", "--crop-y", "800",
                  "--crop-size", "2400",
                  "--output", str(tmp_path / "x.png")])


def test_smoke_graphical_abstract_from_counts(synthetic, tmp_path):
    mod = _load("_smoke_ga", "graphical_abstract.py")
    out = tmp_path / "ga_synthetic.png"
    rc = mod.main(["--wsi", str(synthetic["wsi"]),
                   "--predictions", str(synthetic["pred"]),
                   "--crop-xy", "1200", "1300", "--crop-size", "800", "800",
                   "--counts-csv", str(synthetic["counts"]),
                   "--headline-kind", "model",
                   "--output", str(out)])
    assert rc == 0
    assert _png_size(out) == (2559, 984)


def test_smoke_graphical_abstract_needs_headline(synthetic, tmp_path):
    """No cohort constant may stand in for a missing headline."""
    mod = _load("_smoke_ga_none", "graphical_abstract.py")
    with pytest.raises(SystemExit):
        mod.main(["--wsi", str(synthetic["wsi"]),
                  "--predictions", str(synthetic["pred"]),
                  "--crop-xy", "1200", "1300", "--crop-size", "800", "800",
                  "--output", str(tmp_path / "x.png")])


def test_smoke_fig1_field_scan_without_annotations(synthetic, tmp_path):
    """Both scan stages run on a slide with no expert annotations."""
    import pandas as pd
    mod = _load("_smoke_scan", "../../paper/analyses/fig1_field_scan.py")
    common = ["--bone-mask", str(synthetic["mask"]), "--mpp", str(SYN_MPP),
              "--mask-scale", "0.25", "--region", "200", "3800", "200", "3800",
              "--field-px", "600"]
    grid = tmp_path / "grid.csv"
    assert mod.main(["grid", *common, "--hovernet-json", str(synthetic["det"]),
                     "--min-det", "1", "--output", str(grid)]) == 0
    table = pd.read_csv(grid)
    assert list(table.columns) == ["x0", "y0", "bone_frac", "surface_px",
                                   "n_det"]
    assert len(table) > 0
    differ = tmp_path / "differ.csv"
    assert mod.main(["differ", *common, "--predictions", str(synthetic["pred"]),
                     "--min-det", "1", "--min-frac-out", "0.0",
                     "--bone-min", "0.0", "--bone-max", "1.0",
                     "--output", str(differ)]) == 0
    ranked = pd.read_csv(differ)
    assert len(ranked) > 0 and ranked["rank"].tolist()[0] == 1
    assert "gt_ob" not in ranked.columns


def test_smoke_gabstract_field_scan(synthetic, tmp_path):
    """The graphical-abstract screen runs on a generic prediction table."""
    import pandas as pd
    rng = np.random.default_rng(7)
    n = 4000
    nuclei = pd.DataFrame({
        "slide_id": np.where(np.arange(n) < n // 2, "SLIDE_001", "SLIDE_002"),
        "x_wsi": rng.uniform(0, 6000, n), "y_wsi": rng.uniform(0, 6000, n),
        "predicted_label": np.where(rng.uniform(size=n) > 0.5,
                                    "osteoblast", "osteocyte"),
        "bone_surface_dist_um": rng.uniform(0, 30, n)})
    nuclei_path = tmp_path / "nuclei.csv"
    nuclei.to_csv(nuclei_path, index=False)
    mod = _load("_smoke_gascan", "../../paper/analyses/gabstract_field_scan.py")
    out = tmp_path / "ga_candidates.csv"
    rc = mod.main(["--nuclei-csv", str(nuclei_path), "--mpp", str(SYN_MPP),
                   "--slide-donor-csv", str(synthetic["counts"]),
                   "--donors", "DONOR_01", "--min-cells", "10",
                   "--min-per-class", "2", "--min-deep-oc", "1",
                   "--min-surface-ob", "1", "--output", str(out)])
    assert rc == 0
    shortlist = pd.read_csv(out)
    assert set(shortlist.donor) == {"DONOR_01"}
    assert shortlist.score.is_monotonic_decreasing


def test_headline_from_values_json(tmp_path):
    mod = _load("_values_ga", "graphical_abstract.py")
    values = tmp_path / "VALUES.json"
    values.write_text(json.dumps({"ga": {"headline_n": 1234,
                                         "headline_kind": "model",
                                         "n_slides": 7, "n_donors": 3}}))
    args = mod.parse_args(["--image", "x.png", "--mpp", "0.25",
                           "--predictions", "p.csv",
                           "--crop-xy", "0", "0", "--crop-size", "10", "10",
                           "--values-json", str(values),
                           "--output", str(tmp_path / "o.png")])
    head = mod.resolve_headline(args)
    assert (head["n"], head["slides"], head["donors"], head["kind"]) == \
        (1234, 7, 3, "model")
