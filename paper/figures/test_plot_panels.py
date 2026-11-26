"""Fidelity tests for plot_panels.py and compose_figures.py.

Every drawn number is read back from the Matplotlib artists and compared
with the panel's CSV and VALUES.json: bar heights, bin counts and widths,
curve vertices, marker positions, median lines, confidence intervals, box
statistics, tick-label order and every annotation string.

Two data sets are exercised:

* a tiny synthetic set generated inside the test (generic names, no
  project identifier), always run, which is the CI smoke test;
* the real per-panel CSVs, when the environment names them:

  - ``OSTEOVISION_PANEL_DATA``: folder of per-panel CSV files;
  - ``OSTEOVISION_VALUES``: VALUES.json written by panel_data.py. If unset,
    a VALUES dict is built from the audit outputs below;
  - ``OSTEOVISION_AUDIT_DIR``: the post-submission folder holding
    ``figures/DATA_EXPORTS.md`` and ``audit/scripts/P6-FIG/p6_fig_results.json``.
    When present, drawn labels and counts are also checked against those
    independently written records;
  - ``OSTEOVISION_GEE``: the GEE results CSV (``results_gee_310.csv``),
    used only to build VALUES for Figure 4 when ``OSTEOVISION_VALUES`` is unset.

Real-data tests skip when their inputs are absent.
"""
from __future__ import annotations

import csv
import itertools
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.text import Text  # noqa: E402

import compose_figures as cf  # noqa: E402
import plot_panels as pp  # noqa: E402

LAYOUT = pp.load_layout()
STYLE = LAYOUT["style"]
RESEARCH_ID = [re.compile(r"BONE_\d+_[FM]\d+"), re.compile(r"\bBONE_\d{1,3}\b")]

# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

REAL_DIR = os.environ.get("OSTEOVISION_PANEL_DATA")
VALUES_PATH = os.environ.get("OSTEOVISION_VALUES")
AUDIT_DIR = os.environ.get("OSTEOVISION_AUDIT_DIR")
GEE_PATH = os.environ.get("OSTEOVISION_GEE")


def _audit():
    if not AUDIT_DIR:
        return None
    p6 = Path(AUDIT_DIR) / "audit" / "scripts" / "P6-FIG" / "p6_fig_results.json"
    md = Path(AUDIT_DIR) / "figures" / "DATA_EXPORTS.md"
    if not (p6.exists() and md.exists()):
        return None
    return {"p6": json.loads(p6.read_text(encoding="utf-8"))["panels"],
            "md": md.read_text(encoding="utf-8")}


AUDIT = _audit()


def values_from_audit(p6, gee_csv):
    """VALUES dict built from p6_fig_results.json and the GEE results CSV."""
    rows = [r for r in csv.DictReader(open(gee_csv, encoding="utf-8"))
            if r["slides"] == "310" and r["set"] == "A" and r["source"] == "GT" and r["effect"] == "sex"]
    g = {r["cell"]: r for r in rows}

    def rr(cell):
        r = g[cell]
        return {"rr": float(r["RR"]), "ci_low": float(r["lo"]), "ci_high": float(r["hi"]), "p": float(r["p"])}

    c = p6["Fig3C"]["summary_310"]
    return {
        "Fig3A": {"pooled_auc": p6["Fig3A"]["pooled_auc_310"]},
        "Fig3B": {"mean_fold_auc": p6["Fig3B"]["mean_310"], "sd_fold_auc": p6["Fig3B"]["sd_310"],
                  "pooled_auc": p6["Fig3A"]["pooled_auc_310"],
                  "n_folds": len(p6["Fig3B"]["vertices_per_donor"])},
        "FigS3": {"pooled_auc": p6["S2A"]["pooled_310"]},
        "Fig3C": {"observed_auc": c["observed_mean_fold_auc"], "p_value": c["p"],
                  "n_permutations": c["n"], "n_at_or_above": c["n_at_or_above_observed"]},
        "Fig4A": rr("Osteoblasts"), "Fig4B": rr("Osteocytes"),
    }


def _real_values():
    if VALUES_PATH and Path(VALUES_PATH).exists():
        return pp.load_values(VALUES_PATH)
    if AUDIT and GEE_PATH and Path(GEE_PATH).exists():
        return values_from_audit(AUDIT["p6"], GEE_PATH)
    return None


REAL_OK = bool(REAL_DIR and Path(REAL_DIR).is_dir())
REAL_VALUES = _real_values() if REAL_OK else None
needs_real = pytest.mark.skipif(not (REAL_OK and REAL_VALUES),
                                reason="set OSTEOVISION_PANEL_DATA and OSTEOVISION_VALUES (or the audit inputs)")
needs_audit = pytest.mark.skipif(AUDIT is None, reason="set OSTEOVISION_AUDIT_DIR")


def _label_lines(text):
    """Lines of a drawn label, plus each pair of adjacent lines joined by a space.

    The Fig 3C stack prints "Observed" / "AUC = 0.97" on two lines; joined it
    is the producer's single-line label "Observed AUC = 0.97".
    """
    lines = text.split("\n")
    return set(lines) | {" ".join(lines[i:i + 2]) for i in range(len(lines) - 1)}


def md_labels():
    """Backticked label strings in DATA_EXPORTS.md."""
    return set(re.findall(r"`([^`]+)`", AUDIT["md"])) if AUDIT else set()


# ---------------------------------------------------------------------------
# Synthetic smoke data (generic names; values arbitrary but self-consistent)
# ---------------------------------------------------------------------------

def make_synthetic(folder: Path):
    """Write one small CSV per panel and a matching VALUES.json; return its path."""
    rng = np.random.default_rng(7)
    folder.mkdir(parents=True, exist_ok=True)

    def w(name, df):
        df.to_csv(folder / f"{name}_12.csv", index=False, encoding="utf-8", lineterminator="\n")

    w("Fig2A_DetectionPRF", pd.DataFrame({"Metric": ["Precision", "Recall", "F1"],
                                          "Band X": [0.2, 0.5, 0.3], "Band Y": [0.25, 0.6, 0.33]}))
    w("Fig2B_PerSlideF1", pd.DataFrame({"Per-slide score": np.sort(rng.uniform(0.02, 0.4, 12)).round(6)}))

    def roc(n, k):
        x = np.r_[0, np.sort(rng.uniform(0, 1, n)), 1]
        y = np.r_[0, np.sort(1 - (1 - np.sort(rng.uniform(0, 1, n))) ** k), 1]
        return x.round(6), y.round(6)

    xa, ya = roc(20, 4)
    w("Fig3A_ROC", pd.DataFrame({"X": np.r_[xa, 0, 1], "Model": np.r_[ya, np.nan, np.nan],
                                 "Chance": np.r_[np.full(len(xa), np.nan), 0, 1]}))
    grid = np.linspace(0, 1, 11)
    mean = np.sqrt(grid).round(6)
    rows = [{"X": g, "Per-fold mean": m, "Per-fold mean - SD": max(0.0, m - 0.05),
             "Per-fold mean + SD": min(1.0, m + 0.05)} for g, m in zip(grid, mean)]
    xp, yp = roc(10, 4)
    rows += [{"X": a, "Pooled": b} for a, b in zip(xp, yp)]
    rows += [{"X": 0.0, "Chance": 0.0}, {"X": 1.0, "Chance": 1.0}]
    w("Fig3B_PerFoldROC", pd.DataFrame(rows, columns=["X", "Per-fold mean", "Per-fold mean - SD",
                                                      "Per-fold mean + SD", "Pooled", "Chance"]))
    perm = rng.normal(0.5, 0.0012, 50)
    k0 = int(np.floor(perm.min() / 0.001))
    k1 = int(np.floor(perm.max() / 0.001))
    starts = np.arange(k0, k1 + 1) * 0.001
    counts, _ = np.histogram(perm, np.append(starts, starts[-1] + 0.001))
    w("Fig3C_PermNull", pd.DataFrame({"Bin start": starts.round(3), "Bin end": (starts + 0.001).round(3),
                                      "Bin center": (starts + 0.0005).round(4), "Count": counts}))
    w("Fig3D_SignedCoef", pd.DataFrame({"Feature": ["f1", "f2", "f3"], "Class P (+)": [1.5, np.nan, 0.2],
                                        "Class N (−)": [np.nan, -0.8, np.nan]}))
    w("Fig4A_OsteoblastDensityBySex", pd.DataFrame({"Kind A G1": [10.0, 20.0, 30.0, 25.0],
                                                    "Kind A G2": [15.0, 12.0, np.nan, np.nan]}))
    w("Fig4B_OsteocyteDensityBySex", pd.DataFrame({"Kind B G1": [5.0, 7.0, 9.0],
                                                   "Kind B G2": [6.0, 8.0, 4.0]}))
    forest = pd.DataFrame({"Order (top to bottom)": [1, 2], "Cell type": ["Kind A", "Kind A"],
                           "Source": ["Reference", "Model"], "Marker": ["filled", "open"],
                           "RR": [1.2, 0.9], "CI low": [0.8, 0.5], "CI high": [1.8, 1.6]})
    w("Fig5A_SexForest", forest)
    w("Fig5B_AgeForest", forest.assign(RR=[1.1, 1.3], **{"CI high": [1.5, 4.2]}))
    xb, yb = roc(15, 2)
    w("FigS3_ROC", pd.DataFrame({"X": np.r_[xa, xb, 0, 1],
                                 "Small": np.r_[np.full(len(xa), np.nan), yb, np.nan, np.nan],
                                 "Large": np.r_[ya, np.full(len(xb), np.nan), np.nan, np.nan],
                                 "Chance": np.r_[np.full(len(xa) + len(xb), np.nan), 0, 1]}))
    s4 = {"Device P": rng.normal(20, 2, 8).round(2), "Device Q": np.r_[rng.normal(40, 3, 10), 90].round(2)}
    pd.DataFrame({k: pd.Series(v) for k, v in s4.items()}).to_csv(
        folder / "FigS2_GPUtiming_12.csv", index=False, encoding="utf-8")
    values = {
        "Fig3A": {"pooled_auc": 0.81},
        "Fig3B": {"mean_fold_auc": 0.8, "sd_fold_auc": 0.03, "pooled_auc": 0.81, "n_folds": 3},
        "Fig3C": {"observed_auc": 0.97, "p_value": 1 / 51, "n_permutations": 50},
        "Fig4A": {"rr": 1.3, "ci_low": 1.01, "ci_high": 1.7, "p": 0.02},
        "Fig4B": {"rr": 0.9, "ci_low": 0.6, "ci_high": 1.3, "p": 0.5},
        "FigS3": {"pooled_auc": {"Small": 0.7, "Large": 0.8}},
    }
    vp = folder / "VALUES.json"
    vp.write_text(json.dumps(values), encoding="utf-8")
    return vp


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    folder = tmp_path_factory.mktemp("panel_data")
    vp = make_synthetic(folder)
    return folder, pp.load_values(vp), vp


# ---------------------------------------------------------------------------
# Artist access
# ---------------------------------------------------------------------------

def find(axes, prefix):
    """Artists in ``axes`` (and their figure) whose gid starts with ``prefix``."""
    hits = []
    seen = set()
    for ax in axes:
        for a in ax.findobj(lambda o: (o.get_gid() or "").startswith(prefix)):
            if id(a) not in seen:
                seen.add(id(a))
                hits.append(a)
    return hits


def one(axes, gid):
    hits = [a for a in find(axes, gid) if a.get_gid() == gid]
    assert len(hits) == 1, f"expected one artist with gid {gid!r}, found {len(hits)}"
    return hits[0]


def legend_texts(axes):
    out = []
    for ax in axes:
        if ax.get_legend():
            out += [t.get_text() for t in ax.get_legend().get_texts()]
    return out


def ticklabels(ax, axis):
    labs = ax.get_xticklabels() if axis == "x" else ax.get_yticklabels()
    return [t.get_text() for t in labs]


def marker_of(sc):
    """Matplotlib marker code of a scatter collection, read from its path."""
    from matplotlib.markers import MarkerStyle
    path = sc.get_paths()[0]
    for m in ("s", "o", "D", "^"):
        ms = MarkerStyle(m)
        ref = ms.get_path().transformed(ms.get_transform())
        if len(ref.vertices) == len(path.vertices) and np.allclose(ref.vertices, path.vertices):
            return m
    return None


def hexes(colors):
    if isinstance(colors, str):
        return {matplotlib.colors.to_hex(colors).lower()}
    return {matplotlib.colors.to_hex(c).lower() for c in matplotlib.colors.to_rgba_array(colors)}


OB = pp._common.CELL_STYLE["OB"]
OC = pp._common.CELL_STYLE["OC"]
RESERVED = {OB["color"].lower(), OC["color"].lower()}


def expected_encoding(name):
    """(colour, marker, contrast) the set-wide rule assigns to a cell-type name."""
    return pp.cell_encoding(name, STYLE["neutral_fill"])


def assert_cell_marker(sc, name, filled):
    color, marker, edge = expected_encoding(name)
    assert marker_of(sc) == marker, (name, marker_of(sc))
    if filled:
        assert hexes(sc.get_facecolor()) == {color.lower()}
        assert hexes(sc.get_edgecolor()) == {edge.lower()}
    else:
        # Top stroke unfilled (the contrast ring shows inside it);
        # the layer beneath carries the white centre and the contrast stroke.
        assert hexes(sc.get_facecolor()) == set()
        assert hexes(sc.get_edgecolor()) == {color.lower()}
        under = [c for c in sc.axes.collections
                 if c is not sc and np.allclose(c.get_offsets(), sc.get_offsets())
                 and hexes(c.get_facecolor()) == {"#ffffff"}]
        assert under and hexes(under[0].get_edgecolor()) == {edge.lower()}
        assert under[0].get_linewidths()[0] > sc.get_linewidths()[0]


def xy(df, col):
    sub = df[[df.columns[0], col]].dropna()
    return sub.iloc[:, 0].to_numpy(float), sub[col].to_numpy(float)


def csv_for(folder, panel, key="stem"):
    return pp.read_csv(pp.find_panel_csv(folder, LAYOUT["panels"][panel][key]))


# ---------------------------------------------------------------------------
# Per-panel fidelity checks (shared by the synthetic and the real data)
# ---------------------------------------------------------------------------

def check_fig2a(axes, folder, values):
    df = csv_for(folder, "Fig2A")
    for s in df.columns[1:]:
        for cat, val in zip(df.iloc[:, 0], df[s]):
            assert one(axes, f"bar|{s}|{cat}").get_height() == float(val)
    assert len(find(axes, "bar|")) == len(df) * (len(df.columns) - 1)
    assert legend_texts(axes) == [str(s) for s in df.columns[1:]]
    assert ticklabels(axes[0], "x") == df.iloc[:, 0].astype(str).tolist()


def check_fig2b(axes, folder, values):
    df = csv_for(folder, "Fig2B")
    vals = df.iloc[:, 0].to_numpy(float)
    w = float(LAYOUT["panels"]["Fig2B"]["bin_width"])
    bars = sorted(find(axes, "bin|"), key=lambda b: b.get_x())
    centers = np.array([b.get_x() + b.get_width() / 2 for b in bars])
    heights = np.array([b.get_height() for b in bars])
    # Independent recount with np.histogram on edges half a bin either side.
    expect, _ = np.histogram(vals, np.append(centers - w / 2, centers[-1] + w / 2))
    assert heights.tolist() == expect.tolist()
    assert heights.sum() == len(vals)
    assert all(abs(b.get_width() - w) < 1e-12 for b in bars)
    assert ticklabels(axes[0], "x") == [f"{c:.2f}" for c in centers]
    assert axes[0].get_xlabel() == df.columns[0]


def _check_curves(axes, df):
    for c in df.columns[1:]:
        x, y = xy(df, c)
        kind = "reference" if pp._is_reference(c) else "curve"
        hits = [a for a in find(axes, f"{kind}|{c}") if a.get_gid() == f"{kind}|{c}"]
        if not hits and kind == "curve":
            hits = [a for a in find(axes, f"fold|{c}") if a.get_gid() == f"fold|{c}"]
        assert len(hits) == 1, c
        lx, ly = hits[0].get_data()
        assert np.array_equal(np.asarray(lx, float), x) and np.array_equal(np.asarray(ly, float), y), c


def check_fig3a(axes, folder, values):
    df = csv_for(folder, "Fig3A")
    _check_curves(axes, df)
    expect = LAYOUT["panels"]["Fig3A"]["label"].format(**values["Fig3A"])
    assert one(axes, "label").get_text() == expect


def check_fig3b(axes, folder, values):
    df = csv_for(folder, "Fig3B")
    # Mean, pooled and chance are lines; the ± SD columns are one filled band.
    _check_curves(axes, df[["X", "Per-fold mean", "Pooled", "Chance"]])
    assert not find(axes, "fold|")                      # no single fold's curve
    band = one(axes, "band|mean_sd")
    verts = np.vstack([p.vertices for p in band.get_paths()])
    _, lo = xy(df, "Per-fold mean - SD")
    _, hi = xy(df, "Per-fold mean + SD")
    assert np.isclose(verts[:, 1].min(), lo.min()) and np.isclose(verts[:, 1].max(), hi.max())
    leg = legend_texts(axes)
    assert leg[0] == LAYOUT["panels"]["Fig3B"]["fold_legend"].format(n_folds=values["Fig3B"]["n_folds"])
    assert leg[1:] == ["Pooled", "Chance"]
    lines = [t.format(**values["Fig3B"]) for t in LAYOUT["panels"]["Fig3B"]["labels"]]
    assert one(axes, "label").get_text() == "\n".join(lines)


def check_fig3c(axes, folder, values):
    df = csv_for(folder, "Fig3C")
    start, end, counts = df["Bin start"].to_numpy(float), df["Bin end"].to_numpy(float), df["Count"].to_numpy(int)
    bars = sorted(find(axes, "bin|"), key=lambda b: b.get_x())
    assert [b.get_height() for b in bars] == counts.tolist()
    assert np.allclose([b.get_x() for b in bars], start, atol=1e-12)
    assert np.allclose([b.get_width() for b in bars], end - start, atol=1e-12)
    # No gaps and no overlap: each bar ends where the next begins.
    assert np.allclose([b.get_x() + b.get_width() for b in bars[:-1]], [b.get_x() for b in bars[1:]], atol=1e-12)
    obs = one(axes, "observed")
    assert set(obs.get_xdata()) == {values["Fig3C"]["observed_auc"]}
    ax_l, ax_r = axes[1], axes[2]
    w = float(np.median(end - start))
    assert np.allclose(ax_l.get_xlim(), (start[0] - w / 2, end[-1] + w / 2))
    assert ax_l.get_ylim()[1] >= counts.max()
    n = int(counts.sum())
    cfg = LAYOUT["panels"]["Fig3C"]
    assert one(axes, "null_label").get_text() == cfg["null_label"].format(n_permutations=n)
    fields = dict(values["Fig3C"], p_label=pp.format_p(values["Fig3C"]["p_value"]))
    lab_t = one(axes, "observed_label")
    assert lab_t.get_text() == "\n".join(t.format(**fields) for t in cfg["observed_label"])
    assert len(lab_t.get_text().split("\n")) == 3
    raw_path = pp.find_panel_csv(folder, cfg["raw_stem"], required=False)
    if raw_path is not None:
        raw = pp.read_csv(raw_path).iloc[:, 0].to_numpy(float)
        assert np.histogram(raw, np.append(start, end[-1]))[0].tolist() == counts.tolist()
    # Layout: the stack is right of the line, top-aligned, in a white box,
    # inside the right segment (so it cannot cross the axis break), and it
    # touches no bar, the line, the null label or the frame.
    fig = axes[0].figure
    r = fig.canvas.get_renderer()
    patch = lab_t.get_bbox_patch()
    assert patch is not None and hexes(patch.get_facecolor()) == {"#ffffff"}
    assert lab_t.get_va() == "top" and lab_t.get_ha() == "left"
    lab = patch.get_window_extent(r)
    line = obs.get_window_extent(r)
    null = one(axes, "null_label").get_window_extent(r)
    assert lab.x0 > line.x1
    box_r = ax_r.get_window_extent(r)
    assert lab.x0 > box_r.x0 and lab.x1 < ax_r.spines["right"].get_window_extent(r).x0
    assert box_r.y0 < lab.y0 and lab.y1 <= box_r.y1 + 0.5
    assert not lab.overlaps(null)
    for b in bars:
        assert not lab.overlaps(b.get_window_extent(r)), b.get_gid()
        assert not null.overlaps(b.get_window_extent(r)), b.get_gid()
    assert null.y0 >= ax_l.get_window_extent(r).y1 - 0.5   # above the left segment
    assert hexes(obs.get_color()) == {STYLE["neutral_line"].lower()} and obs.get_linestyle() != "-"


def check_fig3d(axes, folder, values):
    df = csv_for(folder, "Fig3D")
    classes = list(df.columns[1:])
    for i, feat in enumerate(df.iloc[:, 0]):
        for c in classes:
            v = df.iloc[i][c]
            if pd.isna(v):
                assert not find(axes, f"bar|{feat}|{c}")
            else:
                assert one(axes, f"bar|{feat}|{c}").get_width() == float(v)
    assert ticklabels(axes[0], "y") == df.iloc[:, 0].astype(str).tolist()[::-1]
    assert legend_texts(axes) == [str(c) for c in classes]
    # A class column named for a cell type is drawn in that cell type's
    # colour with its contrast edge (navy + white, yellow + black).
    for c in classes:
        key = pp.cell_type_key(c)
        if key is None:
            continue
        color, _m, edge = expected_encoding(c)
        for b in find(axes, "bar|"):
            if b.get_gid().endswith(f"|{c}"):
                assert matplotlib.colors.to_hex(b.get_facecolor()).lower() == color.lower()
                assert matplotlib.colors.to_hex(b.get_edgecolor()).lower() == edge.lower()


def _check_fig4(panel, axes, folder, values):
    df = csv_for(folder, panel)
    cfg = LAYOUT["panels"][panel]
    ax = axes[0]
    r = ax.figure.canvas.get_renderer()
    shapes = set()
    for i, col in enumerate(df.columns):
        vals = df[col].dropna().to_numpy(float)
        sc = one(axes, f"points|{col}")
        off = sc.get_offsets()
        assert sorted(off[:, 1].tolist()) == sorted(vals.tolist())
        assert np.all(np.abs(off[:, 0] - i) < 0.5)
        med = one(axes, f"median|{col}")
        assert set(med.get_ydata()) == {float(np.median(vals))}
        # Encoding: colour and shape from the cell type, filled (expert).
        cell = pp._parse_group_header(col)[0]
        assert_cell_marker(sc, cell, filled=True)
        shapes.add(marker_of(sc))
        # Markers do not overlap (beeswarm), measured in display pixels.
        disp = ax.transData.transform(off)
        d_px = np.sqrt(sc.get_sizes()[0]) * ax.figure.dpi / 72
        for a, b in itertools.combinations(disp, 2):
            assert np.hypot(*(a - b)) >= 0.95 * d_px
    # Sex (the group) is never carried by shape: one shape per panel.
    assert len(shapes) == 1
    names = cfg["group_names"]
    assert ticklabels(ax, "x") == [names.get(pp._parse_group_header(c)[1], pp._parse_group_header(c)[1])
                                   for c in df.columns]
    # In-panel cell-type label: text from the header through cfg["cell_labels"],
    # 9 pt, inside the axes, touching no point, median line or annotation.
    cells = {pp._parse_group_header(c)[0] for c in df.columns}
    lab = one(axes, "cell_label")
    want = cfg["cell_labels"].get(next(iter(cells)), next(iter(cells))) if len(cells) == 1 else " / ".join(sorted(cells))
    assert lab.get_text() == want
    assert lab.get_fontsize() == STYLE["font_pt"]
    lb = lab.get_window_extent(r)
    axb = ax.get_window_extent(r)
    if cfg.get("cell_label_title"):
        # Shown as a title: above the axes and centered on them.
        assert lb.y0 >= axb.y1 - 0.5
        assert abs((lb.x0 + lb.x1) / 2 - (axb.x0 + axb.x1) / 2) <= 1.0
    else:
        assert axb.x0 <= lb.x0 and lb.x1 <= axb.x1 and axb.y0 <= lb.y0 and lb.y1 <= axb.y1
    for a in find(axes, "median|") + find(axes, "annotation"):
        assert not lb.overlaps(a.get_window_extent(r)), a.get_gid()
    for col in df.columns:
        sc = one(axes, f"points|{col}")
        rad = np.sqrt(sc.get_sizes()[0]) / 2 * ax.figure.dpi / 72
        for x, y in ax.transData.transform(sc.get_offsets()):
            assert not lb.overlaps(matplotlib.transforms.Bbox.from_extents(x - rad, y - rad, x + rad, y + rad))
    v = values.get(panel, {})
    if "rr" not in v:
        assert not find(axes, "annotation")
        return
    sig = cfg["sig_marks"]["significant" if v["p"] < STYLE["alpha"] else "not_significant"]
    assert one(axes, "annotation").get_text() == cfg["annotation"].format(sig=sig, **v)
    ann = one(axes, "annotation").get_window_extent(r)
    for col in df.columns:
        for p in ax.transData.transform(one(axes, f"points|{col}").get_offsets()):
            assert not ann.contains(*p)


def check_fig4a(axes, folder, values):
    _check_fig4("Fig4A", axes, folder, values)


def check_fig4b(axes, folder, values):
    _check_fig4("Fig4B", axes, folder, values)


def _check_forest(panel, axes, folder, values):
    df = csv_for(folder, panel).sort_values("Order (top to bottom)", kind="stable").reset_index(drop=True)
    ax = axes[0]
    ys = []
    for i, row in df.iterrows():
        filled = row["Marker"].strip().lower() == "filled"
        pts = one(axes, f"rr|{i}|{'filled' if filled else 'open'}")
        (x, y), = pts.get_offsets().tolist()
        assert x == float(row["RR"])
        ys.append(y)
        ci = one(axes, f"ci|{i}")
        assert list(ci.get_xdata()) == [float(row["CI low"]), float(row["CI high"])]
        assert set(ci.get_ydata()) == {y}
        # Encoding: shape and colour by cell type, fill by source.
        assert_cell_marker(pts, row["Cell type"], filled)
    assert ys == sorted(ys, reverse=True)                     # file order, top to bottom
    labs = ax.get_yticklabels()
    order = np.argsort([-t.get_position()[1] for t in labs])
    assert [labs[k].get_text() for k in order] == df["Source"].astype(str).tolist()
    # One group label per run of a cell type, centred on its rows.
    runs = []
    for i, c in enumerate(df["Cell type"].astype(str)):
        if not runs or runs[-1][0] != c:
            runs.append((c, []))
        runs[-1][1].append(ys[i])
    for c, rows in runs:
        t = one(axes, f"group|{c}")
        assert t.get_text() == c and t.get_rotation() == 90
        assert t.get_position()[1] == float(np.mean(rows))
    assert ax.get_legend() is None
    x0, x1 = ax.get_xlim()
    assert x0 <= df["CI low"].min() and x1 >= df["CI high"].max()
    ref = one(axes, "reference|1")
    assert hexes(ref.get_color()) == {pp._common.REFERENCE_GREY.lower()} and ref.get_linestyle() == "--"


def check_fig5a(axes, folder, values):
    _check_forest("Fig5A", axes, folder, values)


def check_fig5b(axes, folder, values):
    _check_forest("Fig5B", axes, folder, values)


def check_figs3(axes, folder, values):
    df = csv_for(folder, "FigS3")
    _check_curves(axes, df)
    aucs = values["FigS3"]["pooled_auc"]
    curves = sorted([c for c in df.columns[1:] if not pp._is_reference(c)], key=lambda c: -aucs[c])
    lines = [LAYOUT["panels"]["FigS3"]["label"].format(series=c, auc=aucs[c]) for c in curves]
    assert one(axes, "label").get_text() == "\n".join(lines)
    assert legend_texts(axes)[:len(curves)] == curves

def tukey(vals, whis, method):
    q1, q3 = np.percentile(vals, [25, 75], method=method)
    lo, hi = q1 - whis * (q3 - q1), q3 + whis * (q3 - q1)
    inside = vals[(vals >= lo) & (vals <= hi)]
    return inside.min(), inside.max(), int(np.sum((vals < lo) | (vals > hi)))


def check_figs2(axes, folder, values):
    df = csv_for(folder, "FigS2")
    whis = float(LAYOUT["panels"]["FigS2"]["whisker"])
    method = LAYOUT["panels"]["FigS2"]["quartile_method"]
    for k, c in enumerate(df.columns):
        vals = df[c].dropna().to_numpy(float)
        assert set(one(axes, f"medians|{k}").get_ydata()) == {float(np.median(vals))}
        wlo, whi, nfl = tukey(vals, whis, method)
        ys = sorted(set(one(axes, f"whiskers|{2 * k}").get_ydata()) | set(one(axes, f"whiskers|{2 * k + 1}").get_ydata()))
        assert np.isclose(ys[0], wlo) and np.isclose(ys[-1], whi)
        fl = one(axes, f"fliers|{k}")
        assert len(fl.get_ydata()) == nfl and fl.get_marker() == "D"
    assert ticklabels(axes[0], "x") == [str(c) for c in df.columns]
    assert axes[0].get_ylim()[1] >= np.nanmax(df.to_numpy(float))


CHECKS = {
    "Fig2A": check_fig2a, "Fig2B": check_fig2b,
    "Fig3A": check_fig3a, "Fig3B": check_fig3b, "Fig3C": check_fig3c, "Fig3D": check_fig3d,
    "Fig4A": check_fig4a, "Fig4B": check_fig4b, "Fig5A": check_fig5a, "Fig5B": check_fig5b,
    "FigS3": check_figs3, "FigS2": check_figs2,
}


CELL_TYPE_PANELS = {"Fig3D", "Fig4A", "Fig4B", "Fig5A", "Fig5B"}


def reserved_hue_artists(axes):
    """Artists in ``axes`` that use navy #08306B or yellow #FFD92F."""
    hits = []
    for ax in axes:
        for a in ax.findobj():
            cols = set()
            for getter in ("get_facecolor", "get_edgecolor", "get_color"):
                fn = getattr(a, getter, None)
                if fn is None:
                    continue
                try:
                    c = fn()
                    if isinstance(c, str) or (np.ndim(c) and len(np.ravel(c))):
                        cols |= hexes(c)
                except (ValueError, TypeError):
                    pass
            if cols & RESERVED:
                hits.append(a)
    return hits


MARKER_PANELS = {"Fig4A", "Fig4B", "Fig5A", "Fig5B"}


def marker_codes(axes):
    """(artist, marker code) for every scatter collection and marked line in ``axes``."""
    from matplotlib.collections import PathCollection
    from matplotlib.lines import Line2D
    out = []
    for ax in axes:
        for a in ax.findobj(lambda o: isinstance(o, (PathCollection, Line2D))):
            if isinstance(a, PathCollection):
                if len(a.get_offsets()):
                    out.append((a, marker_of(a)))
            elif a.get_marker() not in (None, "None", "none", "", " "):
                out.append((a, a.get_marker()))
    return out


def check_encoding(panel, axes):
    """Rules 1 and 3: the reserved hues, the square and the circle appear only
    where cell type is drawn, and there each square or circle is a cell-type marker."""
    hits = reserved_hue_artists(axes)
    if panel not in CELL_TYPE_PANELS:
        assert not hits, (panel, [h.get_gid() for h in hits])
    for a, m in marker_codes(axes):
        if m not in ("o", "s"):
            continue
        assert panel in MARKER_PANELS, (panel, a.get_gid(), m)
        gid = a.get_gid() or ""
        if gid:  # the top layer of each cell-type marker carries a gid
            assert gid.startswith(("points|", "rr|")), (panel, gid, m)


def generic_checks(fig, axes):
    """Text >= 9 pt, annotations do not collide, everything inside the figure."""
    r = fig.canvas.get_renderer()
    for t in fig.findobj(Text):
        if t.get_visible() and t.get_text().strip():
            assert t.get_fontsize() >= pp._markers.MIN_TEXT_PT - 1e-9, t.get_text()
            for rx in RESEARCH_ID:
                assert not rx.search(t.get_text()), t.get_text()
    boxes = []
    for ax in axes:
        boxes += [(t.get_text(), t.get_window_extent(r)) for t in ax.texts if t.get_text().strip()]
        if ax.get_legend():
            boxes.append(("legend", ax.get_legend().get_window_extent(r)))
    for (na, a), (nb, b) in itertools.combinations(boxes, 2):
        assert not a.overlaps(b), (na, nb)
    fb = fig.bbox
    for ax in axes:
        tb = pp.drawn_extent(ax, r)
        assert tb.x0 >= fb.x0 - 0.5 and tb.y0 >= fb.y0 - 0.5 and tb.x1 <= fb.x1 + 0.5 and tb.y1 <= fb.y1 + 0.5


# ---------------------------------------------------------------------------
# Tests: synthetic smoke set
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("panel", pp.PANEL_IDS)
def test_synthetic_panel_fidelity(panel, synthetic):
    folder, values, _ = synthetic
    fig, out = pp.build_panel(panel, folder, values, LAYOUT)
    try:
        fig.canvas.draw()
        CHECKS[panel](out.axes, folder, values)
        check_encoding(panel, out.axes)
        generic_checks(fig, out.axes)
    finally:
        plt.close(fig)


def test_synthetic_cli_and_composites(synthetic, tmp_path):
    folder, _values, vp = synthetic
    pp.main(["--data", str(folder), "--values", str(vp), "--out", str(tmp_path / "p")])
    for panel in pp.PANEL_IDS:
        stem = LAYOUT["panels"][panel]["stem"]
        for ext in ("pdf", "png"):
            assert (tmp_path / "p" / f"{stem}.{ext}").stat().st_size > 1000, (stem, ext)
    cf.main(["--data", str(folder), "--values", str(vp), "--out", str(tmp_path / "c"),
             "--figures", "Figure4,FigureS3"])
    for name in ("Figure4", "FigureS3"):
        for ext in ("pdf", "png", "tif", "thumb.png"):
            p = tmp_path / "c" / (f"{name}.{ext}" if ext != "thumb.png" else f"{name}_thumb.png")
            assert p.stat().st_size > 1000, p


def test_missing_value_key_is_an_error(synthetic):
    folder, values, _ = synthetic
    bad = {k: v for k, v in values.items() if k != "Fig3C"}
    with pytest.raises(KeyError, match="Fig3C.observed_auc"):
        pp.build_panel("Fig3C", folder, bad, LAYOUT)
    plt.close("all")


def test_inconsistent_raw_permutations_refused(synthetic, tmp_path):
    folder, values, _ = synthetic
    for p in folder.glob("*.csv"):
        (tmp_path / p.name).write_bytes(p.read_bytes())
    pd.DataFrame({"Permuted AUC": [0.5, 0.5]}).to_csv(tmp_path / "Fig3C_PermNull_raw_12.csv", index=False)
    with pytest.raises(ValueError, match="re-bin"):
        pp.build_panel("Fig3C", tmp_path, values, LAYOUT)
    plt.close("all")


def test_find_panel_csv_suffixes(tmp_path):
    for name in ("Fig3C_PermNull_310.csv", "Fig3C_PermNull_raw_310.csv"):
        (tmp_path / name).write_text("a\n1\n")
    assert pp.find_panel_csv(tmp_path, "Fig3C_PermNull").name == "Fig3C_PermNull_310.csv"
    assert pp.find_panel_csv(tmp_path, "Fig3C_PermNull_raw").name == "Fig3C_PermNull_raw_310.csv"
    (tmp_path / "Fig3C_PermNull.csv").write_text("a\n1\n")
    with pytest.raises(FileExistsError):
        pp.find_panel_csv(tmp_path, "Fig3C_PermNull")


# ---------------------------------------------------------------------------
# Tests: real 310-slide data
# ---------------------------------------------------------------------------

@needs_real
@pytest.mark.parametrize("panel", pp.PANEL_IDS)
def test_real_panel_fidelity(panel):
    fig, out = pp.build_panel(panel, REAL_DIR, REAL_VALUES, LAYOUT)
    try:
        fig.canvas.draw()
        CHECKS[panel](out.axes, REAL_DIR, REAL_VALUES)
        check_encoding(panel, out.axes)
        generic_checks(fig, out.axes)
    finally:
        plt.close(fig)


@needs_real
@pytest.mark.parametrize("name", cf.COMPOSITE_IDS)
def test_real_composite(name):
    fig, outs = cf.build_composite(name, REAL_DIR, REAL_VALUES, LAYOUT)
    try:
        fig.canvas.draw()
        assert fig.get_figwidth() * 25.4 <= 190.0 + 1e-6
        letters = [t.get_text() for t in fig.texts if (t.get_gid() or "").startswith("letter|")]
        # Single-panel figures carry an empty letter and draw none.
        assert letters == [x for row in LAYOUT["composites"][name]["letters"] for x in row if x]
        for panel, out in outs.items():
            CHECKS[panel](out.axes, REAL_DIR, REAL_VALUES)
            generic_checks(fig, out.axes)
        # Panels do not intrude on one another.
        r = fig.canvas.get_renderer()
        boxes = {p: matplotlib.transforms.Bbox.union([pp.drawn_extent(a, r) for a in o.axes]) for p, o in outs.items()}
        for a, b in itertools.combinations(boxes, 2):
            assert not boxes[a].overlaps(boxes[b]), (a, b)
    finally:
        plt.close(fig)


@needs_real
def test_real_pdf_fonts_embedded_and_9pt(tmp_path):
    fitz = pytest.importorskip("fitz")
    fig, _ = cf.build_composite("Figure3", REAL_DIR, REAL_VALUES, LAYOUT)
    paths = cf.save_composite(fig, tmp_path, "Figure3", LAYOUT)
    plt.close(fig)
    doc = fitz.open(paths["pdf"])
    page = doc[0]
    sizes, fonts, texts = [], set(), []
    for b in page.get_text("dict")["blocks"]:
        for line in b.get("lines", []):
            for s in line["spans"]:
                if s["text"].strip():
                    sizes.append(s["size"])
                    fonts.add(s["font"])
                    texts.append(s["text"])
    assert min(sizes) >= 8.95
    assert all("Arial" in f for f in fonts), fonts
    for xref, ext, *_rest in page.get_fonts():
        assert ext not in ("n/a", ""), "font not embedded"
    for rx in RESEARCH_ID:
        assert not any(rx.search(t) for t in texts)


# ---------------------------------------------------------------------------
# Tests: real data against the independently written audit records
# ---------------------------------------------------------------------------

@needs_real
@needs_audit
def test_real_labels_match_data_exports():
    """Every annotation string DATA_EXPORTS.md prints appears verbatim on a panel."""
    want = md_labels()
    drawn = set()
    for panel in ("Fig3A", "Fig3B", "Fig3C", "Fig4A", "Fig4B"):
        fig, out = pp.build_panel(panel, REAL_DIR, REAL_VALUES, LAYOUT)
        for ax in out.axes:
            for t in ax.texts:
                drawn.update(_label_lines(t.get_text()))
        plt.close(fig)
    for label in ("Pooled AUC = 0.96", "Mean per-fold AUC = 0.97 ± 0.01", "p = 0.005",
                  "RR 1.45 (1.08–1.93) *", "RR 1.08 (0.75–1.56) n.s."):
        assert label in want, f"{label!r} not in DATA_EXPORTS.md; the record changed"
        assert label in drawn, label
    assert "Observed AUC = 0.97" in drawn


@needs_real
@needs_audit
def test_real_counts_match_audit():
    p6 = AUDIT["p6"]
    fig, out = pp.build_panel("Fig2B", REAL_DIR, REAL_VALUES, LAYOUT)
    bars = sorted(find(out.axes, "bin|"), key=lambda b: b.get_x())
    assert [b.get_height() for b in bars] == p6["Fig2B"]["hist_310"]
    assert np.allclose([b.get_x() + b.get_width() / 2 for b in bars], p6["Fig2B"]["bin_centers"])
    plt.close(fig)
    fig, out = pp.build_panel("Fig3C", REAL_DIR, REAL_VALUES, LAYOUT)
    bars = sorted(find(out.axes, "bin|"), key=lambda b: b.get_x())
    assert [b.get_height() for b in bars] == p6["Fig3C"]["summary_310"]["bins_0p001_from_0p496"]
    assert np.allclose(out.axes[1].get_xlim(), p6["Fig3C"]["segmented_axis_left_DEC113"])
    plt.close(fig)
    fig, out = pp.build_panel("FigS3", REAL_DIR, REAL_VALUES, LAYOUT)
    assert one(out.axes, "label").get_text().split("\n") == [p6["S2A"]["label_9_310"], p6["S2A"]["label_4_310"]]
    plt.close(fig)
    fig, out = pp.build_panel("FigS2", REAL_DIR, REAL_VALUES, LAYOUT)
    df = csv_for(REAL_DIR, "FigS2")
    assert [df[c].notna().sum() for c in df.columns] == p6["S4"]["runs_310"]
    meds = [one(out.axes, f"medians|{k}").get_ydata()[0] for k in range(len(df.columns))]
    # The CSV holds minutes to 2 dp, so a median of an even count can sit
    # half a cent from the full-precision median the audit recorded.
    assert all(abs(m - a) <= 0.005 + 1e-9 for m, a in zip(meds, p6["S4"]["median_310"]))
    assert out.axes[0].get_ylabel() == p6["S4"]["axis_title"]
    plt.close(fig)
    for panel, key in (("Fig4A", "Osteoblast"), ("Fig4B", "Osteocyte")):
        fig, out = pp.build_panel(panel, REAL_DIR, REAL_VALUES, LAYOUT)
        s = p6["Fig4"]["summary"][key]
        meds = {c[-1]: one(out.axes, f"median|{c}").get_ydata()[0] for c in csv_for(REAL_DIR, panel).columns}
        # The densities are whole numbers since 2026-11-26 (key protection), so a
        # median moves by at most half a unit.
        assert abs(meds["F"] - s["median_F_310"]) <= 0.5 and abs(meds["M"] - s["median_M_310"]) <= 0.5
        plt.close(fig)
    for panel, eff in (("Fig5A", "sex"), ("Fig5B", "age")):
        df = csv_for(REAL_DIR, panel)
        rows = p6["Fig5"]["rows_310"][eff]
        assert [round(r["rr"], 4) for r in rows] == df["RR"].round(4).tolist()
        assert [round(r["hi"], 4) for r in rows] == df["CI high"].round(4).tolist()


@needs_real
@needs_audit
def test_real_figs4_fliers_vs_audit():
    """Points beyond the whiskers equal the audit's recorded counts at 310.

    ``p6_fig_results.json`` records (0, 0, 12, 1, 7). With the configured
    (n + 1)p quartiles the twin reproduces them; NumPy's default "linear"
    rule gives 2 for the fourth GPU. 
    """
    df = csv_for(REAL_DIR, "FigS2")
    whis = float(LAYOUT["panels"]["FigS2"]["whisker"])
    method = LAYOUT["panels"]["FigS2"]["quartile_method"]
    fig, out = pp.build_panel("FigS2", REAL_DIR, REAL_VALUES, LAYOUT)
    drawn = [len(one(out.axes, f"fliers|{k}").get_ydata()) for k in range(len(df.columns))]
    plt.close(fig)
    ours = [tukey(df[c].dropna().to_numpy(float), whis, method)[2] for c in df.columns]
    assert drawn == ours
    assert ours == AUDIT["p6"]["S4"]["points_beyond_whiskers_310"]


# ---------------------------------------------------------------------------
# VALUES.json as panel_data.py writes it
# ---------------------------------------------------------------------------

def test_normalize_panel_data_envelope():
    raw = {"panels": {
        "Fig3C": {"observed_mean_fold_auc": 0.9, "p": 0.01, "n_permutations": 99, "n_at_or_above_observed": 0},
        "Fig4A": {"annotation": {"RR": 1.2, "lo": 1.0, "hi": 1.5, "p": 0.04, "label": "x"}},
        "Fig4B": {"annotation": None},
        "S3": {"pooled_auc": {"a": 0.8}}}}
    v = pp.normalize_values(raw)
    assert v["Fig3C"]["observed_auc"] == 0.9 and v["Fig3C"]["p_value"] == 0.01
    assert (v["Fig4A"]["rr"], v["Fig4A"]["ci_low"], v["Fig4A"]["ci_high"], v["Fig4A"]["p"]) == (1.2, 1.0, 1.5, 0.04)
    assert "rr" not in v["Fig4B"]
    assert v["FigS3"]["pooled_auc"] == {"a": 0.8}
    assert pp.normalize_values({"Fig3A": {"pooled_auc": 0.5}}) == {"Fig3A": {"pooled_auc": 0.5}}


def test_fig4_without_rate_ratio(synthetic):
    folder, values, _ = synthetic
    bare = {k: v for k, v in values.items() if k != "Fig4A"}
    with pytest.warns(UserWarning, match="without the annotation"):
        fig, out = pp.build_panel("Fig4A", folder, bare, LAYOUT)
    check_fig4a(out.axes, folder, bare)
    plt.close(fig)


@needs_real
def test_real_labels_match_producer_labels():
    """When VALUES.json comes from panel_data.py, its own label strings are drawn."""
    src = REAL_VALUES.get("_source")
    if not src:
        pytest.skip("VALUES.json is not in the panel_data.py layout")
    P = src["panels"]
    expect = {
        "Fig3A": [P["Fig3A"]["label"]],
        "Fig3B": [P["Fig3B"]["label_mean"], P["Fig3B"]["label_pooled"]],
        "Fig3C": [P["Fig3C"]["label_observed"], P["Fig3C"]["label_p"]],
        "FigS3": list(P["S3"]["label"].values()),
    }
    for k in ("Fig4A", "Fig4B"):
        if (P.get(k) or {}).get("annotation"):
            expect[k] = [P[k]["annotation"]["label"]]
    for panel, labels in expect.items():
        fig, out = pp.build_panel(panel, REAL_DIR, REAL_VALUES, LAYOUT)
        drawn = set()
        for ax in out.axes:
            for t in ax.texts:
                drawn.update(_label_lines(t.get_text()))
        plt.close(fig)
        for lab in labels:
            assert lab in drawn, (panel, lab)


def test_marker_rule_catches_a_stray_circle():
    """Rule 1 check fires when a non-cell-type panel draws a circle or a square."""
    for m in ("o", "s"):
        fig, ax = plt.subplots()
        ax.scatter([0, 1], [0, 1], marker=m, color="#4D4D4D")
        with pytest.raises(AssertionError):
            check_encoding("FigS3", [ax])
        plt.close(fig)
    fig, ax = plt.subplots()
    ax.scatter([0, 1], [0, 1], marker="D", color="#4D4D4D")
    check_encoding("FigS3", [ax])
    plt.close(fig)
