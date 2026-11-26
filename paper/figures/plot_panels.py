"""Matplotlib panels for the OsteoVision figures, drawn from per-panel CSVs.

This module draws every data panel of manuscript Figures 2 to 5 and
Supplementary Figures S2 and S3 from two inputs only:

1. the per-panel CSV files written by ``paper/figures/panel_data.py``, in
   the published panel-data schema (one file per panel, file
   name ``<stem>.csv`` or ``<stem>_<n>.csv``, e.g. ``Fig2A_DetectionPRF_310.csv``);
2. ``VALUES.json``, the annotation numbers that a panel prints but cannot
   recompute from its own CSV (pooled AUC, mean and SD of fold AUCs, the
   permutation p value, the Figure 4 rate ratios, ...). The expected keys
   are in :data:`VALUES_SCHEMA`.

No result number is written in this file. Bar heights, curves, counts,
labels, n and every annotation come from those inputs; wording, sizes and
axis ranges that are design choices come from ``panel_layouts.yaml``.
Category, series, donor and slide names are read from the CSV headers and
rows, so a user whose groups differ gets their own names on the axes.

The panels are the published figure panels (layout, chart type, axis
titles, ordering, legend, marker and line semantics). Colours, markers, dashes and hatches follow
``paper/figures/figure_specs.md`` through ``_common`` and ``_marker_system``.

Every panel is drawn at its final print size (Pattern B of
``figure_specs.md``, no ``bbox_inches='tight'``), so 9 pt text stays 9 pt
when ``compose_figures.py`` places the panels side by side.

Command line::

    python paper/figures/plot_panels.py --data DIR --values VALUES.json --out OUT
    python paper/figures/plot_panels.py --data DIR --values VALUES.json --out OUT --panels Fig3C,FigS2

Each panel is written as ``OUT/<stem>.pdf`` (vector, TrueType fonts
embedded) and ``OUT/<stem>.png``.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, MultipleLocator, NullLocator  # noqa: E402
from matplotlib.transforms import Bbox, offset_copy  # noqa: E402

HERE = Path(__file__).resolve().parent
DEFAULT_LAYOUT = HERE / "panel_layouts.yaml"


def _import_helpers():
    """Import the shared style modules that sit beside this file.

    In the repository ``_common.py`` and ``_marker_system.py`` are siblings
    of this file. When this file is run from a separate overlay tree, the
    siblings are found through any ``sys.path`` entry that holds
    ``paper/figures/_common.py``.
    """
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    try:
        import _common  # noqa: F401
    except ImportError:
        for entry in list(sys.path):
            cand = Path(entry or ".") / "paper/figures"
            if (cand / "_common.py").exists():
                sys.path.append(str(cand))
                break
    import _common as common
    import _marker_system as markers
    return common, markers


_common, _markers = _import_helpers()

MM = 1.0 / 25.4

# ---------------------------------------------------------------------------
# VALUES.json
# ---------------------------------------------------------------------------

#: Keys this module reads from VALUES.json, by panel. Each entry is
#: ``key: (required, description)``. A required key that is missing raises
#: KeyError naming it; an optional key is cross-checked when present.
VALUES_SCHEMA = {
    "Fig3A": {"pooled_auc": (True, "pooled LOO-CV ROC AUC, nine-feature model, unrounded")},
    "Fig3B": {
        "mean_fold_auc": (True, "mean of the per-fold LOO-CV AUCs, unrounded"),
        "sd_fold_auc": (True, "SD of the per-fold AUCs (as printed on the panel; ddof as computed upstream)"),
        "pooled_auc": (True, "pooled LOO-CV ROC AUC, unrounded (same as Fig3A.pooled_auc)"),
        "n_folds": (True, "number of folds (donors) averaged in the per-fold mean curve"),
    },
    "Fig3C": {
        "observed_auc": (True, "observed statistic marked by the dashed line (mean per-fold AUC)"),
        "p_value": (True, "permutation p value, (k + 1) / (n + 1)"),
        "n_permutations": (False, "number of permutations; checked against the bin counts"),
        "n_at_or_above": (False, "permutations at or above the observed value"),
    },
    # Figure 4 annotation keys are optional: panel_data.py omits the rate
    # ratio when the donor table has no age column, and the panel is then
    # drawn without its annotation (with a warning).
    "Fig4A": {
        "rr": (False, "rate ratio, female vs male, osteoblast density (GEE)"),
        "ci_low": (False, "lower 95% CI bound"),
        "ci_high": (False, "upper 95% CI bound"),
        "p": (False, "Wald p value; '*' if below style.alpha, else 'n.s.'"),
    },
    "Fig4B": {
        "rr": (False, "rate ratio, female vs male, osteocyte density (GEE)"),
        "ci_low": (False, "lower 95% CI bound"),
        "ci_high": (False, "upper 95% CI bound"),
        "p": (False, "Wald p value"),
    },
    "FigS3": {"pooled_auc": (True, "object {series name: pooled AUC}, keys equal the CSV curve headers")},
}


#: panel_data.py names the supplementary panels without the "Fig" prefix.
PANEL_ALIASES = {"S3": "FigS3", "S2": "FigS2"}


def normalize_values(raw: dict) -> dict:
    """Bring a VALUES.json into the per-panel form :data:`VALUES_SCHEMA` describes.

    Two layouts are accepted. The file ``panel_data.py`` writes keeps each
    panel's numbers under ``raw["panels"][<panel>]`` (supplementary panels
    as ``S3``, ``S2``), names the Figure 3C keys
    ``observed_mean_fold_auc``, ``p`` and ``n_at_or_above_observed``, and
    nests the Figure 4 rate ratio as ``annotation: {RR, lo, hi, p}``. A flat
    file keyed by panel id in this module's own names is passed through.
    The original is kept under ``"_source"`` so a caller can compare the
    producer's own label strings with the drawn ones.
    """
    if "panels" not in raw:
        return raw
    out = {PANEL_ALIASES.get(k, k): dict(v or {}) for k, v in raw["panels"].items()}
    c = out.get("Fig3C")
    if c is not None:
        for mine, theirs in (("observed_auc", "observed_mean_fold_auc"), ("p_value", "p"),
                             ("n_at_or_above", "n_at_or_above_observed")):
            if mine not in c and theirs in c:
                c[mine] = c[theirs]
    for k in ("Fig4A", "Fig4B"):
        b = out.get(k)
        ann = (b or {}).get("annotation")
        if isinstance(ann, dict):
            b.setdefault("rr", ann["RR"])
            b.setdefault("ci_low", ann["lo"])
            b.setdefault("ci_high", ann["hi"])
            b.setdefault("p", ann["p"])
    out["_source"] = raw
    return out


def load_values(path) -> dict:
    """Read VALUES.json (UTF-8) and normalize it (see :func:`normalize_values`)."""
    with open(path, encoding="utf-8") as f:
        return normalize_values(json.load(f))


def _values_for(values: dict, panel: str) -> dict:
    """Return the VALUES block for ``panel``, checking the required keys."""
    block = values.get(panel, {})
    for key, (required, _desc) in VALUES_SCHEMA.get(panel, {}).items():
        if required and key not in block:
            raise KeyError(f"VALUES.json: missing required key {panel}.{key} ({_desc})")
    return block


# ---------------------------------------------------------------------------
# Layout and input discovery
# ---------------------------------------------------------------------------

def load_layout(path=None) -> dict:
    """Read panel_layouts.yaml."""
    with open(path or DEFAULT_LAYOUT, encoding="utf-8") as f:
        return yaml.safe_load(f)


def find_panel_csv(folder, stem, required=True):
    """Locate ``<stem>.csv`` or ``<stem>_<digits>.csv`` in ``folder``.

    A suffix of digits (the slide count, e.g. ``_310``) is accepted so the
    function reads both the published panel files and the pipeline's own output.
    Other suffixes (``_raw``) belong to other files and are not matched.
    """
    folder = Path(folder)
    pat = re.compile(rf"^{re.escape(stem)}(?:_\d+)?\.csv$")
    hits = sorted(p for p in folder.glob(f"{stem}*.csv") if pat.match(p.name))
    if len(hits) > 1:
        raise FileExistsError(f"more than one CSV for {stem} in {folder}: {[h.name for h in hits]}")
    if not hits:
        if required:
            raise FileNotFoundError(f"no CSV for {stem} in {folder}")
        return None
    return hits[0]


def read_csv(path) -> pd.DataFrame:
    """Read a panel CSV as UTF-8 (the exports carry no byte-order mark)."""
    return pd.read_csv(path, encoding="utf-8")


# ---------------------------------------------------------------------------
# Geometry: frames in millimetres, and a fit that keeps text inside them
# ---------------------------------------------------------------------------

@dataclass
class Frame:
    """A panel's slot on a figure, in millimetres from the figure's lower left."""

    fig: matplotlib.figure.Figure
    x0_mm: float
    y0_mm: float
    w_mm: float
    h_mm: float

    @property
    def fig_w_mm(self):
        return self.fig.get_figwidth() * 25.4

    @property
    def fig_h_mm(self):
        return self.fig.get_figheight() * 25.4

    def rect(self, l, b, w, h):
        """Frame-relative fractions -> figure fractions."""
        return [(self.x0_mm + l * self.w_mm) / self.fig_w_mm,
                (self.y0_mm + b * self.h_mm) / self.fig_h_mm,
                w * self.w_mm / self.fig_w_mm,
                h * self.h_mm / self.fig_h_mm]

    def add_axes(self, l=0.2, b=0.2, w=0.75, h=0.75, **kw):
        return self.fig.add_axes(self.rect(l, b, w, h), **kw)

    def bbox_fig(self):
        return Bbox.from_extents(self.x0_mm / self.fig_w_mm, self.y0_mm / self.fig_h_mm,
                                 (self.x0_mm + self.w_mm) / self.fig_w_mm,
                                 (self.y0_mm + self.h_mm) / self.fig_h_mm)


def drawn_extent(ax, renderer):
    """Everything an axes draws, in display units.

    Axes.get_tightbbox can report less than the full width of an axis
    title wider than the axes, so the axis titles, the tick labels, the
    texts and the legend are added explicitly.
    """
    boxes = [ax.get_tightbbox(renderer)]
    for lab in (ax.xaxis.label, ax.yaxis.label):
        if lab.get_visible() and lab.get_text():
            boxes.append(lab.get_window_extent(renderer))
    for t in ax.texts:
        if t.get_visible() and t.get_text():
            boxes.append(t.get_window_extent(renderer))
    if ax.get_legend() is not None:
        boxes.append(ax.get_legend().get_window_extent(renderer))
    return Bbox.union(boxes)


def fit_axes_to_frame(frame: Frame, axes, pad_mm=0.8, iterations=4):
    """Move and resize ``axes`` together so everything they draw fits ``frame``.

    The union of the axes positions is mapped affinely onto the largest box
    for which the union of their tight bounding boxes (tick labels, axis
    titles, legends, unclipped text) sits inside the frame with ``pad_mm``
    to spare. Text sizes are physical, so the fit converges in a few passes.
    """
    fig = frame.fig
    fb = frame.bbox_fig()
    px = pad_mm / frame.fig_w_mm
    py = pad_mm / frame.fig_h_mm
    for _ in range(iterations):
        renderer = fig.canvas.get_renderer()
        pos = Bbox.union([ax.get_position() for ax in axes])
        tight = Bbox.union([drawn_extent(ax, renderer) for ax in axes if ax.get_visible()])
        tight = tight.transformed(fig.transFigure.inverted())
        new = Bbox.from_extents(fb.x0 + px + (pos.x0 - tight.x0),
                                fb.y0 + py + (pos.y0 - tight.y0),
                                fb.x1 - px - (tight.x1 - pos.x1),
                                fb.y1 - py - (tight.y1 - pos.y1))
        if new.width <= 0 or new.height <= 0:
            raise ValueError("panel text does not fit its frame; enlarge size_mm in panel_layouts.yaml")
        if np.allclose(new.extents, pos.extents, atol=1e-5):
            break
        sx, sy = new.width / pos.width, new.height / pos.height
        for ax in axes:
            p = ax.get_position()
            ax.set_position([new.x0 + (p.x0 - pos.x0) * sx, new.y0 + (p.y0 - pos.y0) * sy,
                             p.width * sx, p.height * sy])


def place_axes_box(frame: Frame, axes, box_mm, pad_mm=-0.15):
    """Map the union of ``axes`` positions onto a fixed box given in mm.

    Panels of one figure share a box so their axes line up. Returns True if
    everything the axes draw then fits the frame (a negative ``pad_mm`` allows
    that much overhang, below the 0.5 pt the figure tests accept), and
    False otherwise (for example longer labels than the paper's data, or a
    font wider than Arial), in which case the caller fits the axes to the
    frame instead, so nothing is ever clipped.
    """
    l, b, w, h = (float(v) for v in box_mm)
    fig = frame.fig
    new = Bbox.from_extents((frame.x0_mm + l) / frame.fig_w_mm, (frame.y0_mm + b) / frame.fig_h_mm,
                            (frame.x0_mm + l + w) / frame.fig_w_mm, (frame.y0_mm + b + h) / frame.fig_h_mm)
    pos = Bbox.union([ax.get_position() for ax in axes])
    sx, sy = new.width / pos.width, new.height / pos.height
    for ax in axes:
        p = ax.get_position()
        ax.set_position([new.x0 + (p.x0 - pos.x0) * sx, new.y0 + (p.y0 - pos.y0) * sy,
                         p.width * sx, p.height * sy])
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    tight = Bbox.union([drawn_extent(ax, renderer) for ax in axes if ax.get_visible()])
    tight = tight.transformed(fig.transFigure.inverted())
    fb = frame.bbox_fig()
    px, py = pad_mm / frame.fig_w_mm, pad_mm / frame.fig_h_mm
    return (tight.x0 >= fb.x0 + px - 1e-9 and tight.y0 >= fb.y0 + py - 1e-9
            and tight.x1 <= fb.x1 - px + 1e-9 and tight.y1 <= fb.y1 - py + 1e-9)


def axes_size_mm(ax):
    """Width and height of an axes' data area in millimetres."""
    fig = ax.figure
    p = ax.get_position()
    return p.width * fig.get_figwidth() * 25.4, p.height * fig.get_figheight() * 25.4


# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------

def apply_style(layout):
    """Set the rc parameters shared by every panel (Arial, 9 pt, Type 42)."""
    _markers.apply_rc_params()
    st = layout["style"]
    pt = st["font_pt"]
    plt.rcParams.update({
        "font.size": pt, "axes.labelsize": pt, "axes.titlesize": pt,
        "xtick.labelsize": pt, "ytick.labelsize": pt, "legend.fontsize": pt,
        "axes.labelweight": "bold", "axes.linewidth": st["axes_linewidth"],
        "xtick.major.width": st["axes_linewidth"], "ytick.major.width": st["axes_linewidth"],
        "xtick.major.size": 3.5, "ytick.major.size": 3.5,
        "xtick.direction": "out", "ytick.direction": "out",
        "axes.unicode_minus": True, "hatch.linewidth": 0.6,
        "legend.frameon": False, "legend.handlelength": 1.8,
        "pdf.compression": 6,
    })


def _style_axes(ax, top=True, right=True):
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(True)
    ax.spines["top"].set_visible(top)
    ax.spines["right"].set_visible(right)
    ax.tick_params(which="both", top=False, right=False)


def _nice_step(x):
    """Smallest 1, 2, 2.5 or 5 times a power of ten that is >= x."""
    if x <= 0:
        return 1.0
    e = 10 ** math.floor(math.log10(x))
    for m in (1, 2, 2.5, 5, 10):
        if m * e >= x - 1e-12:
            return m * e
    return 10 * e


def _nice_ceil(x, step):
    return math.ceil(x / step - 1e-9) * step


def _cell_color(name, default):
    """Cell-type colour from a header such as 'Osteoblast (+)' or 'Osteocytes'."""
    n = str(name).lower()
    if "osteoblast" in n:
        return _common.CELL_STYLE["OB"]["color"]
    if "osteocyte" in n:
        return _common.CELL_STYLE["OC"]["color"]
    return default


def _contrast(color):
    return _common.CELL_CONTRAST.get(color, "#000000")


#: Marker for a series that is not one of the two cell types. Square and
#: circle are reserved for cell type (figure_specs "Cell-type markers"),
#: so an unrecognised group is drawn as a neutral grey diamond.
NEUTRAL_MARKER = "D"

#: A diamond of marker area ``s`` covers 4/pi times the area of a circle of
#: the same ``s`` (it is a unit square turned 45 degrees). Neutral diamonds
#: are scaled by this factor so they read at the size the circles did.
DIAMOND_AREA = math.pi / 4


def cell_type_key(name):
    """'OB', 'OC' or None, from a header or label naming the cell type."""
    n = str(name).lower()
    if "osteoblast" in n:
        return "OB"
    if "osteocyte" in n:
        return "OC"
    return None


def cell_encoding(name, neutral):
    """(colour, marker, contrast stroke) for a cell-type name; neutral if unrecognised.

    The one encoding used across the figure set: osteoblast = navy square,
    osteocyte = yellow circle, each with its measured contrast stroke
    (white on navy, black on yellow). Shape is always redundant with colour.
    """
    key = cell_type_key(name)
    if key is None:
        return neutral, NEUTRAL_MARKER, "#000000"
    st = _common.CELL_STYLE[key]
    return st["color"], st["marker"], _common.CELL_CONTRAST[st["color"]]


def scatter_cell(ax, x, y, name, filled, neutral, s, zorder=5):
    """Scatter in the cell-type encoding; filled = expert, open = model.

    Open markers are double-stroked (the contrast colour beneath, wider, and
    the cell-type colour on top) with a white centre so that error bars do
    not show through. The top stroke has no fill, so the contrast stroke
    shows on both sides of it: a thin ring outside and one inside, which
    separates a yellow ring from the white centre. Returns the top
    collection.
    """
    color, marker, edge = cell_encoding(name, neutral)
    if filled:
        return ax.scatter(x, y, s=s, marker=marker, facecolors=color, edgecolors=edge,
                          linewidths=_markers.LW_FILLED_EDGE, zorder=zorder)
    ax.scatter(x, y, s=s, marker=marker, facecolors="white", edgecolors=edge,
               linewidths=_markers.LW_OPEN_CONTRAST + 1.0, zorder=zorder)
    return ax.scatter(x, y, s=s, marker=marker, facecolors="none", edgecolors=color,
                      linewidths=_markers.LW_OPEN_COLOR + 1.0, zorder=zorder + 0.1)


def format_p(p, n_perm=None):
    """'p = 0.005' to three decimals, or 'p < 0.001' below that."""
    if p < 0.001:
        return "p < 0.001"
    return f"p = {p:.3f}"


def _is_reference(name):
    return bool(re.search(r"chance|reference|random", str(name), re.I))


def _xy(df, col):
    """Rows in which ``col`` has a value, in file order (stacked XY layout)."""
    sub = df[[df.columns[0], col]].dropna()
    return sub.iloc[:, 0].to_numpy(float), sub[col].to_numpy(float)


def _text_lines(templates, **fields):
    if isinstance(templates, str):
        templates = [templates]
    return [t.format(**fields) for t in templates]


@dataclass
class PanelOut:
    """What a draw function hands back to the driver."""

    axes: list
    post_fit: list = field(default_factory=list)   # callables run after the fit
    info: dict = field(default_factory=dict)       # facts for the render report


# ---------------------------------------------------------------------------
# Figure 2
# ---------------------------------------------------------------------------

def draw_fig2a(frame, inputs, values, cfg, style):
    """Grouped bars: metrics (rows) by series (columns), hatch per series."""
    df = read_csv(inputs["csv"])
    cats = df.iloc[:, 0].astype(str).tolist()
    series = list(df.columns[1:])
    ax = frame.add_axes()
    n = len(series)
    slot = 0.76 / n
    for j, s in enumerate(series):
        x = np.arange(len(cats)) + (j - (n - 1) / 2) * slot
        hatch = _common.HATCHES[j % len(_common.HATCHES)]
        face = style["bar_fill"] if j == 0 else "white"
        edge = style["bar_edge"] if j == 0 else style["neutral_fill"]
        bars = ax.bar(x, df[s].to_numpy(float), width=slot * 0.72, color=face,
                      edgecolor=edge, hatch=hatch, linewidth=0.8 if j else 0.5, label=str(s))
        for b, c in zip(bars, cats):
            b.set_gid(f"bar|{s}|{c}")
    ax.set_xticks(np.arange(len(cats)), cats)
    ax.set_xlim(-0.5, len(cats) - 0.5)
    vmax = float(np.nanmax(df[series].to_numpy(float)))
    top = 1.0 if vmax <= 1.0 else _nice_ceil(vmax, _nice_step(vmax / 5))
    ax.set_ylim(0, top)
    ax.yaxis.set_major_locator(MultipleLocator(top / 5))
    ax.set_ylabel(cfg["ylabel"])
    ax.legend(loc="upper left", borderaxespad=0.6)
    _style_axes(ax)
    return PanelOut([ax])


def histogram_counts(values, width):
    """Counts in bins of ``width`` centred on integer multiples of ``width``."""
    v = np.asarray(values, float)
    idx = np.floor(np.round(v / width + 0.5, 9)).astype(int)
    k0, k1 = idx.min(), idx.max()
    counts = np.bincount(idx - k0, minlength=k1 - k0 + 1)
    centers = np.arange(k0, k1 + 1) * width
    return centers, counts


def draw_fig2b(frame, inputs, values, cfg, style):
    """Histogram of one column of per-slide values; bins centred on the width."""
    df = read_csv(inputs["csv"])
    col = df.columns[0]
    w = float(cfg["bin_width"])
    centers, counts = histogram_counts(df[col].dropna(), w)
    ax = frame.add_axes()
    bars = ax.bar(centers, counts, width=w, color=style["bar_fill"],
                  edgecolor=style["bar_edge"], linewidth=0.5)
    for b, c in zip(bars, centers):
        b.set_gid(f"bin|{c:.6f}")
    ax.set_xticks(centers, [f"{c:.2f}" for c in centers], rotation=45, ha="right",
                  rotation_mode="anchor")
    ax.set_xlim(centers[0] - 0.75 * w, centers[-1] + 0.75 * w)
    step = _nice_step(counts.max() / 5)
    ax.set_ylim(0, _nice_ceil(counts.max(), step))
    ax.yaxis.set_major_locator(MultipleLocator(step))
    ax.set_xlabel(str(col))
    ax.set_ylabel(cfg["ylabel"])
    _style_axes(ax)
    return PanelOut([ax], info={"n": int(counts.sum()), "counts": counts.tolist()})


# ---------------------------------------------------------------------------
# Figure 3 and Supplementary S3: ROC panels
# ---------------------------------------------------------------------------

def _roc_axes(frame, cfg):
    ax = frame.add_axes()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.xaxis.set_major_locator(MultipleLocator(0.2))
    ax.yaxis.set_major_locator(MultipleLocator(0.2))
    ax.set_xlabel(cfg["xlabel"])
    ax.set_ylabel(cfg["ylabel"])
    _style_axes(ax)
    return ax


def _chance(ax, df, col):
    x, y = _xy(df, col)
    (ln,) = ax.plot(x, y, color=_common.REFERENCE_GREY, linestyle="--", linewidth=0.8,
                    label=str(col), zorder=1)
    ln.set_gid(f"reference|{col}")
    return ln


def _label_block(ax, lines, x=0.97, y=0.04, gid=None):
    t = ax.text(x, y, "\n".join(lines), transform=ax.transAxes, ha="right", va="bottom",
                linespacing=1.25)
    if gid:
        t.set_gid(gid)
    return t


def draw_fig3a(frame, inputs, values, cfg, style):
    """Pooled ROC curve(s), chance line, legend, pooled AUC label."""
    df = read_csv(inputs["csv"])
    v = _values_for(values, "Fig3A")
    ax = _roc_axes(frame, cfg)
    curves = [c for c in df.columns[1:] if not _is_reference(c)]
    # Legend names may differ from the CSV headers of record (the 3A curve
    # is the 3B pooled curve, so both legends say "Pooled").
    rename = {str(k): str(val) for k, val in (cfg.get("legend_names") or {}).items()}
    for i, c in enumerate(curves):
        x, y = _xy(df, c)
        (ln,) = ax.plot(x, y, color=style["neutral_line"], linewidth=2.0,
                        linestyle=_common.LINESTYLES[i % 4], label=rename.get(str(c), str(c)), zorder=3)
        ln.set_gid(f"curve|{c}")
    for c in df.columns[1:]:
        if _is_reference(c):
            _chance(ax, df, c)
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.13))
    _label_block(ax, _text_lines(cfg["label"], **v), gid="label")
    return PanelOut([ax])


FIG3B_MEAN, FIG3B_LO, FIG3B_HI = "Per-fold mean", "Per-fold mean - SD", "Per-fold mean + SD"


def draw_fig3b(frame, inputs, values, cfg, style):
    """Per-fold mean ROC with a ±1 SD band (light grey), pooled curve, chance, two labels.

    No single fold's curve is drawn: the CSV holds only the pointwise mean and
    the mean ± SD of the per-fold curves on a common false-positive-rate grid.
    """
    df = read_csv(inputs["csv"])
    v = _values_for(values, "Fig3B")
    ax = _roc_axes(frame, cfg)
    for c in (FIG3B_MEAN, FIG3B_LO, FIG3B_HI):
        if c not in df.columns:
            raise ValueError(f"Fig3B CSV lacks the column {c!r}")
    cols = list(df.columns[1:])
    pooled = [c for c in cols if re.search(r"^pooled", str(c), re.I)]
    refs = [c for c in cols if _is_reference(c)]
    x, m = _xy(df, FIG3B_MEAN)
    _, lo = _xy(df, FIG3B_LO)
    _, hi = _xy(df, FIG3B_HI)
    if not (len(x) == len(lo) == len(hi)):
        raise ValueError("Fig3B: the mean and SD columns have different lengths")
    band = ax.fill_between(x, lo, hi, color=style["fold_band"], linewidth=0, zorder=1.5)
    band.set_gid("band|mean_sd")
    (mln,) = ax.plot(x, m, color=style["fold_mean_line"], linewidth=1.2, zorder=2)
    mln.set_gid(f"curve|{FIG3B_MEAN}")
    for c in pooled:
        xp, yp = _xy(df, c)
        (ln,) = ax.plot(xp, yp, color=style["neutral_line"], linewidth=2.0, label=str(c), zorder=3)
        ln.set_gid(f"curve|{c}")
    for c in refs:
        _chance(ax, df, c)
    n_folds = int(v["n_folds"])
    mean_handle = (Patch(facecolor=style["fold_band"], edgecolor="none"),
                   Line2D([], [], color=style["fold_mean_line"], linewidth=1.2))
    hs, ls = ax.get_legend_handles_labels()
    leg = ax.legend(handles=[mean_handle] + hs, labels=[cfg["fold_legend"].format(n_folds=n_folds)] + ls,
                    loc="lower right", bbox_to_anchor=(1.0, 0.18))
    leg.set_gid("legend")
    _label_block(ax, _text_lines(cfg["labels"], **v), gid="label")
    return PanelOut([ax], info={"n_folds": n_folds})


def draw_figs3(frame, inputs, values, cfg, style):
    """Two or more pooled ROC curves, ordered by AUC, with one label each."""
    df = read_csv(inputs["csv"])
    v = _values_for(values, "FigS3")
    aucs = v["pooled_auc"]
    ax = _roc_axes(frame, cfg)
    curves = [c for c in df.columns[1:] if not _is_reference(c)]
    missing = [c for c in curves if c not in aucs]
    if missing:
        raise KeyError(f"VALUES.json FigS3.pooled_auc lacks {missing}")
    curves.sort(key=lambda c: -float(aucs[c]))
    colors = [style["neutral_line"], style["secondary_line"], style["neutral_fill"], style["fold_line"]]
    for i, c in enumerate(curves):
        x, y = _xy(df, c)
        (ln,) = ax.plot(x, y, color=colors[i % 4], linewidth=2.0,
                        linestyle=_common.LINESTYLES[i % 4], label=str(c), zorder=3 - 0.1 * i)
        ln.set_gid(f"curve|{c}")
    for c in df.columns[1:]:
        if _is_reference(c):
            _chance(ax, df, c)
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.18))
    lines = [cfg["label"].format(series=c, auc=float(aucs[c])) for c in curves]
    _label_block(ax, lines, gid="label")
    return PanelOut([ax])


# ---------------------------------------------------------------------------
# Figure 3C: permutation null on a segmented x axis
# ---------------------------------------------------------------------------

def draw_fig3c(frame, inputs, values, cfg, style):
    """Permutation null histogram (left segment) and observed line (right).

    Bars are drawn from the bin table with width equal to the bin width and
    no gaps (v6 item 5). If the raw permuted values are supplied they are
    re-binned and must reproduce the table, otherwise the panel refuses.
    """
    bins = read_csv(inputs["csv"])
    v = _values_for(values, "Fig3C")
    cols = {c.lower(): c for c in bins.columns}
    start = bins[cols.get("bin start", bins.columns[0])].to_numpy(float)
    end = bins[cols.get("bin end", bins.columns[1])].to_numpy(float)
    counts = bins[cols.get("count", bins.columns[-1])].to_numpy(int)
    width = float(np.median(end - start))
    n_perm = int(counts.sum())
    if "n_permutations" in v and int(v["n_permutations"]) != n_perm:
        raise ValueError(f"VALUES Fig3C.n_permutations = {v['n_permutations']} but the bins sum to {n_perm}")
    if inputs.get("raw") is not None:
        raw = read_csv(inputs["raw"]).iloc[:, 0].dropna().to_numpy(float)
        edges = np.append(start, end[-1])
        recount, _ = np.histogram(raw, edges)
        if len(raw) != n_perm or not np.array_equal(recount, counts):
            raise ValueError(f"raw permutation values re-bin to {recount.tolist()}, table says {counts.tolist()}")
    observed = float(v["observed_auc"])

    lo_l, hi_l = start[0] - width / 2, end[-1] + width / 2
    r0, r1 = (float(a) for a in cfg["right_segment"])
    if not (r0 < observed < r1):
        r0, r1 = observed - 0.03, observed + 0.03
    # Data area: frame fractions before the fit.
    L, B, W, H = 0.2, 0.2, 0.75, 0.7
    fl, fg = float(cfg["left_fraction"]), float(cfg["gap_fraction"])
    host = frame.add_axes(L, B, W, H)
    host.set_xticks([])
    host.set_yticks([])
    for s in host.spines.values():
        s.set_visible(False)
    host.patch.set_visible(False)
    host.set_xlabel(cfg["xlabel"], labelpad=18)
    ax_l = frame.add_axes(L, B, W * fl, H)
    ax_r = frame.add_axes(L + W * (fl + fg), B, W * (1 - fl - fg), H, sharey=ax_l)
    bars = ax_l.bar(start, counts, width=end - start, align="edge", color=style["bar_fill"],
                    edgecolor=style["bar_edge"], linewidth=0.5)
    for b, s0 in zip(bars, start):
        b.set_gid(f"bin|{s0:.6f}")
    # Count above each bar, so the single-permutation bins at the tails read
    # as data rather than as a stray line on the axis.
    if cfg.get("count_labels"):
        for s0, e0, c in zip(start, end, counts):
            t = ax_l.text((s0 + e0) / 2, c, f"{c:d}", ha="center", va="bottom",
                          transform=offset_copy(ax_l.transData, fig=frame.fig, y=1, units="points"))
            t.set_gid(f"count|{s0:.6f}")
    ax_l.set_xlim(lo_l, hi_l)
    ticks_l = [start[0], (start[0] + end[-1]) / 2, end[-1]]
    ax_l.xaxis.set_major_locator(FixedLocator(ticks_l))
    ax_l.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.3f}"))
    step = float(cfg["y_step"])
    if cfg.get("y_headroom"):
        # Top of the y axis: the tallest bin plus room for its count label,
        # rounded up to y_round rather than to a whole tick step.
        ax_l.set_ylim(0, _nice_ceil(counts.max() * float(cfg["y_headroom"]), float(cfg["y_round"])))
    else:
        ax_l.set_ylim(0, _nice_ceil(counts.max(), step))
    ax_l.yaxis.set_major_locator(MultipleLocator(step))
    ax_l.set_ylabel(cfg["ylabel"])
    ax_r.set_xlim(r0, r1)
    rt = [t for t in cfg["right_ticks"] if r0 <= t <= r1] or [round(observed, 2)]
    ax_r.xaxis.set_major_locator(FixedLocator(rt))
    ax_r.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.2f}"))
    ax_r.tick_params(axis="y", left=False, labelleft=False)
    for ax in (ax_l, ax_r):
        ax.tick_params(which="both", top=False, right=False)
        ax.spines["top"].set_visible(False)
    ax_l.spines["right"].set_visible(False)
    ax_r.spines["left"].set_visible(False)
    (obs,) = ax_r.plot([observed, observed], [0, 1], transform=ax_r.get_xaxis_transform(),
                       color=style["neutral_line"], linestyle=(0, (4, 2)), linewidth=1.2, zorder=3)
    obs.set_gid("observed")

    # The null label sits just above the left segment (no top spine there),
    # clear of every bar whatever the bar heights.
    null_txt = ax_l.text(0.0, 1.0, cfg["null_label"].format(n_permutations=n_perm),
                         transform=offset_copy(ax_l.transAxes, fig=frame.fig, y=3, units="points"),
                         ha="left", va="bottom")
    null_txt.set_gid("null_label")
    fields = dict(v, p_label=format_p(float(v["p_value"]), n_perm))
    obs_txt = ax_r.text(observed, float(cfg["observed_label_top"]),
                        "\n".join(_text_lines(cfg["observed_label"], **fields)),
                        transform=ax_r.get_xaxis_transform(), ha="left", va="top",
                        linespacing=1.25, zorder=6,
                        bbox=dict(facecolor="white", edgecolor="none", pad=1.0))
    obs_txt.set_gid("observed_label")

    def _place_after_fit():
        # Split the data width between the segments so the observed label
        # fits to the right of the line inside the right segment (widening
        # the right segment if the configured share is too narrow), then
        # place the label 1 mm right of the line and draw the break marks.
        fig = frame.fig
        r = fig.canvas.get_renderer()
        hp = host.get_position()
        W = hp.width * frame.fig_w_mm
        gap = W * fg
        frac_after = (r1 - observed) / (r1 - r0)
        text_mm = obs_txt.get_window_extent(r).width / fig.dpi * 25.4 + 2 * 1.0 / 72 * 25.4
        need = (text_mm + 1.0 + 1.0) / frac_after
        right = max(W * (1 - fl - fg), need)
        left = W - gap - right
        if left < 0.3 * W:
            warnings.warn("Fig3C: the observed label leaves less than 30% of the width for the null")
        fx = 1.0 / frame.fig_w_mm
        ax_l.set_position([hp.x0, hp.y0, left * fx, hp.height])
        ax_r.set_position([hp.x0 + (left + gap) * fx, hp.y0, right * fx, hp.height])
        obs_txt.set_x(observed + 1.0 * (r1 - r0) / right)
        pl, pr = ax_l.get_position(), ax_r.get_position()
        d = 0.7 / frame.fig_w_mm
        e = 1.3 / frame.fig_h_mm
        for x in (pl.x1, pr.x0):
            fig.add_artist(Line2D([x - d, x + d], [pl.y0 - e, pl.y0 + e], transform=fig.transFigure,
                                  color="black", linewidth=plt.rcParams["axes.linewidth"],
                                  clip_on=False, gid="break"))

    return PanelOut([host, ax_l, ax_r], post_fit=[_place_after_fit],
                    info={"n_permutations": n_perm, "counts": counts.tolist()})


# ---------------------------------------------------------------------------
# Figure 3D: signed coefficients
# ---------------------------------------------------------------------------

def draw_fig3d(frame, inputs, values, cfg, style):
    """Horizontal bars of signed coefficients, one colour per class column."""
    df = read_csv(inputs["csv"])
    feats = df.iloc[:, 0].astype(str).tolist()
    classes = list(df.columns[1:])
    fallback = [style["neutral_fill"], _common.OKABE_ITO["orange"]]
    colors = {c: _cell_color(c, fallback[i % 2]) for i, c in enumerate(classes)}
    ax = frame.add_axes()
    n = len(feats)
    lo, hi = 0.0, 0.0
    for i, feat in enumerate(feats):
        y = n - 1 - i
        for c in classes:
            val = df.iloc[i][c]
            if pd.isna(val):
                continue
            val = float(val)
            lo, hi = min(lo, val), max(hi, val)
            (b,) = ax.barh([y], [val], height=float(cfg.get("bar_height", 0.45)), color=colors[c],
                           edgecolor=_contrast(colors[c]), linewidth=0.5, zorder=3)
            b.set_gid(f"bar|{feat}|{c}")
            if cfg.get("value_labels"):
                # Coefficient at the bar end, so a bar too short to see still
                # carries its value.
                # Long bars carry the value inside their end, in the contrast
                # colour, so it stays clear of the axis; short bars carry it
                # outside.
                txt = f"{val:.{int(cfg.get('value_decimals', 2))}f}".replace("-", "\u2212")
                inside = abs(val) >= float(cfg.get("value_inside_min", float("inf")))
                out_dir = 1 if val >= 0 else -1
                d = -out_dir if inside else out_dir
                tr = offset_copy(ax.transData, fig=frame.fig, x=2 * d, units="points")
                t = ax.text(val, y, txt, ha="left" if d > 0 else "right", va="center",
                            color=_contrast(colors[c]) if inside else "black",
                            transform=tr, zorder=5)
                t.set_gid(f"value|{feat}|{c}")
    ax.axvline(0, color="black", linewidth=0.8, zorder=4)
    ax.set_yticks(np.arange(n), feats[::-1])
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xlim(math.floor(lo), math.ceil(hi))
    ax.xaxis.set_major_locator(MultipleLocator(1))
    ax.set_xlabel(cfg["xlabel"])
    handles = [Patch(facecolor=colors[c], edgecolor=_contrast(colors[c]), linewidth=0.5, label=str(c))
               for c in classes]
    if cfg.get("legend_above"):
        leg = ax.legend(handles=handles, loc="lower center", ncol=int(cfg.get("legend_above_ncol", len(handles))), frameon=False,
                        bbox_to_anchor=(float(cfg.get("legend_above_x", 0.5)), 1.0), borderaxespad=0.3,
                        handlelength=1.2, handletextpad=0.5, columnspacing=1.2)
    elif cfg.get("legend_inside"):
        leg = ax.legend(handles=handles, loc=cfg["legend_inside"], ncol=1, borderaxespad=0.6)
    else:
        leg = ax.legend(handles=handles, loc="upper center", ncol=1,
                        bbox_to_anchor=(0.5, 0.0),
                        bbox_transform=offset_copy(ax.transAxes, fig=frame.fig, y=-34, units="points"))
    leg.set_gid("legend")
    _style_axes(ax)
    return PanelOut([ax])


# ---------------------------------------------------------------------------
# Figure 4: donor densities by group
# ---------------------------------------------------------------------------

def swarm_offsets(values_mm, diameter_mm):
    """Deterministic beeswarm: horizontal offsets (mm) so markers do not overlap."""
    order = np.argsort(values_mm, kind="stable")
    placed = []
    out = np.zeros(len(values_mm))
    for i in order:
        y = values_mm[i]
        for k in range(0, 2 * len(values_mm) + 2):
            off = ((k + 1) // 2) * (1 if k % 2 else -1) * diameter_mm * 1.02 if k else 0.0
            if all((off - px) ** 2 + (y - py) ** 2 >= diameter_mm ** 2 * 0.999 for px, py in placed):
                break
        out[i] = off
        placed.append((off, y))
    return out


def find_gids(ax, prefixes):
    """Artists of ``ax`` whose gid starts with one of ``prefixes``."""
    return [a for a in ax.findobj(lambda o: (o.get_gid() or "").startswith(tuple(prefixes)))]


def _parse_group_header(header):
    parts = str(header).rsplit(" ", 1)
    return (parts[0], parts[1]) if len(parts) == 2 else (str(header), str(header))


def _draw_fig4(panel, frame, inputs, values, cfg, style):
    df = read_csv(inputs["csv"])
    v = _values_for(values, panel)
    ax = frame.add_axes()
    groups = []
    for col in df.columns:
        cell, grp = _parse_group_header(col)
        groups.append((col, cell, grp, df[col].dropna().to_numpy(float)))
    vmax = max(g[3].max() for g in groups)
    top_raw = vmax * float(cfg["headroom"])
    step = _nice_step(top_raw / 6)
    ax.set_ylim(0, _nice_ceil(top_raw, step))
    ax.yaxis.set_major_locator(MultipleLocator(step))
    ax.set_xlim(-0.65, len(groups) - 0.35)
    names = cfg.get("group_names", {})
    ax.set_xticks(np.arange(len(groups)), [names.get(g[2], g[2]) for g in groups])
    ax.set_ylabel(cfg["ylabel"])
    _style_axes(ax)
    for i, (col, _cell, _grp, vals) in enumerate(groups):
        med = float(np.median(vals))
        (ln,) = ax.plot([i - 0.32, i + 0.32], [med, med], color="black", linewidth=1.6, zorder=4)
        ln.set_gid(f"median|{col}")
    if all(k in v for k in ("rr", "ci_low", "ci_high", "p")):
        sig = cfg["sig_marks"]["significant" if float(v["p"]) < float(style["alpha"]) else "not_significant"]
        ann = ax.text(0.5, 0.95, cfg["annotation"].format(sig=sig, **v), transform=ax.transAxes,
                      ha="center", va="top")
        ann.set_gid("annotation")
    else:
        warnings.warn(f"{panel}: no rate ratio in VALUES.json; drawn without the annotation")
    marker_s = 42.0

    def _scatter_after_fit():
        w_mm, h_mm = axes_size_mm(ax)
        y0, y1 = ax.get_ylim()
        x0, x1 = ax.get_xlim()
        d_mm = math.sqrt(marker_s) * 25.4 / 72 + 0.15
        for i, (col, cell, grp, vals) in enumerate(groups):
            # Cell type sets colour and shape; the group (sex) is carried by
            # the column position and its axis label only. Every point is
            # filled: the densities come from expert annotations.
            offs = swarm_offsets((vals - y0) / (y1 - y0) * h_mm, d_mm) * (x1 - x0) / w_mm
            sc = scatter_cell(ax, i + offs, vals, cell, True, style["neutral_fill"], marker_s)
            sc.set_gid(f"points|{col}")
        _place_cell_label()

    def _place_cell_label():
        # In-panel cell-type name: the first candidate position (axes
        # fractions, from panel_layouts.yaml) whose box clears every point,
        # every median line and the annotation.
        cells = sorted({g[1] for g in groups})
        text = cfg.get("cell_labels", {}).get(cells[0], cells[0]) if len(cells) == 1 else " / ".join(cells)
        r = ax.figure.canvas.get_renderer()
        avoid = [a.get_window_extent(r) for a in find_gids(ax, ("median|", "annotation"))]
        rad = math.sqrt(marker_s) / 2 * ax.figure.dpi / 72 + 1.0
        for sc in find_gids(ax, ("points|",)):
            for x, y in ax.transData.transform(sc.get_offsets()):
                avoid.append(Bbox.from_extents(x - rad, y - rad, x + rad, y + rad))
        if cfg.get("cell_label_title"):
            t = ax.set_title(text, pad=3)
            t.set_gid("cell_label")
            return
        lab = None
        for x, y, ha, va in cfg["cell_label_positions"]:
            if lab is not None:
                lab.remove()
            lab = ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va)
            lab.set_gid("cell_label")
            box = lab.get_window_extent(r)
            if not any(box.overlaps(b) for b in avoid):
                return
        warnings.warn(f"{panel}: no clear position for the cell-type label; drawn at the last candidate")

    return PanelOut([ax], post_fit=[_scatter_after_fit])


def draw_fig4a(frame, inputs, values, cfg, style):
    """Donor points by group, median lines, GEE rate-ratio annotation."""
    return _draw_fig4("Fig4A", frame, inputs, values, cfg, style)


def draw_fig4b(frame, inputs, values, cfg, style):
    """As Fig4A for the second cell type."""
    return _draw_fig4("Fig4B", frame, inputs, values, cfg, style)


# ---------------------------------------------------------------------------
# Figure 5: forest plots
# ---------------------------------------------------------------------------

def _col(df, *names):
    low = {c.lower(): c for c in df.columns}
    for n in names:
        if n.lower() in low:
            return low[n.lower()]
    raise KeyError(f"none of {names} in {list(df.columns)}")


def draw_forest(frame, inputs, values, cfg, style):
    """Forest plot: RR with 95% CI per row on a log axis.

    Encoding (one set-wide rule): the cell type of a row sets its colour and
    shape (osteoblast navy square, osteocyte yellow circle); the Marker
    column sets fill (filled = expert ground truth, open = classifier).
    Rows are labelled by their Source; consecutive rows of one cell type
    get one group label, written vertically to the left beside a bracket.
    No legend: the row labels already name the source of each marker.
    """
    from matplotlib.transforms import blended_transform_factory

    df = read_csv(inputs["csv"])
    df = df.sort_values(_col(df, "Order (top to bottom)", "Order"), kind="stable").reset_index(drop=True)
    c_cell, c_src = _col(df, "Cell type"), _col(df, "Source")
    c_mark = _col(df, "Marker")
    c_rr, c_lo, c_hi = _col(df, "RR"), _col(df, "CI low"), _col(df, "CI high")
    ax = frame.add_axes()
    # Row positions, top to bottom, with extra space between cell-type runs.
    gap = float(cfg.get("group_gap", 0.6))
    cells = df[c_cell].astype(str).tolist()
    ys, groups, y = [], [], 0.0
    for i, cell in enumerate(cells):
        if i and cell != cells[i - 1]:
            y -= gap
        if i == 0 or cell != cells[i - 1]:
            groups.append((cell, []))
        groups[-1][1].append(y)
        ys.append(y)
        y -= 1.0
    ys = np.array(ys)
    x0, x1 = (float(a) for a in cfg["xlim"])
    lo_all, hi_all = float(df[c_lo].min()), float(df[c_hi].max())
    if lo_all < x0:
        x0 = lo_all / 1.1
    if hi_all > x1:
        x1 = hi_all * 1.1
    ax.set_xscale("log")
    ax.set_xlim(x0, x1)
    ax.xaxis.set_major_locator(FixedLocator([t for t in cfg["xticks"] if x0 <= t <= x1]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda t, _: f"{t:g}"))
    ax.xaxis.set_minor_locator(NullLocator())
    ref = ax.axvline(1.0, color=_common.REFERENCE_GREY, linestyle="--", linewidth=1.2, zorder=1)
    ref.set_gid("reference|1")
    s = 46.0
    for i, row in df.iterrows():
        yy = ys[i]
        (eb,) = ax.plot([row[c_lo], row[c_hi]], [yy, yy], color=style["neutral_fill"], linewidth=0.9, zorder=2)
        eb.set_gid(f"ci|{i}")
        for xc in (row[c_lo], row[c_hi]):
            ax.plot([xc, xc], [yy - 0.12, yy + 0.12], color=style["neutral_fill"], linewidth=0.9, zorder=2)
        filled = str(row[c_mark]).strip().lower() == "filled"
        pt = scatter_cell(ax, [row[c_rr]], [yy], row[c_cell], filled, style["neutral_fill"], s, zorder=4)
        pt.set_gid(f"rr|{i}|{'filled' if filled else 'open'}")
    ax.set_yticks(ys, [cfg.get("row_label", "{source}").format(source=str(v)) for v in df[c_src]])
    ax.set_ylim(ys.min() - 0.6, ys.max() + 0.6)
    ax.set_xlabel(cfg["xlabel"])
    _style_axes(ax)
    # Group labels: vertical, left of the tick labels, centred on their rows.
    r = frame.fig.canvas.get_renderer()
    fp = matplotlib.font_manager.FontProperties(size=plt.rcParams["ytick.labelsize"])
    widest = max(r.get_text_width_height_descent(t.get_text(), fp, ismath=False)[0]
                 for t in ax.get_yticklabels()) * 72 / frame.fig.dpi
    off = plt.rcParams["ytick.major.size"] + plt.rcParams["ytick.major.pad"] + widest + 3.0
    base = blended_transform_factory(ax.transAxes, ax.transData)
    for cell, rows_y in groups:
        tr = offset_copy(base, fig=frame.fig, x=-off, units="points")
        t = ax.text(0, float(np.mean(rows_y)), str(cell), transform=tr, rotation=90,
                    ha="right", va="center", clip_on=False)
        t.set_gid(f"group|{cell}")
        if len(rows_y) > 1:
            trb = offset_copy(base, fig=frame.fig, x=-(off - 1.0), units="points")
            (br,) = ax.plot([0, 0], [max(rows_y) + 0.3, min(rows_y) - 0.3], transform=trb,
                            color="black", linewidth=0.6, clip_on=False)
            br.set_gid(f"bracket|{cell}")
    return PanelOut([ax], info={"xlim": (x0, x1)})


# ---------------------------------------------------------------------------
# Supplementary S2
# ---------------------------------------------------------------------------

def _ylim_with_floor(cfg, vmin, vmax):
    lo, hi = (float(a) for a in cfg["ylim"])
    step = float(cfg["ylim_step"])
    if vmin < lo:
        lo = math.floor(vmin / step + 1e-9) * step
        warnings.warn(f"y axis lowered to {lo:g} so no point is clipped")
    if vmax > hi:
        hi = math.ceil(vmax / step - 1e-9) * step
    return lo, hi


def box_stats(vals, whis, method):
    """Tukey box statistics with an explicit quartile convention.

    ``method`` is a ``numpy.percentile`` method. The published panels
    compute percentiles with the (n + 1)p rule (``"weibull"``, Hyndman and Fan
    type 6); NumPy's default is ``"linear"`` (type 7). The two can place a
    point on different sides of a whisker.
    """
    vals = np.asarray(vals, float)
    q1, q3 = np.percentile(vals, [25, 75], method=method)
    lo, hi = q1 - whis * (q3 - q1), q3 + whis * (q3 - q1)
    inside = vals[(vals >= lo) & (vals <= hi)]
    return {"med": float(np.median(vals)), "q1": float(q1), "q3": float(q3),
            "whislo": float(inside.min()), "whishi": float(inside.max()),
            "fliers": vals[(vals < lo) | (vals > hi)]}


def draw_figs2(frame, inputs, values, cfg, style):
    """Tukey box plots per column (unequal lengths), points beyond whiskers drawn."""
    df = read_csv(inputs["csv"])
    cols = list(df.columns)
    data = [df[c].dropna().to_numpy(float) for c in cols]
    stats = [box_stats(d, float(cfg["whisker"]), cfg.get("quartile_method", "weibull")) for d in data]
    ax = frame.add_axes()
    bp = ax.bxp(stats, positions=np.arange(len(cols)), widths=0.55,
                    patch_artist=True, manage_ticks=False,
                    boxprops=dict(facecolor="white", edgecolor=style["neutral_fill"], linewidth=1.3),
                    medianprops=dict(color=style["neutral_fill"], linewidth=1.6),
                    whiskerprops=dict(color=style["neutral_fill"], linewidth=1.3),
                    capprops=dict(color=style["neutral_fill"], linewidth=1.3),
                    flierprops=dict(marker=NEUTRAL_MARKER, markersize=3.2 * math.sqrt(DIAMOND_AREA),
                                    markerfacecolor=style["flier"],
                                    markeredgecolor="none"))
    for key in ("boxes", "medians", "fliers", "whiskers", "caps"):
        for k, art in enumerate(bp[key]):
            art.set_gid(f"{key}|{k}")
    vmax = max(d.max() for d in data)
    step = _nice_step(vmax / 4)
    ax.set_ylim(0, _nice_ceil(vmax, step))
    ax.yaxis.set_major_locator(MultipleLocator(step))
    ax.set_xticks(np.arange(len(cols)), [str(c) for c in cols], rotation=45, ha="right",
                  rotation_mode="anchor")
    ax.set_xlim(-0.6, len(cols) - 0.4)
    ax.set_xlabel(cfg["xlabel"])
    ax.set_ylabel(cfg["ylabel"])
    _style_axes(ax)
    return PanelOut([ax], info={"n_per_box": [len(d) for d in data]})


# ---------------------------------------------------------------------------
# Registry and driver
# ---------------------------------------------------------------------------

DRAW: dict[str, Callable] = {
    "Fig2A": draw_fig2a, "Fig2B": draw_fig2b,
    "Fig3A": draw_fig3a, "Fig3B": draw_fig3b, "Fig3C": draw_fig3c, "Fig3D": draw_fig3d,
    "Fig4A": draw_fig4a, "Fig4B": draw_fig4b,
    "Fig5A": draw_forest, "Fig5B": draw_forest,
    "FigS3": draw_figs3, "FigS2": draw_figs2,
}
PANEL_IDS = list(DRAW)


def panel_inputs(panel, data_dir, layout):
    """Paths of the CSV file(s) a panel reads."""
    cfg = layout["panels"][panel]
    out = {"csv": find_panel_csv(data_dir, cfg["stem"])}
    if cfg.get("raw_stem"):
        out["raw"] = find_panel_csv(data_dir, cfg["raw_stem"], required=False)
    return out


def draw_panel_into(frame, panel, data_dir, values, layout):
    """Draw ``panel`` into ``frame``, fit it, and run its post-fit steps."""
    cfg = layout["panels"][panel]
    out = DRAW[panel](frame, panel_inputs(panel, data_dir, layout), values, cfg, layout["style"])
    if not (cfg.get("axes_box_mm") and place_axes_box(
            frame, out.axes, cfg["axes_box_mm"], pad_mm=-float(cfg.get("axes_box_overhang_mm", 0.15)))):
        fit_axes_to_frame(frame, out.axes)
    for fn in out.post_fit:
        fn()
    return out


def build_panel(panel, data_dir, values, layout):
    """Create a figure at the panel's print size and draw the panel into it."""
    apply_style(layout)
    w, h = layout["panels"][panel]["size_mm"]
    fig = plt.figure(figsize=(w * MM, h * MM))
    frame = Frame(fig, 0, 0, w, h)
    out = draw_panel_into(frame, panel, data_dir, values, layout)
    return fig, out


PDF_METADATA = {"Creator": "OsteoVision paper/figures/plot_panels.py", "CreationDate": None}


def save_panel(fig, out_dir, stem, png_dpi):
    """Write ``stem``.pdf (vector) and ``stem``.png; return the paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf, png = out_dir / f"{stem}.pdf", out_dir / f"{stem}.png"
    fig.savefig(pdf, facecolor="white", metadata=PDF_METADATA)
    fig.savefig(png, dpi=png_dpi, facecolor="white")
    return pdf, png


def render_all(data_dir, values_path, out_dir, layout_path=None, panels=None):
    """Draw every requested panel whose CSV is present; return a report list."""
    layout = load_layout(layout_path)
    values = load_values(values_path)
    report = []
    for panel in panels or PANEL_IDS:
        cfg = layout["panels"][panel]
        if find_panel_csv(data_dir, cfg["stem"], required=False) is None:
            report.append((panel, "skipped: no CSV"))
            continue
        fig, _out = build_panel(panel, data_dir, values, layout)
        pdf, png = save_panel(fig, out_dir, cfg["stem"], layout["export"]["panel_png_dpi"])
        plt.close(fig)
        report.append((panel, f"{pdf.name}, {png.name}"))
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", required=True, help="folder of per-panel CSV files")
    ap.add_argument("--values", required=True, help="VALUES.json from panel_data.py")
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--layout", default=None, help="panel_layouts.yaml (default: beside this file)")
    ap.add_argument("--panels", default=None, help="comma-separated panel ids, e.g. Fig3C,FigS2")
    args = ap.parse_args(argv)
    panels = args.panels.split(",") if args.panels else None
    for panel, msg in render_all(args.data, args.values, args.out, args.layout, panels):
        print(f"{panel:7s} {msg}")


if __name__ == "__main__":
    main()
