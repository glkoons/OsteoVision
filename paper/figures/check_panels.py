#!/usr/bin/env python3
"""Check figure panel PDFs against the per-panel data files.

This script reads each panel PDF as it was exported (by ``plot_panels.py``
or by other software) and compares what is drawn with the panel's CSV
file. It does not use the drawing code, so it is an independent check of
the exported file. ``CHECKING.md`` beside this file explains every check
in plain language.

For each panel PDF:

  a. vector file: one page, no raster image, every font embedded;
  b. text size: no text below the set-wide floor, most text at the set size;
  c. fill colors: every filled shape uses a color of the allow list, exactly;
  d. identifiers: no internal slide name, no sex-and-age token near "Donor",
     and no slide label that is not in the panel's own data file
     (matches are counted, never printed);
  e. drawn numbers: the expected labels are present, in the expected order;
     every number printed is an axis tick, part of an expected label, or a
     value label that equals the data; bar heights, marker positions,
     median lines and confidence intervals, read back from the drawing
     through the axis ticks, equal the CSV values.

Rules come from the repository, not from this file. The allow list of
fill colors is the cell-type pair of ``_common.py`` plus the ``style``
colors of ``panel_layouts.yaml`` named in :data:`FILL_ROLES`, plus white
and black. The text floor is ``_marker_system.MIN_TEXT_PT``; the set size
is ``style.font_pt``. Axis titles and label wording come from
``panel_layouts.yaml``. Every number comes from the panel CSVs; the
Figure 4 rate ratios, which a CSV of donor points cannot give, come from
``VALUES.json`` (written by ``panel_data.py``) when it is present.

Command line::

    python paper/figures/check_panels.py PANEL_PDF_DIR --csv-dir PANEL_DATA_DIR --out REPORT.md

``PANEL_PDF_DIR`` holds files named by the panel stems of
``panel_layouts.yaml`` (for example ``Fig2A_DetectionPRF.pdf``).
``PANEL_DATA_DIR`` holds ``<stem>.csv`` or ``<stem>_<n>.csv`` (for example
``Fig2A_DetectionPRF_310.csv``) and, optionally, ``VALUES.json``.

Options: ``--values FILE`` (default ``PANEL_DATA_DIR/VALUES.json`` if it
exists), ``--layout FILE``, ``--allow-fill "#RRGGBB"`` (repeatable),
``--tolerance N`` (per color channel, 0 to 255; default 0),
``--min-pt``, ``--modal-pt``.

Exit status: 0 when no check fails, 1 when any check fails, 2 on a usage
error. Dependencies: pymupdf, pyyaml.
"""
from __future__ import annotations

import argparse
import ast
import collections
import csv
import glob
import json
import math
import os
import re
import statistics
import sys
from pathlib import Path

try:
    import pymupdf as fitz
except ImportError:  # older PyMuPDF releases
    import fitz
import yaml

HERE = Path(__file__).resolve().parent
DEFAULT_LAYOUT = HERE / "panel_layouts.yaml"

#: ``panel_layouts.yaml`` style keys whose colors may fill a shape.
FILL_ROLES = ("neutral_fill", "bar_fill", "bar_edge", "neutral_line", "fold_band")
#: Page and axes background, and black text, ticks and outlines.
ALWAYS_ALLOWED = {"#FFFFFF": "white (background)", "#000000": "black (text, axes)"}

RE_RESEARCH_ID = re.compile(r"BONE_\d+_[FM]\d+")          # internal slide names
RE_SEX_AGE = re.compile(r"\bF\d{2}\b|\bM\d{2}\b")
RE_PADDED = re.compile(r"BONE_00\d\d")
RE_ANY_BONE = re.compile(r"BONE_\d+")
RE_PUBLIC_ID = re.compile(r"BONE_\d{4}")
RE_NUM = re.compile(r"(?<![A-Za-z0-9.,])([\-\u2212]?\d+(?:\.\d+)?)(?![A-Za-z0-9]|\.\d)")
RE_NUMERIC_SPAN = re.compile(r"[\-\u2212]?\d+(?:\.\d+)?")
NEAR_CHARS = 40  # "near Donor": same text line, or within this many characters

SUPP_ALIASES = {"S3": "FigS3", "S2": "FigS2"}


# ----------------------------------------------------------------------------- rules
def module_constants(path, names):
    """Literal values assigned at module level in ``path``, read without importing it."""
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    out = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id in names:
                    try:
                        out[t.id] = ast.literal_eval(node.value)
                    except ValueError:
                        pass
    missing = [n for n in names if n not in out]
    if missing:
        raise KeyError("%s: no literal assignment of %s" % (path, ", ".join(missing)))
    return out


def load_rules(layout_path=None, figures_dir=None):
    """Allow list, cell colors, text sizes and panel layouts from the repository files."""
    figures_dir = Path(figures_dir or HERE)
    with open(layout_path or DEFAULT_LAYOUT, encoding="utf-8") as fh:
        layout = yaml.safe_load(fh)
    style = layout["style"]
    common = module_constants(figures_dir / "_common.py", ["CELL_COLOR_OSTEOBLAST", "CELL_COLOR_OSTEOCYTE"])
    marker = module_constants(figures_dir / "_marker_system.py", ["MIN_TEXT_PT"])
    cell = {"OB": common["CELL_COLOR_OSTEOBLAST"].upper(), "OC": common["CELL_COLOR_OSTEOCYTE"].upper()}
    roles = collections.OrderedDict()
    roles.setdefault(cell["OB"], []).append("osteoblast")
    roles.setdefault(cell["OC"], []).append("osteocyte")
    for key in FILL_ROLES:
        roles.setdefault(str(style[key]).upper(), []).append(key)
    for c, why in ALWAYS_ALLOWED.items():
        roles.setdefault(c, []).append(why)
    return {"layout": layout, "style": style, "cell": cell, "roles": roles,
            "bar_fill": str(style["bar_fill"]).upper(),
            "min_pt": float(marker["MIN_TEXT_PT"]), "modal_pt": float(style["font_pt"])}


def cell_key(name):
    n = str(name).lower()
    if "osteoblast" in n:
        return "OB"
    if "osteocyte" in n:
        return "OC"
    return None


# ----------------------------------------------------------------------------- helpers
def hexcol(c):
    if c is None:
        return None
    return "#%02X%02X%02X" % tuple(max(0, min(255, int(round(v * 255)))) for v in c[:3])


def hex_dist(a, b):
    return max(abs(int(a[i:i + 2], 16) - int(b[i:i + 2], 16)) for i in (1, 3, 5))


def norm(s):
    """Normalize text for label comparison (dashes, minus, micro sign, spaces, superscript 2)."""
    for a, b in (("\u2013", "-"), ("\u2014", "-"), ("\u2212", "-"), ("\u2010", "-"), ("\u2011", "-"),
                 ("\u03bc", "\u00b5"), ("\u00a0", " "), ("\u00b2", "2"), ("\u2009", " "), ("\u202f", " ")):
        s = s.replace(a, b)
    return s


def compact(s):
    return re.sub(r"\s+", "", norm(s))


def read_csv(path):
    with open(path, "r", encoding="utf-8-sig", newline="") as fh:
        return [r for r in csv.reader(fh)]


def find_csv(folder, stem, required=True):
    """``<stem>.csv`` or ``<stem>_<digits>.csv`` in ``folder`` (the digits are a tag such as _310)."""
    pat = re.compile(r"^%s(?:_\d+)?\.csv$" % re.escape(stem))
    hits = sorted(p for p in Path(folder).glob(stem + "*.csv") if pat.match(p.name))
    if len(hits) > 1:
        raise FileExistsError("more than one CSV for %s: %s" % (stem, ", ".join(h.name for h in hits)))
    if not hits:
        if required:
            raise FileNotFoundError("no CSV for %s in the data folder" % stem)
        return None
    return hits[0]


def trapz(points):
    pts = sorted(points)
    return sum((x2 - x1) * (y1 + y2) / 2.0 for (x1, y1), (x2, y2) in zip(pts, pts[1:]))


def quantile(sorted_v, p, method):
    n = len(sorted_v)
    pos = p * (n - 1) if method == "linear" else p * (n + 1) - 1  # "weibull" = (n + 1)p
    pos = max(0.0, min(n - 1.0, pos))
    lo = int(math.floor(pos))
    hi = min(n - 1, lo + 1)
    return sorted_v[lo] + (sorted_v[hi] - sorted_v[lo]) * (pos - lo)


def tukey_outliers(values, whisker, method):
    v = sorted(values)
    q1, q3 = quantile(v, 0.25, method), quantile(v, 0.75, method)
    iqr = q3 - q1
    return [x for x in v if x > q3 + whisker * iqr or x < q1 - whisker * iqr]


def short(seq, n=16):
    seq = list(seq)
    return ", ".join(str(x) for x in seq[:n]) + (" ... (%d in all)" % len(seq) if len(seq) > n else "")


def fnum(x, d=3):
    s = "%.*f" % (d, x)
    return s.rstrip("0").rstrip(".") if "." in s else s


def format_p(p):
    return "p < 0.001" if p < 0.001 else "p = %.3f" % p


def is_reference(name):
    return bool(re.search(r"chance|reference|random", str(name), re.I))


def column(rows, j):
    """Numeric values of column ``j`` (header row excluded), blanks skipped."""
    return [float(r[j]) for r in rows[1:] if j < len(r) and r[j].strip() != ""]


def xy(rows, j):
    return [(float(r[0]), float(r[j])) for r in rows[1:] if j < len(r) and r[j].strip() != ""]


# ----------------------------------------------------------------------------- panel model
class Panel:
    """The text spans, text lines and vector drawings of a one-page panel PDF."""

    def __init__(self, doc, name):
        self.doc, self.name = doc, name
        self.page = doc[0]
        self.spans, self.lines = [], []
        for b in self.page.get_text("dict")["blocks"]:
            for ln in b.get("lines", []):
                txt = "".join(s["text"] for s in ln["spans"])
                if not txt.strip():
                    continue
                horizontal = abs(ln["dir"][0] - 1.0) < 0.02 and abs(ln["dir"][1]) < 0.02
                self.lines.append({"text": txt.strip(), "bbox": ln["bbox"], "dir": ln["dir"], "horizontal": horizontal})
                for s in ln["spans"]:
                    if s["text"].strip():
                        self.spans.append({"idx": len(self.spans), "text": s["text"].strip(), "size": s["size"],
                                           "font": s["font"], "bbox": s["bbox"], "dir": ln["dir"],
                                           "horizontal": horizontal, "line": txt.strip()})
        self.text = "\n".join(l["text"] for l in self.lines)
        ordered = sorted(self.lines, key=lambda l: (round(l["bbox"][1] / 3.0), l["bbox"][0]))
        self.compacts = [compact(self.text), compact("\n".join(l["text"] for l in ordered))]
        self.drawings = self.page.get_drawings()
        self.meta = " ".join(str(v) for v in (doc.metadata or {}).values() if v)
        try:
            self.meta += " " + (doc.get_xml_metadata() or "")
        except Exception:
            pass
        self.value_label_spans = set()   # spans matched as value labels; not axis ticks

    def has(self, label):
        c = compact(label)
        return any(c in t for t in self.compacts)

    def count(self, label):
        c = compact(label)
        return max(t.count(c) for t in self.compacts)

    def line_pos(self, label):
        """Position (x, y) of the text line equal to ``label``, for ordering."""
        c = compact(label)
        for l in self.lines:
            if compact(l["text"]) == c:
                b = l["bbox"]
                x = (b[0] + b[2]) / 2.0 if l["horizontal"] else b[2]
                return (x, (b[1] + b[3]) / 2.0)
        return None

    def numeric_spans(self, include_value_labels=False):
        out = []
        for s in self.spans:
            if s["idx"] in self.value_label_spans and not include_value_labels:
                continue
            if RE_NUMERIC_SPAN.fullmatch(s["text"]):
                out.append(dict(s, value=float(s["text"].replace("\u2212", "-"))))
        return out


def panel_id_for(filename, layout):
    """Panel id (``Fig2A`` ...) from a file name built on a ``panel_layouts.yaml`` stem."""
    stem = Path(filename).stem
    by_stem = {cfg["stem"]: pid for pid, cfg in layout["panels"].items()}
    if stem in by_stem:
        return by_stem[stem]
    for s, pid in sorted(by_stem.items(), key=lambda kv: -len(kv[0])):
        if stem.startswith(s + "_"):
            return pid
    m = re.match(r"(FigS?\d+[A-Z]?)(?:_|$)", stem)
    if m and m.group(1) in layout["panels"]:
        return m.group(1)
    return None


# ----------------------------------------------------------------------------- geometry
def axis_groups(panel, orient):
    """Groups of stand-alone numeric labels that share an axis.
    orient 'y': labels right-aligned in a column; orient 'x': labels in a row."""
    groups = collections.defaultdict(list)
    for s in panel.numeric_spans():
        b = s["bbox"]
        if orient == "y":
            if s["horizontal"]:
                groups[round(b[2] / 2.0)].append(s)
        else:
            groups[round(((b[1] + b[3]) / 2.0) / 2.0)].append(s)
    return [g for g in groups.values() if len(g) >= 2]


def tick_marks(panel, orient):
    """Short straight strokes that can be axis tick marks: (position, cross position)."""
    out = []
    for g in panel.drawings:
        r = g["rect"]
        if orient == "y" and r.height < 0.3 and 1.5 <= r.width <= 10:
            out.append(((r.y0 + r.y1) / 2.0, round(r.x1, 1)))
        if orient == "x" and r.width < 0.3 and 1.5 <= r.height <= 10:
            out.append(((r.x0 + r.x1) / 2.0, round(r.y0, 1)))
    return out


def beside_tick_mark(panel, s):
    """True when a lone numeric label sits at the end of a tick mark (below an x tick, left of a y tick)."""
    b = s["bbox"]
    cx, cy = (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0
    if any(abs(pos - cx) < 1.5 and 0 <= b[1] - cross <= 15 for pos, cross in tick_marks(panel, "x")):
        return True
    for g in panel.drawings:  # y tick: compare with the tick's left end
        r = g["rect"]
        if r.height < 0.3 and 1.5 <= r.width <= 10 and abs((r.y0 + r.y1) / 2.0 - cy) < 1.5 and 0 <= r.x0 - b[2] <= 15:
            return True
    return False


def calibrate(panel, orient):
    """Map page position to data value from the numeric tick labels of one axis.

    Returns (function, description, snapped to tick marks?, value span) or None.
    """
    best = None
    for grp in axis_groups(panel, orient):
        if len({s["value"] for s in grp}) < 2:
            continue
        if best is None or len(grp) > len(best):
            best = grp
    if best is None:
        return None
    pts = []
    for s in best:
        b = s["bbox"]
        pos = (b[1] + b[3]) / 2.0 if orient == "y" else (b[0] + b[2]) / 2.0
        pts.append((pos, s["value"]))
    exact = False
    marks = collections.defaultdict(list)
    for pos, cross in tick_marks(panel, orient):
        marks[cross].append(pos)
    for cross, plist in marks.items():
        snapped = []
        for pos, val in pts:
            near = [m for m in plist if abs(m - pos) < 4.0]
            if near:
                snapped.append((min(near, key=lambda m: abs(m - pos)), val))
        if len(snapped) == len(pts) and len({round(p, 1) for p, _ in snapped}) == len(pts):
            pts, exact = snapped, True
            break
    vals = [v for _, v in pts]
    for mode in ("linear", "log"):
        if mode == "log" and min(vals) <= 0:
            continue
        ys = [v if mode == "linear" else math.log10(v) for v in vals]
        xs = [p for p, _ in pts]
        mx, my = statistics.mean(xs), statistics.mean(ys)
        sxx = sum((x - mx) ** 2 for x in xs)
        if sxx == 0:
            continue
        a = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
        b = my - a * mx
        resid = max(abs(a * x + b - y) for x, y in zip(xs, ys))
        span = max(ys) - min(ys)
        if resid <= 0.02 * span:
            how = "%s, %d ticks %s..%s, %s" % (mode, len(pts), fnum(min(vals)), fnum(max(vals)),
                                               "tick marks" if exact else "label centers")
            if mode == "linear":
                return (lambda p, a=a, b=b: a * p + b), how, exact, span
            return (lambda p, a=a, b=b: 10 ** (a * p + b)), how, exact, span
    return None


def bar_candidates(panel):
    """Filled rectangles, and stroke-only outlines of unfilled bars: (rect, fill hex or None)."""
    pr = panel.page.rect
    out, seen = [], set()
    for g in panel.drawings:
        r = g["rect"]
        fill = hexcol(g.get("fill"))
        is_rect = len(g["items"]) == 1 and g["items"][0][0] == "re"
        if all(it[0] == "l" for it in g["items"]) and (r.width < 0.05 or r.height < 0.05):
            continue  # a straight stroke (tick mark, axis line), not a bar
        # An unfilled bar can be written as a stroke-only outline of three or more segments.
        is_outline = (fill is None and g.get("color") is not None and len(g["items"]) >= 3
                      and all(it[0] == "l" for it in g["items"]) and r.width >= 2.0 and r.height >= 0.5)
        if not ((fill and fill != "#FFFFFF") or (fill is None and (is_rect or is_outline))):
            continue
        if r.x0 < -0.5 or r.y0 < -0.5 or r.x1 > pr.width + 0.5 or r.y1 > pr.height + 0.5:
            continue
        if r.width > 0.6 * pr.width and r.height > 0.6 * pr.height:
            continue
        key = (round(r.x0, 1), round(r.y0, 1), round(r.x1, 1), round(r.y1, 1))
        if key in seen:
            continue
        seen.add(key)
        out.append((r, fill))
    return out


def vbar_rects(panel):
    """Vertical bars standing on the most common baseline, left to right: [(rect, fill)]."""
    c = [(r, f) for r, f in bar_candidates(panel) if r.width >= 2.0]
    if not c:
        return []
    base = collections.Counter(round(r.y1, 1) for r, _ in c).most_common(1)[0][0]
    return sorted([(r, f) for r, f in c if abs(r.y1 - base) < 0.3], key=lambda t: t[0].x0)


def hbar_rects(panel):
    """Horizontal filled bars sharing the most common end (the zero line), top to bottom.
    Returns (zero x, [(rect, fill)])."""
    c = [(r, f) for r, f in bar_candidates(panel) if r.height >= 2.0 and f]
    if not c:
        return None, []
    edges = collections.Counter()
    for r, _ in c:
        edges[round(r.x0, 1)] += 1
        edges[round(r.x1, 1)] += 1
    zero = edges.most_common(1)[0][0]
    bars = sorted([(r, f) for r, f in c if abs(r.x0 - zero) < 0.3 or abs(r.x1 - zero) < 0.3], key=lambda t: t[0].y0)
    return zero, bars


def vertical_bars(panel, cal):
    return [cal(r.y0) - cal(r.y1) for r, _ in vbar_rects(panel)]


def horizontal_bars(panel, cal):
    zero, bars = hbar_rects(panel)
    return [cal(r.x0 if abs(r.x1 - zero) < 0.3 else r.x1) - cal(zero) for r, _ in bars]


def markers(panel, include_white=False):
    """Small near-square filled shapes (data markers): list of (cx, cy, fill)."""
    out = []
    for g in panel.drawings:
        r = g["rect"]
        fill = hexcol(g.get("fill"))
        if not fill or (fill == "#FFFFFF" and not include_white):
            continue
        if not (2.5 <= r.width <= 12 and 2.5 <= r.height <= 12 and abs(r.width - r.height) < 1.0):
            continue
        out.append(((r.x0 + r.x1) / 2.0, (r.y0 + r.y1) / 2.0, fill))
    return out


def interval_lines(panel):
    """Horizontal interval lines of a forest plot: (y, x0, x1), top to bottom.
    A line and its two end caps may be one stroke-only path; its longest horizontal segment is taken."""
    pr = panel.page.rect
    out = []
    for g in panel.drawings:
        if g.get("fill") is not None or re.search(r"\[\s*\d", g.get("dashes") or ""):
            continue
        r = g["rect"]
        if r.height < 0.3 and 6 < r.width < 0.55 * pr.width:
            out.append(((r.y0 + r.y1) / 2.0, r.x0, r.x1))
            continue
        if r.height <= 10 and all(it[0] == "l" for it in g["items"]):
            segs = [(it[1], it[2]) for it in g["items"] if abs(it[1].y - it[2].y) < 0.3 and abs(it[2].x - it[1].x) > 6]
            if segs:
                p1, p2 = max(segs, key=lambda s: abs(s[1].x - s[0].x))
                if abs(p2.x - p1.x) < 0.55 * pr.width:
                    out.append(((p1.y + p2.y) / 2.0, min(p1.x, p2.x), max(p1.x, p2.x)))
    return sorted(out)


def compare_lists(found, expected, tol):
    if len(found) != len(expected):
        return False, None
    dev = max(abs(f - e) for f, e in zip(found, expected)) if found else 0.0
    return dev <= tol, dev


# ----------------------------------------------------------------------------- expectations
class Exp:
    """What a panel must show, filled by the per-panel expectation functions."""

    def __init__(self):
        self.labels = []          # (label, source); source None = not checkable (reported NOT CHECKED)
        self.counts = []          # (label, exact count, source)
        self.order = []           # (description, [labels], axis 'x' or 'y', source)
        self.value_labels = []    # (description, callable(panel) -> (expected, found, ok)); run first
        self.geometry = []        # (description, callable(panel) -> (expected, found, ok or None))
        self.notes = []           # data-file consistency rows: (check, expected, found, ok)
        self.unchecked_lines = None   # regex: numbers on matching text lines are not judged
        self.allowed_ids = set()      # public slide labels this panel's data file carries


def geo_bars(desc, expected, orient, tol_frac, digits):
    def run(panel):
        exp_txt = "%d bars: %s" % (len(expected), short([fnum(e, digits) for e in expected], 20))
        cal = calibrate(panel, "y" if orient == "v" else "x")
        if cal is None:
            return exp_txt, "axis not calibrated (no numeric tick labels found)", None
        f, how, exact, span = cal
        found = vertical_bars(panel, f) if orient == "v" else horizontal_bars(panel, f)
        tol = (tol_frac if exact else 3 * tol_frac) * span
        ok, dev = compare_lists(found, expected, tol)
        txt = "%d bars: %s (axis %s; max deviation %s, tolerance %s)" % (
            len(found), short([fnum(v, digits) for v in found], 20), how,
            "n/a" if dev is None else fnum(dev, digits + 1), fnum(tol, digits + 1))
        return exp_txt, txt, ok
    return (desc, run)


def geo_markers(desc, expected, tol_frac, digits, by="sorted"):
    """by='sorted': compared as sorted lists; by='x': in left-to-right order."""
    def run(panel):
        exp_txt = "%d markers: %s" % (len(expected), short([fnum(e, digits) for e in (expected if by == "x" else sorted(expected))], 30))
        cal = calibrate(panel, "y")
        if cal is None:
            return exp_txt, "axis not calibrated (no numeric tick labels found)", None
        f, how, exact, span = cal
        ms = markers(panel)
        vals = [f(m[1]) for m in (sorted(ms) if by == "x" else ms)]
        tol = (tol_frac if exact else 3 * tol_frac) * span
        if by == "x":
            ok, dev = compare_lists(vals, expected, tol)
        else:
            vals = sorted(vals)
            ok, dev = compare_lists(vals, sorted(expected), tol)
        txt = "%d markers: %s (axis %s; max deviation %s, tolerance %s)" % (
            len(vals), short([fnum(v, digits) for v in vals], 30), how, "n/a" if dev is None else fnum(dev, digits + 1), fnum(tol, digits + 1))
        return exp_txt, txt, ok
    return (desc, run)


def geo_bar_fills(desc, want_fn):
    """Fill of each vertical or horizontal bar against ``want_fn(i, n)`` (a set of accepted fills)."""
    def run(panel, orient):
        bars = vbar_rects(panel) if orient == "v" else hbar_rects(panel)[1]
        got = [f or "none" for _, f in bars]
        want = [want_fn(i, len(bars)) for i in range(len(bars))]
        ok = bool(bars) and all(g in w for g, w in zip(got, want))
        return short("/".join(sorted(w)) for w in want), short(got) if got else "no bars found", ok
    return desc, run


def axis_titles(e, cfg):
    for key in ("xlabel", "ylabel"):
        if cfg.get(key):
            e.labels.append((cfg[key], "panel_layouts.yaml %s" % key))


def values_note(e, what, csv_value, values_value, tol=0.002):
    """Row comparing a number recomputed from the CSV with VALUES.json, when present."""
    if values_value is None:
        return
    e.notes.append(("%s: CSV and VALUES.json agree (within %g)" % (what, tol), "%.4f" % float(values_value),
                    "%.4f from the CSV" % csv_value, abs(csv_value - float(values_value)) <= tol))


def vget(values, panel, *keys):
    cur = (values or {}).get(panel)
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    return cur


def expect_Fig2A(ctx):
    e = Exp()
    rows = ctx.rows("stem")
    series = rows[0][1:]
    for b in series:
        e.labels.append((b, "CSV header"))
    vals = []
    for r in rows[1:]:
        e.labels.append((r[0], "CSV first column"))
        vals += [float(v) for v in r[1:]]
    axis_titles(e, ctx.cfg)
    e.geometry.append(geo_bars("bar heights, left to right (%s)" % " / ".join(r[0] for r in rows[1:]), vals, "v", 0.006, 3))
    bf, n_s = ctx.rules["bar_fill"], len(series)
    d, f = geo_bar_fills("bar fills: first series %s, other series unfilled or white" % bf,
                         lambda i, n: {bf} if i % n_s == 0 else {"none", "#FFFFFF"})
    e.geometry.append((d, lambda p: f(p, "v")))
    return e


def expect_Fig2B(ctx):
    e = Exp()
    rows = ctx.rows("stem")
    e.labels.append((rows[0][0], "CSV header"))
    axis_titles(e, ctx.cfg)
    w = float(ctx.cfg["bin_width"])
    v = column(rows, 0)
    idx = [int(math.floor(round(x / w + 0.5, 9))) for x in v]
    c = collections.Counter(idx)
    bins = [c[i] for i in range(min(idx), max(idx) + 1)]
    want = vget(ctx.values, "Fig2B", "counts")
    if want is not None:
        e.notes.append(("bin counts re-binned from the CSV (width %g, centered on multiples) equal VALUES.json" % w,
                        short(want), short(bins) + " (n %d)" % len(v), list(want) == bins))
    e.geometry.append(geo_bars("bin heights, left to right", [float(b) for b in bins], "v", 0.008, 1))
    bf = ctx.rules["bar_fill"]
    d, f = geo_bar_fills("bar fills %s" % bf, lambda i, n: {bf})
    e.geometry.append((d, lambda p: f(p, "v")))
    return e


def expect_Fig3A(ctx):
    e = Exp()
    rows = ctx.rows("stem")
    h = rows[0]
    curves = [j for j in range(1, len(h)) if not is_reference(h[j])]
    rename = {str(k): str(v) for k, v in (ctx.cfg.get("legend_names") or {}).items()}
    for j in range(1, len(h)):
        if h[j] in rename:
            e.labels.append((rename[h[j]], "CSV header %r, panel_layouts.yaml legend_names" % h[j]))
        else:
            e.labels.append((h[j], "CSV header"))
    axis_titles(e, ctx.cfg)
    if len(curves) == 1:
        auc = trapz(xy(rows, curves[0]))
        e.labels.append((ctx.cfg["label"].format(pooled_auc=auc), "panel_layouts.yaml label; CSV curve area %.4f" % auc))
        values_note(e, "pooled AUC", auc, vget(ctx.values, "Fig3A", "pooled_auc"))
    else:
        e.labels.append(("pooled AUC label", None))
    return e


def expect_Fig3B(ctx):
    e = Exp()
    rows = ctx.rows("stem")
    h = rows[0]
    # The CSV holds the per-fold mean and mean ± SD curves, the pooled curve
    # and chance; the fold AUCs (mean, SD, n) come from VALUES.json only.
    pooled = [j for j in range(1, len(h)) if re.search(r"^pooled", h[j], re.I)]
    refs = [j for j in range(1, len(h)) if is_reference(h[j])]
    pa = trapz(xy(rows, pooled[0])) if pooled else None
    mean = vget(ctx.values, "Fig3B", "mean_fold_auc")
    sd = vget(ctx.values, "Fig3B", "sd_fold_auc")
    nf = vget(ctx.values, "Fig3B", "n_folds")
    fields = {"mean_fold_auc": mean, "sd_fold_auc": sd, "pooled_auc": pa, "n_folds": nf}
    for t in ctx.cfg["labels"]:
        need = re.findall(r"\{(\w+)", t)
        if any(fields.get(k) is None for k in need):
            e.labels.append((t, None))
            continue
        e.labels.append((t.format(**fields), "panel_layouts.yaml; VALUES.json fold AUCs%s" % (
            "" if pa is None else "; CSV pooled area %.4f" % pa)))
    if nf is not None:
        e.labels.append((ctx.cfg["fold_legend"].format(n_folds=nf), "panel_layouts.yaml; VALUES.json n_folds"))
    for j in pooled + refs:
        e.labels.append((h[j], "CSV header"))
    axis_titles(e, ctx.cfg)
    if pa is not None:
        values_note(e, "pooled AUC", pa, vget(ctx.values, "Fig3B", "pooled_auc"))
    return e


def expect_Fig3C(ctx):
    e = Exp()
    cfg = ctx.cfg
    rows = ctx.rows("stem")
    low = [c.lower() for c in rows[0]]
    js, je, jc = (low.index(k) if k in low else d for k, d in (("bin start", 0), ("bin end", 1), ("count", len(low) - 1)))
    start = [float(r[js]) for r in rows[1:]]
    end = [float(r[je]) for r in rows[1:]]
    counts = [int(float(r[jc])) for r in rows[1:]]
    n = sum(counts)
    raw_rows = ctx.rows("raw_stem", required=False)
    raw = column(raw_rows, 0) if raw_rows else None
    if raw is not None:
        edges = start + [end[-1]]
        rb = [sum(1 for x in raw if edges[i] <= x < edges[i + 1] or (i == len(edges) - 2 and x == edges[-1]))
              for i in range(len(edges) - 1)]
        e.notes.append(("bin table equals the raw permuted values re-binned", short(counts), short(rb) + " (n %d)" % len(raw),
                        rb == counts and len(raw) == n))
    # Observed statistic: the mean per-fold AUC, from VALUES.json.
    observed = vget(ctx.values, "Fig3C", "observed_auc")
    src = "VALUES.json"
    if observed is None:
        observed = vget(ctx.values, "Fig3C", "observed_mean_fold_auc")
    p = None
    if observed is not None and raw is not None:
        k = sum(1 for x in raw if x >= observed)
        p, psrc = (k + 1) / (len(raw) + 1.0), "(%d + 1) / (%d + 1) from the raw file" % (k, len(raw))
    elif vget(ctx.values, "Fig3C", "p") is not None:
        p, psrc = float(vget(ctx.values, "Fig3C", "p")), "VALUES.json"
    e.labels.append((cfg["null_label"].format(n_permutations=n), "panel_layouts.yaml; bin counts sum to %d" % n))
    templates = cfg["observed_label"]
    fields = {"observed_auc": observed, "p_label": format_p(p) if p is not None else None}
    for t in templates:
        need = re.findall(r"\{(\w+)", t)
        if any(fields.get(k) is None for k in need):
            e.labels.append((t, None))
            continue
        e.labels.append((t.format(**fields), "panel_layouts.yaml; observed %s (%s)%s" % (
            "n/a" if observed is None else "%.4f" % observed, src, "" if p is None else "; p %.6f, %s" % (p, psrc))))
    axis_titles(e, cfg)
    e.geometry.append(geo_bars("bin heights, left to right", [float(c) for c in counts], "v", 0.008, 1))
    bf = ctx.rules["bar_fill"]
    d, f = geo_bar_fills("bar fills %s" % bf, lambda i, n_: {bf})
    e.geometry.append((d, lambda p_: f(p_, "v")))
    if cfg.get("count_labels"):
        def count_labels(panel):
            want = [str(c) for c in counts]
            got = []
            for r, _ in vbar_rects(panel):
                cands = []
                for s in panel.numeric_spans(include_value_labels=True):
                    b = s["bbox"]
                    cx, gap = (b[0] + b[2]) / 2.0, r.y0 - b[3]
                    if r.x0 - 1.0 <= cx <= r.x1 + 1.0 and -3.0 <= gap <= 10.0:
                        cands.append((abs(gap), s))
                if cands:
                    s = min(cands, key=lambda t: t[0])[1]
                    panel.value_label_spans.add(s["idx"])
                    got.append(s["text"])
                else:
                    got.append("none")
            return short(want, 30), short(got, 30) if got else "no bars found", got == want
        e.value_labels.append(("count above each bar, left to right (CSV Count column)", count_labels))
    return e


def expect_Fig3D(ctx):
    e = Exp()
    cfg = ctx.cfg
    rows = ctx.rows("stem")
    feats = [r[0] for r in rows[1:]]
    classes = rows[0][1:]
    vals, cls = [], []
    for r in rows[1:]:
        for j in range(1, len(rows[0])):
            if j < len(r) and r[j].strip() != "":
                vals.append(float(r[j]))
                cls.append(rows[0][j])
                break
    for f_ in feats:
        e.labels.append((f_, "CSV first column"))
    for c in classes:
        e.labels.append((c, "CSV header"))
    axis_titles(e, cfg)
    e.order.append(("row order, top to bottom", feats, "y", "CSV row order"))
    e.geometry.append(geo_bars("signed bar lengths, top to bottom", vals, "h", 0.006, 3))
    cell = ctx.rules["cell"]
    want_fill = [cell.get(cell_key(c)) for c in cls]

    def colors(panel):
        _zero, bars = hbar_rects(panel)
        got = [f for _, f in bars]
        return short(w or "not a cell type" for w in want_fill), short(got) if got else "no bars found", got == want_fill
    e.geometry.append(("bar fills, top to bottom (cell-type color of the CSV column)", colors))
    if cfg.get("value_labels"):
        d = int(cfg.get("value_decimals", 2))
        want = [("%.*f" % (d, v)).replace("-", "\u2212") for v in vals]

        def value_labels(panel):
            got = []
            for r, _ in hbar_rects(panel)[1]:
                row = [s for s in panel.numeric_spans(include_value_labels=True)
                       if r.y0 - 0.5 <= (s["bbox"][1] + s["bbox"][3]) / 2.0 <= r.y1 + 0.5]
                if len(row) == 1:
                    panel.value_label_spans.add(row[0]["idx"])
                    got.append(row[0]["text"])
                else:
                    for s in row:
                        panel.value_label_spans.add(s["idx"])
                    got.append("none" if not row else "/".join(s["text"] for s in row))
            return short(want, 30), short(got, 30) if got else "no bars found", got == want
        e.value_labels.append(("value at each bar end, top to bottom (CSV, %d decimals, minus sign U+2212)" % d, value_labels))
    return e


def _expect_Fig4(ctx, panel_id):
    e = Exp()
    cfg = ctx.cfg
    rows = ctx.rows("stem")
    heads = rows[0]
    cols = [column(rows, j) for j in range(len(heads))]
    meds = [statistics.median(c) for c in cols]
    names = cfg.get("group_names", {})
    cells = []
    for h in heads:
        parts = h.rsplit(" ", 1)
        cell, grp = (parts[0], parts[1]) if len(parts) == 2 else (h, h)
        e.labels.append((names.get(grp, grp), "CSV header group, panel_layouts.yaml group_names"))
        if cell not in cells:
            cells.append(cell)
    if len(cells) == 1:
        e.labels.append((cfg.get("cell_labels", {}).get(cells[0], cells[0]), "CSV header cell type, panel_layouts.yaml cell_labels"))
    axis_titles(e, cfg)
    block = (ctx.values or {}).get(panel_id) or {}
    ann = block.get("annotation") if isinstance(block.get("annotation"), dict) else None
    rr = {"rr": ann["RR"], "ci_low": ann["lo"], "ci_high": ann["hi"], "p": ann["p"]} if ann else \
        {k: block[k] for k in ("rr", "ci_low", "ci_high", "p") if k in block}
    if len(rr) == 4:
        sig = cfg["sig_marks"]["significant" if float(rr["p"]) < float(ctx.rules["style"]["alpha"]) else "not_significant"]
        e.labels.append((cfg["annotation"].format(sig=sig, **{k: float(v) for k, v in rr.items()}),
                         "panel_layouts.yaml annotation; VALUES.json rate ratio"))
    else:
        e.labels.append(("rate-ratio annotation", None))
        e.unchecked_lines = re.compile(r"^\s*RR\b")
    e.geometry.append(geo_markers("donor points (y values), %s" % " + ".join("%d %s" % (len(c), h) for c, h in zip(cols, heads)),
                                  [v for c in cols for v in c], 0.004, 1))
    color = ctx.rules["cell"].get(cell_key(cells[0])) if len(cells) == 1 else None

    def fills(panel):
        got = collections.Counter(m[2] for m in markers(panel))
        return "every marker %s" % (color or "(no single cell type)"), short("%s x %d" % kv for kv in sorted(got.items())), \
            (set(got) == {color}) if color else None
    e.geometry.append(("marker fill (cell-type color)", fills))

    def medians(panel):
        cal = calibrate(panel, "y")
        want = ", ".join("%s %.1f" % (h, m) for h, m in zip(heads, meds))
        if cal is None:
            return want, "axis not calibrated", None
        f, how, exact, span = cal
        pr = panel.page.rect
        ls = []
        for g in panel.drawings:
            r = g["rect"]
            if g.get("fill") is None and r.height < 0.3 and 12 <= r.width <= 0.45 * pr.width and (g.get("width") or 0) >= 1.2:
                ls.append(((r.x0 + r.x1) / 2.0, f(r.y0)))
        got = [v for _, v in sorted(ls)]
        ok, _dev = compare_lists(got, meds, (0.004 if exact else 0.012) * span)
        return want, "%d lines: %s (axis %s)" % (len(got), short("%.1f" % v for v in got), how), ok
    e.geometry.append(("median lines, left to right", medians))
    return e


def expect_Fig4A(ctx):
    return _expect_Fig4(ctx, "Fig4A")


def expect_Fig4B(ctx):
    return _expect_Fig4(ctx, "Fig4B")


def _expect_forest(ctx):
    e = Exp()
    rows = ctx.rows("stem")
    h = [c.lower() for c in rows[0]]

    def col(*names):
        for n in names:
            if n.lower() in h:
                return h.index(n.lower())
        raise KeyError("none of %s in the CSV header" % (names,))
    jo = col("Order (top to bottom)", "Order")
    body = sorted(rows[1:], key=lambda r: float(r[jo]))
    jc, js, jm = col("Cell type"), col("Source"), col("Marker")
    jr, jl, jh = col("RR"), col("CI low"), col("CI high")
    srcs = [r[js] for r in body]
    cells = []
    for r in body:
        if r[jc] not in cells:
            cells.append(r[jc])
    for s in sorted(set(srcs)):
        e.counts.append((s, srcs.count(s), "CSV Source column (one row label per row)"))
    for c in cells:
        e.counts.append((c, 1, "CSV Cell type column (one group label)"))
    axis_titles(e, ctx.cfg)
    rr = [float(r[jr]) for r in body]
    lo = [float(r[jl]) for r in body]
    hi = [float(r[jh]) for r in body]
    cell = ctx.rules["cell"]
    want_color = [cell.get(cell_key(r[jc])) for r in body]
    filled = [r[jm].strip().lower() == "filled" for r in body]

    def row_order(panel):
        keys = {compact(s) for s in srcs}
        got = sorted(((l["bbox"][1] + l["bbox"][3]) / 2.0, l["text"]) for l in panel.lines
                     if compact(l["text"]) in keys and l["horizontal"])
        return " / ".join(srcs), " / ".join(t for _, t in got), [compact(t) for _, t in got] == [compact(s) for s in srcs]
    e.geometry.append(("row labels, top to bottom", row_order))

    def ci(panel):
        want = "; ".join("%.3f (%.3f to %.3f)" % t for t in zip(rr, lo, hi))
        cal = calibrate(panel, "x")
        if cal is None:
            return want, "axis not calibrated", None
        f, how, exact, span = cal
        ms = markers(panel, include_white=True)
        found = []
        for y, x0, x1 in interval_lines(panel):
            near = [m for m in ms if abs(m[1] - y) < 1.5]
            if near:
                found.append((f(statistics.mean(m[0] for m in near)), f(x0), f(x1)))
        txt = "; ".join("%.3f (%.3f to %.3f)" % t for t in found) + " (axis %s)" % how
        if len(found) != len(rr):
            return want, "%d rows with a marker on an interval line: %s" % (len(found), txt), False
        tol = 0.012 if exact else 0.03  # relative
        ok = all(abs(a / b - 1) <= tol for t, w in zip(found, zip(rr, lo, hi)) for a, b in zip(t, w))
        return want, txt, ok
    e.geometry.append(("rate ratio and interval ends, top to bottom", ci))

    def marker_code(panel):
        want = "; ".join("row %d %s %s" % (i + 1, c or "?", "filled" if fl else "open") for i, (c, fl) in enumerate(zip(want_color, filled)))
        # An open marker is a white fill plus a colored stroke; a filled one carries the color as fill.
        rows_y = [y for y, _x0, _x1 in interval_lines(panel)]
        ms = {}
        for g in panel.drawings:
            r = g["rect"]
            if not (2.5 <= r.width <= 12 and 2.5 <= r.height <= 12 and abs(r.width - r.height) < 1.0):
                continue
            if g.get("fill") is None and g.get("color") is None:
                continue
            yc = (r.y0 + r.y1) / 2.0
            if rows_y and min(abs(yc - y) for y in rows_y) > 1.5:
                continue
            d = ms.setdefault(round(yc), {"fill": set(), "stroke": set()})
            if g.get("fill") is not None:
                d["fill"].add(hexcol(g["fill"]))
            if g.get("color") is not None and g.get("type") != "f":
                d["stroke"].add(hexcol(g["color"]))
        ys = sorted(ms)
        desc = "; ".join("row %d fill %s stroke %s" % (i + 1, "/".join(sorted(ms[y]["fill"])) or "-",
                                                        "/".join(sorted(ms[y]["stroke"])) or "-") for i, y in enumerate(ys))
        if len(ys) != len(body):
            return want, "%d marker rows found: %s" % (len(ys), desc), False
        others = set(cell.values())
        ok = True
        for y, c, fl in zip(ys, want_color, filled):
            d = ms[y]
            if c is None:
                continue
            wrong = (others - {c}) & (d["fill"] | d["stroke"])
            if fl:
                ok &= c in d["fill"] and not wrong
            else:
                ok &= c not in d["fill"] and c in d["stroke"] and not wrong
        return want, desc, ok
    e.geometry.append(("marker color and fill by row (CSV Cell type and Marker columns)", marker_code))
    return e


def expect_Fig5A(ctx):
    return _expect_forest(ctx)


def expect_Fig5B(ctx):
    return _expect_forest(ctx)


def expect_FigS3(ctx):
    e = Exp()
    rows = ctx.rows("stem")
    h = rows[0]
    for j in range(1, len(h)):
        e.labels.append((h[j], "CSV header"))
        if not is_reference(h[j]):
            auc = trapz(xy(rows, j))
            e.labels.append((ctx.cfg["label"].format(series=h[j], auc=auc), "panel_layouts.yaml label; CSV curve area %.4f" % auc))
            values_note(e, "%s pooled AUC" % h[j], auc, vget(ctx.values, "FigS3", "pooled_auc", h[j]))
    axis_titles(e, ctx.cfg)
    return e

def expect_FigS2(ctx):
    e = Exp()
    cfg = ctx.cfg
    rows = ctx.rows("stem")
    gpus = rows[0]
    for g in gpus:
        e.labels.append((g, "CSV header"))
    axis_titles(e, cfg)
    e.order.append(("column order, left to right", gpus, "x", "CSV column order"))
    cols = [column(rows, j) for j in range(len(gpus))]
    method, whisker = cfg.get("quartile_method", "weibull"), float(cfg.get("whisker", 1.5))
    n_out = [len(tukey_outliers(c, whisker, method)) for c in cols] if method in ("weibull", "linear") else None

    def outliers(panel):
        if n_out is None:
            return "quartile method %s" % method, "not supported by this checker", None
        ms = markers(panel)
        return "%d (%s quartiles, %g IQR: %s)" % (sum(n_out), method, whisker, "+".join(map(str, n_out))), \
            "%d small filled markers" % len(ms), len(ms) == sum(n_out)
    e.geometry.append(("number of values drawn beyond the whiskers", outliers))
    return e


EXPECT = {k[len("expect_"):]: v for k, v in dict(globals()).items() if k.startswith("expect_")}


class Context:
    """Data files, layout and VALUES for one panel."""

    def __init__(self, panel_id, csv_dir, rules, values):
        self.panel_id, self.csv_dir, self.rules, self.values = panel_id, csv_dir, rules, values
        self.cfg = rules["layout"]["panels"][panel_id]
        self.files = []

    def rows(self, key, required=True):
        stem = self.cfg.get(key)
        if stem is None:
            if required:
                raise KeyError("panel_layouts.yaml: %s.%s" % (self.panel_id, key))
            return None
        p = find_csv(self.csv_dir, stem, required)
        if p is None:
            return None
        self.files.append(p.name)
        return read_csv(p)

    def rows_of(self, other_panel, required=True):
        stem = self.rules["layout"]["panels"][other_panel]["stem"]
        p = find_csv(self.csv_dir, stem, required)
        if p is None:
            return None
        self.files.append(p.name)
        return read_csv(p)


# ----------------------------------------------------------------------------- checks
def check_panel(doc, name, csv_dir, rules, values, cfg):
    """Return (panel id, rows). Each row: (check, expected, found, status)."""
    rows = []
    panel = Panel(doc, name)
    page = panel.page
    pid = panel_id_for(name, rules["layout"])

    exp, exp_err, data_files = None, None, []
    if pid in EXPECT:
        ctx = Context(pid, csv_dir, rules, values)
        try:
            exp = EXPECT[pid](ctx)
        except Exception as ex:  # missing or malformed CSV
            exp_err = "%s: %s" % (type(ex).__name__, ex)
        data_files = ctx.files
    allowed_ids = set()
    for f in data_files:
        try:
            allowed_ids |= set(RE_PUBLIC_ID.findall(Path(os.path.join(csv_dir, f)).read_text(encoding="utf-8-sig")))
        except OSError:
            pass

    def redact(s):
        """Identifier-like strings never reach the report."""
        s = RE_RESEARCH_ID.sub("[identifier removed]", str(s))
        s = RE_SEX_AGE.sub("[token removed]", s)
        return RE_ANY_BONE.sub(lambda m: m.group(0) if m.group(0) in allowed_ids else "[label removed]", s)

    def add(check, expected, found, ok):
        status = "PASS" if ok is True else "FAIL" if ok is False else ok
        rows.append((check, redact(expected), redact(found), status))

    # (a) vector file
    add("a. page count", "1", doc.page_count, doc.page_count == 1)
    n_img = max(len(page.get_images(full=True)), len(page.get_image_info()))
    add("a. raster images", "0", n_img, n_img == 0)
    fonts, bad = [], []
    for f in page.get_fonts(full=True):
        try:
            _n, ext, _t, buf = doc.extract_font(f[0])
            emb = bool(buf) and ext != "n/a"
        except Exception:
            emb = f[1] != "n/a"
        fonts.append("%s (%s)" % (f[3], f[2]))
        if not emb:
            bad.append(f[3])
    add("a. fonts embedded", "all", ("%d fonts, all embedded: " % len(fonts) + ", ".join(fonts)) if not bad else "NOT embedded: " + ", ".join(bad),
        bool(fonts) and not bad)
    add("a. vector content", "text spans and vector paths present", "%d text spans, %d vector paths" % (len(panel.spans), len(panel.drawings)),
        len(panel.spans) > 0 and len(panel.drawings) > 0)

    # (b) text sizes
    sizes = collections.Counter(round(s["size"], 1) for s in panel.spans)
    if sizes:
        small = [s for s in panel.spans if s["size"] < cfg["min_pt"] - 0.05]
        add("b. smallest text", ">= %.1f pt" % cfg["min_pt"], "%.1f pt" % min(sizes) + ("" if not small else "; %d spans below: %s" % (
            len(small), short(sorted({"'%s' %.1f pt" % (s["text"][:20], s["size"]) for s in small}), 6))), not small)
        modal = sizes.most_common(1)[0][0]
        add("b. modal text size", "%.1f pt" % cfg["modal_pt"], "%.1f pt; all sizes: %s" % (modal, ", ".join("%.1f pt x %d" % kv for kv in sorted(sizes.items()))),
            abs(modal - cfg["modal_pt"]) < 0.05)
    else:
        add("b. text sizes", "text spans", "no text layer (text converted to outlines?)", False)

    # (c) fill colors
    allowed = cfg["allowed"]
    fills = collections.Counter(hexcol(g["fill"]) for g in panel.drawings if g.get("fill") is not None)
    strokes = collections.Counter(hexcol(g["color"]) for g in panel.drawings if g.get("color") is not None and g.get("type") != "f")
    off = [c for c in fills if min(hex_dist(c, a) for a in allowed) > cfg["tolerance"]]
    found = ", ".join("%s x %d" % kv for kv in sorted(fills.items())) or "none"
    if off:
        found += "; NOT ALLOWED: " + ", ".join("%s (nearest allowed %s, off by %d of 255)" % (
            c, min(allowed, key=lambda a: hex_dist(c, a)), min(hex_dist(c, a) for a in allowed)) for c in sorted(off))
    add("c. fill colors", "only " + " ".join(allowed) + " (tolerance %d)" % cfg["tolerance"], found, not off)
    s_off = [c for c in strokes if min(hex_dist(c, a) for a in allowed) > cfg["tolerance"]]
    add("c. stroke colors (not judged)", "listed for information", (", ".join("%s x %d" % kv for kv in sorted(strokes.items())) or "none") +
        ("; outside the fill allow list: " + ", ".join(sorted(s_off)) if s_off else ""), "INFO")

    # (d) identifiers; matches are counted, never printed
    sweep = panel.text + "\n" + panel.meta
    squeezed = re.sub(r"\s+", "", sweep)
    n_res = max(len(RE_RESEARCH_ID.findall(sweep)), len(RE_RESEARCH_ID.findall(squeezed)))
    add("d. internal slide names (BONE_ number, underscore, sex letter and age)", "0 matches",
        "%d matches%s" % (n_res, " (not printed)" if n_res else ""), n_res == 0)
    near, n_any = 0, 0
    for l in panel.lines:
        if "donor" in l["text"].lower():
            near += len(RE_SEX_AGE.findall(l["text"]))
    low = panel.text.lower()
    for m in RE_SEX_AGE.finditer(panel.text):
        n_any += 1
        if "donor" in low[max(0, m.start() - NEAR_CHARS): m.end() + NEAR_CHARS]:
            near += 1
    near = min(near, n_any)
    add("d. sex-age tokens (F or M plus two digits) near 'Donor'", "0 matches", "%d near 'Donor'; %d anywhere in the text layer%s" % (
        near, n_any, " (not printed)" if n_any else ""), near == 0)
    anyb = sorted(set(RE_ANY_BONE.findall(squeezed)))
    unknown = [b for b in anyb if b not in allowed_ids]
    padded = [b for b in set(RE_PADDED.findall(squeezed)) if b not in allowed_ids]
    add("d. BONE_ labels", "only public slide labels of this panel's data file (%d there)" % len(allowed_ids),
        "%d distinct labels, %d not in the data file, %d padded outside it%s" % (len(anyb), len(unknown), len(padded), " (not printed)" if unknown else ""),
        not unknown and not padded)

    # (e) drawn numbers
    if exp is None:
        add("e. drawn numbers", "a panel stem of panel_layouts.yaml and its data file",
            exp_err or "file name is not a panel stem of panel_layouts.yaml", "FAIL" if exp_err else "NOT CHECKED")
        return pid, rows
    for chk, e_, f_, ok in exp.notes:
        add("e. data files: " + chk, e_, f_, ok)
    for desc, fn in exp.value_labels:
        try:
            e_, f_, ok = fn(panel)
        except Exception as ex:
            e_, f_, ok = "", "value-label check failed: %s: %s" % (type(ex).__name__, ex), None
        add("e. value labels: " + desc, e_, f_, "NOT CHECKED" if ok is None else ok)
    checkable = [(lab, src) for lab, src in exp.labels if src is not None]
    for lab, _src in exp.labels:
        if _src is None:
            add("e. label '%s'" % lab, "present", "not checked: the data files and VALUES.json do not give it", "NOT CHECKED")
    missing = [(lab, src) for lab, src in checkable if not panel.has(lab)]
    add("e. labels in the text layer", "; ".join("'%s'" % lab for lab, _ in checkable) or "none",
        "all %d present" % len(checkable) if not missing else "MISSING: " + "; ".join("'%s' [%s]" % m for m in missing), not missing)
    for lab, n, src in exp.counts:
        c = panel.count(lab)
        add("e. label count '%s'" % lab, "%d [%s]" % (n, src), c, c == n)
    for desc, labs, axis, src in exp.order:
        pos = [(lab, panel.line_pos(lab)) for lab in labs]
        if any(p is None for _, p in pos):
            add("e. " + desc, " / ".join(labs), "cannot order: not every label is a text line of its own", False)
            continue
        got = [lab for lab, p in sorted(pos, key=lambda t: t[1][0 if axis == "x" else 1])]
        add("e. " + desc, " / ".join(labs) + " [%s]" % src, " / ".join(got), got == labs)

    # every number of the text layer must be explained
    label_nums = set()
    for lab, *_ in checkable + [(c[0],) for c in exp.counts]:
        label_nums.update(t.replace("\u2212", "-") for t in RE_NUM.findall(lab))
    tick_ids = set()
    for orient in ("x", "y"):
        for grp in axis_groups(panel, orient):
            tick_ids.update(s["idx"] for s in grp)
    tokens, unexplained, kinds = [], [], collections.Counter()
    for s in panel.spans:
        whole = RE_NUMERIC_SPAN.fullmatch(s["text"]) is not None
        for t in RE_NUM.findall(s["text"]):
            tn = t.replace("\u2212", "-")
            tokens.append(tn)
            if s["idx"] in panel.value_label_spans:
                kinds["value label"] += 1
            elif whole and (s["idx"] in tick_ids or beside_tick_mark(panel, s)):
                kinds["axis tick"] += 1
            elif tn in label_nums:
                kinds["in an expected label"] += 1
            elif exp.unchecked_lines is not None and exp.unchecked_lines.search(s["line"]):
                kinds["in an annotation not checked"] += 1
            else:
                unexplained.append(tn)
    add("e. numeric tokens in the text layer",
        "every number is an axis tick, part of an expected label, or a checked value label",
        "%d tokens: %s%s" % (len(tokens), ", ".join("%d %s" % (n, k) for k, n in kinds.items()) or "none",
                             "; UNEXPLAINED: " + short(unexplained, 20) if unexplained else ""), not unexplained)
    for desc, fn in exp.geometry:
        try:
            e_, f_, ok = fn(panel)
        except Exception as ex:
            e_, f_, ok = "", "geometry check failed: %s: %s" % (type(ex).__name__, ex), None
        add("e. geometry: " + desc, e_, f_, "NOT CHECKED" if ok is None else ok)
    return pid, rows


# ----------------------------------------------------------------------------- report
def md_escape(s):
    return str(s).replace("|", "\\|").replace("\n", " ")


def write_report(results, out, cfg, rules, csv_dir, panel_dirs, values_path, skipped):
    lines = ["# Panel check", ""]
    lines.append("Tool: `check_panels.py` (PyMuPDF %s). Panels: %s. Data files: `%s`. VALUES.json: %s." % (
        fitz.VersionBind, "; ".join("`%s`" % s for s in panel_dirs), csv_dir, "`%s`" % values_path if values_path else "none"))
    lines.append("Fill allow list (tolerance %d of 255 per channel): %s." % (cfg["tolerance"], "; ".join(
        "%s %s" % (c, "/".join(rules["roles"].get(c, ["--allow-fill"]))) for c in cfg["allowed"])))
    lines.append("Smallest text allowed %.1f pt; expected modal size %.1f pt." % (cfg["min_pt"], cfg["modal_pt"]))
    lines.append("Identifier matches are counted and never printed. INFO rows are not judged. NOT CHECKED rows could not be evaluated.")
    if skipped:
        lines.append("Skipped (file name is not a panel stem): %s." % ", ".join(skipped))
    lines += ["", "## Summary", "", "| Panel file | PASS | FAIL | NOT CHECKED | Failed checks |", "|---|---|---|---|---|"]
    for name, _pid, rows in results:
        c = collections.Counter(r[3] for r in rows)
        fails = [r[0] for r in rows if r[3] == "FAIL"]
        lines.append("| %s | %d | %d | %d | %s |" % (name, c["PASS"], c["FAIL"], c["NOT CHECKED"], md_escape("; ".join(fails)) or "none"))
    for name, pid, rows in results:
        lines += ["", "## %s (panel %s)" % (name, pid or "unknown"), "", "| Check | Expected | Found | Result |", "|---|---|---|---|"]
        for r in rows:
            lines.append("| %s | %s | %s | %s |" % tuple(md_escape(x) for x in r))
    text = "\n".join(lines) + "\n"
    text = RE_RESEARCH_ID.sub("[identifier removed]", text)  # never write an internal slide name
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(text)
    return text


def load_values(path):
    """VALUES.json in the panel_data.py layout ({"panels": {...}}) or flat by panel id."""
    with open(path, encoding="utf-8") as fh:
        raw = json.load(fh)
    panels = raw.get("panels", raw) if isinstance(raw, dict) else {}
    return {SUPP_ALIASES.get(k, k): v for k, v in panels.items() if isinstance(v, dict)}


def run(inputs, csv_dir, out, values_path=None, layout_path=None, allow_fill=(), tolerance=0,
        min_pt=None, modal_pt=None, quiet=False):
    """Check every panel PDF of ``inputs`` (files or folders); return (results, number of FAIL rows)."""
    rules = load_rules(layout_path)
    allowed = list(rules["roles"]) + [c.upper() for c in allow_fill if c.upper() not in rules["roles"]]
    cfg = {"allowed": allowed, "tolerance": int(tolerance),
           "min_pt": rules["min_pt"] if min_pt is None else float(min_pt),
           "modal_pt": rules["modal_pt"] if modal_pt is None else float(modal_pt)}
    if values_path is None and os.path.exists(os.path.join(csv_dir, "VALUES.json")):
        values_path = os.path.join(csv_dir, "VALUES.json")
    values = load_values(values_path) if values_path else None
    files = []
    for inp in inputs:
        files += sorted(glob.glob(os.path.join(inp, "*.pdf"))) if os.path.isdir(inp) else [inp]
    results, skipped = [], []
    for f in files:
        if panel_id_for(f, rules["layout"]) is None:
            skipped.append(os.path.basename(f))
            continue
        doc = fitz.open(f)
        try:
            pid, rows = check_panel(doc, os.path.basename(f), csv_dir, rules, values, cfg)
        finally:
            doc.close()
        results.append((os.path.basename(f), pid, rows))
        if not quiet:
            c = collections.Counter(r[3] for r in rows)
            print("%-42s PASS %2d  FAIL %2d  NOT CHECKED %d" % (os.path.basename(f), c["PASS"], c["FAIL"], c["NOT CHECKED"]))
    panel_dirs = sorted({os.path.dirname(f) or "." for f in files})
    write_report(results, out, cfg, rules, csv_dir, panel_dirs, values_path, skipped)
    n_fail = sum(1 for _, _, rows in results for r in rows if r[3] == "FAIL")
    return results, n_fail


def main(argv=None):
    ap = argparse.ArgumentParser(description="Check figure panel PDFs against the per-panel data files.")
    ap.add_argument("inputs", nargs="+", help="panel PDF files or folders")
    ap.add_argument("--csv-dir", required=True, help="folder with the per-panel CSV files (and VALUES.json)")
    ap.add_argument("--out", default="PANEL_CHECK.md", help="report file (markdown)")
    ap.add_argument("--values", default=None, help="VALUES.json (default: CSV_DIR/VALUES.json if present)")
    ap.add_argument("--layout", default=None, help="panel_layouts.yaml (default: beside this file)")
    ap.add_argument("--allow-fill", action="append", default=[], help='extra allowed fill, e.g. "#999999" (repeatable)')
    ap.add_argument("--tolerance", type=int, default=0, help="per-channel color tolerance on 0-255 (default 0)")
    ap.add_argument("--min-pt", type=float, default=None, help="smallest text size allowed (default _marker_system.MIN_TEXT_PT)")
    ap.add_argument("--modal-pt", type=float, default=None, help="expected modal text size (default style.font_pt)")
    args = ap.parse_args(argv)
    for c in args.allow_fill:
        if not re.fullmatch(r"#[0-9A-Fa-f]{6}", c):
            ap.error("not a hex color: %s" % c)
    if not os.path.isdir(args.csv_dir):
        ap.error("not a folder: %s" % args.csv_dir)
    results, n_fail = run(args.inputs, args.csv_dir, args.out, args.values, args.layout, args.allow_fill,
                          args.tolerance, args.min_pt, args.modal_pt)
    if not results:
        ap.error("no panel PDFs found")
    print("wrote %s: %d panels, %d failed checks" % (args.out, len(results), n_fail))
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
