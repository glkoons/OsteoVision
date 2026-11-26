#!/usr/bin/env python3
"""Supplementary Figure S5: mean hematoxylin of the osteocyte predictions on one slide.

A stacked histogram of the mean hematoxylin intensity (optical density) of
every osteocyte prediction inside the inference zone, split into the
deep-bone zone (more than 40 um from the bone surface) and the surface zone
(40 um or less), with the 5th-percentile cut-off of the hematoxylin filter
as a dashed line. The published figure uses BONE_0163 (8,807 osteocyte
predictions).

Input (``--features-csv``): the Step 5 per-nucleus table
``step5_classification/predictions/predicted_nuclei.csv`` (columns
``slide_id``, ``H_mean``, ``bone_surface_dist_um``, ``predicted_label``; the
published figure), or the per-detection feature table that
``paper/analyses/diagnose_lacuna_features.py`` writes for one slide (which adds
``in_band``). An osteocyte prediction is a row inside the inference zone
with a label other than ``osteoblast``; the rows the hematoxylin filter
removed are counted, because the figure shows where the filter cuts.

Usage::

    python figS5_hematoxylin_histogram.py \\
        --features-csv <output>/step5_classification/predictions/predicted_nuclei.csv \\
        --slide BONE_0163 --output FigureS5.png [--panel-data FigureS5_panel_data.csv]
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager, ticker  # noqa: E402

DEEP_UM = 40.0
BINS = np.arange(-0.60, 0.3001, 0.02)
C_SURF, C_DEEP = "#FFD92F", "#8C6D00"
MINUS, MU, LE = "−", "µ", "≤"
SIZE_MM = (110, 70)


def _font() -> str:
    """Arial when installed, else matplotlib's default sans-serif."""
    try:
        font_manager.findfont("Arial", fallback_to_default=False)
        return "Arial"
    except ValueError:
        return "DejaVu Sans"


def load(features_csv: Path, slide: str | None = None) -> tuple[np.ndarray, np.ndarray, int]:
    """Return H_mean and surface distance of the osteocyte predictions, and the row count.

    A table with a ``slide_id`` column (Step 5) is restricted to ``slide``.
    A table without ``in_band`` (Step 5) holds only rows inside the zone.
    """
    h, d, n_all = [], [], 0
    with open(features_csv, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if slide is not None and "slide_id" in r and r["slide_id"].strip() != slide:
                continue
            n_all += 1
            label = (r.get("predicted_label") or r.get("predicted_class") or "").strip().lower()
            in_band = ("in_band" not in r) or str(r["in_band"]).strip().lower() in ("true", "1")
            if in_band and label != "osteoblast":
                h.append(float(r["H_mean"]))
                d.append(float(r["bone_surface_dist_um"]))
    if not h:
        raise SystemExit(f"No osteocyte predictions in {features_csv}")
    return np.asarray(h), np.asarray(d), n_all


def load_panel_csv(panel_csv: Path) -> tuple[np.ndarray, np.ndarray]:
    """H_mean and surface distance from the S5 panel CSV that panel_data.py writes."""
    h, d = [], []
    with open(panel_csv, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            h.append(float(r["Mean hematoxylin (OD)"]))
            d.append(float(r["Distance to bone surface (\u00b5m)"]))
    if not h:
        raise SystemExit(f"No rows in {panel_csv}")
    return np.asarray(h), np.asarray(d)


def cutoff_label(p5: float) -> str:
    """The cut-off to three decimals, with a true minus sign."""
    return f"{p5:.3f}".replace("-", MINUS)


def draw(h: np.ndarray, d: np.ndarray, output: Path) -> dict:
    deep = d > DEEP_UM
    p5 = float(np.percentile(h, 5))
    plt.rcParams.update({"font.family": _font(), "font.size": 8, "axes.linewidth": 0.6,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(SIZE_MM[0] / 25.4, SIZE_MM[1] / 25.4))
    ax.hist([h[deep], h[~deep]], bins=BINS, stacked=True, color=[C_DEEP, C_SURF],
            edgecolor="black", linewidth=0.4,
            label=[f"Deep-bone zone (> {DEEP_UM:.0f} {MU}m; n = {int(deep.sum()):,})",
                   f"Surface zone ({LE} {DEEP_UM:.0f} {MU}m; n = {int((~deep).sum()):,})"])
    ax.axvline(p5, color="black", linestyle="--", linewidth=0.8)
    ymax = ax.get_ylim()[1]
    ax.text(p5 - 0.008, ymax * 0.97, f"5th percentile\n({cutoff_label(p5)})",
            ha="right", va="top", fontsize=7)
    ax.set_xlabel("Mean hematoxylin intensity (optical density)")
    ax.set_ylabel("Osteocyte predictions")
    ax.set_xlim(BINS[0], BINS[-1])
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:.1f}".replace("-", MINUS)))
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=7, loc="upper right")
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=600)
    plt.close(fig)
    return {"n": len(h), "n_deep": int(deep.sum()), "n_surface": int((~deep).sum()),
            "p5": p5, "n_below_p5": int((h < p5).sum()), "n_deep_below_p5": int((h[deep] < p5).sum())}


def write_panel_data(h: np.ndarray, d: np.ndarray, p5: float, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["H_mean", "bone_surface_dist_um", "zone", "below_5th_percentile"])
        for hv, dv in zip(h, d):
            w.writerow([f"{hv:.6f}", f"{dv:.3f}", "deep" if dv > DEEP_UM else "surface", int(hv < p5)])


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--features-csv", type=Path,
                     help="Step 5 predicted_nuclei.csv, or a per-detection feature table of one slide.")
    src.add_argument("--panel-csv", type=Path,
                     help="Or the S5 panel CSV written by panel_data.py (FigS5_OsteocyteHematoxylin_<tag>.csv).")
    p.add_argument("--slide", default="BONE_0163",
                   help="Slide to plot when the table holds several (Step 5); default BONE_0163.")
    p.add_argument("--output", type=Path, required=True, help="Figure file (PNG at 600 dpi, or PDF).")
    p.add_argument("--panel-data", type=Path, help="Also write the plotted values as a CSV.")
    a = p.parse_args(argv)
    if a.panel_csv:
        h, d = load_panel_csv(a.panel_csv)
        n_all = len(h)
    else:
        h, d, n_all = load(a.features_csv, a.slide)
    s = draw(h, d, a.output)
    if a.panel_data:
        write_panel_data(h, d, s["p5"], a.panel_data)
    print(f"detections {n_all}; osteocyte predictions {s['n']} (deep {s['n_deep']}, surface {s['n_surface']}); "
          f"5th percentile {s['p5']:.4f}; below it {s['n_below_p5']} (deep {s['n_deep_below_p5']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
