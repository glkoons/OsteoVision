"""Supplementary Figure S1: training and validation workflow of the classifier.

A box-and-arrow flow chart (no results other than the summary AUCs of the
cross-validation), drawn for a bone researcher rather than a computer
scientist. Layout decided by the author on 2026-11-06 (layout A1):

    top band  whole-slide images and expert annotations, Step 2 bone
              segmentation, Step 3 HoVer-Net detection, matching of each
              detection to an expert dot, nine features, and the pooled set
              of ground-truth-matched nuclei that feeds both panels
    panel A   the fixed donor-level split and the released classifier: training
              donors fit the model; the validation donors are not used for
              fitting; the hold-out test donors are only predicted (dashed);
              the dashed inference path applies the model to every slide
    panel B   leave-one-donor-out cross-validation as a fold grid (one row
              per fold, one column per donor; 14 training donors and one
              test donor per row) with the summary AUCs

Conventions: process boxes grey, data boxes white; training path solid
arrows, inference path dashed; colour is used for cell type only
(osteoblast navy square, osteocyte yellow circle, ``_common.CELL_STYLE``).
Physical size first, as in Figure 1: 190 mm wide, every text size a literal
point size at that width, no ``bbox_inches="tight"``.

NO COUNT IS TYPED IN THIS FILE. Every number drawn is read at run time from
the files given on the command line, and the script prints a VALUES block
with each number and the file it came from. Research slide identifiers are
present in some of the input tables; this script only counts them and never
prints or draws one.

Usage (the paths of record are the defaults below)::

    py -3.13 paper/figures/figS1_training_workflow.py \\
        --output paper/figures/rendered/figS1_training_workflow.png
"""
import argparse
import json
import os
import re
import sys

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
from sklearn.metrics import (balanced_accuracy_score, cohen_kappa_score,
                             roc_auc_score)

from _common import CELL_CONTRAST, CELL_STYLE, DONOR_PUBLIC_ID
from _marker_system import (FINAL_WIDTH_IN, FINAL_WIDTH_MM, MIN_TEXT_PT,
                            MM_PER_INCH, apply_rc_params, resolved_font,
                            save_exact)

_REPO = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", ".."))
# Data inputs have no default: each is a required flag (see main()).
DATA_INPUTS = {
    "labeled": "labeled nuclei with intensity features (labeled_with_intensity CSV)",
    "counts": "step 6 cell_counts_compiled.csv",
    "detection": "step 4 hovernet_eval_FILTERED_QC1pass.csv",
    "predicted": "step 5 predicted_cell_counts.csv",
    "loo_dir": "paper/analyses/step6_loo_cv.py output folder (nine features)",
}
DEFAULTS = {
    "step4_config": os.path.join(_REPO, "pipeline", "step4_detection_eval",
                                 "config_production.yaml"),
    "step5_config": os.path.join(_REPO, "pipeline", "step5_classification",
                                 "config_production_intensity.yaml"),
    "classifier": os.path.join(_REPO, "pipeline", "step5_classification",
                               "model", "classifier_parameters.yaml"),
}

# Text sizes (pt at 190 mm). The set-wide floor is 9 pt.
PT_BODY = 9.0
PT_HEAD = 9.5
PT_LETTER = 12.0

# Greys only; colour is reserved for cell type.
FILL_PROCESS = "#D9D9D9"
FILL_DATA = "#FFFFFF"
EDGE = "#1A1A1A"
TEXT = "#1A1A1A"
GRID_TRAIN = "#D9D9D9"
GRID_TEST = "#1A1A1A"
LW_BOX = 0.8
LW_ARROW = 0.9
DASH = (0, (3.0, 2.0))

ROW_MM = 4.1          # line pitch of 9 pt text, mm
PAD_MM = 1.6          # inner padding of a box


# ---------------------------------------------------------------------------
# Reading the numbers
# ---------------------------------------------------------------------------

def fmt_int(n):
    return f"{int(n):,}"


def read_values(a):
    """Read every number the figure draws. Returns (values, sources)."""
    v, src = {}, {}

    # 1. Ground-truth-matched nuclei and the fixed donor-level split.
    lab = pd.read_csv(a.labeled, usecols=["slide_id", "split", "gt_label"])
    # Donor number = the integer after "BONE_" in the research slide name.
    # Used only to count donors; never printed or drawn.
    donor = lab["slide_id"].str.extract(r"^BONE_(\d+)_", expand=False)
    if donor.isna().any():
        raise ValueError("slide_id without a parsable donor number")
    lab["donor"] = donor.astype(int)
    v["n_nuclei"] = len(lab)
    v["n_slides"] = lab["slide_id"].nunique()
    v["n_donors"] = lab["donor"].nunique()
    v["n_ob"] = int((lab["gt_label"] == "osteoblast").sum())
    v["n_oc"] = int((lab["gt_label"] == "osteocyte").sum())
    if v["n_ob"] + v["n_oc"] != v["n_nuclei"]:
        raise ValueError("gt_label holds a value other than the two cell types")
    for part in ("train", "val", "test"):
        sub = lab[lab["split"] == part]
        v[f"{part}_nuclei"] = len(sub)
        v[f"{part}_slides"] = sub["slide_id"].nunique()
        v[f"{part}_donors"] = sub["donor"].nunique()
        v[f"{part}_ob"] = int((sub["gt_label"] == "osteoblast").sum())
        v[f"{part}_oc"] = int((sub["gt_label"] == "osteocyte").sum())
    parts = ("train", "val", "test")
    if set(lab["split"].unique()) != set(parts):
        raise ValueError(f"unexpected split values {sorted(lab['split'].unique())}")
    for key in ("nuclei", "slides", "donors"):
        if sum(v[f"{p}_{key}"] for p in parts) != v[f"n_{key}"]:
            raise ValueError(f"partitions do not add up for {key} "
                             "(a donor or slide in two partitions)")
    for k in ("n_nuclei", "n_slides", "n_donors", "n_ob", "n_oc",
              "train_nuclei", "train_slides", "train_donors",
              "val_nuclei", "val_slides", "val_donors",
              "test_nuclei", "test_slides", "test_donors",
              "train_ob", "train_oc", "val_ob", "val_oc", "test_ob", "test_oc"):
        src[k] = a.labeled + " (columns slide_id, split, gt_label)"

    # 2. Expert dot annotations, cohort sums over the 310-slide count table.
    cc = pd.read_csv(a.counts)
    v["expert_ob"] = int(cc["Osteoblasts"].sum())
    v["expert_oc"] = int(cc["Osteocytes"].sum())
    v["expert_total"] = v["expert_ob"] + v["expert_oc"]
    v["counts_slides"] = len(cc)
    v["counts_donors"] = cc["donor_id"].nunique()
    for k in ("expert_ob", "expert_oc", "expert_total", "counts_slides",
              "counts_donors"):
        src[k] = a.counts + " (sum of Osteoblasts, Osteocytes; donor_id)"

    # 3. HoVer-Net detections, cohort sum of the per-slide detection count.
    det = pd.read_csv(a.detection, usecols=["slide_id", "n_pred_total"])
    v["detections"] = int(det["n_pred_total"].sum())
    v["detection_slides"] = det["slide_id"].nunique()
    src["detections"] = a.detection + " (sum of n_pred_total)"
    src["detection_slides"] = a.detection

    # 4. Slides the shipped classifier was applied to.
    pr = pd.read_csv(a.predicted, usecols=["slide_id"])
    v["predicted_slides"] = pr["slide_id"].nunique()
    src["predicted_slides"] = a.predicted + " (distinct slide_id)"

    # 5. Settings: matching radius, surface band, number of features.
    with open(a.step4_config, encoding="utf-8") as f:
        c4 = yaml.safe_load(f)
    v["match_radius_um"] = float(c4["match_radius_um"])
    src["match_radius_um"] = a.step4_config + " (match_radius_um)"
    with open(a.step5_config, encoding="utf-8") as f:
        c5 = yaml.safe_load(f)
    v["surface_band_um"] = float(c5["surface_band_um"])
    src["surface_band_um"] = a.step5_config + " (surface_band_um)"
    with open(a.classifier, encoding="utf-8") as f:
        cp = yaml.safe_load(f)
    v["n_features"] = int(cp["n_features"])
    if len(cp["features"]) != v["n_features"]:
        raise ValueError("n_features disagrees with the features list")
    src["n_features"] = a.classifier + " (n_features, = len(features))"

    # 5b. Hold-out performance of the released model: apply the parameter file exactly as its header states
    # (standardize by name, then logit), threshold from the file, on the
    # test-partition rows of the labeled table. No refit.
    feats = [f["name"] for f in cp["features"]]
    tst = pd.read_csv(a.labeled, usecols=feats + ["split", "gt_label"])
    tst = tst[tst["split"] == "test"]
    z = float(cp["intercept"]) + sum(
        float(f["coef"]) * (tst[f["name"]] - float(f["mean"])) / float(f["scale"])
        for f in cp["features"])
    prob = 1.0 / (1.0 + np.exp(-z))
    y = (tst["gt_label"] == cp["classes"][int(cp["positive_class"])]).astype(int)
    yhat = (prob >= float(cp["decision_function"]["threshold"])).astype(int)
    v["holdout_rows"] = len(tst)
    v["holdout_auc"] = float(roc_auc_score(y, prob))
    v["holdout_bal_acc"] = float(balanced_accuracy_score(y, yhat))
    v["holdout_kappa"] = float(cohen_kappa_score(y, yhat))
    for k in ("holdout_rows", "holdout_auc", "holdout_bal_acc", "holdout_kappa"):
        src[k] = (a.classifier + " applied to " + a.labeled +
                  " rows with split == test (standardize, logit, threshold)")

    # 6. Leave-one-donor-out cross-validation.
    fold = pd.read_csv(os.path.join(a.loo_dir, "loo_cv_per_fold.csv"))
    summ = pd.read_csv(os.path.join(a.loo_dir, "loo_cv_summary.csv")).iloc[0]
    perm = pd.read_csv(os.path.join(a.loo_dir, "permutation_auc.csv"))
    pred = pd.read_csv(os.path.join(a.loo_dir, "loo_cv_predictions.csv"),
                       usecols=["donor_id", "y_true", "y_prob"])
    v["loo_folds"] = len(fold)
    sizes = (fold["n_train"] + fold["n_test"]).unique()
    if len(sizes) != 1:
        raise ValueError("folds do not partition one fixed set of nuclei")
    v["loo_nuclei"] = int(sizes[0])
    v["loo_pred_rows"] = len(pred)
    v["loo_pred_ob"] = int(pred["y_true"].sum())   # 1 = osteoblast
    v["loo_pred_oc"] = int((1 - pred["y_true"]).sum())
    research_donors = sorted(int(re.match(r"^BONE_(\d+)$", d).group(1))
                             for d in fold["held_out_donor"])
    public = sorted(DONOR_PUBLIC_ID[d] for d in research_donors)
    if public != list(range(1, len(fold) + 1)):
        raise ValueError("held-out donors do not map onto public 1..n")
    v["loo_public_donors"] = public
    v["loo_train_donors"] = len(fold) - 1
    v["loo_mean_auc"] = float(summ["mean_auc"])
    v["loo_sd_auc"] = float(summ["std_auc"])
    v["loo_n_perm"] = int(summ["n_perm"])
    v["loo_perm_rows"] = len(perm)
    if v["loo_perm_rows"] != v["loo_n_perm"]:
        raise ValueError("permutation file length disagrees with n_perm")
    v["loo_pooled_auc"] = float(roc_auc_score(pred["y_true"], pred["y_prob"]))
    v["loo_min_fold_auc"] = float(fold["auc"].min())
    v["loo_max_fold_auc"] = float(fold["auc"].max())
    for k in ("loo_folds", "loo_nuclei", "loo_public_donors", "loo_train_donors",
              "loo_min_fold_auc", "loo_max_fold_auc"):
        src[k] = os.path.join(a.loo_dir, "loo_cv_per_fold.csv")
    for k in ("loo_mean_auc", "loo_sd_auc", "loo_n_perm"):
        src[k] = os.path.join(a.loo_dir, "loo_cv_summary.csv")
    src["loo_perm_rows"] = os.path.join(a.loo_dir, "permutation_auc.csv")
    for k in ("loo_pred_rows", "loo_pred_ob", "loo_pred_oc", "loo_pooled_auc"):
        src[k] = os.path.join(a.loo_dir, "loo_cv_predictions.csv") + \
            " (roc_auc_score(y_true, y_prob) over all rows)"

    # Cross-checks between files (structural, no typed expectation).
    checks = {
        "loo set = labeled set (rows)": v["loo_nuclei"] == v["n_nuclei"]
        == v["loo_pred_rows"],
        "loo osteoblasts = labeled osteoblasts": v["loo_pred_ob"] == v["n_ob"],
        "loo folds = labeled donors": v["loo_folds"] == v["n_donors"],
        "count table slides = labeled slides": v["counts_slides"] == v["n_slides"],
        "count table donors = labeled donors": v["counts_donors"] == v["n_donors"],
        "detection slides = labeled slides": v["detection_slides"] == v["n_slides"],
        "predicted slides = labeled slides": v["predicted_slides"] == v["n_slides"],
        "hold-out rows = test nuclei": v["holdout_rows"] == v["test_nuclei"],
    }
    bad = [k for k, ok in checks.items() if not ok]
    if bad:
        raise ValueError("cross-file checks failed: " + "; ".join(bad))
    v["_checks"] = checks
    return v, src


def strings(v):
    """Format every printed number once, so the figure and the report agree."""
    um = lambda x: f"{x:g}"
    return {
        "n_slides": fmt_int(v["n_slides"]),
        "n_donors": fmt_int(v["n_donors"]),
        "n_nuclei": fmt_int(v["n_nuclei"]),
        "n_ob": fmt_int(v["n_ob"]),
        "n_oc": fmt_int(v["n_oc"]),
        "expert_ob": fmt_int(v["expert_ob"]),
        "expert_oc": fmt_int(v["expert_oc"]),
        "expert_total": fmt_int(v["expert_total"]),
        "detections": f"{v['detections'] / 1e6:.2f} million",
        "match_radius": um(v["match_radius_um"]),
        "band": um(v["surface_band_um"]),
        "n_features": {9: "nine"}.get(v["n_features"], str(v["n_features"])),
        "predicted_slides": fmt_int(v["predicted_slides"]),
        **{f"{p}_{k}": fmt_int(v[f"{p}_{k}"])
           for p in ("train", "val", "test") for k in ("slides", "donors")},
        # Partition nucleus counts are printed to the nearest thousand: exact
        # counts per partition, with the deposit's per-slide dot counts, would
        # help match slides to the partitions' donors (key protection).
        **{f"{p}_nuclei": f"about {fmt_int(round(v[f'{p}_nuclei'], -3))}"
           for p in ("train", "val", "test")},
        "loo_folds": fmt_int(v["loo_folds"]),
        "loo_train_donors": fmt_int(v["loo_train_donors"]),
        "loo_nuclei": fmt_int(v["loo_nuclei"]),
        "loo_mean_auc": f"{v['loo_mean_auc']:.2f}",
        "loo_sd_auc": f"{v['loo_sd_auc']:.2f}",
        "loo_pooled_auc": f"{v['loo_pooled_auc']:.2f}",
        "loo_n_perm": fmt_int(v["loo_n_perm"]),
        "holdout_auc": f"{v['holdout_auc']:.2f}",
        "holdout_bal_acc": f"{100 * v['holdout_bal_acc']:.0f}%",
        "holdout_kappa": f"{v['holdout_kappa']:.2f}",
    }


def plural(n_str, one, many):
    return f"{n_str} {one if n_str == '1' else many}"


# ---------------------------------------------------------------------------
# Drawing helpers (axes in mm, y downward)
# ---------------------------------------------------------------------------

class Canvas:
    def __init__(self, fig, ax):
        self.fig, self.ax = fig, ax
        self.boxes = []      # (name, x0, y0, x1, y1)
        self.texts = []      # (name, Text)
        self.markers = []    # Line2D artists drawn inline
        self.segments = []   # arrow and connector segments, for the guard

    def box(self, name, x0, y0, w, h, lines, kind):
        """Box with centred lines. A line is a str or (str, opts dict).

        opts: bold (bool), italic (bool), marker ('OB' | 'OC').
        """
        ax = self.ax
        ax.add_patch(Rectangle((x0, y0), w, h, linewidth=LW_BOX,
                               edgecolor=EDGE, zorder=2,
                               facecolor=FILL_PROCESS if kind == "process"
                               else FILL_DATA))
        self.boxes.append((name, x0, y0, x0 + w, y0 + h))
        n = len(lines)
        cy = y0 + h / 2
        for i, line in enumerate(lines):
            txt, opt = (line, {}) if isinstance(line, str) else line
            y = cy + (i - (n - 1) / 2) * ROW_MM
            self.text(f"{name}:{i}", x0 + w / 2, y, txt, opt)
        return (x0, y0, x0 + w, y0 + h)

    def text(self, name, x, y, txt, opt=None, ha="center", size=PT_BODY,
             rotation=0):
        opt = opt or {}
        t = self.ax.text(x, y, txt, ha=ha, va="center", fontsize=size,
                         fontweight="bold" if opt.get("bold") else "normal",
                         fontstyle="italic" if opt.get("italic") else "normal",
                         color=TEXT, zorder=4, rotation=rotation)
        self.texts.append((name, t))
        if opt.get("marker"):
            self._inline_marker(t, opt["marker"])
        return t

    def _inline_marker(self, t, cell):
        """Put the cell-type marker just left of a centred text, and shift
        the text right by half the marker slot so the pair stays centred."""
        r = self.fig.canvas.get_renderer()
        bb = t.get_window_extent(r).transformed(self.ax.transData.inverted())
        w = abs(bb.x1 - bb.x0)
        slot = 3.2  # mm reserved for the marker and its gap
        x_text, y = t.get_position()
        if t.get_ha() == "left":
            t.set_position((x_text + slot, y))
            mx = x_text + 0.9
        else:
            t.set_position((x_text + slot / 2, y))
            mx = x_text - w / 2 - slot / 2 + 0.9
        st = CELL_STYLE[cell]
        m, = self.ax.plot([mx], [y], marker=st["marker"], linestyle="none",
                          markersize=5.2, markerfacecolor=st["color"],
                          markeredgecolor=CELL_CONTRAST[st["color"]]
                          if st["color"] != CELL_STYLE["OB"]["color"]
                          else st["color"],
                          markeredgewidth=0.8, zorder=5)
        self.markers.append(m)

    def arrow(self, p0, p1, dashed=False, label=None, label_xy=None,
              label_ha="center", name=None):
        if dashed:
            # A dashed FancyArrowPatch dashes the head outline too, which
            # leaves a ragged head; draw a dashed shaft and a solid head.
            dx, dy = p1[0] - p0[0], p1[1] - p0[1]
            ln = (dx * dx + dy * dy) ** 0.5
            hx, hy = p1[0] - dx / ln * 2.0, p1[1] - dy / ln * 2.0
            self.ax.plot([p0[0], hx], [p0[1], hy], color=EDGE,
                         linewidth=LW_ARROW, linestyle=DASH, zorder=3,
                         dash_capstyle="butt")
            a = FancyArrowPatch((hx, hy), p1, arrowstyle="-|>",
                                mutation_scale=7, linewidth=LW_ARROW,
                                color=EDGE, zorder=3, shrinkA=0, shrinkB=0,
                                joinstyle="miter", capstyle="butt")
        else:
            a = FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=7,
                                linewidth=LW_ARROW, color=EDGE, zorder=3,
                                shrinkA=0, shrinkB=0,
                                joinstyle="miter", capstyle="butt")
        self.ax.add_patch(a)
        self.segments.append((p0, p1))
        if label:
            lx, ly = label_xy if label_xy else ((p0[0] + p1[0]) / 2,
                                                (p0[1] + p1[1]) / 2 - 2.0)
            self.text(name or f"arrow:{label}", lx, ly, label,
                      {"italic": True}, ha=label_ha)
        return a

    def line(self, pts, dashed=False):
        xs, ys = zip(*pts)
        self.segments.extend(zip(pts[:-1], pts[1:]))
        self.ax.plot(xs, ys, color=EDGE, linewidth=LW_ARROW, zorder=3,
                     linestyle=DASH if dashed else "-",
                     solid_capstyle="butt", solid_joinstyle="miter")


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------

EDGE_PAD_MM = 0.4  # more than half of the widest box stroke (0.9 pt = 0.32 mm)


def draw(v, s):
    W = FINAL_WIDTH_MM
    H = 210.0
    fig = plt.figure(figsize=(FINAL_WIDTH_IN, H / MM_PER_INCH))
    ax = fig.add_axes([0, 0, 1, 1])
    # Boxes in the outer columns start at x = 0 or end at x = W. Without a
    # margin the canvas edge clips half of their border stroke, so those
    # borders look thinner than the rest.
    # A small margin on both sides keeps every stroke whole.
    pad = EDGE_PAD_MM
    ax.set_xlim(-pad, W + pad)
    ax.set_ylim(H, 0)
    ax.axis("off")
    c = Canvas(fig, ax)
    fig.canvas.draw()  # a renderer for the inline-marker measurements

    # ---- top band: four columns, two rows ------------------------------
    cw, gap = 37.0, (W - 4 * 37.0) / 3          # 37 mm boxes, 14 mm gaps
    col = [i * (cw + gap) for i in range(4)]
    r1y, r1h = 1.0, 15.0
    r2y, r2h = 25.0, 21.0

    c.box("wsi", col[0], r1y, cw, r1h,
          [("Whole-slide images", {"bold": True}),
           "H&E, " + plural(s["n_slides"], "slide", "slides") + ",",
           plural(s["n_donors"], "donor", "donors")], "data")
    c.box("seg", col[1], r1y, cw, r1h,
          [("Step 2", {"bold": True}), "Bone segmentation",
           "bone-matrix mask"], "process")
    c.box("det", col[2], r1y, cw, r1h,
          [("Step 3", {"bold": True}), "HoVer-Net detection",
           s["detections"] + " nuclei"], "process")
    c.box("ann", col[1], r2y, cw, r2h,
          [("Expert dot annotations", {"bold": True}),
           (s["expert_ob"] + " osteoblasts", {"marker": "OB"}),
           (s["expert_oc"] + " osteocytes", {"marker": "OC"}),
           s["expert_total"] + " in total"], "data")
    c.box("match", col[2], r2y, cw, r2h,
          [("Matching", {"bold": True}), "nearest expert dot",
           f"within {s['match_radius']} \u00b5m;",
           "unmatched excluded"], "process")
    c.box("feat", col[3], r2y, cw, r2h,
          [("Feature extraction", {"bold": True}),
           f"{s['n_features']} features:", "bone-surface distance,",
           "morphology, H&E stain"], "process")

    y1 = r1y + r1h / 2
    y2 = r2y + r2h / 2
    c.arrow((col[0] + cw, y1), (col[1], y1), label="segment",
            label_xy=(col[0] + cw + gap / 2, y1 - 2.4))
    c.arrow((col[1] + cw, y1), (col[2], y1), label="detect",
            label_xy=(col[1] + cw + gap / 2, y1 - 2.4))
    c.arrow((col[2] + cw / 2, r1y + r1h), (col[2] + cw / 2, r2y),
            label="match", label_xy=(col[2] + cw / 2 + 1.5, (r1y + r1h + r2y) / 2),
            label_ha="left")
    c.arrow((col[1] + cw, y2), (col[2], y2), label="label",
            label_xy=(col[1] + cw + gap / 2, y2 - 2.4))
    c.arrow((col[2] + cw, y2), (col[3], y2), label="describe",
            label_xy=(col[2] + cw + gap / 2, y2 - 2.4))

    # Pooled set of ground-truth-matched nuclei: the one set both panels use.
    jy, jh = 54.0, 15.0
    jx0, jx1 = 14.0, col[3] + cw
    c.box("pool", jx0, jy, jx1 - jx0, jh,
          [("Ground-truth-matched nuclei, all donors", {"bold": True}),
           f"{s['n_nuclei']} nuclei in {s['n_slides']} slides", ""],
          "data")
    jmid, y3 = (jx0 + jx1) / 2, jy + jh / 2 + ROW_MM
    c.text("pool:ob", jmid - 20.0, y3, s["n_ob"] + " osteoblasts",
           {"marker": "OB"})
    c.text("pool:oc", jmid + 20.0, y3, s["n_oc"] + " osteocytes",
           {"marker": "OC"})
    fx = col[3] + cw / 2
    c.arrow((fx, r2y + r2h), (fx, jy), label="pool",
            label_xy=(fx + 1.5, (r2y + r2h + jy) / 2), label_ha="left")

    # ---- panel A: fixed donor-level split -----------------------------
    ax_left, ax_right = 0.0, 106.0
    head_y = 80.0
    c.text("letter:A", 0.0, head_y, "A", {"bold": True}, ha="left",
           size=PT_LETTER)
    ax_mid = (ax_left + ax_right) / 2 + 3
    c.text("head:A", ax_mid, head_y, "Fixed donor-level split (released classifier)",
           {"bold": True}, size=PT_HEAD)
    c.arrow((ax_mid, jy + jh), (ax_mid, head_y - 2.6), label="split by donor",
            label_xy=(ax_mid + 1.5, (jy + jh + head_y - 2.6) / 2),
            label_ha="left")

    bw, bgap = 33.0, (ax_right - ax_left - 3 * 33.0) / 2
    bx = [ax_left + i * (bw + bgap) for i in range(3)]
    by, bh = 89.0, 24.0
    bus_y = head_y + 4.0
    c.line([(bx[0] + bw / 2, bus_y), (bx[2] + bw / 2, bus_y)])
    c.line([(ax_mid, head_y + 2.6), (ax_mid, bus_y)])
    for x in bx:
        c.arrow((x + bw / 2, bus_y), (x + bw / 2, by))

    c.box("train", bx[0], by, bw, bh,
          [("Training", {"bold": True}),
           plural(s["train_donors"], "donor", "donors"),
           plural(s["train_slides"], "slide", "slides"),
           s["train_nuclei"] + " nuclei"], "data")
    c.box("val", bx[1], by, bw, bh,
          [("Validation", {"bold": True}),
           plural(s["val_donors"], "donor", "donors"),
           plural(s["val_slides"], "slide", "slides"),
           s["val_nuclei"] + " nuclei",
           ("not used for fitting", {"italic": True})], "data")
    c.box("test", bx[2], by, bw, bh,
          [("Hold-out test", {"bold": True}),
           plural(s["test_donors"], "donor", "donors"),
           plural(s["test_slides"], "slide", "slides"),
           s["test_nuclei"] + " nuclei"], "data")

    fy, fh = 122.0, 12.0
    c.box("fit", bx[0], fy, bw, fh,
          [("Logistic regression", {"bold": True}),
           f"{s['n_features']} features"], "process")
    my, mh = 143.0, 12.0
    c.box("model", bx[0], my, bw, mh,
          [("Released classifier", {"bold": True}), "fitted coefficients"], "data")
    # Hold-out evaluation: predictions of the released classifier scored against
    # the test donors' expert labels, with the model's hold-out metrics
    # Taller and 6 mm wider to the left than the
    # partition boxes so five lines fit; the "predict" arrow still enters
    # it at the model's mid-height.
    ew, ey, eh = bw + 6.0, 130.0, 26.0
    ex = bx[2] + bw - ew
    c.box("eval", ex, ey, ew, eh,
          [("Hold-out evaluation", {"bold": True}),
           "predictions scored",
           "against expert labels",
           f"AUC {s['holdout_auc']}, κ {s['holdout_kappa']}",
           f"balanced accuracy {s['holdout_bal_acc']}"],
          "process")
    cx0 = bx[0] + bw / 2
    c.arrow((cx0, by + bh), (cx0, fy), label="fit",
            label_xy=(cx0 + 1.5, (by + bh + fy) / 2), label_ha="left")
    c.arrow((cx0, fy + fh), (cx0, my), label="save",
            label_xy=(cx0 + 1.5, (fy + fh + my) / 2), label_ha="left")
    tx = bx[2] + bw / 2
    c.arrow((tx, by + bh), (tx, ey), dashed=True, label="evaluate",
            label_xy=(tx + 1.5, (by + bh + ey) / 2), label_ha="left")
    c.arrow((bx[0] + bw, my + mh / 2), (ex, my + mh / 2), dashed=True,
            label="predict",
            label_xy=((bx[0] + bw + ex) / 2, my + mh / 2 - 2.4))

    ky, kh = 166.0, 16.0
    kw = 64.0
    c.box("apply", bx[0], ky, kw, kh,
          [("Classification of every slide", {"bold": True}),
           plural(s["predicted_slides"], "slide", "slides") + ", all donors",
           f"nuclei in bone or \u2264 {s['band']} \u00b5m into marrow"], "process")
    ow = ax_right - (bx[0] + kw + 12.0)
    ox = ax_right - ow
    c.box("out", ox, ky, ow, kh,
          [("Per-slide counts", {"bold": True}),
           ("osteoblasts", {"marker": "OB"}),
           ("osteocytes", {"marker": "OC"})], "data")
    c.arrow((cx0, my + mh), (cx0, ky), dashed=True, label="apply",
            label_xy=(cx0 + 1.5, (my + mh + ky) / 2), label_ha="left")
    c.arrow((bx[0] + kw, ky + kh / 2), (ox, ky + kh / 2), dashed=True,
            label="count", label_xy=((bx[0] + kw + ox) / 2, ky + kh / 2 - 2.4))

    # ---- panel B: leave-one-donor-out cross-validation -----------------
    bl, br = 118.0, W
    c.text("letter:B", bl, head_y, "B", {"bold": True}, ha="left",
           size=PT_LETTER)
    bmid = (bl + br) / 2 + 3
    c.text("head:B", bmid, head_y, "Leave-one-donor-out cross-validation",
           {"bold": True}, size=PT_HEAD)

    n = v["loo_folds"]
    cell = 3.0
    gx0 = bmid - n * cell / 2
    gy0 = 89.0
    c.arrow((bmid, jy + jh), (bmid, head_y - 2.6), label="all donors",
            label_xy=(bmid + 1.5, (jy + jh + head_y - 2.6) / 2), label_ha="left")
    for fold in range(n):          # row = fold; test donor of fold k is k
        for d in range(n):
            ax.add_patch(Rectangle((gx0 + d * cell, gy0 + fold * cell), cell,
                                   cell, facecolor=GRID_TEST if d == fold
                                   else GRID_TRAIN, edgecolor="#FFFFFF",
                                   linewidth=0.5, zorder=2))
    ax.add_patch(Rectangle((gx0, gy0), n * cell, n * cell, fill=False,
                           edgecolor=EDGE, linewidth=LW_BOX, zorder=3))
    c.boxes.append(("grid", gx0, gy0, gx0 + n * cell, gy0 + n * cell))
    pub = v["loo_public_donors"]
    ticks = [t for t in (1, 5, 10, 15) if t in pub] if n == 15 else [1, n]
    for t in ticks:
        c.text(f"xt:{t}", gx0 + (t - 0.5) * cell, gy0 + n * cell + 2.6, str(t))
        c.text(f"yt:{t}", gx0 - 2.2, gy0 + (t - 0.5) * cell, str(t), ha="right")
    c.text("xlab", gx0 + n * cell / 2, gy0 + n * cell + 6.6, "Donor")
    c.text("ylab", gx0 - 8.4, gy0 + n * cell / 2, "Fold", rotation=90)
    c.arrow((bmid, head_y + 2.6), (bmid, gy0))

    # key of the grid, below it on the left; the arrow to the fit box runs
    # down the right, between the ticks 10 and 15
    gky = gy0 + n * cell + 11.0
    kx = gx0 - 7.0
    n_test = fmt_int(v["loo_folds"] - v["loo_train_donors"])
    for i, (fc, lab) in enumerate(
            ((GRID_TRAIN, plural(s["loo_train_donors"], "training donor",
                                 "training donors")),
             (GRID_TEST, plural(n_test, "test donor", "test donors")))):
        yy = gky + i * 4.6
        ax.add_patch(Rectangle((kx, yy - 1.5), 3.0, 3.0, facecolor=fc,
                               edgecolor=EDGE, linewidth=0.4, zorder=2))
        c.text(f"gkey:{i}", kx + 4.5, yy, lab, ha="left")

    pw = 60.0
    px0 = bmid - pw / 2
    pfy, pfh = gky + 4.6 + 5.0, 12.0
    ax_x = gx0 + 12.0 * cell + 0.5
    c.arrow((ax_x, gy0 + n * cell), (ax_x, pfy))
    c.box("lfit", px0, pfy, pw, pfh,
          [("Logistic regression, each fold", {"bold": True}),
           f"fit on {s['loo_train_donors']} donors, {s['loo_folds']} times"],
          "process")
    ry, rh = pfy + pfh + 9.0, 25.0
    c.box("lres", px0, ry, pw, rh,
          [("Out-of-fold predictions", {"bold": True}),
           f"{s['loo_nuclei']} nuclei, {s['n_donors']} donors",
           f"mean per-fold AUC {s['loo_mean_auc']} \u00b1 {s['loo_sd_auc']}",
           f"pooled AUC {s['loo_pooled_auc']}",
           f"{s['loo_n_perm']}-permutation test"], "data")
    c.arrow((bmid, pfy + pfh), (bmid, ry), dashed=True,
            label="predict the test donor",
            label_xy=(bmid + 1.5, (pfy + pfh + ry) / 2), label_ha="left")

    # ---- key ----------------------------------------------------------
    key_y = H - 5.0
    x = 2.0
    ax.add_patch(Rectangle((x, key_y - 2.0), 6.0, 4.0, facecolor=FILL_PROCESS,
                           edgecolor=EDGE, linewidth=LW_BOX))
    c.text("key:process", x + 7.5, key_y, "process", ha="left")
    x += 26.0
    ax.add_patch(Rectangle((x, key_y - 2.0), 6.0, 4.0, facecolor=FILL_DATA,
                           edgecolor=EDGE, linewidth=LW_BOX))
    c.text("key:data", x + 7.5, key_y, "data", ha="left")
    x += 22.0
    c.arrow((x, key_y), (x + 10.0, key_y))
    c.text("key:train", x + 11.5, key_y, "training path", ha="left")
    x += 38.0
    c.arrow((x, key_y), (x + 10.0, key_y), dashed=True)
    c.text("key:infer", x + 11.5, key_y, "inference path", ha="left")
    x += 40.0
    c.text("key:ob", x, key_y, "osteoblast", {"marker": "OB"}, ha="left")
    c.text("key:oc", x + 25.0, key_y, "osteocyte", {"marker": "OC"}, ha="left")
    return fig, c, H


def check_layout(fig, c):
    """Text inside its box, no two texts overlapping, no text over a box it
    does not belong to, everything on the canvas, font floor."""
    r = fig.canvas.get_renderer()
    inv = c.ax.transData.inverted()
    bbs = []
    problems = []
    for name, t in c.texts:
        bb = t.get_window_extent(r).transformed(inv)
        x0, x1 = sorted((bb.x0, bb.x1))
        y0, y1 = sorted((bb.y0, bb.y1))
        bbs.append((name, x0, y0, x1, y1))
        if t.get_fontsize() < MIN_TEXT_PT:
            problems.append(f"{name}: {t.get_fontsize()} pt < floor")
        if x0 < 0 or x1 > FINAL_WIDTH_MM or y0 < 0:
            problems.append(f"{name}: off canvas")
    for m in c.markers:
        bb = m.get_window_extent(r).transformed(inv)
        x0, x1 = sorted((bb.x0, bb.x1))
        y0, y1 = sorted((bb.y0, bb.y1))
        bbs.append(("marker", x0, y0, x1, y1))
    boxes = {b[0]: b[1:] for b in c.boxes}
    for name, x0, y0, x1, y1 in bbs:
        owner = name.split(":")[0]
        if owner in boxes:
            bx0, by0, bx1, by1 = boxes[owner]
            if x0 < bx0 + 0.5 or x1 > bx1 - 0.5 or y0 < by0 or y1 > by1:
                problems.append(f"{name}: text outside its box")
        else:
            for bname, (bx0, by0, bx1, by1) in boxes.items():
                if name == "marker":
                    continue
                if x0 < bx1 and x1 > bx0 and y0 < by1 and y1 > by0:
                    problems.append(f"{name}: text over box {bname}")
    for i in range(len(bbs)):
        for j in range(i + 1, len(bbs)):
            a, b = bbs[i], bbs[j]
            if a[1] < b[3] and a[3] > b[1] and a[2] < b[4] and a[4] > b[2]:
                problems.append(f"overlap: {a[0]} / {b[0]}")
    # No arrow or connector may cross a text or marker (0.3 mm clearance).
    for (x0s, y0s), (x1s, y1s) in c.segments:
        for k in range(201):
            f = k / 200
            px, py = x0s + f * (x1s - x0s), y0s + f * (y1s - y0s)
            for name, x0, y0, x1, y1 in bbs:
                if x0 - 0.3 < px < x1 + 0.3 and y0 - 0.3 < py < y1 + 0.3:
                    problems.append(f"line crosses {name} at ({px:.1f}, {py:.1f})")
                    break
            else:
                continue
            break
    return problems


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for k, h in DATA_INPUTS.items():
        p.add_argument("--" + k.replace("_", "-"), dest=k, required=True, help=h)
    for k, d in DEFAULTS.items():
        p.add_argument("--" + k.replace("_", "-"), dest=k, default=d)
    p.add_argument("--output", default=os.path.join(
        _REPO, "paper/figures", "rendered", "figS1_training_workflow.png"))
    p.add_argument("--values-json", default=None,
                   help="write the numbers read and their sources here")
    a = p.parse_args()

    sys.stdout.reconfigure(encoding="utf-8")
    apply_rc_params()
    v, src = read_values(a)
    s = strings(v)
    fig, c, H = draw(v, s)
    fig.canvas.draw()
    problems = check_layout(fig, c)
    if problems:
        for pr in problems:
            print("LAYOUT:", pr)
        raise SystemExit("layout guard failed; nothing exported")
    info = save_exact(fig, a.output)
    plt.close(fig)

    drawn = sorted({t.get_text() for _, t in c.texts})
    print("FONT", resolved_font())
    print("EXPORT", json.dumps({k: (list(x) if isinstance(x, tuple) else x)
                                for k, x in info.items()}))
    print("HEIGHT_MM", H)
    print("VALUES")
    for k in sorted(v):
        if k.startswith("_"):
            continue
        print(f"  {k} = {v[k]}    <- {src.get(k, '')}")
    print("CHECKS", json.dumps(v["_checks"]))
    print("STRINGS", json.dumps(s, ensure_ascii=False))
    print("DRAWN", json.dumps(drawn, ensure_ascii=False))
    if a.values_json:
        out = {k: x for k, x in v.items() if not k.startswith("_")}
        with open(a.values_json, "w", encoding="utf-8") as f:
            json.dump({"values": out, "sources": src, "strings": s,
                       "checks": v["_checks"], "drawn": drawn}, f, indent=1,
                      ensure_ascii=False)


if __name__ == "__main__":
    main()
