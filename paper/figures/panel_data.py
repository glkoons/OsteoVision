"""Panel data for the OsteoVision figures, computed from a pipeline run's own outputs.

Why this script exists
----------------------
The manuscript's data figures (Figures 2 to 5 and Supplementary Figures S2,
S3) are drawn from CSV files, one per panel. This script writes
those CSV files, one tidy file per panel, from the files the OsteoVision
pipeline itself writes. Anyone who runs the pipeline on their own slides can
therefore regenerate every data panel from their own results
(``panel_schema.md`` beside this script gives the columns).

It also writes ``VALUES.json``: every number that figure text needs (AUCs,
rate ratios with confidence intervals, p-values, medians, counts), already
formatted as the figure prints it. No plotting code should ever type a result.

Nothing about the OsteoVision cohort is built in. The number of slides,
donors, sexes, bands, GPUs and histogram ranges are read from the inputs. The
fixed design choices of the published figures are documented parameters with
the published values as defaults (``DEFAULTS`` below).

Statistics come from the pipeline, not from this script. The rate ratios of
Figure 4 (annotation) and Figure 5 (forest plots) are fitted by
``pipeline/step6_statistics/step6_gee.py`` (``prepare_long_format``,
``run_all_models``, ``run_gee_model``, ``compute_rate_ratios``) and
``pipeline/step6_statistics/step6_utils.py`` (``gee_comparison``). The
cross-validated AUCs are read from the files ``paper/analyses/step6_loo_cv.py``
wrote. The classifier coefficients are read through
``pipeline/step5_classification/model_io.load_classifier_parameters``.

Inputs (default layout under ``--pipeline-root``; every file has its own flag)
-----------------------------------------------------------------------------
=====================  ==========================================================
flag                   default path under ``--pipeline-root``
=====================  ==========================================================
``--eval-csv``         ``step4/evaluation/hovernet_eval_FILTERED_QC1pass.csv``
``--counts-csv``       ``step6/cell_counts_compiled.csv``
``--predicted-counts`` ``step5_predictions/predicted_cell_counts.csv``
``--loo-main-dir``     ``step6/loo_cv_9feature/`` (``loo_cv_predictions.csv``,
                       ``loo_cv_per_fold.csv``, ``permutation_auc.csv``,
                       ``loo_cv_summary.csv``; each also has its own flag)
``--loo-ref-dir``      ``step6/loo_cv_4feature/`` (predictions and per-fold)
``--timing-csv``       ``step3/timing_original_hovernet.csv`` (optional)
``--classifier-params`` the shipped
                       ``pipeline/step5_classification/model/classifier_parameters.yaml``
=====================  ==========================================================

``--donor-csv`` is required: the donor table the pipeline already requires
(columns ``slide_id`` and ``donor_id``, plus ``sex``, ``age`` and
``block_id`` for the sex and age panels; layout of
``pipeline/step6_statistics/donor_metadata.csv``). It is read at run time and
never copied into an output. If it has no ``sex`` column, Figures 4 and 5 are
skipped; without ``age``, Figure 5 and the Figure 4 rate-ratio annotation are
skipped. Nothing is filled in.

A panel whose input file is absent is skipped with a message (``--strict``
turns a skip into an error). ``VALUES.json`` lists every skipped panel and
why.

Identifiers
-----------
No current panel prints slide IDs; ``--slide-label-csv`` (columns
``old_name``, ``new_name``) is still accepted and validated.
Donor labels are ``Donor n``; by default (``--donor-labels rank``) n runs
1 to N over the donor table's donors in natural order, so no donor ID of the
input is ever printed. Every file written is scanned for the OsteoVision
research-identifier patterns and the run stops if one is found.

Usage
-----
    python paper/figures/panel_data.py \\
        --pipeline-root /path/to/output \\
        --donor-csv /path/to/donor_metadata.csv \\
        --out-dir /path/to/output/figure_data

Exit code 0 when every requested panel was written or skipped for a stated
reason; 1 on an inconsistent input or (with ``--strict``) a skipped panel.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import re
import sys
import warnings
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

log = logging.getLogger("panel_data")


# ---------------------------------------------------------------------------
# Repository modules (found whether this file sits in the repository or in an
# overlay folder placed before the repository on PYTHONPATH)
# ---------------------------------------------------------------------------

def _repo_root() -> Path:
    """Return the repository root that holds ``pipeline/slide_exclusion.py``."""
    here = Path(__file__).resolve().parents[2]
    candidates = [here] + [Path(p) for p in sys.path if p]
    for c in candidates:
        if (c / "pipeline" / "slide_exclusion.py").is_file():
            return c.resolve()
    raise SystemExit("Cannot find the OsteoVision repository (pipeline/slide_exclusion.py).")


REPO = _repo_root()
for _sub in ("pipeline", "pipeline/step6_statistics", "pipeline/step5_classification",
             str(Path("paper/analyses/_donor_table.py").parent)):
    _p = str(REPO / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

import slide_exclusion  # noqa: E402
import step6_gee  # noqa: E402
import step6_utils  # noqa: E402
import model_io  # noqa: E402
from _donor_table import load_donor_table  # noqa: E402


# ---------------------------------------------------------------------------
# Documented defaults: the design choices of the published figures
# ---------------------------------------------------------------------------

DEFAULTS = {
    # Figure 2B: histogram bins 0.05 wide, centered on multiples of 0.05; the
    # range spans the data.
    "hist_bin_width": 0.05,
    # Figures 3A and S3: ROC vertices from sklearn roc_curve
    # (drop_intermediate=True), thinned by Ramer-Douglas-Peucker with this
    # tolerance in ROC units. 1e-4 reproduces the published panel tables.
    # rdp_fold is kept for command-line compatibility; Figure 3B no longer
    # writes per-fold curves.
    "rdp_pooled": 1e-4,
    "rdp_fold": 5e-4,
    # Figure 3C: permutation-null bins 0.001 wide on multiples of 0.001.
    "perm_bin_width": 0.001,
    # Figure 4 annotation: significance marker threshold.
    "alpha": 0.05,
    # Model labels for the two cross-validation runs (Figure S3).
    "main_label": "9-feature",
    "ref_label": "4-feature",
}

# Figure 4: panel A osteoblasts, panel B osteocytes (each point is one
# donor's pooled density, summed dots over summed bone area; group lines are
# medians of the donor points).
FIG4_CELLS = (("A", "Osteoblasts", "Osteoblast", "OsteoblastDensityBySex"),
              ("B", "Osteocytes", "Osteocyte", "OsteocyteDensityBySex"))
GEE_CELLS = ["Osteocytes", "Osteoblasts"]

# Figure 3D: display labels of the shipped feature names. An unknown feature is shown under its own name.
FEATURE_LABELS = {
    "H_mean": "Hematoxylin intensity (mean)",
    "E_std": "Eosin intensity (SD)",
    "bone_surface_dist_um": "Distance to bone surface (µm)",
    "HE_ratio": "Hematoxylin:eosin ratio",
    "E_mean": "Eosin intensity (mean)",
    "H_std": "Hematoxylin intensity (SD)",
    "area_px2": "Nuclear area",
    "circularity": "Circularity",
    "bbox_eccentricity": "Bounding-box aspect ratio",
}

DEFAULT_LAYOUT = {
    "eval_csv": "step4/evaluation/hovernet_eval_FILTERED_QC1pass.csv",
    "counts_csv": "step6/cell_counts_compiled.csv",
    "predicted_counts": "step5_predictions/predicted_cell_counts.csv",
    "loo_main_dir": "step6/loo_cv_9feature",
    "loo_ref_dir": "step6/loo_cv_4feature",
    "timing_csv": "step3/timing_original_hovernet.csv",
}
LOO_FILES = {"predictions": "loo_cv_predictions.csv", "per_fold": "loo_cv_per_fold.csv",
             "permutation": "permutation_auc.csv", "summary": "loo_cv_summary.csv"}

PANELS = ["Fig2A", "Fig2B", "Fig3A", "Fig3B", "Fig3C", "Fig3D", "Fig4A", "Fig4B",
          "Fig5A", "Fig5B", "S3", "S2"]
# Made only when asked for (--panels S5 with --s5-features-csv): its input is
# a per-slide feature table, not a pipeline output.
OPTIONAL_PANELS = ["S5"]
FILE_STEM = {
    "Fig2A": ["Fig2A_DetectionPRF"], "Fig2B": ["Fig2B_PerSlideF1"],
    "Fig3A": ["Fig3A_ROC"], "Fig3B": ["Fig3B_PerFoldROC"],
    "Fig3C": ["Fig3C_PermNull", "Fig3C_PermNull_raw"], "Fig3D": ["Fig3D_SignedCoef"],
    "Fig4A": ["Fig4A_OsteoblastDensityBySex"], "Fig4B": ["Fig4B_OsteocyteDensityBySex"],
    "Fig5A": ["Fig5A_SexForest"], "Fig5B": ["Fig5B_AgeForest"],
    "S3": ["FigS3_ROC"], "S2": ["FigS2_GPUtiming"],
}  # the optional S5 writes FigS5_OsteocyteHematoxylin_<tag>.csv

# No panel writes a per-donor result (slide-to-donor key protection,
# 2026-11-26): Figure 3B carries the pointwise mean and SD of the per-fold
# ROC curves, and the per-donor AUC panels are gone.
FIG3B_GRID = 101   # false-positive-rate grid for the per-fold mean curve (0 to 1 in 0.01)

# OsteoVision research-identifier patterns (the de-identification rule that
# the release leak gate also enforces). Any hit in a written file stops the run.
FORBIDDEN = [re.compile(r"BONE_\d+_[FM]\d+"), re.compile(r"_[FM]\d{2}_"),
             re.compile(r"\b[FM]\d{2}\b"), re.compile(r"\bBONE_\d{1,3}\b")]


class Skip(Exception):
    """A panel cannot be made from the inputs given; the message says why."""


class InputError(Exception):
    """An input is inconsistent; the run stops."""


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def fmt(v: float, d: int) -> str:
    """Fixed-point text with d decimals; NaN becomes an empty cell."""
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return ""
    return f"{v:.{d}f}"


def sha256(path: Path) -> str:
    """Hex SHA-256 of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def natural_key(s: str):
    """Sort key that orders embedded numbers numerically (2 before 11)."""
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", str(s))]


def rdp(pts: np.ndarray, eps: float) -> np.ndarray:
    """Ramer-Douglas-Peucker keep-mask (perpendicular distance to the chord)."""
    keep = np.zeros(len(pts), bool)
    keep[0] = keep[-1] = True
    stack = [(0, len(pts) - 1)]
    while stack:
        a, b = stack.pop()
        if b <= a + 1:
            continue
        A, B = pts[a], pts[b]
        v = B - A
        L = np.hypot(*v)
        w = pts[a + 1:b] - A
        d = np.abs(v[0] * w[:, 1] - v[1] * w[:, 0]) / L
        i = int(np.argmax(d))
        if d[i] > eps:
            m = a + 1 + i
            keep[m] = True
            stack += [(a, m), (m, b)]
    return keep


def roc_table(y, p, eps: float) -> Tuple[np.ndarray, int]:
    """ROC vertices: roc_curve(drop_intermediate=True), RDP-thinned, 6 decimals.

    Returns:
        (vertices as an (n, 2) array of FPR, TPR; vertex count before thinning).
    """
    fpr, tpr, _ = roc_curve(y, p, drop_intermediate=True)
    pts = np.c_[fpr, tpr]
    return np.round(pts[rdp(pts, eps)], 6), len(fpr)


def edges_on_grid(lo: float, hi: float, width: float, centered: bool) -> np.ndarray:
    """Histogram edges on a fixed grid that spans [lo, hi].

    ``centered``: bins centered on multiples of ``width``; otherwise bins start
    on multiples of ``width``.
    """
    if centered:
        k0, k1 = math.floor(lo / width + 0.5), math.floor(hi / width + 0.5)
        return np.array([(k - 0.5) * width for k in range(k0, k1 + 2)])
    k0, k1 = math.floor(lo / width), math.floor(hi / width)
    return np.array([round(k * width, 12) for k in range(k0, k1 + 2)])


def csv_cell(s: str) -> str:
    """Refuse a header or label that would break the comma layout."""
    if any(c in s for c in ',"\n'):
        raise InputError(f"label {s!r} contains a comma, quote or line break")
    return s


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

class Inputs:
    """Resolved input paths, the donor table, the exclusion list and labels."""

    def __init__(self, ns: argparse.Namespace):
        root = Path(ns.pipeline_root) if ns.pipeline_root else None

        def pick(flag_value, key):
            if flag_value:
                return Path(flag_value)
            return root / DEFAULT_LAYOUT[key] if root else None

        self.eval_csv = pick(ns.eval_csv, "eval_csv")
        self.counts_csv = pick(ns.counts_csv, "counts_csv")
        self.predicted_counts = pick(ns.predicted_counts, "predicted_counts")
        self.timing_csv = pick(ns.timing_csv, "timing_csv")
        self.s5_features_csv = Path(ns.s5_features_csv) if ns.s5_features_csv else None
        self.s5_slide = ns.s5_slide
        self.classifier_params = Path(ns.classifier_params) if ns.classifier_params else model_io.DEFAULT_PARAMETER_PATH
        self.classifier_coefficients_csv = Path(ns.classifier_coefficients_csv) if ns.classifier_coefficients_csv else None
        self.loo = {}
        for run in ("main", "ref"):
            d = getattr(ns, f"loo_{run}_dir")
            base = Path(d) if d else (root / DEFAULT_LAYOUT[f"loo_{run}_dir"] if root else None)
            for k, fname in LOO_FILES.items():
                v = getattr(ns, f"loo_{run}_{k}", None)
                self.loo[(run, k)] = Path(v) if v else (base / fname if base else None)
        self.used: Dict[str, Path] = {}
        self.exclusion = slide_exclusion.load_exclusion(ns.excluded_slides, ns.slide_id_mapping_csv)
        self.exclusion_log: Dict[str, dict] = {}

        # Donor table: slide -> donor (validated by the pipeline helper), plus
        # the metadata columns with the dtypes pandas infers (as the pipeline's
        # own load_cell_data reads cell_counts_compiled.csv).
        self.donor_csv = Path(ns.donor_csv)
        self.slide2donor = load_donor_table(self.donor_csv)
        meta = pd.read_csv(self.donor_csv, dtype={"slide_id": str})
        meta["slide_id"] = meta["slide_id"].str.strip()
        meta = meta.dropna(subset=["slide_id"]).drop_duplicates("slide_id")
        self.meta = meta
        self.has_sex = "sex" in meta.columns
        self.has_age = "age" in meta.columns
        self.has_block = "block_id" in meta.columns
        self.used["donor_csv"] = self.donor_csv
        self.donor_label = self._donor_labels(ns)
        self.slide_label = self._slide_labels(ns.slide_label_csv)

    # -- labels ------------------------------------------------------------
    def _donor_labels(self, ns) -> Dict[str, str]:
        donors = sorted(set(self.slide2donor.values()), key=natural_key)
        if ns.donor_label_csv:
            t = pd.read_csv(ns.donor_label_csv, dtype=str)
            if not {"donor_id", "donor_label"} <= set(t.columns):
                raise InputError("--donor-label-csv needs the columns donor_id and donor_label")
            m = dict(zip(t["donor_id"].str.strip(), t["donor_label"].str.strip()))
            missing = [d for d in donors if d not in m]
            if missing:
                raise InputError(f"--donor-label-csv lacks {len(missing)} donor(s) of the donor table")
            return {d: m[d] for d in donors}
        if ns.donor_labels == "identity":
            return {d: d for d in donors}
        return {d: str(i + 1) for i, d in enumerate(donors)}

    def _slide_labels(self, path) -> Optional[Dict[str, str]]:
        if not path:
            return None
        t = pd.read_csv(path, dtype=str, encoding="utf-8-sig")
        if not {"old_name", "new_name"} <= set(t.columns):
            raise InputError("--slide-label-csv needs the columns old_name and new_name")
        self.used["slide_label_csv"] = Path(path)
        return dict(zip(t["old_name"].str.strip(), t["new_name"].str.strip()))

    def label_slide(self, s: str) -> str:
        if self.slide_label is None:
            return s
        if s in self.slide_label:
            return self.slide_label[s]
        if s in set(self.slide_label.values()):
            return s
        raise InputError("a slide of the input is not in --slide-label-csv")

    # -- reading -----------------------------------------------------------
    def need(self, name: str, path: Optional[Path]) -> Path:
        if path is None:
            raise Skip(f"no path for {name} (give --pipeline-root or its own flag)")
        if not path.is_file():
            raise Skip(f"{name} not found: {path}")
        self.used[name] = path
        return path

    def filter(self, df: pd.DataFrame, name: str, col: str = "slide_id") -> pd.DataFrame:
        if col in df.columns:
            df = df.assign(**{col: df[col].astype(str).str.strip()})
        out, info = slide_exclusion.filter_frame(self.exclusion, df, f"panel_data ({name})",
                                                 id_col=col, require="all_or_none")
        self.exclusion_log[name] = {k: info[k] for k in ("slides_in", "slides_out", "rows_in", "rows_out", "excluded")}
        return out


# ---------------------------------------------------------------------------
# Shared tables (each read once)
# ---------------------------------------------------------------------------

class Data:
    """Lazily read and checked tables shared by several panels."""

    def __init__(self, inp: Inputs, opt: dict):
        self.inp = inp
        self.opt = opt
        self._cache = {}

    def _get(self, key, fn):
        if key not in self._cache:
            try:
                self._cache[key] = ("ok", fn())
            except Skip as e:
                self._cache[key] = ("skip", str(e))
        status, val = self._cache[key]
        if status == "skip":
            raise Skip(val)
        return val

    def eval(self) -> pd.DataFrame:
        def load():
            p = self.inp.need("eval_csv", self.inp.eval_csv)
            ev = step6_utils.load_step4_eval(p)
            if "qc1_exclude" in ev.columns:
                n = int(ev["qc1_exclude"].astype(bool).sum())
                if n:
                    raise InputError(f"eval_csv has {n} QC1-excluded slide(s); give the "
                                     "hovernet_eval_FILTERED_QC1pass.csv file")
            return self.inp.filter(ev, "eval_csv")
        return self._get("eval", load)

    def bands(self) -> List[int]:
        ev = self.eval()
        bands = sorted({int(m.group(1)) for c in ev.columns if (m := re.fullmatch(r"band(\d+)_tp", c))})
        if not bands:
            raise Skip("eval_csv has no band<N>_tp columns")
        return bands

    def loo(self, run: str) -> dict:
        """Predictions, per-fold AUC by donor (donor-table key), permutation null."""
        def load():
            label = "main" if run == "main" else "reference"
            pp = self.inp.need(f"loo_{run}_predictions", self.inp.loo[(run, "predictions")])
            pf = self.inp.need(f"loo_{run}_per_fold", self.inp.loo[(run, "per_fold")])
            pred = pd.read_csv(pp, dtype={"donor_id": str, "slide_id": str},
                               usecols=lambda c: c in ("donor_id", "y_true", "y_prob", "slide_id"))
            for c in ("donor_id", "y_true", "y_prob"):
                if c not in pred.columns:
                    raise InputError(f"{label} LOO predictions lack the column {c}")
            pred["donor_id"] = pred["donor_id"].str.strip()
            if "slide_id" in pred.columns:
                pred = self.inp.filter(pred, f"loo_{run}_predictions")
            fold = pd.read_csv(pf, dtype={"held_out_donor": str})
            fold["held_out_donor"] = fold["held_out_donor"].str.strip()
            tok2donor = self._token_map(pred, fold, label)
            pred["donor_key"] = pred["donor_id"].map(tok2donor)
            fold["donor_key"] = fold["held_out_donor"].map(tok2donor)
            auc = fold.set_index("donor_key")["auc"].astype(float)
            # The per-fold file and the pooled predictions must describe the same run.
            worst = 0.0
            for dk, g in pred.groupby("donor_key"):
                if g["y_true"].nunique() == 2:
                    worst = max(worst, abs(roc_auc_score(g["y_true"], g["y_prob"]) - auc[dk]))
            # Tolerance 1e-6: the reference run's files agree to about 1e-8 (the
            # predictions are re-read from text); files of different runs differ
            # by far more.
            if worst > 1e-6:
                raise InputError(f"{label} LOO: per-donor AUC from the predictions differs from "
                                 f"loo_cv_per_fold.csv by up to {worst:.3g}; the files are from different runs")
            return {"pred": pred, "auc": auc, "fold": fold, "max_abs_auc_check": worst}
        return self._get(("loo", run), load)

    def _token_map(self, pred, fold, label) -> Dict[str, str]:
        """Map the donor tokens of the LOO files to donor-table donor IDs.

        A token equal to a donor-table donor ID maps to itself. Otherwise the
        token's slides (``slide_id`` of the predictions) must all belong to one
        donor of the donor table. A donor is never derived from a slide name.
        """
        tokens = sorted(set(pred["donor_id"]) | set(fold["held_out_donor"]))
        donors = set(self.inp.slide2donor.values())
        out = {t: t for t in tokens if t in donors}
        rest = [t for t in tokens if t not in out]
        if rest:
            if "slide_id" not in pred.columns:
                raise InputError(f"{label} LOO: {len(rest)} donor token(s) are not donor IDs of the "
                                 "donor table and the predictions have no slide_id to link them")
            sl = pred.loc[pred["donor_id"].isin(rest)].groupby("donor_id")["slide_id"].unique()
            for t in rest:
                if t not in sl.index:
                    raise InputError(f"{label} LOO: a held-out donor of the per-fold file has no predictions")
                ds = {self.inp.slide2donor.get(s) for s in sl[t]}
                if None in ds:
                    n = sum(s not in self.inp.slide2donor for s in sl[t])
                    raise InputError(f"{label} LOO: {n} slide(s) of the predictions are not in the donor table")
                if len(ds) != 1:
                    raise InputError(f"{label} LOO: one donor token spans {len(ds)} donors of the donor table")
                out[t] = ds.pop()
        if len(set(out.values())) != len(out):
            raise InputError(f"{label} LOO: two donor tokens map to the same donor of the donor table")
        return out

    def counts(self) -> pd.DataFrame:
        """cell_counts_compiled.csv with the donor table's donor_id, sex, age, block_id."""
        def load():
            p = self.inp.need("counts_csv", self.inp.counts_csv)
            cc = step6_gee.load_cell_data(p, required_cols=["slide_id", "bone_area_mm2"])
            cc["slide_id"] = cc["slide_id"].astype(str).str.strip()
            cc = self.inp.filter(cc, "counts_csv")
            meta_cols = [c for c in ("donor_id", "sex", "age", "block_id") if c in self.inp.meta.columns]
            missing = ~cc["slide_id"].isin(self.inp.meta["slide_id"])
            if missing.any():
                raise InputError(f"{int(missing.sum())} slide(s) of counts_csv are not in the donor table")
            # Columns the counts file already carries must agree with the donor table.
            m = cc[["slide_id"] + [c for c in meta_cols if c in cc.columns]].merge(
                self.inp.meta[["slide_id"] + meta_cols], on="slide_id", how="left", suffixes=("", "_t"))
            for c in meta_cols:
                if c in cc.columns:
                    bad = int((m[c].astype(str).str.strip() != m[c + "_t"].astype(str).str.strip()).sum())
                    if bad:
                        raise InputError(f"counts_csv and the donor table disagree on {c} for {bad} slide(s)")
            keep = [c for c in cc.columns if c not in meta_cols]
            out = cc[keep].merge(self.inp.meta[["slide_id"] + meta_cols], on="slide_id", how="left")
            out["donor_key"] = out["slide_id"].map(self.inp.slide2donor)
            return out
        return self._get("counts", load)

    def sex_check(self, need_age: bool) -> None:
        if not self.inp.has_sex:
            raise Skip("the donor table has no sex column; the sex panels are not made")
        if need_age and not self.inp.has_age:
            raise Skip("the donor table has no age column; the sex-and-age models are not fitted")
        cc = self.counts()
        cols = ["sex"] + (["age"] if need_age else [])
        n_na = int(cc[cols].isna().any(axis=1).sum())
        if n_na:
            raise Skip(f"{n_na} slide(s) have no {'/'.join(cols)} in the donor table")
        other = sorted(set(cc["sex"].astype(str)) - {"F", "M"})
        if other:
            raise Skip(f"sex must be coded F or M; the donor table has {len(other)} other value(s)")


# ---------------------------------------------------------------------------
# Panels. Each returns ([(file stem, text)], values dict) or raises Skip.
# ---------------------------------------------------------------------------

def panel_fig2a(D: Data):
    ev = D.eval()
    rows, vals = ["Metric," + ",".join(f"{b} µm zone" for b in D.bands())], {}
    m = {}
    for b in D.bands():
        tp, fp, fn = (int(ev[f"band{b}_{c}"].sum()) for c in ("tp", "fp", "fn"))
        p, r = tp / (tp + fp), tp / (tp + fn)
        m[b] = dict(precision=p, recall=r, f1=2 * p * r / (p + r), tp=tp, fp=fp, fn=fn)
    for k, lab in (("precision", "Precision"), ("recall", "Recall"), ("f1", "F1")):
        rows.append(lab + "," + ",".join(fmt(m[b][k], 6) for b in D.bands()))
    # Cross-check against the pipeline's own summary (4 decimals).
    ds = step6_utils.detection_summary(ev, bands_um=tuple(float(b) for b in D.bands()))
    for _, r in ds.iterrows():
        b = int(r["band_um"])
        for k in ("precision", "recall", "f1"):
            if abs(r[f"micro_{k}"] - round(m[b][k], 4)) > 1e-12:
                raise InputError(f"Fig2A {k} {b} um differs from step6_utils.detection_summary")
    vals = {"n_slides": int(len(ev)), "bands_um": D.bands(),
            "pooled": {str(b): m[b] for b in D.bands()},
            "labels": {str(b): {k: f"{m[b][k]:.3f}" for k in ("precision", "recall", "f1")} for b in D.bands()}}
    return [("Fig2A_DetectionPRF", "\n".join(rows) + "\n")], vals


def panel_fig2b(D: Data):
    b0 = D.bands()[0]
    f1 = D.eval()[f"band{b0}_f1"].to_numpy(dtype=float)
    vals_sorted = np.sort(f1)
    txt = [fmt(v, 6) for v in vals_sorted]
    w = D.opt["hist_bin_width"]
    edges = edges_on_grid(float(f1.min()), float(f1.max()), w, centered=True)
    h = np.histogram(f1, bins=edges)[0].tolist()
    h_txt = np.histogram(np.array(txt, float), bins=edges)[0].tolist()
    text = f"Per-slide F1 score ({b0} µm zone)\n" + "\n".join(txt) + "\n"
    vals = {"band_um": b0, "n_slides": len(f1), "bin_width": w,
            "bin_centers": [round(float(e + w / 2), 10) for e in edges[:-1]], "counts": h,
            "rounding_moves_a_bin_count": h != h_txt,
            "median": float(np.median(f1)), "min": float(f1.min()), "max": float(f1.max()),
            "label_median": f"Median F1 = {np.median(f1):.2f}"}
    return [("Fig2B_PerSlideF1", text)], vals


def _pooled(D: Data, run: str):
    L = D.loo(run)
    pred = L["pred"]
    auc = float(roc_auc_score(pred["y_true"], pred["y_prob"]))
    tab, nfull = roc_table(pred["y_true"].to_numpy(), pred["y_prob"].to_numpy(), D.opt["rdp_pooled"])
    return auc, tab, nfull


def panel_fig3a(D: Data):
    auc, tab, nfull = _pooled(D, "main")
    rows = ["X,Classifier,Chance"]
    for i, (x, y) in enumerate(tab):
        chance = fmt(x, 6) if i in (0, len(tab) - 1) else ""
        rows.append(f"{fmt(x, 6)},{fmt(y, 6)},{chance}")
    pred = D.loo("main")["pred"]
    vals = {"pooled_auc": auc, "n_nuclei": int(len(pred)), "n_donors": int(pred["donor_key"].nunique()),
            "n_slides": int(pred["slide_id"].nunique()) if "slide_id" in pred.columns else None,
            "vertices": int(len(tab)), "vertices_before_thinning": nfull, "rdp_tolerance": D.opt["rdp_pooled"],
            "label": f"Pooled AUC = {auc:.2f}"}
    return [("Fig3A_ROC", "\n".join(rows) + "\n")], vals


def _donor_order(D: Data, keys) -> List[str]:
    return sorted(keys, key=lambda k: natural_key(D.inp.donor_label[k]))


def panel_fig3b(D: Data):
    """Figure 3B: pointwise mean ± SD of the per-fold ROC curves, the pooled curve, chance.

    Each held-out fold's ROC curve (full resolution, sklearn ``roc_curve``)
    is interpolated onto a common false-positive-rate grid; the CSV holds the
    mean and the mean ± 1 SD (ddof 1, clipped to 0 to 1) at each grid point.
    No single fold's curve or AUC is written.
    """
    L = D.loo("main")
    pred, a = L["pred"], L["auc"]
    _, pooled, _ = _pooled(D, "main")
    grid = np.linspace(0.0, 1.0, FIG3B_GRID)
    tprs = []
    for _, g in pred.groupby("donor_key"):
        y, p = g["y_true"].to_numpy(), g["y_prob"].to_numpy()
        if len(np.unique(y)) < 2:
            continue
        fpr, tpr, _ = roc_curve(y, p)
        t = np.interp(grid, fpr, tpr)
        t[0] = 0.0
        tprs.append(t)
    if len(tprs) < 2:
        raise Skip("Fig3B needs at least two folds with both classes")
    tprs = np.vstack(tprs)
    m, s = tprs.mean(axis=0), tprs.std(axis=0, ddof=1)
    m[-1] = 1.0
    lo, hi = np.clip(m - s, 0, 1), np.clip(m + s, 0, 1)
    rows = ["X,Per-fold mean,Per-fold mean - SD,Per-fold mean + SD,Pooled,Chance"]
    for x, mv, lv, hv in zip(grid, m, lo, hi):
        rows.append(f"{fmt(x, 6)},{fmt(mv, 6)},{fmt(lv, 6)},{fmt(hv, 6)},,")
    for x, y in pooled:
        rows.append(f"{fmt(x, 6)},,,,{fmt(y, 6)},")
    rows += [f"{fmt(0.0, 6)},,,,,{fmt(0.0, 6)}", f"{fmt(1.0, 6)},,,,,{fmt(1.0, 6)}"]
    nd = int(tprs.shape[0])
    mean, sd = float(np.nanmean(a)), float(np.nanstd(a.to_numpy(), ddof=1))
    auc_pooled = float(roc_auc_score(pred["y_true"], pred["y_prob"]))
    vals = {"n_folds": nd, "mean_fold_auc": mean, "sd_fold_auc": sd, "pooled_auc": auc_pooled,
            "grid_points": FIG3B_GRID, "band": "pointwise mean ± 1 SD (ddof 1) of the per-fold curves",
            "rdp_tolerance_pooled": D.opt["rdp_pooled"],
            "label_mean": f"Mean per-fold AUC = {mean:.2f} ± {sd:.2f}", "label_pooled": f"Pooled AUC = {auc_pooled:.2f}"}
    return [("Fig3B_PerFoldROC", "\n".join(rows) + "\n")], vals


def panel_fig3c(D: Data):
    L = D.loo("main")
    pp = D.inp.need("loo_main_permutation", D.inp.loo[("main", "permutation")])
    perm = pd.read_csv(pp)["permuted_auc"].to_numpy(dtype=float)
    obs = float(np.nanmean(L["auc"]))
    k = int((perm >= obs).sum())
    p = (k + 1) / (len(perm) + 1)
    summ_p = None
    ps = D.inp.loo[("main", "summary")]
    if ps is not None and ps.is_file():
        D.inp.used["loo_main_summary"] = ps
        summ_p = float(pd.read_csv(ps)["permutation_p"].iloc[0])
        if abs(summ_p - p) > 1e-12:
            raise InputError("Fig3C: permutation p from permutation_auc.csv differs from loo_cv_summary.csv")
    w = D.opt["perm_bin_width"]
    edges = edges_on_grid(float(perm.min()), float(perm.max()), w, centered=False)
    counts = np.histogram(perm, bins=edges)[0].tolist()
    raw = [fmt(v, 8) for v in perm]
    if np.histogram(np.array(raw, float), bins=edges)[0].tolist() != counts:
        raise InputError("Fig3C: rounding the raw values to 8 decimals moves one across a bin edge")
    dec = max(0, -int(math.floor(math.log10(w))))
    rows = ["Bin start,Bin end,Bin center,Count"]
    for i in range(len(counts)):
        rows.append(f"{fmt(edges[i], dec)},{fmt(edges[i + 1], dec)},{fmt(edges[i] + w / 2, dec + 1)},{counts[i]}")
    vals = {"n_permutations": int(len(perm)), "min": float(perm.min()), "max": float(perm.max()),
            "mean": float(perm.mean()), "sd": float(perm.std(ddof=1)), "observed_mean_fold_auc": obs,
            "n_at_or_above_observed": k, "p": p, "p_pipeline_summary": summ_p,
            "p_at_resolution_floor": k == 0, "bin_width": w, "bin_edges": [float(e) for e in edges], "counts": counts,
            "label_p": f"p = {p:.3f}" if p >= 0.001 else "p < 0.001",
            "label_observed": f"Observed AUC = {obs:.2f}"}
    return [("Fig3C_PermNull", "\n".join(rows) + "\n"),
            ("Fig3C_PermNull_raw", "Permuted AUC\n" + "\n".join(raw) + "\n")], vals


def panel_fig3d(D: Data):
    p = D.inp.need("classifier_params", D.inp.classifier_params)
    prm = model_io.load_classifier_parameters(p)
    coef = {f["name"]: float(f["coef"]) for f in prm["features"]}
    if D.inp.classifier_coefficients_csv is not None:
        c = pd.read_csv(D.inp.need("classifier_coefficients_csv", D.inp.classifier_coefficients_csv))
        cc = c.set_index("feature")["coef"]
        if set(cc.index) != set(coef) or max(abs(coef[k] - cc[k]) for k in coef) > 1e-12:
            raise InputError("Fig3D: classifier_coefficients.csv differs from the parameter file")
    classes = {int(k): str(v) for k, v in prm.get("classes", {1: "positive", 0: "negative"}).items()}
    if len(classes) != 2:
        raise Skip("Fig3D needs a two-class model")
    pos = classes[int(prm["positive_class"])]
    neg = [v for k, v in classes.items() if k != int(prm["positive_class"])][0]
    order = sorted(coef, key=lambda k: -abs(coef[k]))
    rows = [f"Feature,{csv_cell(pos.capitalize())} (+),{csv_cell(neg.capitalize())} (−)"]
    for k in order:
        v = coef[k]
        rows.append(f"{csv_cell(FEATURE_LABELS.get(k, k))},{fmt(v, 4) if v > 0 else ''},{fmt(v, 4) if v < 0 else ''}")
    vals = {"parameter_file_slurm_job": prm.get("provenance", {}).get("slurm_job"),
            "positive_class": pos, "coefficients": {FEATURE_LABELS.get(k, k): coef[k] for k in order},
            "intercept": float(prm["intercept"])}
    return [("Fig3D_SignedCoef", "\n".join(rows) + "\n")], vals


def _sex_order(values) -> List[str]:
    s = sorted(set(values))
    return [x for x in ("F", "M") if x in s] + [x for x in s if x not in ("F", "M")]


def _fig4_annotation(D: Data, cell: str) -> dict:
    """Set A GEE from the pipeline: count ~ sex + age (+ C(block_id)), NB, donor clusters."""
    cc = D.counts()
    key = ("fig4_gee",)
    if key not in D._cache and getattr(D, "gee_model", "headline") == "B":
        D._cache[key] = ("ok", _fig4_model_b(cc))
    if key not in D._cache:
        df_long = step6_gee.prepare_long_format(cc, GEE_CELLS)
        rr_list = step6_gee.run_all_models(df_long, GEE_CELLS, {})
        # run_all_models chooses the formula by the number of blocks; refit
        # with the same formula to read the unrounded estimates, and require
        # the pipeline's rounded rate ratios to match exactly.
        n_blocks = df_long["block_id"].nunique() if "block_id" in df_long.columns else 0
        rhs = "sex + age + C(block_id)" if n_blocks > 1 else "sex + age"
        out = {}
        for r in rr_list:
            ct = r["cell_type"]
            res = step6_gee.run_gee_model(df_long[df_long["cell_type"] == ct].copy(), rhs, "donor_id")
            rr = step6_gee.compute_rate_ratios(res)
            if any(rr[k] != r[k] for k in rr if not (isinstance(rr[k], float) and math.isnan(rr[k]))):
                raise InputError("Fig4: refit differs from step6_gee.run_all_models")
            b, se = float(res.params["sex[T.F]"]), float(res.bse["sex[T.F]"])
            out[ct] = dict(formula=f"cell_count ~ {rhs}", RR=math.exp(b), lo=math.exp(b - 1.96 * se),
                           hi=math.exp(b + 1.96 * se), p=float(res.pvalues["sex[T.F]"]),
                           RR_pipeline_4dp=r["RR_sex_F"], lo_pipeline_4dp=r["RR_sex_F_lo"],
                           hi_pipeline_4dp=r["RR_sex_F_hi"], converged=bool(r["converged"]), n_slides=int(r["n_obs"]))
        D._cache[key] = ("ok", out)
    a = D._cache[key][1][cell]
    if not all(math.isfinite(a[k]) for k in ("RR", "lo", "hi", "p")) or not a["converged"]:
        raise Skip("the GEE gave no finite or converged estimate")
    star = "*" if a["p"] < D.opt["alpha"] else "n.s."
    return dict(a, label=f"RR {a['RR']:.2f} ({a['lo']:.2f}–{a['hi']:.2f}) {star}")


MODEL_B_TEXT = ("cell_count ~ sex + age, negative binomial (alpha 1), donor clusters, nested-exchangeable "
                "working correlation (tissue block within donor), log bone-area offset")


def _fig4_model_b(cc: pd.DataFrame) -> dict:
    """Model B for the Figure 4 annotation (selected with --gee-model B).

    Same outcome, family, offset, donor clusters and robust SE as the headline
    model, with sex + age as fixed effects and the tissue block handled in the
    working correlation (step6_gee_block_models.fit_model_b) instead of as
    C(block_id).
    """
    import step6_gee_block_models as bm
    df_long = step6_gee.prepare_long_format(cc, GEE_CELLS)
    out = {}
    for ct in GEE_CELLS:
        sub = df_long[df_long["cell_type"] == ct].copy()
        res = bm.fit_model_b(sub)
        b, se = float(res.params["sex[T.F]"]), float(res.bse["sex[T.F]"])
        rr, lo, hi = math.exp(b), math.exp(b - 1.96 * se), math.exp(b + 1.96 * se)
        rho = res.cov_struct.dep_params
        out[ct] = dict(formula=MODEL_B_TEXT, RR=rr, lo=lo, hi=hi, p=float(res.pvalues["sex[T.F]"]),
                       RR_pipeline_4dp=round(rr, 4), lo_pipeline_4dp=round(lo, 4), hi_pipeline_4dp=round(hi, 4),
                       converged=bool(res.converged), n_slides=int(len(sub)),
                       rho_within_block=float(rho[0]), rho_between_blocks=float(rho[1]))
    return out


def _panel_fig4(D: Data, which: str):
    D.sex_check(need_age=False)
    _, cell, title, stem = [t for t in FIG4_CELLS if t[0] == which][0]
    stem = f"Fig4{which}_{stem}"
    cc = D.counts()
    if cell not in cc.columns:
        raise Skip(f"counts_csv has no {cell} column")
    g = cc.groupby(["donor_key", "sex"]).agg(n=(cell, "sum"), area=("bone_area_mm2", "sum")).reset_index()
    if g["donor_key"].duplicated().any():
        raise InputError("Fig4: a donor has slides of two sexes in the donor table")
    g["d"] = g["n"] / g["area"]
    sexes = _sex_order(g["sex"].astype(str))
    cols = {s: sorted(g.loc[g["sex"].astype(str) == s, "d"], reverse=True) for s in sexes}
    nrow = max(len(v) for v in cols.values())
    rows = [",".join(csv_cell(f"{title} {s}") for s in sexes)]
    for i in range(nrow):
        # Whole numbers (cells per mm²): finer values would make each donor's
        # density easier to match to per-slide counts (key protection).
        rows.append(",".join(fmt(cols[s][i], 0) if i < len(cols[s]) else "" for s in sexes))
    vals = {"cell_type": cell, "n_slides": int(len(cc)),
            "donors_per_sex": {s: len(v) for s, v in cols.items()},
            "median_per_sex": {s: float(np.median(v)) for s, v in cols.items()},
            "label_median_per_sex": {s: f"{np.median(v):.1f}" for s, v in cols.items()},
            "points": "one point per donor: summed dots over summed bone area (mm2); group lines are medians"}
    try:
        D.sex_check(need_age=True)
        if len(sexes) < 2:
            raise Skip("only one sex in the data")
        vals["annotation"] = _fig4_annotation(D, cell)
    except Skip as e:
        vals["annotation"] = None
        vals["annotation_skipped"] = str(e)
    return [(stem, "\n".join(rows) + "\n")], vals


def _gee_comparison(D: Data) -> pd.DataFrame:
    if ("comp",) not in D._cache:
        D.sex_check(need_age=True)
        pp = D.inp.need("predicted_counts", D.inp.predicted_counts)
        cc = D.counts().drop(columns=["donor_key"])
        if "block_id" not in cc.columns:
            # gee_comparison selects block_id for its merge but does not model
            # it (formula sex + age); a constant column keeps the call working.
            cc = cc.assign(block_id=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # convergence is checked from the result
            if getattr(D, "gee_model", "headline") == "B":
                import step6_gee_block_models as bm
                comp = bm.gee_comparison_b(cc, pp, exclusion=D.inp.exclusion)
            else:
                comp = step6_utils.gee_comparison(cc, pp, exclusion=D.inp.exclusion)
        if comp.empty or "error" in comp.columns and comp["error"].notna().any():
            raise InputError("Fig5: step6_utils.gee_comparison returned no result or an error")
        D._cache[("comp",)] = ("ok", comp)
    return D._cache[("comp",)][1]


def _panel_fig5(D: Data, eff: str):
    comp = _gee_comparison(D)
    cols = {"sex": ("RR_sex_F", "CI_lo_sex", "CI_hi_sex", "p_sex"),
            "age": ("RR_age_10y", "CI_lo_age", "CI_hi_age", "p_age")}[eff]
    rows = ["Order (top to bottom),Cell type,Source,Marker,RR,CI low,CI high,ln RR,ln half-width"]
    out, i = [], 0
    for cell in ("Osteoblasts", "Osteocytes"):
        for src, lab, mk in (("GT", "Ground truth", "filled"), ("classifier", "Classifier", "open")):
            r = comp[(comp["cell_type"] == cell) & (comp["source"] == src)]
            if r.empty:
                continue
            r = r.iloc[0]
            i += 1
            rr, lo, hi = (float(r[c]) for c in cols[:3])
            rows.append(f"{i},{cell},{lab},{mk},{fmt(rr, 4)},{fmt(lo, 4)},{fmt(hi, 4)},"
                        f"{fmt(np.log(rr), 4)},{fmt((np.log(hi) - np.log(lo)) / 2, 4)}")
            if not all(math.isfinite(v) for v in (rr, lo, hi)) or not bool(r["converged"]):
                log.warning("Fig5 %s %s %s: the GEE gave no finite or converged estimate; "
                            "the row is written with empty cells", eff, cell, lab)
            out.append(dict(cell=cell, source=lab, RR=rr, lo=lo, hi=hi, p=float(r[cols[3]]),
                            n_slides=int(r["n_slides"]), converged=bool(r["converged"]),
                            label=f"{rr:.2f} ({lo:.2f}–{hi:.2f})"))
    vals = {"effect": "female vs male" if eff == "sex" else "per 10 years of age", "rows": out,
            "max_upper_ci": float(np.nanmax([o["hi"] for o in out])), "min_lower_ci": float(np.nanmin([o["lo"] for o in out])),
            "model": ("step6_gee_block_models.gee_comparison_b: " + MODEL_B_TEXT
                      if getattr(D, "gee_model", "headline") == "B" else
                      "step6_utils.gee_comparison: cell_count ~ sex + age, negative binomial (alpha 1), "
                      "exchangeable, donor clusters, log bone-area offset")}
    return [("Fig5A_SexForest" if eff == "sex" else "Fig5B_AgeForest", "\n".join(rows) + "\n")], vals


def panel_s3(D: Data):
    """Supplementary Figure S3: pooled ROC of the nine- and four-feature models."""
    auc_m, tab_m, _ = _pooled(D, "main")
    auc_r, tab_r, _ = _pooled(D, "ref")
    lm, lr = D.opt["main_label"], D.opt["ref_label"]
    rows = [f"X,{csv_cell(lr)},{csv_cell(lm)},Chance"]
    rows += [f"{fmt(x, 6)},{fmt(y, 6)},," for x, y in tab_r]
    rows += [f"{fmt(x, 6)},,{fmt(y, 6)}," for x, y in tab_m]
    rows += ["0,,,0", "1,,,1"]
    vals = {"pooled_auc": {lr: auc_r, lm: auc_m}, "vertices": {lr: int(len(tab_r)), lm: int(len(tab_m))},
            "data_rows": len(rows) - 1,
            "label": {lm: f"Pooled {lm} AUC = {auc_m:.2f}", lr: f"Pooled {lr} AUC = {auc_r:.2f}"}}
    return [("FigS3_ROC", "\n".join(rows) + "\n")], vals


S5_DEEP_UM = 40.0


def panel_s5(D: Data):
    """Supplementary Figure S5: mean hematoxylin of the osteocyte predictions on one slide.

    Rows are the detections inside the inference zone whose label is not
    ``osteoblast``: the osteocyte predictions, including those the
    hematoxylin filter removed (blank label in the feature table). The
    cut-off is the 5th percentile of their mean hematoxylin.
    """
    p = D.inp.need("s5_features_csv", D.inp.s5_features_csv)
    ft = pd.read_csv(p, dtype={"predicted_label": str, "slide_id": str})
    if "slide_id" in ft.columns:  # Step 5 predicted_nuclei.csv: one slide of many
        ft = ft[ft["slide_id"].str.strip() == D.inp.s5_slide]
        if ft.empty:
            raise InputError(f"s5_features_csv holds no row of slide {D.inp.s5_slide}")
    for c in ("H_mean", "bone_surface_dist_um", "predicted_label"):
        if c not in ft.columns:
            raise InputError(f"s5_features_csv lacks the column {c}")
    if "in_band" in ft.columns:  # diagnose_lacuna_features.py table: every detection
        in_band = ft["in_band"].astype(str).str.strip().str.lower().isin(["true", "1"])
    else:  # Step 5 predicted_nuclei.csv: only detections inside the inference zone
        in_band = pd.Series(True, index=ft.index)
    label = ft["predicted_label"].fillna("").astype(str).str.strip().str.lower()
    sel = ft[in_band & (label != "osteoblast")]
    if sel.empty:
        raise InputError("s5_features_csv holds no osteocyte prediction inside the inference zone")
    h = sel["H_mean"].to_numpy(float)
    d = sel["bone_surface_dist_um"].to_numpy(float)
    p5 = float(np.percentile(h, 5))
    deep = d > S5_DEEP_UM
    rows = ["Mean hematoxylin (OD),Distance to bone surface (\u00b5m),Zone,Below 5th percentile"]
    rows += [f"{hv:.6f},{dv:.3f},{'deep' if dz else 'surface'},{int(hv < p5)}"
             for hv, dv, dz in zip(h, d, deep)]
    vals = {"n_osteocyte_predictions": int(len(h)), "n_deep": int(deep.sum()), "n_surface": int((~deep).sum()),
            "deep_threshold_um": S5_DEEP_UM, "p5_h_mean": p5, "n_below_p5": int((h < p5).sum()),
            "n_detections": int(len(ft))}
    return [("FigS5_OsteocyteHematoxylin", "\n".join(rows) + "\n")], vals


def gpu_label(name: str) -> str:
    """Short GPU label: drop the vendor and product-line words and the memory size."""
    s = re.sub(r"^(NVIDIA\s+)?(GeForce\s+|Tesla\s+|Quadro\s+)?", "", str(name).strip())
    return re.sub(r"-\d+GB$", "", s)


def panel_s2(D: Data):
    p = D.inp.need("timing_csv", D.inp.timing_csv)
    tm = step6_utils.load_timing(p)
    for c in ("gpu", "total_sec"):
        if c not in tm.columns:
            raise InputError(f"timing_csv lacks the column {c}")
    n_all = len(tm)
    if "slide_id" in tm.columns:
        tm = D.inp.filter(tm, "timing_csv")
    n_excl = n_all - len(tm)
    n_not_ok = 0
    if "status" in tm.columns:
        n_not_ok = int((tm["status"] != "OK").sum())
        tm = tm[tm["status"] == "OK"]
    cols = {}
    for g in pd.unique(tm["gpu"]):
        cols[g] = [round(v / 60, 2) for v in tm.loc[tm["gpu"] == g, "total_sec"]]
    # Columns ordered from the fastest to the slowest median run.
    order = sorted(cols, key=lambda g: (float(np.median(tm.loc[tm["gpu"] == g, "total_sec"])), str(g)))
    labels = [csv_cell(gpu_label(g)) for g in order]
    if len(set(labels)) != len(labels):
        labels = [csv_cell(str(g)) for g in order]
    n = max(len(v) for v in cols.values())
    rows = [",".join(labels)]
    for i in range(n):
        rows.append(",".join(fmt(cols[g][i], 2) if i < len(cols[g]) else "" for g in order))
    vals = {"runs_per_gpu": {l: len(cols[g]) for l, g in zip(labels, order)}, "runs_total": sum(len(v) for v in cols.values()),
            "runs_dropped_excluded_slides": n_excl, "runs_dropped_status_not_ok": n_not_ok,
            "median_minutes_from_2dp_values": {l: round(float(np.median(cols[g])), 2) for l, g in zip(labels, order)},
            "median_minutes_unrounded": {l: float(np.median(tm.loc[tm["gpu"] == g, "total_sec"] / 60)) for l, g in zip(labels, order)},
            "plotted": "total_sec / 60 per run (copy, inference, copy-back)", "axis_title": "Wall-clock time per run (min)"}
    return [("FigS2_GPUtiming", "\n".join(rows) + "\n")], vals


PANEL_FN: Dict[str, Callable] = {
    "Fig2A": panel_fig2a, "Fig2B": panel_fig2b, "Fig3A": panel_fig3a,
    "Fig3B": panel_fig3b, "Fig3C": panel_fig3c, "Fig3D": panel_fig3d,
    "Fig4A": lambda D: _panel_fig4(D, "A"), "Fig4B": lambda D: _panel_fig4(D, "B"),
    "Fig5A": lambda D: _panel_fig5(D, "sex"), "Fig5B": lambda D: _panel_fig5(D, "age"),
    "S3": panel_s3, "S2": panel_s2,
    "S5": panel_s5,
}


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------

def identifier_hits(text: str) -> List[str]:
    """Patterns of FORBIDDEN found in ``text`` (4-digit public slide IDs do not match)."""
    return [q.pattern for q in FORBIDDEN if q.search(text)]


def write_text(path: Path, text: str) -> None:
    """UTF-8 without byte-order mark, LF line ends."""
    path.write_bytes(text.encode("utf-8"))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", required=True, help="folder for the panel CSV files and VALUES.json")
    ap.add_argument("--donor-csv", required=True,
                    help="donor table: slide_id, donor_id (and sex, age, block_id for Figures 4 and 5)")
    ap.add_argument("--pipeline-root", help="root of a pipeline run in the default layout (see the module docstring)")
    g = ap.add_argument_group("inputs (each overrides its default under --pipeline-root)")
    g.add_argument("--eval-csv", help="step 4 hovernet_eval_FILTERED_QC1pass.csv")
    g.add_argument("--counts-csv", help="step 6 cell_counts_compiled.csv")
    g.add_argument("--predicted-counts", help="step 5 predicted_cell_counts.csv")
    g.add_argument("--timing-csv", help="step 3 timing_original_hovernet.csv (optional)")
    g.add_argument("--s5-features-csv",
                   help="Step 5 predicted_nuclei.csv (with H_mean), or the per-detection feature table of one slide from paper/analyses/diagnose_lacuna_features.py, "
                        "for Supplementary Figure S5 (optional; the paper uses BONE_0163)")
    g.add_argument("--s5-slide", default="BONE_0163",
                   help="slide of S5 when --s5-features-csv is a Step 5 predicted_nuclei.csv (default BONE_0163)")
    g.add_argument("--classifier-params", help="classifier_parameters.yaml (default: the shipped model)")
    g.add_argument("--classifier-coefficients-csv", help="optional cross-check: step 5 classifier_coefficients.csv")
    for run, what in (("main", "main model (Figures 3 and S3)"), ("ref", "reference model (Figure S3)")):
        g.add_argument(f"--loo-{run}-dir", help=f"paper/analyses/step6_loo_cv.py output folder of the {what}")
        for k, fname in LOO_FILES.items():
            if run == "ref" and k in ("permutation", "summary"):
                continue
            g.add_argument(f"--loo-{run}-{k.replace('_', '-')}", dest=f"loo_{run}_{k}", help=f"{fname} of the {what}")
    slide_exclusion.add_cli_arguments(ap)
    lab = ap.add_argument_group("labels")
    lab.add_argument("--slide-label-csv", help="old_name,new_name map for slide labels (default: slide IDs as given)")
    lab.add_argument("--donor-labels", choices=["rank", "identity"], default="rank",
                     help="rank: Donor 1..N in natural order of donor_id (default); identity: donor_id as given")
    lab.add_argument("--donor-label-csv", help="donor_id,donor_label map (overrides --donor-labels)")
    lab.add_argument("--main-label", default=DEFAULTS["main_label"])
    lab.add_argument("--ref-label", default=DEFAULTS["ref_label"])
    d = ap.add_argument_group("design parameters (defaults: the published figures)")
    d.add_argument("--hist-bin-width", type=float, default=DEFAULTS["hist_bin_width"])
    d.add_argument("--rdp-pooled", type=float, default=DEFAULTS["rdp_pooled"])
    d.add_argument("--rdp-fold", type=float, default=DEFAULTS["rdp_fold"])
    d.add_argument("--perm-bin-width", type=float, default=DEFAULTS["perm_bin_width"])
    d.add_argument("--alpha", type=float, default=DEFAULTS["alpha"])
    d.add_argument("--gee-model", choices=["headline", "B"], default="headline",
                   help="GEE behind Figures 4 and 5: 'headline' (default; step6_gee.py and "
                        "step6_utils.gee_comparison, unchanged) or 'B' (sex + age, donor clusters, "
                        "nested block-within-donor working correlation, for ground truth and classifier)")
    o = ap.add_argument_group("run")
    o.add_argument("--panels", default=",".join(PANELS), help="comma-separated subset of " + ",".join(PANELS + OPTIONAL_PANELS)
                        + " (default: all but " + ",".join(OPTIONAL_PANELS) + ")")
    o.add_argument("--tag", default="", help="suffix for file names, e.g. 310 gives Fig2A_DetectionPRF_310.csv")
    o.add_argument("--strict", action="store_true", help="a skipped panel is an error")
    o.add_argument("--skip-identifier-check", action="store_true",
                   help="do not scan the outputs for OsteoVision research-identifier patterns")
    return ap


def main(argv=None) -> int:
    ns = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for noisy in ("slide_exclusion", "step6_gee", "step6_utils"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    panels = [p.strip() for p in ns.panels.split(",") if p.strip()]
    unknown = [p for p in panels if p not in PANEL_FN]
    if unknown:
        raise SystemExit(f"unknown panel(s) {unknown}; choose from {PANELS + OPTIONAL_PANELS}")
    opt = {k: getattr(ns, k) for k in ("hist_bin_width", "rdp_pooled", "rdp_fold", "perm_bin_width",
                                         "alpha", "main_label", "ref_label")}
    try:
        inp = Inputs(ns)
    except InputError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    D = Data(inp, opt)
    D.gee_model = ns.gee_model
    out = Path(ns.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    suffix = f"_{ns.tag}" if ns.tag else ""
    values = {"tool": "paper/figures/panel_data.py", "design_parameters": opt, "panels": {}, "skipped": {}, "files": {}}
    if ns.gee_model != "headline":  # the default run keeps its VALUES.json unchanged
        values["gee_model"] = ns.gee_model
    status = 0
    for name in panels:
        try:
            files, vals = PANEL_FN[name](D)
        except Skip as e:
            values["skipped"][name] = str(e)
            log.info("skip %s: %s", name, e)
            if ns.strict:
                status = 1
            continue
        except InputError as e:
            print(f"ERROR in {name}: {e}", file=sys.stderr)
            return 1
        for stem, text in files:
            if not ns.skip_identifier_check:
                hits = identifier_hits(text)
                if hits:
                    print(f"ERROR: {name} output matches research-identifier pattern(s) {hits}; "
                          "nothing written for it. Give --slide-label-csv or check the donor labels.",
                          file=sys.stderr)
                    return 1
            fname = f"{stem}{suffix}.csv"
            write_text(out / fname, text)
            values["files"][fname] = {"panel": name, "sha256": sha256(out / fname), "lines": text.count("\n")}
            log.info("wrote %s", fname)
        values["panels"][name] = vals
    values["inputs"] = {k: {"path": str(p), "sha256": sha256(p)} for k, p in sorted(inp.used.items())}
    values["exclusion"] = None if inp.exclusion is None else {
        "excluded_public_ids": list(inp.exclusion.public_ids), "per_input": inp.exclusion_log}
    values["donor_labels"] = "custom map" if ns.donor_label_csv else ns.donor_labels
    txt = json.dumps(values, ensure_ascii=False, indent=1, default=float) + "\n"
    if not ns.skip_identifier_check and identifier_hits(txt):
        print("ERROR: VALUES.json would carry a research-identifier pattern; not written.", file=sys.stderr)
        return 1
    write_text(out / "VALUES.json", txt)
    log.info("wrote VALUES.json (%d panel(s) written, %d skipped)", len(values["panels"]), len(values["skipped"]))
    return status


if __name__ == "__main__":
    sys.exit(main())
