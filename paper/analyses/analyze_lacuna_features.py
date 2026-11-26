"""Analyze the per-detection feature dump from
``paper/analyses/diagnose_lacuna_features.py`` and surface candidate lacuna
filters: H_mean distributions, joint H_mean × inst_size scatter,
and quantile-threshold tables.

Output (for the example viewport):

- ``output/diagnostics/lacuna_features_example/h_mean_histogram.png``
- ``output/diagnostics/lacuna_features_example/joint_H_inst_size.png``
- ``output/diagnostics/lacuna_features_example/threshold_table.csv``

The viewport defined here matches the existing
``rendered_panels_compare_*`` Panel F renders, so threshold candidates
can be eyeballed against the same images.

CLI flags: ``--input-csv``, ``--out-dir`` — point at your own per-
detection feature dump and output directory. Both default to the
default layout under ``output/diagnostics/
lacuna_features_example/`` so the in-tree workflow keeps working. The
``VIEWPORT_*`` constants and H_mean quantile list remain as
algorithmic defaults; edit the source if you want to retarget the
viewport-stratified analysis to a different region of interest.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pipeline").is_dir())

# Cell-type palette per paper/figures/figure_specs.md. Migrated 2026-08-11:
# this file previously bound teal to osteoblast and orange to osteocyte,
# which was the inverse of the canonical mapping in
# ``paper/figures/_common.py``. The assignment is now pinned by
# ``paper/figures/test_marker_assignment.py``.
COLOR_OB = "#08306B"   # navy, osteoblast
COLOR_OC = "#FFD92F"   # yellow, osteocyte
COLOR_OUT = "#999999"


# Match Panel F dense-bone viewport.
VIEWPORT_X0, VIEWPORT_Y0 = 75347, 113151
VIEWPORT_X1, VIEWPORT_Y1 = 77207, 115351


def in_viewport(df: pd.DataFrame) -> pd.Series:
    return (
        (df["x_wsi"] >= VIEWPORT_X0)
        & (df["x_wsi"] < VIEWPORT_X1)
        & (df["y_wsi"] >= VIEWPORT_Y0)
        & (df["y_wsi"] < VIEWPORT_Y1)
    )


def hist_h_mean(df: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=False)

    for ax, scope_df, title in [
        (axes[0], df, "Whole-WSI"),
        (axes[1], df[in_viewport(df)], "Panel F dense viewport"),
    ]:
        ax.hist(
            scope_df.loc[scope_df["predicted_label"] == "osteoblast",
                         "H_mean"].dropna(),
            bins=60, alpha=0.7, color=COLOR_OB, edgecolor="white",
            label=f"Osteoblast_pred (n={(scope_df['predicted_label'] == 'osteoblast').sum():,})",
        )
        ax.hist(
            scope_df.loc[scope_df["predicted_label"] == "osteocyte",
                         "H_mean"].dropna(),
            bins=60, alpha=0.7, color=COLOR_OC, edgecolor="white",
            label=f"Osteocyte_pred (n={(scope_df['predicted_label'] == 'osteocyte').sum():,})",
        )
        ax.hist(
            scope_df.loc[scope_df["predicted_label"].isna(),
                         "H_mean"].dropna(),
            bins=60, alpha=0.5, color=COLOR_OUT, edgecolor="white",
            label=f"Unclassified (n={scope_df['predicted_label'].isna().sum():,})",
        )
        ax.set_xlabel("H_mean (Ruifrok–Johnston hematoxylin channel)")
        ax.set_ylabel("count")
        ax.set_title(title)
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(True, alpha=0.3, linestyle="--")

    fig.suptitle(
        "Per-detection H_mean distribution by predicted class — "
        "BONE_0163 (asymmetric_band=True)",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(out, dpi=120, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    print(f"  hist_h_mean -> {out}")


def _pick_size_column(df: pd.DataFrame) -> tuple[str, str]:
    """Choose the nucleus-size column available in this feature dump.

    ``inst_size`` is emitted only by the unpublished group-internal FLAT
    HoVer-Net JSON. The documented public container
    (``osteovision-celldetect:v1.2``) ships contour polygons instead, so
    its dumps carry ``area_px2`` (the contour shoelace area) and leave
    ``inst_size`` entirely NaN. Hard-coding ``inst_size`` made this plot
    crash on exactly the documented input the reader-side reproduction
    claim points at, so pick whichever column actually has data.

    Parameters
    ----------
    df : pd.DataFrame
        Per-detection feature dump.

    Returns
    -------
    tuple[str, str]
        ``(column_name, axis_label)``.

    Raises
    ------
    ValueError
        If neither size column carries any finite positive value.
    """
    candidates = [
        ("inst_size", "inst_size (HoVer-Net instance pixel area, px²)"),
        ("area_px2", "area_px2 (contour shoelace area, px²)"),
    ]
    for col, label in candidates:
        if col in df.columns:
            vals = pd.to_numeric(df[col], errors="coerce")
            if np.isfinite(vals).any() and (vals > 0).any():
                return col, label
    raise ValueError(
        "No usable nucleus-size column: both 'inst_size' and 'area_px2' "
        "are absent or entirely non-positive/NaN. Expected one of them "
        "in a per-detection feature dump."
    )


def joint_scatter(df: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    size_col, size_label = _pick_size_column(df)
    print(f"  joint_scatter size column: {size_col}")

    for ax, scope_df, title in [
        (axes[0], df, "Whole-WSI"),
        (axes[1], df[in_viewport(df)], "Panel F dense viewport"),
    ]:
        oc = scope_df[scope_df["predicted_label"] == "osteocyte"].copy()
        ob = scope_df[scope_df["predicted_label"] == "osteoblast"].copy()
        ax.scatter(
            ob[size_col], ob["H_mean"],
            s=4, alpha=0.25, color=COLOR_OB,
            label=f"OB (n={len(ob):,})",
        )
        ax.scatter(
            oc[size_col], oc["H_mean"],
            s=4, alpha=0.5, color=COLOR_OC,
            label=f"OC (n={len(oc):,})",
        )
        ax.set_xlabel(size_label)
        ax.set_ylabel("H_mean")
        ax.set_title(title)
        # Only log-scale when this scope actually has positive values;
        # an empty viewport selection would otherwise raise.
        scope_vals = pd.to_numeric(scope_df[size_col], errors="coerce")
        if (scope_vals > 0).any():
            ax.set_xscale("log")
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(True, alpha=0.3, linestyle="--")

    fig.suptitle(
        "Joint inst_size × H_mean scatter — candidate lacuna gate",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(out, dpi=120, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    print(f"  joint_scatter -> {out}")


def threshold_table(df: pd.DataFrame, out: Path,
                    surface_distance_um: float = 40.0) -> None:
    """Show how many Osteocyte_pred detections each candidate H_mean
    threshold would drop, broken down by deep-bone (recovered by the
    asymmetric band, > ``surface_distance_um`` µm from surface) vs
    surface-zone."""
    oc = df[df["predicted_label"] == "osteocyte"].copy()
    surface = oc["bone_surface_dist_um"] <= surface_distance_um
    deep = oc["bone_surface_dist_um"] > surface_distance_um

    rows = []
    for q in (0.01, 0.025, 0.05, 0.075, 0.10, 0.15, 0.20, 0.25):
        thr = oc["H_mean"].quantile(q)
        drop_surface = int((surface & (oc["H_mean"] < thr)).sum())
        drop_deep = int((deep & (oc["H_mean"] < thr)).sum())
        rows.append({
            "percentile": f"{q*100:.1f}%",
            "H_mean_threshold": round(thr, 4),
            "drop_total": int((oc["H_mean"] < thr).sum()),
            "drop_surface_zone": drop_surface,
            "drop_deep_bone_recovered": drop_deep,
            "kept_total": int((oc["H_mean"] >= thr).sum()),
        })
    table = pd.DataFrame(rows)
    table.to_csv(out, index=False)
    print(f"  threshold_table -> {out}")
    print(table.to_string(index=False))


DEFAULT_INPUT_CSV = (REPO_ROOT / "output" / "diagnostics"
                     / "lacuna_features_example"
                     / "per_detection_features.csv")
DEFAULT_OUT_DIR = (REPO_ROOT / "output" / "diagnostics"
                   / "lacuna_features_example")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-csv", type=Path, default=DEFAULT_INPUT_CSV,
                    help="Per-detection feature CSV produced by "
                         "``diagnose_lacuna_features.py``.")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR,
                    help="Directory to write the histogram PNG, joint "
                         "scatter PNG, and threshold-table CSV into.")
    ap.add_argument("--surface-distance-um", type=float, default=40.0,
                    help="Bone-surface distance threshold (µm) that "
                         "splits surface-zone vs deep-bone detections "
                         "in the threshold-table breakdown and the "
                         "post-print stratification block. Defaults to "
                         "40 µm to match the project's locked surface "
                         "band; readers retargeting to a different "
                         "band should pass their value here.")
    # Backward-compatible alias for the original --csv flag.
    ap.add_argument("--csv", dest="input_csv", type=Path,
                    default=argparse.SUPPRESS,
                    help="Alias for ``--input-csv``.")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Reading {args.input_csv}")
    df = pd.read_csv(args.input_csv)
    print(f"  {len(df):,} rows, columns: {list(df.columns)}")
    print()

    # Schema validation: surface a clear error if the reader's CSV
    # is missing any of the columns the downstream analysis needs.
    REQUIRED_COLS = ["predicted_label", "H_mean", "inst_size",
                     "bone_surface_dist_um", "x_wsi", "y_wsi"]
    missing_cols = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Input CSV is missing required columns: {missing_cols}. "
            f"Expected schema includes {REQUIRED_COLS}; "
            f"got {list(df.columns)}."
        )

    print("Outputs:")
    hist_h_mean(df, args.out_dir / "h_mean_histogram.png")
    joint_scatter(df, args.out_dir / "joint_H_inst_size.png")
    threshold_table(df, args.out_dir / "threshold_table.csv",
                    surface_distance_um=args.surface_distance_um)
    print()

    # Stratify deep vs surface within Osteocyte_pred, to show whether
    # the lacuna FPs concentrate in the deep-bone tail.
    sd = args.surface_distance_um
    oc = df[df["predicted_label"] == "osteocyte"].copy()
    surface_h = oc.loc[oc["bone_surface_dist_um"] <= sd, "H_mean"].dropna()
    deep_h = oc.loc[oc["bone_surface_dist_um"] > sd, "H_mean"].dropna()
    print("Osteocyte_pred H_mean stratification:")
    print(f"  surface zone (<= {sd:g} um): n={len(surface_h):6d}  "
          f"mean {surface_h.mean():+.4f}  median {surface_h.median():+.4f}  "
          f"p5 {surface_h.quantile(0.05):+.4f}")
    print(f"  deep-bone (> {sd:g} um):    n={len(deep_h):6d}  "
          f"mean {deep_h.mean():+.4f}  median {deep_h.median():+.4f}  "
          f"p5 {deep_h.quantile(0.05):+.4f}")
    print()

    return 0


if __name__ == "__main__":
    sys.exit(main())
