"""Training-band sensitivity sweep for Step 6 classifier (reviewer defense).

Re-runs donor-level LOO-CV + permutation test at multiple
``surface_band_um`` values (0, 5, 10, 20, 40 µm by default) for BOTH
the 4-feature baseline and the shipped 9-feature intensity logistic.
Writes one summary CSV with mean_auc, std_auc, permutation_p, n_donors,
and per-band OB/OC training-set counts — the table that answers
"why 40 µm, not 20 or 10".

Reuses ``paper/analyses/step6_loo_cv.py`` via subprocess for each band-
feature combination (10 total). The per-fold CSVs land in band-
specific subdirectories so nothing is overwritten.

Usage
-----
    python paper/analyses/band_sensitivity_sweep.py \
        --labeled-csv /path/to/labeled_with_intensity.csv \
        --output-dir /path/to/band_sensitivity \
        --donor-csv /path/to/donor_metadata.csv \
        [--bands 0,5,10,20,40] \
        [--n-perm 200]

Runtime: ~80 min per band-feature combo (20 min LOO + ~60 min 200-
perm) × 10 combos ≈ 13 hours sequential. A --qos=low SLURM job
works fine; if wall time is tight, pass ``--n-perm 0`` for a
LOO-only sweep (~3.5 hours).

Outputs
-------
``band_sensitivity_summary.csv``
    one row per (band_um, feature_set) combination, columns:
    band_um, feature_set, n_features, n_ob_train, n_oc_train,
    n_total_train, mean_auc, std_auc, permutation_p,
    n_perm, n_donors.
``band_{um:02d}_{4feat|9feat}/``  (one subdirectory per combo)
    ``loo_cv_per_fold.csv``, ``loo_cv_summary.csv``,
    ``permutation_auc.csv``.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd


FEATURES_4 = [
    "bone_surface_dist_um",
    "area_px2",
    "circularity",
    "bbox_eccentricity",
]
FEATURES_9 = FEATURES_4 + [
    "H_mean", "H_std", "E_mean", "E_std", "HE_ratio",
]

REPO_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pipeline").is_dir())
LOO_SCRIPT = Path(__file__).resolve().parent / "step6_loo_cv.py"

# The donor lookup lives beside this script (paper/analyses/_donor_table.py).
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _donor_table import DONOR_REQUIRED  # noqa: E402
# The exclusion-list helper lives in pipeline/slide_exclusion.py.
sys.path.insert(0, str(REPO_ROOT / "pipeline"))
import slide_exclusion  # noqa: E402


def filter_by_band(df: pd.DataFrame, band_um: float) -> pd.DataFrame:
    """Keep rows whose bone-surface distance falls inside the band.

    Distance convention: positive = outside bone (toward marrow),
    negative = inside bone. A band of N µm keeps every row with
    ``bone_surface_dist_um <= N`` — i.e. osteocytes (inside bone) plus
    surface cells within N µm above the bone surface.
    """
    if "bone_surface_dist_um" not in df.columns:
        raise SystemExit(
            "Labeled CSV missing bone_surface_dist_um column — "
            "can't apply a surface-band filter without it.",
        )
    return df[df["bone_surface_dist_um"] <= band_um].reset_index(drop=True)


def count_labels(df: pd.DataFrame) -> tuple[int, int]:
    """Return (n_osteoblast, n_osteocyte) in gt_label column."""
    if "gt_label" not in df.columns:
        return (0, 0)
    lower = df["gt_label"].astype(str).str.strip().str.lower()
    return int((lower == "osteoblast").sum()), int((lower == "osteocyte").sum())


def run_loo(
    filtered_csv: Path, features: list[str], out_dir: Path, n_perm: int,
    donor_csv: Path | None = None,
) -> dict:
    """Invoke step6_loo_cv.py and parse its summary CSV.

    Args:
        filtered_csv: band-filtered labeled CSV.
        features: feature columns.
        out_dir: output folder of this band and feature set.
        n_perm: permutation iterations (0 skips the test).
        donor_csv: donor table passed on as ``--donor-csv`` (required when
            the labeled CSV has no ``donor_id`` column).

    Returns:
        dict: the single row of ``loo_cv_summary.csv``.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, str(LOO_SCRIPT),
        "--labeled-csv", str(filtered_csv),
        "--features", ",".join(features),
        "--model", "logistic",
        "--standardize",
        "--n-perm", str(n_perm),
        "--output-dir", str(out_dir),
    ]
    if donor_csv is not None:
        cmd += ["--donor-csv", str(donor_csv)]
    print(f"[invoke] {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)
    summary_csv = out_dir / "loo_cv_summary.csv"
    summary = pd.read_csv(summary_csv).iloc[0].to_dict()
    return summary


def main(argv=None) -> None:
    """Run the band sweep and write ``band_sensitivity_summary.csv``.

    Args:
        argv: command-line arguments (defaults to ``sys.argv[1:]``).
    """
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--labeled-csv", type=Path, required=True,
                    help="Step 6 labeled_with_intensity.csv (or 4-feature "
                         "equivalent) — must carry bone_surface_dist_um.")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--bands", type=str, default="0,5,10,20,40",
                    help="Comma-separated surface-band values in µm.")
    ap.add_argument("--n-perm", type=int, default=200,
                    help="Permutation iterations per combo. 0 disables "
                         "the permutation test (LOO only).")
    ap.add_argument("--feature-sets", type=str, default="4feat,9feat",
                    help="Which feature sets to run. Default: both.")
    ap.add_argument("--donor-csv", type=Path, default=None,
                    help="Donor table (columns slide_id, donor_id; layout of "
                         "pipeline/step6_statistics/donor_metadata.csv), "
                         "passed on to step6_loo_cv.py. Required when the "
                         "labeled CSV has no donor_id column.")
    slide_exclusion.add_cli_arguments(ap)
    args = ap.parse_args(argv)

    bands = [float(b) for b in args.bands.split(",")]
    feature_sets = args.feature_sets.split(",")

    df_full = pd.read_csv(args.labeled_csv)
    print(f"[load] {args.labeled_csv}: {len(df_full)} rows", flush=True)
    # Exclusion list (--excluded-slides), applied once here so the per-band
    # tables, the label counts and every LOO-CV run see the same slides.
    exclusion = slide_exclusion.from_cli(args)
    df_full, excl_info = slide_exclusion.filter_frame(
        exclusion, df_full, "band_sensitivity_sweep.py (labeled CSV)",
        require="all_or_none")
    # Stop before any band runs: otherwise every LOO-CV subprocess would
    # stop for want of a donor and the summary would come out empty.
    if "donor_id" not in df_full.columns and args.donor_csv is None:
        raise SystemExit(DONOR_REQUIRED.format(context="The labeled CSV"))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for band in bands:
        filtered = filter_by_band(df_full, band)
        n_ob, n_oc = count_labels(filtered)
        print(f"[band {band:.0f} µm] OB={n_ob}, OC={n_oc}, total={len(filtered)}",
              flush=True)

        filtered_csv = args.output_dir / f"labeled_band_{int(band):02d}um.csv"
        filtered.to_csv(filtered_csv, index=False)

        for fs_name in feature_sets:
            feats = FEATURES_4 if fs_name == "4feat" else FEATURES_9
            missing = [f for f in feats if f not in filtered.columns]
            if missing:
                print(f"  [skip {fs_name}] missing columns: {missing}",
                      flush=True)
                continue

            combo_dir = args.output_dir / f"band_{int(band):02d}_{fs_name}"
            try:
                summary = run_loo(filtered_csv, feats, combo_dir, args.n_perm,
                                  donor_csv=args.donor_csv)
            except subprocess.CalledProcessError as e:
                print(f"  [fail {fs_name}] return code {e.returncode}",
                      flush=True)
                continue

            rows.append({
                "band_um": band,
                "feature_set": fs_name,
                "n_features": len(feats),
                "n_ob_train": n_ob,
                "n_oc_train": n_oc,
                "n_total_train": len(filtered),
                "mean_auc": summary.get("mean_auc"),
                "std_auc": summary.get("std_auc"),
                "permutation_p": summary.get("permutation_p"),
                "n_perm": args.n_perm,
                "n_donors": summary.get("n_donors"),
            })

    summary_df = pd.DataFrame(rows)
    out = args.output_dir / "band_sensitivity_summary.csv"
    summary_df.to_csv(out, index=False)
    slide_exclusion.write_provenance(out, slide_exclusion.provenance_record(
        "paper/analyses/band_sensitivity_sweep.py", exclusion,
        slides_in=excl_info["slides_in"], slides_out=excl_info["slides_out"],
        excluded=excl_info["excluded"],
        extra={"labeled_csv_sha256": slide_exclusion.file_sha256(args.labeled_csv)}))
    print(f"\n[write] {out}")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
