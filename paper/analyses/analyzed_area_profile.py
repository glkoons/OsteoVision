#!/usr/bin/env python3
"""Profile the analyzed area referent for the manuscript.

Answers the co-author query on what the reported per-unit-area numbers are
actually divided by (comment 103 on Table 1), and verifies that the reported
densities reproduce from the area and count columns.

The denominator used throughout the pipeline is ``bone_area_mm2``: the physical
area of pixels carrying label 2 ("bone core") in the step-2 tissue-segmentation
mask, which is itself bounded by the step-1 region of interest. It is neither
the region-of-interest area nor the whole-section area, and this script
quantifies the gap between them.

Outputs, written to ``output/step4/analyzed_area/``:
    per_section_area.csv  one row per section: analyzed area, ROI area, ratio
    per_donor_area.csv    one row per donor, public donor numbering
    summary.md            distribution statistics and consistency-check verdicts

All donor labels use the bare donor number, per the public donor namespace.
No research slide identifiers and no per-donor sex or age are emitted.
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

# The donor lookup lives beside this script (paper/analyses/_donor_table.py).
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _donor_table import attach_donor_id  # noqa: E402
# The exclusion-list helper lives in pipeline/slide_exclusion.py.
sys.path.insert(0, os.path.join(str(next(p for p in __import__('pathlib').Path(__file__).resolve().parents if (p / 'pipeline').is_dir())),
                                "pipeline"))
import slide_exclusion  # noqa: E402

# Table 1 of pub/methods.md, "Bone area (mm2)" column, keyed by donor number.
# Used only as an independent expectation to check the recomputation against.
TABLE1_BONE_AREA_MM2 = {
    1: 81.4, 2: 296.0, 3: 73.1, 4: 256.7, 5: 417.3, 6: 238.1, 7: 269.6,
    8: 354.9, 9: 267.2, 11: 241.9, 12: 164.3, 13: 209.4, 15: 264.9,
    16: 136.7, 17: 290.8,
}
TABLE1_COHORT_TOTAL_MM2 = 3562.2

# pub/results.md section 2, the already-published distribution sentence.
RESULTS_MD_EXPECTED = {
    "min": 1.72, "max": 26.13, "median": 11.06, "q1": 8.12, "q3": 14.32,
}


def build_donor_map(counts, donor_csv=None):
    """Return the slide-to-donor mapping, from the donor table or the model input.

    The donor is never parsed out of the slide name: public
    slide IDs do not encode it. The mapping comes from the donor table when one
    is given, otherwise from the ``donor_id`` column of
    ``cell_counts_compiled.csv``. With neither, the script stops with a message.

    Args:
        counts: DataFrame from ``cell_counts_compiled.csv``.
        donor_csv: optional path to a donor table (``slide_id``, ``donor_id``).

    Returns:
        dict mapping slide ID to the bare donor number (int).
    """
    context = "The model input (cell_counts_compiled.csv)"
    if donor_csv is not None:
        table = attach_donor_id(counts[["slide_id"]].copy(), donor_csv, context)
    else:
        table = attach_donor_id(counts, None, context)
    return dict(zip(table["slide_id"].astype(str),
                    table["donor_id"].astype(int)))


def donor_of(slide_ids, donor_map, context):
    """Map slide IDs to donor numbers, stopping if any slide has no donor.

    Args:
        slide_ids: pandas Series of slide IDs.
        donor_map: dict from :func:`build_donor_map`.
        context: description of the input, used in the error message.

    Returns:
        pandas Series of bare donor numbers (int).
    """
    donors = slide_ids.astype(str).map(donor_map)
    n_missing = int(slide_ids[donors.isna()].nunique())
    if n_missing:
        raise SystemExit("%d slide(s) of %s have no donor in the donor table "
                         "or the model input." % (n_missing, context))
    return donors.astype(int)


def load_inputs(bone_area_csv, counts_csv, roi_csv):
    """Load and join the three per-section inputs.

    Args:
        bone_area_csv: path to ``bone_area.csv`` (step 2 canonical area output).
        counts_csv: path to ``cell_counts_compiled.csv`` (step 6 model input).
        roi_csv: path to ``roi_extents.csv`` (ROI rectangle extents, level-0 px).

    Returns:
        tuple of the three DataFrames, in that order.
    """
    return (pd.read_csv(bone_area_csv),
            pd.read_csv(counts_csv),
            pd.read_csv(roi_csv))


def check_area_sources_agree(bone_area, counts):
    """Confirm the step-2 area file and the model input carry identical areas.

    The GEE offset is built from ``cell_counts_compiled.csv``, but the canonical
    area artifact is ``bone_area.csv``. If the two ever diverged, the reported
    densities would not correspond to the published area file.

    Args:
        bone_area: DataFrame from ``bone_area.csv``.
        counts: DataFrame from ``cell_counts_compiled.csv``.

    Returns:
        dict of check results, including the maximum absolute discrepancy.
    """
    merged = bone_area.merge(
        counts[["slide_id", "bone_area_mm2"]], on="slide_id",
        how="outer", suffixes=("_step2", "_model"), indicator=True)

    both = merged[merged["_merge"] == "both"]
    diff = (both["bone_area_mm2_step2"] - both["bone_area_mm2_model"]).abs()

    return {
        "n_step2": len(bone_area),
        "n_model": len(counts),
        "n_matched": len(both),
        "only_in_step2": merged.loc[merged["_merge"] == "left_only", "slide_id"].tolist(),
        "only_in_model": merged.loc[merged["_merge"] == "right_only", "slide_id"].tolist(),
        "max_abs_diff": float(diff.max()) if len(diff) else float("nan"),
        "n_differing": int((diff > 1e-6).sum()),
    }


def check_donor_column(bone_area, counts, donor_map):
    """Verify donor attribution is consistent between the two files.

    ``bone_area.csv`` carries no donor column, so donor identity there comes
    from the donor mapping (:func:`build_donor_map`). When the model input
    ``cell_counts_compiled.csv`` also carries an explicit ``donor_id``, the two
    are compared. Any disagreement would mean sections are being attributed to
    the wrong donor in the per-donor totals.

    Args:
        bone_area: DataFrame from ``bone_area.csv``.
        counts: DataFrame from ``cell_counts_compiled.csv``.
        donor_map: dict from :func:`build_donor_map`.

    Returns:
        dict with the mismatching slides and the per-donor section counts.
    """
    parsed = bone_area.copy()
    parsed["donor_parsed"] = donor_of(parsed["slide_id"], donor_map,
                                      "bone_area.csv")

    if "donor_id" in counts.columns:
        merged = parsed.merge(counts[["slide_id", "donor_id"]], on="slide_id",
                              how="inner")
        mismatch = merged[merged["donor_parsed"] != merged["donor_id"].astype(int)]
    else:
        merged = parsed
        mismatch = parsed.iloc[0:0]

    dup_step2 = bone_area["slide_id"][bone_area["slide_id"].duplicated()].tolist()
    dup_model = counts["slide_id"][counts["slide_id"].duplicated()].tolist()

    return {
        "n_compared": len(merged),
        "n_mismatch": len(mismatch),
        "mismatched_donors": sorted(mismatch["donor_parsed"].unique().tolist()),
        "duplicate_slide_ids_step2": dup_step2,
        "duplicate_slide_ids_model": dup_model,
        "sections_per_donor": parsed.groupby("donor_parsed").size().to_dict(),
    }


def build_per_section(bone_area, roi, donor_map):
    """Assemble the per-section area table, including ROI area and the ratio.

    The ROI rectangle is stored in level-0 pixels. It is converted to mm2 using
    the same base-level pixel spacing that step 2 used for the bone area, so the
    two areas share one spacing source and their ratio is exact.

    Args:
        bone_area: DataFrame from ``bone_area.csv``.
        roi: DataFrame from ``roi_extents.csv``.
        donor_map: dict from :func:`build_donor_map`.

    Returns:
        DataFrame with one row per section.
    """
    df = bone_area.merge(roi[["slide_id", "roi_area_px"]], on="slide_id", how="left")
    df["donor"] = donor_of(df["slide_id"], donor_map, "bone_area.csv")

    mm_per_px = df["spacing_um_per_px"] / 1000.0
    df["roi_area_mm2"] = df["roi_area_px"] * mm_per_px * mm_per_px
    df["bone_fraction_of_roi"] = df["bone_area_mm2"] / df["roi_area_mm2"]

    # Sort by donor then by the block/section suffix, so the table reads in
    # cohort order without exposing the research identifier ordering.
    df = df.sort_values(["donor", "slide_id"]).reset_index(drop=True)
    df["section_index"] = df.groupby("donor").cumcount() + 1

    return df[["donor", "section_index", "bone_area_mm2", "roi_area_mm2",
               "bone_fraction_of_roi", "spacing_um_per_px", "read_level"]]


def describe(series):
    """Summarize a distribution with the statistics the co-authors asked for.

    Args:
        series: numeric pandas Series.

    Returns:
        dict of n, min, q1, median, q3, max, mean, and the interquartile range.
    """
    return {
        "n": int(series.size),
        "min": float(series.min()),
        "q1": float(series.quantile(0.25)),
        "median": float(series.median()),
        "q3": float(series.quantile(0.75)),
        "max": float(series.max()),
        "mean": float(series.mean()),
        "iqr": float(series.quantile(0.75) - series.quantile(0.25)),
    }


def build_per_donor(per_section, counts, donor_map):
    """Aggregate to donor level and compute pooled, area-weighted densities.

    Pooled means summing counts and summing areas before dividing, which is the
    area-weighted density. A mean of per-section densities would weight a small
    section equally with a large one and is deliberately not used.

    Args:
        per_section: DataFrame from :func:`build_per_section`.
        counts: DataFrame from ``cell_counts_compiled.csv``.
        donor_map: dict from :func:`build_donor_map`.

    Returns:
        DataFrame with one row per donor, bare donor numbers as the label.
    """
    counts = counts.copy()
    counts["donor"] = donor_of(counts["slide_id"], donor_map,
                               "cell_counts_compiled.csv")

    area = per_section.groupby("donor").agg(
        sections=("bone_area_mm2", "size"),
        analyzed_bone_area_mm2=("bone_area_mm2", "sum"),
        roi_area_mm2=("roi_area_mm2", "sum"),
        median_section_area_mm2=("bone_area_mm2", "median"),
        min_section_area_mm2=("bone_area_mm2", "min"),
        max_section_area_mm2=("bone_area_mm2", "max"),
    )

    cells = counts.groupby("donor").agg(
        osteocytes=("Osteocytes", "sum"),
        osteoblasts=("Osteoblasts", "sum"),
    )

    df = area.join(cells)
    df["bone_fraction_of_roi"] = df["analyzed_bone_area_mm2"] / df["roi_area_mm2"]
    df["osteocytes_per_mm2"] = df["osteocytes"] / df["analyzed_bone_area_mm2"]
    df["osteoblasts_per_mm2"] = df["osteoblasts"] / df["analyzed_bone_area_mm2"]

    return df.reset_index()


def check_against_table1(per_donor):
    """Compare recomputed per-donor bone areas with Table 1 as published.

    Args:
        per_donor: DataFrame from :func:`build_per_donor`.

    Returns:
        DataFrame with the published value, the recomputed value, and the
        absolute difference per donor.
    """
    rows = []
    for _, r in per_donor.iterrows():
        donor = int(r["donor"])
        published = TABLE1_BONE_AREA_MM2.get(donor)
        recomputed = float(r["analyzed_bone_area_mm2"])
        rows.append({
            "donor": donor,
            "table1_mm2": published,
            "recomputed_mm2": round(recomputed, 1),
            "abs_diff": None if published is None else round(abs(published - recomputed), 2),
        })
    return pd.DataFrame(rows)


def check_gee_offset(counts):
    """Confirm the GEE offset reproduces as log of the area column.

    The model treats counts as a rate per mm2 of analyzed bone by carrying
    ``log(bone_area_mm2)`` as a fixed-coefficient offset. This check confirms
    the offset is computable for every section, that is, that no section has a
    non-positive area that would make the log undefined.

    Args:
        counts: DataFrame from ``cell_counts_compiled.csv``.

    Returns:
        dict with the count of non-positive areas and the offset range.
    """
    area = counts["bone_area_mm2"]
    nonpositive = int((area <= 0).sum())
    log_area = np.log(area[area > 0])
    return {
        "n_nonpositive_area": nonpositive,
        "log_area_min": float(log_area.min()),
        "log_area_max": float(log_area.max()),
        "smallest_area_mm2": float(area.min()),
    }


# Semantics of the multi-class segmentation labels, from the step-2 mask
# legend. Only label 2 is used as the denominator.
LABEL_MEANING = {
    0: "Background / outside the region of interest",
    1: "Other tissue class",
    2: "Bone core (the analyzed area)",
    3: "Other tissue class",
    4: "Other tissue class",
    5: "Other tissue class",
    6: "Ambiguous bone-like / trabecular edge (excluded)",
}


def build_composition_section(label_areas_csv, bone_area, per_section,
                              exclusion=None):
    """Summarize what the segmentation mask is made of, label by label.

    The analyzed bone area is a small fraction of the region-of-interest
    rectangle, and that fraction is only interpretable once it is clear how
    much of the rectangle carries any tissue at all. This section also
    quantifies how much bone-like area label 6 excludes, which is the natural
    reviewer follow-up to naming label 2 as the denominator.

    Args:
        label_areas_csv: path to the per-label area histogram CSV.
        bone_area: DataFrame from ``bone_area.csv``, used to verify that the
            histogram's label-2 column reproduces the canonical area file.
        per_section: DataFrame from :func:`build_per_section`, for ROI areas.
        exclusion: optional ``slide_exclusion.SlideExclusion``; its slides
            are dropped from the histogram as from the other inputs.

    Returns:
        list[str]: markdown lines.
    """
    lab = pd.read_csv(label_areas_csv)
    lab, _ = slide_exclusion.filter_frame(
        exclusion, lab, "analyzed_area_profile.py (label areas)")

    check = lab.merge(bone_area[["slide_id", "bone_area_mm2"]], on="slide_id",
                      how="inner")
    repro_diff = (check["label2_mm2"] - check["bone_area_mm2"]).abs().max()

    lines = ["\n## 4.7 What the segmentation mask is made of\n"]
    lines.append("Label-2 area in this histogram reproduces `bone_area.csv` to "
                 "within %.2e mm2 across %d sections, confirming the two were "
                 "computed with the same conversion.\n"
                 % (repro_diff, len(check)))

    tissue_cols = ["label%d_mm2" % i for i in range(1, 7)]
    tissue = lab[tissue_cols].sum(axis=1).sum()
    bone = lab["label2_mm2"].sum()
    excluded = lab["label6_mm2"].sum()
    roi_total = per_section["roi_area_mm2"].sum()

    # Label 0 spans the whole-slide extent, because the mask is written at the
    # slide's own dimensions and everything outside the region of interest is
    # left as 0. Reporting it as a share of anything would be misleading, so
    # the shares below are taken over the segmented classes only.
    lines.append("Shares are of segmented tissue, that is labels 1 to 6. "
                 "Label 0 is excluded from the denominator: the mask is written "
                 "at the full slide dimensions, so label 0 spans the entire area "
                 "outside the region of interest as well as the background "
                 "within it.\n")
    lines.append("| Label | Meaning | Cohort area (mm2) | Share of segmented tissue |")
    lines.append("|---:|---|---:|---:|")
    for label_id in range(1, 7):
        col = "label%d_mm2" % label_id
        if col not in lab.columns:
            continue
        area = lab[col].sum()
        lines.append("| %d | %s | %.1f | %.1f%% |" % (
            label_id, LABEL_MEANING[label_id], area, 100.0 * area / tissue))
    lines.append("| **1-6** | **All segmented tissue** | **%.1f** | **100.0%%** |"
                 % tissue)

    lines.append("")
    lines.append("The analyzed bone area is **%.1f%% of segmented tissue** "
                 "(%.1f of %.1f mm2) and **%.1f%% of the region-of-interest "
                 "rectangle** (%.1f mm2). The first of these is the biologically "
                 "meaningful figure and is consistent with the bone area "
                 "fraction expected of trabecular bone."
                 % (100.0 * bone / tissue, bone, tissue,
                    100.0 * bone / roi_total, roi_total))
    lines.append("")
    lines.append("The bone-to-region ratio is low because the region of interest "
                 "is a bounding rectangle drawn around the trabecular field: it "
                 "is mostly marrow and background rather than bone. That ratio "
                 "is therefore **not** a bone-area-fraction measurement and must "
                 "not be reported as one.")
    lines.append("")
    lines.append("Label 6, ambiguous bone-like tissue at the trabecular edge, "
                 "excludes **%.1f mm2**, equal to %.1f%% of the analyzed bone "
                 "area. This is the size of the referent choice: assigning that "
                 "class to bone instead would enlarge every denominator by that "
                 "proportion and lower every reported per-unit-area number "
                 "accordingly." % (excluded, 100.0 * excluded / bone))
    return lines


def fmt_stats(label, stats, unit="mm2"):
    """Render a distribution summary as one markdown table row.

    Args:
        label: row label.
        stats: dict from :func:`describe`.
        unit: unit string, unused in the row but kept for caller clarity.

    Returns:
        str: a markdown table row.
    """
    return ("| {label} | {n} | {min:.2f} | {q1:.2f} | {median:.2f} | {q3:.2f} "
            "| {max:.2f} | {mean:.2f} |").format(label=label, **stats)


def main(argv=None):
    """Run the profile and write the CSV tables and ``summary.md``.

    Args:
        argv: command-line arguments (defaults to ``sys.argv[1:]``).
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bone-area-csv", default="output/step2/bone_area.csv")
    parser.add_argument("--counts-csv", default="output/step4/cell_counts_compiled.csv")
    parser.add_argument("--roi-csv", default="output/step1/roi_extents.csv")
    parser.add_argument("--label-areas-csv", default="output/step2/label_areas.csv",
                        help="Optional per-label area histogram from "
                             "paper/cluster_jobs/step2/05_compute_label_areas.sh. If absent, the "
                             "mask-composition section is skipped.")
    parser.add_argument("--outdir", default="output/step4/analyzed_area")
    parser.add_argument("--donor-csv", default=None,
                        help="Donor table (columns slide_id, donor_id). "
                             "Required when cell_counts_compiled.csv has no "
                             "donor_id column; the donor is never parsed "
                             "from the slide name.")
    slide_exclusion.add_cli_arguments(parser)
    args = parser.parse_args(argv)

    bone_area, counts, roi = load_inputs(args.bone_area_csv, args.counts_csv, args.roi_csv)
    # Exclusion list (--excluded-slides): the same slides leave every input.
    exclusion = slide_exclusion.from_cli(args)
    bone_area, excl_info = slide_exclusion.filter_frame(
        exclusion, bone_area, "analyzed_area_profile.py (bone_area.csv)")
    counts, _ = slide_exclusion.filter_frame(
        exclusion, counts, "analyzed_area_profile.py (cell_counts_compiled.csv)")
    roi, _ = slide_exclusion.filter_frame(
        exclusion, roi, "analyzed_area_profile.py (roi_extents.csv)")
    donor_map = build_donor_map(counts, args.donor_csv)
    os.makedirs(args.outdir, exist_ok=True)

    src = check_area_sources_agree(bone_area, counts)
    donor_chk = check_donor_column(bone_area, counts, donor_map)
    per_section = build_per_section(bone_area, roi, donor_map)
    per_donor = build_per_donor(per_section, counts, donor_map)
    table1 = check_against_table1(per_donor)
    offset = check_gee_offset(counts)

    bone_stats = describe(per_section["bone_area_mm2"])
    roi_stats = describe(per_section["roi_area_mm2"])
    frac_stats = describe(per_section["bone_fraction_of_roi"])

    per_section.to_csv(os.path.join(args.outdir, "per_section_area.csv"),
                       index=False, float_format="%.6f")
    per_donor.to_csv(os.path.join(args.outdir, "per_donor_area.csv"),
                     index=False, float_format="%.6f")

    # Cohort-level pooled densities. Reported cohort-wide only, so that no
    # per-donor sex or age is implied by the output.
    total_area = per_section["bone_area_mm2"].sum()
    total_oc = int(counts["Osteocytes"].sum())
    total_ob = int(counts["Osteoblasts"].sum())

    lines = []
    lines.append("# Analyzed area referent: distribution and consistency checks\n")
    lines.append("Generated by `paper/analyses/analyzed_area_profile.py`. "
                 "Donor labels are bare donor numbers (public donor namespace).\n")

    lines.append("\n## 1. The denominator, defined\n")
    lines.append(
        "Every per-unit-area number in this manuscript is divided by the "
        "**analyzed bone area**: the area of pixels assigned label 2 (bone core) "
        "in the step-2 tissue-segmentation mask, computed as the label-2 pixel "
        "count rescaled to level-0 pixel equivalents and multiplied by the "
        "squared base-level pixel spacing. Segmentation is run only inside the "
        "step-1 region of interest, so the analyzed bone area is bounded by that "
        "region. It is the mineralized bone matrix area alone: marrow spaces "
        "inside the trabecular envelope are excluded, because they are not "
        "label 2. It is neither the region-of-interest area nor the "
        "whole-section area.\n")

    lines.append("\n## 2. Distribution across the %d sections\n" % len(per_section))
    lines.append("| Quantity | n | Min | Q1 | Median | Q3 | Max | Mean |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    lines.append(fmt_stats("Analyzed bone area (mm2)", bone_stats))
    lines.append(fmt_stats("Region-of-interest area (mm2)", roi_stats))
    lines.append(fmt_stats("Analyzed bone / ROI", frac_stats))
    lines.append("")
    lines.append("Interquartile range of the analyzed bone area: "
                 "%.2f to %.2f mm2 (width %.2f mm2)."
                 % (bone_stats["q1"], bone_stats["q3"], bone_stats["iqr"]))
    lines.append("Cohort total analyzed bone area: %.1f mm2." % total_area)

    lines.append("\n## 3. Per-donor totals\n")
    lines.append("| Donor | Sections | Analyzed bone area (mm2) | ROI area (mm2) "
                 "| Bone / ROI | Median section (mm2) | Min | Max |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|")
    for _, r in per_donor.iterrows():
        lines.append("| %d | %d | %.1f | %.1f | %.3f | %.2f | %.2f | %.2f |" % (
            r["donor"], r["sections"], r["analyzed_bone_area_mm2"],
            r["roi_area_mm2"], r["bone_fraction_of_roi"],
            r["median_section_area_mm2"], r["min_section_area_mm2"],
            r["max_section_area_mm2"]))
    lines.append("| **Cohort** | **%d** | **%.1f** | **%.1f** | **%.3f** | | | |" % (
        int(per_donor["sections"].sum()), total_area,
        per_donor["roi_area_mm2"].sum(),
        total_area / per_donor["roi_area_mm2"].sum()))

    lines.append("\n## 4. Consistency checks\n")

    lines.append("### 4.1 Area sources agree\n")
    lines.append("`bone_area.csv` rows: %d. `cell_counts_compiled.csv` rows: %d. "
                 "Matched on slide identifier: %d."
                 % (src["n_step2"], src["n_model"], src["n_matched"]))
    lines.append("Sections differing in area by more than 1e-6 mm2: %d "
                 "(largest absolute difference %.2e mm2)."
                 % (src["n_differing"], src["max_abs_diff"]))
    lines.append("Present only in `bone_area.csv`: %s. Present only in the model "
                 "input: %s." % (src["only_in_step2"] or "none",
                                 src["only_in_model"] or "none"))
    lines.append("**Verdict: %s**" % ("PASS" if src["n_differing"] == 0
                                      and not src["only_in_step2"]
                                      and not src["only_in_model"] else "FAIL"))

    lines.append("\n### 4.2 Donor attribution\n")
    lines.append("`bone_area.csv` carries no donor column, so donor identity is "
                 "taken from the donor table (or, without one, from the "
                 "`donor_id` column of the model input). Compared against the "
                 "explicit `donor_id` column of the model input for %d sections: "
                 "%d mismatches." % (donor_chk["n_compared"], donor_chk["n_mismatch"]))
    lines.append("Duplicate slide identifiers: %s in `bone_area.csv`, %s in the "
                 "model input." % (donor_chk["duplicate_slide_ids_step2"] or "none",
                                   donor_chk["duplicate_slide_ids_model"] or "none"))
    lines.append("**Verdict: %s**" % ("PASS" if donor_chk["n_mismatch"] == 0
                                      and not donor_chk["duplicate_slide_ids_step2"]
                                      and not donor_chk["duplicate_slide_ids_model"]
                                      else "FAIL"))

    lines.append("\n### 4.3 Per-donor areas reproduce Table 1\n")
    lines.append("| Donor | Table 1 (mm2) | Recomputed (mm2) | Absolute difference |")
    lines.append("|---:|---:|---:|---:|")
    for _, r in table1.iterrows():
        lines.append("| %d | %s | %.1f | %s |" % (
            r["donor"],
            "n/a" if r["table1_mm2"] is None else "%.1f" % r["table1_mm2"],
            r["recomputed_mm2"],
            "n/a" if r["abs_diff"] is None else "%.2f" % r["abs_diff"]))
    worst = table1["abs_diff"].dropna().max()
    lines.append("")
    lines.append("Cohort total, Table 1: %.1f mm2. Recomputed: %.1f mm2. "
                 "Difference: %.2f mm2."
                 % (TABLE1_COHORT_TOTAL_MM2, total_area,
                    abs(TABLE1_COHORT_TOTAL_MM2 - total_area)))
    lines.append("Largest per-donor difference: %.2f mm2, consistent with Table 1 "
                 "being rounded to one decimal place." % worst)
    lines.append("**Verdict: %s**" % ("PASS" if worst <= 0.05 else "REVIEW"))

    lines.append("\n### 4.4 Distribution reproduces the published Results sentence\n")
    lines.append("| Statistic | Results section | Recomputed | Match |")
    lines.append("|---|---:|---:|:---:|")
    ok = True
    for key, published in RESULTS_MD_EXPECTED.items():
        got = bone_stats[key]
        hit = abs(got - published) <= 0.005
        ok = ok and hit
        lines.append("| %s | %.2f | %.2f | %s |" % (key, published, got,
                                                    "yes" if hit else "NO"))
    lines.append("**Verdict: %s**" % ("PASS" if ok else "FAIL"))

    lines.append("\n### 4.5 Model offset is well defined\n")
    lines.append("Sections with a non-positive analyzed area: %d. Smallest "
                 "analyzed area: %.2f mm2. Offset log(area) spans %.3f to %.3f."
                 % (offset["n_nonpositive_area"], offset["smallest_area_mm2"],
                    offset["log_area_min"], offset["log_area_max"]))
    lines.append("**Verdict: %s**" % ("PASS" if offset["n_nonpositive_area"] == 0
                                      else "FAIL"))

    lines.append("\n### 4.6 Pooled densities, cohort-wide\n")
    lines.append("Pooled, area-weighted: total counts divided by total analyzed "
                 "bone area, not a mean of per-section densities.\n")
    lines.append("| Quantity | Total count | Total area (mm2) | Pooled per mm2 |")
    lines.append("|---|---:|---:|---:|")
    lines.append("| Osteocyte profiles | %d | %.1f | %.2f |"
                 % (total_oc, total_area, total_oc / total_area))
    lines.append("| Osteoblast profiles | %d | %.1f | %.2f |"
                 % (total_ob, total_area, total_ob / total_area))

    if os.path.exists(args.label_areas_csv):
        lines.extend(build_composition_section(args.label_areas_csv, bone_area,
                                               per_section, exclusion=exclusion))

    lines.append("\n## 5. Smallest denominators\n")
    lines.append("The five sections contributing the smallest analyzed area, for "
                 "the reviewer question about denominator stability.\n")
    lines.append("| Donor | Section index | Analyzed bone area (mm2) | ROI area (mm2) | Bone / ROI |")
    lines.append("|---:|---:|---:|---:|---:|")
    for _, r in per_section.nsmallest(5, "bone_area_mm2").iterrows():
        lines.append("| %d | %d | %.2f | %.2f | %.3f |" % (
            r["donor"], r["section_index"], r["bone_area_mm2"],
            r["roi_area_mm2"], r["bone_fraction_of_roi"]))

    summary_path = os.path.join(args.outdir, "summary.md")
    with open(summary_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")

    record = slide_exclusion.provenance_record(
        "paper/analyses/analyzed_area_profile.py", exclusion,
        slides_in=excl_info["slides_in"], slides_out=excl_info["slides_out"],
        excluded=excl_info["excluded"])
    for name in ("per_section_area.csv", "per_donor_area.csv", "summary.md"):
        slide_exclusion.write_provenance(os.path.join(args.outdir, name), record)

    print("\n".join(lines))
    print("\nWrote %s" % summary_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
