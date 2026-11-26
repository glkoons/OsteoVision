"""
step6_gee.py — Sex and Age Effects on Bone Cell Density
OsteoVision Pipeline — Step 6

Takes slide-level cell counts and bone area measurements, fits a
Negative Binomial Generalised Estimating Equation (GEE) model per cell type,
and reports rate ratios (RR) for sex and age effects.  Also generates
publication-ready figures (violin plots, correlation heatmap, CLR scatter).

Statistical model
-----------------
GEE with Negative Binomial family, Exchangeable correlation structure,
and log(bone_area_mm2) as an offset to normalise for tissue area.

    cell_count ~ sex + age + block_id
    groups = donor_id
    offset = log(bone_area_mm2)

This accounts for:
  • Count data        → Negative Binomial family
  • Repeated measures → GEE with donor-level clustering
  • Tissue area       → offset term (density-on-log scale)
  • Batch effects     → block_id as a fixed covariate

Dependencies
------------
pandas >= 1.3
numpy >= 1.24
statsmodels >= 0.13
matplotlib >= 3.5
scipy >= 1.7       (for CLR ellipse eigendecomposition)
pyyaml >= 6.0
"""

import csv
import logging
import platform
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")   # non-interactive backend — safe for scripts and HPC
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

# Shared exclusion-list helper (pipeline/slide_exclusion.py), one folder up.
_PIPELINE_DIR = str(Path(__file__).resolve().parent.parent)
if _PIPELINE_DIR not in sys.path:
    sys.path.insert(0, _PIPELINE_DIR)
import slide_exclusion  # noqa: E402

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Figure palette — Okabe-Ito, per paper/figures/figure_specs.md
# ---------------------------------------------------------------------------
# Module-local so this shipped pipeline file stays independent of the
# publication-side helpers in paper/figures/_common.py. §Sex differences:
# male = #0072B2 with '//' hatch, female = #009E73. §Reference line
# labels: #999999 grey, '--' dashed.
SEX_COLORS_SPEC = {"F": "#009E73", "M": "#0072B2"}
SEX_HATCH_SPEC = {"F": "", "M": "//"}
SEX_MARKER_SPEC = {"F": "o", "M": "s"}
REFERENCE_GREY = "#999999"


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

def load_config(config_path):
    """Load and validate the YAML configuration file.

    Args:
        config_path (str or Path): Path to the config.yaml file.

    Returns:
        dict: Validated configuration dictionary.

    Raises:
        FileNotFoundError: If the config file does not exist.
        ValueError: If a required key is missing.
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(
            f"Config file not found: {config_path}\n"
            "Copy config_template.yaml to config.yaml and fill in your paths."
        )

    with open(config_path, encoding="utf-8") as fh:
        config = yaml.safe_load(fh)

    required = ["input_csv", "output_dir"]
    missing = [k for k in required if k not in config]
    if missing:
        raise ValueError(
            f"Config is missing required keys: {missing}\n"
            "See config_template.yaml for the full list of settings."
        )

    # Remembered so each output's provenance record can hash the config.
    config["_config_path"] = str(config_path)
    return config


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_cell_data(csv_path, required_cols=None):
    """Load the compiled cell-count CSV and verify required columns.

    The CSV must contain one row per slide, with cell type counts and
    bone area as separate columns.  Donor metadata (sex, age, block) must
    also be present.

    Args:
        csv_path (str or Path): Path to the input CSV file.
        required_cols (list of str, optional): Column names that must be
            present.  Raises ValueError if any are missing.

    Returns:
        pd.DataFrame: Loaded data.

    Raises:
        FileNotFoundError: If the CSV does not exist.
        ValueError: If required columns are missing.
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Input CSV not found: {csv_path}\n"
            "Provide the compiled cell counts CSV produced upstream."
        )

    df = pd.read_csv(csv_path)

    if required_cols:
        missing = [c for c in required_cols if c not in df.columns]
        if missing:
            raise ValueError(
                f"Input CSV is missing required columns: {missing}\n"
                f"Found columns: {list(df.columns)}"
            )

    return df


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------

def prepare_long_format(
    df,
    cell_type_cols,
    donor_col="donor_id",
    sex_col="sex",
    age_col="age",
    block_col="block_id",
    slide_col="slide_id",
    bone_area_col="bone_area_mm2",
):
    """Reshape cell counts to long format and add derived columns.

    Converts the wide-format input (one column per cell type) to a long
    format with one row per (slide × cell type).  Adds:
      • ``log_area``       — log(bone_area_mm2), used as the GEE offset
      • ``density_per_mm2`` — count / bone_area (for visualisation)

    The sex column is set as an ordered Categorical with "M" as the
    reference level so that statsmodels reports the female-vs-male rate ratio.

    Args:
        df (pd.DataFrame): Wide-format data from load_cell_data().
        cell_type_cols (list of str): Column names containing cell counts.
        donor_col (str): Donor identifier column. Default: "donor_id".
        sex_col (str): Sex column (expected values "F" / "M").
            Default: "sex".
        age_col (str): Age column (continuous, years). Default: "age".
        block_col (str): Block identifier column. Default: "block_id".
        slide_col (str): Slide identifier column. Default: "slide_id".
        bone_area_col (str): Bone area column (mm²). Default:
            "bone_area_mm2".

    Returns:
        pd.DataFrame: Long-format data with columns: all id_vars plus
            ``cell_type``, ``cell_count``, ``log_area``,
            ``density_per_mm2``.

    Raises:
        ValueError: If any bone_area value is ≤ 0 (log undefined).
    """
    # Keep all metadata columns present in the dataframe
    id_cols = [
        c for c in [donor_col, sex_col, age_col, block_col, slide_col, bone_area_col]
        if c in df.columns
    ]

    df_long = df.melt(
        id_vars=id_cols,
        value_vars=cell_type_cols,
        var_name="cell_type",
        value_name="cell_count",
    )

    # Validate bone area before log-transform
    bad = df_long[bone_area_col] <= 0
    if bad.any():
        raise ValueError(
            f"{bad.sum()} rows have {bone_area_col} ≤ 0 — cannot compute log offset.\n"
            "Check that bone area values are positive for all slides."
        )

    df_long["log_area"] = np.log(df_long[bone_area_col])
    df_long["density_per_mm2"] = df_long["cell_count"] / df_long[bone_area_col]

    # Set sex as ordered Categorical so "M" is the reference level in models
    df_long[sex_col] = pd.Categorical(df_long[sex_col], categories=["M", "F"])

    return df_long


# ---------------------------------------------------------------------------
# Statistical modelling
# ---------------------------------------------------------------------------

def run_gee_model(df_sub, formula_rhs, groups_col, nb_alpha=1.0, gee_maxiter=200):
    """Fit a Negative Binomial GEE model for one cell type.

    Uses statsmodels GEE with an Exchangeable correlation structure.
    The model accounts for repeated measurements within donors (multiple
    slides per donor) and corrects for bone area via a log offset.

    Model equation::

        cell_count ~ <formula_rhs>
        family     = NegativeBinomial(alpha=nb_alpha)
        groups     = donor_id
        offset     = log(bone_area_mm2)

    Args:
        df_sub (pd.DataFrame): Long-format data for a single cell type.
            Must contain columns: cell_count, log_area, and all columns
            referenced in formula_rhs and groups_col.
        formula_rhs (str): Right-hand side of the model formula, e.g.
            "sex + age + C(block_id)".
        groups_col (str): Column name for GEE grouping (donor clustering).
        nb_alpha (float): Fixed dispersion parameter for the Negative
            Binomial family.  Default: 1.0.
        gee_maxiter (int): Maximum GEE iterations.  Default: 200.

    Returns:
        statsmodels GEEResults: Fitted model result object.

    Raises:
        ImportError: If statsmodels is not installed.
    """
    try:
        from statsmodels.genmod.generalized_estimating_equations import GEE
        from statsmodels.genmod.cov_struct import Exchangeable
        from statsmodels.genmod.families import NegativeBinomial
    except ImportError as exc:
        raise ImportError(
            "statsmodels is required for GEE modelling.\n"
            "Install with:  conda install -c conda-forge statsmodels"
        ) from exc

    formula = f"cell_count ~ {formula_rhs}"
    offset  = df_sub["log_area"].values

    # Suppress convergence and alpha warnings during fitting; we check convergence afterwards
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = GEE.from_formula(
            formula,
            groups=df_sub[groups_col],
            data=df_sub,
            family=NegativeBinomial(alpha=nb_alpha),
            cov_struct=Exchangeable(),
            offset=offset,
        )
        result = model.fit(maxiter=gee_maxiter)

    return result


def compute_rate_ratios(result, age_col="age", sex_col="sex",
                        age_scale_years=10, ci_multiplier=1.96):
    """Extract rate ratios and confidence intervals from a fitted GEE result.

    Exponentiates the model coefficients to obtain rate ratios (RR):
      • Sex RR: females relative to males (reference).
      • Age RR: per ``age_scale_years`` years.

    A 95% confidence interval is computed as exp(b ± ci_multiplier × SE).

    Args:
        result: Fitted statsmodels GEEResults object.
        age_col (str): Column name used for age in the formula.
            Default: "age".
        sex_col (str): Column name used for sex in the formula.
            Default: "sex".
        age_scale_years (float): Number of years to scale the age RR.
            Default: 10 (report RR per decade).
        ci_multiplier (float): Z-score for confidence interval width.
            Default: 1.96 (95% CI).

    Returns:
        dict: Keys include coef_sex_F, se_sex_F, RR_sex_F, RR_sex_F_lo,
            RR_sex_F_hi, coef_age, se_age, RR_age_{n}y, RR_age_{n}y_lo,
            RR_age_{n}y_hi, converged.
    """
    params = result.params
    bse    = result.bse

    # Sex effect: statsmodels names the female dummy "sex[T.F]"
    sex_term = f"{sex_col}[T.F]"
    b_sex  = float(params.get(sex_term, np.nan))
    se_sex = float(bse.get(sex_term,   np.nan))

    # Age effect: continuous term keeps the column name
    b_age  = float(params.get(age_col, np.nan))
    se_age = float(bse.get(age_col,    np.nan))

    def _rr_ci(b, se, scale=1.0):
        rr = float(np.exp(b  * scale))
        lo = float(np.exp((b - ci_multiplier * se) * scale))
        hi = float(np.exp((b + ci_multiplier * se) * scale))
        return rr, lo, hi

    rr_sex,  rr_sex_lo,  rr_sex_hi  = _rr_ci(b_sex, se_sex, scale=1.0)
    rr_age,  rr_age_lo,  rr_age_hi  = _rr_ci(b_age, se_age, scale=age_scale_years)

    n = int(age_scale_years)
    return {
        "coef_sex_F":       round(b_sex,  4),
        "se_sex_F":         round(se_sex, 4),
        "RR_sex_F":         round(rr_sex,    4),
        "RR_sex_F_lo":      round(rr_sex_lo, 4),
        "RR_sex_F_hi":      round(rr_sex_hi, 4),
        f"coef_age":        round(b_age,  6),
        f"se_age":          round(se_age, 6),
        f"RR_age_{n}y":     round(rr_age,    4),
        f"RR_age_{n}y_lo":  round(rr_age_lo, 4),
        f"RR_age_{n}y_hi":  round(rr_age_hi, 4),
        "converged":        bool(result.converged),
    }


def run_all_models(df_long, cell_type_cols, config):
    """Fit GEE models for all cell types and collect rate ratios.

    Automatically determines the model formula:
      • If multiple blocks are present: sex + age + C(block_id)
      • If only one block:             sex + age
    (A single block cannot be used as a fixed effect.)

    Args:
        df_long (pd.DataFrame): Long-format data from prepare_long_format().
        cell_type_cols (list of str): Cell types to model.
        config (dict): Configuration dict from load_config().  Relevant
            keys: donor_col, sex_col, age_col, block_col, nb_alpha,
            gee_maxiter, ci_multiplier, age_scale_years.

    Returns:
        list of dict: One dict per cell type containing cell_type, n_obs,
            and all rate-ratio fields from compute_rate_ratios().
    """
    donor_col   = config.get("donor_col",       "donor_id")
    sex_col     = config.get("sex_col",         "sex")
    age_col     = config.get("age_col",         "age")
    block_col   = config.get("block_col",       "block_id")
    nb_alpha    = config.get("nb_alpha",        1.0)
    gee_maxiter = config.get("gee_maxiter",     200)
    age_scale   = config.get("age_scale_years", 10)
    ci_mult     = config.get("ci_multiplier",   1.96)

    # Include block as a fixed effect only if multiple blocks are present
    n_blocks = df_long[block_col].nunique() if block_col in df_long.columns else 0
    if n_blocks > 1:
        formula_rhs = f"{sex_col} + {age_col} + C({block_col})"
    else:
        formula_rhs = f"{sex_col} + {age_col}"

    logger.info(f"Formula (all cell types): cell_count ~ {formula_rhs}")

    results = []
    for ct in cell_type_cols:
        logger.info(f"Fitting GEE: {ct}")
        df_sub = df_long[df_long["cell_type"] == ct].copy()

        try:
            fit = run_gee_model(
                df_sub, formula_rhs, groups_col=donor_col,
                nb_alpha=nb_alpha, gee_maxiter=gee_maxiter,
            )
            rr = compute_rate_ratios(
                fit, age_col=age_col, sex_col=sex_col,
                age_scale_years=age_scale, ci_multiplier=ci_mult,
            )
            rr["cell_type"] = ct
            rr["n_obs"]     = len(df_sub)
            status = "converged" if rr["converged"] else "DID NOT CONVERGE — interpret cautiously"
            logger.info(f"  {ct}: {status}   RR_sex_F={rr['RR_sex_F']:.3f}")

        except Exception as exc:
            logger.error(f"  {ct}: model failed — {exc}", exc_info=True)
            rr = {"cell_type": ct, "n_obs": len(df_sub), "converged": False}

        results.append(rr)

    return results


# ---------------------------------------------------------------------------
# Donor-level aggregation
# ---------------------------------------------------------------------------

def aggregate_donor_level(df_long, donor_col="donor_id", sex_col="sex", age_col="age"):
    """Compute mean density per donor × cell type for visualisation.

    Plots and supplementary analyses operate at the donor level (one
    point per donor) to give an intuitive view of the data.  The GEE
    models, by contrast, use the full slide-level data with clustering.

    Args:
        df_long (pd.DataFrame): Long-format data from prepare_long_format().
        donor_col (str): Donor identifier column. Default: "donor_id".
        sex_col (str): Sex column. Default: "sex".
        age_col (str): Age column. Default: "age".

    Returns:
        pd.DataFrame: One row per (donor × cell type) with columns:
            donor_col, sex_col, age_col, cell_type, density_per_mm2.
    """
    donor_df = (
        df_long
        .groupby([donor_col, sex_col, age_col, "cell_type"], observed=True)["density_per_mm2"]
        .mean()
        .reset_index()
    )
    return donor_df


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------

def plot_violin_by_sex(
    donor_df,
    cell_type_cols,
    output_dir,
    sex_col="sex",
    colors_sex=None,
    figure_dpi=150,
):
    """Violin + jitter plot of donor-level densities, split by sex.

    One subplot per cell type.  Each subplot shows a violin body
    (distribution shape) with individual donor data points overlaid,
    coloured by sex.  Density on the y-axis; sex on the x-axis.

    Args:
        donor_df (pd.DataFrame): Donor-level data from aggregate_donor_level().
        cell_type_cols (list of str): Cell types to plot (one panel each).
        output_dir (str or Path): Directory to save the figure.
        sex_col (str): Sex column. Default: "sex".
        colors_sex (dict, optional): Maps sex codes ("F", "M") to hex
            colour strings.  Defaults to the figure-spec sex palette
            (male #0072B2, female #009E73) — see paper/figures/figure_specs.md.
        figure_dpi (int): Output figure resolution. Default: 150.

    Returns:
        Path: Path to the saved figure (violin_sex.png).
    """
    if colors_sex is None:
        colors_sex = dict(SEX_COLORS_SPEC)

    output_dir = Path(output_dir)
    n = len(cell_type_cols)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 5), sharey=False)
    if n == 1:
        axes = [axes]

    rng = np.random.default_rng(seed=42)

    for ax, ct in zip(axes, cell_type_cols):
        sub    = donor_df[donor_df["cell_type"] == ct]
        groups = (
            sub.groupby(sex_col, observed=True)["density_per_mm2"]
            .apply(list)
        )

        sexes = [s for s in ["F", "M"] if s in groups.index]
        data  = [groups[s] for s in sexes]

        # Violin body: colour + hatch per figure_specs §Sex differences —
        # male gets '//' hatch as the non-colour channel for grayscale +
        # colourblind readability.
        parts = ax.violinplot(
            data, positions=range(len(sexes)),
            showmedians=True, showextrema=True,
        )
        for patch, sex in zip(parts["bodies"], sexes):
            patch.set_facecolor(colors_sex.get(sex, REFERENCE_GREY))
            patch.set_edgecolor("black")
            patch.set_linewidth(0.5)
            patch.set_hatch(SEX_HATCH_SPEC.get(sex, ""))
            patch.set_alpha(0.7)

        # Jittered donor points on top: distinct marker per sex per
        # figure_specs §Marker shapes (2+ series get distinct markers).
        for i, sex in enumerate(sexes):
            vals   = np.array(groups[sex])
            jitter = rng.uniform(-0.1, 0.1, len(vals))
            ax.scatter(
                i + jitter, vals,
                color=colors_sex.get(sex, REFERENCE_GREY),
                marker=SEX_MARKER_SPEC.get(sex, "o"),
                s=30, zorder=3, alpha=0.9,
            )

        ax.set_title(ct, fontsize=11)
        ax.set_xticks(range(len(sexes)))
        ax.set_xticklabels(["Female" if s == "F" else "Male" for s in sexes])
        if ct == cell_type_cols[0]:
            ax.set_ylabel("Density (cells / mm²)")

    fig.suptitle("Bone cell density by sex (donor-level means)", fontsize=12)
    fig.tight_layout()

    # Pattern A savefig per figure_specs §Output clipping: tight bbox
    # with an explicit pad so axis labels aren't clipped.
    out_path = output_dir / "violin_sex.png"
    fig.savefig(out_path, dpi=figure_dpi, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    logger.info(f"Saved: {out_path}")
    return out_path


def plot_correlation_heatmap(
    donor_df,
    cell_type_cols,
    output_dir,
    donor_col="donor_id",
    figure_dpi=150,
):
    """Pearson correlation heatmap between cell-type densities.

    Computed at the donor level (mean density per donor per cell type).
    Useful as a supplementary figure to show co-variation between
    osteoblasts, osteocytes, and osteoclasts across donors.

    Args:
        donor_df (pd.DataFrame): Donor-level data from aggregate_donor_level().
        cell_type_cols (list of str): Cell types to include.
        output_dir (str or Path): Directory to save the figure.
        donor_col (str): Donor identifier column. Default: "donor_id".
        figure_dpi (int): Output figure resolution. Default: 150.

    Returns:
        Path: Path to the saved figure (correlation_heatmap.png).
    """
    output_dir = Path(output_dir)

    donor_wide = donor_df.pivot_table(
        index=donor_col, columns="cell_type",
        values="density_per_mm2", aggfunc="mean", observed=True,
    )[cell_type_cols]

    corr = donor_wide.corr()

    fig, ax = plt.subplots(figsize=(4, 4))
    im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1, aspect="auto")

    ax.set_xticks(range(len(cell_type_cols)))
    ax.set_yticks(range(len(cell_type_cols)))
    ax.set_xticklabels(cell_type_cols, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(cell_type_cols, fontsize=9)

    for i in range(len(cell_type_cols)):
        for j in range(len(cell_type_cols)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}",
                    ha="center", va="center", fontsize=9)

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title("Cell-type density correlations\n(Pearson, donor-level)", fontsize=10)
    fig.tight_layout()

    # `coolwarm` is a blue-red diverging cmap (not red-green, which the
    # spec forbids) — acceptable for correlation heatmaps where sign is
    # encoded by hue and magnitude by numeric annotation.
    out_path = output_dir / "correlation_heatmap.png"
    fig.savefig(out_path, dpi=figure_dpi, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    logger.info(f"Saved: {out_path}")
    return out_path


def compute_clr(values_df, pseudocount=0.5):
    """Centred log-ratio (CLR) transform of a cell-type density matrix.

    CLR converts compositional data (proportions that sum to a constant)
    to an unconstrained space suitable for ordinary statistics and PCA.
    A small pseudocount avoids log(0) for cells with zero density.

    Formula::

        CLR(x_i) = log(x_i + ε) − mean_j[log(x_j + ε)]

    Args:
        values_df (pd.DataFrame): Rows = donors, columns = cell types,
            values = density_per_mm2.
        pseudocount (float): Added to each density before log to handle
            zeros.  Default: 0.5.

    Returns:
        pd.DataFrame: CLR-transformed values, same shape as values_df.
    """
    log_vals = np.log(values_df + pseudocount)
    gm       = log_vals.mean(axis=1)          # geometric mean in log space
    return log_vals.subtract(gm, axis=0)


def _draw_ellipse(ax, xs, ys, color, n_std=1.5):
    """Draw a confidence ellipse for a set of 2D scatter points.

    Uses eigendecomposition of the 2×2 covariance matrix to determine
    the ellipse orientation and axes lengths.

    Args:
        ax: Matplotlib Axes object.
        xs (array-like): X coordinates.
        ys (array-like): Y coordinates.
        color (str): Ellipse edge colour.
        n_std (float): Number of standard deviations for ellipse radius.
            Default: 1.5 (approx. 68% for bivariate normal).
    """
    from matplotlib.patches import Ellipse as MplEllipse

    cov           = np.cov(xs, ys)
    vals, vecs    = np.linalg.eigh(cov)
    order         = vals.argsort()[::-1]
    vals, vecs    = vals[order], vecs[:, order]

    theta         = np.degrees(np.arctan2(*vecs[:, 0][::-1]))
    width, height = 2 * n_std * np.sqrt(vals)

    ell = MplEllipse(
        (np.mean(xs), np.mean(ys)),
        width=width, height=height, angle=theta,
        edgecolor=color, facecolor="none", lw=1.5, linestyle="--",
    )
    ax.add_patch(ell)


def plot_clr_scatter(
    donor_df,
    cell_type_cols,
    output_dir,
    sex_col="sex",
    donor_col="donor_id",
    colors_sex=None,
    figure_dpi=150,
    pseudocount=0.5,
):
    """CLR scatterplot of the first two cell types, coloured by sex.

    The centred log-ratio (CLR) transform puts cell-type densities on a
    compositional scale, removing the spurious negative correlation
    induced by the shared denominator (bone area).  Confidence ellipses
    (≈68%) are drawn for each sex group.

    Args:
        donor_df (pd.DataFrame): Donor-level data from aggregate_donor_level().
        cell_type_cols (list of str): At least 2 cell types; the first two
            are plotted on x and y axes respectively.
        output_dir (str or Path): Directory to save the figure.
        sex_col (str): Sex column. Default: "sex".
        donor_col (str): Donor identifier column. Default: "donor_id".
        colors_sex (dict, optional): Colour map for sex. Defaults to the
            figure-spec sex palette (male #0072B2, female #009E73).
        figure_dpi (int): Output figure resolution. Default: 150.
        pseudocount (float): Added to densities before CLR. Default: 0.5.

    Returns:
        Path or None: Path to saved figure, or None if < 2 cell types.
    """
    if colors_sex is None:
        colors_sex = dict(SEX_COLORS_SPEC)

    if len(cell_type_cols) < 2:
        logger.warning("CLR scatter requires at least 2 cell types — skipping.")
        return None

    output_dir = Path(output_dir)

    donor_wide = donor_df.pivot_table(
        index=[donor_col, sex_col], columns="cell_type",
        values="density_per_mm2", aggfunc="mean", observed=True,
    )[cell_type_cols].reset_index()

    clr_vals = compute_clr(donor_wide[cell_type_cols], pseudocount=pseudocount)
    ct_x, ct_y = cell_type_cols[0], cell_type_cols[1]

    fig, ax = plt.subplots(figsize=(5, 5))

    # Two sex series — distinct marker per figure_specs §Marker shapes,
    # distinct colour per §Sex differences.
    for sex in ["F", "M"]:
        mask  = donor_wide[sex_col] == sex
        xs    = clr_vals.loc[mask, ct_x].values
        ys    = clr_vals.loc[mask, ct_y].values
        color = colors_sex.get(sex, REFERENCE_GREY)
        marker = SEX_MARKER_SPEC.get(sex, "o")
        label = "Female" if sex == "F" else "Male"
        ax.scatter(xs, ys, color=color, marker=marker, label=label,
                   s=55, zorder=3)

        # Confidence ellipse (requires at least 3 points)
        if len(xs) >= 3:
            _draw_ellipse(ax, xs, ys, color=color, n_std=1.5)

    ax.set_xlabel(f"CLR({ct_x})", fontsize=11)
    ax.set_ylabel(f"CLR({ct_y})", fontsize=11)
    ax.set_title("Compositional analysis — CLR densities by sex", fontsize=10)
    # Zero reference lines: '--' REFERENCE_GREY per figure_specs.
    ax.axhline(0, color=REFERENCE_GREY, lw=0.5, ls="--")
    ax.axvline(0, color=REFERENCE_GREY, lw=0.5, ls="--")
    ax.legend()
    fig.tight_layout()

    out_path = output_dir / "clr_scatter.png"
    fig.savefig(out_path, dpi=figure_dpi, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    logger.info(f"Saved: {out_path}")
    return out_path


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def save_effect_table(model_results, output_dir):
    """Write GEE rate ratios to a CSV file.

    Produces one row per cell type with sex and age rate ratios and their
    95% confidence intervals.

    Args:
        model_results (list of dict): Output of run_all_models().
        output_dir (str or Path): Directory to write effect_sizes.csv.

    Returns:
        Path: Path to the written CSV.
    """
    output_dir = Path(output_dir)
    out_path   = output_dir / "effect_sizes.csv"

    if not model_results:
        logger.warning("No model results — effect_sizes.csv not written.")
        return out_path

    all_keys = list(dict.fromkeys(k for r in model_results for k in r))
    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=all_keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(model_results)

    logger.info(f"Saved: {out_path}  ({len(model_results)} rows)")
    return out_path


# ---------------------------------------------------------------------------
# Main pipeline entry point
# ---------------------------------------------------------------------------

def run_analysis(config):
    """Run the complete Step 6 GEE analysis pipeline.

    Steps:
    1. Load cell-count CSV.
    2. Reshape to long format and compute derived columns.
    3. Fit a Negative Binomial GEE model per cell type.
    4. Save rate-ratio table (effect_sizes.csv).
    5. Generate violin plot, correlation heatmap, and CLR scatter.
    6. Write processing log (step6_gee_analysis.log).

    Args:
        config (dict): Configuration dictionary from load_config().

    Returns:
        list of dict: Model results from run_all_models().
    """
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    # File logging
    log_path     = output_dir / "step6_gee_analysis.log"
    file_handler = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    file_handler.setFormatter(
        logging.Formatter("%(asctime)s  %(levelname)-8s  %(message)s")
    )
    logging.getLogger().addHandler(file_handler)
    logging.getLogger().setLevel(logging.INFO)

    logger.info("=" * 70)
    logger.info("Step 6 — Sex and Age Effects on Bone Cell Density")
    logger.info(f"Python    {sys.version}")
    logger.info(f"Platform  {platform.platform()}")
    try:
        import statsmodels
        logger.info(f"statsmodels {statsmodels.__version__}")
    except ImportError:
        pass
    logger.info("=" * 70)

    # Column configuration
    cell_type_cols = config.get("cell_type_cols",  ["Osteocytes", "Osteoblasts", "Osteoclasts"])
    donor_col      = config.get("donor_col",        "donor_id")
    sex_col        = config.get("sex_col",          "sex")
    age_col        = config.get("age_col",          "age")
    block_col      = config.get("block_col",        "block_id")
    bone_area_col  = config.get("bone_area_col",    "bone_area_mm2")
    slide_col      = config.get("slide_col",        "slide_id")

    required_cols = (
        [donor_col, sex_col, age_col, block_col, bone_area_col] + cell_type_cols
    )

    # Load and prepare data
    df = load_cell_data(config["input_csv"], required_cols=required_cols)
    logger.info(f"Loaded: {config['input_csv']}  ({len(df)} rows, {df[donor_col].nunique()} donors)")

    # Exclusion list (config key excluded_slides): the input may come from a
    # compile run that already applied it, so "all or none" may be present.
    exclusion = slide_exclusion.from_config(config)
    df, excl_info = slide_exclusion.filter_frame(
        exclusion, df, "step 6 GEE Set A (input_csv)", id_col=slide_col,
        require="all_or_none",
    )
    logger.info(
        f"Exclusion: slides in {excl_info['slides_in']}, excluded "
        f"{excl_info['excluded']}, used {excl_info['slides_out']}"
    )

    df_long = prepare_long_format(
        df, cell_type_cols,
        donor_col=donor_col, sex_col=sex_col, age_col=age_col,
        block_col=block_col, slide_col=slide_col, bone_area_col=bone_area_col,
    )

    # Statistical models
    model_results = run_all_models(df_long, cell_type_cols, config)
    effect_path = save_effect_table(model_results, output_dir)
    if effect_path.exists():
        slide_exclusion.write_provenance(effect_path, slide_exclusion.provenance_record(
            "pipeline/step6_statistics/step6_gee.run_analysis", exclusion,
            slides_in=excl_info["slides_in"], slides_out=excl_info["slides_out"],
            excluded=excl_info["excluded"], config_path=config.get("_config_path"),
            extra={"input_csv_sha256": slide_exclusion.file_sha256(config["input_csv"])},
        ))

    # Donor-level aggregation for plots
    donor_df = aggregate_donor_level(
        df_long, donor_col=donor_col, sex_col=sex_col, age_col=age_col
    )

    colors_sex  = config.get("colors_sex",     dict(SEX_COLORS_SPEC))
    figure_dpi  = config.get("figure_dpi",     150)
    pseudocount = config.get("clr_pseudocount", 0.5)

    plot_violin_by_sex(
        donor_df, cell_type_cols, output_dir,
        sex_col=sex_col, colors_sex=colors_sex, figure_dpi=figure_dpi,
    )
    plot_correlation_heatmap(
        donor_df, cell_type_cols, output_dir,
        donor_col=donor_col, figure_dpi=figure_dpi,
    )
    plot_clr_scatter(
        donor_df, cell_type_cols, output_dir,
        sex_col=sex_col, donor_col=donor_col,
        colors_sex=colors_sex, figure_dpi=figure_dpi, pseudocount=pseudocount,
    )

    logger.info("=" * 70)
    logger.info(
        f"Finished. Models fitted: {len(model_results)}, "
        f"converged: {sum(1 for r in model_results if r.get('converged', False))}"
    )

    return model_results
