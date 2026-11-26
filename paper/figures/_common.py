"""Shared scaffolding for manuscript figure scripts.

Hoists the pieces fig1/fig2/fig3 would otherwise copy: Agg-backend
guard, the publication palette, a uniform axis style, and a single
``save_figure`` that handles the makedirs + 300-DPI + close dance.

All colour choices and save patterns here comply with
`paper/figures/figure_specs.md`. The palette is Okabe-Ito (8 colours
plus `#999999` for reference/secondary elements), safe for
deuteranopia, protanopia, tritanopia, and grayscale print. Legacy
``PALETTE`` keys (``primary``, ``accent``, ``band20``, …) are kept
as backwards-compatible aliases onto spec-compliant hexes so
downstream figure scripts don't all need to be rewritten at once.
"""
import os

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt  # noqa: E402


# Okabe-Ito palette. #00AFDC teal is the project brand primary; it
# replaces the Okabe-Ito "Sky blue" slot (#56B4E9) for project identity.
# See paper/figures/figure_specs.md for the canonical role → hex table.
OKABE_ITO = {
    "teal":          "#00AFDC",   # 1 — primary / brand
    "orange":        "#E69F00",   # 2
    "sky_blue":      "#56B4E9",   # 3
    "bluish_green":  "#009E73",   # 4
    "yellow":        "#F0E442",   # 5 — fills only
    "blue":          "#0072B2",   # 6
    "vermilion":     "#D55E00",   # 7
    "reddish_purp":  "#CC79A7",   # 8
}
REFERENCE_GREY = "#999999"  # reference lines, secondary elements, grid


# Legacy-name palette, remapped onto Okabe-Ito. Keys named for their
# original semantic role in the figure scripts so nothing downstream
# needs a rename. Historical values (navy/firebrick/etc.) are gone.
#
#   primary      — main data series colour              → teal
#   accent       — "positive" / "improved" highlight    → orange
#                  (was firebrick red — spec-forbidden as a main series)
#   band20       — primary band in comparison figures   → teal
#   band40       — secondary band                        → orange
#   neutral      — secondary/background data colour      → reddish purple
#                  (reserved for a 3rd category if needed)
#   positive     — "good" indicator accent               → bluish green
#   chance       — chance/null reference line colour     → reference grey
#   grid         — gridline colour                        → reference grey
#   null_hist    — permutation-null histogram fill      → reference grey
#   null_edge    — permutation-null histogram edge      → near-black grey
PALETTE = {
    "primary":     OKABE_ITO["teal"],
    "accent":      OKABE_ITO["orange"],
    "band20":      OKABE_ITO["teal"],
    "band40":      OKABE_ITO["orange"],
    "neutral":     OKABE_ITO["reddish_purp"],
    "positive":    OKABE_ITO["bluish_green"],
    "chance":      REFERENCE_GREY,
    "grid":        REFERENCE_GREY,
    "null_hist":   REFERENCE_GREY,
    "null_edge":   "#444444",
}


# SEX ENCODING. Superseded for MARKER-BEARING figures, still live for the
# one shipping figure that uses it. Corrected 2026-08-12; the previous note
# here overstated both the defect and the deprecation, so read this one.
#
# What is actually true, checked against the tree rather than assumed:
#
# 1. This constant does NOT encode sex by colour alone. Every entry carries
#    a hatch as well, '//' for male against '' for female, which is the
#    non-colour channel figure_specs "Sex differences" explicitly requires.
#    The set-wide rule that no series may be distinguished by colour alone
#    is therefore already satisfied, and the figure survives the grayscale
#    check on the hatch. Both hexes are Okabe-Ito, so it is colourblind-safe
#    on the colour channel too.
#
# 2. The earlier note claimed "Figure 4 currently ships as an illustrator
#    panel, so this constant does not reach the submission." That is wrong.
#    fig1_gee_sex_age.py IS manuscript Figure 4, it consumes this constant
#    through sex_style(), its render is recorded in
#    the render provenance as REAL DATA dated 2026-06-10. The constant reaches a
#    shipping figure today. It must therefore stay spec-compliant, not be
#    left to rot as a trap.
#
# 3. The genuine tension is INSIDE figure_specs.md, not in this code. The
#    "Cell-type markers" section adopted 2026-08-11 says colour means cell
#    type and nothing else and that sex is carried by marker shape, circle
#    for female and square for male. The older "Sex differences" section
#    still prescribes this colour pairing and is not marked superseded. The
#    two sections disagree and only the author can retire one of them.
#
# Pending that decision, the entries below carry BOTH channels: the colour
# and hatch the "Sex differences" section prescribes, and the marker shape
# the "Cell-type markers" section prescribes. A consumer takes whichever
# channels its plot type can express. A boxplot or bar has no marker, so it
# uses colour plus hatch; a scatter or slope plot uses the marker and does
# not need to spend colour on sex at all. Adding the key is backward
# compatible: nothing that reads ["color"] or ["hatch"] changes behaviour.
SEX_STYLE = {
    "M":      {"color": OKABE_ITO["blue"],         "hatch": "//", "marker": "s"},
    "Male":   {"color": OKABE_ITO["blue"],         "hatch": "//", "marker": "s"},
    "F":      {"color": OKABE_ITO["bluish_green"], "hatch": "",   "marker": "o"},
    "Female": {"color": OKABE_ITO["bluish_green"], "hatch": "",   "marker": "o"},
}


# Cell-type marker convention. CANONICAL for every figure in the set.
# Adopted 2026-08-11, superseding the orange square / teal circle pair
# adopted 2026-06-08.
#
#   osteoblast = navy   #08306B, square
#   osteocyte  = yellow #FFD92F, circle
#
# Shape stays redundant with colour on purpose and must not be dropped to
# simplify a figure: it is what carries cell type through the grayscale
# check and through any single-channel reproduction.
#
# Why the pair changed. The retired dark red / light blue pair was not
# unsafe for colour-vision deficiency; measured as CAM02-UCS colour
# difference with the deficiency simulated at full severity it separates
# at 53.7 under deuteranopia, far above any discrimination threshold. It
# was replaced because of separation from the histology itself. Sampled
# against the real tissue colours of a hematoxylin and eosin field
# (eosin pink #F07890 and #F078A8, marrow white #F0F0F0, mauve #D878A8)
# the closest approach of the retired pair was 14.8, because dark red and
# eosin pink converge once red-green sensitivity is compressed. The
# adopted pair roughly doubles that margin to 30.7, and improves the
# grayscale separation of the two markers from 4.12:1 to 9.25:1.
#
# Method note for any future palette question: WCAG luminance contrast
# measured after colour-vision simulation is not a test of whether two
# colours can be told apart, only of how far apart their lightness is.
# Use CAM02-UCS with the deficiency simulated, and score against the
# sampled substrate colours rather than against a white background.
CELL_COLOR_OSTEOBLAST = "#08306B"   # navy
CELL_COLOR_OSTEOCYTE = "#FFD92F"    # yellow

CELL_STYLE = {
    "OB": {"color": CELL_COLOR_OSTEOBLAST, "marker": "s",
           "label": "Osteoblast"},
    "OC": {"color": CELL_COLOR_OSTEOCYTE,  "marker": "o",
           "label": "Osteocyte"},
}

# Contrast stroke drawn against each cell-type colour. The binding is
# measured, not stylistic, and is not interchangeable: navy against white
# is 12.76:1 and against black only 1.65:1, while yellow against black is
# 15.22:1 and against white only 1.38:1. Reversing either produces a
# marker whose outline is invisible; an unoutlined yellow marker on white
# marrow space is the specific failure this rule exists to prevent.
CELL_CONTRAST = {
    CELL_COLOR_OSTEOBLAST: "#FFFFFF",
    CELL_COLOR_OSTEOCYTE:  "#000000",
}


# Marker-shape assignment order for multi-series figures
# (figure_specs §Marker shapes). Use `MARKERS[i]` for series i.
MARKERS = ("o", "s", "^", "D")
OPEN_MARKERS = ("o", "s", "^", "D")  # same shapes; caller sets markerfacecolor='none'

# Line-style assignment order for multi-line figures
# (figure_specs §Line styles). Reference lines always use `'--'` in
# REFERENCE_GREY and are drawn via `add_reference_line`.
LINESTYLES = ("-", "--", "-.", ":")

# Hatch-pattern assignment order for multi-group bar charts
# (figure_specs §Hatching).
HATCHES = ("", "//", "xx", "oo")


# ---------------------------------------------------------------------------
# De-identification helpers (MANDATORY: no research identifier in any figure)
# ---------------------------------------------------------------------------

_SLIDE_MAP = None  # lazy-loaded from pub/data/private_name_mapping.csv

# Presentation-layer donor renumbering (internal number -> public number).
#
# Public donor labels are the bare numbers 1 to 15. In the public tree the
# map is the identity, because a donor table filled in by a user already
# carries public labels. The authors' internal records use another
# numbering; for those, the map is read from the optional, unshipped file
# pub/data/private_donor_mapping.csv (columns internal_donor, public_donor),
# the same pattern as the slide map above.
#
# This map is a PRESENTATION layer only. No CSV, no pipeline output, and no
# source data file is rewritten. The mapping is applied at the single point
# at which a donor label is drawn on a figure or written into a table for a
# reader, so every analysis artifact keeps its original numbering and
# remains traceable.
def _load_donor_map():
    import csv
    path = os.path.normpath(os.path.join(os.path.dirname(__file__), os.pardir,
                                         "data", "private_donor_mapping.csv"))
    if os.path.exists(path):
        with open(path, newline="") as f:
            return {int(r["internal_donor"]): int(r["public_donor"]) for r in csv.DictReader(f)}
    return {n: n for n in range(1, 16)}


DONOR_PUBLIC_ID = _load_donor_map()


def _load_slide_map():
    """Lazy-load the internal → public slide-ID mapping."""
    global _SLIDE_MAP
    if _SLIDE_MAP is not None:
        return _SLIDE_MAP
    import csv
    # Resolve relative to this file's location (paper/figures/_common.py).
    csv_path = os.path.join(os.path.dirname(__file__), os.pardir,
                            "data", "private_name_mapping.csv")
    csv_path = os.path.normpath(csv_path)
    _SLIDE_MAP = {}
    if os.path.exists(csv_path):
        with open(csv_path, newline="") as f:
            for row in csv.DictReader(f):
                _SLIDE_MAP[row["old_name"]] = row["new_name"]
    return _SLIDE_MAP


def deidentify_slide_id(slide_id):
    """Map a research SLIDE ID to its public padded slide ID.

    ``BONE_NNNN`` is the public *slide* namespace (``BONE_0001``-
    ``BONE_0310``, one entry per slide in the Radboud Data Repository
    deposit). It is NOT a donor namespace. Use this function only for
    per-slide labels; for donor-level labels use `deidentify_donor`.

    Handles two forms:
    - Full research slide ID (of the form ``BONE_<donor>_<SEX><AGE>_
      <block>_<section>``): looked up in the mapping CSV, returning a
      padded public ID. No real (research ID, public ID) pair is written
      here: such a pair is one row of the private linkage table, and
      ``pub/data/`` is stripped at public release while this file ships.
    - Already padded (``BONE_0014``): returned unchanged.

    Args:
        slide_id (str): the slide ID string to de-identify.

    Returns:
        str: public-safe slide ID with no demographic suffix.

    Raises:
        ValueError: if the ID is a donor-level ID, or is a slide ID
            absent from the mapping CSV. Both cases previously fell
            through to zero-padding the *donor* number into the slide
            namespace, which silently produced a wrong-but-plausible
            label (donor ``<n>`` became ``BONE_000<n>``, an unrelated
            public slide).
    """
    import re
    s = str(slide_id)
    # Already in 4-digit padded form with no demographic suffix.
    if re.fullmatch(r"BONE_\d{4}", s):
        return s
    # Full research slide ID — look up in the mapping CSV.
    mapping = _load_slide_map()
    if s in mapping:
        return mapping[s]
    # Donor-level ID passed to the slide-level mapper — caller error.
    if re.fullmatch(r"BONE_(\d{1,3})", s):
        raise ValueError(
            f"{s!r} is a donor-level ID, not a slide ID. Donor labels must "
            "use deidentify_donor()/deidentify_donor_series(); zero-padding "
            "a donor number into the BONE_NNNN slide namespace produces a "
            "label that collides with an unrelated public slide."
        )
    raise ValueError(
        f"slide ID {s!r} is not in pub/data/private_name_mapping.csv. "
        "Add the slide to the mapping (or drop it from the figure input) "
        "rather than deriving a public ID from the donor number."
    )


def deidentify_series(ids):
    """Map a sequence of SLIDE IDs through ``deidentify_slide_id``.

    Args:
        ids: iterable of slide ID strings.

    Returns:
        list[str]: de-identified public slide IDs.
    """
    return [deidentify_slide_id(s) for s in ids]


def deidentify_donor(donor_id):
    """Map an internal DONOR ID to its public, contiguously numbered label.

    The canonical public donor label is the bare donor number. Donor labels
    are renumbered through ``DONOR_PUBLIC_ID`` to a contiguous range 1 to 15
    for publication. Figures carry the word "donor" in the axis title, not in
    every tick label.

    The renumbering is applied here, at the point of labeling, and nowhere
    else. Data files keep their own numbering.

    Donor labels deliberately carry NO ``BONE_`` prefix: ``BONE_NNNN`` is
    the public *slide* namespace, and padding a donor number into it
    (donor ``<n>`` -> ``BONE_000<n>``) both misstates the identifier and collides
    with a real, unrelated public slide.

    Args:
        donor_id: donor label as ``"<n>"`` or ``<n>`` (int); a ``<prefix>_<n>`` form is also accepted.

    Returns:
        str: public donor number.

    Raises:
        ValueError: if the ID carries a demographic suffix, is otherwise
            unrecognized, or names a donor number absent from
            ``DONOR_PUBLIC_ID``. An unmapped donor never passes through
            silently, because a pass-through would place an internal number
            on a published figure alongside renumbered siblings.
    """
    import re
    s = str(donor_id).strip()
    m = re.fullmatch(r"(?:BONE_)?(\d{1,3})", s)
    if m is None:
        raise ValueError(
            f"{s!r} is not a donor-level ID. Full research slide IDs carry "
            "sex and age and must never reach a donor label; pass the donor "
            "number (e.g. '<n>' or <n>)."
        )
    number = int(m.group(1))
    if number not in DONOR_PUBLIC_ID:
        raise ValueError(
            f"donor {number} is not in DONOR_PUBLIC_ID "
            f"(cohort donors: {sorted(DONOR_PUBLIC_ID)}). "
            "Add the donor to the map rather "
            "than letting an unmapped number reach a published label, which "
            "would sit on another numbering while its siblings sit on "
            "the public numbering."
        )
    return str(DONOR_PUBLIC_ID[number])


def deidentify_donor_series(ids):
    """Map a sequence of DONOR IDs through ``deidentify_donor``.

    Args:
        ids: iterable of donor ID strings/ints.

    Returns:
        list[str]: public, contiguously renumbered donor numbers.
    """
    return [deidentify_donor(d) for d in ids]


def donor_sort_key(donor_id):
    """Numeric sort key for a donor ID, in public numbering.

    Donor IDs arrive from the LOO-CV CSVs as strings of the form
    ``<prefix>_<n>``, so a plain string sort orders them lexicographically
    (1, 11, 12, 13, 15, 16, 17, 2, 3, ...). Sort on this key instead.

    The key is the *public* donor number, so a sorted axis matches the
    order of the labels drawn on it. The renumbering is monotonic, so
    sorting on the public number yields the same donor order as sorting
    on the internal number.

    Args:
        donor_id: donor label as ``"<n>"`` or ``<n>`` (int); a ``<prefix>_<n>`` form is also accepted.

    Returns:
        int: the public donor number.
    """
    return int(deidentify_donor(donor_id))


def sex_style(sex):
    """Return the spec-compliant style channels for a sex label.

    Three channels are returned and a caller should use every one its plot
    type can express, so that sex is never carried by colour alone. A
    boxplot or bar has no marker and uses colour plus hatch; a scatter or
    slope plot uses the marker, which frees colour for cell type per the
    figure_specs "Cell-type markers" rule. See the block comment on
    :data:`SEX_STYLE` for why both conventions are carried at once.

    Accepts ``"M"``/``"F"`` or ``"Male"``/``"Female"``. Unknown keys fall
    back to reference grey, ``'xx'`` hatch, and a triangle marker per the
    figure_specs "unknown third category" rule, which keeps the fallback
    distinguishable on all three channels rather than only on colour.

    Args:
        sex (str): sex label.

    Returns:
        dict: ``{"color": "#HEX", "hatch": str, "marker": str}``.
    """
    return SEX_STYLE.get(
        sex, {"color": REFERENCE_GREY, "hatch": "xx", "marker": "^"})


def add_reference_line(ax, value, label=None, orientation="horizontal",
                       side="right", label_fontsize=7):
    """Draw a spec-compliant reference line with an optional end-label.

    Reference lines are always dashed (`'--'`), ``REFERENCE_GREY``,
    and labelled at the far-end of the line (never in the interior
    of the plot, never overlapping data) with a white-background
    bbox, per ``figure_specs.md §Reference line labels``.

    Args:
        ax (matplotlib.axes.Axes): target axes.
        value (float): y-value (horizontal line) or x-value (vertical).
        label (str or None): label text; when None, just draws the line.
        orientation ({"horizontal", "vertical"}): line direction.
        side ({"right", "left", "top", "bottom"}): end of the line to
            anchor the label against. For horizontal lines, "right" is
            the default (far-right); for vertical lines, "top" is the
            default.
        label_fontsize (int): label font size (default 7).

    Returns:
        matplotlib.lines.Line2D: the drawn reference line.
    """
    if orientation == "horizontal":
        line = ax.axhline(value, color=REFERENCE_GREY, linestyle="--",
                          linewidth=1.0, zorder=1)
        if label is not None:
            # Anchor label to ax coords (x) + data coord (y) so x-limit
            # changes don't displace it. Use transform blend.
            from matplotlib.transforms import blended_transform_factory
            tx = blended_transform_factory(ax.transAxes, ax.transData)
            if side == "left":
                ax.text(0.01, value, label, transform=tx,
                        ha="left", va="center", fontsize=label_fontsize,
                        style="italic", color=REFERENCE_GREY,
                        bbox=dict(facecolor="white", edgecolor="none",
                                  pad=1), zorder=2)
            else:
                ax.text(0.99, value, label, transform=tx,
                        ha="right", va="center", fontsize=label_fontsize,
                        style="italic", color=REFERENCE_GREY,
                        bbox=dict(facecolor="white", edgecolor="none",
                                  pad=1), zorder=2)
        return line

    if orientation == "vertical":
        line = ax.axvline(value, color=REFERENCE_GREY, linestyle="--",
                          linewidth=1.0, zorder=1)
        if label is not None:
            from matplotlib.transforms import blended_transform_factory
            tx = blended_transform_factory(ax.transData, ax.transAxes)
            if side == "bottom":
                ax.text(value, 0.01, label, transform=tx,
                        ha="center", va="bottom", fontsize=label_fontsize,
                        style="italic", color=REFERENCE_GREY,
                        bbox=dict(facecolor="white", edgecolor="none",
                                  pad=1), zorder=2)
            else:
                ax.text(value, 0.99, label, transform=tx,
                        ha="center", va="top", fontsize=label_fontsize,
                        style="italic", color=REFERENCE_GREY,
                        bbox=dict(facecolor="white", edgecolor="none",
                                  pad=1), zorder=2)
        return line

    raise ValueError(
        f"orientation must be 'horizontal' or 'vertical', got {orientation!r}"
    )


def style_axis(ax, axis="both", alpha=0.6):
    """Dotted grid + axis-below ticks, matching the shared panel style."""
    ax.grid(axis=axis, linestyle=":", color=REFERENCE_GREY, alpha=alpha)
    ax.set_axisbelow(True)


def save_figure(fig, output_path, dpi=300, pad_inches=0.12):
    """Ensure parent dir exists, save at ``dpi``, close the figure.

    Uses figure_specs §Output clipping Pattern A:
    ``bbox_inches='tight', pad_inches=0.12``. Callers that need
    Pattern B (explicit ``subplots_adjust`` + fixed ``figsize`` for
    a pixel-slot target) should bypass this helper and call
    ``fig.savefig`` directly without ``bbox_inches='tight'``.

    Args:
        fig (matplotlib.figure.Figure): figure to save.
        output_path (str): destination path.
        dpi (int): dots per inch (default 300 for print).
        pad_inches (float): padding inches around the tight bbox
            (default 0.12, the spec minimum).
    """
    out_dir = os.path.dirname(os.path.abspath(output_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight",
                pad_inches=pad_inches)
    plt.close(fig)
