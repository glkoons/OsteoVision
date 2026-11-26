"""Attach the donor of each slide from a donor table, never from the slide name.

Several analysis scripts group nuclei or sections by donor (leave-one-donor-out
cross-validation, per-donor summaries). Earlier versions derived the donor from
the slide name when the input had no ``donor_id`` column. That only worked for
the internal research names. On the public slide IDs (``BONE_0001`` to
``BONE_0310``) the same rule makes every slide its own donor, so a
leave-one-donor-out analysis silently becomes leave-one-slide-out.

The scripts therefore stop with a clear message unless the input already has a
``donor_id`` column or a donor table is given. The donor table is a CSV with at least the columns ``slide_id`` and
``donor_id``, in the layout of ``pipeline/step6_statistics/donor_metadata.csv``.

Donor IDs are kept as text. Text sorting keeps the fold order and the order in
which the permutation test draws random numbers the same as in the published
runs, whose donor labels were text as well.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

DONOR_REQUIRED = (
    "A donor_id column or the donor table is required. {context} has no "
    "donor_id column and no donor table was given. Pass --donor-csv with a CSV "
    "that has the columns slide_id and donor_id (layout of "
    "pipeline/step6_statistics/donor_metadata.csv). The donor is never derived "
    "from the slide name, because public slide IDs do not encode it."
)


def load_donor_table(donor_csv: Path) -> dict[str, str]:
    """Read a donor table into a slide-to-donor dictionary.

    Args:
        donor_csv: path to a CSV with the columns ``slide_id`` and ``donor_id``.

    Returns:
        dict mapping each slide ID (text) to its donor ID (text).

    Raises:
        SystemExit: if a column is missing, or one slide is listed under two
            different donors.
    """
    table = pd.read_csv(donor_csv, dtype=str)
    missing = [c for c in ("slide_id", "donor_id") if c not in table.columns]
    if missing:
        raise SystemExit(
            f"Donor table {donor_csv} lacks the column(s) {missing}; "
            "it needs slide_id and donor_id."
        )
    table = table[["slide_id", "donor_id"]].dropna()
    table["slide_id"] = table["slide_id"].str.strip()
    table["donor_id"] = table["donor_id"].str.strip()
    conflicts = table.groupby("slide_id")["donor_id"].nunique()
    n_conflicts = int((conflicts > 1).sum())
    if n_conflicts:
        raise SystemExit(
            f"Donor table {donor_csv} lists {n_conflicts} slide(s) under more "
            "than one donor."
        )
    return dict(zip(table["slide_id"], table["donor_id"]))


def attach_donor_id(df: pd.DataFrame, donor_csv: Path | None, context: str,
                    slide_col: str = "slide_id") -> pd.DataFrame:
    """Return ``df`` with a ``donor_id`` column, or stop with a clear message.

    If ``df`` already has ``donor_id`` it is returned unchanged. Otherwise the
    donor of every row is looked up in the donor table by ``slide_col``.

    Args:
        df: per-nucleus or per-slide table.
        donor_csv: path to the donor table, or None if none was given.
        context: short description of the input, used in the error message
            (for example "the labeled CSV").
        slide_col: name of the slide-ID column in ``df``.

    Returns:
        pandas.DataFrame with a text ``donor_id`` column.

    Raises:
        SystemExit: if neither a ``donor_id`` column nor a donor table is
            available, if ``df`` has no slide-ID column, or if any slide of
            ``df`` is missing from the donor table (the count is reported,
            never the slide names).
    """
    if "donor_id" in df.columns:
        return df
    if donor_csv is None:
        raise SystemExit(DONOR_REQUIRED.format(context=context))
    if slide_col not in df.columns:
        raise SystemExit(
            f"{context} has neither donor_id nor {slide_col}; cannot look up "
            "donors in the donor table."
        )
    lookup = load_donor_table(Path(donor_csv))
    slides = df[slide_col].astype(str).str.strip()
    donors = slides.map(lookup)
    n_missing = int(slides[donors.isna()].nunique())
    if n_missing:
        raise SystemExit(
            f"{n_missing} slide(s) of {context} have no row in the donor table "
            f"{donor_csv}."
        )
    out = df.copy()
    out["donor_id"] = donors.astype(str)
    return out


def donor_for_slides(slide_ids, donor_csv: Path | None,
                     context: str) -> dict[str, str]:
    """Look up the donor of each slide ID in a donor table.

    Used by scripts whose inputs are files named by slide (for example ASAP
    XML annotations), which never carry a ``donor_id`` column.

    Args:
        slide_ids: iterable of slide IDs.
        donor_csv: path to the donor table, or None if none was given.
        context: short description of the input, used in the error message.

    Returns:
        dict mapping each requested slide ID to its donor ID (text).

    Raises:
        SystemExit: if no donor table was given or a slide is missing from it.
    """
    frame = pd.DataFrame({"slide_id": [str(s) for s in slide_ids]})
    frame = attach_donor_id(frame, donor_csv, context)
    return dict(zip(frame["slide_id"], frame["donor_id"]))
