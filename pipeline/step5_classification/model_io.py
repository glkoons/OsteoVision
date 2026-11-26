"""Load the classifier from its normative plain-text parameter artifact.

The published model is defined by ``model/classifier_parameters.yaml``, not by
a pickle. This module reads that file and applies it.

Why a text file rather than the pickle
--------------------------------------
The pickle carries no feature names. ``train_classifier`` fits on
``X_train.to_numpy()`` (:mod:`step5_utils`, in ``train_classifier``), which
discards the column index, so neither the ``StandardScaler`` nor the
``LogisticRegression`` ends up with ``feature_names_in_``. scikit-learn then
guards only the column COUNT. Nine columns in the wrong order predict happily
and wrongly: permuted inputs have been observed to return probabilities of
0.000 and 1.000 with no error and no warning.

:func:`predict_osteoblast_proba` therefore selects columns BY NAME. Order in
the caller's dataframe is irrelevant, a missing feature is a loud error, and
the silent-permutation failure mode is structurally impossible.

Standardization is applied here, from the means and scales in the artifact.
The pickle did this internally; moving to a text file moves the step onto the
caller, so it is done once, in one place, rather than left to each reader.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import yaml

__all__ = [
    "load_classifier_parameters",
    "standardize",
    "decision_logit",
    "predict_osteoblast_proba",
    "predict_label",
]

# The artifact that ships alongside this module.
DEFAULT_PARAMETER_PATH = Path(__file__).parent / "model" / \
    "classifier_parameters.yaml"


def load_classifier_parameters(
    path: Path | str | None = None,
) -> Dict[str, Any]:
    """Read and validate the normative parameter artifact.

    Parameters
    ----------
    path : Path or str, optional
        Location of ``classifier_parameters.yaml``. Defaults to the copy that
        ships beside this module.

    Returns
    -------
    dict
        Parsed artifact with keys ``features`` (list of dicts carrying
        ``name``, ``mean``, ``scale``, ``coef``), ``intercept``, ``classes``,
        ``positive_class`` and ``provenance``.

    Raises
    ------
    FileNotFoundError
        If the artifact is absent.
    ValueError
        If the artifact is internally inconsistent: wrong feature count,
        duplicate names, a non-positive scale (which would make
        standardization undefined), or a missing required key.
    """
    path = Path(path) if path is not None else DEFAULT_PARAMETER_PATH
    if not path.is_file():
        raise FileNotFoundError(
            f"Classifier parameter artifact not found at {path}. This file "
            "defines the published model; it is not optional."
        )
    params = yaml.safe_load(path.read_text(encoding="utf-8"))

    for key in ("features", "intercept", "n_features", "positive_class"):
        if key not in params:
            raise ValueError(f"{path}: missing required key '{key}'")

    feats = params["features"]
    if len(feats) != params["n_features"]:
        raise ValueError(
            f"{path}: declares n_features={params['n_features']} but lists "
            f"{len(feats)} features."
        )

    names = [f["name"] for f in feats]
    if len(set(names)) != len(names):
        raise ValueError(f"{path}: duplicate feature names: {names}")

    for f in feats:
        for key in ("name", "mean", "scale", "coef"):
            if key not in f:
                raise ValueError(f"{path}: feature {f} is missing '{key}'")
        if not f["scale"] > 0:
            raise ValueError(
                f"{path}: feature '{f['name']}' has scale={f['scale']}; "
                "standardization would divide by zero or flip the sign."
            )
    return params


def feature_names(params: Dict[str, Any]) -> List[str]:
    """Return the artifact's feature names, in the fitted order."""
    return [f["name"] for f in params["features"]]


def standardize(params: Dict[str, Any], df: pd.DataFrame) -> pd.DataFrame:
    """Standardize ``df`` using the artifact's means and scales, by name.

    Parameters
    ----------
    params : dict
        Loaded parameter artifact.
    df : pd.DataFrame
        Raw (unstandardized) features. Extra columns are ignored; column
        order is irrelevant.

    Returns
    -------
    pd.DataFrame
        Standardized features, one column per artifact feature, in the
        artifact's order.

    Raises
    ------
    KeyError
        If any required feature column is absent. This is deliberate: a
        missing feature must fail loudly rather than be silently imputed.
    """
    missing = [n for n in feature_names(params) if n not in df.columns]
    if missing:
        raise KeyError(
            f"Input is missing required feature column(s): {missing}. "
            f"Required, in fitted order: {feature_names(params)}"
        )
    out = pd.DataFrame(index=df.index)
    for f in params["features"]:
        out[f["name"]] = (df[f["name"]] - f["mean"]) / f["scale"]
    return out


def decision_logit(params: Dict[str, Any], df: pd.DataFrame) -> pd.Series:
    """Return the linear predictor for the positive class (osteoblast).

    ``df`` holds RAW features; standardization is applied internally.
    """
    z = standardize(params, df)
    logit = pd.Series(float(params["intercept"]), index=df.index,
                      dtype="float64")
    for f in params["features"]:
        logit = logit + f["coef"] * z[f["name"]]
    return logit


def predict_osteoblast_proba(
    params: Dict[str, Any], df: pd.DataFrame,
) -> pd.Series:
    """Return P(osteoblast) for each row of RAW features in ``df``.

    Equivalent to ``Pipeline.predict_proba(X)[:, 1]`` of the published model,
    but matched by column name rather than by position.
    """
    return decision_logit(params, df).map(
        lambda v: 1.0 / (1.0 + math.exp(-v)))


def predict_label(
    params: Dict[str, Any], df: pd.DataFrame, threshold: float = 0.5,
) -> pd.Series:
    """Return ``"osteoblast"`` / ``"osteocyte"`` per row of RAW features.

    The class names come from the artifact, so the 0/1 encoding is never
    re-asserted here. It is defined once, in the training code, and recorded
    once, in the artifact.
    """
    classes = params["classes"]
    pos = int(params["positive_class"])
    neg = 0 if pos == 1 else 1
    proba = predict_osteoblast_proba(params, df)
    return proba.map(lambda p: classes[pos] if p >= threshold
                     else classes[neg])
