"""Build-time equality test for the normative classifier parameter artifact.

This is the test that makes shipping a plain-text artifact instead of a pickle
safe. It asserts that ``model/classifier_parameters.yaml`` is numerically
identical to the published fit, and that the loader in :mod:`model_io`
reproduces the published pipeline's predictions to float64 precision.

If the artifact and the pickle ever diverge, this test fails and the divergence
cannot reach a release. That is the whole point: this project has already been
bitten once by two lineages of the same coefficients drifting apart
(``classifier_coefficients.csv.STALE-800214.bak``).

The pickle is treated here as a TEST FIXTURE, not as a shipped artifact. It is
what the artifact is checked against; it is not itself published.
"""

from __future__ import annotations

import hashlib
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import model_io

HERE = Path(__file__).parent
REPO = HERE.parent.parent
ARTIFACT = HERE / "model" / "classifier_parameters.yaml"
PICKLE = REPO / "output" / "step6" / "training_intensity" / \
    "classifier_model.pkl"

# Recorded in the artifact's provenance block. Duplicated here so that a
# tampered artifact cannot silently bless itself.
EXPECTED_PICKLE_SHA256 = \
    "434cf50666d438b87a8b0d4dc9491a5ba7a47a14cbc1134b002cd7f479b0d61f"

EXPECTED_FEATURES = [
    "bone_surface_dist_um", "area_px2", "circularity", "bbox_eccentricity",
    "H_mean", "H_std", "E_mean", "E_std", "HE_ratio",
]

needs_pickle = pytest.mark.skipif(
    not PICKLE.is_file(),
    reason=f"reference pickle not present at {PICKLE}",
)


@pytest.fixture(scope="module")
def params():
    """The loaded parameter artifact."""
    return model_io.load_classifier_parameters(ARTIFACT)


@pytest.fixture(scope="module")
def published():
    """The published sklearn Pipeline, used only as a reference fixture."""
    if not PICKLE.is_file():
        pytest.skip(f"reference pickle not present at {PICKLE}")
    with warnings.catch_warnings():
        # The pickle is stamped scikit-learn 1.7.2; a newer runtime warns.
        warnings.simplefilter("ignore")
        return pickle.loads(PICKLE.read_bytes())


# --------------------------------------------------------------------------
# The artifact stands on its own
# --------------------------------------------------------------------------

def test_artifact_exists_and_loads(params):
    """The artifact is present, parseable and internally consistent."""
    assert params["n_features"] == 9
    assert len(params["features"]) == 9


def test_feature_names_and_order(params):
    """Names are present, correct, and in the fitted order."""
    assert model_io.feature_names(params) == EXPECTED_FEATURES


def test_constraint_1_every_number_is_labeled(params):
    """ROUND_5D section 3 constraint 1: names sit beside their numbers."""
    for f in params["features"]:
        assert set(f) >= {"name", "mean", "scale", "coef"}
        assert isinstance(f["name"], str) and f["name"]
        for key in ("mean", "scale", "coef"):
            assert isinstance(f[key], float)


def test_constraint_2_standardization_is_stated(params):
    """ROUND_5D section 3 constraint 2: the requirement is explicit."""
    assert params["standardization"]["required"] is True
    assert "mean" in params["standardization"]["formula"]
    assert "scale" in params["standardization"]["formula"]
    text = ARTIFACT.read_text(encoding="utf-8")
    assert "MUST be standardized" in text


def test_constraint_3_provenance(params):
    """ROUND_5D section 3 constraint 3: sha256 of the fit, and the job id."""
    prov = params["provenance"]
    assert prov["slurm_job"] == 800546
    assert prov["source_pickle_sha256"] == EXPECTED_PICKLE_SHA256


def test_class_encoding_is_recorded(params):
    """0 = osteocyte, 1 = osteoblast, as assigned in step5_utils."""
    assert params["classes"][0] == "osteocyte"
    assert params["classes"][1] == "osteoblast"
    assert params["positive_class"] == 1


def test_28_numbers(params):
    """9 means + 9 scales + 9 coefficients + 1 intercept."""
    n = sum(1 for f in params["features"] for k in ("mean", "scale", "coef"))
    assert n + 1 == 28


def test_self_test_vectors_are_self_consistent(params):
    """The worked examples reproduce from the artifact's own numbers."""
    intercept = params["intercept"]
    coefs = [f["coef"] for f in params["features"]]
    cases = {c["name"]: c for c in params["self_test"]}

    at_mean = cases["all_features_at_their_mean"]
    assert at_mean["expected_logit"] == pytest.approx(intercept, abs=0, rel=0)

    at_plus1 = cases["all_features_one_sd_above_mean"]
    assert at_plus1["expected_logit"] == pytest.approx(
        intercept + sum(coefs), abs=1e-12)
    assert at_plus1["expected_p_osteoblast"] == pytest.approx(
        1.0 / (1.0 + np.exp(-(intercept + sum(coefs)))), abs=1e-12)


def test_self_test_vectors_round_trip_through_the_loader(params):
    """Feeding mean, and mean+scale, gives the artifact's stated answers."""
    means = {f["name"]: f["mean"] for f in params["features"]}
    plus1 = {f["name"]: f["mean"] + f["scale"] for f in params["features"]}
    df = pd.DataFrame([means, plus1])

    proba = model_io.predict_osteoblast_proba(params, df)
    cases = {c["name"]: c for c in params["self_test"]}
    assert proba.iloc[0] == pytest.approx(
        cases["all_features_at_their_mean"]["expected_p_osteoblast"],
        abs=1e-12)
    assert proba.iloc[1] == pytest.approx(
        cases["all_features_one_sd_above_mean"]["expected_p_osteoblast"],
        abs=1e-12)


# --------------------------------------------------------------------------
# The artifact equals the published fit
# --------------------------------------------------------------------------

@needs_pickle
def test_pickle_fixture_is_the_expected_fit():
    """Guard the fixture by hash, never by filename.

    A different, 1-feature model with the identical basename lives at
    output/demo/step6/classifier_model.pkl and loads without complaint.
    """
    sha = hashlib.sha256(PICKLE.read_bytes()).hexdigest()
    assert sha == EXPECTED_PICKLE_SHA256, (
        f"{PICKLE} is not the published fit (sha256 {sha}). Select the model "
        "by hash, not by path."
    )


@needs_pickle
def test_artifact_numbers_equal_the_published_fit(params, published):
    """All 28 numbers match the pickle exactly, to float64 precision."""
    scaler = published.named_steps["scaler"]
    lr = published.named_steps["lr"]

    art_mean = np.array([f["mean"] for f in params["features"]])
    art_scale = np.array([f["scale"] for f in params["features"]])
    art_coef = np.array([f["coef"] for f in params["features"]])

    np.testing.assert_array_equal(art_mean, scaler.mean_)
    np.testing.assert_array_equal(art_scale, scaler.scale_)
    np.testing.assert_array_equal(art_coef, lr.coef_[0])
    assert params["intercept"] == float(lr.intercept_[0])
    assert list(lr.classes_) == [0, 1]


@needs_pickle
def test_loader_reproduces_published_predictions(params, published):
    """The by-name loader agrees with the pipeline on pseudo-random input."""
    rng = np.random.default_rng(1337)
    n = 500
    cols = {}
    for f in params["features"]:
        cols[f["name"]] = rng.normal(f["mean"], f["scale"], n)
    df = pd.DataFrame(cols)

    ours = model_io.predict_osteoblast_proba(params, df).to_numpy()
    theirs = published.predict_proba(df[EXPECTED_FEATURES].to_numpy())[:, 1]
    np.testing.assert_allclose(ours, theirs, rtol=0, atol=1e-12)


@needs_pickle
def test_loader_is_immune_to_column_permutation(params, published):
    """The failure mode that motivated the artifact cannot occur by name.

    Shuffling the caller's column order changes the pickle's answer wildly
    while leaving the by-name loader's answer bit-identical.
    """
    rng = np.random.default_rng(20260816)
    n = 200
    df = pd.DataFrame({
        f["name"]: rng.normal(f["mean"], f["scale"], n)
        for f in params["features"]
    })
    shuffled = list(EXPECTED_FEATURES)
    rng.shuffle(shuffled)
    assert shuffled != EXPECTED_FEATURES

    ours_ordered = model_io.predict_osteoblast_proba(params, df).to_numpy()
    ours_shuffled = model_io.predict_osteoblast_proba(
        params, df[shuffled]).to_numpy()
    np.testing.assert_array_equal(ours_ordered, ours_shuffled)

    # The positional consumer, by contrast, silently produces a different
    # answer from the same data.
    theirs_shuffled = published.predict_proba(
        df[shuffled].to_numpy())[:, 1]
    assert not np.allclose(ours_ordered, theirs_shuffled, atol=1e-6)


def test_missing_feature_raises_rather_than_imputing(params):
    """A dropped column must fail loudly, not be quietly filled in."""
    df = pd.DataFrame({
        f["name"]: [f["mean"]] for f in params["features"][:-1]
    })
    with pytest.raises(KeyError, match="HE_ratio"):
        model_io.predict_osteoblast_proba(params, df)
