"""Applying the released classifier_parameters.yaml in predict_full_dataset.

ParameterFileModel must reproduce the file's own self-test values, select
features by name (column order irrelevant), and refuse a bare array.

Run with:
    python -m pytest pipeline/step5_classification/test_parameter_file_model.py -v
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import model_io  # noqa: E402
import step5_utils  # noqa: E402

YAML = HERE / "model" / "classifier_parameters.yaml"


def _frame(params, z):
    """One row of RAW features whose standardized value is z for every feature."""
    return pd.DataFrame([{f["name"]: f["mean"] + z * f["scale"] for f in params["features"]}])


def test_self_test_values():
    m = step5_utils.load_prediction_model(YAML)
    assert isinstance(m, step5_utils.ParameterFileModel)
    assert m.n_features_in_ == 9
    for case, z in (("all_features_at_their_mean", 0.0), ("all_features_one_sd_above_mean", 1.0)):
        expected = next(t for t in m.params["self_test"] if t["name"] == case)
        p = m.predict_proba(_frame(m.params, z))
        assert p.shape == (1, 2)
        assert p[0, 1] == pytest.approx(expected["expected_p_osteoblast"], abs=1e-12)
        assert p[0, 0] == pytest.approx(1 - expected["expected_p_osteoblast"], abs=1e-12)
        assert m.predict(_frame(m.params, z))[0] == int(expected["expected_p_osteoblast"] >= 0.5)


def test_column_order_does_not_matter():
    m = step5_utils.ParameterFileModel(YAML)
    rng = np.random.default_rng(0)
    df = pd.DataFrame({f["name"]: f["mean"] + f["scale"] * rng.standard_normal(50)
                       for f in m.params["features"]})
    shuffled = df[list(reversed(df.columns))]
    assert np.array_equal(m.predict_proba(df), m.predict_proba(shuffled))
    ref = model_io.predict_osteoblast_proba(model_io.load_classifier_parameters(YAML), df)
    assert np.allclose(m.predict_proba(df)[:, 1], ref.to_numpy())


def test_bare_array_is_refused():
    m = step5_utils.ParameterFileModel(YAML)
    with pytest.raises(TypeError):
        m.predict_proba(np.zeros((1, 9)))


def test_missing_feature_is_loud():
    m = step5_utils.ParameterFileModel(YAML)
    df = _frame(m.params, 0.0).drop(columns=["H_mean"])
    with pytest.raises(KeyError):
        m.predict_proba(df)


def test_missing_model_path_names_the_parameter_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="classifier_parameters.yaml"):
        step5_utils.load_prediction_model(tmp_path / "nope.pkl")


def test_pickle_still_loads(tmp_path):
    import pickle

    p = tmp_path / "m.pkl"
    p.write_bytes(pickle.dumps({"stand-in": 1}))
    assert step5_utils.load_prediction_model(p) == {"stand-in": 1}
