"""Smoke tests for the per-cell-type recall analysis (paper/analyses/pertype_recall.py).

The analysis repeats the Step 4 matching, so its tests sit beside Step 4.
They need no data: they check that the script finds this repository's
``pipeline/`` folder by default, that its one-to-one matching equals Step 4's
greedy matching on a toy case, and that ``--help`` runs. In the analysis
container (which holds only ``pipeline/``) the script is absent and the
tests are skipped.
"""
import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CANDIDATES = [REPO / "paper" / "analyses" / "pertype_recall.py", REPO / "scripts" / "pertype_recall.py"]
SCRIPT = next((p for p in CANDIDATES if p.is_file()), None)
pytestmark = pytest.mark.skipif(SCRIPT is None, reason="pertype_recall.py is not in this tree")


@pytest.fixture(scope="module")
def mod():
    spec = importlib.util.spec_from_file_location("pertype_recall", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_default_pipeline_is_this_repository(mod):
    assert mod.DEFAULT_PIPELINE == REPO / "pipeline"
    assert (mod.DEFAULT_PIPELINE / "step4_detection_eval" / "step4_utils.py").is_file()
    mod._init(mod.DEFAULT_PIPELINE)
    assert mod.s4 is not None and hasattr(mod.s4, "greedy_match_counts")


def test_greedy_match_is_one_to_one_nearest_first(mod):
    gt = np.array([[0.0, 0.0], [3.0, 0.0], [100.0, 0.0]])
    pr = np.array([[1.0, 0.0], [50.0, 0.0]])
    m = mod.greedy_match(gt, pr, 10.0)
    # Both near dots want detection 0; the closer one (distance 1) gets it.
    assert m.tolist() == [0, -1, -1]
    assert mod.greedy_match(np.zeros((0, 2)), pr, 10.0).tolist() == []
    assert mod.greedy_match(gt, np.zeros((0, 2)), 10.0).tolist() == [-1, -1, -1]


def test_greedy_match_counts_equal_step4(mod):
    mod._init(mod.DEFAULT_PIPELINE)
    rng = np.random.default_rng(3)
    gt = rng.uniform(0, 200, (60, 2))
    pr = rng.uniform(0, 200, (80, 2))
    m = mod.greedy_match(gt, pr, 10.0)
    tp = int((m >= 0).sum())
    assert len(set(m[m >= 0].tolist())) == tp          # one-to-one
    res = mod.s4.greedy_match_counts(gt, pr, 10.0)
    step4_tp = res[0] if isinstance(res, tuple) else res["tp"]
    assert tp == int(step4_tp)


def test_help_runs():
    r = subprocess.run([sys.executable, str(SCRIPT), "--help"], capture_output=True, text=True)
    assert r.returncode == 0 and "--step4-csv" in r.stdout
