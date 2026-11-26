"""Figure C.1 renders from its four micrographs."""
import importlib.util
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent


def test_figC1_renders(tmp_path):
    spec = importlib.util.spec_from_file_location("figC1", HERE / "figC1_annotation_protocol.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    try:
        src = m.default_src()
    except SystemExit:
        pytest.skip("figC1 micrographs not present")
    out = tmp_path / "C1.png"
    assert m.main(["--output", str(out), "--src-dir", str(src)]) == 0
    assert out.stat().st_size > 100_000
