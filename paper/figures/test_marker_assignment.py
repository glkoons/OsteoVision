"""Pin the cell-type marker assignment so an inversion cannot ship.

Why this file exists
--------------------
This paper's entire subject is telling osteoblasts and osteocytes apart.
A figure that renders cleanly, clears every export check, and labels
osteoblasts as osteocytes is the worst failure mode available here, and
until this file was written nothing in the repository could catch it:
no test asserted which color was bound to which cell type, so an
inversion passed the whole suite.

That risk was not hypothetical. At the time of the 2026-08-11 palette
migration, three scripts hard-coded the color pair with the assignment
reversed relative to the canonical ``_common.CELL_STYLE`` mapping, and
one of them wrote its reversed colors into exported ASAP annotation
XML, so the inversion escaped into artifacts rather than staying inside
a figure.

What is pinned
--------------
1. The canonical mapping in ``_common.CELL_STYLE``: color, marker shape
   and label, per cell type, by name.
2. The same mapping as re-exported by ``_marker_system``, and the fact
   that the two agree. Two definitions that drift are how an inversion
   gets in.
3. The contrast-stroke binding. White under navy and black under yellow
   is not interchangeable: navy measures 12.76:1 against white and only
   1.65:1 against black, yellow 15.22:1 against black and only 1.38:1
   against white. A reversed binding produces a marker whose outline is
   invisible, and an unoutlined yellow marker on white marrow space is
   the specific failure this rule exists to prevent.
4. The fill-state convention, asserted from what the drawing functions
   actually draw rather than from their names: expert ground truth is
   **filled**, model output is **open**.
5. The color constants in every module outside ``paper/figures`` that
   hard-codes a cell-type-to-color binding, read straight from the
   source with :mod:`ast` so the test does not have to import scripts
   with heavy dependencies.

Adding a new consumer
---------------------
If a new module binds a color to a cell type, add it to
:data:`HARDCODED_BINDINGS` below. A binding that is not listed here is
not protected.
"""

from __future__ import annotations

import ast
import importlib
import os
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
os.environ.setdefault("MPLBACKEND", "Agg")

_common = importlib.import_module("_common")
_marker_system = importlib.import_module("_marker_system")

# ---------------------------------------------------------------------------
# The canonical assignment, written out literally on purpose
# ---------------------------------------------------------------------------
#
# These four literals are the whole point of the file. They are stated
# here rather than imported so that the test fails when the source
# changes, instead of agreeing with whatever the source happens to say.
# Adopted 2026-08-11, superseding the orange/teal pair adopted
# 2026-06-08. The rationale for the change is separation from the
# histology itself, not color-vision deficiency: the retired dark red
# converged with eosin pink under simulated deuteranopia at a
# CAM02-UCS difference of 14.8 against sampled tissue colors, and the
# adopted pair roughly doubles that margin to 30.7.

NAVY = "#08306B"      # osteoblast
YELLOW = "#FFD92F"    # osteocyte
WHITE = "#FFFFFF"     # contrast stroke under navy
BLACK = "#000000"     # contrast stroke under yellow

RETIRED_HEXES = {
    "#E69F00": "retired 2026-08-11 (Okabe-Ito orange, was osteoblast)",
    "#00AFDC": "retired 2026-08-11 (project teal, was osteocyte)",
    "#8B0000": "superseded 2026-08-11 (dark red, was osteoblast)",
    "#6BAED6": "superseded 2026-08-11 (light blue, was osteocyte)",
}

# Modules outside paper/figures that hard-code a cell-type color binding.
# Each entry maps a repo-relative path to the module-level constant
# names that must hold each color.
HARDCODED_BINDINGS = {
    "paper/analyses/analyze_lacuna_features.py": {
        "COLOR_OB": NAVY,
        "COLOR_OC": YELLOW,
    },
    "scripts/analyze_estd_distance_correlation.py": {
        "COLOR_OB": NAVY,
        "COLOR_OC": YELLOW,
    },
    "paper/analyses/_showcase_utils.py": {
        "ASAP_COLOR_OSTEOBLAST": NAVY,
        "ASAP_COLOR_OSTEOCYTE": YELLOW,
    },
    "pub/poster/figures/asap/capture_showcase_panels.py": {
        "OB_PRED_COLOR": NAVY,
        "OC_PRED_COLOR": YELLOW,
    },
    "pub/poster/figures/make_cell_pipeline_showcase.py": {
        "COLOR_OB": NAVY,
        "COLOR_OC": YELLOW,
    },
}


def module_constants(rel_path):
    """Read module-level string constants without importing the module.

    Importing these modules would pull in matplotlib, OpenSlide and the
    pipeline packages, which is both slow and unnecessary: the binding
    under test is a literal assignment at module level, so the abstract
    syntax tree is a complete and much cheaper source of truth.

    Args:
        rel_path: Path to the module, relative to the repository root.

    Returns:
        Dict mapping each assigned name to its string value. Names
        assigned a non-string expression are omitted.
    """
    source = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
    tree = ast.parse(source)
    found = {}
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        if not isinstance(node.value, ast.Constant):
            continue
        if not isinstance(node.value.value, str):
            continue
        for target in node.targets:
            if isinstance(target, ast.Name):
                found[target.id] = node.value.value
    return found


class TestCanonicalAssignment:
    """The mapping in ``_common.CELL_STYLE``, asserted by name."""

    def test_osteoblast_is_navy_square(self):
        style = _common.CELL_STYLE["OB"]
        assert style["color"].upper() == NAVY, (
            f"osteoblast color is {style['color']}, expected {NAVY}")
        assert style["marker"] == "s", (
            f"osteoblast marker is {style['marker']!r}, expected 's'. "
            "Shape carries cell type redundantly with color and is what "
            "the grayscale check relies on; it must not be dropped.")
        assert style["label"] == "Osteoblast"

    def test_osteocyte_is_yellow_circle(self):
        style = _common.CELL_STYLE["OC"]
        assert style["color"].upper() == YELLOW, (
            f"osteocyte color is {style['color']}, expected {YELLOW}")
        assert style["marker"] == "o", (
            f"osteocyte marker is {style['marker']!r}, expected 'o'")
        assert style["label"] == "Osteocyte"

    def test_the_two_cell_types_are_not_swapped(self):
        # The assertions above would both fail on a swap, but they would
        # fail with two confusing messages about wrong colors rather than
        # one that names the actual defect. This is the diagnostic.
        assert _common.CELL_STYLE["OB"]["color"].upper() != YELLOW, (
            "osteoblast is bound to the osteocyte color: the mapping is "
            "INVERTED")
        assert _common.CELL_STYLE["OC"]["color"].upper() != NAVY, (
            "osteocyte is bound to the osteoblast color: the mapping is "
            "INVERTED")

    @pytest.mark.parametrize("key", ["OB", "OC"])
    def test_no_retired_hex_survives(self, key):
        color = _common.CELL_STYLE[key]["color"].upper()
        assert color not in RETIRED_HEXES, (
            f"CELL_STYLE[{key!r}] still carries {color}: "
            f"{RETIRED_HEXES.get(color, '')}")


class TestMarkerSystemAgrees:
    """``_marker_system`` must not become a second, divergent source."""

    def test_colors_match_common(self):
        assert _marker_system.CELL_COLOR["osteoblast"].upper() == NAVY
        assert _marker_system.CELL_COLOR["osteocyte"].upper() == YELLOW
        assert (_marker_system.CELL_COLOR["osteoblast"].upper()
                == _common.CELL_STYLE["OB"]["color"].upper()), (
            "_marker_system and _common disagree on the osteoblast color; "
            "one of the two figures using them would ship inverted")
        assert (_marker_system.CELL_COLOR["osteocyte"].upper()
                == _common.CELL_STYLE["OC"]["color"].upper()), (
            "_marker_system and _common disagree on the osteocyte color")

    def test_markers_match_common(self):
        assert (_marker_system.CELL_MARKER["osteoblast"]
                == _common.CELL_STYLE["OB"]["marker"] == "s")
        assert (_marker_system.CELL_MARKER["osteocyte"]
                == _common.CELL_STYLE["OC"]["marker"] == "o")

    def test_contrast_stroke_binding_is_not_reversed(self):
        contrast = {k.upper(): v.upper()
                    for k, v in _marker_system.CONTRAST.items()}
        assert contrast[NAVY] == WHITE, (
            "the stroke under navy must be white: navy measures 12.76:1 "
            "against white and only 1.65:1 against black")
        assert contrast[YELLOW] == BLACK, (
            "the stroke under yellow must be black: yellow measures "
            "15.22:1 against black and only 1.38:1 against white. An "
            "unoutlined yellow marker on white marrow space is the "
            "specific failure this rule prevents.")


class TestFillStateConvention:
    """Expert ground truth is filled; model output is open.

    Asserted from what the functions draw, not from what they are
    named. The convention was inverted on 2026-08-11, so a test that
    trusted the function names would have kept passing across the very
    change it exists to police.
    """

    @staticmethod
    def _facecolors(draw_fn, label):
        import matplotlib.pyplot as plt
        import numpy as np

        fig, ax = plt.subplots()
        try:
            draw_fn(ax, np.array([[0.0, 0.0], [1.0, 1.0]]), label)
            return [c.get_facecolor() for c in ax.collections]
        finally:
            plt.close(fig)

    def test_expert_markers_are_filled(self):
        faces = self._facecolors(_marker_system.draw_expert, "osteoblast")
        assert faces, "draw_expert drew nothing"
        # A filled marker has at least one collection with a non-zero
        # alpha face. "none" comes back as an empty array or alpha 0.
        assert any(len(f) and f[0][3] > 0 for f in faces), (
            "expert markers are drawn unfilled. Since 2026-08-11 filled "
            "means expert ground truth and open means model output.")

    def test_model_markers_are_open(self):
        faces = self._facecolors(_marker_system.draw_model, "osteoblast")
        assert faces, "draw_model drew nothing"
        assert all(len(f) == 0 or f[0][3] == 0 for f in faces), (
            "model markers are drawn filled. Since 2026-08-11 open means "
            "model output; open markers let tissue read through on the "
            "densely marked panels.")

    def test_open_markers_use_a_double_stroke(self):
        # An open marker has no fill, so its stroke and its contrasting
        # edge are the same line. It therefore needs two concentric
        # strokes, the cell-type color over a wider contrasting one. A
        # single thin edge, which is correct for a filled marker, is
        # invisible on an open one.
        import matplotlib.pyplot as plt
        import numpy as np

        fig, ax = plt.subplots()
        try:
            _marker_system.draw_model(
                ax, np.array([[0.0, 0.0]]), "osteocyte")
            assert len(ax.collections) == 2, (
                f"open markers drew {len(ax.collections)} stroke(s); the "
                "double-stroke treatment needs exactly 2")
            widths = [c.get_linewidth()[0] for c in ax.collections]
            assert widths[0] > widths[1], (
                "the contrasting stroke must be drawn beneath and wider "
                f"than the color stroke; got {widths}")
        finally:
            plt.close(fig)


class TestHardcodedBindingsOutsideFigures:
    """Modules that hard-code the pair rather than importing it.

    These are the sites that were found inverted on 2026-08-11. They are
    pinned by reading the source, so the test covers modules this suite
    cannot import.
    """

    @pytest.mark.parametrize("rel_path", sorted(HARDCODED_BINDINGS))
    def test_binding_is_correct(self, rel_path):
        if not (REPO_ROOT / rel_path).exists():
            pytest.skip(f"{rel_path} is not in this tree (stripped from the public export)")
        constants = module_constants(rel_path)
        for name, expected in HARDCODED_BINDINGS[rel_path].items():
            assert name in constants, (
                f"{rel_path} no longer defines {name}; either the module "
                "changed or this pin is stale. Update HARDCODED_BINDINGS.")
            actual = constants[name].upper()
            assert actual == expected, (
                f"{rel_path}:{name} is {actual}, expected {expected}. "
                "If the two cell-type colors have been exchanged, this is "
                "an INVERSION, which renders and exports cleanly while "
                "labeling every osteoblast as an osteocyte.")

    @pytest.mark.parametrize("rel_path", sorted(HARDCODED_BINDINGS))
    def test_no_retired_hex_survives(self, rel_path):
        if not (REPO_ROOT / rel_path).exists():
            pytest.skip(f"{rel_path} is not in this tree (stripped from the public export)")
        constants = module_constants(rel_path)
        for name in HARDCODED_BINDINGS[rel_path]:
            actual = constants.get(name, "").upper()
            assert actual not in RETIRED_HEXES, (
                f"{rel_path}:{name} still carries {actual}: "
                f"{RETIRED_HEXES.get(actual, '')}")
