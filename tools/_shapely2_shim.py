"""Compat shim for shapely 2.x when used with wholeslidedata 0.0.15.

wholeslidedata 0.0.15's annotation parser calls
``shapely.geometry.Polygon(coordinates=...)``, a keyword that shapely
2.x removed (Polygon's __new__ now only takes positional ``shell`` and
``holes``). Import this module ONCE before any ``wholeslidedata``
import to monkey-patch ``Polygon.__new__`` back to accepting
``coordinates=`` (translated to the shell argument).

Context: container images that preinstall shapely 2.x as a transitive
dep of wholeslidedata 0.0.15 will silently ignore a ``shapely<2`` pin
in requirements.txt (pip will not downgrade a package that another
installed package lists as a requirement), so the kwarg-removal trip
hazard surfaces at runtime instead of install time.

No-op on shapely 1.x (the ``coordinates=`` kwarg is still accepted
natively). Idempotent: safe to import multiple times.
"""
from __future__ import annotations

import shapely
import shapely.geometry


_SHIM_APPLIED_FLAG = "_osteovision_shapely2_shim_applied"


def _major_version() -> int:
    try:
        return int(shapely.__version__.split(".", 1)[0])
    except (ValueError, IndexError):
        return 0


def _install_shim() -> None:
    if getattr(shapely.geometry.Polygon, _SHIM_APPLIED_FLAG, False):
        return

    original_new = shapely.geometry.Polygon.__new__

    def _polygon_new_compat(cls, shell=None, holes=None, **kwargs):
        # wholeslidedata 0.0.15 subclasses Polygon and forwards a bag
        # of subclass-specific kwargs (`coordinates=`, `label=`, …) to
        # super().__new__. shapely 1.x silently ignored unknown kwargs;
        # shapely 2.x rejects them. Translate `coordinates=` to the
        # shell positional and drop everything else — the subclass's
        # __init__ sets those as instance attributes afterwards.
        coords = kwargs.pop("coordinates", None)
        if coords is not None and shell is None:
            shell = coords
        # Pass ONLY shell and holes to shapely 2.x; discard the rest.
        return original_new(cls, shell, holes)

    shapely.geometry.Polygon.__new__ = _polygon_new_compat
    setattr(shapely.geometry.Polygon, _SHIM_APPLIED_FLAG, True)


if _major_version() >= 2:
    _install_shim()

    # Fail fast if the patch didn't stick — better to crash here than
    # inside wholeslidedata's annotation parser with a confusing stack.
    # Test with the two kwargs we've seen wholeslidedata 0.0.15 pass
    # (coordinates=, label=) plus a dummy unknown kwarg to confirm the
    # shim drops arbitrary extra kwargs rather than whitelisting.
    try:
        shapely.geometry.Polygon(
            [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)],
            coordinates=None,
            label="test",
            _unknown_kwarg=42,
        )
    except TypeError as exc:  # pragma: no cover
        raise RuntimeError(
            "tools/_shapely2_shim.py failed to patch "
            "shapely.geometry.Polygon.__new__; wholeslidedata "
            "annotation parsing will not work on shapely "
            f"{shapely.__version__}. Underlying error: {exc}"
        ) from exc
