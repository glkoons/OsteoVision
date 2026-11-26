#!/usr/bin/env python3
"""Figure C.1 of the Supplementary Information: annotation protocol reference images.

A 2 x 2 panel of the four reference micrographs from the annotation
protocol, with labels and arrows: (A) osteoblasts and osteocytes, with three
osteocyte lacunae ringed; (B) osteoclasts; (C) and (D) further protocol
examples. The micrographs are in ``figC1_sources/`` next to this script.

Usage::

    python figC1_annotation_protocol.py --output FigureC1.png [--src-dir DIR]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import Ellipse  # noqa: E402
from PIL import Image  # noqa: E402

HERE = Path(__file__).resolve().parent
SOURCES = ("image3.png", "image4.png", "protC2.png", "protC3.png")
SIZE_MM = (150, 153)
K = "#111111"


def _font() -> str:
    try:
        font_manager.findfont("Arial", fallback_to_default=False)
        return "Arial"
    except ValueError:
        return "DejaVu Sans"


def default_src() -> Path:
    c = HERE / "figC1_sources"
    if all((c / s).is_file() for s in SOURCES):
        return c
    raise SystemExit("figC1_sources/ not found; give --src-dir")


def draw(src: Path, output: Path) -> None:
    plt.rcParams.update({"font.family": _font(), "font.size": 8})
    A = Image.open(src / "image3.png"); B = Image.open(src / "image4.png")
    C = Image.open(src / "protC2.png"); Dm = Image.open(src / "protC3.png")
    ay, by = 19, 20
    A = A.crop((0, ay, 1407, ay + 1407)).convert("RGB")
    B = B.crop((0, by, 1452, by + 1452)).convert("RGB")
    C = C.convert("RGB")    # protC2.png and protC3.png are already cropped to the
    Dm = Dm.convert("RGB")  # micrograph (no protocol text, no margins)
    halo = [pe.withStroke(linewidth=2.2, foreground="white")]

    def arrow(ax, tail, tip, color=K):
        ax.annotate("", xy=tip, xytext=tail,
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=1.4, mutation_scale=11, shrinkA=0, shrinkB=0,
                                    path_effects=[pe.withStroke(linewidth=3.0, foreground="white")]))

    def label(ax, xy, s, ha="left", va="center"):
        ax.text(xy[0], xy[1], s, ha=ha, va=va, fontsize=8, fontweight="bold", color=K, path_effects=halo)

    fig, axs = plt.subplots(2, 2, figsize=(SIZE_MM[0] / 25.4, SIZE_MM[1] / 25.4))
    for ax, im, let in zip(axs.ravel(), (A, B, C, Dm), "ABCD"):
        ax.imshow(im, interpolation="lanczos")
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_linewidth(0.6); s.set_color("#4D4D4D")
        ax.text(-0.01, 1.015, let, transform=ax.transAxes, ha="left", va="bottom", fontsize=10, fontweight="bold")
    a = axs[0, 0]
    label(a, (25, 1335 - ay), "Osteoblasts"); arrow(a, (60, 1280 - ay), (86, 1085 - ay))
    label(a, (1385, 1345 - ay), "Osteocytes", ha="right"); arrow(a, (1200, 1290 - ay), (1062, 1068 - ay))
    for (x, y) in ((948, 677), (790, 790), (813, 1052)):
        a.add_patch(Ellipse((x, y - ay), 80, 96, angle=-25, fill=False, edgecolor=K, linewidth=1.2,
                            path_effects=[pe.withStroke(linewidth=2.6, foreground="white")]))
    arrow(a, (8, 985 - ay), (118, 926 - ay), color="#0072B2")
    b = axs[0, 1]
    label(b, (735, 1175 - by), "Osteoclasts", ha="left")
    arrow(b, (760, 1120 - by), (525, 850 - by)); arrow(b, (720, 1200 - by), (215, 1365 - by))
    fig.subplots_adjust(left=0.012, right=0.995, top=0.972, bottom=0.005, wspace=0.035, hspace=0.07)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=400)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--src-dir", type=Path, help="folder with the four micrographs (default: figC1_sources/)")
    a = p.parse_args(argv)
    draw(a.src_dir or default_src(), a.output)
    print(f"wrote {a.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
