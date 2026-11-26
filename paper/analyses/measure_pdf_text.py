#!/usr/bin/env python3
"""Measure text size and page geometry in a figure PDF.

Why this script exists
----------------------
The co-authors' lettering gate, ``check_figure_text.py``, derives a
character's point size from the PDF text matrix, using ``hypot(a, b)``
on the matrix's scale terms. That is correct for artwork exported from
a vector illustrator, in which the scale really does live in the text
matrix. It is wrong for anything matplotlib emits: matplotlib leaves
the text matrix as the identity and sets the size through the ``Tf``
operator instead, so every character measures exactly 1.0 pt and the
gate reports a false FAIL on every character of every figure.

This was confirmed on 2026-08-11 against Figure 1 (378 characters, all
reported as 1.0 pt) and Supplementary Figure S4 (125 characters, same).
Two independent extractions, PyMuPDF span sizes and pdfminer's
``LTChar.size``, both return the true sizes on the same files.

So: use this script as the lettering gate for every matplotlib-produced
figure in the set, which is Figure 1, Supplementary Figure S4 and the
graphical abstract. ``check_figure_text.py`` remains valid for the
illustrator's vector panels.

Both extraction backends are run and cross-checked against each other,
because a single backend agreeing with itself proves nothing.

Usage
-----
    python paper/analyses/measure_pdf_text.py FIGURE.pdf [--min-pt 9.0]
                                       [--width-mm 190.0]

Exit status is 0 only when every check passes, so the script can be
used directly as a gate in a render script or a shell pipeline.
"""

from __future__ import annotations

import argparse
import collections
import math
import sys

PT_PER_INCH = 72.0
MM_PER_INCH = 25.4
PT_PER_MM = PT_PER_INCH / MM_PER_INCH  # 2.8346 pt per mm

# Sizes are compared after rounding to this many decimals. Matplotlib
# writes a 9 pt label as 9.0 pt, but a PDF viewer library can return
# 8.999996 after a matrix round-trip, and a naive >= comparison would
# then fail a compliant figure.
SIZE_DECIMALS = 2
TOLERANCE_PT = 0.01


def measure_pymupdf(pdf_path):
    """Return per-page text sizes using PyMuPDF span metadata.

    Args:
        pdf_path: Path to the PDF.

    Returns:
        List of dicts, one per page, each with the page width and
        height in points and a Counter of rounded font sizes, plus the
        set of font names encountered.
    """
    import fitz  # PyMuPDF

    pages = []
    with fitz.open(pdf_path) as doc:
        for page in doc:
            sizes = collections.Counter()
            fonts = set()
            data = page.get_text("dict")
            for block in data.get("blocks", []):
                for line in block.get("lines", []):
                    for span in line.get("spans", []):
                        text = span.get("text", "")
                        n_glyphs = len(text.strip())
                        if n_glyphs == 0:
                            continue
                        sizes[round(span["size"], SIZE_DECIMALS)] += n_glyphs
                        fonts.add(span.get("font", "?"))
            pages.append({
                "width_pt": page.rect.width,
                "height_pt": page.rect.height,
                "sizes": sizes,
                "fonts": fonts,
            })
    return pages


def measure_pdfminer(pdf_path):
    """Return per-page text sizes using pdfminer ``LTChar.size``.

    This is the independent cross-check on :func:`measure_pymupdf`.
    ``LTChar.size`` already accounts for the ``Tf`` operator, which is
    exactly the term the text-matrix approach misses.

    Args:
        pdf_path: Path to the PDF.

    Returns:
        List of dicts with the same shape as :func:`measure_pymupdf`
        returns, minus the font names.
    """
    from pdfminer.high_level import extract_pages
    from pdfminer.layout import LTChar, LTTextContainer

    pages = []
    for layout in extract_pages(pdf_path):
        sizes = collections.Counter()
        stack = list(layout)
        while stack:
            element = stack.pop()
            if isinstance(element, LTChar):
                if element.get_text().strip():
                    sizes[round(element.size, SIZE_DECIMALS)] += 1
            elif isinstance(element, (LTTextContainer, list)) or hasattr(
                    element, "__iter__"):
                try:
                    stack.extend(list(element))
                except TypeError:
                    pass
        pages.append({
            "width_pt": layout.width,
            "height_pt": layout.height,
            "sizes": sizes,
        })
    return pages


def summarize(pdf_path, min_pt, width_mm):
    """Run both backends, print the report, and return a pass flag.

    Args:
        pdf_path: Path to the PDF.
        min_pt: Lettering floor in points at final printed size.
        width_mm: Declared final width in millimeters, or None to skip
            the geometry check.

    Returns:
        True when every check passed.
    """
    mu = measure_pymupdf(pdf_path)
    pm = measure_pdfminer(pdf_path)

    ok = True
    print(f"--- lettering report: {pdf_path} ---")

    if len(mu) != len(pm):
        print(f"page count mismatch: PyMuPDF {len(mu)}, pdfminer {len(pm)}")
        return False

    for index, (page_mu, page_pm) in enumerate(zip(mu, pm), start=1):
        w_mm = page_mu["width_pt"] / PT_PER_MM
        h_mm = page_mu["height_pt"] / PT_PER_MM
        print(f"page {index}: {w_mm:.2f} x {h_mm:.2f} mm "
              f"({page_mu['width_pt']:.2f} x {page_mu['height_pt']:.2f} pt)")

        if width_mm is not None:
            # 0.05 mm is well below any printing tolerance and well
            # above the float noise of a points-to-mm conversion.
            geometry_ok = abs(w_mm - width_mm) <= 0.05
            ok = ok and geometry_ok
            print(f"  declared width  : {width_mm:.2f} mm "
                  f"({'PASS' if geometry_ok else 'FAIL'})")

        if not page_mu["sizes"]:
            print("  no text on this page")
            continue

        for size, count in sorted(page_mu["sizes"].items()):
            print(f"  {size:>6.2f} pt : {count:5d} glyphs")
        print(f"  fonts           : {', '.join(sorted(page_mu['fonts']))}")

        smallest = min(page_mu["sizes"])
        floor_ok = smallest >= min_pt - TOLERANCE_PT
        ok = ok and floor_ok
        print(f"  smallest text   : {smallest:.2f} pt "
              f"({'PASS' if floor_ok else 'FAIL'} >= {min_pt:.1f})")

        # Cross-check. The two libraries count glyphs slightly
        # differently (pdfminer counts every character object, PyMuPDF
        # counts characters inside spans), so compare the size *set*
        # and the minimum, not the counts.
        mu_sizes = set(page_mu["sizes"])
        pm_sizes = set(page_pm["sizes"])
        agree = (mu_sizes == pm_sizes
                 and math.isclose(min(mu_sizes), min(pm_sizes),
                                  abs_tol=TOLERANCE_PT))
        ok = ok and agree
        if agree:
            print("  backend agreement: PASS (PyMuPDF == pdfminer)")
        else:
            print("  backend agreement: FAIL")
            print(f"    PyMuPDF  sizes: {sorted(mu_sizes)}")
            print(f"    pdfminer sizes: {sorted(pm_sizes)}")

    print(f"verdict: {'PASS' if ok else 'FAIL'}")
    return ok


def main():
    parser = argparse.ArgumentParser(
        description="Measure text point sizes and page geometry in a "
                    "figure PDF, using two independent backends.")
    parser.add_argument("pdf", help="Path to the figure PDF.")
    parser.add_argument("--min-pt", type=float, default=9.0,
                        help="Lettering floor in points (default 9.0, "
                             "the set-wide floor; the journal's hard "
                             "floor is 7).")
    parser.add_argument("--width-mm", type=float, default=190.0,
                        help="Declared final width in mm (default 190, "
                             "the two-column width). Pass 0 to skip.")
    args = parser.parse_args()

    width = None if args.width_mm == 0 else args.width_mm
    sys.exit(0 if summarize(args.pdf, args.min_pt, width) else 1)


if __name__ == "__main__":
    main()
