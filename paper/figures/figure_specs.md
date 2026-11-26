## Figure accessibility standards

All figures produced in this project must meet the following requirements.
These apply to every figure type: bar charts, scatter plots, line plots,
violin plots, slope plots, and any other chart.

### Color palette

Use the Okabe-Ito palette. It is safe for deuteranopia, protanopia, and
tritanopia, and distinguishable in grayscale:

| Role index | Hex | Name |
|---|---|---|
| 1 (primary) | `#00AFDC` | Teal (poster brand) |
| 2 | `#E69F00` | Orange |
| 3 | `#56B4E9` | Sky blue |
| 4 | `#009E73` | Bluish green |
| 5 | `#F0E442` | Yellow (avoid for lines; use for fills only) |
| 6 | `#0072B2` | Blue |
| 7 | `#D55E00` | Vermilion |
| 8 | `#CC79A7` | Reddish purple |
| Gray | `#999999` | Reference lines, secondary elements |

Never use red–green pairs (`#FF0000` / `#00FF00`) or cyan–magenta pairs
as the sole differentiator between data series.

### Cell-type markers (a deliberate exception to the palette above)

Adopted 2026-08-11. Canonical in `paper/figures/_common.py` as
`CELL_STYLE`, and pinned by `paper/figures/test_marker_assignment.py`.

| Cell type | Color | Shape | Contrast stroke |
|---|---|---|---|
| Osteoblast | `#08306B` navy | `s` square | white `#FFFFFF` |
| Osteocyte | `#FFD92F` yellow | `o` circle | black `#000000` |

Four rules govern this pair, and none of them is stylistic.

**These two hues mean cell type and nothing else.** Navy `#08306B` and
yellow `#FFD92F` are reserved. No other variable may be encoded by
either one, in any figure. Enter the two hexes exactly: an export with
color management turned on shifts them (a delivered set of panels came
back as `#09427E` and `#FFDE3C`).

**Shape stays redundant with color.** It is what carries cell type
through the grayscale check and through any single-channel
reproduction, so it must not be dropped to simplify a figure.

**Square and circle are likewise reserved, in every figure.** A square
means osteoblast and a circle means osteocyte throughout the figure set,
including figures that draw no cell type. Any other marker series uses
the non-reserved shapes (diamond, triangles; see "Marker shapes"), in
neutral grey unless a palette color is needed. Adopted 2026-10-02 at the
author's request, so that one color and shape pairing holds across all
figures.

**The contrast-stroke binding is not interchangeable.** Navy measures
12.76:1 against white and only 1.65:1 against black; yellow measures
15.22:1 against black and only 1.38:1 against white. Reversing either
produces a marker with an invisible outline, and an unoutlined yellow
marker on white marrow space is the specific failure to avoid. Open
markers need a double stroke, the cell-type color at about 0.8 pt over a
wider contrasting stroke beneath, because an open marker's stroke and
its edge are the same line.

**Fill state carries ground truth against classifier**, not cell type:
ground truth (expert annotation) is filled, classifier output is open.
In-figure labels say "Ground truth" and "Classifier"; captions say
"ground truth (expert annotation)" at first use.

#### Why these two hexes, and not Okabe-Ito

The pair is chosen for separation from the histology, which is the
substrate every cell-type marker is drawn on, rather than for separation
from a white page. Measured as CAM02-UCS color difference against tissue
colors sampled from a real hematoxylin and eosin field (eosin pink
`#F07890` and `#F078A8`, marrow white `#F0F0F0`, mauve `#D878A8`):

| Pair | ΔE normal | ΔE deuteranopia | ΔE protanopia | Grayscale | Worst case to tissue |
|---|---|---|---|---|---|
| **Adopted `#08306B` / `#FFD92F`** | **87.2** | **88.3** | **84.2** | **9.25:1** | **30.7** |
| Superseded `#8B0000` / `#6BAED6` | 68.4 | 53.7 | 61.6 | 4.12:1 | 14.8 |
| Withdrawn `#003F5C` / `#FFB000` | 75.5 | 76.0 | 66.9 | 6.14:1 | 26.9 |
| Okabe-Ito `#0072B2` / `#E69F00` | 64.7 | 64.4 | 56.9 | 2.30:1 | 23.4 |
| Retired `#E69F00` / `#00AFDC` | | | | 1.14:1 | |

The retired orange/teal pair separates at only 1.14:1 in grayscale,
which is why the whole set moved. Note that the superseded dark red and
light blue pair was never unsafe for color-vision deficiency in itself,
at 53.7 under deuteranopia; it failed against the tissue, because dark
red and eosin pink converge once red-green sensitivity is compressed.

**Method note for any future palette question.** WCAG luminance contrast
measured after color-vision simulation is not a test of whether a
color-blind reader can tell two colors apart. It measures lightness
separation only. Use CAM02-UCS ΔE with the deficiency simulated, and
score against the **sampled substrate colors**, not against a white
background.

### Marker shapes

Circle and square are reserved for cell type (see "Cell-type markers").
For any other marker series, use a non-reserved shape, in this order,
and a distinct color or grey level when there are two or more series:

| Series index | Matplotlib marker | Shape |
|---|---|---|
| 1 | `D` filled | Diamond |
| 2 | `^` filled | Triangle up |
| 3 | `v` filled | Triangle down |
| 4 | `P` filled | Plus (filled) |
| 5 | `D` unfilled (`markerfacecolor='none'`) | Open diamond |
| 6 | `^` unfilled | Open triangle up |

A single neutral series (one point per donor, one point per outlier run)
is a grey diamond.

For slope/connected-dot plots specifically: use filled markers for the
"improved" or "target" series and open/hollow markers for the "baseline"
series, regardless of color.

### Line styles

When a figure has two or more line series, assign each a distinct dash
pattern in addition to a distinct color:

| Series index | Linestyle |
|---|---|
| 1 | `'-'` (solid) |
| 2 | `'--'` (dashed) |
| 3 | `'-.'` (dash-dot) |
| 4 | `':'` (dotted) |

Reference lines (e.g. y=0.5 thresholds) must always be `'--'` in
`#999999`, never the same style as a data series.

### Hatching (bar charts)

When a bar chart has two or more groups, add hatching in addition to
color:

| Series index | Hatch pattern |
|---|---|
| 1 | `''` (none) |
| 2 | `'//'` |
| 3 | `'xx'` |
| 4 | `'oo'` |

### Grayscale readability

After generating any figure, verify it is readable in grayscale:

```python
from PIL import Image
img = Image.open("figures/your_figure.png")
gray = img.convert("L")
gray.save("figures/your_figure_gray_check.png")
```

Check the grayscale version visually. Data series must be distinguishable
by shape and/or pattern alone, not by color alone. Delete the
`_gray_check.png` file after verifying.

### Output clipping

Every figure must be saved so nothing is clipped on any edge. There
are two spec-compliant patterns — pick the one that matches the
figure's constraints:

**Pattern A — tight bounding box with padding** (default for figures
without an exact canvas size requirement):

```python
plt.savefig(path, dpi=300, bbox_inches='tight', pad_inches=0.12)
```

Never use `bbox_inches='tight'` without `pad_inches` — the default
padding clips axis labels.

**Pattern B — explicit margins at a fixed canvas size** (required for
figures that target a specific pixel slot, e.g. the ISPRM 2026 Poster
slot at 1182 × 426 px):

```python
fig, ax = plt.subplots(figsize=(width_in, height_in), dpi=300)
# ... plot ...
fig.subplots_adjust(left=..., right=..., top=..., bottom=...)
fig.savefig(path, dpi=300)          # no bbox_inches='tight'
```

Reserve enough margin (typically `left>=0.12`) for the y-axis label
and tick text. The clipping-avoidance intent is identical to Pattern
A; Pattern B just trades auto-trim for exact output dimensions.

After saving, verify dimensions with Pillow regardless of which
pattern was used:

```python
from PIL import Image
img = Image.open(path)
assert img.size == (expected_width_px, expected_height_px), f"Wrong size: {img.size}"
```

### Vertical title spacing (suptitle vs ax.set_title)

Whenever a figure uses BOTH `fig.suptitle()` AND per-axis
`ax.set_title()` calls, reserve explicit vertical headroom so the
two title lines never overlap. The default matplotlib geometry
(`gridspec(top=0.92)`, suptitle at `y=0.98` default) leaves only
~6 % of figure height between them — adequate for short suptitles
on tall figures, but the suptitle text and the per-axis titles
collide on short panels (especially the common ~5-inch-tall
methods/showcase figures), and the collision is invisible until
the figure is rendered into a slide or PDF where readers actually
look at it. The advisor-meeting PPTX 2026-05-04 was the canonical
miss: `fig_methods_annotated.py` used `top=0.92` + suptitle
default `y=0.98` on a 14 × 4.8 figure, and the suptitle
"Pipeline inputs (single slide, crop)" overlapped the panel-B
title "B. Bone mask + surface-distance EDT" in the rendered PNG.

Rule: when both titles are present, set BOTH the gridspec top
AND the suptitle `y` explicitly so the gap between them clears
the per-axis title font size with margin. The recipe:

```python
fig = plt.figure(figsize=(W, H))                    # H in inches
gs = fig.add_gridspec(rows, cols,
                      top=0.83,                     # leave 17% headroom
                      bottom=0.06,
                      left=0.03, right=0.97,
                      wspace=0.08)
# ... per-axis titles via ax.set_title(...) (default fontsize=10) ...

# Suptitle y=0.96 sits clear of the gridspec top=0.83 boundary
# AND the per-axis title height (~0.14 in for a 10pt font on a
# 4.8 in-tall figure).
fig.suptitle("...", fontsize=13, y=0.96)
```

Sanity check: clearance between `fig.suptitle` (lower edge at
roughly `(y - fontsize/72/H/2)` of figure height) and the
top of the per-axis title region (gridspec `top` + per-axis
`fontsize/72/H`) must be POSITIVE, with at least 0.10 inches of
slack. For the canonical 4.8 in-tall figure with suptitle 13pt
and ax-titles 10pt:

- suptitle bottom edge ≈ `0.96 - 13/72/4.8/2 ≈ 0.96 - 0.019 = 0.94`
- ax-title top edge ≈ `0.83 + 10/72/4.8 ≈ 0.83 + 0.029 = 0.86`
- clearance ≈ `(0.94 - 0.86) × 4.8 in = 0.38 in` → safe

Do NOT rely on `tight_layout` or `bbox_inches='tight'` to fix the
overlap. `tight_layout` respects the suptitle position once placed
but does not recompute the per-axis title layout to avoid the
suptitle. `bbox_inches='tight'` only crops empty edges; it cannot
push titles apart.

If the figure has a single panel and the suptitle is redundant
with the ax title, drop the suptitle entirely and put the
equivalent context in the manuscript's figure caption (the
caption is the canonical place for "Pipeline inputs (single
slide, crop)" type framing anyway). Use a suptitle only when it
genuinely groups multiple panels.

After regenerating, verify the rendered PNG by loading it in a
slide deck or viewer (NOT via the AI's `Read` tool — the
methods-figure render is 3879 × 1367 px, well over the 2000 px
image limit of some AI assistant tools). A correctly-
spaced figure shows the suptitle as a single line clear above the
top edges of every panel's individual title with visible white
space between.

### Sex and age

Sex and age are shown by the axes only: sex as category columns or rows
(Figure 4, Figure 5A), age as an axis or a per-decade effect (Figure 5B).
They are never encoded by color, hatch or marker shape. Adopted
2026-10-02 at the author's request, superseding the sex palette of
2026-08-12 (male `#0072B2` with `'//'` hatch, female `#009E73`). That
palette survives in `paper/figures/_common.py` as `SEX_STYLE` only for the
superseded `fig1_gee_sex_age.py`; no current figure reads it, and new
figures must not.

A figure about sex must therefore name the cell type in the panel
itself when color is the only other cue: Figure 4 prints "Osteoblasts"
and "Osteocytes" inside its two panels.

### Reference line labels

Never place a reference line label (e.g. "0.5") in the interior of the
plot where it may overlap data elements. Always place it at the far right
or far left end of the line, with a white background patch:

```python
ax.text(x_max + 0.05, 0.5, '0.5', va='center', ha='left',
        fontsize=7, color='#999999', style='italic',
        bbox=dict(facecolor='white', edgecolor='none', pad=1))
```

Three recorded exceptions (author-approved 2026-10-02):

1. ROC chance diagonals (Figures 3A, 3B, S3) are named in the legend,
   because every curve converges at both ends of the diagonal.
2. The RR = 1 line of a forest plot (Figure 5) carries no text label;
   the axis tick and the caption name it.
3. The observed-value line of the permutation test (Figure 3C) is dark
   (`#333333`) dashed, not reference grey, because it marks a result,
   not a reference. Its stacked label sits to the right of the line.

### Value-label spacing

When two or more value labels (e.g. `"Precision  0.115"`,
`"F1  0.194"`) share a column in a slope or dotplot, their
`y`-positions can be close enough that `va='center'` labels collide
vertically. Overlap is read-blocking even when each individual label
is legible.

Rule: for any pair of labels in the same column whose data
y-values differ by less than **5%** of the plot's y-axis range,
stagger them symmetrically around their true position with a
**±0.055 data-unit offset** (or an equivalent fraction of the y-range
for non-0-to-1 plots). Staggering symmetrically keeps the labels
close enough to their markers to read as associated while opening
enough white space that the text strings don't pile up:

```python
# Three labels at y = 0.844, 0.922, 0.970 — each pair within 5% range
label_y_offsets = [0.055, 0.0, -0.055]
for (name, y), dy in zip(series, label_y_offsets):
    ax.text(x_label, y + dy, f"{name}  {y:.3f}",
            ha="left", va="center", fontsize=7)
```

The same stagger must be applied to every column whose labels
satisfy the <5% rule — not just the tight column. A mixed-stagger
(one column offset, another not) reads as layout noise. Verify no
overlap by eye after saving, and apply a larger stagger
(`±0.07`–`±0.10`) if three labels pile tighter than 3% of the
y-range.