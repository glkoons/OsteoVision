# Checking the figure panels against the data

`check_panels.py` reads each exported panel PDF and compares what is drawn
with the panel's data file. It answers one question: does the published
panel show the numbers in its CSV file, and nothing else?

The checker does not use the drawing code. It reads the finished PDF, the
same file a journal or a reader receives. A mistake made anywhere between
the data and the PDF is therefore caught, whether the panel was drawn by
`plot_panels.py` or redrawn by hand in other software.

## What you need

- Python 3 with the packages `pymupdf` and `pyyaml`.
- A folder of panel PDFs. The file names are the panel names in
  `panel_layouts.yaml`, for example `Fig2A_DetectionPRF.pdf`.
  `plot_panels.py` and `make_figures.py` write these names. A folder of
  panel PDFs from other software works too, if the files carry the same names.
- The folder of per-panel CSV files that the panels were drawn from, for
  example `Fig2A_DetectionPRF_310.csv`. A number after the name (here
  `_310`, the slide count) is allowed. `panel_data.py` writes this folder.
  It also writes `VALUES.json`, which the checker reads when it is there.

## How to run it

From the top folder of the repository:

```bash
python paper/figures/check_panels.py <panel_pdf_dir> --csv-dir <panel_data_dir> --out <report.md>
```

After `make_figures.py`, the two folders are `<figures_out>/panels` and
`<figures_out>/panel_data`:

```bash
python paper/figures/check_panels.py figures_out/panels --csv-dir figures_out/panel_data --out panel_check.md
```

The script prints one line per panel and writes the full report to the
`--out` file. It ends with exit status 0 when no check fails and 1 when
any check fails.

Optional settings:

| Option | Meaning |
| --- | --- |
| `--values FILE` | Use this `VALUES.json`. The default is the one in the data folder. |
| `--layout FILE` | Use another `panel_layouts.yaml`. |
| `--allow-fill "#RRGGBB"` | Accept one more fill color. Can be given more than once. |
| `--tolerance N` | Accept fill colors that differ by up to N (of 255) per color channel. The default is 0, an exact match. |
| `--min-pt`, `--modal-pt` | Change the text size rules (see check b). |

## What each check does, and why

Each panel gets a table of checks. They fall into five groups.

### a. The file is a clean vector drawing

- **One page.** A panel is one drawing.
- **No raster images.** A pasted bitmap cannot be checked and blurs when
  printed. Every line, bar and marker must be drawn as a shape.
- **Every font embedded.** Otherwise the printer may substitute a font and
  change the text.
- **Text and shapes present.** If the text was turned into outlines, the
  checker cannot read the labels, so the check fails.

### b. Text size

- **Smallest text.** No text may be smaller than the floor the figures
  are designed for (`MIN_TEXT_PT` in `_marker_system.py`, 9 pt).
- **Most common size.** Most text should be the set size
  (`style.font_pt` in `panel_layouts.yaml`, 9 pt). A panel that was scaled
  after drawing shows up here.

### c. Colors

- **Fill colors.** Every filled shape must use a color from the allow
  list, exactly. The allow list is built from the repository:
  - navy for osteoblasts and yellow for osteocytes (`_common.py`). These
    two colors mean cell type and nothing else;
  - the `style` colors of `panel_layouts.yaml` named `neutral_fill`,
    `bar_fill`, `bar_edge` and `neutral_line` (dark gray, green, and a
    darker gray);
  - white and black.

  The match is exact because a color that is close but not equal shows
  that the color was picked by eye or changed on export. The report gives
  the nearest allowed color and how far off the found color is.
- **Stroke colors.** Line colors are listed for information only. They
  are not judged.

### d. Identifiers

The data set uses public slide labels (`BONE_0001` to `BONE_0310`), which
are randomized, and donor labels that are plain numbers. Internal slide
names, which carry a donor's sex and age, must never appear.

- **Internal slide names.** The text and the file's hidden metadata are
  searched for the internal naming pattern. Any match fails.
- **Sex and age tokens near "Donor".** A token such as a sex letter
  followed by two digits, close to the word "Donor", fails.
- **BONE_ labels.** A slide label may appear only if the panel's own data
  file contains it. Any other `BONE_` string fails.

Matches are counted, never printed. The report says how many were found,
so the file can be fixed, without copying the identifier into the report.

### e. Drawn numbers against the data

- **Data file consistency.** When two files hold the same numbers, they
  must agree. For example, the permutation counts must equal the raw
  permuted values sorted into the same bins. Numbers that the checker
  recomputes from a CSV (an area under a curve, a mean) are compared with
  `VALUES.json` when it is present.
- **Labels.** Every expected label must be in the text: category and
  series names from the CSV headers, axis titles from
  `panel_layouts.yaml`, and annotations such as `Pooled AUC = 0.96`. The
  number in each annotation is recomputed from the CSV and rounded as
  printed. The Figure 4 rate ratios cannot come from a file of donor
  points, so they are read from `VALUES.json`. Without that file, those
  labels are reported as NOT CHECKED.
- **Order.** Labels must appear in the order of the data file, for
  example the rows of the coefficient panel from top to bottom.
- **Value labels.** Two panels print data values beside the bars. The
  permutation panel prints the count above each bar. The coefficient
  panel prints each coefficient at its bar end, to two decimals, with a
  true minus sign (U+2212). Each printed value must sit at its own bar and
  equal the CSV value.
- **No other numbers.** Every number in the text must be an axis tick,
  part of an expected label, or a value label checked above. A stray or
  outdated number fails.
- **Geometry.** The checker reads the axis tick labels to learn where
  each value sits on the page. It then measures every bar, data point,
  median line and confidence interval and converts it back to a data
  value. Each must equal the CSV value within a small tolerance: under
  one percent of the axis range when the tick marks are found, and three
  times that when only the tick labels are found. It also checks the fill
  of each bar against its role (the bar color for plain bars, the
  cell-type color for coefficient bars) and the color and fill of each
  cell-type marker (filled or open).

## Reading the report

The report starts with a summary table, then one table per panel with
the columns Check, Expected, Found and Result.

| Result | Meaning |
| --- | --- |
| PASS | The panel matches the rule or the data. |
| FAIL | The panel does not match. The Found column says what differs. A FAIL is a reason to look at the panel; it can also be a limit of the checker (see below). |
| NOT CHECKED | The check could not be done, for example because an axis has no numeric tick labels or a needed value is missing. It is neither a pass nor a fail. |
| INFO | Listed for information. Not judged. |

## What the checker does not do

- It does not check the shape of curves (ROC curves). It checks their
  labels and the area under each curve as printed.
- It does not check the histology figures (Figure 1, Supplementary S4 and
  the graphical abstract) or the composite figures. Check the panels
  before they are composed.
- Geometry is read through the numeric tick labels. If an axis has fewer
  than two numeric tick labels, the geometry of that axis is NOT CHECKED.
- A marker is found as a small, nearly square shape. A very large or very
  small marker may be missed, and the count check then fails.

## Tests

`test_check_panels.py` draws a few small synthetic panels with generic
labels, checks that they pass, and then checks that altered data, an
altered color rule and an added stray number or identifier are each
caught. To run the checker tests on real panels as well, name the folders
in the environment:

```bash
OSTEOVISION_PANEL_DATA=<panel_data_dir> OSTEOVISION_PANEL_PDFS=<panel_pdf_dir> \
    python -m pytest paper/figures/test_check_panels.py
```

`OSTEOVISION_RETURNED_PDFS=<folder>` adds a run on a folder of panel
PDFs from other software with the same file names.
