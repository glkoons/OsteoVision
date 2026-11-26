# Publication figures

Every figure of the OsteoVision paper is made by the code in this folder
from the pipeline's own outputs. The same code makes the same figures from
your own pipeline run.

| File | What it does |
| --- | --- |
| `make_figures.py` | One command for every figure (runs the scripts below). |
| `panel_data.py` | Pipeline outputs plus a donor table to one CSV per data panel and `VALUES.json`. |
| `plot_panels.py` | Draws each data panel of Figures 2 to 5, S2 and S3. |
| `compose_figures.py` | Assembles Figures 2, 3, 4, 5, S2 and S3 from those panels (S2 and S3 are single panels). |
| `fig1_pipeline_overview.py` | Figure 1 (pipeline overview, one slide). |
| `figS4_field.py` | Supplementary Figure S4 (one field of one slide). |
| `figC1_annotation_protocol.py`, `figC1_sources/` | Figure C.1 of the Supplementary Information (annotation protocol reference images) from its four micrographs. |
| `figS5_hematoxylin_histogram.py` | Supplementary Figure S5 (mean hematoxylin of the osteocyte predictions on one slide, by zone, with the 5th-percentile cut-off). |
| `graphical_abstract.py` | The graphical abstract. |
| `histology_config.example.yaml` | Inputs and fields of the three histology figures, for `make_figures.py`. |
| `panel_layouts.yaml`, `figure_specs.md` | Layout of the data panels; colors, markers and sizes of every figure. |
| `panel_schema.md` | Column layout of every panel CSV. |
| `check_panels.py`, `CHECKING.md` | Checks exported panel PDFs (from the Python scripts or other software) against the panel CSVs: vector content, fonts, text size, exact colors, identifiers, and every drawn number. |
| `PROVENANCE_public.md` | Per figure: inputs, command, key numbers, checksums. |
| `fixtures/` | A synthetic pipeline output, for the tests only. Never a paper figure. |

## Regenerate every figure

### From your own pipeline run

Run the six pipeline steps, then:

```bash
python paper/figures/make_figures.py \
    --pipeline-root <output> \
    --donor-csv <donor_metadata.csv> \
    --out-dir <figures_out>
```

`<output>` is the root of the run. `make_figures.py` expects the files
that `panel_data.py` lists in its docstring (for example
`step4/evaluation/hovernet_eval_FILTERED_QC1pass.csv` and
`step6/loo_cv_9feature/`). If a file of your run sits elsewhere, name it
with its own flag, such as `--eval-csv FILE` or `--loo-main-dir DIR`. Any
option of `panel_data.py` can be given to `make_figures.py` (see
`python paper/figures/panel_data.py --help`).

The two cross-validation folders come from `paper/analyses/step6_loo_cv.py`: the
paper used the nine-feature model with 200 permutations, and the
four-feature reference model with no permutations.

The donor table has one row per slide with `slide_id` and `donor_id`, plus
`sex`, `age` and `block_id` for Figures 4 and 5 (the layout of
`pipeline/step6_statistics/donor_metadata.csv`). To make your own, see
"Use your own donor table" below.

The run stops with a message if an input is missing. Nothing is filled in.
If your run has no timing table, or your donor table has no sex or age
column, add `--allow-skips`. The panels that need them are then listed as
skipped, and the rest are drawn.

Outputs, under `<figures_out>`:

| Folder | Contents |
| --- | --- |
| `panel_data/` | One CSV per panel and `VALUES.json` (every number the figure text prints). |
| `panels/` | Every panel as PDF and PNG. |
| `figures/` | Figures 2, 3, 4, 5, S2 and S3 as PDF, 1000 dpi PNG and TIFF, and a small preview. |
| `histology/` | Figure 1, S4 and the graphical abstract (with `--histology-config`). |

The script prints the command of each step before it runs it, so any
step can be repeated on its own.

### For this cohort, from the dataset deposit

The deposit holds the 310 slides, the expert annotations and the step 2
and step 3 outputs. Run steps 1, 4, 5 and 6 on it as the top-level
README describes ("Start without a GPU"). Then run `make_figures.py` as
above, with the exclusion list and the slide-count tag of the paper:

```bash
python paper/figures/make_figures.py \
    --pipeline-root <output> \
    --donor-csv <donor table> \
    --tag 310 \
    --out-dir <figures_out>
```

The deposit holds the paper's 310 slides. On the
authors' outputs, this run writes panel CSVs identical, byte for byte, to
the files the published figures were drawn from. (Those outputs use
internal slide names, so the authors' run adds `--slide-id-mapping-csv`
and `--slide-label-csv` to map them to public IDs. Outputs computed from
the deposit carry public IDs already.) The sha256 checksums are in
`PROVENANCE_public.md`.

The deposit has no donor table. Figures 3 to 5 and S3 need one,
because the cross-validation groups slides by donor and Figures 4 and 5
use donor sex and age. See the paper's Data availability statement. With
no donor table you can still make Figures 2 and S2.
Give a two-column table in which every slide is its own donor
(`slide_id,donor_id`, the same value twice), and ask for those panels
only:

```bash
python paper/figures/make_figures.py \
    --donor-csv slides_as_donors.csv \
    --eval-csv <output>/step4/evaluation/hovernet_eval_FILTERED_QC1pass.csv \
    --timing-csv <output>/step3/timing_original_hovernet.csv \
    --panels Fig2A,Fig2B,S2 --out-dir <figures_out>
```

### Use your own donor table

We do not share the donor table of our cohort. You can still run every
figure on your own data. Make your own donor table from the template
`donor_table.template.csv` in this folder. Its four rows are made-up
examples. Replace them with one row per slide of your own study.

The file can have any name and can sit in any folder. You tell the code
where it is with `--donor-csv`:

```bash
python paper/figures/make_figures.py \
    --pipeline-root <output> \
    --donor-csv C:/my_study/my_donor_table.csv \
    --out-dir <figures_out>
```

Use the same file for step 6 of the pipeline (the `--donor_csv` of
`pipeline/step6_statistics/compile_cell_counts.py`) and for the figures.
The figure code checks that the two agree, and stops if they do not.

The columns:

| Column | What to enter | Used for |
| --- | --- | --- |
| `slide_id` | The slide's name, spelled exactly as in the pipeline's output files. One row per slide. | Every figure |
| `donor_id` | A whole number for the donor (1, 2, 3 and so on). Slides from the same donor share a number. | Figures 3 and S3 (each cross-validation fold holds out one donor), Figures 4 and 5 |
| `sex` | `F` or `M`, as a capital letter. Repeat it on every slide of that donor. | Figures 4 and 5 |
| `age` | The donor's age in years, as a number (for example `58`). Repeat it on every slide of that donor. | Figure 5, and the rate-ratio label of Figure 4. Age effects are reported per 10 years. |
| `block_id` | A whole number for the tissue block the slide was cut from (1, 2 and so on). With more than one block, the statistics include it as a batch effect. | Step 6 statistics, the rate-ratio label of Figure 4 |
| `section_id` | A whole number for the section within that block. | Step 6 only (`compile_cell_counts.py`). The figure code does not read it. |

Some practical points:

- Write the column names in lower case, exactly as above. A column named
  `Sex` is not found, and the sex panels are then skipped.
- Keep sex and age in their own columns. Do not combine them into one
  code.
- Step 6 needs all six columns, and `donor_id`, `block_id` and
  `section_id` as whole numbers. The figure code itself needs only
  `slide_id` and `donor_id`. It ignores any extra column.
- If you edit the table in Excel, save it as "CSV (Comma delimited)".
  Then open it in a text editor and check that commas, not semicolons,
  separate the values. Some language settings of Excel use semicolons.
  The "CSV UTF-8" option adds a hidden mark at the start of the file that
  step 6 does not read.

Which figures need what:

- Figures 2 and S2 (cell detection, run time) need only `slide_id`.
  The donor table must still be given.
- Figures 3 and S3 (classifier) need `donor_id`.
- Figure 4 (cell density by sex) needs `sex`. Its rate-ratio label also
  needs `age`.
- Figure 5 (sex and age effects) needs `sex` and `age`.

If you have no sex or age data, add `--allow-skips`. Without it,
`make_figures.py` stops when a panel cannot be drawn. With it, the run
draws every panel your data allow and lists each skipped panel with the
reason (for example, "the donor table has no sex column"). An empty
`sex` cell on any slide skips Figures 4 and 5. An empty `age` cell skips
Figure 5 and the rate-ratio label of Figure 4. Nothing is filled in.

The figures never print your `donor_id`, and no panel shows a result per
donor: Figure 3B draws the mean and SD of the per-fold ROC curves, and
Figure 4 shows each donor's density as an unlabeled point rounded to a
whole number.

The run writes the same files the published figures came from, now
computed from your data. `panel_data/` holds one CSV per panel.
`panels/` and `figures/` hold the panels and figures, drawn the same way
as the published figures. `panel_schema.md` gives the columns of each CSV.
The labels a panel prints (AUCs, rate ratios, p values, medians) are in
`VALUES.json`.

### Histology figures

Figure 1, S4 and the graphical abstract read whole-slide images. They
need a configuration that names each slide's files and the fields to
show:

```bash
cp paper/figures/histology_config.example.yaml my_histology.yaml
# set the roots in my_histology.yaml to your folders, then:
python paper/figures/make_figures.py --histology-only \
    --histology-config my_histology.yaml --out-dir <figures_out>
```

The example holds the published slides, fields and flags. A root that is
still a placeholder, or a missing file, stops the run. The same
configuration can be added to a full run with `--histology-config`.

To show your own slides, choose the fields first with the shipped scans:
`paper/analyses/fig1_field_scan.py` (Figure 1), and
`paper/analyses/gabstract_field_scan.py`, `paper/analyses/gabstract_field_refine.py`
and `paper/analyses/gabstract_contact_sheet.py` (graphical abstract). The scans
make a shortlist. A person then picks the field by looking at it. The
per-nucleus prediction table each figure draws comes from
`paper/analyses/fig1_extract_real_predictions.py`.

## Supplementary Figure S1

The training and validation workflow, drawn with the numbers of a pipeline
run. Every data input is a required flag:

```bash
python paper/figures/figS1_training_workflow.py \
    --labeled labeled_nuclei_filtered.csv \
    --counts <output>/step6_statistics/cell_counts_compiled.csv \
    --detection <output>/step4_detection_eval/hovernet_eval_FILTERED_QC1pass.csv \
    --predicted <output>/step5_classification/predictions/predicted_cell_counts.csv \
    --loo-dir loo_cv_9feature \
    --output FigureS1.png [--values-json FigureS1_values.json]
```

`--labeled` is the Step 5 labeled nucleus table with the intensity
features, and `--loo-dir` the nine-feature cross-validation folder (see
`paper/analyses/step6_loo_cv.py`). The Step 4 and Step 5 configs and the classifier
default to the shipped files. The script prints every number it draws and
where it read it, and checks that the inputs agree (same nuclei, slides,
and donors).

## Figure C.1 (Supplementary Information)

The annotation protocol's reference images, from the four micrographs in
`figC1_sources/`:

```bash
python paper/figures/figC1_annotation_protocol.py --output FigureC1.png
```

## Supplementary Figure S5

S5 is drawn from the Step 5 per-nucleus table, `predicted_nuclei.csv`, for
BONE_0163:

```bash
python paper/figures/figS5_hematoxylin_histogram.py \
    --features-csv <output>/step5_classification/predictions/predicted_nuclei.csv \
    --slide BONE_0163 --output FigureS5.png --panel-data FigureS5_panel_data.csv
```

The plotted values are also written by `panel_data.py` (panel `S5`, flag
`--s5-features-csv`) as `FigS5_OsteocyteHematoxylin_<tag>.csv`, and
`figS5_hematoxylin_histogram.py --panel-csv` draws the figure from that file.
The published figure has 8,807 osteocyte predictions (3,202 in the deep-bone zone,
5,605 in the surface zone) and a 5th-percentile cut-off of −0.3455; 441
predictions fall below it, the ones the hematoxylin filter removes.

## Tests

```bash
python -m pytest paper/figures/test_panel_data.py paper/figures/test_plot_panels.py \
    paper/figures/test_histology_figures.py paper/figures/test_make_figures.py \
    paper/figures/test_figS5.py
```

Without data, the tests run on the synthetic fixture in `fixtures/` and on
a synthetic slide. This is what CI runs. The tests that compare with the
published figures need the authors' canonical inputs, named by
environment variables (see each test file's docstring), and skip
otherwise.

## Rules every figure follows

- Colors, marker shapes and sizes: [`figure_specs.md`](figure_specs.md).
- Slides are labeled with public IDs (`BONE_0001` to `BONE_0310`) and
  donors with public numbers (1 to 15). `panel_data.py` stops if an output
  would carry another identifier.
- Figures are rendered from real pipeline outputs only. The synthetic
  fixture exists for the tests.

The development repository keeps some superseded figure scripts in this
folder. They make no published figure and are not part of the public
release.
