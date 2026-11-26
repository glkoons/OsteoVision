# [DEV ONLY] Synthetic CI fixture: not real data

Everything under `tree/` is SYNTHETIC, drawn from a seeded random generator
by `make_fixture.py`. Donors `DONOR_01` to `DONOR_04`, slides `SLIDE_001` to
`SLIDE_012`, their sexes and ages, the GPU names and the classifier
parameters are placeholders that describe no real donor or slide.

The tree is a miniature pipeline output root in the default layout of
`paper/figures/panel_data.py`, used only by `paper/figures/test_panel_data.py`.
It must never be used for a paper figure or any figure shown as a result.
The two cross-validation folders were written by the pipeline's own
`paper/analyses/step6_loo_cv.py`.

Regenerate from the repository root: `python paper/figures/fixtures/make_fixture.py`.
