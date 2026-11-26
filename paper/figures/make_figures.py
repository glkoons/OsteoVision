"""Regenerate every OsteoVision figure from a pipeline run, in one command.

What it runs
------------
1. ``panel_data.py``: the pipeline outputs plus your donor table become one
   CSV per data panel and ``VALUES.json`` (folder ``<out-dir>/panel_data/``).
   These are the files the panels are drawn from.
2. ``plot_panels.py``: every data panel of Figures 2 to 5 and Supplementary
   Figures S2 and S3, as PDF and PNG (``<out-dir>/panels/``).
3. ``compose_figures.py``: the multi-panel Figures 2, 3, 4, 5 and S4, as
   PDF, PNG, TIFF and a small preview (``<out-dir>/figures/``).
4. With ``--histology-config``: Figure 1, Supplementary Figure S4 and the
   graphical abstract, from the whole-slide images and pipeline files the
   configuration names (``<out-dir>/histology/``). See
   ``histology_config.example.yaml`` beside this file.

Every step prints the equivalent stand-alone command before it runs, so a
run can be repeated one step at a time. Nothing is ever filled in: a
missing input stops the run with a message naming it, and a panel that
cannot be drawn is an error unless ``--allow-skips`` is given. There is no
mock or synthetic fallback.

Usage
-----
    python paper/figures/make_figures.py \\
        --pipeline-root /path/to/output \\
        --donor-csv /path/to/donor_metadata.csv \\
        --out-dir /path/to/figures_out \\
        [--histology-config my_histology.yaml] \\
        [any panel_data.py option, e.g. --eval-csv FILE --tag 310]

Options this script does not know are passed to ``panel_data.py`` (see
``python paper/figures/panel_data.py --help``): per-input overrides such as
``--eval-csv``, ``--counts-csv``, ``--loo-main-dir``, ``--timing-csv``,
the slide exclusion list (``--excluded-slides``), label maps and the design
parameters. They are checked before anything runs.

Exit code 0 when every requested output was written; 1 otherwise.
"""
from __future__ import annotations

import argparse
import importlib
import json
import logging
import os
import re
import shlex
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

# The three histology figures: the config section name, the script, the
# default output file name, and the script flags that name input files.
HISTOLOGY = {
    "figure1": ("fig1_pipeline_overview.py", "fig1_pipeline_overview.png",
                ("wsi", "xml", "bone_mask", "hovernet_json", "predictions")),
    "figS4": ("figS4_field.py", "figS4_field.png",
              ("wsi", "xml", "predictions")),
    "graphical_abstract": ("graphical_abstract.py", "graphical_abstract.png",
                           ("wsi", "image", "predictions", "counts_csv", "values_json")),
}
# Keys of a figure section that are not script flags.
SECTION_KEYS = {"output", "extra_args"}
PLACEHOLDER = re.compile(r"<([A-Za-z0-9_]+)>")


class FigureError(RuntimeError):
    """A missing input, an unresolved placeholder or a step that failed."""


def _load(filename: str):
    """Import a sibling script by its module name (this folder is on sys.path)."""
    path = HERE / filename
    if not path.is_file():
        raise FigureError(f"script not found: {path}")
    mod = importlib.import_module(path.stem)
    if Path(mod.__file__).resolve() != path.resolve():
        raise FigureError(f"{path.stem} was imported from {mod.__file__}, not from {path}")
    return mod


def _cmd(script: str, argv) -> str:
    return "python " + shlex.join([f"paper/figures/{script}", *[str(a) for a in argv]])


def _say(echo: bool, text: str) -> None:
    if echo:
        print(text, flush=True)


# ---------------------------------------------------------------------------
# Data panels: panel_data -> plot_panels -> compose_figures
# ---------------------------------------------------------------------------

def _check_panel_inputs(pdm, pd_argv) -> list:
    """Parse the panel_data arguments; return every input file that is missing."""
    try:
        ns = pdm.build_parser().parse_args(pd_argv)
    except SystemExit as e:
        raise FigureError("the panel_data.py options are not valid (message above)") from e
    if ns.pipeline_root and not Path(ns.pipeline_root).is_dir():
        raise FigureError(f"--pipeline-root is not a folder: {ns.pipeline_root}")
    if not Path(ns.donor_csv).is_file():
        raise FigureError(f"--donor-csv not found: {ns.donor_csv}")
    for flag in ("excluded_slides", "slide_id_mapping_csv", "slide_label_csv",
                 "donor_label_csv", "classifier_params", "classifier_coefficients_csv"):
        v = getattr(ns, flag, None)
        if v and not Path(v).is_file():
            raise FigureError(f"--{flag.replace('_', '-')} not found: {v}")
    try:
        inp = pdm.Inputs(ns)
    except pdm.InputError as e:
        raise FigureError(str(e)) from e
    wanted = {"step 4 evaluation (--eval-csv)": inp.eval_csv,
              "step 6 compiled counts (--counts-csv)": inp.counts_csv,
              "step 5 predicted counts (--predicted-counts)": inp.predicted_counts,
              "step 3 timing table (--timing-csv)": inp.timing_csv,
              "classifier parameters (--classifier-params)": inp.classifier_params}
    for (run, key), path in inp.loo.items():
        if run == "ref" and key in ("permutation", "summary"):
            continue
        wanted[f"{run} model LOO-CV {key} (--loo-{run}-dir)"] = path
    missing = [f"{what}: {p if p else 'no path (give --pipeline-root or the flag)'}"
               for what, p in wanted.items() if p is None or not Path(p).is_file()]
    return missing


def _plot_subset(pdm, pp, cf, argv):
    """Panels and composites to draw when ``--panels`` asks for a subset.

    Returns ``(None, None)`` for everything; otherwise the plot_panels ids of
    the requested panels and the composites whose every panel was requested.
    """
    ns = pdm.build_parser().parse_args(argv)
    asked = [p.strip() for p in ns.panels.split(",") if p.strip()]
    if sorted(asked) == sorted(pdm.PANELS):
        return None, None
    ids = [p if p.startswith("Fig") else "Fig" + p for p in asked]
    unknown = [p for p in ids if p not in pp.PANEL_IDS]
    if unknown:
        raise FigureError(f"no drawing for panel(s) {unknown}")
    layout = pp.load_layout()
    figures = [name for name in cf.COMPOSITE_IDS
               if all(p in ids for row in layout["composites"][name]["rows"] for p in row)]
    return ids, figures


def run_data_figures(pd_argv, out_dir: Path, allow_skips: bool, echo: bool = True) -> dict:
    """Run the three data-figure steps; return a summary of what was written."""
    pdm = _load("panel_data.py")
    data_dir, panel_dir, fig_dir = out_dir / "panel_data", out_dir / "panels", out_dir / "figures"
    argv = ["--out-dir", str(data_dir), *pd_argv]
    if not allow_skips and "--strict" not in argv:
        argv.append("--strict")
    missing = _check_panel_inputs(pdm, argv)
    pp = _load("plot_panels.py")
    cf = _load("compose_figures.py")
    panels, figures = _plot_subset(pdm, pp, cf, argv)
    # With --panels, panel_data.py itself names any input a requested panel
    # lacks (in --strict mode that stops the run); without it, every input
    # of the full figure set must exist.
    if missing and panels is None:
        msg = "missing input file(s):\n  " + "\n  ".join(missing)
        if not allow_skips:
            raise FigureError(msg + "\n(give the files, or --allow-skips to draw only the "
                              "panels whose inputs exist)")
        _say(echo, "WARNING: " + msg + "\nThe panels that need them are skipped (--allow-skips).")

    _say(echo, "\n[1/3] panel data\n  " + _cmd("panel_data.py", argv))
    rc = pdm.main(argv)
    # panel_data.py turns on INFO logging; keep the PDF font subsetter quiet.
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    values_path = data_dir / "VALUES.json"
    if rc != 0 or not values_path.is_file():
        why = ""
        if values_path.is_file():
            skipped = json.loads(values_path.read_text(encoding="utf-8")).get("skipped", {})
            why = "".join(f"\n  {k}: {v}" for k, v in skipped.items())
        raise FigureError(f"panel_data.py failed (exit {rc}); see its messages above{why}")
    values = json.loads(values_path.read_text(encoding="utf-8"))
    skipped = dict(values.get("skipped", {}))
    for name, why in skipped.items():
        _say(echo, f"  SKIPPED {name}: {why}")

    common = ["--data", data_dir, "--values", values_path]
    extra_p = ["--panels", ",".join(panels)] if panels else []
    _say(echo, "\n[2/3] panels\n  " + _cmd("plot_panels.py", [*common, "--out", panel_dir, *extra_p]))
    panel_report = pp.render_all(data_dir, values_path, panel_dir, panels=panels)
    for name, msg in panel_report:
        _say(echo, f"  {name:9s} {msg}")
    if figures == []:
        comp_report = []
        _say(echo, "\n[3/3] composites: none has all of its panels in --panels")
    else:
        extra_f = ["--figures", ",".join(figures)] if figures else []
        _say(echo, "\n[3/3] composites\n  " + _cmd("compose_figures.py", [*common, "--out", fig_dir, *extra_f]))
        comp_report = cf.compose_all(data_dir, values_path, fig_dir, figures=figures)
        for name, msg in comp_report:
            _say(echo, f"  {name:9s} {msg}")
    not_drawn = [f"{k}: {m}" for k, m in [*panel_report, *comp_report] if m.startswith("skipped")]
    if not_drawn:
        _say(echo, "\nNOT DRAWN:\n  " + "\n  ".join(not_drawn))
    if not_drawn and not allow_skips:
        raise FigureError("panels or figures were not drawn:\n  " + "\n  ".join(not_drawn))
    return {"panel_data": data_dir, "panels": panel_dir, "figures": fig_dir,
            "skipped_panels": skipped, "not_drawn": not_drawn,
            "panel_report": panel_report, "composite_report": comp_report}


# ---------------------------------------------------------------------------
# Histology figures from a configuration
# ---------------------------------------------------------------------------

def _resolve(value, roots: dict, where: str):
    """Replace ``<name>`` with ``roots[name]``; refuse an unset placeholder."""
    if isinstance(value, list):
        return [_resolve(v, roots, where) for v in value]
    if not isinstance(value, str):
        return value

    def sub(m):
        name = m.group(1)
        root = roots.get(name)
        if root is None or PLACEHOLDER.fullmatch(str(root)):
            raise FigureError(f"{where}: the placeholder <{name}> is not set; give "
                              f"'roots: {{{name}: /your/path}}' in the config or "
                              f"--root {name}=/your/path")
        return str(root)

    return PLACEHOLDER.sub(sub, value)


def histology_argv(section: str, cfg: dict, roots: dict, base: Path, out_dir: Path,
                   check: bool = True):
    """Build the script argv for one histology figure; with ``check``, test its inputs exist."""
    if section not in HISTOLOGY:
        raise FigureError(f"unknown histology figure '{section}'; use {sorted(HISTOLOGY)}")
    script, default_png, input_flags = HISTOLOGY[section]
    argv = []
    for key, value in cfg.items():
        if key in SECTION_KEYS:
            continue
        value = _resolve(value, roots, f"{section}.{key}")
        flag = "--" + key.replace("_", "-")
        if value is True:
            argv.append(flag)
        elif value is False or value is None:
            continue
        elif isinstance(value, list):
            argv += [flag, *[str(v) for v in value]]
        else:
            if key in input_flags and not Path(str(value)).is_absolute():
                value = str((base / str(value)).resolve())
            argv += [flag, str(value)]
    argv += [str(a) for a in _resolve(list(cfg.get("extra_args", [])), roots, f"{section}.extra_args")]
    for flag, value in zip(argv, argv[1:]):
        name = flag[2:].replace("-", "_") if flag.startswith("--") else None
        if check and name in input_flags and not Path(value).exists():
            raise FigureError(f"{section}: missing input for {flag}: {value}")
    output = out_dir / cfg.get("output", default_png)
    return script, argv + ["--output", str(output)], output


def run_histology(config: dict, out_dir: Path, base: Path, roots_override=None,
                  only=None, echo: bool = True) -> dict:
    """Render the histology figures named in ``config``; return their output paths."""
    roots = dict(config.get("roots") or {})
    roots.update(roots_override or {})
    sections = [s for s in config if s != "roots" and (only is None or s in only)]
    if not sections:
        raise FigureError("the histology configuration names no figure")
    hist_dir = out_dir / "histology"
    hist_dir.mkdir(parents=True, exist_ok=True)
    plans = [(s, *histology_argv(s, config[s] or {}, roots, base, hist_dir)) for s in sections]
    written = {}
    for i, (section, script, argv, output) in enumerate(plans, 1):
        _say(echo, f"\n[histology {i}/{len(plans)}] {section}\n  " + _cmd(script, argv))
        mod = _load(script)
        rc = mod.main(argv)
        if rc not in (0, None) or not output.is_file():
            raise FigureError(f"{script} did not write {output} (exit {rc})")
        written[section] = output
    return written


def load_config(path: Path) -> dict:
    import yaml
    if not path.is_file():
        raise FigureError(f"--histology-config not found: {path}")
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(cfg, dict):
        raise FigureError(f"{path}: expected a mapping of figure sections")
    return cfg


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 epilog="Options not listed here are passed to panel_data.py.")
    ap.add_argument("--out-dir", required=True, help="output folder (panel_data/, panels/, figures/, histology/)")
    ap.add_argument("--pipeline-root", help="root of a pipeline run in the default layout of panel_data.py")
    ap.add_argument("--donor-csv", help="donor table: slide_id, donor_id (and sex, age, block_id)")
    ap.add_argument("--histology-config", type=Path,
                    help="YAML naming the inputs and fields of Figure 1, S4 and the graphical abstract")
    ap.add_argument("--root", action="append", default=[], metavar="NAME=PATH",
                    help="set a <NAME> placeholder of the histology config (repeatable)")
    ap.add_argument("--histology-only", action="store_true",
                    help="render only the histology figures (no --pipeline-root or --donor-csv needed)")
    ap.add_argument("--only", default=None,
                    help="comma-separated histology sections to render, e.g. figure1,graphical_abstract")
    ap.add_argument("--allow-skips", action="store_true",
                    help="draw what the inputs allow; list skipped panels instead of failing")
    return ap


def main(argv=None) -> int:
    ap = build_parser()
    ns, passthrough = ap.parse_known_args(argv)
    out_dir = Path(ns.out_dir)
    try:
        roots = {}
        for item in ns.root:
            name, sep, path = item.partition("=")
            if not sep or not name:
                raise FigureError(f"--root expects NAME=PATH, got {item!r}")
            roots[name] = path
        config = load_config(ns.histology_config) if ns.histology_config else None
        if ns.histology_only and config is None:
            raise FigureError("--histology-only needs --histology-config")
        summary = {}
        if not ns.histology_only:
            if not ns.donor_csv:
                raise FigureError("--donor-csv is required (or --histology-only)")
            if not ns.pipeline_root and not passthrough:
                raise FigureError("give --pipeline-root, or each input with its own panel_data.py flag")
            pd_argv = ["--donor-csv", ns.donor_csv, *passthrough]
            if ns.pipeline_root:
                pd_argv = ["--pipeline-root", ns.pipeline_root, *pd_argv]
            summary = run_data_figures(pd_argv, out_dir, ns.allow_skips)
        elif passthrough:
            raise FigureError(f"unknown option(s) with --histology-only: {passthrough}")
        if config is not None:
            only = set(ns.only.split(",")) if ns.only else None
            summary["histology"] = run_histology(config, out_dir, ns.histology_config.resolve().parent,
                                                 roots, only)
    except FigureError as e:
        print(f"\nERROR: {e}", file=sys.stderr)
        return 1
    print("\nDone. Written:")
    for key in ("panel_data", "panels", "figures"):
        if key in summary:
            n = len([p for p in Path(summary[key]).iterdir() if p.is_file()])
            print(f"  {key:10s} {summary[key]}  ({n} files)")
    for section, path in summary.get("histology", {}).items():
        print(f"  {section:10s} {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
