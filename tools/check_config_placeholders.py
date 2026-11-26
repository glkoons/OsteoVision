"""Fail-on-CI guard: no real config file should carry a placeholder.

This checks every ``pipeline/step*/config.yaml`` (the *real* configs a
user edits in place) for placeholder tokens like ``/path/to/...``,
``TODO``, ``CHANGEME``, ``<UNSET>``. The corresponding
``config_template.yaml`` files are allowed to carry these — they're the
source of the placeholders — and so are the ``config_production*.yaml``
examples of a full cohort run.

Runs in ~100 ms. Exit code 0 on clean, 1 on any finding.

Wired up as a pre-commit hook and as a CI step; also runnable manually:

    python tools/check_config_placeholders.py

Designed for CI: no third-party imports. ``PyYAML`` is not required
because we do a line-level grep rather than parsing the YAML.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path


TOKENS = [
    r"/path/to/",
    r"\bTODO\b",
    r"\bFIXME\b",
    r"\bCHANGEME\b",
    r"<UNSET>",
    r"<YOUR_",
    r"\$\{?USERNAME\}?",
]
PATTERN = re.compile("|".join(TOKENS), re.IGNORECASE)


def check(root: Path) -> list[tuple[Path, int, str]]:
    findings: list[tuple[Path, int, str]] = []
    # Real configs live alongside the templates. Match config.yaml,
    # config_step2.yaml, etc. — any yaml that is NOT named
    # *_template.yaml and lives under pipeline/step*.
    for path in sorted(root.glob("pipeline/step*/*.yaml")):
        if path.name.endswith("_template.yaml"):
            continue
        if path.name == "config_template.yaml":
            continue
        # config_production*.yaml are worked examples of a full cohort run
        # whose generalized paths (/path/to/your/data/...) are meant to be
        # replaced, like the templates.
        if path.name.startswith("config_production"):
            continue
        for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            # Ignore comments that talk about placeholders as a concept.
            stripped = line.strip()
            if stripped.startswith("#"):
                continue
            if PATTERN.search(line):
                findings.append((path, i, line.rstrip()))
    return findings


def main(argv=None) -> int:
    root = Path(__file__).resolve().parent.parent
    findings = check(root)
    if not findings:
        print("config placeholder check: clean.")
        return 0
    print("config placeholder check: FAIL")
    for path, lineno, line in findings:
        rel = path.relative_to(root)
        print(f"  {rel}:{lineno}: {line}")
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
