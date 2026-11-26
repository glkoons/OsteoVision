"""Exclude listed slides reproducibly in steps 4 to 6, and record provenance.

Why this module exists
----------------------
An analysis may need to leave listed slides out. Every step that finds its
slides by listing a folder or reading a per-slide table must then leave them
out in the same way, and every output must say which list was applied.

The exclusion list
------------------
``pipeline/excluded_slides.csv`` (columns ``slide_id``, ``reason``,
``decision_ref``, ``date_added``) holds PUBLIC slide IDs only
(``BONE_0001`` to ``BONE_0310``, the names of the published dataset). The
shipped list is empty. Add rows to leave slides out of your own analysis. Internal
research names never appear in a shipped file. A team that works on files
named with internal names gives a mapping CSV (columns ``old_name`` for the
internal name and ``new_name`` for the public ID) through the config key
``slide_id_mapping_csv``; each public ID in the list is then also matched under
its internal name. Readers of the published dataset leave the mapping empty.

Config keys (every step 4 to 6 config)::

    excluded_slides: excluded_slides.csv   # null: exclude nothing
    slide_id_mapping_csv: null             # internal-name mapping, if needed

A relative path is looked up first from the current working directory, then
from the ``pipeline/`` folder that holds this module, so the default
``excluded_slides.csv`` finds the shipped list.

Fail loudly
-----------
A list that silently matches nothing is the failure this module guards
against (for example a public-ID list applied to internally named files
without the mapping). Two checks run at every enumeration point:

* Namespace: every slide ID seen must be a public ID or an internal name of
  the mapping. Otherwise the run stops and says which key to set. This check
  also runs when the list is empty, so with a mapping set, a table that holds
  a slide absent from the mapping stops the run.
* Coverage: where a step lists its raw inputs (annotation XMLs, HoVer-Net
  JSONs), every excluded slide must be found (``require="all"``). Where a step
  reads a table that an earlier step may already have filtered, either all or
  none of the excluded slides may be present (``require="all_or_none"``);
  a partial match stops the run.

Provenance
----------
:func:`write_provenance` writes ``<output>.provenance.json`` next to an
output, with the SLURM job ID, the git commit, the config SHA-256, the
SHA-256 and row count of the exclusion list (and of the mapping), the number
of slides in and out, and the public IDs excluded. No internal name is ever
written.
"""
from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

log = logging.getLogger(__name__)

PIPELINE_DIR = Path(__file__).resolve().parent
DEFAULT_EXCLUSION_CSV = PIPELINE_DIR / "excluded_slides.csv"
PUBLIC_ID = re.compile(r"^BONE_\d{4}$")
LIST_COLUMNS = ("slide_id", "reason", "decision_ref", "date_added")
REQUIRE_MODES = ("all", "all_or_none")


class SlideExclusionError(ValueError):
    """Raised when the exclusion list cannot be applied safely."""


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def file_sha256(path: Path | str) -> str:
    """Return the hex SHA-256 of a file, read in 1 MiB chunks.

    Args:
        path: file to hash.

    Returns:
        str: 64-character hex digest.
    """
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_path(value: Any, base: Path = PIPELINE_DIR) -> Optional[Path]:
    """Turn a config value into a path, or None when the key is empty.

    Args:
        value: the config value (str, Path, None, or an empty string).
        base: folder tried for a relative path that does not exist relative
            to the current working directory (default: ``pipeline/``).

    Returns:
        Path or None.
    """
    if value is None:
        return None
    text = str(value).strip()
    if text == "" or text.lower() in ("null", "none"):
        return None
    path = Path(text).expanduser()
    if path.is_absolute() or path.exists():
        return path
    return base / path


def git_commit(start: Path = PIPELINE_DIR) -> str:
    """Return the commit the enclosing repository's HEAD points to.

    Reads ``.git`` directly (loose ref or ``packed-refs``, and the ``gitdir:``
    file of a worktree), because the analysis container may have no git
    binary. ``OSTEOVISION_GIT_COMMIT`` in the environment takes precedence.

    Args:
        start: folder from which to search upwards for ``.git``.

    Returns:
        str: the commit hash, or ``"unknown"``.
    """
    env = os.environ.get("OSTEOVISION_GIT_COMMIT")
    if env:
        return env.strip()
    for folder in [start, *start.parents]:
        git = folder / ".git"
        if not git.exists():
            continue
        try:
            if git.is_file():
                gitdir = git.read_text().strip()
                if not gitdir.startswith("gitdir:"):
                    return "unknown"
                git = (folder / gitdir[len("gitdir:"):].strip()).resolve()
            head = (git / "HEAD").read_text().strip()
            if not head.startswith("ref: "):
                return head
            ref = head[5:]
            common = git
            commondir = git / "commondir"
            if commondir.exists():
                common = (git / commondir.read_text().strip()).resolve()
            for root in (git, common):
                loose = root / ref
                if loose.exists():
                    return loose.read_text().strip()
            packed = common / "packed-refs"
            if packed.exists():
                for line in packed.read_text().splitlines():
                    if line.endswith(" " + ref):
                        return line.split()[0]
        except OSError:
            return "unknown"
        return "unknown"
    return "unknown"


# ---------------------------------------------------------------------------
# The exclusion object
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SlideExclusion:
    """An exclusion list resolved against an optional internal-name mapping.

    Attributes:
        public_ids: the public slide IDs of the list, in file order.
        lookup: every name an excluded slide may appear under (its public ID
            and, with a mapping, its internal name) -> its public ID.
        internal_names: all internal names of the mapping (for the namespace
            check); empty without a mapping.
        list_path, list_sha256, list_rows: the exclusion CSV and its hash.
        mapping_path, mapping_sha256: the mapping CSV, or None.
    """

    public_ids: Tuple[str, ...]
    lookup: Dict[str, str]
    internal_names: frozenset
    list_path: Path
    list_sha256: str
    list_rows: int
    mapping_path: Optional[Path] = None
    mapping_sha256: Optional[str] = None

    def describe(self) -> Dict[str, Any]:
        """Return the list's provenance fields (public IDs and hashes only).

        Returns:
            dict suitable for a provenance record.
        """
        return {
            "excluded_public_ids": list(self.public_ids),
            "excluded_slides_csv": {
                "path": str(self.list_path),
                "sha256": self.list_sha256,
                "rows": self.list_rows,
            },
            "slide_id_mapping_csv": None if self.mapping_path is None else {
                "path": str(self.mapping_path),
                "sha256": self.mapping_sha256,
            },
        }

    def _check_namespace(self, ids: Sequence[str], context: str) -> None:
        """Stop if any slide ID is neither a public ID nor a mapped internal name."""
        foreign = [s for s in ids if not PUBLIC_ID.match(s) and s not in self.internal_names]
        if foreign:
            hint = ("set slide_id_mapping_csv (--slide-id-mapping-csv) to the "
                    "internal-name mapping" if self.mapping_path is None else
                    "the mapping file does not list them")
            raise SlideExclusionError(
                f"{context}: {len(set(foreign))} of {len(set(ids))} slide IDs are "
                f"neither public IDs (BONE_nnnn) nor internal names of the mapping; "
                f"{hint}. To analyze a cohort other than OsteoVision, set "
                f"excluded_slides to null."
            )

    def split(self, ids: Iterable[str], context: str,
              require: str = "all") -> Tuple[List[str], List[str]]:
        """Split slide IDs into kept and excluded, checking namespace and coverage.

        Args:
            ids: slide IDs as enumerated by the caller (file stems or a table
                column); duplicates are allowed.
            context: short description of the enumeration point, for logs and
                error messages.
            require: ``"all"`` (every excluded slide must be present) or
                ``"all_or_none"`` (an upstream step may already have removed
                them all; a partial match stops the run).

        Returns:
            (kept, excluded_public_ids): the kept IDs in input order, and the
            public IDs of the excluded slides that were found.

        Raises:
            SlideExclusionError: on a namespace mismatch, a missing excluded
                slide under ``require="all"``, or a partial match.
        """
        if require not in REQUIRE_MODES:
            raise ValueError(f"require must be one of {REQUIRE_MODES}")
        ids = [str(s).strip() for s in ids]
        self._check_namespace(ids, context)
        found = sorted({self.lookup[s] for s in ids if s in self.lookup})
        n_list = len(self.public_ids)
        if len(found) != n_list:
            if require == "all" or found:
                raise SlideExclusionError(
                    f"{context}: {len(found)} of the {n_list} excluded slides were "
                    f"found among {len(set(ids))} slides (missing: "
                    f"{sorted(set(self.public_ids) - set(found))}). The list must "
                    f"match the input; nothing was filtered. If the files use "
                    f"internal names, set slide_id_mapping_csv; if this input is "
                    f"deliberately a subset without these slides, set "
                    f"excluded_slides to null for this run."
                )
            log.warning(
                "%s: none of the %d excluded slides is present (%d slides); "
                "treated as already filtered upstream.", context, n_list, len(set(ids)),
            )
        kept = [s for s in ids if s not in self.lookup]
        log.info(
            "%s: slides in %d, excluded %d %s, used %d (exclusion list sha256 %s)",
            context, len(set(ids)), len(found), found, len(set(kept)),
            self.list_sha256[:12],
        )
        return kept, found


def load_exclusion(excluded_csv: Any, mapping_csv: Any = None) -> Optional[SlideExclusion]:
    """Read the exclusion list (and the optional mapping) into a SlideExclusion.

    Args:
        excluded_csv: path (or config value) of the exclusion CSV; None or
            empty means "exclude nothing".
        mapping_csv: path (or config value) of the internal-name mapping
            (``old_name``, ``new_name``), or None.

    Returns:
        SlideExclusion, or None when no list is configured.

    Raises:
        SlideExclusionError: if a file is missing, a column is missing, the
            list holds anything but public IDs, or a listed public ID is not
            in the mapping.
    """
    list_path = resolve_path(excluded_csv)
    if list_path is None:
        return None
    if not list_path.exists():
        raise SlideExclusionError(f"Exclusion list not found: {list_path}")
    with open(list_path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        missing = [c for c in LIST_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise SlideExclusionError(
                f"Exclusion list {list_path} lacks column(s) {missing}; "
                f"expected {list(LIST_COLUMNS)}."
            )
        public = [row["slide_id"].strip() for row in reader if row["slide_id"].strip()]
    bad = [p for p in public if not PUBLIC_ID.match(p)]
    if bad:
        # Count only: a non-public entry may be an internal name.
        raise SlideExclusionError(
            f"Exclusion list {list_path} must hold public slide IDs only "
            f"(BONE_nnnn); {len(bad)} entr(y/ies) do not."
        )
    if len(set(public)) != len(public):
        raise SlideExclusionError(f"Exclusion list {list_path} repeats a slide ID.")
    lookup = {p: p for p in public}
    internal: frozenset = frozenset()
    map_path = resolve_path(mapping_csv)
    map_sha = None
    if map_path is not None:
        if not map_path.exists():
            raise SlideExclusionError(f"Slide ID mapping not found: {map_path}")
        with open(map_path, newline="", encoding="utf-8-sig") as fh:
            reader = csv.DictReader(fh)
            if not {"old_name", "new_name"} <= set(reader.fieldnames or []):
                raise SlideExclusionError(
                    f"Slide ID mapping {map_path} needs columns old_name and new_name."
                )
            pairs = [(r["old_name"].strip(), r["new_name"].strip()) for r in reader]
        internal = frozenset(old for old, _ in pairs)
        by_public = {new: old for old, new in pairs}
        absent = sorted(p for p in public if p not in by_public)
        if absent:
            raise SlideExclusionError(
                f"Public IDs of the exclusion list are not in the mapping {map_path}: {absent}"
            )
        for p in public:
            lookup[by_public[p]] = p
        map_sha = file_sha256(map_path)
    return SlideExclusion(
        public_ids=tuple(public),
        lookup=lookup,
        internal_names=internal,
        list_path=list_path,
        list_sha256=file_sha256(list_path),
        list_rows=len(public),
        mapping_path=map_path,
        mapping_sha256=map_sha,
    )


def from_config(cfg: Dict[str, Any]) -> Optional[SlideExclusion]:
    """Build the exclusion from a step config's two keys.

    A config without the key ``excluded_slides`` (for example an inline config
    written for the three ground-truth slides) excludes nothing.

    Args:
        cfg: configuration dictionary.

    Returns:
        SlideExclusion or None.
    """
    return load_exclusion(cfg.get("excluded_slides"), cfg.get("slide_id_mapping_csv"))


def add_cli_arguments(parser, underscore: bool = False) -> None:
    """Add the two exclusion flags to an argparse parser.

    Args:
        parser: ``argparse.ArgumentParser``.
        underscore: spell the flags with underscores (``--excluded_slides``)
            to match a script whose other flags use underscores.
    """
    sep = "_" if underscore else "-"
    parser.add_argument(
        f"--excluded{sep}slides", dest="excluded_slides", default=None,
        help="Exclusion list CSV of public slide IDs (default: none). "
             "The shipped list is pipeline/excluded_slides.csv.")
    parser.add_argument(
        f"--slide{sep}id{sep}mapping{sep}csv", dest="slide_id_mapping_csv", default=None,
        help="CSV mapping internal slide names (old_name) to public IDs "
             "(new_name); needed only when the input files use internal names.")


def from_cli(ns) -> Optional[SlideExclusion]:
    """Build the exclusion from parsed command-line arguments.

    Args:
        ns: ``argparse.Namespace`` with ``excluded_slides`` and
            ``slide_id_mapping_csv`` (see :func:`add_cli_arguments`).

    Returns:
        SlideExclusion or None.
    """
    return load_exclusion(getattr(ns, "excluded_slides", None),
                          getattr(ns, "slide_id_mapping_csv", None))


# ---------------------------------------------------------------------------
# Filtering helpers that accept "no exclusion" (None)
# ---------------------------------------------------------------------------

def split_ids(exclusion: Optional[SlideExclusion], ids: Iterable[str], context: str,
              require: str = "all") -> Tuple[List[str], List[str]]:
    """Like :meth:`SlideExclusion.split`, but a None exclusion keeps everything.

    Args:
        exclusion: SlideExclusion or None.
        ids: slide IDs.
        context: description for logs and errors.
        require: ``"all"`` or ``"all_or_none"``.

    Returns:
        (kept, excluded_public_ids).
    """
    ids = [str(s) for s in ids]
    if exclusion is None:
        return ids, []
    return exclusion.split(ids, context, require=require)


def filter_frame(exclusion: Optional[SlideExclusion], df, context: str,
                 id_col: str = "slide_id", require: str = "all_or_none"):
    """Drop the rows of excluded slides from a pandas DataFrame.

    Args:
        exclusion: SlideExclusion or None (returns ``df`` unchanged).
        df: per-slide or per-nucleus table.
        context: description for logs and errors.
        id_col: slide-ID column.
        require: ``"all"`` or ``"all_or_none"`` (default, for tables that an
            earlier step may already have filtered).

    Returns:
        (filtered_df, info): the filtered table and a dict with ``slides_in``,
        ``slides_out``, ``rows_in``, ``rows_out`` and ``excluded`` (public IDs).

    Raises:
        SlideExclusionError: see :meth:`SlideExclusion.split`; also when
            ``id_col`` is missing.
    """
    if exclusion is None or df is None or len(df) == 0:
        n = 0 if df is None or len(df) == 0 or id_col not in df.columns else int(df[id_col].nunique())
        rows = 0 if df is None else int(len(df))
        return df, {"slides_in": n, "slides_out": n, "rows_in": rows,
                    "rows_out": rows, "excluded": []}
    if id_col not in df.columns:
        raise SlideExclusionError(f"{context}: no column {id_col!r} to filter on.")
    ids = df[id_col].astype(str).str.strip()
    _, found = exclusion.split(ids.tolist(), context, require=require)
    keep = ~ids.isin(exclusion.lookup)
    out = df.loc[keep]
    return out, {
        "slides_in": int(ids.nunique()),
        "slides_out": int(ids[keep].nunique()),
        "rows_in": int(len(df)),
        "rows_out": int(len(out)),
        "excluded": found,
    }


# ---------------------------------------------------------------------------
# Provenance
# ---------------------------------------------------------------------------

def provenance_record(tool: str, exclusion: Optional[SlideExclusion], *,
                      slides_in: Optional[int] = None,
                      slides_out: Optional[int] = None,
                      excluded: Optional[Sequence[str]] = None,
                      config_path: Any = None,
                      extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Assemble the provenance fields for one output.

    Args:
        tool: the script or function that wrote the output.
        exclusion: SlideExclusion or None.
        slides_in: number of slides enumerated before exclusion.
        slides_out: number of slides used.
        excluded: public IDs of the slides excluded at this step.
        config_path: the config file, if any (its SHA-256 is recorded).
        extra: further fields (counts or hashes only; never internal names).

    Returns:
        dict.
    """
    cfg = resolve_path(config_path, base=Path.cwd()) if config_path else None
    record: Dict[str, Any] = {
        "tool": tool,
        "date_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "git_commit": git_commit(),
        "container_image": os.environ.get("OSTEOVISION_CONTAINER_IMAGE"),
        "config": None if cfg is None or not cfg.exists() else {
            "path": str(cfg), "sha256": file_sha256(cfg)},
        "exclusion_applied": exclusion is not None,
        "slides_in": slides_in,
        "slides_out": slides_out,
        "slides_excluded_here": list(excluded or []),
    }
    if exclusion is not None:
        record.update(exclusion.describe())
    if extra:
        record.update(extra)
    return record


def write_provenance(output_path: Path | str, record: Dict[str, Any]) -> Path:
    """Write ``<output>.provenance.json`` beside an output file.

    The output's own SHA-256 and size are added when the file exists.

    Args:
        output_path: the output file the record describes.
        record: dict from :func:`provenance_record`.

    Returns:
        Path of the sidecar.
    """
    output_path = Path(output_path)
    rec = dict(record)
    if output_path.exists() and output_path.is_file():
        rec["output"] = {"path": str(output_path), "sha256": file_sha256(output_path),
                         "bytes": output_path.stat().st_size}
    sidecar = output_path.with_name(output_path.name + ".provenance.json")
    sidecar.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    return sidecar
