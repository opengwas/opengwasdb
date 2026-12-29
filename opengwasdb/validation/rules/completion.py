"""Rules about a Reference-Completed component's imputed mask and metadata (ADR 0074).

The mask says which associations are imputed (spec §15). It holds only 0 and 1,
flags no cell whose Z or SE is missing, flags no off-panel row, and agrees with
what each Analysis declares about whether it holds imputed cells at all. The
mask, and a grid's panel flags, are checked for presence and shape first; the
value rules fold over the association scan's blocks, which already hold the
mask. A grid and a Ragged release's sequence are judged by the same rules, each
in the words it has always been reported in. A Hybrid's Overflow is off-panel
and never imputed (`csr.observed_only`), so none of these applies to it.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from opengwasdb.admission.membership import membership_changes
from opengwasdb.completion.ancestry_filter import derive_impute_analysis_ids
from opengwasdb.completion.checkpoint import SCORING_METHODS
from opengwasdb.completion.manifest import PANEL_FIELDS, PANEL_FIELDS_SINCE_327
from opengwasdb.completion.not_imputed import (
    NOT_IMPUTED_KEY,
    NotImputedError,
    recorded_not_imputed,
)
from opengwasdb.completion.schema import (
    COMPLETION_QUALITY_COLUMNS,
    CROSSOVER_PARTS,
    N_BELOW_FLOOR,
    N_OBSERVED,
    R2_PRED_SCORING,
)
from opengwasdb.completion.se_out_of_range import LeftOut
from opengwasdb.encoding.r2_pred import dropped_codes, score_plane_problem
from opengwasdb.index.release_index import QUALITY_COUNTS, QUALITY_FLOORED_COUNTS, ReleaseIndex
from opengwasdb.ld.format.cpra_panel import LINEAGE_FIELDS, REFERENCE_FROM, is_source_record
from opengwasdb.model.analyses import (
    COMPLETION_N_BELOW_FLOOR_TOTAL,
    COMPLETION_OBSERVED_MAF_FLOOR,
    NON_NEGATIVE_INTEGER_OR_BLANK,
)
from opengwasdb.model.record_values import is_count, is_sha256
from opengwasdb.store.arrays import MASK_PLANES, R2_PRED, mask_plane
from opengwasdb.store.observed_maf_floor import below_floor, floor_value
from opengwasdb.store_reader.analyses import read_analyses
from opengwasdb.store_reader.arrays import array_length
from opengwasdb.store_reader.associations import Tally
from opengwasdb.store_reader.encoding.plan import expected_mask_array
from opengwasdb.validation.rule import Check, Kind, Rule, Severity, Skip, Target
from opengwasdb.validation.rules.associations import (
    VALUE_KINDS,
    VALUES_AFTER,
    grid_counts,
    tally,
    value_fold,
)
from opengwasdb.validation.rules.cpra_manifest import _form_sequence
from opengwasdb.validation.rules.csr import is_overflow
from opengwasdb.validation.rules.encoding import plane_label
from opengwasdb.validation.rules.release import REQUIRED, FoldByFormat
from opengwasdb.validation.rules.variants import is_0_4_0
from opengwasdb.validation.scans import ASSOCIATIONS, SCAN_NAME, Block, sequence_offsets
from opengwasdb.validation.scans import completed as release_completed

#: The rule every value rule on a completed grid runs after.
MASK = "completion.mask"


def _scored_component(target: Target) -> bool:
    """A completed component of a format whose completed components store `r2_pred`: ogquery
    says which array that is (`expected_mask_array`). Every layout is covered: Dense, Ragged,
    and a Hybrid's Dense Component, which is a Dense release of its own; a Hybrid's Overflow
    is observed by construction and is no completed component (`completed`)."""
    return (
        completed(target)
        and expected_mask_array(True, target.store.manifest.format_version) == R2_PRED
    )


def score_required(target: Target) -> Iterator[str]:
    """A 0.4.0 completed component stores its imputed cells as `r2_pred`, never `imputed`.

    A 0.3.x release keeps `imputed`. A 0.4.0 one that carries it was written before the
    score existed, or by a writer that never learned it: its fills have no `effective_n`,
    and a reader cannot tell a scored fill from an unscored one (spec §15.1, ADR 0116).
    """
    if "imputed" in target.group:
        yield (
            f"{plane_label(target, 'imputed')} is present in a 0.4.0 Reference-Completed "
            f"component, which stores its imputed cells as {plane_label(target, R2_PRED)} "
            "(an `imputed` mask belongs to format 0.3.x)"
        )


def _carries_imputed(target: Target) -> bool:
    """A completed component whose mask is `imputed`'s: not one that scores its fills."""
    return completed(target) and R2_PRED not in target.group


def _carries_r2_pred(target: Target) -> bool:
    return completed(target) and R2_PRED in target.group


def completed(target: Target) -> bool:
    """A Reference-Completed component that can hold imputed cells: not an Overflow."""
    return release_completed(target) and not is_overflow(target)


def mask(target: Target) -> Iterator[str]:
    """A completed component carries an `imputed` mask of its shape; a grid, binary panel flags."""
    if target.kind is Kind.CSR:
        yield from _sequence_mask(target)
    else:
        yield from _grid_mask(target)


def _grid_mask(target: Target) -> Iterator[str]:
    """`on_panel` is a 1-D array of about `n_variants` bytes, read once for the run."""
    group = target.group
    plane = mask_plane(group)
    missing = [name for name in (plane or "imputed", "on_panel") if name not in group]
    if missing:
        yield from (f"reference-completed store is missing data.zarr/{name}" for name in missing)
        return
    n_variants, n_analyses = grid_counts(target)
    for name in _held_planes(group):
        shape = tuple(group[name].shape)
        if shape != (n_variants, n_analyses):
            yield f"data.zarr/{name} shape {shape} does not match {(n_variants, n_analyses)}"
    yield from _on_panel_problems(target, n_variants)


def _on_panel_problems(target: Target, n_variants: int) -> Iterator[str]:
    group = target.group
    on_panel = target.remember("on_panel", lambda: np.asarray(group["on_panel"][:]))
    if len(on_panel) != n_variants:
        yield f"data.zarr/on_panel has {len(on_panel)} entries but expected {n_variants}"
    if not np.all((on_panel == 0) | (on_panel == 1)):
        yield "data.zarr/on_panel contains values other than 0 and 1"


def _sequence_mask(target: Target) -> Iterator[str]:
    """A completed sequence carries an `imputed` flag for every association."""
    group = target.group
    if mask_plane(group) is None:
        yield "reference-completed store is missing data.zarr/ragged/imputed"
        return
    n_assoc = int(sequence_offsets(target)[-1])
    for name in _held_planes(group):
        held = array_length(group[name])
        if held != n_assoc:
            yield f"data.zarr/ragged/{name} has {held} entries but offsets imply {n_assoc}"


def _mask_label(target: Target) -> str:
    """The stored mask a message names: the plane the component carries."""
    return plane_label(target, mask_plane(target.group) or "imputed")


def _held_planes(group: Any) -> list[str]:
    return [name for name in MASK_PLANES if name in group]


def one_mask(target: Target) -> Iterator[str]:
    """A component carries one imputed mask: `imputed` or `r2_pred`, never both.

    Which would the readers believe? A release that holds both says two things about
    the same cells, and the scan judges only `imputed` then.
    """
    if len(_held_planes(target.group)) > 1:
        yield (
            f"{plane_label(target, 'imputed')} and {plane_label(target, R2_PRED)} are both "
            "present: a component carries one imputed mask, `imputed` or `r2_pred`, not both"
        )


def r2_pred_dtype(target: Target) -> Iterator[str]:
    """Every `r2_pred` array of the component, the Ragged by-variant copy included, is `uint8`
    with fill value 255, so a code reads back as the byte it was written as (spec §15.1)."""
    group = target.group
    copies = [(R2_PRED, group[R2_PRED])] if R2_PRED in group else []
    if target.kind is Kind.CSR and "by_variant" in group and R2_PRED in group["by_variant"]:
        copies.append((f"by_variant/{R2_PRED}", group["by_variant"][R2_PRED]))
    for name, array in copies:
        problem = score_plane_problem(array)
        if problem is not None:
            yield f"{plane_label(target, name)} {problem} (spec §15.1)"


def _code_zero_cells(_target: Target, block: Block) -> int:
    if block.r2_codes is None:
        return 0
    return int(np.count_nonzero(dropped_codes(block.r2_codes)))


def _judge_code_zero(target: Target, n: int) -> Iterator[str]:
    """A fill whose code is 0 is dropped, never stored (spec §15)."""
    if n:
        yield (
            f"{plane_label(target, R2_PRED)} holds {n:,} cell(s) with code 0: "
            "a fill whose score code is 0 is dropped, not stored"
        )


def _judge_binary(target: Target, total: Tally) -> Iterator[str]:
    if total.flags_not_binary:
        yield f"{plane_label(target, 'imputed')} contains values other than 0 and 1"


def _missing_value_findings(total: Tally, held: str, cells: str) -> Iterator[str]:
    """The presence verdict both forms of the mask share: what an imputed cell lacks."""
    if total.imputed_z_missing:
        yield f"{held} {cells} have missing z-scores"
    if total.imputed_se_missing:
        yield f"{held} {cells} have NaN se values"


def _judge_present(target: Target, total: Tally) -> Iterator[str]:
    """An imputed cell carries both Z and SE (spec §15, ADR 0070).

    A sequence names its cells rows, and has always repeated the missing-Z count
    in other words. The repeat is kept, since dropping it changes
    `validate --format json`; #378 can drop it (ADR 0074).
    """
    cells = "cells" if target.kind is Kind.GRID else "rows"
    yield from _missing_value_findings(total, "imputed=1", cells)
    if target.kind is Kind.CSR and total.imputed_z_missing:
        yield "missing z rows have imputed=1 (inconsistent)"


def _judge_r2_present(target: Target, total: Tally) -> Iterator[str]:
    """The same presence rule for a component that scores its fills: a code other than
    255 marks a cell imputed, and an imputed cell carries both Z and SE (spec §15)."""
    cells = "cells" if target.kind is Kind.GRID else "rows"
    yield from _missing_value_findings(total, "r2_pred code != 255", cells)


def _off_panel_imputed(_target: Target, block: Block) -> int:
    if block.imputed is None or block.on_panel is None:
        return 0
    off_panel = block.on_panel == 0
    return int(np.count_nonzero(block.imputed[off_panel] == 1))


def _judge_off_panel(_target: Target, n: int) -> Iterator[str]:
    """Off-panel rows can never be imputed: they have no LD structure."""
    if n:
        yield "off-panel (on_panel=0) rows have imputed=1 cells — off-panel is never imputable"


def _imputed_per_analysis(_target: Target, block: Block) -> np.ndarray:
    return block.imputed_cells


def _judge_declaration(target: Target, total: np.ndarray) -> Iterator[str]:
    counts = np.zeros(_n_analyses(target), dtype=np.int64) + total
    errors: list[str] = []
    label = _mask_label(target)
    for path in _analyses_paths(target):
        declaration_matches_mask(path, counts, errors, label)
    yield from errors


def declaration_matches_mask(
    analyses_path: Path,
    imputed_per_analysis: np.ndarray,
    errors: list[str],
    label: str,
) -> None:
    """Each Analysis holds imputed cells if and only if it says it does.

    This remains the categorical declaration rule (ADR 0028, ADR 0037 §4): an
    Analysis carried through observed-only must not claim imputed cells and derive
    its `eaf_scope` from that claim. `completion.quality_counts` separately checks
    a quality row's attempts where at most one row avoids ambiguous overlaps (#307).
    """
    # A value it cannot read is `analyses.completion_declared`'s to report, as it always was,
    # and `completion.imputed_total`'s, which judges every total exactly.
    declared_rows, _unread = _declared_totals(analyses_path, len(imputed_per_analysis))
    for row, index, declared in declared_rows:
        message = _disagreement(row, declared, int(imputed_per_analysis[index]), label)
        if message is not None:
            errors.append(message)


def _analyses_paths(target: Target) -> list[Path]:
    """The `analyses.tsv` files that declare this component's totals: its release's, and
    where the release is a Hybrid's Dense Component, the Hybrid root's too. From 0.3.0
    they are one file; a 0.2.3 Hybrid carries a copy in each, and each is judged."""
    release = target if target.kind is Kind.RELEASE else target.parent
    own = target.store.analyses_path
    if release is None or release.parent is None:
        return [own]
    root = release.parent.store.analyses_path
    return [own] if root == own else [own, root]


def _count(text: str | None) -> int | None:
    """A non-negative integer in the spelling the Store writes (`NON_NEGATIVE_INTEGER_OR_BLANK`,
    blank excluded); None for a blank, a missing value, a sign, a leading zero or anything
    else."""
    if text is None or not text or not re.fullmatch(NON_NEGATIVE_INTEGER_OR_BLANK, text):
        return None
    return int(text)


def _declared_totals(
    analyses_path: Path, n_analyses: int, column: str = "completion_n_imputed_total"
) -> tuple[list[tuple[dict[str, str], int, int]], list[str]]:
    """Each `analyses.tsv` row of an Analysis the planes cover, with its index and its
    declared `column`, and a finding for every value that is not a non-negative integer:
    a blank is not a zero, and a total no rule can read is no total. A table without the
    column has none to judge."""
    found: list[tuple[dict[str, str], int, int]] = []
    problems: list[str] = []
    table = read_analyses(analyses_path)
    if column not in table.fieldnames:
        return found, problems  # a column the table lacks is its own rule's to report
    for row in table.rows:
        index, declared = _count(row.get("analysis_index")), _count(row.get(column))
        if index is None or declared is None:
            name = row.get("analysis_id", "")
            bad, raw = ("analysis_index", row.get("analysis_index")) if index is None else (
                column, row.get(column)
            )
            problems.append(
                f"analysis {name!r} has {bad}={raw!r} in {analyses_path.parent.name}/"
                f"{analyses_path.name}, which is not a non-negative integer"
            )
        elif index < n_analyses:
            found.append((row, index, declared))
    return found, problems


def _disagreement(row: dict[str, str], declared: int, actual: int, label: str) -> str | None:
    """What one Analysis's declaration and mask disagree on, if they do."""
    analysis_id = row.get("analysis_id", "")
    if declared and not actual:
        return (
            f"analysis {analysis_id!r} declares completion_n_imputed_total={declared} "
            f"but has no imputed=1 cell in {label}; the metadata describes "
            "cells the release does not contain"
        )
    if actual and not declared:
        return (
            f"analysis {analysis_id!r} has {actual} imputed=1 cell(s) in "
            f"{label} but declares completion_n_imputed_total="
            f"{row.get('completion_n_imputed_total', '')!r}; the release holds "
            "imputed cells its metadata does not account for"
        )
    return None


def _judge_imputed_total(target: Target, total: np.ndarray) -> Iterator[str]:
    """The declared total is the cells the mask marks, exactly (#362).

    A cell two blocks fill is one imputed cell, and one they disagree on is none;
    a total summed from the blocks' own counts is neither, and nothing else
    notices it is high. Every `analyses.tsv` that declares it is judged.
    """
    counts = np.zeros(_n_analyses(target), dtype=np.int64) + total
    label = _mask_label(target)
    for path in _analyses_paths(target):
        declared_rows, problems = _declared_totals(path, len(counts))
        yield from problems
        for row, index, declared in declared_rows:
            actual = int(counts[index])
            if declared != actual:
                yield (
                    f"analysis {row.get('analysis_id', '')!r} declares "
                    f"completion_n_imputed_total={declared} but {label} marks {actual} "
                    f"imputed=1 cell(s): {abs(declared - actual)} "
                    f"{'more' if declared > actual else 'fewer'} than the release holds"
                    f" (in {path.parent.name}/{path.name})"
                )


#: The two lines a Dense pass printed before #545, each counting the cells it filled before an
#: Overflow fold replaced some, in the whole format that pass printed. A published record
#: carries them, so a stale one is still reported. Nothing else in the output is read as a
#: total: no other line, the Ragged writer's included, and no text before or after these.
_COUNT = r"\d[\d,]*"
_LEGACY_DENSE_TOTALS = (
    # layouts/dense/complete.py `_completed_arrays`: "Completion done: …"
    re.compile(
        rf"Completion done: (?P<imputed>{_COUNT}) imputed, {_COUNT} imputation-failed, "
        rf"{_COUNT} off-panel missing"
    ),
    # layouts/dense/complete.py `_finalise_release`: "Reference completion complete: …"
    re.compile(
        rf"Reference completion complete: {_COUNT} variants, {_COUNT} analyses "
        rf"\((?P<imputed>{_COUNT}) imputed, {_COUNT} off-panel missing, "
        rf"{_COUNT} imputation-failed\)"
    ),
)


def _summary_counts(text: str) -> list[object]:
    """The `n_imputed` of each JSON summary line of the output."""
    found: list[object] = []
    for line in text.splitlines():
        if line.startswith("{") and line.endswith("}"):
            try:
                summary = json.loads(line)
            except ValueError:
                continue
            if isinstance(summary, dict) and "n_imputed" in summary:
                found.append(summary["n_imputed"])
    return found


def _legacy_totals(text: str) -> list[int]:
    """The total each legacy Dense line of the output states."""
    return [
        int(match.group("imputed").replace(",", ""))
        for line in text.splitlines()
        for legacy in _LEGACY_DENSE_TOTALS
        if (match := legacy.fullmatch(line))
    ]


def _stated_totals(text: str) -> list[int] | str:
    """The imputed totals a completion record's output states: the CLI's JSON summary
    `n_imputed` and each legacy Dense line; a reason where it states none, or one that is
    not a whole number."""
    summaries = _summary_counts(text)
    if not summaries:
        return "has a stdout with no JSON summary carrying n_imputed"
    counts: list[int] = []
    for n in summaries:
        if not isinstance(n, int) or not is_count(n):
            return f"has a summary whose n_imputed is {n!r}, not a count"
        counts.append(n)
    return [*_legacy_totals(text), *counts]


def _recorded_imputed(record: Path) -> list[int] | str:
    """Every imputed total a completion record states, or why it states none."""
    try:
        text = json.loads(record.read_text(encoding="utf-8"))["stdout"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return f"cannot be read as a completion record: {exc!r}"
    if not isinstance(text, str) or not text.strip():
        return "has an empty stdout"
    return _stated_totals(text)


def _completion_record(target: Target) -> Path:
    """The pipeline's `records/complete.json` beside the Store; a Skip when there is none, or
    when a splice has changed the release's Analyses since: the record is of the completion of
    the release spliced, and its totals are that one's (#508). `completion.imputed_total` still
    holds each Analysis's own count to the mask."""
    outer = target.outer_release().store
    record = outer.path.parent / "records" / "complete.json"
    # Only nothing at the path is a Skip: a directory or a broken link there is a record
    # that cannot be read, which `_recorded_imputed` reports.
    if not record.exists() and not record.is_symlink():
        raise Skip(f"not run: no {record.parent.name}/{record.name} beside the Store to judge")
    # A malformed lineage is `release.lineage`'s to report, and excuses no record here.
    lineage = outer.manifest.provenance.get("lineage")
    if isinstance(lineage, list) and all(isinstance(entry, dict) for entry in lineage) and (
            membership_changes(lineage)):
        raise Skip(f"not run: a splice added or dropped Analyses since the completion "
                   f"{record.parent.name}/{record.name} records")
    return record


def _judge_recorded_total(target: Target, total: np.ndarray) -> Iterator[str]:
    """The imputed total the release's completion record states is the cells its mask marks
    (#545). A Hybrid's Dense pass counts cells the Overflow fold then replaces; a record
    that kept that figure states cells the Store does not hold. A record that states no
    total is reported; none beside the Store is a Skip."""
    record = _completion_record(target)
    name = f"{record.parent.name}/{record.name}"
    recorded = _recorded_imputed(record)
    if isinstance(recorded, str):
        yield f"{name} {recorded}"
        return
    actual = int(np.sum(total))
    for figure in sorted(set(recorded) - {actual}):
        yield (
            f"{name} states {figure:,} imputed cells but "
            f"{_mask_label(target)} marks {actual:,}: {abs(figure - actual):,} "
            f"{'more' if figure > actual else 'fewer'} than the release holds"
        )

def _missing_cells(target: Target, block: Block) -> np.ndarray:
    """Per Analysis, the cells the release holds no value at that its declaration counts:
    a Dense release's off-panel ones, a Ragged release's missing rows."""
    if target.kind is not Kind.GRID:
        return block.missing_cells
    if block.on_panel is None:
        return np.zeros(block.n_analyses, dtype=np.int64)
    return block.per_analysis(block.z_missing & (block.on_panel[:, None] == 0))


def _judge_missing_total(target: Target, total: np.ndarray) -> Iterator[str]:
    """The declared `completion_n_missing_total` against the cells the release holds no
    value at (#362; spec §12).

    Dense declares exactly the missing cells the release holds off the panel, whatever
    their cause. Ragged declares the rows completion added and left missing, which the
    release cannot count apart from a missing row its source stored and completion carried:
    it must be a non-negative integer no greater than the missing rows the release holds.
    Either way a sum of the blocks' own counts, which count a cell two blocks fail twice,
    exceeds it.
    """
    counts = np.zeros(_n_analyses(target), dtype=np.int64) + total
    grid = target.kind is Kind.GRID
    for path in _analyses_paths(target):
        declared_rows, problems = _declared_totals(path, len(counts), "completion_n_missing_total")
        yield from problems
        for row, index, declared in declared_rows:
            held = int(counts[index])
            if declared != held if grid else declared > held:
                yield (
                    f"analysis {row.get('analysis_id', '')!r} declares "
                    f"completion_n_missing_total={declared} but the release holds {held} "
                    f"{'off-panel ' if grid else ''}cell(s) with no value"
                    f" (in {path.parent.name}/{path.name})"
                )


def _quality_cells(_target: Target, block: Block) -> np.ndarray:
    """Imputed cells and missing panel cells, measured on the shared scan (#361).

    Dense completion's off-panel missing cells have no LD block and do not belong
    to completion_quality. Ragged missing rows are retained completion attempts;
    source-observed rows are present, including off-panel ones (ADR 0039).
    """
    assert block.imputed is not None
    if block.on_panel is None:
        return np.stack((block.imputed_cells, block.missing_cells))
    on_panel = block.z_missing & (block.on_panel[:, None] == 1)
    return np.stack((block.imputed_cells, block.per_analysis(on_panel)))


def _quality_totals(target: Target) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The Store records block ids and counts, but no block-to-cell membership.

    Count rows as well as attempts: multiple rows cannot prove whether attempted
    cells overlap (owner ruling, 16 Nov 2026, #307). A Store Release must validate
    without an external LD panel or guesses from arbitrary block names.

    A 0.4.0 row also counts, apart, the targets it skipped below the Analysis's observed
    MAF floor (#565): its third total, never part of its missing. A 0.3 table has no such
    column, and counts none. Last, per Analysis, the most skips any one of its rows counts.
    """
    n = _n_analyses(target)
    errors: list[str] = []
    totals = np.zeros((3, n), dtype=np.int64)
    row_counts = np.zeros(n, dtype=np.int64)
    largest = np.zeros(n, dtype=np.int64)
    floored = _scored_component(target)
    with ReleaseIndex(target.store.path) as index:
        _validate_completion_quality_table(index, n, errors, floored=floored)
        if errors:
            raise ValueError("completion_quality cannot be counted: " + "; ".join(errors))
        rows = index.completion_quality(QUALITY_FLOORED_COUNTS if floored else QUALITY_COUNTS)
    for row in rows:
        analysis, *counts = _row_counts(row)
        totals[:, analysis] += counts
        row_counts[analysis] += 1
        largest[analysis] = max(int(largest[analysis]), counts[2])
    return totals, row_counts, largest


def _row_counts(row: tuple[Any, ...]) -> tuple[int, int, int, int]:
    """One `completion_quality` row's Analysis and counts, its `N_BELOW_FLOOR` 0 where the
    table has none; refused unless each count is a non-negative integer."""
    analysis, block_id, *counts = row
    if not all(isinstance(value, int) and value >= 0 for value in counts):
        names = "/".join(["n_imputed", "n_missing", N_BELOW_FLOOR][: len(counts)])
        raise ValueError(
            f"completion_quality for analysis {analysis}, block {block_id!r} "
            f"has non-integer or negative {names}"
        )
    imputed, missing, *below = counts
    return analysis, imputed, missing, sum(below)


def _ancestry_exclusions(target: Target) -> set[int]:
    """Only stored routing evidence, not absent quality rows, establishes exclusion: the
    ancestry filter's (ADR 0028), or a completion's record of the Analyses it left
    Observed-Only by name (`completion.not_imputed`, #579)."""
    rows = target.analyses.rows
    named = set(_named_not_imputed(target))
    left_out = _filtered_by_ancestry(target)
    return {
        int(row["analysis_index"]) for row in rows
        if (row["analysis_id"] in named or row["analysis_id"] in left_out)
        and not row.get("completed_against")
    }


def _filtered_by_ancestry(target: Target) -> set[str]:
    """The ids the ancestry filter left out (ADR 0028): none where the completion records
    no ancestry or no row carries one."""
    rows = target.analyses.rows
    ancestry = target.store.manifest.provenance.get("completion", {}).get("ancestry")
    if not isinstance(ancestry, str) or not ancestry or not any(
        row.get("assigned_ancestry") for row in rows
    ):
        return set()
    eligible = derive_impute_analysis_ids(rows, ancestry)
    assert eligible is not None, "assigned ancestries must select an explicit set"
    return {row["analysis_id"] for row in rows if row["analysis_id"] not in eligible}


def _named_not_imputed(target: Target) -> dict[str, str]:
    """The Analyses the completion record names as left Observed-Only; none where it names
    none, or where the record is malformed, which `completion.not_imputed` reports."""
    try:
        return recorded_not_imputed(target.store.manifest.provenance.get("completion", {}))
    except NotImputedError:
        return {}


def not_imputed(target: Target) -> Iterator[str]:
    """Routing (#579, fix round 1): every Analysis the ancestry filter admits (ADR 0028) and
    the release leaves uncompleted (`completed_against` blank) is named in
    `provenance.completion.not_imputed`, and the record says so the same way in the root
    manifest and the Dense Component's. A record that is malformed (a duplicate id or a
    blank reason among it), names an Analysis the release does not hold, or names one that
    was completed after all is a finding. An eligible Analysis left uncompleted without the
    record is what a broken filter looks like, whether or not it has cells to miss."""
    provenance = target.store.manifest.provenance.get("completion", {})
    try:
        named = recorded_not_imputed(provenance)
    except NotImputedError as exc:
        yield str(exc)
        return
    yield from _component_not_imputed(target, provenance.get(NOT_IMPUTED_KEY))
    rows = target.analyses.rows
    held = {row["analysis_id"]: row for row in rows}
    for analysis_id, reason in named.items():
        yield from _named_problems(analysis_id, reason, held.get(analysis_id))
    left_out = _filtered_by_ancestry(target)
    for row in rows:
        if (not row.get("completed_against") and row["analysis_id"] not in left_out
                and row["analysis_id"] not in named):
            yield (
                f"analysis {row['analysis_id']!r} is admitted by the ancestry filter and left "
                "uncompleted (completed_against blank), but provenance.completion.not_imputed "
                "does not name it: nothing records why it was not completed"
            )


def _component_not_imputed(target: Target, record: Any) -> Iterator[str]:
    """The Dense Component's `not_imputed` is the root's, list for list."""
    for component in target.children:
        if component.kind is not Kind.RELEASE:
            continue
        inner = component.store.manifest.provenance.get("completion", {}).get(NOT_IMPUTED_KEY)
        if inner != record:
            yield (
                f"provenance.completion.not_imputed is {record!r} in the root manifest and "
                f"{inner!r} in the Dense Component's: both record the same Analyses"
            )


def _named_problems(
    analysis_id: str, reason: str, row: Mapping[str, str] | None
) -> Iterator[str]:
    if row is None:
        yield (
            f"provenance.completion.not_imputed names {analysis_id!r}, which the release "
            "does not hold"
        )
    elif row.get("completed_against"):
        yield (
            f"analysis {analysis_id!r} is named in provenance.completion.not_imputed "
            f"({reason!r}) but completed_against is {row['completed_against']!r}: a "
            "completion that left it Observed-Only completes it against no ancestry"
        )


def _judge_quality_counts(target: Target, total: np.ndarray) -> Iterator[str]:
    """A quality row is a block's attempts, judged against the cells the release holds.

    An attempt is held as imputed, held as missing, overwritten by an observation (a
    Hybrid's crossover, #99; it records how many in `crossover_overwritten`), or
    superseded by a missing row the source stored and completion carried (Ragged, #424).
    Where the release can count each outcome the row is exact: a Dense release's, and a
    Hybrid Dense Component's with its record. A Ragged row's imputed attempts are bounded
    below by the imputed rows held and above by those plus the missing rows held, which
    are all a superseded fill can be; its attempts in all are exact. The totals in
    `analyses.tsv` judge the release: `completion.imputed_total` and
    `completion.missing_total`.
    """
    expected, row_counts, _largest = _quality_totals(target)
    excluded = _ancestry_exclusions(target)
    held = np.zeros((2, expected.shape[1]), dtype=np.int64) + total
    overwritten, problems = _crossover_record(target, expected.shape[1])
    yield from problems
    for analysis in range(expected.shape[1]):
        if row_counts[analysis] > 1:
            continue
        # Missing rows are not evidence of ancestry exclusion: quality metadata
        # may have disappeared with every failed attempt it described (#307).
        judge_sum = bool(row_counts[analysis]) or analysis not in excluded
        yield from _judge_attempts(
            analysis, expected[:, analysis], held[:, analysis], overwritten[:, analysis],
            ragged=target.kind is Kind.CSR, judge_sum=judge_sum,
        )


def _judge_attempts(
    analysis: int, row: np.ndarray, held: np.ndarray, overwritten: np.ndarray,
    *, ragged: bool, judge_sum: bool,
) -> Iterator[str]:
    """One Analysis's row of `(n_imputed, n_missing, n_below_floor)` against the
    `(imputed, missing)` cells held and the `(imputed, missing)` attempts a crossover
    overwrote. A grid holds a missing cell at each skipped target, besides each failed one,
    so its attempts are all three (#565); a sequence holds no row at a skipped target."""
    yield from _judge_imputed_attempts(analysis, int(row[0]), held, overwritten, ragged=ragged)
    if judge_sum:
        yield from _judge_attempt_sum(analysis, row, held, overwritten, ragged=ragged)


def _judge_imputed_attempts(
    analysis: int, n_imputed: int, held: np.ndarray, overwritten: np.ndarray, *, ragged: bool,
) -> Iterator[str]:
    """A row's `n_imputed` against the imputed cells held: exact on a grid, and on a sequence
    bounded above by those plus the missing rows, any of which a superseded fill can be."""
    imputed, missing = int(held[0]), int(held[1])
    low = imputed + int(overwritten[0])
    high = low + (missing if ragged else 0)
    if not low <= n_imputed <= high:
        yield (
            f"completion_quality analysis {analysis}: n_imputed={n_imputed} but the imputed "
            f"plane marks {imputed} cell(s)"
            + (f" and a superseded fill could be any of {missing} missing row(s)" if ragged else "")
            + (f" beside {int(overwritten[0])} overwritten by an observation"
               if overwritten[0] else "")
        )


def _judge_attempt_sum(
    analysis: int, row: np.ndarray, held: np.ndarray, overwritten: np.ndarray, *, ragged: bool,
) -> Iterator[str]:
    """A row's attempts against the imputed and missing cells held, and those a crossover
    overwrote: a grid's skips are among its missing cells. A sequence holds no row of its
    own at a skipped target, but one the source stored there is carried (#565 fix round 2),
    a missing row no attempt counts: its attempts are at most its skips fewer than held."""
    imputed, missing = int(held[0]), int(held[1])
    attempts = int(row[0] + row[1]) + (0 if ragged else int(row[2]))
    found = imputed + missing + int(overwritten.sum())
    if not attempts <= found <= attempts + (int(row[2]) if ragged else 0):
        yield (
            f"completion_quality analysis {analysis}: n_imputed + n_missing"
            f"{'' if ragged else ' + n_below_floor'}={attempts} but "
            f"the planes hold {imputed + missing} imputed or missing panel cell(s)"
            + (f" and {int(overwritten.sum())} overwritten by an observation"
               if overwritten.any() else "")
            + (f", more than its {int(row[2])} skipped target(s) a source row may hold"
               if ragged and row[2] else "")
        )


def _crossover_record(target: Target, n_analyses: int) -> tuple[np.ndarray, list[str]]:
    """Per Analysis, the imputed and missing attempts a Hybrid's crossover overwrote, from
    the Dense Component's `provenance.completion.crossover_overwritten`; zeros where it
    records none, as every other component does."""
    none = np.zeros((2, n_analyses), dtype=np.int64)
    record = target.store.manifest.provenance.get("completion", {}).get("crossover_overwritten")
    if not target.is_component or record is None:
        return none, []
    columns = [_counts_column(record, key, n_analyses) for key in CROSSOVER_PARTS]
    if any(column is None for column in columns):
        return none, [
            "provenance.completion.crossover_overwritten is not two lists "
            f"(n_imputed, n_missing) of {n_analyses} non-negative integers"
        ]
    return np.array(columns, dtype=np.int64), []


def _crossover_skips(target: Target, n_analyses: int) -> tuple[np.ndarray, list[str]]:
    """Per Analysis, the skipped cells a Hybrid's crossover overwrote, from its Dense
    Component's `crossover_overwritten.n_below_floor`, which a 0.4.0 one records wherever it
    records a crossover (#565 fix round 2); zeros where it records none."""
    none = np.zeros(n_analyses, dtype=np.int64)
    record = target.store.manifest.provenance.get("completion", {}).get("crossover_overwritten")
    if not target.is_component or record is None:
        return none, []
    column = _counts_column(record, N_BELOW_FLOOR, n_analyses)
    if column is None:
        return none, [
            f"provenance.completion.crossover_overwritten.{N_BELOW_FLOOR} is not a list of "
            f"{n_analyses} non-negative integers: a 0.4.0 crossover records the skipped "
            "cells it overwrote"
        ]
    return np.array(column, dtype=np.int64), []


def _counts_column(record: object, key: str, n: int) -> list[int] | None:
    """`record[key]` if it is `n` non-negative integers, else None."""
    column = record.get(key) if isinstance(record, dict) else None
    ok = isinstance(column, list) and len(column) == n and all(
        isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in column
    )
    return column if ok else None


def _panel_record(target: Target) -> Mapping[str, Any]:
    record = target.store.manifest.provenance.get("completion")
    return record if isinstance(record, dict) else {}


def panel_unrecorded(target: Target) -> Iterator[str]:
    """A completion that records none of the panel fields added at #327 (`ld_panel_id` was
    always recorded) was written before they existed; the format is the same, so only a
    warning says so."""
    if not any(key in _panel_record(target) for key in PANEL_FIELDS_SINCE_327):
        yield (
            "provenance.completion records none of the LD panel fields added at #327: the "
            "release names its panel only by `ld_panel_id`, which a completion before then "
            "set to a constant"
        )


def _digest_problems(record: Mapping[str, Any]) -> Iterator[str]:
    digest = record["ld_panel_digest"]
    if not is_sha256(digest):
        yield f"provenance.completion.ld_panel_digest {digest!r} is not a sha256"
    elif (
        record["ld_panel_id_source"] == "digest"
        and record["ld_panel_id"] != f"sha256:{digest[:16]}"
    ):
        yield (
            f"provenance.completion.ld_panel_id {record['ld_panel_id']!r} is not the id its "
            f"digest derives ('sha256:{digest[:16]}')"
        )
    if record["ld_panel_id_source"] not in ("caller", "digest"):
        yield (
            f"provenance.completion.ld_panel_id_source {record['ld_panel_id_source']!r} "
            "is neither 'caller' nor 'digest'"
        )


def _component_problems(target: Target, record: Mapping[str, Any]) -> Iterator[str]:
    for component in target.children:
        if component.kind is Kind.RELEASE:
            inner = _panel_record(component)
            for key in PANEL_FIELDS:
                if inner.get(key) != record[key]:
                    yield (
                        f"provenance.completion.{key} is {record[key]!r}, but the Dense "
                        f"Component records {inner.get(key)!r}: one panel per completed release"
                    )


def panel_consistent(target: Target) -> Iterator[str]:
    """A completion that records any panel field added at #327 records all five, consistently: the
    derived id is the digest's prefix, and a Hybrid and its Dense Component name one panel."""
    record = _panel_record(target)
    if not any(key in record for key in PANEL_FIELDS_SINCE_327):
        return
    missing = [key for key in PANEL_FIELDS if not record.get(key)]
    if missing:
        yield f"provenance.completion records no {', '.join(missing)} of its LD panel"
        return
    yield from _digest_problems(record)
    yield from _component_problems(target, record)


def panel_genome(target: Target) -> Iterator[str]:
    """A completion against a CPRA-native panel records the panel's #327 identity (its five
    fields), its format, the Byte Genome it was generated on and its sources, each source whole
    with its digest; and that genome is the release's own (ADR 0114): a panel on another genome
    names other CPRAs and signs, so every fill it made is suspect, and one that records none of
    them cannot be checked. A completion against a panel keyed on read records none of the
    lineage, and this holds nothing of it."""
    record = _panel_record(target)
    if not _read_a_native_panel(record):
        return
    missing = [key for key in (*PANEL_FIELDS, *LINEAGE_FIELDS) if not record.get(key)]
    if missing:
        yield (
            f"provenance.completion records a CPRA-native panel but no {', '.join(missing)}: "
            "its identity, genome or sources are unknown (ADR 0114)"
        )
        return
    yield from _lineage_problems(record, _form_sequence(target).get("digest"))


def _lineage_problems(record: Mapping[str, Any], own: object) -> Iterator[str]:
    """A native completion's sources, each whole with its digest, and its genome the release's."""
    sources = record["ld_panel_sources"]
    if not isinstance(sources, list) or not all(_is_lineage_source(s) for s in sources):
        yield (
            "provenance.completion.ld_panel_sources must list each source's kind, id, location, "
            "block count and digest, a SHA-256: a source without its digest cannot be checked "
            "(ADR 0114)"
        )
    recorded = record["ld_panel_sequence_digest"]
    if recorded != own:
        yield (
            f"provenance.completion.ld_panel_sequence_digest is {recorded!r}, but this release's "
            f"cpra_normal_form.sequence.digest is {own!r}: its panel was generated on another "
            "Byte Genome (ADR 0114)"
        )


def _is_lineage_source(source: object) -> bool:
    """A source as a completion record repeats it: the panel's record of it, and its blocks."""
    blocks = source.get("n_blocks") if isinstance(source, dict) else None
    return is_source_record(source) and is_count(blocks)


def _read_a_native_panel(record: Mapping[str, Any]) -> bool:
    """Whether a completion record says it read a CPRA-native panel: it names any of the
    panel's lineage fields, or its panel's rows were placed as their CPRAs."""
    indels = record.get("panel_indels")
    native = isinstance(indels, dict) and indels.get("reference_from") == REFERENCE_FROM
    return native or any(key in record for key in LINEAGE_FIELDS)


def _recorded_floors(target: Target) -> np.ndarray | str:
    """Each Analysis's observed MAF floor as its `analyses.tsv` records it (#565), NaN where
    it records none; or, where the table cannot say, why."""
    def read() -> np.ndarray | str:
        table = target.analyses
        if COMPLETION_OBSERVED_MAF_FLOOR not in table.fieldnames:
            return (
                f"{target.store.analyses_path.name} records no {COMPLETION_OBSERVED_MAF_FLOOR}: "
                "a 0.4.0 completion records the floor it skipped each Analysis's rarer targets "
                "below (spec §12.2)"
            )
        floors = np.full(_n_analyses(target), np.nan)
        for row in table.rows:
            text = row.get(COMPLETION_OBSERVED_MAF_FLOOR) or ""
            index = _count(row.get("analysis_index"))
            floor = floor_value(text)
            if floor is None:
                return (
                    f"analysis {row.get('analysis_id', '')!r} has "
                    f"{COMPLETION_OBSERVED_MAF_FLOOR}={text!r}, which is not a frequency"
                )
            if index is not None and index < len(floors):
                floors[index] = floor
        return floors

    return target.remember(_FLOORS, read, until=SCAN_NAME)


#: What `_recorded_floors` remembers for the association scan.
_FLOORS = "completion.recorded_observed_maf_floors"


def _below_floor_imputed(target: Target, block: Block) -> np.ndarray:
    """Per Analysis, its imputed cells, and those whose stored frequency, the panel's, is
    rarer than its recorded floor, by the kernel's own gate (`observed_maf_floor.below_floor`).
    A cell storing no frequency is `completion.imputed_eaf`'s to report."""
    floors = _recorded_floors(target)
    if isinstance(floors, str) or block.imputed is None:
        return np.zeros((2, block.n_analyses), dtype=np.int64)
    imputed = block.imputed == 1
    if block.eaf is None:
        return np.stack((block.per_analysis(imputed), np.zeros(block.n_analyses, np.int64)))
    floor = floors if block.analysis is None else floors[block.analysis]
    below = imputed & below_floor(block.eaf, floor)
    return np.stack((block.per_analysis(imputed), block.per_analysis(below)))


def _judge_below_floor(target: Target, total: np.ndarray) -> Iterator[str]:
    """A 0.4.0 completion imputes no target rarer in the panel than its Analysis's observed
    MAF floor (#565, spec §12.2): a cell that is was filled by a writer that ignored it. An
    Analysis with imputed cells records its floor: a blank one is absence, which only an
    Analysis completion gave no fill may record, and no cell is judged against it."""
    floors = _recorded_floors(target)
    if isinstance(floors, str):
        yield floors
        return
    imputed, below = np.zeros((2, _n_analyses(target)), dtype=np.int64) + total
    ids = _analysis_ids(target)
    for at in np.flatnonzero((imputed > 0) & np.isnan(floors)).tolist():
        yield (
            f"analysis {ids.get(at, str(at))!r} has {int(imputed[at])} imputed cell(s) in "
            f"{_mask_label(target)} but a blank {COMPLETION_OBSERVED_MAF_FLOOR}, so none can "
            "be judged against it; a 0.4.0 completion records the floor of every Analysis it "
            "fills (spec §12.2)"
        )
    for at in np.flatnonzero(below).tolist():
        yield (
            f"analysis {ids.get(at, str(at))!r} has {int(below[at])} imputed "
            f"cell(s) in {_mask_label(target)} whose panel MAF is below its "
            f"{COMPLETION_OBSERVED_MAF_FLOOR} ({float(floors[at])!r}); a 0.4.0 completion "
            "imputes no target rarer than its Analysis's observed associations"
        )


def _analysis_ids(target: Target) -> dict[int, str]:
    """Each Analysis's id by its `analysis_index`."""
    return {
        index: row.get("analysis_id", "") for row in target.analyses.rows
        if (index := _count(row.get("analysis_index"))) is not None
    }


def _imputed_without_eaf(_target: Target, block: Block) -> np.ndarray:
    """Per Analysis, its imputed cells that store no frequency: none can be judged against
    the floor, and a 0.4.0 imputed cell stores the panel's (`completion.reference_eaf`)."""
    if block.imputed is None:
        return np.zeros(block.n_analyses, dtype=np.int64)
    imputed = block.imputed == 1
    return block.per_analysis(imputed if block.eaf is None else imputed & np.isnan(block.eaf))


def _judge_imputed_eaf(target: Target, total: np.ndarray) -> Iterator[str]:
    """An imputed cell of a 0.4.0 completion stores the panel's frequency (#565 fix round 1):
    one with no EAF passes no floor it was never judged by."""
    counts = np.zeros(_n_analyses(target), dtype=np.int64) + total
    ids = _analysis_ids(target)
    for at in np.flatnonzero(counts).tolist():
        yield (
            f"analysis {ids.get(at, str(at))!r} has {int(counts[at])} imputed cell(s) in "
            f"{_mask_label(target)} with no EAF, so none can be judged against its "
            f"{COMPLETION_OBSERVED_MAF_FLOOR}; a 0.4.0 completion stores the panel's frequency "
            "at each cell it fills (spec §12.2)"
        )


def _on_panel_missing(_target: Target, block: Block) -> np.ndarray:
    """Per Analysis, the cells a grid holds missing on a panel row."""
    if block.on_panel is None:
        return np.zeros(block.n_analyses, dtype=np.int64)
    return block.per_analysis(block.z_missing & (block.on_panel[:, None] == 1))


def _judge_failed_total(target: Target, total: np.ndarray) -> Iterator[str]:
    """A 0.4.0 Dense completion's `n_missing_imputation_failed` counts the on-panel cells it
    left missing, less the targets it skipped below a floor, which `analyses.tsv` counts
    apart (#565 fix round 1, spec §12.2), and less at most the cells it left out for their
    SE (#338), which are missing too and may sit on a panel row. A record that counts a
    skip as a failure as well holds more failures than the planes can."""
    completion = _panel_record(target)
    failed = completion.get("n_missing_imputation_failed")
    if not isinstance(failed, int) or not is_count(failed):
        yield f"provenance.completion.n_missing_imputation_failed is {failed!r}, not a count"
        return
    n = _n_analyses(target)
    declared, problems = _declared_totals(
        target.store.analyses_path, n, COMPLETION_N_BELOW_FLOOR_TOTAL
    )
    if problems:  # `completion.below_floor_total` reports them
        return
    try:
        left = int(LeftOut.from_provenance(completion, n).total.sum())
    except ValueError as error:
        yield str(error)
        return
    missing, skipped = int(np.sum(total)), sum(count for _row, _at, count in declared)
    if not missing - skipped - left <= failed <= missing - skipped:
        yield (
            f"provenance.completion.n_missing_imputation_failed={failed} but the planes hold "
            f"{missing} on-panel missing cell(s), {skipped} of them skipped below an "
            f"Analysis's observed MAF floor ({COMPLETION_N_BELOW_FLOOR_TOTAL}) and at most "
            f"{left} left out for their SE: a skipped target is no failed imputation"
        )


def below_floor_total(target: Target) -> Iterator[str]:
    """Each Analysis's `completion_n_below_floor_total` counts the targets it skipped once
    (#565, spec §12), less the skipped cells a Hybrid's crossover filled with an observation
    (`crossover_overwritten.n_below_floor`). Where one block's row holds every skip it is
    that row's less those, exactly; where rows overlap, at most their sum less those, and at
    least the largest row's less those, as a target one block skipped is skipped (#565 fix
    round 2)."""
    n = _n_analyses(target)
    try:
        totals, row_counts, largest = _quality_totals(target)
    except ValueError as error:
        yield str(error)
        return
    overwritten, problems = _crossover_skips(target, n)
    yield from problems
    path = target.store.analyses_path
    if COMPLETION_N_BELOW_FLOOR_TOTAL not in target.analyses.fieldnames:
        yield (
            f"{path.name} records no {COMPLETION_N_BELOW_FLOOR_TOTAL}: a 0.4.0 completion "
            "counts the targets it skipped below each Analysis's observed MAF floor"
        )
        return
    declared, problems = _declared_totals(path, n, COMPLETION_N_BELOW_FLOOR_TOTAL)
    yield from problems
    for row, at, count in declared:
        less = int(overwritten[at])
        high = int(totals[2, at]) - less
        low = high if row_counts[at] == 1 else int(largest[at]) - less
        if not low <= count <= high:
            yield (
                f"analysis {row.get('analysis_id', '')!r} declares "
                f"{COMPLETION_N_BELOW_FLOOR_TOTAL}={count} but its {int(row_counts[at])} "
                f"completion_quality row(s) count {int(totals[2, at])} skipped attempt(s), "
                f"the most in one {int(largest[at])}"
                + (f", {less} of its skipped cells overwritten by an observation"
                   if less else "")
                + (", so it must equal that less those" if low == high else "")
            )


CHECKS: tuple[Rule, ...] = (
    Check(name=MASK, kinds=Kind.GRID | Kind.CSR, when=completed, after=(REQUIRED,), run=mask),
    Check(
        name="completion.one_mask", kinds=Kind.GRID | Kind.CSR, when=completed,
        after=(REQUIRED,), run=one_mask,
    ),
    Check(
        name="completion.r2_pred_dtype", kinds=Kind.GRID | Kind.CSR, when=completed,
        after=(REQUIRED,), run=r2_pred_dtype,
    ),
    Check(
        name="completion.score_required", kinds=Kind.GRID | Kind.CSR, when=_scored_component,
        after=(REQUIRED,), run=score_required,
    ),
    Check(
        name="completion.ld_panel", kinds=Kind.RELEASE, when=release_completed,
        after=(REQUIRED,), run=panel_consistent,
    ),
    Check(
        name="completion.ld_panel_genome", kinds=Kind.RELEASE, when=release_completed,
        after=(REQUIRED,), run=panel_genome,
    ),
    Check(
        name="completion.not_imputed", kinds=Kind.RELEASE, when=release_completed,
        after=(REQUIRED,), run=not_imputed,
    ),
    Check(
        name="completion.ld_panel_unrecorded", kinds=Kind.RELEASE, when=release_completed,
        after=(REQUIRED,), severity=Severity.WARNING, run=panel_unrecorded,
    ),
)

#: The value rules about the mask, in the order they have always reported.
RULES: tuple[Rule, ...] = (
    # Admission's cell guard refuses a flag neither 0 nor 1; no row's Reason names it.
    value_fold(
        "completion.mask_binary", Tally(), tally, _judge_binary, when=completed, witnesses=()
    ),
    # A fill whose code is 0 is dropped before it is stored.
    value_fold(
        "completion.r2_pred_code_zero", 0, _code_zero_cells, _judge_code_zero,
        when=_carries_r2_pred,
    ),
    # Completion admits an imputed cell only with a finite Z and a finite, positive SE.
    value_fold(
        "completion.imputed_present",
        Tally(),
        tally,
        _judge_present,
        when=_carries_imputed,
        witnesses=("z_nonfinite", "se_unusable"),
    ),
    value_fold(
        "completion.r2_pred_present",
        Tally(),
        tally,
        _judge_r2_present,
        when=_carries_r2_pred,
        witnesses=("z_nonfinite", "se_unusable"),
    ),
    value_fold(
        "completion.off_panel",
        0,
        _off_panel_imputed,
        _judge_off_panel,
        when=completed,
        kinds=Kind.GRID,
    ),
    value_fold(
        "completion.declaration",
        np.zeros((), dtype=np.int64),
        _imputed_per_analysis,
        _judge_declaration,
        when=completed,
    ),
    value_fold(
        "completion.imputed_total",
        np.zeros((), dtype=np.int64),
        _imputed_per_analysis,
        _judge_imputed_total,
        when=completed,
    ),
    # An error from 0.4.0 on, a warning before: the published 0.3.0 records are stale and
    # nothing rewrites them (#545, #367).
    FoldByFormat(
        name="completion.recorded_total",
        deviation_lowers=False,
        owed_from=is_0_4_0,
        kinds=VALUE_KINDS,
        after=VALUES_AFTER,
        when=completed,
        scan=ASSOCIATIONS,
        zero=np.zeros((), dtype=np.int64),
        measure=_imputed_per_analysis,
        judge=_judge_recorded_total,
    ),
    value_fold(
        "completion.missing_total",
        np.zeros((), dtype=np.int64),
        _missing_cells,
        _judge_missing_total,
        when=completed,
    ),
    value_fold(
        "completion.below_floor",
        np.zeros((), dtype=np.int64),
        _below_floor_imputed,
        _judge_below_floor,
        when=_scored_component,
    ),
    value_fold(
        "completion.imputed_eaf",
        np.zeros((), dtype=np.int64),
        _imputed_without_eaf,
        _judge_imputed_eaf,
        when=_scored_component,
    ),
    value_fold(
        "completion.failed_total",
        np.zeros((), dtype=np.int64),
        _on_panel_missing,
        _judge_failed_total,
        when=_scored_component,
        kinds=Kind.GRID,
    ),
    value_fold(
        "completion.quality_counts",
        np.zeros((), dtype=np.int64),
        _quality_cells,
        _judge_quality_counts,
        when=completed,
    ),
)


def _n_analyses(target: Target) -> int:
    """The Analyses a quality row may describe: `analyses.tsv`'s, or the segments'."""
    if target.kind is Kind.CSR:
        return len(sequence_offsets(target)) - 1
    return grid_counts(target)[1]


def quality_table(target: Target) -> Iterator[str]:
    """A completed component's `completion_quality` table, against its Analyses and the
    columns its format writes."""
    errors: list[str] = []
    with ReleaseIndex(target.store.path) as index:
        _validate_completion_quality_table(
            index, _n_analyses(target), errors, floored=_scored_component(target)
        )
    yield from errors


def n_missing_column(target: Target) -> Iterator[str]:
    """`analyses.tsv` says how many of each Analysis's cells completion gained and left
    missing: it carries both totals, the one place an absent column is reported (the
    rules judging each total skip a table without it, #362)."""
    columns = set(read_analyses(target.store.analyses_path).fieldnames)
    for column in ("completion_n_imputed_total", "completion_n_missing_total"):
        if column not in columns:
            yield f"analyses.tsv is missing {column} for a reference-completed store"


def _validate_completion_quality_table(
    index: ReleaseIndex, n_analyses: int, errors: list[str], *, floored: bool
) -> None:
    """Seam: the completion_quality table exists, is complete, and is in range.

    ``completion_quality.analysis_index`` is a positional reference into
    analyses.tsv, not a SQL foreign key (ADR 0030 consequences) -- this is the
    validator rule that decision says must stand in for the database engine's
    constraint, and it is shared by Dense and Ragged Reference-Completed
    stores so a quality row can never describe an Analysis that does not exist.
    A 0.4.0 (``floored``) table also counts each row's skipped targets (#565): one
    without the column is refused, never read as a table that skipped none.
    """
    if "completion_quality" not in index.names(tables_only=True):
        errors.append(
            "index.sqlite is missing the completion_quality table for a reference-completed store"
        )
        return
    cols = index.completion_quality_columns()
    required = COMPLETION_QUALITY_COLUMNS | ({N_BELOW_FLOOR} if floored else set())
    missing_cols = required - cols
    if missing_cols:
        errors.append(
            f"completion_quality table is missing columns: {', '.join(sorted(missing_cols))}"
        )
        return
    out_of_range = index.completion_quality_rows_outside(n_analyses)
    if out_of_range:
        errors.append(
            f"completion_quality has {out_of_range} row(s) with analysis_index "
            f"outside analyses.tsv's range [0, {n_analyses})"
        )
    _validate_audit_columns(index, cols, errors)


def _validate_audit_columns(index: ReleaseIndex, cols: set[str], errors: list[str]) -> None:
    """A table with #587's audit columns holds both, and each row's agree with its counts:
    a release completed before #587 has neither, and is not judged by them."""
    audit = {N_OBSERVED, R2_PRED_SCORING}
    if not audit & cols:
        return
    if not audit <= cols:
        errors.append(
            f"completion_quality has {', '.join(sorted(audit & cols))} without "
            f"{', '.join(sorted(audit - cols))}: a 0.4.0 completion writes both (#587)"
        )
        return
    methods = tuple(SCORING_METHODS.values())
    for fault, count in index.completion_quality_audit_faults(methods).items():
        if count:
            errors.append(
                f"completion_quality has {count} row(s) with {fault} (spec §12.2; "
                f"a scoring method is one of {', '.join(methods)}, NULL where none scored)"
            )


#: The rules about the metadata completion writes beside the mask.
METADATA_RULES: tuple[Rule, ...] = (
    Check(
        name="completion.quality_table",
        kinds=VALUE_KINDS,
        when=completed,
        after=(REQUIRED,),
        run=quality_table,
    ),
    Check(
        name="completion.below_floor_total",
        kinds=VALUE_KINDS,
        when=_scored_component,
        after=(REQUIRED, "analyses.readable"),
        run=below_floor_total,
    ),
    Check(
        name="completion.n_missing_column",
        kinds=VALUE_KINDS,
        when=completed,
        after=(REQUIRED, "analyses.readable"),
        run=n_missing_column,
    ),
)
