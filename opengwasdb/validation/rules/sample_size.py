"""Rules about the optional per-association sample-size plane (ADR 0067, ADR 0074).

Every rule here is one way the `n` plane could read as a plausible sample size
while being wrong: a length out of step with the sequence, so every later cell is
another association's N; a code that is neither a count nor the missing code; a
plane that holds no N at all, which reads exactly like a source without one; an
Analysis whose `sample_size_scope` claims one N describes all its associations
while the plane holds a different one per association; and an imputed row holding a
size, which would read as the N its fill was measured at (spec §15.1). A plane the plan does not
declare, or one it declares and the component lacks, is `encoding.n`'s.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field

import numpy as np

from opengwasdb.model.enums import SampleSizeScope
from opengwasdb.store_reader.analyses import read_analyses
from opengwasdb.store_reader.arrays import array_length
from opengwasdb.store_reader.encoding.plan import N_MAX, N_MISSING
from opengwasdb.validation.rule import Check, Fold, Kind, Rule, Target
from opengwasdb.validation.rules.associations import VALUES_AFTER
from opengwasdb.validation.rules.csr import ARRAYS, is_overflow, is_ragged
from opengwasdb.validation.scans import ASSOCIATIONS, Block, sequence_offsets

#: The rule the plane's values are read after: one code per association.
LENGTH = "sample_size.length"


def holds_plane(target: Target) -> bool:
    """Whether a Ragged release, or a Hybrid's Ragged Overflow (ADR 0117), declares and
    carries an `n` plane."""
    return (
        (is_ragged(target) or is_overflow(target))
        and target.encoding.n is not None
        and "n" in target.group
    )


def length(target: Target) -> Iterator[str]:
    """The plane holds one code per association the offsets bound."""
    n_assoc = int(sequence_offsets(target)[-1])
    held = array_length(target.group["n"])
    if held != n_assoc:
        yield f"data.zarr/ragged/n has {held} entries but offsets imply {n_assoc}"


@dataclass(frozen=True)
class Held:
    """Each Analysis's cells holding an N, and the cells holding nonsense."""

    per_analysis: np.ndarray = field(default_factory=lambda: np.zeros((), dtype=np.int64))
    n_invalid: int = 0
    first_invalid: int | None = None

    def __add__(self, other: Held) -> Held:
        first = self.first_invalid if self.first_invalid is not None else other.first_invalid
        return Held(self.per_analysis + other.per_analysis, self.n_invalid + other.n_invalid, first)


def invalid_codes(codes: np.ndarray) -> np.ndarray:
    """The cells of ``codes`` that are neither a sample size (1 to `N_MAX`) nor the missing
    code: the Ragged plane's and the Dense grid's one rule (ADR 0067, ADR 0117)."""
    return np.asarray((codes < 1) | ((codes > N_MAX) & (codes != N_MISSING)), dtype=bool)


def _held(_target: Target, block: Block) -> Held:
    codes = block.n_codes
    if codes is None:
        return Held()
    invalid = invalid_codes(codes)
    n_invalid = int(np.count_nonzero(invalid))
    first = block.offset + int(np.argmax(invalid)) if n_invalid else None
    return Held(block.per_analysis(~invalid & (codes != N_MISSING)), n_invalid, first)


def _judge_codes(target: Target, total: Held) -> Iterator[str]:
    """Every code is a sample size or the missing code, and some cell holds a size: of a
    Ragged release's plane. A Hybrid's Overflow may hold none, where every flagged
    Analysis's N is on its Dense Component's panel, which `dense_sample_size.codes`
    judges with the Overflow's (ADR 0117)."""
    if total.n_invalid:
        yield (
            f"data.zarr/ragged/n holds {total.n_invalid} cell(s) that are neither a sample "
            f"size from 1 to {N_MAX} nor the missing code {N_MISSING} (first at flat "
            f"position {total.first_invalid})"
        )
    if is_ragged(target) and int(sequence_offsets(target)[-1]) and not total.per_analysis.any():
        yield (
            "data.zarr/ragged/n holds no sample size at all; a plane of missing cells "
            "reads exactly like a release without one, and no build writes it (ADR 0067)"
        )


def _judge_scope(target: Target, total: Held) -> Iterator[str]:
    """An Analysis holding per-association N declares `variant_level` scope.

    The converse is not required: `variant_level` with no stored N says the N
    varies by variant and the release does not hold it, which is true of every
    Analysis whose pairs the table omitted.
    """
    held = np.zeros(len(sequence_offsets(target)) - 1, dtype=np.int64) + total.per_analysis
    for row in read_analyses(target.store.analyses_path).rows:
        index = int(row["analysis_index"])
        if index >= len(held) or held[index] == 0:
            continue
        scope = row.get("sample_size_scope", "")
        if scope != SampleSizeScope.VARIANT_LEVEL.value:
            yield (
                f"analysis {row.get('analysis_id', '')!r} holds a per-association N for "
                f"{int(held[index])} association(s) but declares sample_size_scope="
                f"{scope!r}; per-association sample sizes are "
                f"{SampleSizeScope.VARIANT_LEVEL.value} (ADR 0067)"
            )


#: The length rule, which the folds below read after.
CHECKS: tuple[Rule, ...] = (
    Check(name=LENGTH, kinds=Kind.CSR, when=holds_plane, after=(ARRAYS,), run=length),
)


def _imputed_with_n(_target: Target, block: Block) -> Held:
    """The imputed cells whose `n` is not the missing code, and the first one's position."""
    codes, imputed = block.n_codes, block.imputed
    if codes is None or imputed is None:
        return Held()
    held = (np.asarray(imputed) != 0) & (codes != N_MISSING)
    count = int(np.count_nonzero(held))
    first = block.offset + int(np.argmax(held)) if count else None
    return Held(n_invalid=count, first_invalid=first)


def _judge_imputed_missing(_target: Target, total: Held) -> Iterator[str]:
    """An imputed row holds no N of its own (spec §15.1, epic #556): its `n` is the missing
    code, and a sample size there would read as the N its fill was measured at."""
    if total.n_invalid:
        yield (
            f"data.zarr/ragged/n holds a sample size at {total.n_invalid} imputed row(s), "
            f"which hold the missing code {N_MISSING}: an imputed row has no N of its own "
            f"(first at flat position {total.first_invalid}; spec §15.1)"
        )


def _value_rule(
    name: str, judge: Callable[[Target, Held], Iterable[str]],
    measure: Callable[[Target, Block], Held] = _held,
) -> Fold[Block, Held]:
    return Fold(
        name=name,
        kinds=Kind.CSR,
        when=holds_plane,
        after=(*VALUES_AFTER, LENGTH),
        scan=ASSOCIATIONS,
        zero=Held(),
        measure=measure,
        judge=judge,
    )


#: The value rules, which share the plane's one read.
RULES: tuple[Rule, ...] = (
    _value_rule("sample_size.codes", _judge_codes),
    _value_rule("sample_size.scope", _judge_scope),
    _value_rule("sample_size.imputed_missing", _judge_imputed_missing, _imputed_with_n),
)
