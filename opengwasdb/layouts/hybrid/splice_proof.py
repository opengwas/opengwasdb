"""Splice's proof (ADR 0112 §8b): the spliced axis held to SOURCE's and the Increment's, the
cell proof of every kept and added Analysis, Rho, the §7 names, the dropped-id and
pruned-ALID probes, and the answer proof. `splice.py` runs it before it publishes, and
`--prove-only` runs it again on a release a splice wrote; it reads both releases and
writes nothing.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterator, Mapping
from collections.abc import Set as AbstractSet
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from opengwasdb.admission.membership import AdmissionMembershipError, read_membership_counts
from opengwasdb.encoding.codec import (
    StoreCodec,
    coded_cells_differ,
    decoded_se_differs,
    exception_values,
    float16_se_spacing,
)
from opengwasdb.layouts.hybrid.increment import BUILD_INPUTS, PinError, require_splice_formats
from opengwasdb.layouts.hybrid.splice import (
    IndexMap,
    SpliceError,
    SplicePlan,
    SpliceProofError,
    _added_pairs,
    kept_pairs,
    spliced_spaces,
)
from opengwasdb.layouts.hybrid.splice_cpra import cpra_union_rows
from opengwasdb.layouts.hybrid.splice_n import prove_grid
from opengwasdb.layouts.hybrid.splice_reference_n import filled_value
from opengwasdb.model.analyses import COMPLETION_REFERENCE_N
from opengwasdb.store.arrays import SE_EXACT, mask_plane, observed_cells
from opengwasdb.store.collisions import COLLISIONS, CollisionRecord, CollisionRecordError, recorded
from opengwasdb.store.open import open_store
from opengwasdb.store_reader.analyses import UnknownAnalysisError, read_analyses
from opengwasdb.store_reader.arrays import inner_chunk_of
from opengwasdb.store_reader.format import CPRA_FORMAT_VERSION, UnsupportedFormatVersion
from opengwasdb.store_reader.guard import CellSpaces, ReleaseIdentity
from opengwasdb.store_reader.hybrid import dense_to_shared_path
from opengwasdb.store_reader.manifest import release_spaces
from opengwasdb.store_reader.release import release_arrays
from opengwasdb.variants.axis import alid_record

log = logging.getLogger(__name__)

# ── the proof (§8b) ───────────────────────────────────────────────────────────


def prove_splice(plan: SplicePlan, staged: Path, identity: ReleaseIdentity) -> dict[str, Any]:
    """The splice proof (§8b): the spliced axis held to SOURCE's first (`_require_axis`),
    then the cell proof, the dropped-id and pruned-ALID probes, and the answer proof;
    raises `SpliceProofError` naming every difference of them all. `identity` is the
    spliced release's, as splice minted it. Returns the counts."""
    _require_axis(plan, staged, identity)
    found = list(_prove_names(plan, staged))
    found.extend(_prove_admission(plan, staged))
    cells = _prove_dense(plan, staged, found)
    found.extend(_prove_overflow(plan, staged, spliced_spaces(identity)))
    if plan.add is not None:
        cells += _prove_added_dense(plan, staged, found)
        found.extend(_prove_added_overflow(plan, staged, spliced_spaces(identity)))
    found.extend(_prove_rho(plan, staged))
    found.extend(_probe_dropped_and_pruned(plan, staged))
    answers, differences = _answer_proof(plan, staged, identity)
    found.extend(differences)
    _refuse_differences(found)
    return {
        "kept_analyses": plan.n_kept,
        "added_analyses": len(plan.added_ids),
        "dense_cells": cells,
        "refused_ids": list(plan.dropped_only),
        "pruned_variants_absent": len(plan.removed_alids),
        "answer_proof": answers,
    }


def _prove_admission(plan: SplicePlan, staged: Path) -> Iterator[str]:
    if plan.admission is None:
        return
    try:
        actual = read_membership_counts(open_store(staged), plan.new_ids)
    except AdmissionMembershipError as exc:
        yield str(exc)
        return
    if (actual.totals, actual.rows) != (plan.admission.totals, plan.admission.rows):
        yield "Admission counts differ from the planned Analysis membership"


def _refuse_differences(found: list[str]) -> None:
    if found:
        raise SpliceProofError(
            f"the spliced release differs from its source under the maps in {len(found)} "
            f"place(s); first: {found[0]}", found,
        )


def _probe_dropped_and_pruned(plan: SplicePlan, staged: Path) -> Iterator[str]:
    """Each dropped id refused as unknown, never answered empty; each pruned ALID absent
    from the spliced axis, in one vectorised lookup (§8b)."""
    refused = _refused_analysis_ids(staged, plan.dropped_only)
    yield from (f"{aid}: answered, not refused" for aid in plan.dropped_only
                if aid not in refused)
    present = _present_alids(staged, list(plan.removed_alids))
    yield from (f"{alid}: pruned, but present" for alid in present)


def _refused_analysis_ids(path: Path, analysis_ids: tuple[str, ...]) -> set[str]:
    """IDs that both the Analysis and Top-Hit Queries refuse as unknown (§8b)."""
    refused = set()
    with open_store(path).query() as query:
        for analysis_id in analysis_ids:
            asks = (
                lambda aid=analysis_id: query.analysis(aid),
                lambda aid=analysis_id: query.top_hits(analysis_id=aid),
            )
            if all(_refused_as_unknown(ask) for ask in asks):
                refused.add(analysis_id)
    return refused


def _refused_as_unknown(ask: Callable[[], object]) -> bool:
    try:
        ask()
    except UnknownAnalysisError:
        return True
    return False


def _present_alids(path: Path, alids: list[str]) -> list[str]:
    """ALIDs still on the shared Variant Axis, whether or not they have associations."""
    with closing(open_store(path).variant_axis(aliases=False)) as axis:
        rows = axis.alid_index.search(alids) if alids else np.empty(0, dtype=np.int64)
    return [alid for alid, row in zip(alids, rows, strict=True) if row >= 0]


#: Pruned ALIDs asked as PheWAS questions, in a deterministic spread (§8b).
PRUNED_ASKED = 20


def answer_reference(plan: SplicePlan, identity: ReleaseIdentity) -> Any:
    """SOURCE's own question set (`ogquery.digests.reference_of`), its index maps put
    through the splice's (§8b): each kept `analysis_id` at its `analysis_map` image and
    each kept ALID at its `shared_map` image, in the spliced release's spaces. A dropped id
    is not among the spread's (the probes refuse it), and a spread of the pruned ALIDs joins
    the ALID probes, which SOURCE projected and the spliced release must both answer empty."""
    from dataclasses import replace

    from opengwasdb.query import query_store
    from opengwasdb.store.query_digests import reference_of

    with query_store(plan.source) as q:
        own = reference_of(q)
    dropped = set(plan.dropped)
    spaces = spliced_spaces(identity)
    return replace(
        own,
        analyses=_through(own.analyses, plan.analysis_map),
        variants=_through(own.variants, plan.shared_map),
        ids=[a for a in own.ids if a not in dropped],
        probed=[*own.probed, *(alid for alid in _pruned_spread(plan) if alid not in own.probed)],
        variant_space=spaces.variant,
        analysis_space=spaces.analysis,
    )


def _through(indices: Mapping[str, int], index_map: IndexMap) -> dict[str, int]:
    """Each key's index put through `index_map`, the keys it leaves out dropped."""
    mapped = index_map.old_to_new
    return {key: int(mapped[i]) for key, i in indices.items() if mapped[i] >= 0}


def _pruned_spread(plan: Any) -> list[str]:
    """`PRUNED_ASKED` of the pruned ALIDs at positions spread evenly over the whole list,
    both ends included, in order; all of them where there are no more."""
    return _spread_of(list(plan.removed_alids))


def _spread_of(alids: list[str]) -> list[str]:
    """`PRUNED_ASKED` of `alids` at positions spread evenly over the whole list, both
    ends included, in order: the pruned ALIDs a drop asks, the new ones an add asks."""
    if not alids:
        return []
    at = np.unique(np.linspace(0, len(alids) - 1, min(len(alids), PRUNED_ASKED)).round())
    return [alids[int(i)] for i in at]


def _answer_proof(
    plan: SplicePlan, staged: Path, identity: ReleaseIdentity
) -> tuple[dict[str, Any], list[str]]:
    """The answer proof (§8b, part 2), on an axis `_require_axis` has held to SOURCE's:
    SOURCE and the spliced release asked SOURCE's question set, each answer projected
    before any limit (`ogquery.digests.projected_arrays`) and compared as decoded arrays
    (`array_differences`). Exactly, `eaf` included: no encoding plan is re-derived, so
    every kept code is carried byte for byte (ADR 0112 §13). Names apart: a kept variant's
    must be SOURCE's except at the rows the merge listed, in the state it listed (§7). The
    Clump counts are left to validation. An add's Analyses are asked the Increment's
    questions (`_added_answer_proof`). Its counts, and every difference."""
    from opengwasdb.query import query_store
    from opengwasdb.store.query_digests import array_differences, projected_arrays

    reference = answer_reference(plan, identity)
    want = projected_arrays(plan.source, reference, query=query_store)
    got = projected_arrays(staged, reference, query=query_store)
    dropped_n = _set_aside_dropped_n(plan, staged, want, got)
    dropped_n += _set_aside_filled_reference_n(plan, want, got)
    differences = [d for d in array_differences(want, got) if not d.startswith("names/")]
    differences += dropped_n + _name_differences(want, got, plan)
    asked = sum(len(answers) for section, answers in want.items() if section != "names")
    counts: dict[str, Any] = {
        "questions": asked,
        "differences": len(differences),
        "pruned_alids_asked": len(set(reference.probed) & set(plan.removed_alids)),
    }
    if plan.add is not None:
        counts["added"], added = _added_answer_proof(plan, staged, identity)
        differences += added
        counts["differences"] = len(differences)
    return counts, differences


def _set_aside_dropped_n(
    plan: SplicePlan, staged: Path, want: dict[str, dict[str, Any]],
    got: Mapping[str, Mapping[str, Any]],
) -> list[str]:
    """Where SOURCE keeps per-variant N and the spliced release, every Analysis keeping it
    dropped, keeps none (#587), the spliced answers have no `n`: a release declaring no N
    has no such key (ADR 0117, ogquery's facade). Each SOURCE answer's `n` is then proved
    to be its row's Analysis's `sample_size`, which `analyses.tsv` still holds, and set
    aside with its `n_basis`, which must be `analysis_level`; a row answering any other N is
    a difference. Anything else is left as it is."""
    if not _dropped_every_n(plan, staged):
        return []
    sizes = np.array([_sample_size(row) for row in read_analyses(
        plan.source / "analyses.tsv").rows], dtype=np.float64)
    found = []
    for section, answers in want.items():
        for question, arrays in list(answers.items()):
            if _answers_n_only_in_source(arrays, got.get(section, {}).get(question)):
                found += _set_aside_n(answers, question, sizes, section)
    return found


def _set_aside_n(
    answers: dict[str, Any], question: str, sizes: np.ndarray, section: str
) -> list[str]:
    arrays = answers[question]
    answers[question] = {k: v for k, v in arrays.items() if k not in ("n", "n_basis")}
    if _n_is_sample_size(arrays, sizes):
        return []
    return [f"{section}/{question}/n: SOURCE answers a stored N the spliced release, "
            "keeping none, does not"]


def _set_aside_filled_reference_n(
    plan: SplicePlan, want: Mapping[str, Mapping[str, Any]],
    got: dict[str, dict[str, Any]],
) -> list[str]:
    """Where the splice filled `completion_reference_n` for a SOURCE that records none
    (`splice_reference_n`, #579), SOURCE's kept rows answer no such column and the spliced
    release's do: each is proved to be the value SOURCE's own row implies (`filled_value`:
    its `sample_size` where it was completed, else blank) and set aside. Any other value is
    a difference."""
    if plan.reference_n_fill is None:
        return []
    theirs = want["tables"]["analyses_table"]
    mine = got["tables"]["analyses_table"]
    held = mine.pop(COMPLETION_REFERENCE_N, None)
    if held is None:
        return [f"tables/analyses_table/{COMPLETION_REFERENCE_N}: the splice filled none"]
    return [
        f"tables/analyses_table/{COMPLETION_REFERENCE_N}: analysis_index {int(i)} holds "
        f"{value!r}, and SOURCE's row implies {filled_value(row)!r}"
        for i, value, row in zip(theirs["analysis_index"], held, _fill_rows(theirs), strict=True)
        if (value or "") != filled_value(row)
    ]


def _fill_rows(table: Mapping[str, Any]) -> list[dict[str, str]]:
    """SOURCE's answered `analyses_table` as the rows `filled_value` reads."""
    return [
        {"completed_against": completed or "", "sample_size": "" if size is None else str(size)}
        for completed, size in zip(table["completed_against"], table["sample_size"], strict=True)
    ]


def _dropped_every_n(plan: SplicePlan, staged: Path) -> bool:
    return (open_store(plan.source).manifest.encoding.n is not None
            and open_store(staged).manifest.encoding.n is None)


def _answers_n_only_in_source(arrays: Any, theirs: Any) -> bool:
    return (isinstance(arrays, Mapping) and isinstance(theirs, Mapping)
            and "n" in arrays and "n" not in theirs)


def _n_is_sample_size(arrays: Mapping[str, Any], sizes: np.ndarray) -> bool:
    rows = np.asarray(arrays["analysis_index"], dtype=np.int64)
    basis = np.asarray(arrays.get("n_basis", np.full(len(rows), "analysis_level")))
    return np.array_equal(np.asarray(arrays["n"], dtype=np.float64), sizes[rows],
                          equal_nan=True) and bool(np.all(basis == "analysis_level"))


def _sample_size(row: Mapping[str, str]) -> float:
    value = row.get("sample_size", "")
    return float(value) if value not in ("", None) else float("nan")


def _name_differences(
    want: Mapping[str, Any], got: Mapping[str, Any], plan: SplicePlan
) -> list[str]:
    """Each asked variant whose name or `source_alid` is not SOURCE's, unless the merge
    listed that change and the spliced release holds what it listed (§7, §8b)."""
    listed = {(change["alid"], change["field"]): change["after"] for change in plan.name_changes}
    found: list[str] = []
    for key, columns in want.get("names", {}).items():
        section, name = key.split("/", 1)
        key_column = "cpra" if plan.source_format_version == CPRA_FORMAT_VERSION else "alid"
        alids = want[section][name].get(key_column)
        theirs = got.get("names", {}).get(key, {})
        for column, values in columns.items():
            found.extend(_column_names(key, column, alids, values, theirs.get(column), listed))
    return found


def _column_names(
    key: str, column: str, alids: Any, values: Any, held: Any,
    listed: Mapping[tuple[str, str], Any],
) -> list[str]:
    """One name column's rows that are not SOURCE's and that the merge did not list."""
    if not _comparable(alids, values, held):
        return [f"names/{key}/{column}: not comparable row for row"]
    if not len(values):
        return []
    return [
        f"names/{key}/{column}: {alid} is {after!r}, SOURCE's {before!r}, and the merge "
        "listed no such change"
        for alid, before, after in zip(alids, values, held, strict=True)
        if before != after and listed.get((alid, column), before) != after
    ]


def _comparable(alids: Any, values: Any, held: Any) -> bool:
    """Whether a name column can be held to SOURCE's row for row: as long, and keyed by
    ALID wherever it has a row."""
    return held is not None and len(held) == len(values) and (alids is not None
                                                              or not len(values))


def _added_answer_proof(
    plan: SplicePlan, staged: Path, identity: ReleaseIdentity
) -> tuple[dict[str, Any], list[str]]:
    """The added and replaced Analyses asked the Increment's question set, every added id
    and a spread of the new variants among them, projected into the spliced numbering:
    the spliced release must answer as the Increment does, `eaf` within half the
    release's step in logit (§5, D2), and, in an `int8_residual` release, `se` (and
    `beta`, ``z * se``) within half its `se` step in log plus the `float16` rounding the
    Increment's own answer holds (`_se_held`, ruling 10); never as SOURCE did. Names are
    judged by the merge (§7), not here. The `eaf` tolerance is
    ogquery 0.8's `eaf_logit_tolerance`, the Increment's `eaf` being exact; `eaf_tolerance`
    is in frequency units, and is never given a logit bound (ADR 0112 §13)."""
    from opengwasdb.query import query_store
    from opengwasdb.store.query_digests import array_differences, projected_arrays

    reference = _added_reference(plan, identity)
    assert plan.add is not None
    want = projected_arrays(plan.add.path, reference, query=query_store)
    got = _se_held(want, projected_arrays(staged, reference, query=query_store),
                   _se_half_step(plan.source),
                   StoreCodec(open_store(plan.add.path).manifest.encoding))
    delta, rho = _half_step(plan.source), max(_rounding(want), _rounding(got))
    differences = [
        f"added: {d}" for d in array_differences(want, got, eaf_logit_tolerance=delta + rho)
        if not d.startswith(_NOT_THE_INCREMENTS)
    ]
    asked = sum(len(answers) for section, answers in want.items() if section != "names")
    return {"questions": asked, "differences": len(differences), "eaf_delta": delta,
            "eaf_rounding": rho, "se_half_step": _se_half_step(plan.source),
            "new_alids_asked": len(set(reference.probed) & set(plan.added_alids))}, differences


def _se_held(
    want: Mapping[str, Any], got: Mapping[str, Any], half: float, increment: StoreCodec
) -> dict[str, Any]:
    """`got`, each answer's `se` and `beta` the Increment's (`want`'s) wherever they hold
    it within the residual plane's bound (`codec.decoded_se_differs`; `beta`, ``z * se``,
    with its own `float32` rounding as well) and `z` is the Increment's exactly: so
    `array_differences` reports an SE, or a `beta`, past the bound, and nothing within it.
    `got` as it is where the plane is exact (`half` 0)."""
    if not half:
        return dict(got)
    return {section: questions if section == "names" or not isinstance(questions, Mapping)
            else {name: _se_answer(want.get(section, {}).get(name), answer, half, increment)
                  for name, answer in questions.items()}
            for section, questions in got.items()}


def _se_answer(theirs: Any, mine: Any, half: float, increment: StoreCodec) -> Any:
    """One answer, its `se` and `beta` the Increment's where they hold them (`_se_held`)."""
    comparable = (isinstance(theirs, Mapping) and isinstance(mine, Mapping)
                  and {"z", "se", "beta"} <= set(theirs) & set(mine))
    if not comparable or not _bytes_equal(np.asarray(theirs["z"]), np.asarray(mine["z"])):
        return mine
    # The Increment answers from its `float16` plane, the rounding of the exact value the
    # splice coded from (`se_exact`, #355): its answer carries that rounding as well.
    bound = half + _float16_rounding(np.asarray(theirs["se"]), increment)
    held = _se_holds(np.asarray(theirs["se"]), np.asarray(mine["se"]), bound) and _beta_holds(
        np.asarray(theirs["beta"]), np.asarray(mine["beta"]), bound)
    return {**mine, "se": theirs["se"], "beta": theirs["beta"]} if held else mine


def _float16_rounding(values: np.ndarray, increment: StoreCodec) -> np.ndarray:
    """The most `float16` rounding moved each of these held `float16` values from what it
    rounded, in log: half the `float16` spacing at the held value, over the smallest value
    that rounds to it; 0 where there is none. `increment` is the Increment's codec, which
    owns the rounding (`StoreCodec.float16_se`)."""
    held = np.abs(np.asarray(values, dtype=np.float64))
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        half_spacing = float16_se_spacing(increment.float16_se(held)) / 2.0
        out: np.ndarray = np.log1p(half_spacing / (held - half_spacing))
    return np.where(np.isfinite(out) & (held > 0), out, 0.0)


def _beta_holds(exact: np.ndarray, decoded: np.ndarray, half: float | np.ndarray) -> bool:
    """`beta`, ``z * se``, within the SE's bound, plus `exact`'s own `float32` rounding,
    and of the same sign."""
    if exact.dtype.kind != "f" or not np.array_equal(np.sign(exact), np.sign(decoded),
                                                     equal_nan=True):
        return False
    size = np.abs(exact).astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        own = np.log1p(np.spacing(size).astype(np.float64) / size.astype(np.float64))
    return _se_holds(np.abs(exact), np.abs(decoded), half + np.nan_to_num(own, posinf=0.0))


def _se_holds(exact: np.ndarray, decoded: np.ndarray, half: float | np.ndarray) -> bool:
    return (exact.shape == decoded.shape and exact.dtype.kind == decoded.dtype.kind == "f"
            and not decoded_se_differs(exact, decoded, half).any())


def _bytes_equal(a: np.ndarray, b: np.ndarray) -> bool:
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def _rounding(answers: Mapping[str, Any]) -> float:
    """ρ: the largest rounding allowance of any `eaf` an answer decoded to `float32`, its
    own local spacing in logit (`codec.exact_eaf_allowance`). The answer proof's
    tolerance is D2's δ plus ρ: a decoded frequency is the coded logit rounded to
    `float32`, which the cell proof compares without rounding (§5, #522)."""
    from opengwasdb.encoding.codec import exact_eaf_allowance

    found = [0.0]
    for values in _answered_eaf(answers):
        allowance = exact_eaf_allowance(values)
        found.append(float(allowance.max()) if allowance.size else 0.0)
    return max(found)


def _answered_eaf(answers: Mapping[str, Any]) -> Iterator[np.ndarray]:
    """Every floating `eaf` array among projected answers."""
    for section, questions in answers.items():
        if section == "names" or not isinstance(questions, Mapping):
            continue
        for answer in questions.values():
            values = answer.get("eaf") if isinstance(answer, Mapping) else None
            if values is not None and np.asarray(values).dtype.kind == "f":
                yield np.asarray(values)


#: The answers an added Analysis's are not held to the Increment's in (§8b): names, which
#: the merge decides (§7); Rho, whose added pairs cross the two releases, so no Increment
#: answer exists, and are recomputed by the cell proof instead; and the Indexed Variant
#: Subsets, which the Increment does not carry, whose planes are re-keyed copies of the
#: proven grid that `validate`'s subset rules judge.
_NOT_THE_INCREMENTS = ("names/", "rho/", "indexed_subsets/")


def _added_reference(plan: SplicePlan, identity: ReleaseIdentity) -> Any:
    """The Increment's own question set (`reference_of`), its maps put through the
    splice's: each added id at `n_kept` plus its Increment index, each of its ALIDs at its
    image on the spliced axis, in the spliced release's spaces; every added id asked, and
    a spread of the new variants joining the ALID probes (§8b)."""
    from dataclasses import replace

    from opengwasdb.query import query_store
    from opengwasdb.store.query_digests import reference_of

    assert plan.add is not None and plan.increment_map is not None
    with query_store(plan.add.path) as q:
        own = reference_of(q)
    spaces = spliced_spaces(identity)
    spread = _spread_of(list(plan.added_alids))
    return replace(
        own,
        analyses={aid: plan.n_kept + int(i) for aid, i in own.analyses.items()},
        variants=_through(own.variants, IndexMap(plan.increment_map)),
        ids=list(plan.added_ids),
        probed=[*own.probed, *(alid for alid in spread if alid not in own.probed)],
        variant_space=spaces.variant,
        analysis_space=spaces.analysis,
    )


#: Shared-axis rows compared at a time by `_axis_differences`.
_AXIS_BATCH = 1_000_000


def _require_axis(plan: SplicePlan, staged: Path, identity: ReleaseIdentity) -> None:
    """Refuse, before anything opens the spliced release for a query, a shared axis that
    is not SOURCE's under `shared_map`, naming the first row that differs. The projection
    keeps only SOURCE's keys, so an ALID only the spliced axis holds, with no association,
    would otherwise answer no question and pass unseen; and a release whose axis and
    arrays disagree would be refused on open, masking which row (ADR 0112 §2, §13)."""
    if plan.source_format_version == CPRA_FORMAT_VERSION:
        source_dense = np.load(dense_to_shared_path(plan.source))
        spliced_dense = np.load(dense_to_shared_path(staged))
        if not np.array_equal(plan.shared_map.old_to_new[source_dense], spliced_dense):
            raise SpliceProofError("the spliced Dense Component map differs from SOURCE's",
                                   ["dense_to_shared: differs under shared_map"])
    found = _axis_difference(plan, staged, identity)
    if found is not None:
        raise SpliceProofError(
            f"the spliced release's shared axis is not SOURCE's under shared_map: {found}",
            [found],
        )


def _axis_difference(
    plan: SplicePlan, staged: Path, identity: ReleaseIdentity
) -> str | None:
    """The first row where the spliced axis's ALID is not its preimage's, SOURCE's under
    `shared_map` and, after an add, the Increment's under its map, or where either holds
    none; None where every row agrees. The length is the ALIDs the spliced sidecar holds,
    which must be the plan's; each release is read in its own space, `_AXIS_BATCH` rows at
    a time. The maps between them reach every spliced row (§2)."""
    spliced_space = spliced_spaces(identity).variant
    sides = [(plan.source, plan.shared_map.old_to_new, plan.source_spaces.variant)]
    if plan.add is not None and plan.increment_map is not None:
        sides.append((plan.add.path, plan.increment_map, release_spaces(plan.add.path).variant))
    with closing(open_store(staged).variant_axis(aliases=False)) as spliced:
        n_held, n_wanted = _sidecar_rows(spliced.alid_index, staged), plan.n_variants_after
        if n_held != n_wanted:
            return (f"shared axis: row {min(n_held, n_wanted)} is where they part: the spliced "
                    f"sidecar holds {n_held} ALIDs, the plan's axis {n_wanted}")
        for path, image, space in sides:
            found = _side_difference(spliced.alid_index, spliced_space, path, image, space)
            if found is not None:
                return found
    return None


def _side_difference(
    spliced: Any, spliced_space: Any, path: Path, image: np.ndarray, space: Any
) -> str | None:
    """The first of `path`'s rows whose image on the spliced axis holds another ALID."""
    held = np.flatnonzero(image >= 0)
    with closing(open_store(path).variant_axis(aliases=False)) as side:
        for lo in range(0, len(held), _AXIS_BATCH):
            rows = held[lo : lo + _AXIS_BATCH]
            want = list(side.alid_index.alids(rows, expect_space=space))
            got = list(spliced.alids(image[rows], expect_space=spliced_space))
            row = _first_misnamed(rows, got, want)
            if row is not None:
                return (f"shared axis: row {int(image[rows[row]])} is {got[row]!r}, "
                        f"{path.name}'s {want[row]!r} under its map")
    return None


def _sidecar_rows(index: Any, release: Path) -> int:
    """The ALIDs the release's 0.3.0 ALID sidecar holds; any other index is refused."""
    from opengwasdb.store_reader.alid_sidecar import AlidSidecar

    if not isinstance(index, AlidSidecar):
        raise SpliceError(f"{release}: its shared axis has no ALID sidecar to hold to SOURCE's")
    return int(index.n_rows)


def _first_misnamed(
    targets: np.ndarray, got: list[str | None], want: list[str | None]
) -> int | None:
    """The first position whose ALID `got` is not `want`'s, at SOURCE row `targets[i]`;
    a missing ALID on either side differs (`ogquery.hybrid.misnamed_panel_rows`)."""
    from opengwasdb.store_reader.hybrid import misnamed_panel_rows

    pairs = zip(np.asarray(targets).tolist(), want, strict=True)
    first = next(misnamed_panel_rows(np.asarray(targets), got, pairs), None)
    return None if first is None else int(first[0])


def prove_answers(plan: SplicePlan, staged: Path, identity: ReleaseIdentity) -> dict[str, Any]:
    """The answer proof alone (`_answer_proof`), on an axis held to SOURCE's first
    (`_require_axis`), refusing any difference."""
    _require_axis(plan, staged, identity)
    answers, differences = _answer_proof(plan, staged, identity)
    _refuse_differences(differences)
    return answers


def _decoded_planes(release: Path) -> dict[str, Any]:
    from ogquery.encoding.planes import DenseEafPlane, DenseSePlane, DenseZPlane

    store = open_store(release / "dense")
    group = release_arrays(release / "dense")
    encoding = store.manifest.encoding
    # `eaf` with or without a physical plane: an imputed cell reads the panel's EAF
    # (`eaf_reference`) either way, and that is an answer the splice must keep (§8b).
    mask = mask_plane(group) or "imputed"  # the stored mask: `r2_pred` from 0.4.0
    return {
        "z": DenseZPlane.open(group, encoding), "se": DenseSePlane.open(group, encoding),
        "eaf": DenseEafPlane.open(group, encoding), mask: group[mask],
    }


def _stored_mask(planes: Mapping[str, Any]) -> Any:
    """The stored imputed mask of `_decoded_planes`' planes: `imputed`, or `r2_pred`."""
    return planes[mask_plane(planes) or "imputed"]


def _prove_dense(plan: SplicePlan, staged: Path, found: list[str]) -> int:
    """Every kept column of every Dense plane decodes to the source's, band by band."""
    source, spliced = _decoded_planes(plan.source), _decoded_planes(staged)
    kept = plan.analysis_map.kept
    mask = _stored_mask(source)
    n_rows, rows = int(mask.shape[0]), int(mask.shards[0] or 1)
    cells = 0
    for r0 in range(0, n_rows, rows):
        r1 = min(r0 + rows, n_rows)
        for name in source:
            want = _band(source[name], r0, r1)[:, kept]
            got = _band(spliced[name], r0, r1)[:, : len(kept)]
            if not _same(want, got):
                found.append(f"Dense {name}, rows {r0}-{r1}: {_first_cell(want, got, plan)}")
        cells += (r1 - r0) * len(kept)
    found.extend(prove_grid(plan, staged))
    return cells


def _band(plane: Any, r0: int, r1: int) -> np.ndarray:
    return np.asarray(plane.band(r0, r1) if hasattr(plane, "band") else plane[r0:r1])


def _same(want: np.ndarray, got: np.ndarray) -> bool:
    return want.shape == got.shape and want.tobytes() == got.tobytes()


def _first_cell(want: np.ndarray, got: np.ndarray, plan: SplicePlan) -> str:
    """The first cell whose stored bytes differ, named by its Analysis and row."""
    if want.shape != got.shape or want.dtype != got.dtype:
        return f"shape {got.shape} {got.dtype}, the source's kept {want.shape} {want.dtype}"
    as_bits = f"u{want.dtype.itemsize}"
    row, col = (int(x) for x in np.argwhere(want.view(as_bits) != got.view(as_bits))[0])
    return (f"{plan.kept_ids[col]} at row {row}: {got[row, col]!r}, the source's "
            f"{want[row, col]!r}")


def _prove_overflow(plan: SplicePlan, staged: Path, spaces: CellSpaces) -> Iterator[str]:
    """Every kept Overflow segment reads as the source's, through the Store Reader's
    association reader, its variants through `shared_map`. An old index is read in
    SOURCE's spaces and its image in the spliced release's (`spaces`), so a reader of
    the wrong release refuses rather than answers (ogquery#13)."""
    from ogquery.associations.cells import Cells

    source, spliced = _overflow_reader(plan.source), _overflow_reader(staged)
    mapped = plan.shared_map.old_to_new
    for new, old in enumerate(plan.analysis_map.kept):
        want = source.read(Cells.analysis(int(old)), expect_spaces=plan.source_spaces)
        got = spliced.read(Cells.analysis(new), expect_spaces=spaces)
        aid = plan.analysis_ids[int(old)]
        vi = mapped[np.asarray(want.variant_index)].astype(np.asarray(got.variant_index).dtype)
        if not _same(vi, np.asarray(got.variant_index)):
            yield f"Overflow variant_index of {aid}: its segment differs from the source's"
        for name in ("z", "se", "eaf", "status"):
            if not _same(np.asarray(getattr(want, name)), np.asarray(getattr(got, name))):
                yield f"Overflow {name} of {aid}: its segment differs from the source's"
        if not _same_n(want, got):
            yield f"Overflow n of {aid}: its segment's N differs from the source's"


def _same_n(want: Any, got: Any) -> bool:
    """A segment's N as read: the same, NaN where none is stored, a release without an `n`
    plane holding none (#587)."""
    def read(found: Any) -> np.ndarray:
        n = getattr(found, "n", None)
        return (np.full(len(np.asarray(found.z)), np.nan) if n is None
                else np.asarray(n, dtype=np.float64))
    return np.array_equal(read(want), read(got), equal_nan=True)


def _overflow_reader(release: Path) -> Any:
    """A Hybrid's Overflow, read as the query facade reads it: observed by construction,
    so with no imputed mask (ADR 0026)."""
    from ogquery.associations.csr import CsrReader

    return CsrReader.open(
        release, open_store(release).manifest.encoding,
        source=f"Ragged Overflow of {release}", requires_mask=False,
    )


_ProofInput = tuple[Path, np.ndarray, CollisionRecord | None]


def _prove_names(plan: SplicePlan, staged: Path) -> Iterator[str]:
    """Apply ADR 0112 §7 independently to the names and records on disk. The plan
    supplies the maps; the proof reads the records again."""
    if plan.source_format_version == CPRA_FORMAT_VERSION:
        yield from _prove_cpra_names(plan, staged)
        return
    inputs = _proof_inputs(plan)
    got_record = _proof_record(staged)
    sides = _sides(plan.n_variants_after, inputs)
    withheld = frozenset() if plan.add is None else _recorded_withheld(plan.add.path)
    source_withheld = _source_withheld(plan.source)
    collided = _collisions(sides, inputs)
    with closing(open_store(staged).variant_axis(aliases=False)) as axis:
        for any_record in axis.records():
            record = alid_record(any_record)
            row = record.variant_index
            theirs, mine = sides[row]
            want = _section_7(theirs, mine, withheld, source_withheld, row in collided)
            got = (record.rsid or "", record.source_alid or None)
            if got != want:
                yield (f"names: {record.alid} holds {got}, and §7 gives {want} from "
                       "SOURCE's, the Increment's and its withholding list")
    expected = _expected_collision_record(inputs, sides, collided)
    if not _same_collision_record(got_record, expected):
        yield f"{COLLISIONS}: the spliced record differs from the input records under §7"


def _prove_cpra_names(plan: SplicePlan, staged: Path) -> Iterator[str]:
    """Check retained naming and source loci, and the extended alias index (spec §4.0)."""
    if plan.add is not None:
        assert plan.increment_map is not None
        yield from _prove_cpra_union_names(plan, staged, plan.add.path, plan.increment_map)
        return
    mapped = plan.shared_map.old_to_new
    with (closing(open_store(plan.source).variant_axis(aliases=False)) as source,
          closing(open_store(staged).variant_axis(aliases=False)) as spliced):
        kept = (record for record in source.records() if mapped[record.variant_index] >= 0)
        for before, after in zip(kept, spliced.records(), strict=True):
            if (before.rsid != after.rsid or before["source_cpra"] != after["source_cpra"]):
                yield f"names: {before['cpra']} differs from SOURCE in rsID or source_cpra"
    yield from _prove_cpra_aliases((plan.source,), staged)


def _prove_cpra_union_names(
    plan: SplicePlan, staged: Path, increment: Path, increment_map: npt.NDArray[np.int64],
) -> Iterator[str]:
    merged = cpra_union_rows(plan.source, plan.shared_map.old_to_new, increment, increment_map,
                            plan.n_variants_after)
    with closing(open_store(staged).variant_axis(aliases=False)) as axis:
        for record in axis.records():
            expected = merged.origins[record.variant_index]
            if record["source_cpra"] != expected:
                yield (f"names: {record['cpra']} has source_cpra {record['source_cpra']!r}, "
                       f"expected {expected!r}")
    yield from _prove_cpra_rsids(plan.source, staged, plan.shared_map.old_to_new)
    yield from _prove_cpra_rsids(increment, staged, increment_map)
    yield from _prove_cpra_aliases((plan.source, increment), staged)


def _prove_cpra_rsids(
    source: Path, staged: Path, image: npt.NDArray[np.int64],
) -> Iterator[str]:
    """Project each input's canonical rsIDs through the same CPRA map as its cells."""
    from opengwasdb.variants.rsid_files import RSID_INDEX_FILES

    source_vals, source_rows = [np.load(source / name) for name in RSID_INDEX_FILES]
    spliced_vals, spliced_rows = [np.load(staged / name) for name in RSID_INDEX_FILES]
    kept = image[source_rows] >= 0
    wanted = np.column_stack((source_vals[kept], image[source_rows[kept]]))
    present = np.isin(spliced_rows, image[image >= 0])
    actual = np.column_stack((spliced_vals[present], spliced_rows[present]))
    if not np.array_equal(wanted, actual):
        yield f"rsID index: canonical rsIDs differ from {source.name}'s under its map"


def _prove_cpra_aliases(sources: tuple[Path, ...], staged: Path) -> Iterator[str]:
    from opengwasdb.variants.dbsnp import alias_index
    from opengwasdb.variants.rsid_files import RSID_ALIAS_FILES, RSID_INDEX_FILES

    pairs = [np.column_stack([np.load(source / name) for name in RSID_ALIAS_FILES])
             for source in sources]
    combined = pairs[0] if len(pairs) == 1 else np.unique(np.concatenate(pairs), axis=0)
    merged, current = combined.T
    live = np.load(staged / RSID_INDEX_FILES[0])
    for name, expected in zip(RSID_ALIAS_FILES, alias_index(merged, current, live), strict=True):
        if not np.array_equal(np.load(staged / name), expected):
            yield f"{name}: the alias pairs differ from the input releases' live aliases"


def _proof_inputs(plan: SplicePlan) -> list[_ProofInput]:
    inputs = [(plan.source, plan.shared_map.old_to_new, _proof_record(plan.source))]
    if plan.add is not None and plan.increment_map is not None:
        increment = _proof_record(plan.add.path)
        if increment is None or increment.partial:
            raise SpliceError(f"{plan.add.path}: build_inputs records no whole {COLLISIONS}")
        inputs.append((plan.add.path, plan.increment_map, increment))
    return inputs


def _proof_record(path: Path) -> CollisionRecord | None:
    try:
        root = open_store(path)
        require_splice_formats(root)
        return recorded(root)
    except (CollisionRecordError, PinError, UnsupportedFormatVersion) as exc:
        raise SpliceError(str(exc)) from exc


def _different_origins(theirs: Any, mine: Any) -> bool:
    return bool(theirs and mine and theirs[2] and mine[2] and theirs[2] != mine[2])


def _expected_collision_record(
    inputs: list[_ProofInput], sides: list[list[Any]], collisions: set[int],
) -> CollisionRecord | None:
    """The proof's §7 record, from the mapped input records and its own name decisions."""
    _, source_map, source = inputs[0]
    if len(inputs) == 1 and source is None:
        return None
    collided = np.concatenate([
        np.fromiter(collisions, dtype=np.int64),
        *(image[record.collided] for _, image, record in inputs if record is not None),
    ])
    known = _expected_known_rows(source_map, source, sides)
    return CollisionRecord.of(collided[collided >= 0], known)


def _expected_known_rows(
    source_map: np.ndarray, source: CollisionRecord | None, sides: list[list[Any]],
) -> np.ndarray | None:
    if source is not None and not source.partial:
        return None
    new = np.fromiter((row for row, pair in enumerate(sides) if pair[0] is None), dtype=np.int64)
    if source is None or source.known is None:
        return new
    carried = source_map[source.known]
    return np.concatenate([new, carried[carried >= 0]])


def _same_collision_record(got: CollisionRecord | None, want: CollisionRecord | None) -> bool:
    if got is None or want is None:
        return got is want
    if not np.array_equal(got.collided, want.collided):
        return False
    if got.known is None or want.known is None:
        return got.known is want.known
    return np.array_equal(got.known, want.known)


def _sides(n_rows: int, inputs: list[_ProofInput]) -> list[list[Any]]:
    """Each spliced row's record on each side (`_named_rows`), None where a side lacks it."""
    sides: list[list[Any]] = [[None, None] for _ in range(n_rows)]
    for side, (path, image, _) in enumerate(inputs):
        for row, held in _named_rows(path, image):
            sides[row][side] = held
    return sides


def _dispute_record(path: Path) -> Mapping[str, Any] | None:
    """`build_inputs.rsid_disputes` as `path` records it (spec §2c), or None where it
    holds no list of variants."""
    record = open_store(path).manifest.provenance.get(BUILD_INPUTS, {}).get("rsid_disputes")
    if isinstance(record, Mapping) and isinstance(record.get("alids"), list):
        return record
    return None


def _recorded_withheld(increment: Path) -> frozenset[str]:
    """The variants the Increment's build recorded a dispute reaching: a build always
    records them, so a record without them is a failed proof, never "none"."""
    record = _dispute_record(increment)
    if record is None:
        raise SpliceError(f"{increment}: build_inputs records no rsid_disputes alids")
    return frozenset(record["alids"])


def _source_withheld(source: Path) -> frozenset[str] | None:
    """The variants SOURCE's record lists a dispute reaching, or None where its blanks
    cannot be told apart: no record (built before #522), or one whose kept rows'
    disputes are unknown (`kept_unknown`, a splice onto such a release)."""
    record = _dispute_record(source)
    if record is None or record.get("kept_unknown", False) is not False:
        return None
    return frozenset(record["alids"])


def _named_rows(path: Path, image: np.ndarray) -> Iterator[tuple[int, tuple[str, str, Any, int]]]:
    """Each row of `path`'s axis with an image: where, and its ALID, name, source_alid and
    row on `path`'s own axis."""
    with closing(open_store(path).variant_axis(aliases=False)) as axis:
        for any_record in axis.records():
            record = alid_record(any_record)
            if image[record.variant_index] >= 0:
                yield int(image[record.variant_index]), (
                    record.alid, record.rsid or "", record.source_alid or None,
                    int(record.variant_index))


def _collisions(sides: list[list[Any]], inputs: list[_ProofInput]) -> set[int]:
    """The new §7 collisions: competing values, or a value meeting a blank that
    the other release recorded as collided or that its observations suggest."""
    present, valued = _held_flags(sides)
    found = {row for row, (theirs, mine) in enumerate(sides) if _different_origins(theirs, mine)}
    for side, (path, _, record) in enumerate(inputs):
        rows = np.flatnonzero(present.all(axis=1) & valued[:, 1 - side] & ~valued[:, side])
        found.update(_collided_rows(sides, rows, side, path, record))
    return found


def _collided_rows(sides: list[list[Any]], rows: np.ndarray, side: int,
                   path: Path, record: CollisionRecord | None) -> list[int]:
    """Of `rows`, those whose none on `side` is a collision (`_collisions`): the record's
    where it decides the row; else, for a SOURCE without one or a row its partial record
    leaves unknown, inferred from observation."""
    own = np.array([sides[int(row)][side][3] for row in rows], dtype=np.int64)
    if len(own) == 0:
        return []
    collided, decided = _recorded_collided(record, own)
    unknown = ~decided
    if unknown.any():
        collided[unknown] = _observed(path, own[unknown])
    return [int(row) for row, flag in zip(rows, collided.tolist(), strict=True) if flag]


def _recorded_collided(
    record: CollisionRecord | None, own: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """For each of `own` (rows of `path`'s axis), whether its collision record holds a
    collision there, and whether the record decides the row (spec §2c)."""
    if record is None:
        return np.zeros(len(own), dtype=bool), np.zeros(len(own), dtype=bool)
    collided = np.isin(own, record.collided)
    if record.known is None:
        return collided, np.ones(len(own), dtype=bool)
    return collided, collided | np.isin(own, record.known)


def _held_flags(sides: list[list[Any]]) -> tuple[np.ndarray, np.ndarray]:
    """Per row and side: whether the side holds the row, and whether with a `source_alid`."""
    present = np.array([[held is not None for held in pair] for pair in sides], dtype=bool)
    valued = np.array([[held is not None and held[2] is not None for held in pair]
                       for pair in sides], dtype=bool)
    return present.reshape(-1, 2), valued.reshape(-1, 2)


def _observed(path: Path, rows: np.ndarray) -> np.ndarray:
    """Whether `path` observed each of `rows` of its shared axis, read from its record:
    an Overflow association there (the `by_variant` counts), or a Dense cell held and not
    imputed (`_dense_observed`)."""
    if not rows.size:
        return np.zeros(0, dtype=bool)
    started = time.perf_counter()
    offsets = release_arrays(path)["ragged"]["by_variant"]["offsets"]
    bounds = np.asarray(offsets.get_coordinate_selection(np.concatenate([rows, rows + 1])))
    seen = bounds[len(rows):] > bounds[:len(rows)]
    shared = np.load(dense_to_shared_path(path))
    where = np.searchsorted(shared, rows)
    on = where < len(shared)
    on[on] = shared[where[on]] == rows[on]
    seen[on] |= _dense_observed(path, where[on])
    log.info("proof: whether %s observed %d row(s), read in %.1f s (%d observed)",
             path.name, len(rows), time.perf_counter() - started, int(seen.sum()))
    return seen


def _dense_observed(path: Path, rows: np.ndarray) -> np.ndarray:
    """Whether a cell of each Dense row of `rows` (ascending) is held and not imputed,
    read as many rows at a time as the decoded-band budget holds (`band_rows`)."""
    from opengwasdb.encoding.banding import band_rows

    grid = release_arrays(path / "dense")
    codec = StoreCodec(open_store(path / "dense").manifest.encoding)
    batch = band_rows(int(grid["z"].shape[1]), inner_chunk_of(grid["z"])[0])
    out = np.zeros(len(rows), dtype=bool)
    for lo in range(0, len(rows), batch):
        part = (rows[lo : lo + batch], slice(None))
        mask = mask_plane(grid)
        held = observed_cells(
            codec.missing_mask(grid["z"].get_orthogonal_selection(part)), mask,
            None if mask is None else grid[mask].get_orthogonal_selection(part),
        )
        out[lo : lo + batch] = held.any(axis=1)
    return out


def _section_7(theirs: Any, mine: Any, withheld: AbstractSet[str],
               source_withheld: AbstractSet[str] | None, collided: bool) -> tuple[str, Any]:
    if theirs is None or mine is None:
        held = theirs if theirs is not None else mine
        return held[1], held[2]
    return (_table_name(theirs[0], theirs[1], mine[1], withheld, source_withheld),
            _table_source_alid(theirs[2], mine[2], collided))


def _table_name(alid: str, source: str, increment: str, withheld: AbstractSet[str],
                source_withheld: AbstractSet[str] | None) -> str:
    """ADR 0112 §7's table for a row both releases hold, one row of it per branch: both
    name it, the same name stands and two names are withheld; only SOURCE names it, its
    name stands unless the Increment's build recorded a dispute reaching it; only the
    Increment names it, its name stands unless SOURCE's build recorded a dispute reaching
    it, or SOURCE records no disputes at all (its blank may be one); neither, blank."""
    if source and increment:
        return source if source == increment else ""
    if source:
        return "" if alid in withheld else source
    return increment if increment and _no_source_dispute(alid, source_withheld) else ""


def _no_source_dispute(alid: str, source_withheld: AbstractSet[str] | None) -> bool:
    """Whether SOURCE's build recorded its disputes and none reached `alid`: only then is
    its blank one no SOURCE source named (§7)."""
    return source_withheld is not None and alid not in source_withheld


def _table_source_alid(source: str | None, increment: str | None,
                       collided: bool) -> str | None:
    """ADR 0112 §7's `source_alid` table for a row both releases hold, one row of it per
    branch: the same value stands; two values, or a value against a none where that
    release observed the row (`collided`), are none (ADR 0105 §8); a value against a none
    at a panel-only row stands."""
    if source == increment:
        return source
    if collided or (source is not None and increment is not None):
        return None
    return source if increment is None else increment


def _prove_rho(plan: SplicePlan, staged: Path) -> Iterator[str]:
    """Every kept pair is SOURCE's bytes; every pair an added Analysis is in is what the
    estimator gives again from the spliced planes, since no Increment answer exists to
    compare such a pair with (§8b)."""
    group = release_arrays(plan.source / "dense")
    if "rho" not in group:
        return
    spliced = release_arrays(staged / "dense")["rho"]
    pairs = kept_pairs(plan.analysis_map)
    held = {name: np.asarray(spliced[name][:]) for name in ("rho", "n_null")}
    for name in ("rho", "n_null"):
        want = np.asarray(group["rho"][name][:])[pairs]
        if not _same(want, held[name][: len(pairs)]):
            yield f"Rho {name}: the kept pairs are not the source's bytes"
    if plan.add is not None:
        rest = {name: values[len(pairs):] for name, values in held.items()}
        yield from _prove_added_pairs(plan, staged, group["rho"], spliced, rest)


#: The Rho settings a spliced matrix must keep from SOURCE's (§4): its added pairs are
#: estimated, and proven, under SOURCE's, never under what the staged release says.
_RHO_SETTINGS = ("z_thresh", "min_nulls", "window_bp", "grid_n", "method", "observed_only")


def _prove_added_pairs(
    plan: SplicePlan, staged: Path, source: Any, spliced: Any, held: Mapping[str, np.ndarray]
) -> Iterator[str]:
    """An added Analysis's pairs, recomputed with SOURCE's recorded settings at SOURCE's
    thinned rows; a staged matrix whose settings or rows are not SOURCE's is refused."""
    theirs, mine = dict(source.attrs), dict(spliced.attrs)
    differing = [key for key in _RHO_SETTINGS if theirs.get(key) != mine.get(key)]
    thinned = np.asarray(source["variant_index"][:])
    if not _same(thinned, np.asarray(spliced["variant_index"][:])):
        differing.append("variant_index")
    if differing:
        yield f"Rho settings: the spliced matrix's {', '.join(differing)} are not SOURCE's"
        return
    rho, n_null, _ = _added_pairs(plan, staged, thinned, theirs)
    again = {"rho": rho.astype(held["rho"].dtype), "n_null": n_null.astype(held["n_null"].dtype)}
    for name, values in again.items():
        if not _same(values, held[name]):
            yield f"Rho {name}: an added Analysis's pairs are not the estimator's again"


def _prove_added_dense(plan: SplicePlan, staged: Path, found: list[str]) -> int:
    """Every added column of every Dense plane holds the Increment's: `z` and `imputed`
    exactly, `eaf` coded from the Increment's exact value, its code within 0.5 of the
    coder's quotient in float64 (`codec.coded_cells_differ`), never compared as decoded
    `float32` frequencies (§8b); `se` exactly, or, in an `int8_residual` release, decoded
    within half its step in log of the Increment's exact value, its `se_exact`
    (`codec.decoded_se_differs`, ruling 10, #355)."""
    assert plan.add is not None
    increment, spliced = _decoded_planes(plan.add.path), _decoded_planes(staged)
    eaf, half = _AddedEaf.dense(plan, staged), _se_half_step(plan.source)
    # Into a residual release, the Increment's exact SEs, which the splice coded (#355).
    exact = release_arrays(plan.add.path / "dense")[SE_EXACT] if half else None
    mask = _stored_mask(increment)
    n_rows, rows = int(mask.shape[0]), int(mask.shards[0] or 1)
    for r0 in range(0, n_rows, rows):
        r1 = min(r0 + rows, n_rows)
        for name in increment:
            got = _band(spliced[name], r0, r1)[:, plan.n_kept :]
            want = _added_want(name, increment, exact, r0, r1)
            bad = eaf.differs(r0, r1) if name == "eaf" else _cells_differ(name, want, got, half)
            if bad.any():
                row, col = (int(x) for x in np.argwhere(bad)[0])
                found.append(f"Dense {name} of added {plan.added_ids[col]} at row {r0 + row}: "
                             f"{got[row, col]!r}, the Increment's {want[row, col]!r}")
    return n_rows * len(plan.added_ids)


def _added_want(name: str, increment: Mapping[str, Any], exact: Any, r0: int, r1: int
                ) -> np.ndarray:
    """Rows `[r0, r1)` of the Increment's plane `name`, and for `se`, where the Increment
    carries them, its exact SEs, which the splice coded from (#355)."""
    if name == "se" and exact is not None:
        return np.asarray(exact[r0:r1])
    return _band(increment[name], r0, r1)


def _cells_differ(name: str, want: np.ndarray, got: np.ndarray, half: float) -> np.ndarray:
    """Each added cell of plane `name` not holding the Increment's: `se` by
    `_se_differs`, every other plane by its bytes."""
    return _se_differs(want, got, half) if name == "se" else _bytes_differ(want, got)


@dataclass(frozen=True)
class _AddedEaf:
    """An added Analysis's `eaf` as the spliced release stores it, beside the exact
    `float32` values the Increment holds (§5, §8b)."""

    codes: Any
    values: Any
    baseline: np.ndarray | None
    exceptions: tuple[np.ndarray, np.ndarray]
    encoding: Any
    n_kept: int
    n_after: int

    @classmethod
    def dense(cls, plan: SplicePlan, staged: Path) -> _AddedEaf:
        assert plan.add is not None
        group, held = release_arrays(staged / "dense"), release_arrays(plan.add.path / "dense")
        return cls(
            codes=group["eaf"] if "eaf" in group else None,
            values=held["eaf"] if "eaf" in held else None,
            baseline=(np.asarray(group["eaf_baseline"][:], np.float32)
                      if "eaf_baseline" in group else None),
            exceptions=_table(group, "eaf_exception_index"),
            encoding=open_store(staged).manifest.encoding, n_kept=plan.n_kept,
            n_after=plan.n_analyses_after,
        )

    def differs(self, r0: int, r1: int) -> np.ndarray:
        """The added cells of rows `[r0, r1)` that do not hold the Increment's value."""
        n_added = self.n_after - self.n_kept
        values = (np.asarray(self.values[r0:r1], np.float32) if self.values is not None
                  else np.full((r1 - r0, n_added), np.nan, np.float32))
        if self.codes is None:
            return np.asarray(np.isfinite(values))
        codes = np.asarray(self.codes[r0:r1, self.n_kept :])
        if not self.encoding.eaf.is_residual:
            return _bytes_differ(values, codes.astype(np.float32))
        rows = np.arange(r0, r1, dtype=np.int64)[:, None]
        keys = rows * self.n_after + self.n_kept + np.arange(n_added, dtype=np.int64)[None, :]
        assert self.baseline is not None
        return coded_cells_differ(
            values, codes, np.broadcast_to(self.baseline[r0:r1, None], codes.shape),
            float(self.encoding.eaf.step), exception_values(*self.exceptions, keys),
        )


def _table(group: Any, index_name: str) -> tuple[np.ndarray, np.ndarray]:
    """An exact-value table's index and values; empty where the group holds none."""
    if index_name not in group:
        return np.empty(0, np.int64), np.empty(0, np.float32)
    return (np.asarray(group[index_name][:], np.int64),
            np.asarray(group[index_name.replace("_index", "_value")][:], np.float32))


def _prove_added_overflow(plan: SplicePlan, staged: Path, spaces: CellSpaces) -> Iterator[str]:
    """Every added Overflow segment reads as the Increment's, its variants through the
    Increment's map: `z`, `se` and the status exactly, `eaf` coded from the Increment's
    exact value (`codec.coded_cells_differ`, §8b)."""
    from ogquery.associations.cells import Cells

    assert plan.add is not None and plan.increment_map is not None
    increment, spliced = _overflow_reader(plan.add.path), _overflow_reader(staged)
    own, half = release_spaces(plan.add.path), _se_half_step(plan.source)
    ragged = release_arrays(plan.add.path)["ragged"]
    exact, offsets = ragged[SE_EXACT] if half else None, np.asarray(ragged["offsets"][:])
    for j, aid in enumerate(plan.added_ids):
        want = increment.read(Cells.analysis(j), expect_spaces=own)
        got = spliced.read(Cells.analysis(plan.n_kept + j), expect_spaces=spaces)
        vi = plan.increment_map[np.asarray(want.variant_index)]
        held = np.asarray(got.variant_index)
        if not _same(vi.astype(held.dtype), held):
            yield f"Overflow variant_index of added {aid}: not the Increment's segment"
            continue
        held_exact = None if exact is None else np.asarray(exact[offsets[j] : offsets[j + 1]])
        yield from _segment_differences(aid, want, got, held_exact, half)
    yield from _added_overflow_eaf(plan, staged)


def _segment_differences(aid: str, want: Any, got: Any, exact: np.ndarray | None,
                         half: float) -> Iterator[str]:
    """An added segment's `z`, `se` and status against the Increment's, its `se` against
    its exact SEs where it carries them (#355)."""
    for name in ("z", "se", "status"):
        mine, theirs = np.asarray(getattr(want, name)), np.asarray(getattr(got, name))
        if name == "se" and exact is not None:
            mine = exact
        if _cells_differ(name, mine, theirs, half).any():
            yield f"Overflow {name} of added {aid}: its segment differs from the Increment's"


def _added_overflow_eaf(plan: SplicePlan, staged: Path) -> Iterator[str]:
    """Each added segment's stored `eaf` against the Increment's exact values."""
    assert plan.add is not None
    group, held = release_arrays(staged)["ragged"], release_arrays(plan.add.path)["ragged"]
    encoding = open_store(staged).manifest.encoding
    if "eaf" not in group:
        if "eaf" in held and np.isfinite(np.asarray(held["eaf"][:], np.float32)).any():
            yield "Overflow eaf: the Increment's frequencies are not held"
        return
    offsets = np.asarray(group["offsets"][:], np.int64)
    first = int(offsets[plan.n_kept])
    codes = np.asarray(group["eaf"][first:])
    values = (np.asarray(held["eaf"][:], np.float32) if "eaf" in held
              else np.full(len(codes), np.nan, np.float32))
    if not encoding.eaf.is_residual:
        bad = _bytes_differ(values, codes.astype(np.float32))
    else:
        variants = np.asarray(group["variant_index"][first:], np.int64)
        baseline = np.asarray(group["eaf_baseline"][:], np.float32)[variants]
        exceptions = exception_values(*_table(group, "eaf_exception_index"),
                                      first + np.arange(len(codes), dtype=np.int64))
        bad = coded_cells_differ(values, codes, baseline, float(encoding.eaf.step), exceptions)
    for ordinal in np.flatnonzero(bad)[:1]:
        segment = int(np.searchsorted(offsets, first + ordinal, side="right") - 1)
        yield (f"Overflow eaf of added {plan.added_ids[segment - plan.n_kept]} at ordinal "
               f"{first + int(ordinal)}: not coded from the Increment's value")


def _half_step(source: Path) -> float:
    """Half the release's `eaf` step in logit (§5); 0 for an exact plane."""
    eaf = open_store(source).manifest.encoding.eaf
    return float(eaf.step) / 2.0 if eaf.is_residual else 0.0


def _se_half_step(source: Path) -> float:
    """Half the release's `se` step in log (ruling 10); 0 for a `float16` plane, which
    holds each added SE as the Increment does."""
    se = open_store(source).manifest.encoding.se
    return float(se.step) / 2.0 if se.is_residual else 0.0


def _se_differs(want: np.ndarray, got: np.ndarray, half: float) -> np.ndarray:
    """Each added SE not holding the Increment's: its bytes, from an exact plane; from a
    residual one, decoded within `half` a step in log (`codec.decoded_se_differs`)."""
    if not half or want.shape != got.shape:
        return _bytes_differ(want, got)
    return np.asarray(decoded_se_differs(want, got, half))


def _bytes_differ(want: np.ndarray, got: np.ndarray) -> np.ndarray:
    """Each cell whose stored bytes differ; every cell, where the shapes do."""
    if want.shape != got.shape or want.dtype != got.dtype:
        return np.ones(np.broadcast_shapes(want.shape, got.shape) if want.ndim == got.ndim
                       else want.shape, dtype=bool)
    bits = f"u{want.dtype.itemsize}"
    return np.asarray(want.view(bits) != got.view(bits))


__all__ = ["PRUNED_ASKED", "answer_reference", "prove_answers", "prove_splice"]
