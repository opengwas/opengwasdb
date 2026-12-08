"""Rules for a component's Top-Hit Index, one set for every layout (ADR 0040, ADR 0074).

A tier lists every association whose |z| clears its threshold's cutoff, with the
decoded `z`, `se`, `eaf` and imputed flag a query reads. Its arrays, its structure
and its values are checked the same way on a Dense grid and an association
sequence, each in the words it has always been reported in. Its values are
checked against the component's own planes by folds over the association scan:
every tier cell is one the component holds, agrees with the decoded plane it was
harvested from, and the tier holds every cell that clears the cutoff. Those folds
share the scan's one read with every other value rule, so no Top-Hit check reads
a plane a second time, and none samples.

A tier's own z must clear its threshold (`top_hits.threshold`), judged on the |z|
recomputed from it. Before format 0.3.0 a tier also stored that |z| (`abs_z`) and
the p it implies (`p_value`); nothing but this validator read them, so 0.3.0 drops
both (ADR 0102, #471). On a 0.2 release `top_hits.abs_z` holds the stored pair to
what `z` implies, recomputed through `opengwasdb.store_reader.stats`.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np

from opengwasdb import top_hits
from opengwasdb.store.arrays import R2_PRED, mask_plane
from opengwasdb.store_reader import top_hits as reader_top_hits
from opengwasdb.store_reader.format import carries_stored_p
from opengwasdb.store_reader.stats import z_critical
from opengwasdb.validation.rule import Check, Fold, Kind, Rule, Target
from opengwasdb.validation.rules.associations import VALUES_AFTER, frequencies
from opengwasdb.validation.rules.release import REQUIRED
from opengwasdb.validation.scans import (
    ASSOCIATIONS,
    Block,
    CellIndex,
    imputed_from_codes,
    score_plane_problem,
)

#: The targets whose Top-Hit Index the folds check against the planes.
CHECKED_AGAINST_PLANES = Kind.GRID | Kind.CSR


def tier_root(target: Target) -> Any:
    """The group holding a component's `top_hits`: a grid's own, a sequence's release's."""
    if target.kind is Kind.CSR:
        return target.remember("data_root", lambda: target.store.arrays(mode="r"))
    return target.group


def has_index(target: Target) -> bool:
    return bool(reader_top_hits.has_index(tier_root(target)))


def _has_stored_p(target: Target) -> bool:
    """A Top-Hit Index whose tiers store `abs_z` and `p_value`: a 0.2 release's."""
    return _carries_stored_p(target) and has_index(target)


def _tier_arrays(target: Target, key: str) -> dict[str, Any]:
    """A tier's arrays, loaded once; held only until the association scan ends.

    What the structure rules learn from them is remembered apart, small, so a rule
    registered after the scan does not load the tier a second time.
    """
    group = reader_top_hits.index_group(tier_root(target))[key]
    return target.remember(
        f"top_hits/{key}", lambda: _with_r2_pred(group), until=ASSOCIATIONS.name
    )


def _with_r2_pred(group: Any) -> dict[str, Any]:
    """The reader's arrays for a tier, and its `r2_pred` codes when it carries them.

    A tier with `r2_pred` is judged as one with `imputed`: its imputed cells are the codes
    that are not `R2_NONE`, compared to the sentinel and never decoded. The codes are kept
    beside, for the rule that holds the tier's copy to the plane's.
    """
    loaded = reader_top_hits.tier_arrays(group)
    loaded["r2_codes"] = None
    # A copy whose stored type is wrong is read as nothing: `_score_problem` refuses it, and
    # narrowing it to `uint8` would read an int16 511 as the sentinel.
    if R2_PRED in group and score_plane_problem(group[R2_PRED]) is None:
        codes = reader_top_hits.tier_scores(group)  # the reader's own read of a tier's codes
        assert codes is not None
        loaded["r2_codes"] = codes
        if loaded["imputed_values"] is None:
            loaded["imputed_values"] = imputed_from_codes(codes)
    return loaded


def _score_problem(target: Target, group: Any) -> str | None:
    """What is wrong with a tier's score beside the component's, if anything: its stored type,
    or a tier that does not carry what the component it indexes carries."""
    if R2_PRED in group:
        problem = score_plane_problem(group[R2_PRED])
        if problem is not None:
            return f"{R2_PRED} {problem} (spec §15.1)"
        # Aligned with the tier's cells, exactly: one code per cell, not merely as many rows.
        shape, rows = tuple(group[R2_PRED].shape), tuple(group["variant_index"].shape)
        if shape != rows:
            return f"{R2_PRED} has shape {shape}, not {rows} (spec §15.1)"
    if mask_plane(target.group) != R2_PRED:
        return None
    if R2_PRED not in group:
        # Beside a tier that carries `imputed` instead, the Store Reader refuses the release
        # on opening; a tier that carries no mask at all is only this rule's to refuse.
        return "carries no r2_pred beside a component that scores its fills (spec §15.1)"
    return None


def _problem(target: Target, key: str) -> str | None:
    """What is structurally wrong with a complete tier, if anything; kept for the run."""
    group = reader_top_hits.index_group(tier_root(target))[key]
    return target.remember(
        f"top_hits/{key}/problem",
        lambda: _score_problem(target, group)
        or top_hits.structural_problem(
            _tier_arrays(target, key), group, _n_analyses(target), _expects_imputed(target)
        ),
    )


def _version(target: Target) -> str:
    return target.store.manifest.format_version


def _carries_stored_p(target: Target) -> bool:
    return carries_stored_p(_version(target))


def _stored_p_agrees(target: Target, key: str) -> bool:
    """Whether a sound 0.2 tier's `abs_z` and `p_value` are what its `z` implies; kept
    for the run."""

    def agrees() -> bool:
        loaded = _tier_arrays(target, key)
        group = reader_top_hits.index_group(tier_root(target))[key]
        p_value = np.asarray(group["p_value"][:], dtype=np.float64)
        return top_hits.stored_p_agrees(loaded["abs_z"], p_value, loaded["z_values"])

    return target.remember(f"top_hits/{key}/abs_z", agrees)


def _below_threshold(target: Target, key: str) -> int:
    """How many of a sound tier's rows have a z whose |z| does not clear the tier's
    cutoff (`z_critical` of its threshold), NaN included; kept for the run."""

    def count() -> int:
        loaded = _tier_arrays(target, key)
        group = reader_top_hits.index_group(tier_root(target))[key]
        cutoff = z_critical(reader_top_hits.tier_threshold(key, group))
        clears = np.abs(loaded["z_values"]) >= cutoff
        return int(np.count_nonzero(~clears))

    return target.remember(f"top_hits/{key}/below_threshold", count)


def _sound_keys(target: Target) -> list[str]:
    """The tiers with every array and a sound structure, in listing order."""
    index = reader_top_hits.index_group(tier_root(target))
    return [
        key
        for key in _keys(target)
        if not top_hits.missing_arrays(index[key], _version(target))
        and _problem(target, key) is None
    ]


def _keys(target: Target) -> list[str]:
    """The component's tiers, in a fixed order: threshold, then name.

    The thresholds are `TOP_HIT_THRESHOLDS`', which is also the order of the
    `analyses.tsv` Top-Hit Count columns. A Zarr group lists its keys in its store's
    order and promises nothing about it, so a rule that reported the tiers in that
    order named the same failing ones in a different order from run to run.
    """
    index = reader_top_hits.index_group(tier_root(target))
    return sorted(index, key=lambda key: _tier_order(key, index[key]))


def _tier_order(key: str, group: Any) -> tuple[int, float, str]:
    """Where a tier sits in the listing: those with a threshold first, then the rest.

    The name breaks a tie, so two tiers written for one threshold are still ordered,
    and a tier whose threshold will not parse is never compared with one that
    parses: it sorts after every well-formed tier, by name, because the listing has
    to reach it for `top_hits.arrays` and `top_hits.structure` to say what is wrong
    with it.
    """
    try:
        threshold = reader_top_hits.tier_threshold(key, group)
    except (TypeError, ValueError):
        return (1, 0.0, key)
    if not math.isfinite(threshold):
        return (1, 0.0, key)
    return (0, threshold, key)


def arrays(target: Target) -> Iterator[str]:
    """Every tier carries the arrays a tier of its format is made of, and none that
    format dropped (`abs_z` and `p_value` from 0.3.0)."""
    index = reader_top_hits.index_group(tier_root(target))
    version = _version(target)
    for key in _keys(target):
        missing = top_hits.missing_arrays(index[key], version)
        if missing:
            yield f"top-hit index {key} is missing {', '.join(missing)}"
        dropped = top_hits.dropped_arrays(index[key], version)
        if dropped:
            yield (
                f"top-hit index {key} carries {', '.join(dropped)}, which format {version} "
                "does not store: the validator recomputes them from z (ADR 0102)"
            )


def _n_analyses(target: Target) -> int:
    if target.kind is Kind.CSR:
        return int(target.group["offsets"].shape[0]) - 1
    return int(target.group["z"].shape[1])


def _expects_imputed(target: Target) -> bool:
    return mask_plane(target.group) is not None


def structure(target: Target) -> Iterator[str]:
    """Every complete tier has parallel arrays, sound offsets and ordered slices."""
    index = reader_top_hits.index_group(tier_root(target))
    for key in _keys(target):
        if top_hits.missing_arrays(index[key], _version(target)):
            continue
        problem = _problem(target, key)
        if problem is not None:
            yield f"top-hit index {key} {problem}"


@dataclass(frozen=True)
class Tier:
    """One structurally sound tier, ready to be held against the planes."""

    key: str
    z_crit: float
    cells: CellIndex
    z: np.ndarray
    se: np.ndarray
    imputed: np.ndarray | None
    eaf: np.ndarray | None
    r2: np.ndarray | None = None


@dataclass(frozen=True)
class TierFact:
    """What judging a tier needs once its arrays are gone: its name and its size.

    The folds are judged after the scan's read is released (issue #387), so a
    judge cannot hold the tier itself: the arrays are most of the 1.6 GiB the
    pass keeps, and every finding is worded from the key and the cell count.
    """

    key: str
    n_cells: int


def sound_tiers(target: Target) -> list[Tier]:
    """The tiers the value rules check: those with every array and a sound structure.

    A tier that fails either is reported by `top_hits.arrays` or `top_hits.structure`
    and its cells are not compared, since a comparison against arrays that do not
    line up would only repeat that finding as a value one.
    """
    return target.remember("top_hits/sound", lambda: _sound(target), until=ASSOCIATIONS.name)


def tier_facts(target: Target) -> list[TierFact]:
    """The sound tiers' names and sizes, from metadata, for the judges.

    A tier's `variant_index` length is its cell count and its key is its name, so
    a judge reads neither the arrays the pass held nor anything the pass released.
    """
    index = reader_top_hits.index_group(tier_root(target))
    return [
        TierFact(key, int(index[key]["variant_index"].shape[0]))
        for key in _sound_keys(target)
    ]


def _sound(target: Target) -> list[Tier]:
    """The sound tiers in listing order, built one at a time, the largest first.

    One tier's load and sort are in hand at once, before the smaller tiers are held
    beside them. What the structure, threshold and stored-p rules need is remembered
    from the same load; then the loaded set, `abs_z` and `offsets` with it, is
    dropped, and the tier keeps what the planes are checked against.
    """
    index = reader_top_hits.index_group(tier_root(target))
    version = _version(target)
    complete = [key for key in _keys(target) if not top_hits.missing_arrays(index[key], version)]
    built: dict[str, Tier] = {}
    for key in sorted(complete, key=lambda k: -int(index[k]["variant_index"].shape[0])):
        tier = _built(target, key, index[key])
        if tier is not None:
            built[key] = tier
    return [built[key] for key in complete if key in built]


def _built(target: Target, key: str, group: Any) -> Tier | None:
    """One complete tier, ready for the planes; None when it is unsound."""
    unsound = _problem(target, key) is not None
    if not unsound:
        _below_threshold(target, key)
        if _carries_stored_p(target):
            _stored_p_agrees(target, key)
    loaded = target.forget(f"top_hits/{key}")
    if unsound:
        return None
    if target.kind is Kind.GRID:
        loaded = _in_row_order(loaded)
    return Tier(
        key=key,
        z_crit=z_critical(reader_top_hits.tier_threshold(key, group)),
        cells=CellIndex(loaded["rows"], loaded["cols"]),
        z=loaded["z_values"],
        se=loaded["se_values"],
        imputed=loaded["imputed_values"],
        eaf=loaded["eaf_values"],
        r2=loaded["r2_codes"],
    )


#: A tier's arrays parallel to its cells, that a check against the planes reads.
_CELL_ARRAYS = ("rows", "cols", "z_values", "se_values", "imputed_values", "eaf_values", "r2_codes")


def _in_row_order(loaded: dict[str, Any]) -> dict[str, Any]:
    """A grid tier's cell arrays rearranged by variant row, one array at a time.

    A band finds its cells by binary search over their rows. Held in that order, a
    tier needs no second, sorted copy of its rows, nor the order that maps back.
    """
    order = np.argsort(loaded["rows"], kind="stable")
    return {
        name: None if loaded[name] is None else loaded.pop(name)[order]
        for name in _CELL_ARRAYS
    }


def _per_tier(
    target: Target, block: Block, disagree: Callable[[Tier, np.ndarray, np.ndarray], int]
) -> Counter[str]:
    """Each tier's cells in this block that `disagree` counts as wrong."""
    counts: Counter[str] = Counter()
    for tier in sound_tiers(target):
        found, flat = block.locate(tier.cells)
        if len(flat):
            counts[tier.key] += disagree(tier, found, flat)
    return counts


def _z_disagrees(block: Block) -> Callable[[Tier, np.ndarray, np.ndarray], int]:
    def count(tier: Tier, found: np.ndarray, flat: np.ndarray) -> int:
        stored = block.z.ravel()[flat]
        wrong = ~np.isfinite(stored)
        wrong |= ~np.isclose(stored, tier.z[found], rtol=1e-3, atol=1e-3)
        return int(np.count_nonzero(wrong))

    return count


def _below_cutoff(block: Block) -> Callable[[Tier, np.ndarray, np.ndarray], int]:
    def count(tier: Tier, _found: np.ndarray, flat: np.ndarray) -> int:
        return int(np.count_nonzero(np.abs(block.z.ravel()[flat]) < tier.z_crit))

    return count


def _held(_block: Block) -> Callable[[Tier, np.ndarray, np.ndarray], int]:
    def count(_tier: Tier, _found: np.ndarray, flat: np.ndarray) -> int:
        return len(flat)

    return count


def _se_disagrees(block: Block) -> Callable[[Tier, np.ndarray, np.ndarray], int]:
    # rtol=1e-6, atol=0: the index is *written* from the decoded plane, so the two
    # are bit-identical in a sound store and anything looser hides the defect this
    # checks for. A stale index left over from a format migration differs by the
    # coding's half step -- 0.197% at range 0.5 -- which against a typical SE of
    # 0.05 is 1e-4, and an atol of 1e-3 waves it straight through. Measured on the
    # FinnGen R13 pilot, where exactly that happened.
    def count(tier: Tier, found: np.ndarray, flat: np.ndarray) -> int:
        stored = block.se.ravel()[flat]
        same = np.isclose(stored, tier.se[found], rtol=1e-6, atol=0.0, equal_nan=True)
        return int(np.count_nonzero(~same))

    return count


def _imputed_disagrees(block: Block) -> Callable[[Tier, np.ndarray, np.ndarray], int]:
    # Against the stored mask whatever the Completion State: a tier copies the
    # mask as written, and an Observed-Only grid that holds one is no exception.
    def count(tier: Tier, found: np.ndarray, flat: np.ndarray) -> int:
        if tier.r2 is not None and block.r2_codes is not None:
            # The copy is the plane's code, not only its predicate: a tier holding another
            # score for an imputed cell disagrees as surely as one holding another status.
            return int(np.count_nonzero(block.r2_codes.ravel()[flat] != tier.r2[found]))
        if tier.imputed is None or block.mask is None:
            return 0
        stored = block.mask.ravel()[flat].astype(np.uint8)
        return int(np.count_nonzero(stored != tier.imputed[found]))

    return count


def _eaf_disagrees(
    target: Target, block: Block
) -> Callable[[Tier, np.ndarray, np.ndarray], int]:
    # The index's `eaf` is written from the decoded plane, panel frequency
    # included on imputed cells, so it is held to numpy's default tolerance.
    def count(tier: Tier, found: np.ndarray, flat: np.ndarray) -> int:
        if tier.eaf is None:
            return 0
        eaf = frequencies(target, block)
        if eaf is None:
            stored = np.full(len(flat), np.nan, dtype=np.float32)
        else:
            stored = eaf.ravel()[flat]
        return int(np.count_nonzero(~np.isclose(stored, tier.eaf[found], equal_nan=True)))

    return count


def _measure_z(target: Target, block: Block) -> Counter[str]:
    """A grid's tier cell is wrong whose Z disagrees or falls below the cutoff; a
    sequence's says which, so the two are counted apart there."""
    wrong = _per_tier(target, block, _z_disagrees(block))
    below = _per_tier(target, block, _below_cutoff(block))
    if target.kind is Kind.GRID:
        return wrong + below
    return wrong + Counter({f"{key}{_BELOW}": n for key, n in below.items()})


def _measure_held(target: Target, block: Block) -> Counter[str]:
    return _per_tier(target, block, _held(block))


def _measure_se(target: Target, block: Block) -> Counter[str]:
    return _per_tier(target, block, _se_disagrees(block))


def _measure_imputed(target: Target, block: Block) -> Counter[str]:
    return _per_tier(target, block, _imputed_disagrees(block))


def _measure_eaf(target: Target, block: Block) -> Counter[str]:
    return _per_tier(target, block, _eaf_disagrees(target, block))


def _measure_passing(target: Target, block: Block) -> Counter[str]:
    """Each tier's cutoff cleared by how many of this block's cells."""
    absolute = np.abs(block.z)
    counts: Counter[str] = Counter()
    for tier in sound_tiers(target):
        counts[tier.key] += int(np.count_nonzero(absolute >= tier.z_crit))
    return counts


#: Where a sequence's Z count keeps the cells below the cutoff, apart from the rest.
_BELOW = "/below"


def _judged(grid: str, sequence: str) -> Callable[[Target, Counter[str]], Iterator[str]]:
    """A judge naming each tier with a wrong cell, in the words each layout has used."""

    def judge(target: Target, wrong: Counter[str]) -> Iterator[str]:
        wording = grid if target.kind is Kind.GRID else sequence
        for fact in tier_facts(target):
            if wrong[fact.key]:
                yield f"top-hit index {fact.key} {wording}"

    return judge


def _judge_z(target: Target, wrong: Counter[str]) -> Iterator[str]:
    yield from _judged(
        "contains z value inconsistent with z array", "z value inconsistent with CSR"
    )(target, wrong)
    if target.kind is Kind.CSR:
        for fact in tier_facts(target):
            if wrong[f"{fact.key}{_BELOW}"]:
                yield f"top-hit index {fact.key} contains association above threshold"


def _judge_held(target: Target, held: Counter[str]) -> Iterator[str]:
    """Every tier cell is an association the sequence holds.

    A grid holds every cell its axes span, which the tier's structure already
    checks; a sequence holds only the cells it lists.
    """
    for fact in tier_facts(target):
        if held[fact.key] != fact.n_cells:
            yield f"top-hit index {fact.key} references missing association"


def abs_z(target: Target) -> Iterator[str]:
    """A 0.2 tier's stored `abs_z` and `p_value` are what its `z` implies, recomputed."""
    for key in _sound_keys(target):
        if not _stored_p_agrees(target, key):
            yield f"top-hit index {key} abs_z or p_value inconsistent with z"


def threshold(target: Target) -> Iterator[str]:
    """Every row of a tier has a z that clears the tier's threshold: the |z| recomputed
    from it is at least the cutoff the tier was written at (`z_critical`)."""
    for key in _sound_keys(target):
        below = _below_threshold(target, key)
        if below:
            yield f"top-hit index {key} holds {below} row(s) whose z does not clear its threshold"


def _judge_complete(target: Target, passing: Counter[str]) -> Iterator[str]:
    """A tier holds every cell whose |z| clears its cutoff, and no other."""
    for fact in tier_facts(target):
        if fact.n_cells != passing[fact.key]:
            yield f"top-hit index {fact.key} does not match stored z values"


def _against_planes(
    name: str,
    measure: Callable[[Target, Block], Counter[str]],
    judge: Callable[[Target, Counter[str]], Iterator[str]],
    kinds: Kind = CHECKED_AGAINST_PLANES,
) -> Fold[Block, Counter[str]]:
    return Fold(
        name=name,
        kinds=kinds,
        when=has_index,
        after=VALUES_AFTER,
        scan=ASSOCIATIONS,
        zero=Counter(),
        measure=measure,
        judge=judge,
    )


#: The rules about a tier's own arrays.
STRUCTURE_RULES: tuple[Rule, ...] = (
    Check(
        name="top_hits.arrays",
        kinds=Kind.GRID | Kind.CSR,
        when=has_index,
        after=(REQUIRED,),
        run=arrays,
    ),
    Check(
        name="top_hits.structure",
        kinds=Kind.GRID | Kind.CSR,
        when=has_index,
        after=(REQUIRED,),
        run=structure,
    ),
    Check(
        name="top_hits.threshold",
        kinds=Kind.GRID | Kind.CSR,
        when=has_index,
        after=(REQUIRED,),
        run=threshold,
    ),
    Check(
        name="top_hits.abs_z",
        kinds=Kind.GRID | Kind.CSR,
        when=_has_stored_p,
        after=(REQUIRED,),
        run=abs_z,
    ),
)

#: The rules holding a tier against the planes, in the order they always reported.
VALUE_RULES: tuple[Rule, ...] = (
    _against_planes("top_hits.held", _measure_held, _judge_held, kinds=Kind.CSR),
    _against_planes("top_hits.z", _measure_z, _judge_z),
    _against_planes(
        "top_hits.se",
        _measure_se,
        _judged(
            "contains se value inconsistent with decoded se plane",
            "se value inconsistent with decoded CSR se",
        ),
    ),
    _against_planes(
        "top_hits.imputed",
        _measure_imputed,
        _judged(
            "contains imputed value inconsistent with imputed array",
            "imputed value inconsistent with CSR",
        ),
    ),
    _against_planes(
        "top_hits.eaf",
        _measure_eaf,
        _judged(
            "contains eaf value inconsistent with eaf plane", "eaf value inconsistent with CSR"
        ),
    ),
    _against_planes("top_hits.complete", _measure_passing, _judge_complete),
)
