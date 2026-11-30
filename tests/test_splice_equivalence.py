"""ADR 0109 §8a: an add spliced in equals a from-scratch build of the union, except the
permitted differences, each asserted to be exactly the one named (#522).

1. `R_B`: `splice_releases`' Trial Store of B = {a, c, e}, completed, with every post step.
2. `R_splice`: an Increment of I = {b, d}, built with `--increment-of R_B` and completed
   against the same panel, spliced into `R_B`.
3. `R_union`: B ∪ I built and completed from scratch from the same sources, its manifest
   rows a, b, c, d, e, so I's interleave with B's (permitted difference 1).

All three are built under `--on-rsid-conflict drop` with named rows (`NAMES`), so §7's
merge is exercised: a blank in B that I names (permitted difference 6), a name I leaves
blank, a name both give, and one site its sources name two ways, which every build here
names first-come (the engine finds a dispute between spellings of one routing key, not
between two sources at one site: see the #522 report), so splice and union agree. One row
B names one way and I another (`TWO_NAMES_ROW`): the splice withholds it and the union
names it first-come (permitted difference 6), so the splice's dispute record must list it.
A `source_alid` collision, which a GRCh38 build cannot reach, is planted in copies, in the
release and the union alike (`_with_collision`).

Every structure is compared keyed by `analysis_id` and ALID, exhaustively, each in one
`*_differences` function that every test, the planted difference included, goes through:
the shared axis and each row's names; every Dense cell and Overflow association, `eaf` as
float64 logits from each release's codes, baselines and steps (`codec.stored_eaf_logits`),
its missingness compared before any finite value; the Dense `eaf_baseline` (R_B's,
carried); every Indexed Variant Subset cell; every tier row with its Clump assignment;
Rho; `analyses.tsv`, the orientation provenance, `completion_quality`, the totals, the
plan, the lineage and the timestamps. Expected values are the union's, `R_B`'s or
literals.

**On real data** (the owner's §8a run): set `SPLICE_EQUIVALENCE` to a JSON object naming
the releases (`b`, `increment`, `splice`, `union`, and the observed builds `b_observed` and
`union_observed`, which say which Dense cells are crossovers) and select
`-m "not trial_store"`: every other test reads them, its ids and order from the releases,
loads nothing Trial-only, and writes nothing to them. `SPLICE_EQUIVALENCE_REACH` names a
JSON file the module writes: which of the cases left to real data it reached, with counts.

**`se`, difference 9 (ruling 10).** Where a release's `se` is `int8_residual`, every SE is
compared decoded, in log, within both releases' SE error bounds: a residual plane's half
step, every cell of it, an added Analysis's included, coded from the exact value (the
Increment's `se_exact`), plus each decoded `float32`'s own spacing; a `float16` plane's own
rounding; and on an imputed cell each release's input bound (`_input_bound`). So an added
Analysis's coefficients and codes may differ from the union's, and so may a kept one's,
whose cells decode against the release's EAF; kept SE stays `R_B`'s byte for byte. The
union's `se` plan may differ too (another range, or `float16`): permitted, and recorded in
the reach record. The Trial builds `R_B` residual (`splice_releases.residual_se`: only the
byte comparison is set aside) with SEs that follow the EAF (`varied_se`), and the union as
a build chooses, which is the same plan, as on the owner's real data.

**`eaf`, D2's bound.** A coded cell is a float64 logit with half its release's step; an
exact exception is its `float32` value, which both builds hold from the same source
value, so two exceptions compare equal and an exception against a coded cell within the
coded side's half step. The one widening: a **crossover** cell, whose value completion
took from a coded Overflow cell of the observed build (named by that build), carries its
release's half step as well, plus the decoded `float32`'s own rounding (real-data round 1:
368 Dense cells, each a crossover exception within it); an exact Increment cell carried
into the splice does not.

**Reached by the Trial build:** a union `residual_range` other than R_B's (2.0 against
0.5, difference 3), and added and kept SEs that decode other than the union's (difference
9). A union `se` plan other than R_B's is compared by the same rule (tested against the
Increment's `float16` plane) and recorded, not reached; and a Dense reference row only I
observes with an EAF, one of the two one-sided rows §7's names are tested at
(`_one_sided_alids`). **Not reached, so covered only by the real-data run:** Rho products
that block differently (every pair here is bitwise the union's); difference 5's two gate
cases (an overlap or variance gate deciding one reference and not the other: B's Analyses
observe nearly every panel row, so both overlaps are full); and §7's opposite-allele-order
pair.
"""

from __future__ import annotations

import functools
import json
import os
import sqlite3
import sys
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from opengwasdb.encoding.codec import (
    decoded_se_allowance,
    eaf_logits_agree,
    exact_eaf_allowance,
    exact_eaf_logits,
    exception_values,
    stored_eaf_logits,
)
from opengwasdb.layouts.hybrid.splice import plan_splice
from opengwasdb.query import query_store
from opengwasdb.store import open_store
from opengwasdb.store.fingerprint import release_fingerprint
from opengwasdb.store.query_digests import array_differences, projected_arrays, reference_of
from opengwasdb.store_reader.analyses import read_analyses
from opengwasdb.store_reader.encoding.plan import EAF_CODE_MAX, EAF_CODE_MIN, EAF_EXCEPTION
from opengwasdb.store_reader.hybrid import dense_to_shared_path
from opengwasdb.store_reader.manifest import release_spaces
from opengwasdb.store_reader.release import release_arrays

TRIAL = not os.environ.get("SPLICE_EQUIVALENCE")
trial_only = pytest.mark.trial_store

B = ("a", "c", "e")
ADDED = ("b", "d")

#: The Trial's named rows, by panel row: kept blank, named twice, I blank, agreed.
NAMED_ROWS = (30, 40, 50, 60)

#: The panel row B's sources name one way and I's another (`rs700000008`, `rs700000009`):
#: the splice withholds it (§7) and the union names it first-come, so the splice's
#: dispute record must list it (#522 fix round 8, 1).
TWO_NAMES_ROW = 80


def _two_names_alid() -> str:
    from clump_stores import panel_rows

    return panel_rows()[TWO_NAMES_ROW].alid


def _named_alids() -> tuple[str, ...]:
    """The Trial's named rows' ALIDs, read from its panel when a Trial test asks."""
    from clump_stores import panel_rows

    rows = panel_rows()
    return tuple(rows[i].alid for i in NAMED_ROWS)


def _one_sided_alids() -> tuple[str, str]:
    """Two reference-panel rows outside the LD block, so both releases' Dense axes hold
    them and completion imputes neither: the first only I's sources observe, the second
    only B's (`_left_out`). Each is named only on its side: a value against nothing is no
    collision, and the union names it (§7)."""
    from clump_stores import _block_ld, panel_rows

    snvs = [r for r in panel_rows() if len(r.ref) == len(r.alt) == 1]
    taken = set(_block_ld()[0]) | set(_named_alids()) | {_two_names_alid()}
    picks = [r.alid for r in snvs[::2][35:] if r.alid not in taken]
    return picks[0], picks[1]


def _left_out() -> dict[str, frozenset[str]]:
    """Each source's rows left out, so `_one_sided_alids` are each observed on one side."""
    only_i, only_b = _one_sided_alids()
    return {**dict.fromkeys(B, frozenset({only_i})), **dict.fromkeys(ADDED, frozenset({only_b}))}


def _trial_names() -> dict[tuple[str, str], str]:
    """Each `(analysis_id, ALID)` source row's rsID (module docstring)."""
    kept_blank, named_twice, i_blank, agreed = _named_alids()
    only_i, only_b = _one_sided_alids()
    return {
        ("b", kept_blank): "rs700000001",
        ("a", named_twice): "rs700000002", ("b", named_twice): "rs700000002",
        ("d", named_twice): "rs700000003",
        ("a", i_blank): "rs700000004",
        ("a", agreed): "rs700000005", ("b", agreed): "rs700000005",
        ("b", only_i): "rs700000006", ("a", only_b): "rs700000007",
        ("a", _two_names_alid()): "rs700000008", ("b", _two_names_alid()): "rs700000009",
    }

#: `analyses.tsv`'s columns permitted to differ, by the difference that permits them.
ORIENTATION = ("eaf_orientation", "eaf_orientation_r", "eaf_orientation_n")  # 5
INDEX = ("analysis_index",)  # 1

#: Permitted difference 4's bound, 0 (bitwise): measured on the Trial Store on 29 Nov 2026,
#: and on the owner's real data at 80f65772 (0 of the pairs differ, the largest difference
#: 0.0), which the orchestrator ruled the real-data bound (29 Nov 2026).
RHO_TOLERANCE = 0.0


@pytest.fixture(scope="module")
def releases(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """R_B, the Increment, R_splice and R_union, built once for the module; or, on real
    data, the four `SPLICE_EQUIVALENCE` names."""
    if not TRIAL:
        named = json.loads(os.environ["SPLICE_EQUIVALENCE"])
        return {key: Path(named[key]) for key in (
            "b", "increment", "splice", "union", "b_observed", "union_observed")}
    return _trial_releases(tmp_path_factory.mktemp("equivalence"))


def _trial_releases(root: Path) -> dict[str, Path]:
    from clump_stores import LD_STORE, analysis_rows
    from splice_increments import build_increment_observed, source_panel
    from splice_releases import SUBSET, build_published, subset_list, varied_se

    from opengwasdb.completion.ld_panel import PanelSource
    from opengwasdb.completion.options import CompletionOptions
    from opengwasdb.layouts.hybrid.complete import complete_hybrid_store
    from opengwasdb.layouts.hybrid.splice import SubsetInput, splice_release

    names, left_out = _trial_names(), _left_out()
    r_b = build_published(root / "b", B, names, "drop", se=varied_se, residual=True,
                          left_out=left_out)
    union = build_published(root / "union", None, names, "drop", se=varied_se,
                            left_out=left_out)
    rows = analysis_rows()
    observed = build_increment_observed(root / "i", r_b, {
        aid: [r for r in rows[aid] if r.alid not in left_out[aid]] for aid in ADDED},
                                        ancestry={"b": "EUR", "d": "AFR"}, names=names,
                                        on_rsid_conflict="drop", se=varied_se)
    increment = root / "i" / "increment.opengwasdb"
    complete_hybrid_store(observed, increment, PanelSource(source_panel(r_b), ancestry="EUR"),
                          CompletionOptions(min_cor=0.0, release_id="increment"))
    spliced = root / "spliced.opengwasdb"
    splice_release(r_b, spliced, add=increment, ld_stores={"EUR": str(LD_STORE)},
                   indexed_subsets={SUBSET: SubsetInput(subset_list(root / "b"), "skip")})
    return {"b": r_b, "increment": increment, "splice": spliced, "union": union,
            "b_observed": root / "b" / "observed" / "observed.opengwasdb",
            "union_observed": root / "union" / "observed" / "observed.opengwasdb"}


# ── reading a release, keyed by analysis_id and ALID ─────────────────────────


def _manifest(release: Path, name: str = "manifest.json") -> dict[str, Any]:
    data: dict[str, Any] = json.loads((release / name).read_text())
    return data


def _step(release: Path) -> float:
    return float(_manifest(release)["encoding"]["eaf"]["residual_range"]) / 127


def _delta(*releases: Path) -> float:
    """D2's bound: each release's half step, `r/254`, read from its manifest."""
    return sum(_step(r) / 2 for r in releases)


def _rows(release: Path) -> dict[str, dict[str, str]]:
    return {row["analysis_id"]: row for row in read_analyses(release / "analyses.tsv").rows}


def _order(release: Path) -> list[str]:
    return [r["analysis_id"] for r in sorted(_rows(release).values(),
                                             key=lambda r: int(r["analysis_index"]))]


def _records(release: Path) -> list[Any]:
    with closing(open_store(release).variant_axis(aliases=False)) as axis:
        return list(axis.records())


def _alids(release: Path) -> np.ndarray:
    return np.asarray([r.alid for r in _records(release)], dtype=object)


def _dense_alids(release: Path) -> np.ndarray:
    return _alids(release)[np.load(dense_to_shared_path(release))]


def _bits(values: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(values).view(f"u{values.dtype.itemsize}")


def _added_ids(release: Path) -> frozenset[str]:
    """The Analyses a release took from an Increment, by its last lineage entry; none for
    a release no splice wrote."""
    lineage = _manifest(release)["provenance"].get("lineage") or []
    return frozenset(lineage[-1]["added"]) if lineage else frozenset()


def _se_half(release: Path, decoded: np.ndarray) -> np.ndarray:
    """Each decoded SE's bound against the exact source value, in log, before its own
    `float32` spacing (difference 9): a residual plane's half step, every cell of which,
    an added Analysis's included, is coded from the exact value (the Increment's
    `se_exact`, #522); a `float16` plane's own rounding, bounded by the `float16` spacing
    at the value."""
    se = open_store(release).manifest.encoding.se
    d = np.abs(np.asarray(decoded, dtype=np.float32)).astype(np.float64)
    if se.is_residual:
        return np.full(d.shape, float(se.step) / 2.0)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        rounded = np.log1p(np.spacing(d.astype(np.float16)).astype(np.float64) / d)
    out: np.ndarray = np.where(np.isfinite(rounded), rounded, 0.0)
    return out


def _se_allowance(release: Path, decoded: np.ndarray) -> np.ndarray:
    """`_se_half`, plus the decoded value's own `float32` spacing
    (`codec.decoded_se_allowance`)."""
    return decoded_se_allowance(decoded, _se_half(release, decoded))


def _se_agree(a: np.ndarray, allow_a: np.ndarray, b: np.ndarray, allow_b: np.ndarray
              ) -> np.ndarray:
    """Each SE two releases agree on: both absent, equal, or within both allowances in
    log (difference 9)."""
    x, y = np.asarray(a, np.float64), np.asarray(b, np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        near = np.abs(np.log(x) - np.log(y)) <= np.asarray(allow_a) + np.asarray(allow_b)
    out: np.ndarray = (np.isnan(x) & np.isnan(y)) | (x == y) | near
    return out


def _input_bound(release: Path, inputs: np.ndarray, from_increment: bool) -> float:
    """The most any of `inputs`, an imputed SE's observed SEs as `release` holds them, moved
    from its exact value, in log: what the median of them can move by (ADR 0109 §8a).

    Each input's own bound, at that input: a residual plane's half step (completion keeps
    its source's plan); a `float16` value's rounding, half its `float16` spacing,
    subnormals included; and for an added Analysis, whose inputs were the Increment's
    `float16` and are held here coded from their exact values, a whole `float16` spacing at the held
    value, which bounds half the spacing at the Increment's whatever binade the coding
    crossed. Plus the `float32` a reader decodes each to, half its spacing. 0 for no
    input."""
    held = np.abs(np.asarray(inputs, dtype=np.float32))
    held = held[np.isfinite(held) & (held > 0)]
    if not held.size:
        return 0.0
    value = held.astype(np.float64)
    with np.errstate(over="ignore"):
        rounding16 = np.spacing(held.astype(np.float16)).astype(np.float64)
    decoded = np.log1p(np.spacing(held).astype(np.float64) / 2.0 / value)
    se = open_store(release).manifest.encoding.se
    if from_increment:
        own = np.log1p(rounding16 / (value - rounding16))
    elif se.is_residual:
        own = np.full(value.shape, float(se.step) / 2.0)
    else:
        own = np.log1p(rounding16 / 2.0 / (value - rounding16 / 2.0))
    return float((own + decoded).max())


@functools.cache
def _ld_blocks(release: Path) -> tuple[np.ndarray, ...]:
    """The Dense rows of each LD block the release was completed against, read from the
    panel its completion records: an imputed SE's inputs are its Analysis's observed SEs
    in its block (`completion.block.complete_block_for_analysis`)."""
    from opengwasdb.completion.ld_panel import list_all_blocks
    from opengwasdb.model.ld_panel_files import list_chromosomes

    completion = _manifest(release, "dense/manifest.json")["provenance"]["completion"]
    panel, ancestry = completion["ld_panel_path"], completion["ancestry"]
    rows = {str(alid): i for i, alid in enumerate(_dense_alids(release))}
    return tuple(np.array([rows[a] for a in block.alids if a in rows], dtype=np.int64)
                 for chrom in list_chromosomes(panel, ancestry)
                 for block in list_all_blocks(panel, ancestry, chrom))


@functools.cache
def _input_bounds(splice: Path, union: Path) -> dict[Path, dict[str, np.ndarray]]:
    """Per release, per Analysis, each imputed cell's input bound (`_row_bounds`), 0 on
    every other cell."""
    rows = _row_bounds(splice, union)
    return {release: {aid: np.where(_dense(release, {})[aid]["imputed"] == 1, bound, 0.0)
                      for aid, bound in held.items()}
            for release, held in rows.items()}


@functools.cache
def _row_bounds(splice: Path, union: Path) -> dict[Path, dict[str, np.ndarray]]:
    """Per release, per Analysis, each Dense row's input bound (difference 9 on an imputed
    cell): an imputed SE is `median(se_obs·√het)/√het` over its block's observed SEs, and a
    median moves no further in log than its inputs, so where the two releases' inputs
    differ each imputed cell carries the largest bound of its block's inputs as its
    release holds them (`_input_bound`). An added Analysis's inputs always differ (the
    Increment's `float16`, the union's decoded); a kept one's only in a block whose own
    observed SEs differ between the releases (`_inputs_differ`)."""
    got, want = _dense(splice, {}), _dense(union, {})
    added, blocks = _added_ids(splice), _ld_blocks(union)
    out: dict[Path, dict[str, np.ndarray]] = {splice: {}, union: {}}
    for aid in want:
        mine, theirs = got[aid], want[aid]
        differ = _inputs_differ(mine, theirs, blocks) if aid not in added else np.ones(
            len(blocks), dtype=bool)
        observed = _observed_in_both(mine, theirs)
        for release, cells, increment in ((splice, mine, aid in added), (union, theirs, False)):
            out[release][aid] = _block_bounds(release, cells, observed, differ, blocks,
                                              increment)
    return out


#: The largest SE a release stores (`SE_FLOAT16_MAX`): `storable` leaves a fill above it
#: out and counts it (`completion.se_out_of_range.imputed`).
SE_STORED_MAX = 65504.0


def _out_of_range_fills(release: Path) -> dict[str, int | None]:
    """Per Analysis, the fills the release's completion left out for an SE above 65,504,
    from `completion.se_out_of_range.imputed` (one count per `analysis_index`); None
    where the release records no such count."""
    record = _manifest(release, "dense/manifest.json")["provenance"].get(
        "completion", {}).get("se_out_of_range", {})
    counts, order = record.get("imputed") if isinstance(record, dict) else None, _order(release)
    if not isinstance(counts, list) or len(counts) != len(order):
        return dict.fromkeys(order)
    return {aid: (None if n is None else int(n)) for aid, n in zip(order, counts, strict=True)}


@functools.cache
def _left_out_fills(splice: Path, union: Path) -> dict[str, np.ndarray]:
    """Per Analysis, the Dense rows one release filled and the other left empty for a
    fill's SE above 65,504 (ADR 0109 §8a), checked per cell: the cell is imputed where it
    is held; its held SE lies within both releases' bounds of 65,504 (the holder's coding
    allowance, and each release's input bound from the block that imputes it), the only
    way an imputed SE can fall on opposite sides of the cutoff, since every other filter
    on a fill reads `z` alone; and the release that left it out records at least as many
    out-of-range fills for that Analysis as it leaves such cells. The count is per
    Analysis, not per cell, and a fill left out where a crossover later folds an
    observation is counted but leaves no empty cell, so it can only be a lower bound."""
    got, want = _dense(splice, {}), _dense(union, {})
    bounds = _row_bounds(splice, union)
    cells = {splice: got, union: want}
    records = {splice: _out_of_range_fills(splice), union: _out_of_range_fills(union)}
    out: dict[str, np.ndarray] = {}
    for aid in want:
        mask = np.zeros(len(want[aid]["se"]), dtype=bool)
        for holder, other in ((splice, union), (union, splice)):
            held, empty = cells[holder][aid], cells[other][aid]
            rows = np.flatnonzero((held["imputed"] == 1) & np.isfinite(held["se"])
                                  & np.isnan(empty["se"]))
            reach = (held["se_allowance"][rows] + bounds[holder][aid][rows]
                     + bounds[other][aid][rows])
            with np.errstate(divide="ignore", invalid="ignore"):
                near = np.abs(np.log(held["se"][rows].astype(np.float64))
                              - np.log(SE_STORED_MAX)) <= reach
            count = records[other].get(aid)
            if count is not None and int(near.sum()) <= count:
                mask[rows[near]] = True
        out[aid] = mask
    return out


def _owners(blocks: tuple[np.ndarray, ...], n_rows: int) -> np.ndarray:
    """Each Dense row's block, -1 for none: a boundary row two blocks share belongs to the
    block that starts there, the later one (ruling, 5 Nov), which imputes it."""
    owner = np.full(n_rows, -1, dtype=np.int64)
    for i, rows in enumerate(blocks):
        owner[rows] = i
    return owner


def _block_bounds(release: Path, cells: dict[str, np.ndarray], observed: np.ndarray,
                  differ: np.ndarray, blocks: tuple[np.ndarray, ...], increment: bool
                  ) -> np.ndarray:
    """Each Dense row's input bound from the block that owns it (`_owners`), where that
    block's own inputs differ (`differ`, one verdict per block): the largest of its
    inputs' bounds (`_input_bound`); 0 elsewhere."""
    out = np.zeros(len(cells["se"]))
    owner = _owners(blocks, len(out))
    for i, rows in enumerate(blocks):
        if not len(rows) or not differ[i]:
            continue
        bound = _input_bound(release, cells["se"][rows[observed[rows]]], increment)
        out[owner == i] = bound
    return out


def _imputed_bounds(release: Path, cells: dict[str, np.ndarray], observed: np.ndarray,
                    differ: np.ndarray, blocks: tuple[np.ndarray, ...], increment: bool
                    ) -> np.ndarray:
    """Each imputed cell's input bound (`_block_bounds`); 0 on every other cell."""
    bounds = _block_bounds(release, cells, observed, differ, blocks, increment)
    out: np.ndarray = np.where(cells["imputed"] == 1, bounds, 0.0)
    return out


def _observed_in_both(mine: dict[str, np.ndarray], theirs: dict[str, np.ndarray]
                      ) -> np.ndarray:
    """Each Dense row observed, and holding a finite SE, in both releases."""
    return ((mine["imputed"] == 0) & (theirs["imputed"] == 0) & np.isfinite(mine["se"])
            & np.isfinite(theirs["se"]))


def _inputs_differ(mine: dict[str, np.ndarray], theirs: dict[str, np.ndarray],
                   blocks: tuple[np.ndarray, ...]) -> np.ndarray:
    """One verdict per block: whether one of the block's own inputs, an observed SE of
    this Analysis at one of its rows, differs between the releases, bit for bit. Decided
    from that block's rows alone, so a neighbour's differing inputs never reach it
    through the boundary rows the two share. An input is a cell observed and finite in
    both: a cell one release left empty is a difference of its own (ADR 0109 §8a)."""
    differs = _observed_in_both(mine, theirs) & (_bits(mine["se"]) != _bits(theirs["se"]))
    return np.array([bool(len(rows)) and bool(differs[rows].any()) for rows in blocks],
                    dtype=bool)


def _eaf_cells(group: Any, codes: np.ndarray, baseline: np.ndarray, step: float,
               keys: np.ndarray, crossover: np.ndarray | None = None
               ) -> tuple[np.ndarray, np.ndarray]:
    """Coded `eaf` cells as float64 logits and allowances (`codec.stored_eaf_logits`). An
    exception in a `crossover` cell, whose value completion took from the observed
    build's coded Overflow cell, decoded and rounded to `float32`, carries this release's
    half step and that value's own rounding (`codec.exact_eaf_allowance`; module
    docstring)."""
    table = (np.asarray(group["eaf_exception_index"][:], np.int64),
             np.asarray(group["eaf_exception_value"][:], np.float32))
    held = exception_values(*table, keys)
    logits, allowance = stored_eaf_logits(codes, baseline, step, held)
    if crossover is not None:
        carried = (np.asarray(codes) == EAF_EXCEPTION) & crossover
        allowance = allowance + np.where(carried, step / 2 + exact_eaf_allowance(held), 0.0)
    return logits, allowance


Crossovers = dict[str, frozenset[int]]


def _crossovers(observed: Path, completed: Path, ids: Any = None) -> Crossovers:
    """Each Analysis's crossover Dense rows: the variants its observed build stored in the
    Overflow as a residual code (an exception there was exact, and stays exact), which the
    completed release holds as Dense rows (ADR 0109 Context); for `ids` only where given."""
    group = release_arrays(observed)["ragged"]
    residual = open_store(observed).manifest.encoding.eaf.is_residual and "eaf" in group
    offsets = np.asarray(group["offsets"][:], np.int64)
    variants = np.asarray(group["variant_index"][:], np.int64)
    codes = np.asarray(group["eaf"][:]).astype(np.int64) if residual else None
    rows = {str(alid): i for i, alid in enumerate(_dense_alids(completed))}
    alids = _alids(observed)
    out: Crossovers = {}
    for i, aid in enumerate(_order(observed)):
        if ids is not None and aid not in ids:
            continue
        lo, hi = int(offsets[i]), int(offsets[i + 1])
        coded = (np.zeros(hi - lo, dtype=bool) if codes is None else
                 (codes[lo:hi] >= EAF_CODE_MIN) & (codes[lo:hi] <= EAF_CODE_MAX))
        out[aid] = frozenset(rows[str(a)] for a in alids[variants[lo:hi][coded]]
                             if str(a) in rows)
    return out


def _kept_ids(releases: dict[str, Path]) -> set[str]:
    """The splice's kept Analyses: R_B's, less every id the Increment holds, a replaced
    one included, whose cells are the Increment's."""
    return set(_rows(releases["b"])) - set(_rows(releases["increment"]))


def _crossings(releases: dict[str, Path]) -> tuple[Crossovers, Crossovers]:
    """The splice's crossovers (its kept Analyses', from R_B's observed build) and the
    union's, read once per set of releases (`_crossings_of`)."""
    return _crossings_of(*(releases[k] for k in (
        "b", "increment", "b_observed", "splice", "union_observed", "union")))


@functools.cache
def _crossings_of(b: Path, increment: Path, b_observed: Path, splice: Path,
                  union_observed: Path, union: Path) -> tuple[Crossovers, Crossovers]:
    """`_crossings`, cached by the releases' paths: reading both observed builds' Overflow
    took 336 s a call on the owner's real data, and three tests ask (real-data round 1,
    item 5). Nothing writes a release this module reads, so a path names one content."""
    kept = _kept_ids({"b": b, "increment": increment})
    return (_crossovers(b_observed, splice, kept), _crossovers(union_observed, union))


def _dense(release: Path, crossovers: Crossovers) -> dict[str, dict[str, np.ndarray]]:
    """Each Analysis's Dense column: z, se decoded, imputed, eaf logits and allowances."""
    from ogquery.encoding.planes import DenseSePlane, DenseZPlane

    group = release_arrays(release / "dense")
    encoding = open_store(release / "dense").manifest.encoding
    n_rows, n = (int(x) for x in group["imputed"].shape)
    z = np.asarray(DenseZPlane.open(group, encoding).band(0, n_rows))
    se = np.asarray(DenseSePlane.open(group, encoding).band(0, n_rows))
    codes = np.asarray(group["eaf"][:])
    baseline = np.broadcast_to(np.asarray(group["eaf_baseline"][:], np.float32)[:, None],
                               codes.shape)
    keys = np.arange(n_rows, dtype=np.int64)[:, None] * n + np.arange(n)[None, :]
    order = _order(release)
    mask = np.zeros(codes.shape, dtype=bool)
    for i, aid in enumerate(order):
        mask[list(crossovers.get(aid, ())), i] = True
    logits, allowance = _eaf_cells(group, codes, baseline, _step(release), keys, mask)
    imputed = np.asarray(group["imputed"][:])
    return {aid: {"z": z[:, i], "se": se[:, i], "imputed": imputed[:, i],
                  "eaf": logits[:, i], "allowance": allowance[:, i],
                  "se_allowance": _se_allowance(release, se[:, i])}
            for i, aid in enumerate(order)}


def _overflow(release: Path) -> dict[str, dict[str, tuple[Any, ...]]]:
    """Every Overflow association by `analysis_id`, then ALID: z, se, status decoded;
    eaf as a float64 logit with its allowance."""
    from ogquery.associations.cells import Cells
    from ogquery.associations.csr import CsrReader

    reader = CsrReader.open(release, open_store(release).manifest.encoding,
                            source=str(release), requires_mask=False)
    group = release_arrays(release)["ragged"]
    offsets = np.asarray(group["offsets"][:], np.int64)
    variants = np.asarray(group["variant_index"][:], np.int64)
    logits, allowance = _eaf_cells(
        group, np.asarray(group["eaf"][:]),
        np.asarray(group["eaf_baseline"][:], np.float32)[variants], _step(release),
        np.arange(len(variants), dtype=np.int64))
    alids = _alids(release)
    out: dict[str, dict[str, tuple[Any, ...]]] = {}
    for i, aid in enumerate(_order(release)):
        found = reader.read(Cells.analysis(i), expect_spaces=release_spaces(release))
        lo = int(offsets[i])
        se_allow = _se_allowance(release, np.asarray(found.se))
        out[aid] = {
            str(alids[v]): (float(z), float(se), int(st), float(logits[lo + k]),
                            float(allowance[lo + k]), float(se_allow[k]))
            for k, (v, z, se, st) in enumerate(zip(found.variant_index, found.z, found.se,
                                                   found.status, strict=True))
        }
    return out


# ── the comparisons, one function each, every test through them ──────────────


def axis_differences(splice: Path, union: Path) -> list[str]:
    got, want = _alids(splice), _alids(union)
    if len(got) != len(want) or not np.array_equal(got, want):
        return [f"axis: {len(got)} rows against the union's {len(want)}, or out of order"]
    if not np.array_equal(np.load(dense_to_shared_path(splice)),
                          np.load(dense_to_shared_path(union))):
        return ["axis: dense_to_shared is not the union's"]
    return []


def name_differences(splice: Path, union: Path, permitted: set[str]) -> list[str]:
    """Each row whose rsID or `source_alid` is not the union's, unless it is one of the
    `permitted` (difference 6): a SOURCE blank kept against a name only I gave."""
    got = {r.alid: (r.rsid, r.source_alid) for r in _records(splice)}
    found = []
    for record in _records(union):
        mine = got.get(record.alid)
        if mine != (record.rsid, record.source_alid) and not (
            record.alid in permitted and mine == (None, record.source_alid)
        ):
            found.append(f"names: {record.alid} is {mine}, the union's "
                         f"{(record.rsid, record.source_alid)}")
    return found


def dense_differences(
    splice: Path, union: Path, crossings: tuple[Crossovers, Crossovers]
) -> list[str]:
    """Every Dense cell: z and imputed exactly; se within both releases' bounds in log
    (`_se_agree`, difference 9), an imputed cell's with each release's input bound where
    the inputs differ (`_input_bounds`); eaf absent where the union's is, then within each
    side's allowance in float64 logit (`codec.eaf_logits_agree`). A cell one release filled
    and the other did not is a difference, but where the other left the fill out for an
    SE above 65,504 (`_left_out_fills`, ADR 0109 §8a)."""
    got, want = _dense(splice, crossings[0]), _dense(union, crossings[1])
    bounds, left_out = _input_bounds(splice, union), _left_out_fills(splice, union)
    found = []
    for aid in want:
        mine, theirs, kept = got[aid], want[aid], ~left_out[aid]
        for name in ("z", "imputed"):
            rows = np.flatnonzero(kept & (_bits(theirs[name]) != _bits(mine[name])))
            found += [f"dense {name}: {aid} row {int(r)}" for r in rows]
        apart = kept & ~_se_agree(theirs["se"], theirs["se_allowance"] + bounds[union][aid],
                                  mine["se"], mine["se_allowance"] + bounds[splice][aid])
        found += [f"dense se: {aid} row {int(r)}" for r in np.flatnonzero(apart)]
        absent = kept & (np.isnan(theirs["eaf"]) != np.isnan(mine["eaf"]))
        found += [f"dense eaf missingness: {aid} row {int(r)}" for r in np.flatnonzero(absent)]
        apart = kept & ~absent & ~eaf_logits_agree(theirs["eaf"], theirs["allowance"],
                                                   mine["eaf"], mine["allowance"])
        found += [f"dense eaf: {aid} row {int(r)}" for r in np.flatnonzero(apart)]
    return found


def overflow_differences(splice: Path, union: Path) -> list[str]:
    got, want = _overflow(splice), _overflow(union)
    found = []
    for aid, cells in want.items():
        if set(got[aid]) != set(cells):
            found.append(f"overflow: {aid} holds other variants")
            continue
        for alid, (z, se, status, logit, allow, se_allow) in cells.items():
            gz, gse, gstatus, glogit, gallow, gse_allow = got[aid][alid]
            if (gz, gstatus) != (z, status) or not _se_agree(
                    np.array([se]), np.array([se_allow]), np.array([gse]),
                    np.array([gse_allow])).all():
                found.append(f"overflow: {aid} {alid} z/se/status")
            elif np.isnan(logit) != np.isnan(glogit) or not eaf_logits_agree(
                    np.array([logit]), np.array([allow]), np.array([glogit]),
                    np.array([gallow])).all():
                found.append(f"overflow eaf: {aid} {alid}")
    return found


def _subset_names(release: Path) -> list[str]:
    held = release_arrays(release / "dense")
    return sorted(held["indexed_subsets"].group_keys()) if "indexed_subsets" in held else []


def subset_differences(
    splice: Path, union: Path, crossings: tuple[Crossovers, Crossovers]
) -> list[str]:
    """Every Indexed Variant Subset cell, keyed by ALID and `analysis_id`, of the same
    subsets in both releases."""
    names = _subset_names(union)
    if _subset_names(splice) != names:
        return [f"subsets: {_subset_names(splice)}, the union's {names}"]
    found, bounds, permitted = [], _input_bounds(splice, union), _left_out_cells(splice, union)
    for name in names:
        want = _subset(union, name, crossings[1], bounds[union])
        got = _subset(splice, name, crossings[0], bounds[splice])
        for key, cell in want.items():
            mine = got.get(key)
            if key in permitted:
                continue
            if mine is None or mine[:2] != cell[:2] or mine[3] != cell[3] or not _se_agree(
                    np.array([cell[2]]), np.array([cell[6]]), np.array([mine[2]]),
                    np.array([mine[6]])).all() or not eaf_logits_agree(
                    np.array([cell[4]]), np.array([cell[5]]), np.array([mine[4]]),
                    np.array([mine[5]])).all():
                found.append(f"subset {name}: {key} is {mine}, the union's {cell}")
        if len(got) != len(want):
            found.append(f"subset {name}: {len(got)} cells, the union's {len(want)}")
    return found


def _left_out_cells(splice: Path, union: Path) -> set[tuple[str, str]]:
    """`_left_out_fills`'s cells as (ALID, `analysis_id`) pairs, as the subset and tier
    comparisons key them."""
    alids = _dense_alids(union)
    return {(str(alids[row]), aid) for aid, mask in _left_out_fills(splice, union).items()
            for row in np.flatnonzero(mask)}


def _subset(release: Path, name: str, crossovers: Crossovers, inputs: dict[str, np.ndarray]
            ) -> dict[tuple[str, str], tuple[Any, ...]]:
    group = release_arrays(release / "dense")["indexed_subsets"][name]
    slots = np.asarray(group["variant_index"][:], np.int64)
    alids = _dense_alids(release)[slots]
    z = np.asarray(group["z"][:])
    keys = np.arange(z.size, dtype=np.int64).reshape(z.shape)
    overflow = exception_values(np.asarray(group["z_overflow_index"][:], np.int64),
                                np.asarray(group["z_overflow_value"][:], np.float32), keys)
    baseline = np.broadcast_to(np.asarray(group["eaf_baseline"][:], np.float32)[None, :],
                               z.shape)
    mask = np.asarray([[int(row) in crossovers.get(aid, ()) for row in slots]
                       for aid in _order(release)], dtype=bool).reshape(z.shape)
    logits, allowance = _eaf_cells(group, np.asarray(group["eaf"][:]), baseline,
                                   _step(release), keys, mask)
    imputed = np.asarray(group["imputed"][:])
    order = _order(release)
    decoded = _subset_se(release, group, keys)
    se_allow = _se_allowance(release, decoded) + np.stack(
        [inputs[aid][slots] for aid in order])
    return {
        (str(alids[j]), aid): (int(z[i, j]), _finite(overflow[i, j]), float(decoded[i, j]),
                               int(imputed[i, j]), float(logits[i, j]), float(allowance[i, j]),
                               float(se_allow[i, j]))
        for i, aid in enumerate(order) for j in range(z.shape[1])
    }


def _subset_se(release: Path, group: Any, keys: np.ndarray) -> np.ndarray:
    """A subset's SEs decoded by the Store Reader's decoder: against the subset's own
    decoded EAF and coefficients where its `se` is residual."""
    from ogquery.encoding.codec import EafExceptionTable, SeExceptionTable, StoreDecoder

    encoding = open_store(release / "dense").manifest.encoding
    codes = np.asarray(group["se"][:])
    if not encoding.se.is_residual:
        return codes.astype(np.float32)
    per_slot = {name: np.broadcast_to(np.asarray(group[name][:], np.float32)[None, :],
                                      codes.shape)
                for name in ("eaf_baseline", "eaf_reference") if name in group}
    eaf = StoreDecoder(encoding, eaf_exceptions=EafExceptionTable.read(group)).decode_eaf(
        np.asarray(group["eaf"][:]), baseline=per_slot["eaf_baseline"], positions=keys,
        imputed=np.asarray(group["imputed"][:]), reference=per_slot.get("eaf_reference"))
    decoded: np.ndarray = StoreDecoder(
        encoding, se_exceptions=SeExceptionTable.read(group)).decode_se(
        codes, eaf=eaf, analysis_index=np.broadcast_to(
            np.arange(codes.shape[0])[:, None], codes.shape),
        coefficients=np.asarray(group["se_coefficients"][:]), positions=keys)
    return decoded


def _finite(value: Any) -> float | None:
    return float(value) if np.isfinite(value) else None


def tier_differences(
    splice: Path, union: Path, crossings: tuple[Crossovers, Crossovers]
) -> list[str]:
    """Every Top-Hit tier row of both components, with its Clump assignment (each named
    group's lead offset or marker, and r), keyed by tier, `analysis_id` and ALID. A tier
    `eaf` is its grid cell decoded to `float32`: within the two cells' allowances, as the
    cell comparison classifies them (coded or exact, crossover or not), plus each
    value's own rounding; its `se` within both releases' SE bounds (difference 9)."""
    found, bounds, permitted = [], _input_bounds(splice, union), _left_out_cells(splice, union)
    for component in ("dense", "ragged"):
        want = _tier(union, component, _cell_allowances(union, component, crossings[1]),
                     bounds[union])
        got = _tier(splice, component, _cell_allowances(splice, component, crossings[0]),
                    bounds[splice])
        for key in sorted(set(want) | set(got)):
            if component == "dense" and (key[2], key[1]) in permitted:
                continue
            a, b = want.get(key), got.get(key)
            if a is None or b is None or a[:-4] != b[:-4] or not _se_agree(
                    np.array([a[-4]]), np.array([a[-3]]), np.array([b[-4]]),
                    np.array([b[-3]])).all() or not _tier_eaf_agree(a, b):
                found.append(f"tier {component}: {key} is {b}, the union's {a}")
    return found


def _cell_allowances(
    release: Path, component: str, crossovers: Crossovers
) -> dict[tuple[str, int], float]:
    """Each grid cell's eaf allowance, by `analysis_id` and the tier's own index (a Dense
    row, or a shared row for the Overflow)."""
    if component == "dense":
        return {(aid, row): float(allowance) for aid, cells in _dense(release, crossovers).items()
                for row, allowance in enumerate(cells["allowance"])}
    rows = {str(alid): i for i, alid in enumerate(_alids(release))}
    return {(aid, rows[alid]): cell[4] for aid, cells in _overflow(release).items()
            for alid, cell in cells.items()}


def _tier_eaf_agree(a: tuple[Any, ...], b: tuple[Any, ...]) -> bool:
    pa, pb = np.array([a[-2]], np.float32), np.array([b[-2]], np.float32)
    return bool(eaf_logits_agree(exact_eaf_logits(pa), exact_eaf_allowance(pa) + a[-1],
                                 exact_eaf_logits(pb), exact_eaf_allowance(pb) + b[-1])[0])


def _tier(release: Path, component: str, allowances: dict[tuple[str, int], float],
          inputs: dict[str, np.ndarray]) -> dict[tuple[str, ...], tuple[Any, ...]]:
    group = release_arrays(release / "dense" if component == "dense" else release)["top_hits"]
    alids = _dense_alids(release) if component == "dense" else _alids(release)
    order = _order(release)
    out: dict[tuple[str, ...], tuple[Any, ...]] = {}
    for tier in group.group_keys():
        t = group[tier]
        index = np.asarray(t["variant_index"][:], np.int64)
        analyses = np.asarray(t["analysis_index"][:], np.int64)
        names, lead, r = _clumps(t)
        columns = {name: np.asarray(t[name][:]) for name in ("z", "se", "imputed", "eaf")
                   if name in t}
        for k in range(len(index)):
            aid = order[int(analyses[k])]
            # The lead is an offset into the Analysis's own clump slice, whose rows are
            # the union's in the same order once the tiers match: compared as stored.
            se = columns["se"][k : k + 1]
            out[(tier, aid, str(alids[index[k]]))] = (
                float(columns["z"][k]),
                int(columns["imputed"][k]) if "imputed" in columns else None, names,
                None if lead is None else tuple(lead[k].tolist()),
                None if r is None else tuple(r[k].tolist()),
                float(se[0]), float(_se_allowance(release, se)[0]
                                    + (inputs[aid][index[k]] if component == "dense" else 0.0)),
                float(columns["eaf"][k]), allowances.get((aid, int(index[k])), 0.0))
    return out


def _clumps(tier: Any) -> tuple[tuple[str, ...], np.ndarray | None, np.ndarray | None]:
    """Every Clump group's name, then its leads and r side by side per tier row, in
    group-name order: a group is compared by its name, then by its values."""
    if "clumps" not in tier:
        return (), None, None
    names = tuple(sorted(tier["clumps"].group_keys()))
    groups = [tier["clumps"][name] for name in names]
    return (names, np.stack([np.asarray(g["lead"][:]) for g in groups], axis=1),
            np.stack([np.asarray(g["r"][:]) for g in groups], axis=1))


def rho_differences(splice: Path, union: Path, tolerance: float) -> list[str]:
    """Every pair, keyed by its two `analysis_id`s: finite where the union's is, `n_null`
    exactly, then the values within `tolerance`, so no finite/NaN mismatch hides."""
    got, want = _rho(splice), _rho(union)
    if set(got) != set(want):
        return ["rho: other pairs than the union's"]
    found = []
    for pair, (value, n_null) in want.items():
        mine = got[pair]
        if np.isfinite(value) != np.isfinite(mine[0]) or n_null != mine[1]:
            found.append(f"rho: {pair} is {mine}, the union's {(value, n_null)}")
        elif np.isfinite(value) and abs(value - mine[0]) > tolerance:
            found.append(f"rho: {pair} {mine[0]} against the union's {value}")
    return found


def _rho(release: Path) -> dict[tuple[str, ...], tuple[float, int]]:
    from opengwasdb.layouts.dense.rho import packed_pairs

    rho = release_arrays(release / "dense")["rho"]
    order = _order(release)
    rows, cols = packed_pairs(len(order))
    values, n_null = np.asarray(rho["rho"][:], np.float64), np.asarray(rho["n_null"][:])
    return {tuple(sorted((order[i], order[j]))): (float(values[k]), int(n_null[k]))
            for k, (i, j) in enumerate(zip(rows, cols, strict=True))}


def _answered_rounding(*answers: dict[str, Any]) -> float:
    """The largest rounding allowance of any decoded `eaf` an answer holds."""
    found = [0.0]
    for answer in answers:
        for section, questions in answer.items():
            if section == "names":
                continue
            for a in questions.values():
                if isinstance(a, dict) and "eaf" in a and np.asarray(a["eaf"]).dtype.kind == "f":
                    found.append(float(exact_eaf_allowance(np.asarray(a["eaf"])).max(initial=0.0)))
    return max(found)


# ── the tests ─────────────────────────────────────────────────────────────────


@trial_only
def test_the_trial_store_reaches_the_cases_it_names(releases: dict[str, Path]) -> None:
    """I's rows interleave with B's; `b` is imputed (EUR) and `d` not (AFR), as in the
    union; and the names exercise §7: the union names the kept blank, the I blank and the
    agreed row, and names the twice-named row first-come."""
    assert _order(releases["union"]) == ["a", "b", "c", "d", "e"]
    assert _order(releases["splice"]) == ["a", "c", "e", "b", "d"]
    totals = {aid: int(r["completion_n_imputed_total"])
              for aid, r in _rows(releases["union"]).items()}
    assert totals["b"] > 0 and totals["d"] == 0
    names = {r.alid: r.rsid for r in _records(releases["union"])}
    assert tuple(names[alid] for alid in _named_alids()) == (
        "rs700000001", "rs700000002", "rs700000004", "rs700000005")
    # Each one-sided row is on both releases' axes, observed (so with a source_alid) on
    # one side only, and named by the union.
    only_i, only_b = _one_sided_alids()
    held = [{r.alid: r.source_alid for r in _records(releases[k])} for k in ("b", "increment")]
    assert (held[0][only_i], held[1][only_b]) == (None, None)
    assert (held[1][only_i], held[0][only_b]) == (only_i, only_b)
    assert (names[only_i], names[only_b]) == ("rs700000006", "rs700000007")
    crossings = _crossings(releases)
    assert sum(len(rows) for rows in crossings[1].values()) > 0


def test_the_axis_is_the_unions(releases: dict[str, Path]) -> None:
    assert axis_differences(releases["splice"], releases["union"]) == []


def _permitted_names(releases: dict[str, Path]) -> set[str]:
    """Difference 6's rows: SOURCE blanks kept against a name only I gave (a dispute
    SOURCE's build recorded, or a SOURCE that records none), and names withheld because
    the Increment names the variant otherwise (an opposite-order pair the union may keep).
    A change that takes the Increment's name is no difference: the union names it too."""
    plan = plan_splice(releases["b"], add=releases["increment"])
    return {item["alid"] for item in plan.kept_blanks} | {
        item["alid"] for item in plan.name_changes
        if item["field"] == "rsid" and item["increment"] is not None and item["after"] is None}


def test_every_name_is_the_unions_but_difference_6(releases: dict[str, Path]) -> None:
    permitted = _permitted_names(releases)
    assert name_differences(releases["splice"], releases["union"], permitted) == []
    if TRIAL:
        # R_B records its disputes, so its blanks are told apart: a blank no B source
        # named takes the Increment's name, as the union does, and none is kept. The one
        # permitted row is the one B and I name two ways, which the union names first-come.
        assert permitted == {_two_names_alid()}


def test_every_blank_the_union_names_is_on_the_splices_dispute_record(
    releases: dict[str, Path]
) -> None:
    """A row the splice leaves blank and the union names (difference 6) may be a withheld
    dispute, so a later splice must keep it blank: the spliced release's dispute record
    lists it, or says its kept rows' disputes are unknown (#522 fix round 8, 1). Read
    against the union, not the merge, so a record both the merge and the proof misread
    still fails."""
    union = {r.alid: r.rsid for r in _records(releases["union"])}
    blanks = {r.alid for r in _records(releases["splice"]) if not r.rsid and union.get(r.alid)}
    record = _manifest(releases["splice"])["provenance"]["build_inputs"]["rsid_disputes"]
    if TRIAL:
        assert blanks == {_two_names_alid()}
    assert record.get("kept_unknown") is True or blanks <= set(record["alids"]), (
        sorted(blanks - set(record["alids"]))[:20])
    if TRIAL:
        assert record["kept_unknown"] is False


def test_every_dense_cell_is_the_unions_but_eaf_within_the_bound(
    releases: dict[str, Path]
) -> None:
    """Permitted difference 2, and not vacuously: some finite eaf moves."""
    splice, union = releases["splice"], releases["union"]
    crossings = _crossings(releases)
    assert dense_differences(splice, union, crossings) == []
    got, want = _dense(splice, crossings[0]), _dense(union, crossings[1])
    moved = sum(int((np.isfinite(want[a]["eaf"]) & (want[a]["eaf"] != got[a]["eaf"])).sum())
                for a in want)
    assert moved > 0


def _se_moved(releases: dict[str, Path], ids: Any) -> int:
    """Dense cells of `ids` whose decoded SE is not the union's, bit for bit."""
    got, want = _dense(releases["splice"], {}), _dense(releases["union"], {})
    return sum(int((np.isfinite(want[a]["se"]) & (_bits(want[a]["se"]) != _bits(got[a]["se"])))
                   .sum()) for a in ids)


@trial_only
def test_difference_9_is_reached_by_added_and_kept_se(releases: dict[str, Path]) -> None:
    """Not vacuously: an added Analysis's SE, coded with its own fit into R_B's residual
    plane, and a kept one's, R_B's, each decode other than the union's, whose plane is
    `int8_residual` at R_B's range but whose coefficients and EAF are its own."""
    assert _se_moved(releases, ADDED) > 0 and _se_moved(releases, B) > 0


def test_kept_se_is_r_bs_byte_for_byte(releases: dict[str, Path]) -> None:
    """Kept Analyses' SE codes, coefficient rows and Overflow segments are R_B's, under the
    maps; whatever the union holds (difference 9)."""
    splice, r_b = releases["splice"], releases["b"]
    kept = sorted(_kept_ids(releases))
    mine, theirs = (release_arrays(r / "dense") for r in (splice, r_b))
    columns = [(_order(splice).index(a), _order(r_b).index(a)) for a in kept]
    for new, old in columns:
        assert _bits_equal(mine["se"][:, new], theirs["se"][:, old]), (new, old)
    if "se_coefficients" in theirs:
        for component in (lambda r: release_arrays(r / "dense"),
                          lambda r: release_arrays(r)["ragged"]):
            a, b = (np.asarray(component(r)["se_coefficients"][:]) for r in (splice, r_b))
            assert all(_bits_equal(a[new], b[old]) for new, old in columns)
    ragged = [release_arrays(r)["ragged"] for r in (splice, r_b)]
    offsets = [np.asarray(g["offsets"][:]) for g in ragged]
    for new, old in columns:
        assert _bits_equal(ragged[0]["se"][offsets[0][new]:offsets[0][new + 1]],
                           ragged[1]["se"][offsets[1][old]:offsets[1][old + 1]]), (new, old)


def test_the_dense_baseline_is_r_bs_carried(releases: dict[str, Path]) -> None:
    """§5: never re-derived; NaN where R_B's is (§4, as amended)."""
    def baseline(release: Path) -> bytes:
        return np.asarray(release_arrays(release / "dense")["eaf_baseline"][:]).tobytes()

    assert baseline(releases["splice"]) == baseline(releases["b"])


def test_every_overflow_association_is_the_unions_but_eaf_within_the_bound(
    releases: dict[str, Path]
) -> None:
    assert overflow_differences(releases["splice"], releases["union"]) == []


def test_every_subset_cell_is_the_unions(releases: dict[str, Path]) -> None:
    """The union carries subsets (else nothing is compared), the same ones as the splice,
    and every cell of each."""
    assert _subset_names(releases["union"])
    crossings = _crossings(releases)
    assert subset_differences(releases["splice"], releases["union"], crossings) == []


def test_every_tier_row_and_clump_assignment_is_the_unions(releases: dict[str, Path]) -> None:
    """The union carries Clumps (else none is compared); every group of them is read."""
    splice, union = releases["splice"], releases["union"]
    tiers = release_arrays(union / "dense")["top_hits"]
    assert any("clumps" in tiers[t] for t in tiers.group_keys())
    assert tier_differences(splice, union, _crossings(releases)) == []


def test_rho_is_the_unions_within_adr_8as_bound(releases: dict[str, Path]) -> None:
    """Permitted difference 4, held to its bound, 0 (bitwise), on the Trial Store and on
    real data alike (ADR 0109 §8a; the orchestrator's ruling of 29 Nov 2026, measured on
    the real-data run at 80f65772: 0 pairs differ, the largest difference 0.0). A real-data
    difference fails, naming each pair, and reopens the ruling."""
    assert rho_differences(releases["splice"], releases["union"], RHO_TOLERANCE) == []


def test_analyses_tsv_is_the_unions_but_the_index_and_the_orientation(
    releases: dict[str, Path]
) -> None:
    """Permitted differences 1 and 5 only. Kept rows keep R_B's evidence and added rows
    carry the Increment's, in `analyses.tsv` and in the provenance records, which say who
    verified each Analysis."""
    got, want, r_b, inc = (_rows(releases[k]) for k in ("splice", "union", "b", "increment"))
    for aid in want:
        differing = {k for k in want[aid] if want[aid][k] != got[aid].get(k)}
        assert differing <= set(INDEX + ORIENTATION), (aid, differing)
    for aid in want:
        source = r_b if aid in r_b else inc
        assert {k: got[aid][k] for k in ORIENTATION} == {k: source[aid][k] for k in ORIENTATION}
    records = _orientation_records(releases["splice"])
    verified = {"method": "reference_panel",
                "reference_id": f"release:{_manifest(releases['b'])['release_id']}"}
    for aid, record in _orientation_records(releases["increment"]).items():
        assert records[aid] == {**record, **verified}, aid
    for aid in r_b:
        assert records[aid] == _orientation_records(releases["b"])[aid], aid


def _orientation_records(release: Path) -> dict[str, dict[str, Any]]:
    return {r["analysis_id"]: r for r in _manifest(release)["provenance"][
        "eaf_orientation"]["analyses"]}


def _quality_rows(release: Path) -> set[tuple[Any, ...]]:
    """`completion_quality`, opened read-only: a missing index is an error, never made."""
    ids = {int(r["analysis_index"]): aid for aid, r in _rows(release).items()}
    index = release / "dense" / "index.sqlite"
    with closing(sqlite3.connect(f"file:{index}?mode=ro", uri=True)) as db:
        cursor = db.execute("SELECT * FROM completion_quality")
        at = [c[0] for c in cursor.description].index("analysis_index")
        return {(*row[:at], ids[row[at]], *row[at + 1:]) for row in cursor}


def test_the_completion_quality_and_totals_are_the_unions(releases: dict[str, Path]) -> None:
    assert _quality_rows(releases["splice"]) == _quality_rows(releases["union"])
    got = _manifest(releases["splice"], "dense/manifest.json")["provenance"]["completion"]
    want = _manifest(releases["union"], "dense/manifest.json")["provenance"]["completion"]
    for key in ("n_imputed", "n_missing_off_panel", "n_missing_imputation_failed"):
        assert got[key] == want[key], key


def test_the_unions_questions_answer_the_same(releases: dict[str, Path]) -> None:
    """The union's own question set projected onto both (difference 1 projected away),
    `eaf` within δ plus the answered values' own rounding, `se` and `beta` within both
    releases' SE bounds (`_se_held`, difference 9); what remains is exactly Rho (its own
    test), the orientation (difference 5) and the names (their own test)."""
    assert answer_differences(releases) == []


def answer_differences(releases: dict[str, Path]) -> list[str]:
    """The union's question set asked of `releases["splice"]` and the union: every
    difference but Rho, the orientation and the names, each tested on its own."""
    with query_store(releases["union"]) as q:
        reference = reference_of(q)
    want = projected_arrays(releases["union"], reference, query=query_store)
    dense = {str(alid): row for row, alid in enumerate(_dense_alids(releases["union"]))}
    rows = {int(i): dense.get(alid, -1) for alid, i in reference.variants.items()}
    left_out = {(int(reference.analyses[aid]), int(reference.variants[alid]))
                for alid, aid in _left_out_cells(releases["splice"], releases["union"])
                if alid in reference.variants and aid in reference.analyses}
    want = _without_rows(want, left_out)
    got = _se_held(want, _without_rows(projected_arrays(releases["splice"], reference,
                                                        query=query_store), left_out),
                   _Rows({i: aid for aid, i in reference.analyses.items()}, rows), releases)
    tolerance = _delta(releases["splice"], releases["union"]) + _answered_rounding(want, got)
    differences = array_differences(want, got, eaf_logit_tolerance=tolerance)
    return [d for d in differences if not d.startswith(("rho/", "names/")) and not any(
        d.endswith(f"/{column}") for column in ORIENTATION)]


def _without_rows(answers: dict[str, Any], pairs: set[tuple[int, int]]) -> dict[str, Any]:
    """`answers` less every row at an (`analysis_index`, `variant_index`) pair in `pairs`,
    from each array of the row's length: a cell one release holds and the other left out
    for an SE above 65,504 (`_left_out_fills`). As they are where `pairs` is empty."""
    if not pairs:
        return answers
    out: dict[str, Any] = {}
    for section, questions in answers.items():
        if section == "names" or not isinstance(questions, dict):
            out[section] = questions
            continue
        out[section] = {name: _rows_kept(answer, pairs) for name, answer in questions.items()}
    return out


def _rows_kept(answer: Any, pairs: set[tuple[int, int]]) -> Any:
    if not (isinstance(answer, dict) and {"analysis_index", "variant_index"} <= set(answer)):
        return answer
    rows = zip(np.asarray(answer["analysis_index"]), np.asarray(answer["variant_index"]),
               strict=True)
    keep = np.array([(int(a), int(v)) not in pairs for a, v in rows], dtype=bool)
    return {key: (np.asarray(value)[keep] if np.shape(value)[:1] == keep.shape else value)
            for key, value in answer.items()}


@dataclass(frozen=True)
class _Rows:
    """An answer row's Analysis and Dense row (-1 off the Dense axis), from the reference's
    numbering."""

    ids: dict[int, str]
    dense: dict[int, int]

    def inputs(self, bounds: dict[str, np.ndarray], answer: dict[str, Any]) -> np.ndarray:
        """Each row's input bound (`_input_bounds`); 0 off the Dense axis."""
        pairs = zip(np.asarray(answer["analysis_index"]), np.asarray(answer["variant_index"]),
                    strict=True)
        return np.array([bounds[self.ids[int(a)]][self.dense[int(v)]]
                         if self.dense.get(int(v), -1) >= 0 else 0.0 for a, v in pairs])


def _se_held(want: dict[str, Any], got: dict[str, Any], ids: _Rows,
             releases: dict[str, Path]) -> dict[str, Any]:
    """`got`, each answer's `se` and `beta` the union's (`want`'s) where `z` is the union's
    exactly and every row's `se`, and `beta` (``z * se``, with the SE's and its own
    rounding), agrees within both releases' bounds, an imputed cell's with its input
    bounds; as it is anywhere else."""
    out = dict(got)
    for section, questions in got.items():
        if section == "names" or not isinstance(questions, dict):
            continue
        out[section] = {name: _se_held_answer(want.get(section, {}).get(name), answer, ids,
                                              releases)
                        for name, answer in questions.items()}
    return out


def _se_held_answer(theirs: Any, mine: Any, ids: _Rows, releases: dict[str, Path]) -> Any:
    keys = {"z", "se", "beta", "analysis_index", "variant_index"}
    if not (isinstance(theirs, dict) and isinstance(mine, dict) and keys <= set(theirs)
            and keys <= set(mine) and _bits_equal(theirs["z"], mine["z"])
            and _bits_equal(theirs["analysis_index"], mine["analysis_index"])
            and _bits_equal(theirs["variant_index"], mine["variant_index"])):
        return mine
    bounds = _input_bounds(releases["splice"], releases["union"])
    sides = [(releases["union"], theirs), (releases["splice"], mine)]
    allow = [(_se_allowance(r, np.asarray(a["se"])) + ids.inputs(bounds[r], a),
              _beta_allowance(r, np.asarray(a["beta"]), np.asarray(a["se"]))
              + ids.inputs(bounds[r], a))
             for r, a in sides]
    held = _se_agree(theirs["se"], allow[0][0], mine["se"], allow[1][0]).all() and bool(
        np.array_equal(np.sign(theirs["beta"]), np.sign(mine["beta"]), equal_nan=True)
        and _se_agree(np.abs(theirs["beta"]), allow[0][1], np.abs(mine["beta"]),
                      allow[1][1]).all())
    return {**mine, "se": theirs["se"], "beta": theirs["beta"]} if held else mine


def _beta_allowance(release: Path, beta: np.ndarray, se: np.ndarray) -> np.ndarray:
    """`beta`'s bound, ``z * se``: its SE's (`_se_half` and the SE's own `float32` spacing)
    plus its own `float32` spacing."""
    return decoded_se_allowance(beta, decoded_se_allowance(se, _se_half(release, se)))


def _bits_equal(a: Any, b: Any) -> bool:
    x, y = np.asarray(a), np.asarray(b)
    return x.shape == y.shape and x.dtype == y.dtype and x.tobytes() == y.tobytes()


def test_the_plan_lineage_and_timestamps(releases: dict[str, Path]) -> None:
    """Permitted differences 3 and 7: splice keeps R_B's plan; its own release_id and
    created_at; one lineage entry, in both manifests, naming R_B by id and content, the
    Increment and the membership change."""
    splice, r_b, increment = releases["splice"], releases["b"], releases["increment"]
    got, source, union = _manifest(splice), _manifest(r_b), _manifest(releases["union"])
    assert got["encoding"] == source["encoding"]
    assert got["encoding"]["z"] == union["encoding"]["z"]
    assert got["release_id"] not in (source["release_id"], union["release_id"])
    assert datetime.fromisoformat(got["created_at"]) > datetime.fromisoformat(
        source["created_at"])
    entry = got["provenance"]["lineage"][-1]
    assert entry["source_release_id"] == source["release_id"]
    assert entry["source_fingerprint"] == release_fingerprint(r_b)
    assert entry["increment_release_id"] == _manifest(increment)["release_id"]
    assert entry["added"] == _order(increment) and entry["dropped"] == []
    assert (entry["n_analyses_before"], entry["n_analyses_after"]) == (
        len(_rows(r_b)), len(_rows(splice)))
    assert _manifest(splice, "dense/manifest.json")["provenance"]["lineage"][-1] == entry


def test_the_cases_left_to_real_data_are_counted(releases: dict[str, Path]) -> None:
    """Which of the cases only real data can reach this pair reached, with counts, written
    to `SPLICE_EQUIVALENCE_REACH` when it is set (module docstring). The Trial Store
    reaches unequal ranges (R_B measures 2.0, the union 0.5: difference 3) and one
    reference row only I observes (`_one_sided_alids`), and none of the others; the two
    `se` plans are recorded (difference 9), equal here."""
    reach = _reach(releases)
    target = os.environ.get("SPLICE_EQUIVALENCE_REACH")
    if target:
        Path(target).write_text(json.dumps(reach, indent=2) + "\n")
    if TRIAL:
        assert reach["se_plans"]["b"]["kind"] == "int8_residual"
        assert reach["se_plan_differs"] is False
        # Every added imputed cell is widened (its inputs were the Increment's float16);
        # the Trial's kept Analyses impute nothing, so their path is planted instead
        # (`test_a_kept_imputed_cell_is_widened_only_where_its_block_inputs_differ`).
        for key in ("splice", "union"):
            cells, widened = reach["imputed_se_cells"][key], reach["imputed_se_widened"][key]
            assert widened["added"] == cells["added"] > 0, key
            assert widened["kept"] == cells["kept"] == 0, key
        assert reach["fills_left_out_out_of_range"] == 0
        assert reach["unequal_ranges"] is True and reach["rho_pairs_differing"] == 0
        # The one withheld name is `TWO_NAMES_ROW`, two sources at one site, which the
        # union names first-come; §7's opposite-allele-order pair is not reached.
        assert reach["opposite_order_withheld"] == 1
        assert reach["reference_rows_only_i_observes"] == 1


def _gate(record: dict[str, Any]) -> str | None:
    """Which gate decided an orientation record, from the note the check recorded
    (`build.eaf_orientation.correlate_frequencies`); None where no gate did."""
    note = str(record.get("note") or "")
    if "variants overlap the reference" in note:
        return "overlap"
    if "variance too low" in note:
        return "variance"
    return None


def _measured_rho(want: dict[Any, tuple[float, int]], got: dict[Any, tuple[float, int]]
                  ) -> list[float]:
    """Each pair whose value or `n_null` differs, as the size of the value's difference
    (inf where one side is NaN); two NaNs with the same `n_null` are no difference."""
    out = []
    for key, (value, n_null) in want.items():
        mine, mine_n = got[key]
        if np.isnan(value) and np.isnan(mine) and n_null == mine_n:
            continue
        if (value, n_null) != (mine, mine_n):
            out.append(float("inf") if np.isnan(value) != np.isnan(mine) else abs(value - mine))
    return out


def _imputed_counts(splice: Path, union: Path, added: set[str]) -> dict[str, Any]:
    """Each release's imputed cells, kept and added, and how many carry input bounds."""
    bounds = _input_bounds(splice, union)
    out: dict[str, Any] = {"imputed_se_cells": {}, "imputed_se_widened": {}}
    for key, release in (("splice", splice), ("union", union)):
        cells = _dense(release, {})
        for side, ids in (("added", added), ("kept", set(cells) - added)):
            out["imputed_se_cells"].setdefault(key, {})[side] = sum(
                int((cells[a]["imputed"] == 1).sum()) for a in ids)
            out["imputed_se_widened"].setdefault(key, {})[side] = sum(
                int((bounds[release][a] > 0).sum()) for a in ids)
    return out


def _reach(releases: dict[str, Path]) -> dict[str, Any]:
    """What this pair reached, observed from what each release recorded, never inferred:
    a gate deciding one Analysis's orientation on one side and not the other, by the
    recorded notes; the measured Rho differences (paired NaNs are no difference; whether
    products blocked differently is not visible in the output, so it is not claimed);
    unequal ranges; reference rows only I observes; and names withheld by plan where the
    union named the variant."""
    splice, union, r_b = releases["splice"], releases["union"], releases["b"]
    mine, theirs = _orientation_records(splice), _orientation_records(union)
    added = [aid for aid in mine if aid not in _rows(r_b)]
    gates = [(_gate(mine[a]), _gate(theirs[a])) for a in added]
    differing = _measured_rho(_rho(union), _rho(splice))
    # A reference row only I observes: R_B has no baseline there and the union has one,
    # which union completion leaves only on a reference row (panel-added rows stay NaN).
    baselines = [np.asarray(release_arrays(r / "dense")["eaf_baseline"][:]) for r in (r_b, union)]
    named = {r.alid: r.rsid for r in _records(union)}
    plan = plan_splice(r_b, add=releases["increment"])
    plans = {key: _manifest(releases[key])["encoding"]["se"] for key in ("b", "union")}
    return {
        "se_plans": plans,
        "se_plan_differs": plans["b"] != plans["union"],
        **_imputed_counts(splice, union, set(added)),
        "fills_left_out_out_of_range": int(sum(int(m.sum()) for m in
                                               _left_out_fills(splice, union).values())),
        "overlap_gate": sum(1 for a, b in gates if (a == "overlap") != (b == "overlap")),
        "variance_gate": sum(1 for a, b in gates if (a == "variance") != (b == "variance")),
        "unequal_ranges": _step(splice) != _step(union),
        "rho_pairs_differing": len(differing),
        "rho_largest_difference": max(differing, default=0.0),
        "reference_rows_only_i_observes": int(
            (np.isnan(baselines[0]) & np.isfinite(baselines[1])).sum()),
        "opposite_order_withheld": sum(
            1 for item in plan.name_changes
            if item["field"] == "rsid" and item["increment"] and item["after"] is None
            and named.get(item["alid"])),
    }


def test_the_reach_record_observes_its_cases() -> None:
    """The gate a record names comes from its recorded note: a sign change is no gate, and
    two unverified verdicts by different gates are told apart."""
    assert _gate({"note": "only 355 variants overlap the reference, fewer than 500"}) == "overlap"
    assert _gate({"note": "frequency variance too low to read a direction from (…)"}) == "variance"
    assert _gate({"note": "", "outcome": "failed"}) is None
    nan = float("nan")
    assert _measured_rho({("a", "b"): (nan, 3), ("a", "c"): (0.5, 9)},
                         {("a", "b"): (nan, 3), ("a", "c"): (0.25, 9)}) == [0.25]


@trial_only
def test_the_comparison_finds_a_planted_difference(
    releases: dict[str, Path], tmp_path: Path
) -> None:
    """Through `dense_differences`, the assertion every Dense test makes: one added z code
    moved in a copy of R_splice is exactly the difference it finds."""
    import shutil

    import zarr

    copy = Path(shutil.copytree(releases["splice"], tmp_path / "copy.opengwasdb"))
    plane = zarr.open_array(str(copy / "dense" / "data.zarr" / "z"), mode="r+")
    column = int(_rows(copy)["b"]["analysis_index"])
    plane[3, column] = np.int16(int(plane[3, column]) + 5)
    assert dense_differences(copy, releases["union"], _crossings(releases)) == [
        "dense z: b row 3"]


@trial_only
def test_a_float16_plane_is_held_to_its_own_rounding(releases: dict[str, Path]) -> None:
    """A union whose `se` plan is `float16` (the Increment's here) is compared within its
    own rounding, the `float16` spacing, and a residual one within its half step: an SE a
    residual plane decodes within its half step of a `float16` value agrees, and one a step
    further does not."""
    se = np.array([0.0312], dtype=np.float16).astype(np.float32)
    rounding = _se_half(releases["increment"], se)
    assert 0 < rounding[0] <= float(np.log1p(2.0 ** -9))
    half = _se_half(releases["b"], se)[0]
    assert half == float(_manifest(releases["b"])["encoding"]["se"]["residual_range"]) / 254
    allow = (_se_allowance(releases["increment"], se),)
    near, far = (np.exp(np.log(se.astype(np.float64)) + k).astype(np.float32)
                 for k in (0.9 * half, 3 * half))
    for value, agrees in ((near, True), (far, False)):
        mine = _se_allowance(releases["b"], value)
        assert bool(_se_agree(se, allow[0], value, mine)[0]) is agrees


@trial_only
def test_an_imputed_se_carries_each_releases_input_bound(releases: dict[str, Path]) -> None:
    """An added Analysis's imputed SE, its median taken over the Increment's `float16` SEs,
    and the union's, taken over its observed build's decoded ones, each off the exact value
    by its inputs' bound and its own coding: apart by more than the cells' allowances, so
    the bound without the input terms refuses them, and within it with them."""
    exact = np.array([0.05], np.float32)
    splice, union = releases["splice"], releases["union"]
    inputs = (_input_bound(union, exact, False), _input_bound(splice, exact, True))
    old = (_se_allowance(union, exact), _se_allowance(splice, exact))
    theirs = (exact.astype(np.float64) * np.exp(0.99 * (old[0] + inputs[0]))).astype(np.float32)
    mine = (exact.astype(np.float64) * np.exp(-0.99 * (old[1] + inputs[1]))).astype(np.float32)
    allow = (_se_allowance(union, theirs), _se_allowance(splice, mine))
    assert not _se_agree(theirs, allow[0], mine, allow[1])[0]
    assert _se_agree(theirs, allow[0] + inputs[0], mine, allow[1] + inputs[1])[0]


@trial_only
def test_a_cell_only_one_release_filled_is_a_difference(
    releases: dict[str, Path], tmp_path: Path
) -> None:
    """One of `b`'s imputed cells emptied in a copy of R_splice: a cell one release filled
    and the other did not is never permitted (ADR 0109 §8a), and the comparison names it."""
    import shutil

    import zarr

    from opengwasdb.store_reader.encoding.plan import EAF_ABSENT, SE_MISSING, Z_MISSING

    copy = Path(shutil.copytree(releases["splice"], tmp_path / "copy.opengwasdb"))
    group = zarr.open_group(str(copy / "dense" / "data.zarr"), mode="r+")
    column = int(_rows(copy)["b"]["analysis_index"])
    row = int(np.flatnonzero(np.asarray(group["imputed"][:, column]) == 1)[0])
    for name, value in (("z", Z_MISSING), ("se", SE_MISSING), ("eaf", EAF_ABSENT),
                        ("imputed", 0)):
        group[name][row, column] = value
    found = dense_differences(copy, releases["union"], _crossings(releases))
    assert {f"dense z: b row {row}", f"dense imputed: b row {row}",
            f"dense se: b row {row}"} <= set(found)


@trial_only
def test_an_added_se_moved_past_the_bound_is_a_difference(
    releases: dict[str, Path], tmp_path: Path
) -> None:
    """Through `dense_differences`: one of `b`'s SE codes moved two steps, past R_B's half
    step and the union's, is exactly the difference it finds.
    Moved one step it could stay within the bound where the cell sat half a step off."""
    import shutil

    import zarr

    copy = Path(shutil.copytree(releases["splice"], tmp_path / "copy.opengwasdb"))
    plane = zarr.open_array(str(copy / "dense" / "data.zarr" / "se"), mode="r+")
    column = int(_rows(copy)["b"]["analysis_index"])
    codes = np.asarray(plane[:, column])
    observed = np.asarray(zarr.open_array(str(copy / "dense" / "data.zarr" / "imputed"))[
        :, column]) == 0
    row = int(np.flatnonzero(observed & (codes > -100) & (codes < 100))[0])
    plane[row, column] = np.int8(int(codes[row]) + 2)
    assert dense_differences(copy, releases["union"], _crossings(releases)) == [
        f"dense se: b row {row}"]


@trial_only
def test_an_exact_added_crossover_gets_no_allowance(
    releases: dict[str, Path], tmp_path: Path
) -> None:
    """An added Analysis's crossover came exact from the Increment, so it compares within
    the union's half step only. Moved past that, within both half steps, it would pass a
    blanket allowance for every exception on a row with no baseline; it fails here."""
    import shutil

    import zarr

    union_crossings = _crossings(releases)[1]
    row = min(union_crossings["b"])
    want = _dense(releases["union"], union_crossings)["b"]
    assert np.isfinite(want["eaf"][row]) and want["allowance"][row] > 0
    copy = Path(shutil.copytree(releases["splice"], tmp_path / "copy.opengwasdb"))
    group = zarr.open_group(str(copy / "dense" / "data.zarr"), mode="r+")
    n = int(group["imputed"].shape[1])
    key = row * n + int(_rows(copy)["b"]["analysis_index"])
    index = np.asarray(group["eaf_exception_index"][:])
    at = int(np.flatnonzero(index == key)[0])
    moved = want["eaf"][row] + 1.5 * want["allowance"][row]
    values = np.asarray(group["eaf_exception_value"][:])
    values[at] = np.float32(1 / (1 + np.exp(-moved)))
    group["eaf_exception_value"][:] = values
    assert dense_differences(copy, releases["union"], _crossings(releases)) == [
        f"dense eaf: b row {row}"]


@trial_only
def test_an_exact_overflow_cell_that_became_dense_gets_no_allowance(
    releases: dict[str, Path], tmp_path: Path
) -> None:
    """A crossover is a cell the observed build stored as a residual code; one it stored as
    an exception was exact, and stays exact. Turning one coded crossover of the union's
    observed build into an exception takes it out of the crossovers: classifying by
    Overflow membership alone would keep it."""
    import shutil

    import zarr

    observed = Path(shutil.copytree(releases["union_observed"], tmp_path / "obs.opengwasdb"))
    before = _crossovers(observed, releases["union"])
    aid = next(a for a in sorted(before) if before[a])
    row = min(before[aid])
    alid = _dense_alids(releases["union"])[row]
    group = zarr.open_group(str(observed / "data.zarr" / "ragged"), mode="r+")
    offsets = np.asarray(group["offsets"][:])
    i = _order(observed).index(aid)
    alids = _alids(observed)
    segment = np.asarray(group["variant_index"][offsets[i]:offsets[i + 1]])
    at = int(offsets[i]) + int(np.flatnonzero(alids[segment] == alid)[0])
    codes = np.asarray(group["eaf"][:])
    codes[at] = EAF_EXCEPTION
    group["eaf"][:] = codes
    after = _crossovers(observed, releases["union"])
    assert row not in after[aid] and after[aid] == before[aid] - {row}


@trial_only
def test_a_replaced_id_is_not_kept(splice_seed: Path, splice_increment: Path) -> None:
    """The Increment re-adds `a`: its cells are the Increment's, never SOURCE's, so it
    inherits none of SOURCE's crossover allowances."""
    assert _kept_ids({"b": splice_seed, "increment": splice_increment}) == {"b", "c", "d", "e"}


@trial_only
def test_a_renamed_clump_group_is_a_difference(
    releases: dict[str, Path], tmp_path: Path
) -> None:
    """Clump groups are compared by name, then by value: the same assignments under another
    name are a difference, as a named query would see."""
    import shutil

    copy = Path(shutil.copytree(releases["splice"], tmp_path / "copy.opengwasdb"))
    clumps = copy / "dense" / "data.zarr" / "top_hits" / "p_5e_08" / "clumps"
    (clumps / "default").rename(clumps / "renamed")
    found = tier_differences(copy, releases["union"], _crossings(releases))
    assert found and all("p_5e_08" in d for d in found)


def test_an_input_is_a_cell_observed_and_finite_in_both_releases() -> None:
    """A row empty in one release and imputed in the other (NaN against a value) is no
    observed input of either, so it does not mark its block as differing; an observed row
    whose SE differs does."""
    nan = float("nan")
    block = (np.array([0, 1, 2]),)
    mine = {"se": np.array([0.05, 0.03, 0.04], np.float32), "imputed": np.array([0, 1, 0])}
    theirs = {"se": np.array([0.05, nan, 0.04], np.float32), "imputed": np.array([0, 0, 0])}
    assert _inputs_differ(mine, theirs, block).tolist() == [False]
    theirs["se"][2] = np.float32(0.041)
    assert _inputs_differ(mine, theirs, block).tolist() == [True]


@trial_only
def test_the_input_bound_covers_each_input_where_it_lies(releases: dict[str, Path]) -> None:
    """An imputed SE's input bound is the largest move any of its inputs made: an Increment
    input's `float16` rounding at that input, subnormal ones included, where a constant
    2**-11 is too small, and a residual release's input's half step plus the `float32` a
    reader decodes it to."""
    exact = np.array([3.3e-6, 2.7e-5, 6.0e-5, 0.0123, 0.5, 31.7, 60000.0])
    stored = exact.astype(np.float16).astype(np.float32)
    moved = np.abs(np.log(stored.astype(np.float64)) - np.log(exact))
    assert moved.max() > np.log1p(2.0 ** -11)  # a subnormal moved further than 2**-11
    for i in range(len(exact)):
        assert moved[i] <= _input_bound(releases["splice"], stored[i : i + 1], True), exact[i]
    union = releases["union"]
    half = float(_manifest(union)["encoding"]["se"]["residual_range"]) / 254
    value = np.array([0.0123], np.float32)
    rounding = np.log1p(np.spacing(value[0]) / 2 / float(value[0]))
    assert _input_bound(union, value, False) >= half + rounding


def _put_exception(group: Any, plane: str, cell: tuple[int, int], key: int,
                   value: float) -> None:
    """Hold `value` exactly at `cell` of `group`'s residual `plane`: its code the exception
    marker, `value` at `key` in the plane's exception table, kept in key order."""
    from opengwasdb.store_reader.encoding.plan import SE_EXCEPTION

    group[plane][cell] = SE_EXCEPTION
    index, values = group[f"{plane}_exception_index"], group[f"{plane}_exception_value"]
    keys, held = np.asarray(index[:], np.int64), np.asarray(values[:], np.float32)
    held = held[keys != key]
    keys = keys[keys != key]
    at = int(np.searchsorted(keys, key))
    keys, held = np.insert(keys, at, key), np.insert(held, at, np.float32(value))
    index.resize((len(keys),))
    values.resize((len(held),))
    index[:], values[:] = keys, held


def _planted_imputed_se(releases: dict[str, Path], tmp_path: Path) -> tuple[Path, int]:
    """A copy of R_splice whose `b` holds, at an imputed cell the subset and the tiers
    also hold, an SE apart from the union's by its coding allowances plus the union's
    whole input bound plus half the splice's (`old + b_U + b_S/2`): beyond what either
    input term alone allows, within what both allow. In the Dense plane, the subset and
    every tier. Returns the copy and the row."""
    import shutil

    import zarr

    splice, union = releases["splice"], releases["union"]
    group, name = release_arrays(splice / "dense"), _subset_names(splice)[0]
    slots = list(np.asarray(group["indexed_subsets"][name]["variant_index"][:]))
    cells = _dense(splice, {})["b"]
    row = next(int(r) for r in np.flatnonzero(cells["imputed"] == 1) if int(r) in slots)
    theirs = _dense(union, {})["b"]["se"][row : row + 1]
    old = (_se_allowance(union, theirs) + _se_allowance(splice, theirs))[0]
    bounds = _input_bounds(splice, union)
    b_union, b_splice = float(bounds[union]["b"][row]), float(bounds[splice]["b"][row])
    assert b_union > 0 and b_splice > 0
    value = float(theirs[0]) * float(np.exp(-(old + b_union + b_splice / 2)))
    copy = Path(shutil.copytree(splice, tmp_path / "planted.opengwasdb"))
    dense = zarr.open_group(str(copy / "dense" / "data.zarr"), mode="r+")
    n, col = int(dense["imputed"].shape[1]), _order(copy).index("b")
    _put_exception(dense, "se", (row, col), row * n + col, value)
    subset = dense["indexed_subsets"][name]
    slot, n_slots = slots.index(row), int(subset["se"].shape[1])
    _put_exception(subset, "se", (col, slot), col * n_slots + slot, value)
    _set_tier_se(dense, row, col, value)
    return copy, row


@trial_only
def test_the_input_bounds_hold_a_planted_imputed_pair_in_every_comparison(
    releases: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Planted in the Dense plane, the subset and every tier (`_planted_imputed_se`), the
    pair agrees in the Dense, subset, tier and answer comparisons, each of which adds the
    input bounds; with the input bounds zero, each of them names it."""
    copy, row = _planted_imputed_se(releases, tmp_path)
    planted = {**releases, "splice": copy}
    crossings = _crossings(releases)
    comparisons = {
        "dense": lambda: dense_differences(copy, releases["union"], crossings),
        "subset": lambda: subset_differences(copy, releases["union"], crossings),
        "tier": lambda: tier_differences(copy, releases["union"], crossings),
        "answers": lambda: answer_differences(planted),
    }
    for name, compare in comparisons.items():
        assert compare() == [], name
    real = _input_bounds

    def zero(splice: Path, union: Path) -> dict[Path, dict[str, np.ndarray]]:
        return {r: {a: np.zeros_like(v) for a, v in held.items()}
                for r, held in real(splice, union).items()}

    monkeypatch.setattr(sys.modules[__name__], "_input_bounds", zero)
    assert f"dense se: b row {row}" in comparisons["dense"]()
    for name in ("subset", "tier", "answers"):
        assert comparisons[name](), name


@trial_only
def test_a_kept_imputed_cell_is_widened_only_where_its_block_inputs_differ(
    releases: dict[str, Path]
) -> None:
    """A kept Analysis over two blocks: in the first an observed SE differs between the
    releases, in the second every input is equal. Only the first block's imputed cell
    carries input bounds, in each release: more than none of its imputed cells, fewer than
    all."""
    blocks = (np.array([0, 1, 2]), np.array([3, 4, 5]))
    imputed = np.array([0, 0, 1, 0, 0, 1])
    mine = {"se": np.array([0.05, 0.04, 0.03, 0.05, 0.04, 0.03], np.float32),
            "imputed": imputed}
    theirs = {"se": np.array([0.051, 0.04, 0.0302, 0.05, 0.04, 0.0301], np.float32),
              "imputed": imputed}
    differ = _inputs_differ(mine, theirs, blocks)
    observed = _observed_in_both(mine, theirs)
    for release, cells in ((releases["b"], mine), (releases["union"], theirs)):
        bounds = _imputed_bounds(release, cells, observed, differ, blocks, False)
        assert 0 < int((bounds > 0).sum()) < int((imputed == 1).sum())
        assert bounds[2] > 0 and bounds[5] == 0


@trial_only
def test_a_block_whose_inputs_agree_is_not_widened_through_shared_boundary_rows(
    releases: dict[str, Path]
) -> None:
    """Two blocks share boundary rows 2 and 3, which the block starting there owns (the
    second). The first block's own input at row 0 differs; every input of the second,
    the shared rows included, agrees. Only the first block's imputed cell (row 1) is
    widened: the second's (row 5) and the shared one it owns (row 3) are not."""
    blocks = (np.array([0, 1, 2, 3]), np.array([2, 3, 4, 5]))
    imputed = np.array([0, 1, 0, 1, 0, 1])
    mine = {"se": np.array([0.05, 0.04, 0.03, 0.02, 0.06, 0.07], np.float32),
            "imputed": imputed}
    theirs = {"se": np.array([0.051, 0.041, 0.03, 0.021, 0.06, 0.071], np.float32),
              "imputed": imputed}
    differ = _inputs_differ(mine, theirs, blocks)
    observed = _observed_in_both(mine, theirs)
    for release, cells in ((releases["b"], mine), (releases["union"], theirs)):
        bounds = _imputed_bounds(release, cells, observed, differ, blocks, False)
        assert bounds[1] > 0, release
        assert bounds[3] == 0 and bounds[5] == 0, release


@trial_only
def test_input_bounds_widen_a_kept_cell_only_where_its_block_inputs_differ(
    releases: dict[str, Path], tmp_path: Path
) -> None:
    """Through `_input_bounds` itself: a kept Analysis (`a`) given an imputed cell in a
    copy of R_splice. Against an identical copy every input agrees, and the cell carries
    no input bound; against a copy where another of its observed SEs in the block differs,
    it does. The Trial's kept Analyses impute nothing, so the cell is planted."""
    import shutil

    import zarr

    def copied(source: Path, name: str) -> Path:
        return Path(shutil.copytree(source, tmp_path / name))

    splice = releases["splice"]
    block = next(rows for rows in _ld_blocks(splice) if len(rows) >= 3)
    row, other, col = int(block[1]), int(block[2]), _order(splice).index("a")
    assert _dense(splice, {})["a"]["imputed"][[row, other]].tolist() == [0, 0]
    flagged = copied(splice, "flagged.opengwasdb")
    zarr.open_group(str(flagged / "dense" / "data.zarr"), mode="r+")["imputed"][row, col] = 1
    same, moved = copied(flagged, "same.opengwasdb"), copied(flagged, "moved.opengwasdb")
    dense = zarr.open_group(str(moved / "dense" / "data.zarr"), mode="r+")
    held = float(_dense(flagged, {})["a"]["se"][other])
    _put_exception(dense, "se", (other, col), other * int(dense["imputed"].shape[1]) + col,
                   held * 1.1)
    assert _input_bounds(flagged, same)[flagged]["a"][row] == 0
    assert _input_bounds(flagged, moved)[flagged]["a"][row] > 0


def _set_tier_se(dense: Any, row: int, col: int, value: float) -> None:
    """Every Dense tier row of Analysis `col` at Dense row `row` given SE `value`."""
    for tier in dense["top_hits"].group_keys():
        t = dense["top_hits"][tier]
        at = np.flatnonzero((np.asarray(t["variant_index"][:]) == row)
                            & (np.asarray(t["analysis_index"][:]) == col))
        se = np.asarray(t["se"][:])
        se[at] = np.float32(value)
        t["se"][:] = se


def _set_cell(group: Any, cell: tuple[int, int], values: dict[str, Any]) -> None:
    for name, value in values.items():
        group[name][cell] = value


def _out_of_range_pair(releases: dict[str, Path], tmp_path: Path, *, value: float,
                       recorded: int) -> tuple[Path, Path, int]:
    """Copies of R_splice and R_union around `b`'s imputed cell that the subset also
    holds: the union's holding SE `value` there (its Dense plane, subset and tiers), the
    splice's left empty (its Dense plane and subset), with `recorded`
    out-of-range fills in its record for `b`, as a completion that left the fill out
    writes it. Returns the two copies and the row."""
    import shutil

    import zarr

    from opengwasdb.store_reader.encoding.plan import EAF_ABSENT, SE_MISSING, Z_MISSING

    splice, union = releases["splice"], releases["union"]
    name = _subset_names(splice)[0]
    slots = list(np.asarray(release_arrays(splice / "dense")["indexed_subsets"][name][
        "variant_index"][:]))
    row = next(int(r) for r in np.flatnonzero(_dense(splice, {})["b"]["imputed"] == 1)
               if int(r) in slots)
    mine = Path(shutil.copytree(splice, tmp_path / "splice.opengwasdb"))
    theirs = Path(shutil.copytree(union, tmp_path / "union.opengwasdb"))
    empty = {"z": Z_MISSING, "se": SE_MISSING, "eaf": EAF_ABSENT, "imputed": 0}
    dense = zarr.open_group(str(mine / "dense" / "data.zarr"), mode="r+")
    col, slot = _order(mine).index("b"), slots.index(row)
    _set_cell(dense, (row, col), empty)
    _set_cell(dense["indexed_subsets"][name], (col, slot), empty)
    path = mine / "dense" / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["provenance"]["completion"]["se_out_of_range"]["imputed"][col] = recorded
    path.write_text(json.dumps(manifest))
    dense = zarr.open_group(str(theirs / "dense" / "data.zarr"), mode="r+")
    col, n = _order(theirs).index("b"), int(dense["imputed"].shape[1])
    subset = dense["indexed_subsets"][name]
    _put_exception(dense, "se", (row, col), row * n + col, value)
    _put_exception(subset, "se", (col, slot), col * int(subset["se"].shape[1]) + slot, value)
    _set_tier_se(dense, row, col, value)
    return mine, theirs, row


@trial_only
@pytest.mark.parametrize(("case", "permitted"), [
    ("near the cutoff, recorded", True),
    ("near the cutoff, unrecorded", False),
    ("far below the cutoff, recorded", False),
])
def test_a_fill_left_out_above_65504_is_permitted_only_per_cell_from_the_record(
    releases: dict[str, Path], tmp_path: Path, case: str, permitted: bool
) -> None:
    """A fill one release holds and the other left out for an SE above 65,504 is permitted
    only where the held SE lies within both releases' bounds of 65,504 and the release
    that left it out records the fill: then no comparison names it, and the reach record
    counts it. Recorded as 0, or held far below the cutoff, the cell is a difference."""
    splice, union = releases["splice"], releases["union"]
    probe = np.array([SE_STORED_MAX], np.float32)
    row0 = int(np.flatnonzero(_dense(splice, {})["b"]["imputed"] == 1)[0])
    bounds = _row_bounds(splice, union)
    reach = float(_se_allowance(union, probe)[0] + bounds[union]["b"][row0]
                  + bounds[splice]["b"][row0])
    value = 60000.0 if case.startswith("far") else SE_STORED_MAX * float(np.exp(-reach / 2))
    mine, theirs, row = _out_of_range_pair(releases, tmp_path, value=value,
                                           recorded=0 if "unrecorded" in case else 1)
    assert bounds[union]["b"][row] == bounds[union]["b"][row0]
    crossings = _crossings(releases)
    found = [d for d in dense_differences(mine, theirs, crossings) if d.endswith(f"b row {row}")]
    assert bool(_left_out_fills(mine, theirs)["b"][row]) is permitted
    assert (found == []) is permitted, found
    subset = subset_differences(mine, theirs, crossings)
    assert (subset == []) is permitted, subset
    tiers = tier_differences(mine, theirs, crossings)
    assert (tiers == []) is permitted, tiers
    answers = answer_differences({**releases, "splice": mine, "union": theirs})
    assert (answers == []) is permitted, answers


def _collided_alid() -> str:
    """A reference-panel row both B's sources and I's observe (`a` and `d` observe every
    panel row), outside the LD block and named by neither: where a collision is planted."""
    from clump_stores import _block_ld, panel_rows

    snvs = [r for r in panel_rows() if len(r.ref) == len(r.alt) == 1]
    taken = (set(_block_ld()[0]) | set(_named_alids()) | set(_one_sided_alids())
             | {_two_names_alid()})
    return next(r.alid for r in snvs[::2][10:] if r.alid not in taken)


def _with_collision(release: Path, alid: str, directory: Path) -> Path:
    """A copy of `release` whose `source_alid` is none at `alid`, through the axis's one
    writer, and whose build record lists the collision: what a build leaves when two
    origins reach the variant (`note_origin`, `build_inputs.source_alid_collisions`). A
    GRCh38 Trial build cannot reach that state, since it needs a liftover or a second
    assembly and §3's pins refuse a mix, so it is planted, in the release and in the
    union alike, as the union's sources would collide there too."""
    from splice_releases import copied

    from opengwasdb.variants.axis import write_variant_axis
    from opengwasdb.variants.normalise import CanonicalVariant

    copy = copied(release, directory)
    records = _records(copy)
    write_variant_axis(
        copy, [CanonicalVariant(r.chromosome, r.position, r.effect_allele, r.other_allele)
               for r in records], {r.alid: r.rsid for r in records if r.rsid},
        [None if r.alid == alid else r.source_alid for r in records])
    return _recorded(copy, alid)


def _recorded(release: Path, alid: str) -> Path:
    """`release` with `alid`'s row added to its build's collision record (the sidecar and
    its manifest count, `store.collisions`), in place."""
    from opengwasdb.store.collisions import CollisionRecord, recorded

    manifest = _manifest(release)
    record = recorded(release, manifest["provenance"])
    assert record is not None and record.known is None
    row = next(r.variant_index for r in _records(release) if r.alid == alid)
    grown = CollisionRecord.of([*record.collided.tolist(), row])
    grown.write(release)
    manifest["provenance"]["build_inputs"]["source_alid_collisions"] = grown.entry()
    (release / "manifest.json").write_text(json.dumps(manifest))
    return release


def _collided_alids(release: Path) -> set[str]:
    """The ALIDs of the rows `release`'s collision record holds."""
    from opengwasdb.store.collisions import recorded

    record = recorded(release, _manifest(release)["provenance"])
    assert record is not None
    rows = set(record.collided.tolist())
    return {r.alid for r in _records(release) if r.variant_index in rows}


def _spliced_copy(releases: dict[str, Path], destination: Path) -> Path:
    """`releases`' Increment spliced into their R_B, as the module's splice is."""
    from clump_stores import LD_STORE
    from splice_releases import SUBSET, subset_list

    from opengwasdb.layouts.hybrid.splice import SubsetInput, splice_release

    splice_release(releases["b"], destination, add=releases["increment"],
                   ld_stores={"EUR": str(LD_STORE)},
                   indexed_subsets={SUBSET: SubsetInput(subset_list(releases["b"].parent),
                                                        "skip")})
    return destination


@trial_only
@pytest.mark.parametrize("collided", ["b", "increment"])
def test_a_source_alid_none_at_an_observed_row_stays_a_collision(
    releases: dict[str, Path], tmp_path: Path, collided: str
) -> None:
    """A none where the release observed the variant is a collision (#522 fix round 8,
    2): its sources reached the row from two origins, as the union's do, so the splice
    keeps it none whatever the other release holds. Its counterpart, a none at a row the
    release holds only as a panel row, takes the other side's value: the one-sided rows
    `test_every_name_is_the_unions_but_difference_6` compares (`_one_sided_alids`)."""
    alid = _collided_alid()
    held = [{r.alid: r.source_alid for r in _records(releases[k])} for k in ("b", "increment")]
    assert held[0][alid] == held[1][alid] == alid
    planted = {**releases,
               collided: _with_collision(releases[collided], alid, tmp_path / collided),
               "union": _with_collision(releases["union"], alid, tmp_path / "union")}
    spliced = _spliced_copy(planted, tmp_path / "spliced.opengwasdb")
    assert {r.alid: r.source_alid for r in _records(spliced)}[alid] is None
    assert name_differences(spliced, planted["union"], _permitted_names(planted)) == []


@trial_only
def test_a_recorded_collision_whose_cells_qc_dropped_stays_none(
    releases: dict[str, Path], tmp_path: Path
) -> None:
    """A collision whose every cell QC then dropped leaves a none at a row the release
    never observed, which inference reads as panel-only (#522 fix round 10). Recorded by
    the build, it stays none, as the union's: here at each one-sided row, held only as a
    panel row by the release that records the collision, R_B at one and the Increment at
    the other, in one splice."""
    from splice_releases import copied

    only_i, only_b = _one_sided_alids()
    held = [{r.alid: r.source_alid for r in _records(releases[k])} for k in ("b", "increment")]
    assert (held[0][only_i], held[1][only_b]) == (None, None), "held unobserved"
    union = _with_collision(releases["union"], only_i, tmp_path / "union")
    planted = {**releases,
               "b": _recorded(copied(releases["b"], tmp_path / "b"), only_i),
               "increment": _recorded(copied(releases["increment"], tmp_path / "i"), only_b),
               "union": _with_collision(union, only_b, tmp_path / "union2")}
    spliced = _spliced_copy(planted, tmp_path / "spliced.opengwasdb")
    got = {r.alid: r.source_alid for r in _records(spliced)}
    assert (got[only_i], got[only_b]) == (None, None)
    assert name_differences(spliced, planted["union"], _permitted_names(planted)) == []
    assert {only_i, only_b} <= _collided_alids(spliced)


@trial_only
def test_a_merge_blind_to_observation_fails_the_proof(
    releases: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The proof reads each release's observations itself: a merge that takes the other
    side's value at every none, as 15a0dcfb's did, names a collision's source, and the
    proof refuses it at that row (#522 fix round 8, 3)."""
    from opengwasdb.layouts.hybrid import splice_add
    from opengwasdb.layouts.hybrid.splice import SpliceProofError

    def blind(theirs: Any, mine: Any, merged: Any, _collided: bool) -> str | None:
        if theirs is None or mine is None:
            return (theirs or mine).source_alid or None
        before, offered = theirs.source_alid or None, mine.source_alid or None
        if offered is None or before == offered:
            return before
        return offered if before is None else None

    alid = _collided_alid()
    planted = {**releases, "b": _with_collision(releases["b"], alid, tmp_path / "b")}
    monkeypatch.setattr(splice_add, "_merged_source_alid", blind)
    with pytest.raises(SpliceProofError) as refused:
        _spliced_copy(planted, tmp_path / "spliced.opengwasdb")
    named = {d.split()[1] for d in refused.value.differences if d.startswith("names: ")}
    assert named == {alid}, refused.value.differences


@trial_only
def test_a_merge_that_blanks_a_one_sided_source_alid_fails_the_proof(
    releases: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The splice proof's names come from ADR 0109 §7's table, read from each release's
    own record, never from the merge: a merge that calls a value against nothing a
    collision, as 80f65772's did, writes the plan it listed and is refused by the proof at
    the one-sided rows."""
    from clump_stores import LD_STORE
    from splice_releases import SUBSET, subset_list

    from opengwasdb.layouts.hybrid import splice_add
    from opengwasdb.layouts.hybrid.splice import SpliceProofError, SubsetInput, splice_release

    def collided(theirs: Any, mine: Any, merged: Any, _observed_none: bool) -> str | None:
        if theirs is None or mine is None:
            return (theirs or mine).source_alid or None
        if (theirs.source_alid or None) == (mine.source_alid or None):
            return theirs.source_alid or None
        merged.changes.append({"alid": theirs.alid, "field": "source_alid",
                               "before": theirs.source_alid, "after": None,
                               "increment": mine.source_alid, "reason": "collided"})
        return None

    monkeypatch.setattr(splice_add, "_merged_source_alid", collided)
    with pytest.raises(SpliceProofError) as refused:
        splice_release(releases["b"], tmp_path / "spliced.opengwasdb", add=releases["increment"],
                       ld_stores={"EUR": str(LD_STORE)},
                       indexed_subsets={SUBSET: SubsetInput(subset_list(releases["b"].parent),
                                                            "skip")})
    one_sided = set(_one_sided_alids())
    named = {d.split()[1] for d in refused.value.differences if d.startswith("names: ")}
    assert one_sided <= named, refused.value.differences


def _crossover_pair() -> tuple[np.float32, np.float32, np.float32, float, int]:
    """A crossover cell and its exact twin, built as the real-data run met them (round
    1, item 2): the union's crossover holds `float32(expit(logit(b) + k·step))`, decoded
    from the observed build's code, and the splice the exact source `float32` the code was
    rounded from, its residual just under half a step, on the side away from the decoded
    value's own rounding. Returns (baseline, union's value, splice's value, step, k)."""
    step, b = 0.5 / 127, np.float32(0.99)
    lb = float(np.log(b / (1 - b)))
    for k in range(40, 127):
        centre = lb + k * step
        decoded = np.float32(1 / (1 + np.exp(-centre)))
        rounding = float(exact_eaf_logits(np.array([decoded]))[0]) - centre
        target = centre - np.sign(rounding) * (step / 2 - abs(rounding) / 10)
        exact = np.float32(1 / (1 + np.exp(-target)))
        residual = float(exact_eaf_logits(np.array([exact]))[0]) - centre
        apart = abs(float(exact_eaf_logits(np.array([exact]))[0])
                    - float(exact_eaf_logits(np.array([decoded]))[0]))
        if abs(residual) <= step / 2 and apart > step / 2:
            return b, decoded, exact, step, k
    raise AssertionError("no crossover pair past the half step in the searched codes")


def test_a_crossover_exception_carries_its_decoded_float32_rounding() -> None:
    """A crossover's value was decoded from a code and rounded to `float32`: against its
    exact twin it is off by the code's half step plus that rounding, which the half step
    alone does not cover (all 368 of the real-data run's Dense cells past the bound, each
    within it, the largest at 0.967 of it). Its allowance is both."""
    from opengwasdb.store_reader.encoding.plan import EAF_EXCEPTION

    b, decoded, exact, step, _ = _crossover_pair()
    codes, baseline, keys = (np.array([EAF_EXCEPTION], np.int8), np.array([b], np.float32),
                             np.array([0], np.int64))

    def group(value: np.float32) -> dict[str, np.ndarray]:
        return {"eaf_exception_index": np.array([0], np.int64),
                "eaf_exception_value": np.array([value], np.float32)}

    union = _eaf_cells(group(decoded), codes, baseline, step, keys, np.array([True]))
    splice = _eaf_cells(group(exact), codes, baseline, step, keys, np.array([False]))
    assert union[1][0] > step / 2  # the crossover's rounding, at its own value
    assert eaf_logits_agree(union[0], union[1], splice[0], splice[1])[0]


def test_rho_holds_real_data_to_the_ruled_bound(
    releases: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """In real-data mode the Rho comparison holds the pair to difference 4's ruled bound,
    0 (bitwise), as on the Trial, rather than failing until a bound is ruled."""
    monkeypatch.setattr(sys.modules[__name__], "TRIAL", False)
    test_rho_is_the_unions_within_adr_8as_bound(releases)
