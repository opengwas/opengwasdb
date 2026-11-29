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
between two sources at one site: see the #522 report), so splice and union agree.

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

**`eaf`, D2's bound.** A coded cell is a float64 logit with half its release's step; an
exact exception is its `float32` value, which both builds hold from the same source
value, so two exceptions compare equal and an exception against a coded cell within the
coded side's half step. The one widening: a **crossover** cell, whose value completion
took from a coded Overflow cell of the observed build (named by that build), carries its
release's half step as well; an exact Increment cell carried into the splice does not.

**Reached by the Trial build:** a union `residual_range` other than R_B's (2.0 against
0.5, difference 3). **Not reached, so covered only by the real-data run:** Rho products
that block differently (every pair here is bitwise the union's); difference 5's two gate cases (an
overlap or variance gate deciding one reference and not the other: B's Analyses observe
every panel row, so both overlaps are full); a Dense reference row only I observes with
an EAF; and §7's opposite-allele-order pair.
"""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from opengwasdb.encoding.codec import (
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


def _named_alids() -> tuple[str, ...]:
    """The Trial's named rows' ALIDs, read from its panel when a Trial test asks."""
    from clump_stores import panel_rows

    rows = panel_rows()
    return tuple(rows[i].alid for i in NAMED_ROWS)


def _trial_names() -> dict[tuple[str, str], str]:
    """Each `(analysis_id, ALID)` source row's rsID (module docstring)."""
    kept_blank, named_twice, i_blank, agreed = _named_alids()
    return {
        ("b", kept_blank): "rs700000001",
        ("a", named_twice): "rs700000002", ("b", named_twice): "rs700000002",
        ("d", named_twice): "rs700000003",
        ("a", i_blank): "rs700000004",
        ("a", agreed): "rs700000005", ("b", agreed): "rs700000005",
    }

#: `analyses.tsv`'s columns permitted to differ, by the difference that permits them.
ORIENTATION = ("eaf_orientation", "eaf_orientation_r", "eaf_orientation_n")  # 5
INDEX = ("analysis_index",)  # 1

#: Permitted difference 4's tolerance, measured on the Trial Store on 29 Nov 2026: 0.0.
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
    from splice_releases import SUBSET, build_published, subset_list

    from opengwasdb.completion.ld_panel import PanelSource
    from opengwasdb.completion.options import CompletionOptions
    from opengwasdb.layouts.hybrid.complete import complete_hybrid_store
    from opengwasdb.layouts.hybrid.splice import SubsetInput, splice_release

    names = _trial_names()
    r_b = build_published(root / "b", B, names, "drop")
    union = build_published(root / "union", None, names, "drop")
    rows = analysis_rows()
    observed = build_increment_observed(root / "i", r_b, {aid: rows[aid] for aid in ADDED},
                                        ancestry={"b": "EUR", "d": "AFR"}, names=names,
                                        on_rsid_conflict="drop")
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


def _eaf_cells(group: Any, codes: np.ndarray, baseline: np.ndarray, step: float,
               keys: np.ndarray, crossover: np.ndarray | None = None
               ) -> tuple[np.ndarray, np.ndarray]:
    """Coded `eaf` cells as float64 logits and allowances (`codec.stored_eaf_logits`). An
    exception in a `crossover` cell, whose value completion took from the observed
    build's coded Overflow cell, carries this release's half step (module docstring)."""
    table = (np.asarray(group["eaf_exception_index"][:], np.int64),
             np.asarray(group["eaf_exception_value"][:], np.float32))
    logits, allowance = stored_eaf_logits(codes, baseline, step, exception_values(*table, keys))
    if crossover is not None:
        carried = (np.asarray(codes) == EAF_EXCEPTION) & crossover
        allowance = allowance + np.where(carried, step / 2, 0.0)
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
    union's."""
    return (_crossovers(releases["b_observed"], releases["splice"], _kept_ids(releases)),
            _crossovers(releases["union_observed"], releases["union"]))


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
                  "eaf": logits[:, i], "allowance": allowance[:, i]}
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
        out[aid] = {
            str(alids[v]): (float(z), float(se), int(st), float(logits[lo + k]),
                            float(allowance[lo + k]))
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
    """Every Dense cell: z, se and imputed exactly; eaf absent where the union's is, then
    within each side's allowance in float64 logit (`codec.eaf_logits_agree`)."""
    got, want = _dense(splice, crossings[0]), _dense(union, crossings[1])
    found = []
    for aid in want:
        for name in ("z", "se", "imputed"):
            rows = np.flatnonzero(_bits(want[aid][name]) != _bits(got[aid][name]))
            found += [f"dense {name}: {aid} row {int(r)}" for r in rows]
        absent = np.isnan(want[aid]["eaf"]) != np.isnan(got[aid]["eaf"])
        found += [f"dense eaf missingness: {aid} row {int(r)}" for r in np.flatnonzero(absent)]
        apart = ~absent & ~eaf_logits_agree(want[aid]["eaf"], want[aid]["allowance"],
                                            got[aid]["eaf"], got[aid]["allowance"])
        found += [f"dense eaf: {aid} row {int(r)}" for r in np.flatnonzero(apart)]
    return found


def overflow_differences(splice: Path, union: Path) -> list[str]:
    got, want = _overflow(splice), _overflow(union)
    found = []
    for aid, cells in want.items():
        if set(got[aid]) != set(cells):
            found.append(f"overflow: {aid} holds other variants")
            continue
        for alid, (z, se, status, logit, allow) in cells.items():
            gz, gse, gstatus, glogit, gallow = got[aid][alid]
            if (gz, gse, gstatus) != (z, se, status):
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
    found = []
    for name in names:
        want, got = _subset(union, name, crossings[1]), _subset(splice, name, crossings[0])
        for key, cell in want.items():
            mine = got.get(key)
            if mine is None or mine[:4] != cell[:4] or not eaf_logits_agree(
                    np.array([cell[4]]), np.array([cell[5]]), np.array([mine[4]]),
                    np.array([mine[5]])).all():
                found.append(f"subset {name}: {key} is {mine}, the union's {cell}")
        if len(got) != len(want):
            found.append(f"subset {name}: {len(got)} cells, the union's {len(want)}")
    return found


def _subset(release: Path, name: str, crossovers: Crossovers
            ) -> dict[tuple[str, str], tuple[Any, ...]]:
    group = release_arrays(release / "dense")["indexed_subsets"][name]
    slots = np.asarray(group["variant_index"][:], np.int64)
    alids = _dense_alids(release)[slots]
    z, se = np.asarray(group["z"][:]), np.asarray(group["se"][:])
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
    se_bits = _bits(se)
    return {
        (str(alids[j]), aid): (int(z[i, j]), _finite(overflow[i, j]), int(se_bits[i, j]),
                               int(imputed[i, j]), float(logits[i, j]), float(allowance[i, j]))
        for i, aid in enumerate(_order(release)) for j in range(z.shape[1])
    }


def _finite(value: Any) -> float | None:
    return float(value) if np.isfinite(value) else None


def tier_differences(
    splice: Path, union: Path, crossings: tuple[Crossovers, Crossovers]
) -> list[str]:
    """Every Top-Hit tier row of both components, with its Clump assignment (each named
    group's lead offset or marker, and r), keyed by tier, `analysis_id` and ALID. A tier
    `eaf` is its grid cell decoded to `float32`: within the two cells' allowances, as the
    cell comparison classifies them (coded or exact, crossover or not), plus each
    value's own rounding."""
    found = []
    for component in ("dense", "ragged"):
        want = _tier(union, component, _cell_allowances(union, component, crossings[1]))
        got = _tier(splice, component, _cell_allowances(splice, component, crossings[0]))
        for key in sorted(set(want) | set(got)):
            a, b = want.get(key), got.get(key)
            if a is None or b is None or a[:-2] != b[:-2] or not _tier_eaf_agree(a, b):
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


def _tier(release: Path, component: str, allowances: dict[tuple[str, int], float]
          ) -> dict[tuple[str, ...], tuple[Any, ...]]:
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
            out[(tier, aid, str(alids[index[k]]))] = (
                float(columns["z"][k]), float(columns["se"][k]),
                int(columns["imputed"][k]) if "imputed" in columns else None, names,
                None if lead is None else tuple(lead[k].tolist()),
                None if r is None else tuple(r[k].tolist()),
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
    crossings = _crossings(releases)
    assert sum(len(rows) for rows in crossings[1].values()) > 0


def test_the_axis_is_the_unions(releases: dict[str, Path]) -> None:
    assert axis_differences(releases["splice"], releases["union"]) == []


def _permitted_names(releases: dict[str, Path]) -> set[str]:
    """Difference 6's rows: SOURCE blanks kept against a name only I gave, and names
    withheld because the Increment names the variant otherwise (an opposite-order pair the
    union may keep)."""
    plan = plan_splice(releases["b"], add=releases["increment"])
    return {item["alid"] for item in plan.kept_blanks} | {
        item["alid"] for item in plan.name_changes
        if item["field"] == "rsid" and item["increment"] is not None}


def test_every_name_is_the_unions_but_difference_6(releases: dict[str, Path]) -> None:
    permitted = _permitted_names(releases)
    assert name_differences(releases["splice"], releases["union"], permitted) == []
    if TRIAL:
        assert permitted == {_named_alids()[0]}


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
    """Permitted difference 4. On the Trial Store, its measured tolerance (0.0). ADR 0109
    §8a states no bound for real data, so on real data the largest difference is
    written to the reach record and the test fails, naming it, until a bound is ruled."""
    differences = rho_differences(releases["splice"], releases["union"], RHO_TOLERANCE)
    if TRIAL:
        assert differences == []
    else:
        pytest.fail(f"ADR 0109 §8a states no real-data Rho bound; the largest difference "
                    f"here is {_rho_largest(releases)}: {len(differences)} pairs exceed 0")


def _rho_largest(releases: dict[str, Path]) -> float:
    got, want = _rho(releases["splice"]), _rho(releases["union"])
    return max((abs(want[k][0] - got[k][0]) for k in want
                if np.isfinite(want[k][0]) and np.isfinite(got[k][0])), default=0.0)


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
    `eaf` within δ plus the answered values' own rounding; what remains is exactly Rho
    (its own test), the orientation (difference 5) and the names (their own test)."""
    with query_store(releases["union"]) as q:
        reference = reference_of(q)
    want = projected_arrays(releases["union"], reference, query=query_store)
    got = projected_arrays(releases["splice"], reference, query=query_store)
    tolerance = _delta(releases["splice"], releases["union"]) + _answered_rounding(want, got)
    differences = array_differences(want, got, eaf_logit_tolerance=tolerance)
    unexplained = [d for d in differences if not d.startswith(("rho/", "names/")) and not any(
        d.endswith(f"/{column}") for column in ORIENTATION)]
    assert unexplained == []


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
    reaches unequal ranges (R_B measures 2.0, the union 0.5: difference 3) and none of
    the others."""
    reach = _reach(releases)
    target = os.environ.get("SPLICE_EQUIVALENCE_REACH")
    if target:
        Path(target).write_text(json.dumps(reach, indent=2) + "\n")
    if TRIAL:
        assert reach["unequal_ranges"] is True and reach["rho_pairs_differing"] == 0
        assert reach["opposite_order_withheld"] == 0
        assert reach["reference_rows_only_i_observes"] == 0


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
    return {
        "overlap_gate": sum(1 for a, b in gates if (a == "overlap") != (b == "overlap")),
        "variance_gate": sum(1 for a, b in gates if (a == "variance") != (b == "variance")),
        "unequal_ranges": _step(splice) != _step(union),
        "rho_pairs_differing": len(differing),
        "rho_largest_difference": max(differing, default=0.0),
        "reference_rows_only_i_observes": int(
            (np.isnan(baselines[0]) & np.isfinite(baselines[1])).sum()),
        "opposite_order_withheld": sum(
            1 for item in plan.name_changes
            if item["field"] == "rsid" and item["increment"] and named.get(item["alid"])),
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
