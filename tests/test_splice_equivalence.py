"""ADR 0109 §8a: an add spliced in equals a from-scratch build of the union, except the
permitted differences, each asserted to be exactly the one named (#522).

1. `R_B`: `splice_releases`' Trial Store of B = {a, c, e}, completed, with every post step.
2. `R_splice`: an Increment of I = {b, d}, built with `--increment-of R_B` and completed
   against the same panel, spliced into `R_B`.
3. `R_union`: B ∪ I built and completed from scratch: `splice_seed`, the same five
   Analyses from the same sources, in manifest order a, b, c, d, e.

I's manifest rows interleave with B's, so permitted difference 1 is exercised. Every
structure is compared keyed by `analysis_id` and ALID: the shared axis row for row, every
Dense cell and Overflow association of every Analysis, `analyses.tsv`, `completion_quality`,
the completion totals, and the union's own question set (tiers, Clumps, the Indexed Variant
Subset, the tables) projected onto both. Expected values are the union's, `R_B`'s or
literals; none is computed by splice.

**On real data** (ADR 0109 §8a, the owner's run): set `SPLICE_EQUIVALENCE` to a JSON object
naming the four releases (`b`, `increment`, `splice`, `union`) and run this module with
`-k "not fixture and not finds"`: every comparison then reads them instead of the Trial
Store, its ids taken from the releases themselves.

Fixture cases the Trial Store does not reach, named so their absence is seen: §7's names
(no source names a variant here; `test_splice_add` holds the two rows it can reach), a
Dense reference row only I observes with an EAF (B's `a` observes every panel row), a
union `residual_range` other than R_B's (both measure 0.5), and Rho products that block
differently (`RHO_TOLERANCE`).
"""

from __future__ import annotations

import json
from contextlib import closing
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from clump_stores import LD_STORE, analysis_rows
from splice_increments import build_increment_observed, source_panel
from splice_releases import SUBSET, build_published, subset_list

from opengwasdb.completion.ld_panel import PanelSource
from opengwasdb.completion.options import CompletionOptions
from opengwasdb.layouts.hybrid.complete import complete_hybrid_store
from opengwasdb.layouts.hybrid.splice import SubsetInput, splice_release
from opengwasdb.query import query_store
from opengwasdb.store import open_store
from opengwasdb.store.query_digests import array_differences, projected_arrays, reference_of
from opengwasdb.store_reader.analyses import read_analyses
from opengwasdb.store_reader.hybrid import dense_to_shared_path
from opengwasdb.store_reader.manifest import release_spaces
from opengwasdb.store_reader.release import release_arrays

B = ("a", "c", "e")
ADDED = ("b", "d")

#: `analyses.tsv`'s columns permitted to differ, by the difference that permits them.
ORIENTATION = ("eaf_orientation", "eaf_orientation_r", "eaf_orientation_n")  # 5
INDEX = ("analysis_index",)  # 1

#: The Rho tolerance against the union (permitted difference 4), measured on this fixture
#: on 29 Nov 2026: 0.0, every pair bitwise the union's. Five Analyses' products block the
#: same way in both builds; §8a's case "B wide enough that the union's products block
#: differently" needs a grid wider than a cheap build makes, and is not reached here.
#: Kept pairs equal R_B's bytes exactly (`test_splice_add`).
RHO_TOLERANCE = 0.0


@pytest.fixture(scope="module")
def releases(splice_seed: Path, tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """R_B, the Increment, R_splice and R_union, built once for the module; or, on real
    data, the four `SPLICE_EQUIVALENCE` names (module docstring)."""
    import os

    if os.environ.get("SPLICE_EQUIVALENCE"):
        named = json.loads(os.environ["SPLICE_EQUIVALENCE"])
        return {key: Path(named[key]) for key in ("b", "increment", "splice", "union")}
    root = tmp_path_factory.mktemp("equivalence")
    r_b = build_published(root / "b", B)
    rows = analysis_rows()
    observed = build_increment_observed(root / "i", r_b, {aid: rows[aid] for aid in ADDED},
                                        ancestry={"b": "EUR", "d": "AFR"})
    increment = root / "i" / "increment.opengwasdb"
    complete_hybrid_store(observed, increment, PanelSource(source_panel(r_b), ancestry="EUR"),
                          CompletionOptions(min_cor=0.0, release_id="increment"))
    spliced = root / "spliced.opengwasdb"
    splice_release(r_b, spliced, add=increment, ld_stores={"EUR": str(LD_STORE)},
                   indexed_subsets={SUBSET: SubsetInput(subset_list(root / "b"), "skip")})
    return {"b": r_b, "increment": increment, "splice": spliced, "union": splice_seed}


def _manifest(release: Path, name: str = "manifest.json") -> dict[str, Any]:
    data: dict[str, Any] = json.loads((release / name).read_text())
    return data


def _delta(*releases: Path) -> float:
    """D2's bound: the sum of each release's half step, `r/254`, read from its manifest."""
    return sum(_manifest(r)["encoding"]["eaf"]["residual_range"] / 254 for r in releases)


def _rows(release: Path) -> dict[str, dict[str, str]]:
    return {row["analysis_id"]: row for row in read_analyses(release / "analyses.tsv").rows}


def _alids(release: Path) -> list[str]:
    with closing(open_store(release).variant_axis(aliases=False)) as axis:
        return [record.alid for record in axis.records()]


def _dense(release: Path) -> dict[str, dict[str, np.ndarray]]:
    """Every Dense plane decoded, a column per `analysis_id`, rows in Dense ALID order."""
    from ogquery.encoding.planes import DenseEafPlane, DenseSePlane, DenseZPlane

    group = release_arrays(release / "dense")
    encoding = open_store(release / "dense").manifest.encoding
    planes = {"z": DenseZPlane.open(group, encoding), "se": DenseSePlane.open(group, encoding),
              "eaf": DenseEafPlane.open(group, encoding)}
    n = int(group["imputed"].shape[0])
    decoded = {name: np.asarray(plane.band(0, n)) for name, plane in planes.items()}
    decoded["imputed"] = np.asarray(group["imputed"][:])
    order = sorted(_rows(release).values(), key=lambda row: int(row["analysis_index"]))
    return {row["analysis_id"]: {name: values[:, i] for name, values in decoded.items()}
            for i, row in enumerate(order)}


def _overflow(release: Path) -> dict[str, dict[str, dict[str, float]]]:
    """Every Overflow association, by `analysis_id`, then ALID."""
    from ogquery.associations.cells import Cells
    from ogquery.associations.csr import CsrReader

    reader = CsrReader.open(release, open_store(release).manifest.encoding,
                            source=str(release), requires_mask=False)
    alids = np.asarray(_alids(release), dtype=object)
    out: dict[str, dict[str, dict[str, float]]] = {}
    for aid, row in _rows(release).items():
        found = reader.read(Cells.analysis(int(row["analysis_index"])),
                            expect_spaces=release_spaces(release))
        out[aid] = {
            str(alid): {"z": float(z), "se": float(se), "eaf": float(eaf), "status": int(st)}
            for alid, z, se, eaf, st in zip(alids[np.asarray(found.variant_index)],
                                            found.z, found.se, found.eaf, found.status,
                                            strict=True)
        }
    return out


def _logit(values: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.asarray(np.log(values / (1 - values)))


def _eaf_within(want: np.ndarray, got: np.ndarray, delta: float) -> np.ndarray:
    a, b = np.asarray(want, np.float64), np.asarray(got, np.float64)
    same = (np.isnan(a) & np.isnan(b)) | (a == b)
    distance = np.abs(_logit(a) - _logit(b))
    return np.asarray(same | (np.isfinite(distance) & (distance <= delta)))


# ── the fixture means something ───────────────────────────────────────────────


def test_the_fixture_reaches_the_cases_it_names(releases: dict[str, Path]) -> None:
    """I's rows interleave with B's; the union holds the same five Analyses; I's `b` is
    imputed (EUR) and `d` is not (AFR), as in the union."""
    assert sorted(_rows(releases["union"])) == ["a", "b", "c", "d", "e"]
    assert [r["analysis_id"] for r in sorted(_rows(releases["splice"]).values(),
                                             key=lambda r: int(r["analysis_index"]))] == [
        "a", "c", "e", "b", "d"]
    totals = {aid: int(row["completion_n_imputed_total"])
              for aid, row in _rows(releases["union"]).items()}
    assert totals["b"] > 0 and totals["d"] == 0


# ── matches the union ─────────────────────────────────────────────────────────


def test_the_axis_is_the_unions(releases: dict[str, Path]) -> None:
    """§2: SOURCE's axis ∪ the Increment's is the union's, row for row; and the Dense axis
    is the identity."""
    assert _alids(releases["splice"]) == _alids(releases["union"])
    for release in (releases["splice"], releases["union"]):
        assert np.all(np.diff(np.load(dense_to_shared_path(release))) > 0)
    assert np.array_equal(np.load(dense_to_shared_path(releases["splice"])),
                          np.load(dense_to_shared_path(releases["union"])))


def test_every_dense_cell_is_the_unions_but_eaf_within_the_bound(
    releases: dict[str, Path]
) -> None:
    """z, se and imputed exactly, every Analysis, every row; eaf within
    `r_splice/254 + r_union/254` in logit (permitted difference 2), and not identical:
    the comparison is not vacuous."""
    got, want = _dense(releases["splice"]), _dense(releases["union"])
    delta = _delta(releases["splice"], releases["union"])
    moved = 0
    for aid in sorted(_rows(releases["union"])):
        for name in ("z", "se", "imputed"):
            assert want[aid][name].tobytes() == got[aid][name].tobytes(), (aid, name)
        assert _eaf_within(want[aid]["eaf"], got[aid]["eaf"], delta).all(), aid
        moved += int((want[aid]["eaf"] != got[aid]["eaf"]).sum())
    assert moved > 0


def test_every_overflow_association_is_the_unions_but_eaf_within_the_bound(
    releases: dict[str, Path]
) -> None:
    got, want = _overflow(releases["splice"]), _overflow(releases["union"])
    delta = _delta(releases["splice"], releases["union"])
    for aid in sorted(_rows(releases["union"])):
        assert set(got[aid]) == set(want[aid]), aid
        for alid, cell in want[aid].items():
            mine = got[aid][alid]
            assert {k: mine[k] for k in ("z", "se", "status")} == {
                k: cell[k] for k in ("z", "se", "status")}, (aid, alid)
            assert _eaf_within(np.array([cell["eaf"]]), np.array([mine["eaf"]]), delta).all()


def test_analyses_tsv_is_the_unions_but_the_index_and_the_orientation(
    releases: dict[str, Path]
) -> None:
    """Permitted differences 1 and 5 only: every other column, the hit counts and the
    Clump counts included, is the union's. Kept rows keep R_B's orientation evidence."""
    got, want, r_b = _rows(releases["splice"]), _rows(releases["union"]), _rows(releases["b"])
    for aid in sorted(_rows(releases["union"])):
        differing = {k for k in want[aid] if want[aid][k] != got[aid].get(k)}
        assert differing <= set(INDEX + ORIENTATION), (aid, differing)
    for aid in _rows(releases["b"]):
        assert {k: got[aid][k] for k in ORIENTATION} == {k: r_b[aid][k] for k in ORIENTATION}
    assert any(got[aid][k] != want[aid][k] for aid in want for k in ORIENTATION)


def test_the_completion_quality_and_totals_are_the_unions(releases: dict[str, Path]) -> None:
    import sqlite3

    def rows(release: Path) -> set[tuple[Any, ...]]:
        ids = {int(r["analysis_index"]): aid for aid, r in _rows(release).items()}
        with closing(sqlite3.connect(release / "dense" / "index.sqlite")) as db:
            cursor = db.execute("SELECT * FROM completion_quality")
            columns = [c[0] for c in cursor.description]
            at = columns.index("analysis_index")
            return {(*row[:at], ids[row[at]], *row[at + 1:]) for row in cursor}

    assert rows(releases["splice"]) == rows(releases["union"])
    got = _manifest(releases["splice"], "dense/manifest.json")["provenance"]["completion"]
    want = _manifest(releases["union"], "dense/manifest.json")["provenance"]["completion"]
    for key in ("n_imputed", "n_missing_off_panel", "n_missing_imputation_failed"):
        assert got[key] == want[key], key


def test_the_unions_questions_answer_the_same(releases: dict[str, Path]) -> None:
    """The union's own question set, tiers, Clumps, the subset and the tables included,
    projected onto both by `analysis_id` and ALID (so permitted difference 1 is projected
    away) and compared with `eaf_logit_tolerance` at D2's bound. What remains is exactly
    permitted differences 4 (Rho, compared in its own test) and 5 (orientation)."""
    with query_store(releases["union"]) as q:
        reference = reference_of(q)
    want = projected_arrays(releases["union"], reference, query=query_store)
    got = projected_arrays(releases["splice"], reference, query=query_store)
    differences = array_differences(
        want, got, eaf_logit_tolerance=_delta(releases["splice"], releases["union"]))
    unexplained = [d for d in differences if not d.startswith("rho/") and not any(
        d.endswith(f"/{column}") for column in ORIENTATION)]
    assert unexplained == []


def test_rho_is_the_unions_within_the_measured_tolerance(releases: dict[str, Path]) -> None:
    """Permitted difference 4: every pair against the union within `RHO_TOLERANCE`,
    measured here and recorded; `n_null` exact."""
    import zarr

    from opengwasdb.layouts.dense.rho import packed_pair_index

    def pairs(release: Path) -> dict[tuple[str, str], tuple[float, int]]:
        rho = zarr.open_group(str(release / "dense" / "data.zarr" / "rho"), mode="r")
        index = {aid: int(r["analysis_index"]) for aid, r in _rows(release).items()}
        values, n_null = np.asarray(rho["rho"][:]), np.asarray(rho["n_null"][:])
        out = {}
        for i in index:
            for j in index:
                if index[i] > index[j]:
                    at = packed_pair_index(index[i], index[j])
                    out[tuple(sorted((i, j)))] = (float(values[at]), int(n_null[at]))
        return out

    got, want = pairs(releases["splice"]), pairs(releases["union"])
    assert set(got) == set(want)
    worst = max(abs(got[k][0] - want[k][0]) for k in want
                if np.isfinite(got[k][0]) or np.isfinite(want[k][0]))
    assert all(got[k][1] == want[k][1] for k in want)
    assert worst <= RHO_TOLERANCE, worst


def test_the_encoding_plan_is_r_bs(releases: dict[str, Path]) -> None:
    """Permitted difference 3: splice keeps R_B's plan; `z`'s scale is fixed."""
    got, r_b, union = (_manifest(releases[k])["encoding"] for k in ("splice", "b", "union"))
    assert got == r_b
    assert got["z"] == union["z"] and got["se"] == union["se"]


def test_the_comparison_finds_a_cell_that_differs(
    releases: dict[str, Path], tmp_path: Path
) -> None:
    """The comparison is not vacuous: one added z code moved in a copy of R_splice is the
    one difference it finds. (A surgery that moved it is refused by splice's own proof
    first, so the copy is mutated after the fact.)"""
    import shutil

    import zarr

    copy = Path(shutil.copytree(releases["splice"], tmp_path / "copy.opengwasdb"))
    plane = zarr.open_array(str(copy / "dense" / "data.zarr" / "z"), mode="r+")
    column = int(_rows(copy)["b"]["analysis_index"])
    plane[3, column] = np.int16(int(plane[3, column]) + 5)
    got, want = _dense(copy), _dense(releases["union"])
    differing = {(aid, int(row)) for aid in want
                 for row in np.flatnonzero(want[aid]["z"].view("u4") != got[aid]["z"].view("u4"))}
    assert differing == {("b", 3)}
