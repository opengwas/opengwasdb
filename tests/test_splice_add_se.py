"""`splice-release --add` into a release whose `se` is `int8_residual` (ADR 0112 §3-§5,
owner ruling 10, #522).

The release is `splice_releases`' seed built with `residual_se()`, its SEs `varied_se`'s, so
its `se` plane is `int8_residual` with a fit that has a slope; the Increment is
`splice_increments`' `f`, `g` and a new `a`, the same SEs but five times over on about one
row in seventy (`_outlying_se`), its `se` exact (`float16`). One splice, run once for the
module, replaces `a` and adds `f` and `g`; its outlying cells are exact exceptions, enough
in each component for the #355 rule, its minimum lowered to `JUDGED`, to judge them.

Expected values come from the seed, the Increment or the spliced release through the query
surface and the stored arrays, or are literals: an added Analysis's expected coefficients are
an ordinary least-squares fit, `numpy.polyfit`, of `log(se)` on `log(2f(1 - f))` over its own
observed cells, the Increment's exact SEs against the frequencies the spliced release decodes.
"""

from __future__ import annotations

import json
from contextlib import closing
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import zarr
from clump_stores import LD_STORE
from splice_increments import analysis_answer, build_increment, increment_rows
from splice_releases import (
    SUBSET,
    answer_proof_stood_down,
    build_published,
    subset_list,
    varied_se,
)

from opengwasdb.encoding import SE_EXCEPTION_BUDGET
from opengwasdb.splice.release import SpliceError, SubsetInput, splice_release
from opengwasdb.store_reader.release import release_arrays

KEPT = ["b", "c", "d", "e"]
ADDED = ["f", "g", "a"]
EUR = {"EUR": str(LD_STORE)}


def _manifest(release: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((release / "manifest.json").read_text())
    return data


@pytest.fixture(scope="module")
def seed(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The seed, its `se` plane `int8_residual` (module docstring)."""
    release = build_published(tmp_path_factory.mktemp("residual-seed"), se=varied_se,
                              residual=True)
    se = _manifest(release)["encoding"]["se"]
    assert se["kind"] == "int8_residual" and se["residual_range"] > 0
    assert len(np.unique(release_arrays(release / "dense")["se_coefficients"][:, 1])) > 1
    return release


@pytest.fixture(scope="module")
def increment(seed: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """`f`, `g` and a new `a`, their SEs `_outlying_se`'s."""
    built = build_increment(tmp_path_factory.mktemp("residual-increment"), seed,
                            se=_outlying_se)
    assert _manifest(built)["encoding"]["se"] == {"kind": "float16"}
    return built


def _splice(source: Path, increment: Path, destination: Path, drop: list[str]) -> Any:
    return splice_release(source, destination, add=increment, drop=drop, ld_stores=EUR,
                          indexed_subsets={SUBSET: SubsetInput(subset_list(source.parent),
                                                               "skip")})


@pytest.fixture(scope="module")
def spliced(seed: Path, increment: Path, tmp_path_factory: pytest.TempPathFactory
            ) -> dict[str, Any]:
    """The Increment spliced into the seed, replacing `a` (and so validated), with the #355
    rule judging any table of `JUDGED` exceptions or more."""
    from opengwasdb.validation.rules import side_tables

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(side_tables, "FLOAT16_EXACT_MINIMUM", JUDGED)
        run = _splice(seed, increment,
                      tmp_path_factory.mktemp("residual-added") / "out.opengwasdb", ["a"])
    return {"path": run.destination, "report": run.report}


def _answer(release: Path, analysis_id: str) -> dict[str, tuple[float, float]]:
    """One Analysis's (se, eaf) by ALID, decoded through the query surface."""
    return {alid: (cell["se"], cell["eaf"])
            for alid, cell in analysis_answer(release, analysis_id).items()}


def _owners_fit(increment: Path, spliced: Path, analysis_id: str) -> np.ndarray:
    """`log(se) = a + b log(2f(1 - f))` by least squares over the Analysis's own observed
    cells, as a build fits it: the observed Increment's exact SE (its `se_exact`), the
    spliced release's decoded EAF (module docstring)."""
    observed = increment.parent / "observed" / "observed.opengwasdb"
    exact, decoded = _exact_se(observed, analysis_id), _answer(spliced, analysis_id)
    se = np.array([exact[alid] for alid in exact])
    eaf = np.array([decoded[alid][1] for alid in exact])
    use = np.isfinite(se) & (se > 0) & (eaf > 0) & (eaf < 1)
    assert use.sum() > 100
    slope, intercept = np.polyfit(np.log(2 * eaf[use] * (1 - eaf[use])), np.log(se[use]), 1)
    return np.array([intercept, slope])


def test_an_add_into_a_residual_release_publishes_and_validates(
    spliced: dict[str, Any], seed: Path
) -> None:
    report = spliced["report"]
    assert report["validate"]["ok"] is True
    assert _manifest(spliced["path"])["encoding"] == _manifest(seed)["encoding"]
    assert report["added_analyses"]["se"]["residual_range"] == _manifest(seed)["encoding"][
        "se"]["residual_range"]


@pytest.mark.parametrize("analysis_id", ADDED)
def test_an_added_analysis_is_fitted_on_its_own_cells(
    spliced: dict[str, Any], increment: Path, analysis_id: str
) -> None:
    """Its `se_coefficients` row, in both components, is the least-squares fit on its own
    cells; the report and the lineage entry record the row stored."""
    j = len(KEPT) + ADDED.index(analysis_id)
    dense = release_arrays(spliced["path"] / "dense")["se_coefficients"][:]
    ragged = release_arrays(spliced["path"])["ragged"]["se_coefficients"][:]
    assert dense.shape == (len(KEPT) + len(ADDED), 2)
    assert dense.tobytes() == ragged.tobytes()
    np.testing.assert_allclose(dense[j], _owners_fit(increment, spliced["path"], analysis_id),
                               rtol=1e-4, atol=1e-5)
    recorded = spliced["report"]["added_analyses"]["analyses"][analysis_id]
    assert recorded["se_coefficients"] == [float(x) for x in dense[j]]
    assert recorded["se_cells"] > 400
    assert 0 <= recorded["se_exception_fraction"] <= SE_EXCEPTION_BUDGET
    entry = _manifest(spliced["path"])["provenance"]["lineage"][-1]["se_fit"]
    assert {r["analysis_id"]: r for r in entry["analyses"]}[analysis_id] == {
        "analysis_id": analysis_id, **{k: recorded[k] for k in (
            "se_coefficients", "se_cells", "se_exceptions", "se_exception_fraction",
            "se_observed_cells", "se_observed_exceptions", "se_observed_exception_fraction",
            "se_worst_relative_error")}}


@pytest.mark.parametrize("analysis_id", ADDED)
def test_an_added_se_decodes_within_half_the_releases_step(
    spliced: dict[str, Any], increment: Path, seed: Path, analysis_id: str
) -> None:
    """Of the Increment's exact SE (its `se_exact`), never its `float16` plane's (#355)."""
    half = _manifest(seed)["encoding"]["se"]["residual_range"] / 127 / 2
    want, got = _exact_se(increment, analysis_id), _answer(spliced["path"], analysis_id)
    held = {alid for alid, (se, _) in got.items() if np.isfinite(se)}
    assert held == set(want)
    for alid, se in want.items():
        assert abs(np.log(got[alid][0]) - np.log(se)) <= half + 1e-6, alid


def test_kept_se_codes_and_coefficients_are_sources_byte_for_byte(
    spliced: dict[str, Any], seed: Path
) -> None:
    source_ids = _ids(seed)
    kept = [source_ids.index(aid) for aid in KEPT]
    for component in ("dense", "ragged"):
        mine = (release_arrays(spliced["path"] / "dense") if component == "dense"
                else release_arrays(spliced["path"])["ragged"])
        theirs = (release_arrays(seed / "dense") if component == "dense"
                  else release_arrays(seed)["ragged"])
        assert (mine["se_coefficients"][: len(KEPT)].tobytes()
                == theirs["se_coefficients"][:][kept].tobytes()), component
    dense_mine, dense_theirs = (release_arrays(p / "dense")["se"][:] for p in (spliced["path"],
                                                                              seed))
    assert dense_mine[:, : len(KEPT)].tobytes() == dense_theirs[:, kept].tobytes()
    ragged = [release_arrays(p)["ragged"] for p in (spliced["path"], seed)]
    offsets = [np.asarray(g["offsets"][:]) for g in ragged]
    for new, old in enumerate(kept):
        assert (ragged[0]["se"][offsets[0][new]:offsets[0][new + 1]].tobytes()
                == ragged[1]["se"][offsets[1][old]:offsets[1][old + 1]].tobytes()), KEPT[new]
    for aid in KEPT:
        assert _answer(spliced["path"], aid) == _answer(seed, aid), aid


def _ids(release: Path) -> list[str]:
    from opengwasdb.store_reader.analyses import read_analyses

    return [row["analysis_id"] for row in read_analyses(release / "analyses.tsv").rows]


def _chaotic_se(analysis_id: str, eaf: float, row: Any) -> float:
    """SEs spread over four decades with no relation to the EAF: most residuals fall
    outside any candidate range."""
    return float(10.0 ** ((row.pos // 7) % 5 - 3))


def _refused(seed: Path, increment: Path, tmp_path: Path) -> str:
    destination = tmp_path / "out" / "spliced.opengwasdb"
    destination.parent.mkdir()
    with pytest.raises(SpliceError) as refused:
        _splice(seed, increment, destination, ["a"] if "a" in _ids(increment) else [])
    assert list(destination.parent.iterdir()) == []
    return str(refused.value)


def test_an_added_analysis_over_the_exception_budget_is_refused_before_any_write(
    seed: Path, tmp_path: Path
) -> None:
    rows = increment_rows()
    built = build_increment(tmp_path / "i", seed, {"f": rows["f"]}, se=_chaotic_se)
    message = _refused(seed, built, tmp_path)
    assert "f:" in message and "SE_EXCEPTION_BUDGET" in message and "fraction of" in message


def test_an_added_analysis_over_the_relative_error_budget_is_refused_before_any_write(
    seed: Path, increment: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The gate's measurement is each decoded SE against the Increment's exact one. Under
    any range a build can choose it stays below the 1% budget (at most `expm1(r / 254)`,
    0.79% at 2.0), so the budget is lowered to reach the refusal."""
    from opengwasdb.store_reader.encoding import plan

    monkeypatch.setattr(plan, "SE_RELATIVE_ERROR_BUDGET", 1e-6)
    message = _refused(seed, increment, tmp_path)
    for aid in ("f", "g"):
        assert f"{aid}: its worst relative SE error is" in message
    assert "SE_RELATIVE_ERROR_BUDGET (1e-06)" in message


def test_an_added_analysis_with_no_eaf_is_refused_by_name(seed: Path, tmp_path: Path) -> None:
    rows = increment_rows()
    built = build_increment(tmp_path / "i", seed, {"f": rows["f"], "g": rows["g"]},
                            se=varied_se, without_eaf=frozenset({"f"}))
    message = _refused(seed, built, tmp_path)
    assert "f: " in message and "have no EAF at their cell" in message
    assert "g: " not in message


def _planted(spliced: Path, tmp_path: Path, component: str, step: int) -> Path:
    """A copy of the spliced release with one added Analysis's (`f`'s) first coded SE
    moved `step` codes: past the half step whenever `step` is non-zero."""
    import shutil

    from opengwasdb.store_reader.encoding.plan import SE_CODE_MAX

    copy = Path(shutil.copytree(spliced, tmp_path / spliced.name))
    if component == "dense":
        plane = zarr.open_array(str(copy / "dense" / "data.zarr" / "se"), mode="r+")
        column = len(KEPT) + ADDED.index("f")
        codes = np.asarray(plane[:, column])
        row = int(np.flatnonzero((codes > -100) & (codes < SE_CODE_MAX - step))[0])
        plane[row, column] = np.int8(int(codes[row]) + step)
        return copy
    group = zarr.open_group(str(copy / "data.zarr" / "ragged"), mode="r+")
    first = int(group["offsets"][len(KEPT) + ADDED.index("f")])
    codes = np.asarray(group["se"][first:])
    at = first + int(np.flatnonzero((codes > -100) & (codes < SE_CODE_MAX - step))[0])
    group["se"][at] = np.int8(int(group["se"][at]) + step)
    return copy


@pytest.mark.parametrize(("component", "named"), [
    ("dense", "Dense se of added f at row"), ("ragged", "Overflow se of added f")])
def test_the_cell_proof_refuses_an_added_se_past_the_bound(
    spliced: dict[str, Any], seed: Path, increment: Path, tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch, component: str, named: str,
) -> None:
    """An added SE code moved one step decodes `exp(step)` away, past half a step of the
    Increment's exact value: the cell proof names it. Unmoved, the copy proves."""
    from opengwasdb.splice import proof as splice_proof
    from opengwasdb.splice.proof import prove_splice
    from opengwasdb.splice.release import SpliceProofError, plan_splice
    from opengwasdb.store_reader.guard import ReleaseIdentity

    plan = plan_splice(seed, add=increment, drop=["a"])
    monkeypatch.setattr(splice_proof, "_answer_proof", lambda *_args: ({}, []))
    manifest = _manifest(spliced["path"])
    identity = ReleaseIdentity(manifest["store_id"], manifest["release_id"])
    prove_splice(plan, _planted(spliced["path"], tmp_path / "same", component, 0), identity)
    with pytest.raises(SpliceProofError) as refused:
        prove_splice(plan, _planted(spliced["path"], tmp_path / "moved", component, 1),
                     identity)
    assert any(d.startswith(named) for d in refused.value.differences), refused.value.differences


def test_the_answer_proof_holds_an_added_se_to_the_half_step(
    spliced: dict[str, Any], seed: Path, increment: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The answer proof's `se` allowance is what lets an added Analysis's answers agree:
    at none, a residual-coded SE differs from the Increment's exact one, so the comparison
    is not vacuous; `se` and `beta` are where it differs."""
    from opengwasdb.splice import proof as splice_proof
    from opengwasdb.splice.release import plan_splice
    from opengwasdb.store_reader.guard import ReleaseIdentity

    answers = spliced["report"]["proof"]["answer_proof"]["added"]
    assert answers["differences"] == 0 and answers["questions"] > 0
    assert answers["se_half_step"] == _manifest(seed)["encoding"]["se"]["residual_range"] / 254
    plan = plan_splice(seed, add=increment, drop=["a"])
    manifest = _manifest(spliced["path"])
    identity = ReleaseIdentity(manifest["store_id"], manifest["release_id"])
    monkeypatch.setattr(splice_proof, "_se_half_step", lambda _source: 0.0)
    _, differences = splice_proof._added_answer_proof(plan, spliced["path"], identity)
    assert differences and {d.rsplit("/", 1)[-1] for d in differences} <= {"se", "beta"}
    assert any(d.endswith("/se") for d in differences), differences


@pytest.mark.parametrize(("decoded", "agrees"), [(65362.496, True), (65355.0, False)])
def test_the_added_answer_proof_holds_float16_endpoint_rounding(
    decoded: float, agrees: bool,
) -> None:
    from opengwasdb.encoding.codec import StoreCodec, decoded_se_differs
    from opengwasdb.splice.proof import _se_held
    from opengwasdb.store_reader.encoding.plan import (
        EafEncoding,
        SeEncoding,
        StoreEncoding,
        ZEncoding,
    )

    codec = StoreCodec(StoreEncoding(ZEncoding("float16"), SeEncoding("float16"),
                                     EafEncoding("float32")))
    exact = np.array([65490.0], np.float32)
    rounded = codec.float16_se(exact).astype(np.float32)
    assert rounded[0] == 65504.0
    result = np.array([decoded], np.float32)
    half_step = 0.5 / 254
    assert bool(decoded_se_differs(exact, result, half_step).any()) is (not agrees)
    # The half step alone is insufficient once the Increment answers from float16.
    assert abs(np.log(float(result[0]) / 65504.0)) > half_step

    z = np.array([2.0], np.float32)
    want = {"by_analysis": {"added": {"z": z, "se": rounded, "beta": z * rounded}}}
    got = {"by_analysis": {"added": {"z": z, "se": result, "beta": z * result}}}
    held = _se_held(want, got, half_step, codec)["by_analysis"]["added"]
    expected = rounded if agrees else result
    np.testing.assert_array_equal(held["se"], expected)
    np.testing.assert_array_equal(held["beta"], z * expected)


def _shallow_se(analysis_id: str, eaf: float, row: Any) -> float:
    """An SE flatter in its EAF than `varied_se` (slope -0.2 in `log(2f(1 - f))`), where an
    imputed SE, `median(se·√het)/√het`, lies on slope -1/2: imputed cells pull any fit that
    takes them in."""
    wobble = 1.0 + 0.15 * (((row.pos // 11) % 13) / 6.0 - 1.0)
    return round(0.03 * (2.0 * eaf * (1.0 - eaf)) ** -0.2 * wobble, 6)


@pytest.fixture(scope="module")
def imputing(seed: Path, tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """An Increment of `f` alone, its SEs `_shallow_se`'s, leaving out a quarter of the LD
    panel block's rows (every fourth), which completion imputes; spliced into the seed."""
    from clump_stores import _block_ld

    left_out = set(_block_ld()[0][1::4])
    rows = [r for r in increment_rows()["f"] if r.alid not in left_out]
    root = tmp_path_factory.mktemp("residual-imputing")
    increment = build_increment(root / "i", seed, {"f": rows}, se=_shallow_se)
    with answer_proof_stood_down():
        run = _splice(seed, increment, root / "out.opengwasdb", [])
    return {"increment": increment, "observed": root / "i" / "observed" / "observed.opengwasdb",
            "path": run.destination}


def test_an_added_analysis_is_fitted_on_its_observed_cells_only(
    imputing: dict[str, Path]
) -> None:
    """A build fits the cells it observed, and completion never refits: the added row is
    the least-squares fit on the Increment's observed cells, never pulled by its imputed
    ones, which the fixture makes sure exist and would move it."""
    exact = _answer(imputing["observed"], "f")
    completed, decoded = _exact_se(imputing["increment"], "f"), _answer(imputing["path"], "f")
    imputed = set(completed) - set(exact)
    assert len(imputed) >= 3

    def fit(alids: set[str]) -> np.ndarray:
        se = np.array([completed[a] for a in sorted(alids)])
        eaf = np.array([decoded[a][1] for a in sorted(alids)])
        use = np.isfinite(se) & (se > 0) & (eaf > 0) & (eaf < 1)
        slope, intercept = np.polyfit(np.log(2 * eaf[use] * (1 - eaf[use])), np.log(se[use]), 1)
        return np.array([intercept, slope])

    observed, everything = fit(set(exact)), fit(set(completed))
    # The imputed cells would move it ten times past the tolerance below.
    assert np.abs(observed - everything).max() > 1e-4
    row = release_arrays(imputing["path"] / "dense")["se_coefficients"][-1]
    np.testing.assert_allclose(row, observed, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize(("imputed_exceptions", "refused"), [(30, False), (27, True)])
def test_the_exception_budget_counts_observed_ses_alone(
    imputed_exceptions: int, refused: bool
) -> None:
    """30 of 200 SEs are exceptions, 15% in all. With every one imputed the add passes, as a
    completion records and never refuses them; with 3 of the 100 observed it is refused."""
    from opengwasdb.encoding.se_counts import SeExceptionCounts
    from opengwasdb.splice.add import AddRefused
    from opengwasdb.splice.se import _Measured, _refuse_gates

    counts = SeExceptionCounts(*(np.array([n]) for n in (200, 30, 100, imputed_exceptions)))
    measured = _Measured(np.array([200]), np.array([30]), np.array([0.0]), counts)
    if refused:
        with pytest.raises(AddRefused, match="x: 3 of its 100 observed SEs are exact exceptions"):
            _refuse_gates(["x"], measured, 0.5)
    else:
        _refuse_gates(["x"], measured, 0.5)
    (entry,) = measured.entries(["x"], np.zeros((1, 2)))
    assert entry["se_exception_fraction"] == 0.15
    assert entry["se_observed_exceptions"] == 30 - imputed_exceptions


@cache
def _block() -> tuple[str, ...]:
    """The LD panel block's ALIDs, its many-pair LD built once."""
    from clump_stores import _block_ld

    return tuple(_block_ld()[0])


def _raised_in_block(analysis_id: str, eaf: float, row: Any) -> float:
    """An SE that rises with `2f(1 - f)`, 1.55 times over in the LD panel block: within the
    release's range (0.5 in the log) of the Analysis's fit. The block's imputed SEs take its
    scale but fall with `2f(1 - f)`, which puts them just beyond it."""
    het = 2.0 * eaf * (1.0 - eaf)
    return round(0.5 * het**2 * (1.55 if row.alid in _block() else 1.0), 6)


def test_an_add_whose_imputed_ses_alone_exceed_the_budget_publishes_them_exactly(
    seed: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """More than the budget of the added Analysis's SEs are exact exceptions, none of them
    observed: the splice publishes and validates, records both counts as the Increment's
    mask gives them, and holds every exception as the Increment's exact SE, bit for bit."""
    from opengwasdb.store_reader.encoding import plan

    left_out = set(_block()[1::4])
    rows = [r for r in increment_rows()["f"] if r.alid not in left_out]
    increment = build_increment(tmp_path / "i", seed, {"f": rows}, se=_raised_in_block)
    # The panel imputes 3 cells beside the 1,063 observed, so the budget is lowered to suit.
    budget = 0.002
    monkeypatch.setattr(plan, "SE_EXCEPTION_BUDGET", budget)
    run = _splice(seed, increment, tmp_path / "out.opengwasdb", [])
    assert run.report["validate"]["ok"] is True

    (entry,) = _manifest(run.destination)["provenance"]["lineage"][-1]["se_fit"]["analyses"]
    assert entry["se_exception_fraction"] > budget
    assert entry["se_observed_exceptions"] == 0
    observed = tmp_path / "i" / "observed" / "observed.opengwasdb"
    assert entry["se_observed_cells"] == len(_exact_se(observed, "f"))
    assert entry["se_cells"] == len(_exact_se(increment, "f"))
    pairs = _added_exceptions(run.destination, increment, n_kept=len(_ids(seed)))
    assert len(pairs["dense"]) == entry["se_exceptions"] and not pairs["ragged"]
    assert all(stored.tobytes() == exact.tobytes() for stored, exact in pairs["dense"])


@pytest.mark.parametrize(("name", "value"), [("imputed", 2), ("imputed", -1), ("r2_pred", 0)])
def test_a_mask_value_the_format_forbids_is_a_fault(name: str, value: int) -> None:
    from opengwasdb.splice.add import _mask_fault

    good = [1, 255] if name == "r2_pred" else [0, 1]
    assert _mask_fault(name, np.array([good], dtype=np.int16)) is None
    assert f"{name} holds {value} at 1 cell" in str(
        _mask_fault(name, np.array([[*good, value]], dtype=np.int16)))


def test_a_plan_refuses_an_increment_whose_mask_holds_neither_0_nor_1(
    seed: Path, imputing: dict[str, Path], tmp_path: Path
) -> None:
    """A 2 would count as observed, and dilute one exception among 49 to within the budget."""
    import shutil

    from opengwasdb.splice.release import plan_splice

    copy = Path(shutil.copytree(imputing["increment"], tmp_path / "i.opengwasdb"))
    mask = zarr.open_group(str(copy / "dense" / "data.zarr"), mode="r+")["imputed"]
    assert set(np.unique(mask[:])) == {0, 1}
    mask[0, 0] = 2
    with pytest.raises(SpliceError, match="imputed holds 2 at 1 cell"):
        plan_splice(seed, add=copy, drop=[])


def test_a_nan_relative_error_fails_its_gate() -> None:
    """A gate passes a value within its budget and nothing else: a NaN worst error fails,
    as a build's `_decide_se` fails one, and the refusal names it."""
    from opengwasdb.encoding.se_counts import SeExceptionCounts
    from opengwasdb.splice.add import AddRefused
    from opengwasdb.splice.se import _Measured, _refuse_gates

    measured = _Measured(np.array([100]), np.array([0]), np.array([float("nan")]),
                         SeExceptionCounts.zeros(1))
    with pytest.raises(AddRefused, match="x: its worst relative SE error is nan"):
        _refuse_gates(["x"], measured, 0.5)


def _edited_record(seed: Path, directory: Path, edit: Any) -> Path:
    """A copy of the seed with its Dense `completion.se_exceptions` record edited."""
    import shutil

    copy = Path(shutil.copytree(seed, directory / seed.name))
    path = copy / "dense" / "manifest.json"
    manifest = json.loads(path.read_text())
    edit(manifest["provenance"]["completion"]["se_exceptions"])
    path.write_text(json.dumps(manifest))
    return copy


@pytest.mark.parametrize("adding", [False, True])
def test_a_malformed_se_exceptions_record_is_refused_before_any_write(
    seed: Path, increment: Path, tmp_path: Path, adding: bool
) -> None:
    """An `analyses` that is not a list of entries cannot be filtered or joined, and its
    `over_budget` cannot be taken again: refused by name, for a drop as for an add."""
    from opengwasdb.splice.release import plan_splice

    def malformed(record: dict[str, Any]) -> None:
        record["analyses"] = {entry["analysis_id"]: entry for entry in record["analyses"]}

    source = _edited_record(seed, tmp_path, malformed)
    with pytest.raises(SpliceError, match="completion.se_exceptions is malformed"):
        plan_splice(source, add=increment if adding else None, drop=["a"])


def test_a_drop_takes_over_budget_again_over_the_kept(seed: Path, tmp_path: Path) -> None:
    """`over_budget` lists ids, not records: a drop of an Analysis over the budget leaves
    it out, as the entries' filter does, and a kept one over it stays listed."""
    def over(record: dict[str, Any]) -> None:
        for entry in record["analyses"]:
            if entry["analysis_id"] in ("a", "c"):
                entry["n_exceptions"] = entry["n_se"]
        record["over_budget"] = ["a", "c"]

    source = _edited_record(seed, tmp_path, over)
    destination = tmp_path / "dropped.opengwasdb"
    with answer_proof_stood_down():
        splice_release(source, destination, drop=["a"], ld_stores=EUR,
                       indexed_subsets={SUBSET: SubsetInput(subset_list(seed.parent), "skip")})
    record = json.loads((destination / "dense" / "manifest.json").read_text())[
        "provenance"]["completion"]["se_exceptions"]
    assert [e["analysis_id"] for e in record["analyses"]] == ["b", "c", "d", "e"]
    assert record["over_budget"] == ["c"] and record["budget"] == SE_EXCEPTION_BUDGET


def test_an_added_analysis_its_owner_cannot_fit_is_refused_by_name() -> None:
    """Cells the owner's fit cannot solve, two at one frequency (no spread) for `y` and a
    single cell for `z`, are refused by name; `x`, fitted, is not named."""
    from opengwasdb.encoding.se import fit_each_analysis
    from opengwasdb.splice.add import AddRefused
    from opengwasdb.splice.se import _refuse_unfittable

    se = np.array([0.05, 0.07, 0.04, 0.06, 0.09])
    eaf = np.array([0.1, 0.3, 0.2, 0.2, 0.4], np.float32)
    analyses = np.array([0, 0, 1, 1, 2])
    fits = fit_each_analysis([(se, eaf, analyses, None)], 3)
    assert fits.fitted.tolist() == [True, False, False]
    with pytest.raises(AddRefused) as refused:
        _refuse_unfittable(["x", "y", "z"], fits)
    message = str(refused.value)
    assert "y: its SEs cannot be fitted" in message and "z: its SEs cannot be fitted" in message
    assert "x:" not in message


def _exact_se(release: Path, analysis_id: str) -> dict[str, float]:
    """One Analysis's exact SEs by ALID, from the release's `se_exact` arrays: Dense
    through `dense_to_shared`, Overflow through its segment; NaN-free."""
    from opengwasdb.store.open import open_store
    from opengwasdb.store_reader.hybrid import dense_to_shared_path

    col = _ids(release).index(analysis_id)
    with closing(open_store(release).variant_axis(aliases=False)) as axis:
        alids = np.asarray([r.alid for r in axis.records()], dtype=object)
    dense = np.asarray(release_arrays(release / "dense")["se_exact"][:, col])
    dense_alids = alids[np.load(dense_to_shared_path(release))]
    out = {str(a): float(v) for a, v in zip(dense_alids, dense, strict=True) if np.isfinite(v)}
    ragged = release_arrays(release)["ragged"]
    lo, hi = (int(x) for x in np.asarray(ragged["offsets"][col : col + 2]))
    variants = np.asarray(ragged["variant_index"][lo:hi], np.int64)
    out.update({str(alids[v]): float(s)
                for v, s in zip(variants, np.asarray(ragged["se_exact"][lo:hi]), strict=True)})
    return out


def _source_se(analysis_id: str) -> dict[str, np.float32]:
    """Each source row's SE as the VCF reports it (`splice_releases.cell`), as `float32`."""
    from splice_increments import _cell

    out = {}
    for i, row in enumerate(increment_rows()[analysis_id]):
        values = _cell(analysis_id, i, row, _outlying_se)
        out[row.alid] = np.float32(float(values.split(":")[1]))
    return out


@pytest.mark.parametrize("analysis_id", ADDED)
def test_the_increment_of_a_residual_release_carries_each_se_exactly(
    increment: Path, analysis_id: str
) -> None:
    """Every observed SE is the source's own `float32`, bit for bit, in both components,
    where the Increment's `se` plane holds its `float16`; every imputed one is a `float32`
    whose `float16` the plane holds (#355, ADR 0112 §3)."""
    exact, source = _exact_se(increment, analysis_id), _source_se(analysis_id)
    stored = analysis_answer(increment, analysis_id)
    assert set(source) <= set(exact) and len(source) > 400
    for alid, value in source.items():
        assert np.float32(exact[alid]).tobytes() == value.tobytes(), alid
    for alid, value in exact.items():
        assert np.float16(value).astype(np.float32) == np.float32(stored[alid]["se"]), alid
    rounded = sum(np.float16(v).astype(np.float32) == np.float32(v) for v in exact.values())
    assert rounded < len(exact) / 10


def test_an_increment_carrying_exact_se_validates(increment: Path) -> None:
    """`se_exact` is a format member `validate` knows (its role is the Dense plane's and
    an association sequence's), so an Increment that carries it validates in full."""
    import sys

    from opengwasdb.store.convert import validation_verdict

    assert "se_exact" in release_arrays(increment / "dense")
    assert "se_exact" in release_arrays(increment)["ragged"]
    verdict = validation_verdict(increment, ld_stores=EUR, n_workers=1, stream=sys.stderr)
    assert verdict["ok"], verdict["errors"]


def _outlying_se(analysis_id: str, eaf: float, row: Any) -> float:
    """`varied_se`, five times over on about one row in seventy: residuals beyond the
    release's range, which the splice holds as exact exceptions, within the 2% gate."""
    se = varied_se(analysis_id, eaf, row)
    return round(se * 5, 6) if (row.pos // 3) % 70 == 0 else se


#: The fewest exceptions the #355 rule judges, lowered so the Trial's tables are judged.
JUDGED = 5


def _added_exceptions(spliced: Path, increment: Path, n_kept: int = len(KEPT)
                      ) -> dict[str, list[tuple[np.float32, np.float32]]]:
    """Per component, every SE exception the splice stored for an added cell, never a
    kept one's, beside the Increment's exact SE there (`se_exact`): Dense by grid key,
    Overflow by ordinal."""
    out: dict[str, list[tuple[np.float32, np.float32]]] = {"dense": [], "ragged": []}
    dense = release_arrays(spliced / "dense")
    n = int(dense["z"].shape[1])
    exact = np.asarray(release_arrays(increment / "dense")["se_exact"][:])
    for key, value in zip(np.asarray(dense["se_exception_index"][:]),
                          np.asarray(dense["se_exception_value"][:]), strict=True):
        row, col = divmod(int(key), n)
        if col >= n_kept:
            out["dense"].append((np.float32(value), np.float32(exact[row, col - n_kept])))
    ragged = release_arrays(spliced)["ragged"]
    first = int(np.asarray(ragged["offsets"][:])[n_kept])
    held = np.asarray(release_arrays(increment)["ragged"]["se_exact"][:])
    for key, value in zip(np.asarray(ragged["se_exception_index"][:]),
                          np.asarray(ragged["se_exception_value"][:]), strict=True):
        if int(key) >= first:
            out["ragged"].append((np.float32(value), np.float32(held[int(key) - first])))
    return out


def test_an_added_exception_is_the_increments_exact_se_bit_for_bit(
    spliced: dict[str, Any], increment: Path
) -> None:
    """Every exception the splice stored for an added cell holds the Increment's exact SE,
    bit for bit, never its `float16` rounding (#355), in the Dense Component and in the
    Overflow, each of which the fixture reaches with enough added exceptions alone for the
    rule to judge; none is `float16`-exact."""
    for component, pairs in _added_exceptions(spliced["path"], increment).items():
        assert len(pairs) >= JUDGED, component
        assert all(stored.tobytes() == exact.tobytes() for stored, exact in pairs), component
        assert not any(np.float16(stored).astype(np.float32) == stored for stored, _ in pairs)


def test_a_residual_splice_whose_added_exceptions_are_exact_validates(
    spliced: dict[str, Any], increment: Path
) -> None:
    """The splice validated in full with the #355 rule judging its tables (the fixture
    lowers its minimum to `JUDGED`): no table of exceptions reads as rounded to float16."""
    from opengwasdb.store.open import open_store
    from opengwasdb.validation.rules.side_tables import rounded_se_exceptions

    assert spliced["report"]["validate"]["ok"] is True
    encoding = open_store(spliced["path"]).manifest.encoding
    added = _added_exceptions(spliced["path"], increment)
    for component, group in (("dense", release_arrays(spliced["path"] / "dense")),
                             ("ragged", release_arrays(spliced["path"])["ragged"])):
        found = rounded_se_exceptions(group, encoding)
        assert len(added[component]) >= JUDGED, component  # judged on added cells alone
        assert found is not None and found.n_exact == 0, component


@pytest.mark.parametrize("component", ["dense/data.zarr", "data.zarr/ragged"])
def test_an_increment_without_exact_se_is_refused_for_a_residual_release(
    seed: Path, increment: Path, tmp_path: Path, component: str
) -> None:
    """An Increment missing `se_exact` in either component, as one built before #355's
    fix reached the add path, would store that component's added exceptions rounded:
    refused by name, before anything is written."""
    import shutil

    from opengwasdb.splice.release import plan_splice

    copy = Path(shutil.copytree(increment, tmp_path / increment.name))
    shutil.rmtree(copy / component / "se_exact")
    with pytest.raises(SpliceError, match="se_exact: SOURCE's se is int8_residual"):
        plan_splice(seed, add=copy, drop=["a"])


def _failed(release: Path) -> frozenset[str]:
    """The rules `validate` fails `release` on, by name."""
    from opengwasdb.validation import validate_store

    return validate_store(release, ld_stores=EUR, n_workers=1).failed()


def _with_exact(release: Path, directory: Path, edit: Any) -> Path:
    """A copy of `release` with `edit(dense_group, ragged_group)` applied to its arrays."""
    import shutil

    copy = Path(shutil.copytree(release, directory / release.name))
    edit(zarr.open_group(str(copy / "dense" / "data.zarr"), mode="r+"),
         zarr.open_group(str(copy / "data.zarr" / "ragged"), mode="r+"))
    return copy


def test_exact_se_is_refused_outside_an_increment(seed: Path, tmp_path: Path) -> None:
    """`se_exact` beside a release that records no `increment_of`: only an Increment
    carries one (spec §2c), so `validate` refuses it."""
    from opengwasdb.store.arrays import SE_EXACT, create_array
    from opengwasdb.store_reader.layout import ArrayRole

    def planted(dense: Any, _ragged: Any) -> None:
        create_array(dense, SE_EXACT, ArrayRole.DENSE_STATISTIC_PLANE,
                     data=np.full(dense["z"].shape, np.nan, np.float32), dtype="float32")

    # The seed's `se` is int8_residual, beside which exact SEs mean nothing: the plane
    # check says so, and the cell-for-cell rules do not run on its codes.
    assert _failed(_with_exact(seed, tmp_path, planted)) == {
        "se_exact.increment_only", "se_exact.se_plane"}


def test_exact_se_beside_a_residual_plane_is_refused_whatever_else_fails(
    seed: Path, tmp_path: Path
) -> None:
    """The plane verdict reads only the declared plan, so a defect the value rules stand
    behind (here an `eaf_baseline` one row short) does not stop it (#522 fix round 9, 6)."""
    from opengwasdb.store.arrays import SE_EXACT, create_array
    from opengwasdb.store_reader.layout import ArrayRole

    def planted(dense: Any, _ragged: Any) -> None:
        create_array(dense, SE_EXACT, ArrayRole.DENSE_STATISTIC_PLANE,
                     data=np.full(dense["z"].shape, np.nan, np.float32), dtype="float32")
        baseline = np.asarray(dense["eaf_baseline"][:])
        del dense["eaf_baseline"]
        create_array(dense, "eaf_baseline", ArrayRole.PER_VARIANT, data=baseline[:-1])

    failed = _failed(_with_exact(seed, tmp_path, planted))
    assert "grid.eaf_side_lengths" in failed, failed
    assert {"se_exact.increment_only", "se_exact.se_plane"} <= failed, failed


@pytest.mark.parametrize(("component", "change", "rule"), [
    ("dense", "value", "se_exact.rounds_to_se"),
    ("ragged", "value", "se_exact.rounds_to_se"),
    ("dense", "missing", "se_exact.missingness"),
    ("ragged", "missing", "se_exact.missingness"),
    ("dense", "infinite", "se_exact.finite"),
    ("ragged", "infinite", "se_exact.finite"),
])
def test_exact_se_that_the_se_plane_does_not_round_from_is_refused(
    increment: Path, tmp_path: Path, component: str, change: str, rule: str
) -> None:
    """`se` is `float16(se_exact)` bit for bit, at exactly the cells both hold an SE, and
    an exact SE is finite: one exact SE moved past its `float16`, emptied where `se` holds
    one, or made infinite, is refused by its rule alone (#522 fix round 8, 4)."""
    replaced = {"value": lambda v: v * np.float32(1.01), "missing": lambda _v: np.nan,
                "infinite": lambda _v: np.inf}[change]

    def moved(dense: Any, ragged: Any) -> None:
        group = dense if component == "dense" else ragged
        values = np.asarray(group["se_exact"][:])
        flat = values.reshape(-1)
        at = int(np.flatnonzero(np.isfinite(flat))[0])
        flat[at] = replaced(flat[at])
        group["se_exact"][...] = values

    assert _failed(_with_exact(increment, tmp_path, moved)) == {rule}


@pytest.mark.parametrize("component", ["dense", "ragged"])
def test_exact_se_held_as_float16_is_refused(
    increment: Path, tmp_path: Path, component: str
) -> None:
    """A `float16` copy of `se` is `se_exact`'s every cell rounded already, which would
    pass each value rule and hand a splice #355's rounding: its dtype is refused."""
    from opengwasdb.store.arrays import SE_EXACT, create_array
    from opengwasdb.store_reader.layout import ArrayRole

    role = {"dense": ArrayRole.DENSE_STATISTIC_PLANE,
            "ragged": ArrayRole.ASSOCIATION_SEQUENCE}[component]

    def halved(dense: Any, ragged: Any) -> None:
        group = dense if component == "dense" else ragged
        values = np.asarray(group["se"][:])
        del group[SE_EXACT]
        create_array(group, SE_EXACT, role, data=values, dtype="float16")

    assert _failed(_with_exact(increment, tmp_path, halved)) == {"se_exact.dtype"}


@pytest.mark.parametrize("component", ["dense", "ragged"])
def test_exact_se_of_another_shape_is_reported_not_raised(
    increment: Path, tmp_path: Path, component: str
) -> None:
    """One exact SE short of `se`'s cells: read band by band it would raise, or pair a cell
    with another's SE; it is a finding, and the value rules stand behind it."""
    from opengwasdb.store.arrays import SE_EXACT, create_array
    from opengwasdb.store_reader.layout import ArrayRole

    role = {"dense": ArrayRole.DENSE_STATISTIC_PLANE,
            "ragged": ArrayRole.ASSOCIATION_SEQUENCE}[component]

    def short(dense: Any, ragged: Any) -> None:
        group = dense if component == "dense" else ragged
        values = np.asarray(group[SE_EXACT][:])
        del group[SE_EXACT]
        create_array(group, SE_EXACT, role, data=values[:-1], dtype="float32")

    assert _failed(_with_exact(increment, tmp_path, short)) == {"se_exact.shape"}


def test_dense_completion_refuses_exact_se_missing_where_se_is_held(
    seed: Path, increment: Path, tmp_path: Path
) -> None:
    """The completion seeds observed cells from the source's `se_exact`: one emptied
    where `se` holds an SE would replace a held SE with nothing, so it is refused, as
    the Overflow's is."""
    from splice_increments import source_panel

    from opengwasdb.completion.ld_panel import PanelSource
    from opengwasdb.completion.options import CompletionOptions
    from opengwasdb.layouts.hybrid.complete import complete_hybrid_store

    observed = increment.parent / "observed" / "observed.opengwasdb"

    def emptied(dense: Any, _ragged: Any) -> None:
        values = np.asarray(dense["se_exact"][:])
        row, col = (int(x) for x in np.argwhere(np.isfinite(values))[0])
        values[row, col] = np.nan
        dense["se_exact"][...] = values

    source = _with_exact(observed, tmp_path, emptied)
    with pytest.raises(Exception, match="se_exact does not hold an SE exactly where se does"):
        complete_hybrid_store(source, tmp_path / "completed.opengwasdb",
                              PanelSource(source_panel(seed), ancestry="EUR"),
                              CompletionOptions(min_cor=0.0, release_id="increment"))


def _plan(se: Any, eaf: Any) -> Any:
    from opengwasdb.store_reader.encoding.plan import StoreEncoding, ZEncoding

    return StoreEncoding(z=ZEncoding("int16_fixed", 1024), se=se, eaf=eaf)


def test_exact_se_under_a_residual_plan_raises(tmp_path: Path) -> None:
    """`exact_se` keeps an Increment's SEs beside a `float16` plane: asked of a residual
    one, whose exceptions are already exact, it would do nothing, so it raises."""
    from opengwasdb.layouts.ragged.zarr_csr import RaggedCSRWriter
    from opengwasdb.store_reader.encoding.plan import EafEncoding, SeEncoding

    residual = _plan(SeEncoding("int8_residual", 1.0), EafEncoding("int8_residual", 1.0))
    with pytest.raises(ValueError, match="exact_se"):
        RaggedCSRWriter(10).flush_se(tmp_path, residual, exact_se=True)


def test_keep_exact_where_the_plane_may_be_residual_raises() -> None:
    """`keep_exact` keeps the scratch plane when it is narrowed to `float16`; asked of a
    plane that may be residual-coded (`residual` and an EAF), it would do nothing there,
    so it raises."""
    from opengwasdb.encoding.se import optimise_dense_se_joint
    from opengwasdb.store_reader.encoding.plan import EafEncoding, SeEncoding

    plan = _plan(SeEncoding("float16"), EafEncoding("int8_residual", 1.0))
    with pytest.raises(ValueError, match="keep_exact"):
        optimise_dense_se_joint(None, plan, residual=True, keep_exact=True)
