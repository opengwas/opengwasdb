"""Format 0.3.0 names each row's `source_alid` from its own sidecar (#470).

A row's `source_alid` is the ALID its source spelt it by, before a lift. The 0.2 series
holds it in the Variant Table's eighth column alone, so a 0.3.0 Store Reader, which
never reads the table (#469), could not return it. `variant_source_alid_state.npy` gives
each row's state -- none, its own ALID, or another -- and `variant_source_alid_utf8.npy`
and `variant_source_alid_offsets.npy` hold a lifted row's, whole (ADR 0105 §8).

The Ragged Observed-Only `store_reader_digests` release is given `source_alid`s that
plant each case a row can be in (`plant`): a collision row with none, an unlifted row
naming its own ALID, a lifted row naming another, and lifted rows whose `source_alid` is
24, 32, 33 and 130 bytes long. Its 0.3.0 form answers `variants_table()` and resolved
rows with those values, exactly as its 0.2.3 form (`format_0_2_3.as_0_2_3`) does from
its table. A row Reference Completion added from the panel keeps none, and the Variant
Table's `variant_table.source_alid` rule (#449) refuses a lifted release that cannot say
what it lifted.
"""

from __future__ import annotations

import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from format_0_2_3 import as_0_2_3, components
from reader_constants import set_reader_constant
from variant_info_answers import answers

from opengwasdb.query import query_store
from opengwasdb.store_reader import source_alid_sidecar as codec
from opengwasdb.store_reader.alid_sidecar import AlidSidecar
from opengwasdb.store_reader.source_alid_sidecar import (
    SOURCE_ALID_SIDECAR_FILENAMES,
    MalformedSourceAlidSidecar,
    SourceAlidSidecar,
    UnencodableSourceAlidError,
    write_source_alid_sidecar,
)
from opengwasdb.store_reader.variant_axis import parse_variant_line
from opengwasdb.validation import validate_store
from opengwasdb.variants.axis import VariantAxis, write_variant_axis
from opengwasdb.variants.normalise import CanonicalVariant

RULE = "variant_table.source_alid_sidecar"

#: The lengths of the planted lifted `source_alid`s that are not the ordinary kind: the
#: ALID index's key width and the 0.2 slot's edges, and an indel well past 100 bytes.
PLANTED_LENGTHS = (24, 32, 33, 130)


# ── the codec ───────────────────────────────────────────────────────────────

LONG = "1:1000:A:" + "ACGT" * 40
#: Six rows: each ALID, and its `source_alid`.
ALIDS = ["1:10:A:G", "1:20:A:G", "1:30:A:G", "1:40:A:G", "1:50:C:T", "1:60:A:G"]
SOURCES = [None, "1:20:A:G", "", LONG, "X:7:C:T", "1:60:A:G"]


def _own(rows: np.ndarray) -> np.ndarray:
    """`ALIDS` at `rows`, as the ALID sidecar would give them."""
    return np.array([ALIDS[int(r)] for r in rows], dtype=object)


def _written(tmp_path: Path, sources=SOURCES, alids=ALIDS) -> SourceAlidSidecar:
    write_source_alid_sidecar(tmp_path, sources, alids)
    sidecar = SourceAlidSidecar.open(tmp_path)
    assert sidecar is not None
    return sidecar


def test_each_row_has_a_state_and_only_a_lifted_row_has_text(tmp_path: Path):
    _written(tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(SOURCE_ALID_SIDECAR_FILENAMES)
    # a collision none, an unlifted row its own ALID, a lifted row another, held whole
    assert np.load(tmp_path / codec.SOURCE_ALID_STATE_FILENAME).tolist() == [0, 1, 0, 2, 2, 1]
    assert np.load(tmp_path / codec.SOURCE_ALID_STATE_FILENAME).dtype == np.dtype("|u1")
    text = np.load(tmp_path / codec.SOURCE_ALID_UTF8_FILENAME).tobytes()
    assert text == (LONG + "X:7:C:T").encode()
    offsets = np.load(tmp_path / codec.SOURCE_ALID_OFFSETS_FILENAME)
    assert offsets.tolist() == [0, len(LONG), len(LONG) + 7]


def test_the_codec_round_trips_every_value_whole(tmp_path: Path):
    sidecar = _written(tmp_path)
    expected = [None, "1:20:A:G", None, LONG, "X:7:C:T", "1:60:A:G"]
    assert sidecar.values(np.arange(6), _own).tolist() == expected
    assert sidecar.values([3, 0, 5, 3], _own).tolist() == [LONG, None, "1:60:A:G", LONG]
    assert sidecar.sourced(0, 6) == 4 and sidecar.sourced(2, 4) == 1
    assert list(sidecar.problems(6)) == []
    assert sidecar.differing(0, expected, ALIDS) == []
    # an unlifted row read as lifted, and a lifted row's text another
    assert sidecar.differing(1, ["X:1:A:G", None, LONG + "A"], ALIDS[1:4]) == [1, 3]


def test_the_scan_finds_the_first_row_of_each_value_however_long(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # several windows, a value in a later one
    set_reader_constant(monkeypatch, codec, "WINDOW_ROWS", 2)
    long = "2:9:" + "T" * 120 + ":G"
    alids = [f"1:{i}:A:G" for i in range(1, 10)]
    sources = ["0:1:A:G", None, "0:2:A:G", long, "1:5:A:G", "0:2:A:G", None, "0:4:A:GG", long]
    sidecar = _written(tmp_path, sources, alids)

    def search(asked):
        return np.array([alids.index(a) if a in alids else -1 for a in asked])

    # The scan really runs a window at a time: a patch the reader does not see leaves one.
    windows = []
    scan = type(sidecar)._matches

    def counting(self, start, stop, wanted):
        windows.append((start, stop))
        return scan(self, start, stop, wanted)

    monkeypatch.setattr(type(sidecar), "_matches", counting)
    found = sidecar.rows_of(["0:2:A:G", long, "0:4:A:GG", "1:5:A:G", "9:9:A:G", ""], search)
    assert found == {"0:2:A:G": 2, long: 3, "0:4:A:GG": 7, "1:5:A:G": 4}
    assert len(windows) > 1, windows
    # a row whose ALID is asked but whose state is not its own ALID is no match
    assert sidecar.rows_of(["1:1:A:G"], search) == {}


@pytest.mark.parametrize(
    "value", ["1:1:A\tG", "1:1:\ud800:G"], ids=["tab", "lone-surrogate"],
)
def test_the_writer_refuses_a_value_the_table_could_not_hold_as_given(
    tmp_path: Path, value: str
):
    with pytest.raises(UnencodableSourceAlidError, match="row 1"):
        write_source_alid_sidecar(tmp_path, ["1:1:A:G", value], ["1:1:A:G", "1:2:A:G"])
    assert not list(tmp_path.iterdir()), "nothing is written for a refused value"


def test_a_half_written_sidecar_is_refused(tmp_path: Path):
    _written(tmp_path)
    (tmp_path / codec.SOURCE_ALID_STATE_FILENAME).unlink()
    with pytest.raises(FileNotFoundError, match="incomplete"):
        SourceAlidSidecar.open(tmp_path)


@pytest.mark.parametrize("fault", ["start", "state-dtype"])
def test_offsets_that_cannot_slice_the_bytes_are_refused_at_open(tmp_path: Path, fault: str):
    _written(tmp_path)
    name = codec.SOURCE_ALID_OFFSETS_FILENAME
    if fault == "state-dtype":
        name = codec.SOURCE_ALID_STATE_FILENAME
    array = np.load(tmp_path / name)
    if fault == "start":
        array[0] = 1
    else:
        array = array.astype("<i8")
    np.save(tmp_path / name, array)
    with pytest.raises(MalformedSourceAlidSidecar):
        SourceAlidSidecar.open(tmp_path)


def test_a_row_outside_the_sidecar_is_refused_never_read_as_none(tmp_path: Path):
    sidecar = _written(tmp_path)
    with pytest.raises(IndexError, match="row 6 is outside"):
        sidecar.values([0, 6], _own)


@pytest.mark.parametrize("fault", ["state-3", "short"])
def test_each_structural_fault_is_a_problem_and_a_read_refuses_it(tmp_path: Path, fault: str):
    _written(tmp_path)
    state_path = tmp_path / codec.SOURCE_ALID_STATE_FILENAME
    offsets_path = tmp_path / codec.SOURCE_ALID_OFFSETS_FILENAME
    state, offsets = np.load(state_path), np.load(offsets_path)
    rows = 6
    if fault == "state-3":
        state[1] = 3
        expected = f"{codec.SOURCE_ALID_STATE_FILENAME} holds state 3 at row 1"
    else:
        rows = 7
        expected = "holds 6 rows but variants.tsv.gz has 7"
    np.save(state_path, state)
    np.save(offsets_path, offsets)
    sidecar = SourceAlidSidecar.open(tmp_path)
    assert sidecar is not None
    [problem] = sidecar.problems(rows)
    assert expected in problem, problem
    if fault in {"state-3", "text-for-no-row"}:
        with pytest.raises(MalformedSourceAlidSidecar):
            sidecar.values([0], _own)


# ── the planted fixtures ────────────────────────────────────────────────────


def _spelt(chromosome: str, position: int, length: int) -> str:
    """A lifted-looking `source_alid` of exactly `length` bytes, 1,000 bases before."""
    head = f"{chromosome}:{position - 1000}:A:"
    assert len(head) < length, (head, length)
    return head + "G" * (length - len(head))


def planted_sources(records: Sequence[Any]) -> dict[str, str | None]:
    """Each row's planted `source_alid`, by ALID. Where some rows have one, a row with
    none keeps none (a panel row of a completed release); a release whose build recorded
    none (the Dense digest fixtures, built from records) is planted on every row. Of the
    planted rows, in row order: the first is a collision (none), the second unlifted (its
    own ALID), then one of each `PLANTED_LENGTHS`; every later one is lifted from 1,000
    bases before."""
    sourced = [r for r in records if r.source_alid] or list(records)
    assert len(sourced) >= 2 + len(PLANTED_LENGTHS), "too few observed rows to plant"
    out: dict[str, str | None] = {r.alid: None for r in records}
    for k, r in enumerate(sourced):
        if k == 0:
            continue
        if k == 1:
            out[r.alid] = r.alid
        elif k - 2 < len(PLANTED_LENGTHS):
            out[r.alid] = _spelt(r.chromosome, r.position, PLANTED_LENGTHS[k - 2])
        else:
            out[r.alid] = f"{r.chromosome}:{r.position - 1000}:{r.effect_allele}:{r.other_allele}"
    return out


def _rewrite_axis(store: Path, sources: dict[str, str | None]) -> None:
    axis = VariantAxis(store)
    try:
        records = axis.all()
    finally:
        axis.close()
    write_variant_axis(
        store,
        [
            CanonicalVariant(r.chromosome, r.position, r.effect_allele, r.other_allele)
            for r in records
        ],
        {r.alid: r.rsid for r in records if r.rsid},
        [sources[r.alid] for r in records],
    )


def plant(release: Path) -> dict[str, str | None]:
    """Plant `planted_sources` in every component of `release` that carries its own
    Variant Axis. A 0.3.0 Hybrid's Dense Component carries none: its rows are the shared
    ones (#472). Returns them."""
    axis = VariantAxis(release)
    try:
        sources = planted_sources(axis.all())
    finally:
        axis.close()
    for directory in components(release):
        if (directory / "variants.tsv.gz").exists():
            _rewrite_axis(directory, sources)
    return sources


class _Planted:
    """Each fixture, planted, as ``(0.3.0, its 0.2.3 form, the planted values)``, made
    on first ask and kept."""

    def __init__(self, sources: dict[str, Path], root: Path) -> None:
        self._sources = sources
        self._root = root
        self._made: dict[str, tuple[Path, Path, dict[str, str | None]]] = {}

    def __getitem__(self, name: str) -> tuple[Path, Path, dict[str, str | None]]:
        if name not in self._made:
            shutil.rmtree(self._root / name, ignore_errors=True)  # a failed attempt's
            current = Path(shutil.copytree(self._sources[name], self._root / name / "0.3.0"))
            values = plant(current)
            legacy = as_0_2_3(Path(shutil.copytree(current, self._root / name / "0.2.3")))
            self._made[name] = (current, legacy, values)
        return self._made[name]


@pytest.fixture(scope="module")
def planted(residual_ragged_scenario: Any, tmp_path_factory: pytest.TempPathFactory) -> _Planted:
    """The Ragged Observed-Only digest release (`store_reader_digests` builds it as
    this session fixture's source), planted."""
    return _Planted(
        {"ragged_observed": residual_ragged_scenario.source},
        tmp_path_factory.mktemp("planted-source-alid"),
    )


@pytest.mark.parametrize("name", ["ragged_observed"])
def test_0_3_0_returns_each_rows_source_alid_through_the_table_and_resolved_rows(
    planted, name: str
):
    current, legacy, values = planted[name]
    lengths = {len(v) for v in values.values() if v}
    assert set(PLANTED_LENGTHS) <= lengths, "the fixture plants every length"
    with query_store(current) as q:
        table = q.variants_table()
    got = {row["alid"]: row["source_alid"] for row in table.values()}
    assert got == values
    assert None in got.values(), "a collision row: none"
    assert any(a == s for a, s in got.items()), "an unlifted row: its own ALID"
    rows = _resolved_rows(current)
    long = next(v for v in values.values() if v and len(v) == 130)
    assert {".", long} <= {row["source_alid"] for row in rows}, "rows reach the planted ones"
    assert [row["source_alid"] for row in rows] == [values[row["alid"]] or "." for row in rows]
    assert answers(current) == answers(legacy), "0.3.0 answers as its 0.2.3 form does"


def _resolved_rows(release: Path) -> list[dict[str, Any]]:
    """The resolved rows, with variant info, of a lookup of every variant."""
    with query_store(release) as q:
        table = q.variants_table()
        ids = [row["analysis_id"] for _, row in sorted(q.analyses_table().items())]
        result = q.lookup([table[key]["alid"] for key in sorted(table)], ids)
        return list(q.resolve(result, include_variant_info=True))


def test_a_completed_ragged_release_keeps_the_sidecar_observed_rows_sourced_panel_rows_empty(
    residual_ragged_scenario: Any,
):
    """The Ragged digest pair is a source and its completion, built on GRCh38, so each
    observed row's `source_alid` is its own ALID; completion adds panel rows, which no
    source observed."""
    completed = residual_ragged_scenario.completed
    observed = residual_ragged_scenario.source
    assert all((completed / f).exists() for f in SOURCE_ALID_SIDECAR_FILENAMES)
    with query_store(observed) as q:
        before = {row["alid"] for row in q.variants_table().values()}
    with query_store(completed) as q:
        after = {row["alid"]: row["source_alid"] for row in q.variants_table().values()}
    added = set(after) - before
    assert added and before <= set(after), "completion added panel rows"
    assert all(after[a] == a for a in before), "an observed row lost its source_alid"
    assert all(after[a] is None for a in added), "a panel row was given a source_alid"
    sidecar = SourceAlidSidecar.open(completed)
    assert sidecar is not None
    assert sidecar.sourced(0, sidecar.n_rows) == len(before)


# ── the validator ───────────────────────────────────────────────────────────


def _resave(release: Path, edit) -> None:
    """Rewrite `release`'s sidecar from its values and ALIDs as `edit` changes them."""
    sidecar = SourceAlidSidecar.open(release)
    alid_sidecar = AlidSidecar.open(release)
    assert sidecar is not None and alid_sidecar is not None
    rows = np.arange(sidecar.n_rows)
    values = sidecar.values(rows, alid_sidecar.alids).tolist()
    alids = alid_sidecar.alids(rows, expect_space=alid_sidecar.index_space).tolist()
    write_source_alid_sidecar(release, *edit(values, alids))


#: Each way a sidecar can differ from the table, and the row and words the rule reports.
FAULTS = {
    "collision-made-lifted": (lambda v, a: (["1:1:A:G", *v[1:]], a), "names 1 row(s) otherwise"),
}


@pytest.mark.parametrize("fault", [*FAULTS])
def test_the_validator_fails_a_sidecar_that_is_not_the_table(
    planted, tmp_path: Path, fault: str
):
    release = Path(shutil.copytree(planted["ragged_observed"][0], tmp_path / "r"))
    assert validate_store(release).ok, "a valid release to begin with"
    state = np.load(release / codec.SOURCE_ALID_STATE_FILENAME)
    assert {0, 1, 2} <= set(state.tolist()), "every state is planted"
    edit, words = FAULTS[fault]
    _resave(release, edit)

    result = validate_store(release)

    assert result.failed() == {RULE}, result.errors
    [error] = result.errors
    assert words in error, error


# ── the rewrite ─────────────────────────────────────────────────────────────


# ── the source-fidelity fallback, end to end ────────────────────────────────


# ── the Variant Table's source_alid column ──────────────────────────────────


def _variant(chrom: str, pos: int, a1: str, a2: str) -> CanonicalVariant:
    return CanonicalVariant(chromosome=chrom, position=pos, effect_allele=a1, other_allele=a2)


def test_source_alids_length_mismatch_raises(tmp_path: Path):
    with pytest.raises(ValueError, match="source_alids"):
        write_variant_axis(
            tmp_path, [_variant("1", 1_000, "A", "G")], {}, ["1:900:A:G", "1:extra:A:G"]
        )


def test_legacy_seven_field_row_parses_with_none_source_alid():
    # Stores built before the source_alid column have 7 tab-separated fields.
    record = parse_variant_line("1\t1000\t0\tA\tG\t1:1000:A:G\t.\n")
    assert record.alid == "1:1000:A:G"
    assert record.source_alid is None


@pytest.fixture
def lifted_ragged(tmp_path: Path) -> Path:
    import test_ragged_build_besd as tb
    from liftover_fixtures import write_two_strand_chain

    from opengwasdb.layouts.ragged.build_besd import build_ragged_from_besd

    out = tmp_path / "ragged.opengwasdb"
    build_ragged_from_besd(
        tb._write_strand_fixture(tmp_path), out, store_id="test", release_id="v1",
        source_build="hg19", chain_file=write_two_strand_chain(tmp_path / "x.chain"),
        association_coverage="cis_and_signals",
    )
    return out


def test_the_rule_refuses_a_lift_block_that_does_not_say_how_many_it_lifted(
    lifted_ragged: Path,
) -> None:
    import json

    from region_tables import edit_manifest

    provenance = json.loads((lifted_ragged / "manifest.json").read_text())["provenance"]
    lift = {k: v for k, v in provenance["lift"].items() if k != "n_lifted"}
    edit_manifest(lifted_ragged, lambda m: {**m, "provenance": {**m["provenance"], "lift": lift}})
    result = validate_store(lifted_ragged)
    assert result.failed() == {"variant_table.source_alid"}
    assert "n_lifted" in result.of("variant_table.source_alid")[0].message
