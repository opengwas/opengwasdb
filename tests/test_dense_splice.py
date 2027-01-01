"""Splicing a Dense Store Release (ADR 0125): added, dropped and replaced Analyses, on
SOURCE's own axis; what it is held to; and that it is what a fixed-axis rebuild would be."""

from __future__ import annotations

import json
import shutil
import sqlite3
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import zarr

from opengwasdb.encoding import banding
from opengwasdb.encoding.r2_pred import R2_NONE
from opengwasdb.splice.proof import prove_splice
from opengwasdb.splice.release import SpliceProofError, plan_splice
from opengwasdb.store.fingerprint import release_fingerprint
from opengwasdb.store.open import open_store
from opengwasdb.store_reader.analyses import read_analyses
from opengwasdb.store_reader.encoding.plan import EAF_ABSENT, EAF_EXCEPTION
from opengwasdb.store_reader.guard import ReleaseIdentity
from opengwasdb.validation import validate_store
from opengwasdb.validation.rule import Severity
from opengwasdb.variants.reference import CPRA_MARKER
from tests.cpra_stores import axis_cpras, set_analyses_cells, source_cpras, zarr_values
from tests.dense_increments import (
    ADDED_BY_PANEL,
    INCREMENT_IDS,
    OFF_AXIS,
    SOURCE_IDS,
    World,
    _own_chain,
    built_world,
    cells,
    cli,
    copied,
    increment_rows,
    manifest_of,
    provenance,
    refused,
    set_provenance,
    source_rows,
)
from tests.read_counts import Reads, counted_reads, rechunked
from tests.splice_releases import answer_proof_stood_down, residual_se

pytestmark = pytest.mark.filterwarnings("ignore::ogquery.format.MixedCpraNormalForms")

DROPPED = "base-1"
PLANES = ("z", "se", "eaf", "r2_pred")


def _record(world: World) -> list[str]:
    """SOURCE's build's Admission Record, which a drop needs: a Dense release holds only its
    totals."""
    return ["--admission-record", str(world.root / "source.observed.admission")]


def _args(world: World, out: Path, *extra: str) -> list[str]:
    return ["splice-release", str(world.source), str(out), *world.references,
            "--n-workers", "2", *extra]


def _splice(world: World, out: Path, *extra: str) -> dict[str, Any]:
    printed = cli(*_args(world, out, *extra))
    return dict(json.loads(printed[printed.index("{"):]))


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> World:
    return built_world(tmp_path_factory.mktemp("dense-splice"))


@pytest.fixture
def world(built: World, tmp_path: Path) -> World:
    return copied(built, tmp_path / "world")


@pytest.fixture(scope="module")
def added(built: World) -> tuple[Path, dict[str, Any]]:
    out = built.root / "added"
    return out, _splice(built, out, "--add", str(built.increment))


@pytest.fixture(scope="module")
def dropped(built: World) -> tuple[Path, dict[str, Any]]:
    out = built.root / "dropped"
    return out, _splice(built, out, "--drop", DROPPED, *_record(built))


def _planes(store: Path) -> dict[str, np.ndarray]:
    group = open_store(store).arrays(mode="r")
    return {name: np.asarray(group[name][:]) for name in (*PLANES, "eaf_baseline")}


def _ids(store: Path) -> list[str]:
    return [row["analysis_id"] for row in read_analyses(store / "analyses.tsv").rows]


def _axis_files(store: Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in sorted(store.glob("variant*"))}


def _coded(codes: np.ndarray) -> np.ndarray:
    """The `eaf` codes that are residuals: they mean a value only beside a baseline."""
    coded: np.ndarray = (codes != EAF_ABSENT) & (codes != EAF_EXCEPTION)
    return coded


def _assert_axis_is_the_source_s(world: World, out: Path) -> None:
    held = _axis_files(world.source)
    assert len(held) > 10 and _axis_files(out) == held
    theirs, mine = zarr_values(world.source), zarr_values(out)
    for name in ("on_panel", "eaf_reference"):
        assert mine[name] == theirs[name], name


# ── add, drop and replace ───────────────────────────────────────────────────────────


def test_an_add_appends_the_increment_s_analyses_on_the_source_s_axis(
    built: World, added: tuple[Path, dict[str, Any]],
) -> None:
    out, report = added
    assert report["validate"]["ok"] and report["n_analyses_after"] == 5
    assert _ids(out) == [*SOURCE_IDS, *INCREMENT_IDS]
    _assert_axis_is_the_source_s(built, out)
    for analysis in SOURCE_IDS:  # to the bit, through the reader
        np.testing.assert_equal(cells(out, analysis), cells(built.source, analysis))
    for analysis in INCREMENT_IDS:
        mine, theirs = cells(out, analysis), cells(built.increment, analysis)
        assert mine.keys() == theirs.keys()
        for cpra, (z, se, eaf) in theirs.items():
            assert mine[cpra][0] == z, cpra
            assert mine[cpra][1:] == pytest.approx((se, eaf), rel=5e-3), cpra


def test_an_add_fills_the_baselines_the_source_has_none_for(
    built: World, added: tuple[Path, dict[str, Any]],
) -> None:
    """Only at the row an added Analysis observed: `added-38`'s frequency, which its cell is
    then a residual from. The row it only imputes stays without one, for an imputed frequency
    is the panel's, and counts towards no median. No other baseline moves (ADR 0125 §4)."""
    out, report = added
    before, after = _planes(built.source)["eaf_baseline"], _planes(out)
    rows = [axis_cpras(out).index(cpra) for cpra in ADDED_BY_PANEL]
    assert np.isnan(before[rows]).all()
    assert after["eaf_baseline"][rows[0]] == pytest.approx(0.25, abs=1e-3)
    assert np.isnan(after["eaf_baseline"][rows[1]])
    assert _coded(after["eaf"][rows[0], 3]), "coded, not an exact exception"
    assert not _coded(after["eaf"][rows[0], :3]).any()
    others = np.delete(np.arange(len(before)), rows)
    assert after["eaf_baseline"][others].tobytes() == before[others].tobytes()
    assert report["eaf_baselines_filled"] == 1


def test_a_frequency_on_an_imputed_cell_fills_no_baseline(world: World) -> None:
    """The Increment's completion writes none there; one that did is not an observation."""
    row = axis_cpras(world.source).index(ADDED_BY_PANEL[1])
    plane = zarr.open_group(str(world.increment / "data.zarr"), mode="a")
    assert plane["r2_pred"][row, 0] != R2_NONE and np.isnan(plane["eaf"][row, 0]), "fixture"
    plane["eaf"][row, 0] = 0.9
    planned = _splice(world, world.root / "no", "--add", str(world.increment), "--plan")
    assert planned["eaf_baselines_filled"] == 1


def test_the_lineage_says_how_many_rows_had_no_place_on_the_axis(
    built: World, added: tuple[Path, dict[str, Any]],
) -> None:
    """For good, in the published release, and before that in `--plan`; the Increment's own
    records of it are not the spliced release's."""
    out, report = added
    held = provenance(built.increment)
    rows = [{"analysis_id": a, "rows_read": len(increment_rows(a)), "off_axis": OFF_AXIS[a]}
            for a in INCREMENT_IDS]
    assert held["increment_rows"]["analyses"] == rows and all(OFF_AXIS.values())
    entry = provenance(out)["lineage"][-1]
    assert entry["increment_rows"] == rows == report["increment_rows"]
    assert entry["increment_build_inputs"] == held["build_inputs"]
    assert entry["added"] == list(INCREMENT_IDS)
    assert not {"increment_rows", "increment_of", "increment_source"} & set(provenance(out))
    planned = _splice(built, built.root / "unwritten", "--add", str(built.increment), "--plan")
    assert planned["increment_rows"] == rows and planned["eaf_baselines_filled"] == 1
    assert not (built.root / "unwritten").exists()


def test_the_completion_record_beside_the_store_is_the_spliced_release_s_no_longer(
    world: World,
) -> None:
    """The registry keeps `records/complete.json` beside a Store and splices into the same
    directory: its total is SOURCE's, never the spliced release's. While no Analysis has come
    or gone it is still SOURCE's to be held to."""
    rule, marked = "completion.recorded_total", _planes(world.source)["r2_pred"] != R2_NONE
    record = world.root / "records" / "complete.json"
    record.parent.mkdir()

    def judged(store: Path, n_imputed: int) -> list[Severity]:
        record.write_text(json.dumps({"stdout": json.dumps({"n_imputed": n_imputed})}), "utf-8")
        return [finding.severity for finding in validate_store(store).of(rule)]

    held, out = int(marked.sum()), world.root / "spliced"
    assert judged(world.source, held) == [] and judged(world.source, held + 1) == [Severity.ERROR]
    unchanged = {"added": [], "dropped": []}
    set_provenance(world.source, lineage=[unchanged])
    assert Severity.ERROR in judged(world.source, held + 1)
    set_provenance(world.source, lineage=None)
    record.write_text(json.dumps({"stdout": json.dumps({"n_imputed": held})}), "utf-8")
    report = _splice(world, out, "--drop", DROPPED, *_record(world))
    assert report["validate"]["ok"]
    assert int((_planes(out)["r2_pred"] != R2_NONE).sum()) != held, "fixture: the totals differ"
    assert judged(out, held) == [Severity.SKIP]


def _without_quality(store: Path, *columns: str) -> None:
    """`completion_quality` as a completion before #587 wrote it: without `columns`."""
    with sqlite3.connect(store / "index.sqlite") as db:
        for column in columns:
            db.execute(f"ALTER TABLE completion_quality DROP COLUMN {column}")


def _source_without_quality(world: World, *columns: str) -> None:
    """SOURCE completed before those columns, and the Increment built on it as it then is."""
    _without_quality(world.source, *columns)
    held = provenance(world.increment)["increment_source"]
    set_provenance(world.increment, increment_source={
        **held, "source_fingerprint": release_fingerprint(world.source)})


def _audit_columns_first(store: Path) -> None:
    """The same table with its columns turned round, so only their names place a value."""
    with sqlite3.connect(store / "index.sqlite") as db:
        [(sql,)] = db.execute("SELECT sql FROM sqlite_master WHERE name='completion_quality'")
        body, key = sql[sql.index("(") + 1:].split("PRIMARY KEY")
        columns = [part.strip() for part in body.split(",") if part.strip()][::-1]
        names = ", ".join(column.split()[0] for column in columns)
        db.execute("ALTER TABLE completion_quality RENAME TO held")
        db.execute(f"CREATE TABLE completion_quality ({', '.join(columns)}, PRIMARY KEY{key}")
        db.execute(f"INSERT INTO completion_quality SELECT {names} FROM held")
        db.execute("DROP TABLE held")


def _quality(store: Path) -> list[dict[str, Any]]:
    with sqlite3.connect(store / "index.sqlite") as db:
        db.row_factory = sqlite3.Row
        return [dict(row) for row in db.execute(
            "SELECT * FROM completion_quality ORDER BY analysis_index, block_id")]


def test_a_source_completed_before_the_audit_columns_takes_an_increment_that_has_them(
    world: World, caplog: pytest.LogCaptureFixture,
) -> None:
    """OGS-00009's splice (opengwasdb-stores#647): the spliced table keeps SOURCE's columns,
    each added row is the Increment's less its two audit columns, and the release validates."""
    audit = ("n_observed", "r2_pred_scoring")
    increment = _quality(world.increment)
    assert increment and all(row["r2_pred_scoring"] == "exact" for row in increment
                             if row["n_imputed"]), "fixture: scored rows"
    _source_without_quality(world, *audit)
    _audit_columns_first(world.increment)
    out = world.root / "spliced"
    assert _splice(world, out, "--add", str(world.increment))["validate"]["ok"]
    assert "n_observed and r2_pred_scoring" in caplog.text
    n = len(SOURCE_IDS)
    assert _quality(out) == _quality(world.source) + [
        {k: v + n if k == "analysis_index" else v for k, v in row.items() if k not in audit}
        for row in increment]


def _rebuilt_quality(store: Path, old: str, new: str) -> None:
    """`completion_quality` created again with ``old`` in its definition read as ``new``."""
    with sqlite3.connect(store / "index.sqlite") as db:
        [(sql,)] = db.execute("SELECT sql FROM sqlite_master WHERE name='completion_quality'")
        assert old in sql
        db.execute("DROP TABLE completion_quality")
        db.execute(sql.replace(old, new))


@pytest.mark.parametrize(("side", "break_it", "said"), [
    ("source", lambda s: _without_quality(s, "n_observed"), "without the other"),
    ("increment", lambda s: _without_quality(s, "n_observed"), "without the other"),
    ("both", lambda s: _without_quality(s, "n_observed"), "without the other"),
    ("increment", lambda s: _without_quality(s, "n_observed", "r2_pred_scoring"), "lacks"),
    ("increment", lambda s: _rebuilt_quality(s, "REAL,", "REAL NOT NULL,"), "pearson_r"),
    ("increment", lambda s: _rebuilt_quality(
        s, "REAL,", "REAL, doubled INTEGER GENERATED ALWAYS AS (n_imputed * 2),"), "generated"),
    ("increment", lambda s: _rebuilt_quality(s, "REAL,", "REAL, other TEXT,"), "other"),
    ("source", lambda s: _rebuilt_quality(
        s, "pearson_r      REAL,", "pearson_r REAL CHECK (analysis_index < 3),"), "CHECK"),
    *((side, lambda s: sqlite3.connect(s / "index.sqlite", isolation_level=None).execute(
        "DROP TABLE completion_quality"), "holds no completion_quality")
      for side in ("source", "increment")),
])
def test_a_quality_table_the_splice_could_not_write_is_refused_before_a_plane_is_read(
    world: World, side: str, break_it: Callable[[Path], object], said: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from opengwasdb.splice import release

    for name in ("source", "increment"):
        if side in (name, "both"):
            break_it(getattr(world, name))
    for reads in ("_added", "_fixed_axis", "_shared_axis", "_failed_dropped"):
        monkeypatch.setattr(release, reads, lambda *_, **__: pytest.fail("the plan went on"))
    out = world.root / "spliced"
    message = refused(*_args(world, out, "--add", str(world.increment)))
    assert said in message and "completion_quality" in message
    assert not out.exists()


def test_a_drop_refuses_a_quality_table_it_could_not_write(world: World) -> None:
    _without_quality(world.source, "r2_pred_scoring")
    out = world.root / "spliced"
    assert "without the other" in refused(*_args(world, out, "--drop", SOURCE_IDS[0]))
    assert not out.exists()


def _tier_ses(store: Path) -> dict[str, dict[str, np.ndarray]]:
    """Each tier's SEs by `analysis_id`."""
    ids, tiers = _ids(store), open_store(store).arrays(mode="r")["top_hits"]
    return {key: {ids[i]: np.asarray(tiers[key]["se"][:])[np.asarray(
        tiers[key]["analysis_index"][:]) == i] for i in range(len(ids))} for key in tiers}


def _scaled_tier_se(store: Path, by: float) -> None:
    """Every tier's `se`, ``by`` off its plane's, as `rescale-effects` leaves it in a last bit."""
    tiers = zarr.open_group(str(store / "data.zarr"), mode="a")["top_hits"]
    assert any(len(tiers[key]["se"]) for key in tiers), "fixture: a tier holds a hit"
    for key in tiers:
        held = np.asarray(tiers[key]["se"][:])
        tiers[key]["se"][:] = (held * np.float64(1 + by)).astype(np.float32)


@pytest.mark.parametrize("change", ["add", "drop"])
def test_a_kept_analysis_s_top_hits_answer_as_a_rescaled_source_s_do(
    world: World, change: str,
) -> None:
    """OGS-00009's third stop (opengwasdb-stores#647): `rescale-effects` had rounded each tier's
    `float32` SE apart from its plane's, so a tier rebuilt from the planes was not SOURCE's."""
    _scaled_tier_se(world.source, 2e-7)
    extra = ("--drop", SOURCE_IDS[0], *_record(world))
    if change == "add":
        extra = ("--add", str(world.increment))
        held = provenance(world.increment)["increment_source"]
        set_provenance(world.increment, increment_source={
            **held, "source_fingerprint": release_fingerprint(world.source)})
    out = world.root / "spliced"
    assert _splice(world, out, *extra)["validate"]["ok"]
    theirs, mine = _tier_ses(world.source), _tier_ses(out)
    assert any(len(ses[analysis]) for ses in theirs.values() for analysis in SOURCE_IDS[1:])
    kept = SOURCE_IDS[1:] if change == "drop" else SOURCE_IDS
    for key, ses in theirs.items():
        for analysis in kept:
            assert mine[key][analysis].tobytes() == ses[analysis].tobytes(), (key, analysis)


def test_a_tier_that_is_not_its_plane_s_copy_is_refused_before_the_proof(
    world: World, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from opengwasdb.splice import release

    _scaled_tier_se(world.source, 1e-4)
    monkeypatch.setattr(release, "_proved", lambda *_: pytest.fail("the proof began"))
    out = world.root / "spliced"
    message = refused(*_args(world, out, "--drop", SOURCE_IDS[0], *_record(world)))
    assert "are not SOURCE's" in message and not out.exists()


def test_a_drop_removes_columns_and_never_a_row(
    built: World, dropped: tuple[Path, dict[str, Any]],
) -> None:
    out, report = dropped
    kept = [a for a in SOURCE_IDS if a != DROPPED]
    assert report["validate"]["ok"] and _ids(out) == kept
    _assert_axis_is_the_source_s(built, out)
    assert _planes(out)["eaf_baseline"].tobytes() == _planes(built.source)["eaf_baseline"].tobytes()
    for analysis in kept:
        np.testing.assert_equal(cells(out, analysis), cells(built.source, analysis))
    held = [cells(out, analysis) for analysis in kept]
    stored = np.array([[cpra in of for of in held] for cpra in axis_cpras(out)])
    observed = stored & (_planes(out)["r2_pred"] == R2_NONE)
    assert report["post_steps"]["n_rows_without_observation"] == (
        int((~observed.any(axis=1)).sum())) > 0


def test_a_row_only_a_dropped_analysis_observed_stays(world: World) -> None:
    """Off the panel it then holds nothing, and the splice says how many such rows it left
    (ADR 0125 §1). `added-38`, whose file alone holds the panel's row, is spliced in and out."""
    wide, narrow = world.root / "wide", world.root / "narrow"
    with answer_proof_stood_down():
        _splice(world, wide, "--add", str(world.increment), "--drop", "base-0,base-1,base-2",
                *_record(world))
        assert _ids(wide) == list(INCREMENT_IDS)
        again = World(world.root)
        again.source = wide
        report = _splice(again, narrow, "--drop", "added-38", *_record(world),
                         "--admission-record", str(world.root / "increment.observed.admission"))
    _assert_axis_is_the_source_s(world, narrow)
    n = len(axis_cpras(narrow))
    # `added-19` observes chromosome 3 alone; the panel's five rows are the rest it imputes.
    assert report["post_steps"]["n_rows_without_observation"] == n - 520
    assert report["post_steps"]["n_empty_rows"] == n - 520 - 5


def test_a_replace_puts_the_same_analysis_back_from_its_increment(world: World) -> None:
    rows = [(*row[:4], -row[4], *row[5:]) for row in source_rows(1)]
    world.manifest("replacement", {DROPPED: (rows, "hg38")})
    cli(*world.build_args(world.root / "replacement.tsv", world.root / "replacement.observed",
                          "--increment-of", str(world.source)))
    world.complete(world.root / "replacement.observed", world.root / "replacement")
    out, add = world.root / "replaced", ["--add", str(world.root / "replacement")]
    assert "already holds 'base-1'" in refused(*_args(world, out, *add))
    report = _splice(world, out, *add, "--drop", DROPPED, *_record(world))
    assert report["validate"]["ok"] and report["replaced"] == [DROPPED]
    assert _ids(out) == ["base-0", "base-2", DROPPED]
    _assert_axis_is_the_source_s(world, out)
    before, after = cells(world.source, DROPPED), cells(out, DROPPED)
    for chrom, pos, ref, alt, *_ in rows:
        cpra = f"{chrom}:{pos}:{ref}:{alt}"
        assert after[cpra][0] == -before[cpra][0] != 0
    np.testing.assert_equal(cells(out, "base-2"), cells(world.source, "base-2"))


# ── the next Increment ──────────────────────────────────────────────────────────────


def test_the_next_increment_is_pinned_by_what_the_spliced_release_records(
    built: World, added: tuple[Path, dict[str, Any]], tmp_path: Path,
) -> None:
    """`build_inputs` holds what is true of every Analysis of the release (spec §2c)."""
    out, _ = added
    before, mine = (provenance(store)["build_inputs"] for store in (built.source, out))
    assert {k: v for k, v in mine.items() if k != "source_assembly"} == {
        k: v for k, v in before.items() if k != "source_assembly"}
    assert mine["source_assembly"] == [
        {"analysis_id": a, "source_assembly": "hg19" if a == "added-19" else "hg38"}
        for a in (*SOURCE_IDS, *INCREMENT_IDS)]
    built.manifest("next", {"next": (increment_rows("added-38"), "hg38")})
    cli(*built.build_args(built.root / "next.tsv", tmp_path / "next",
                          "--increment-of", str(out)))
    built.complete(tmp_path / "next", tmp_path / "next-completed")
    again = World(built.root)
    again.source = out
    with answer_proof_stood_down():
        report = _splice(again, tmp_path / "twice", "--add", str(tmp_path / "next-completed"))
    assert report["validate"]["ok"] and _ids(tmp_path / "twice")[-1] == "next"
    assert [entry["added"] for entry in provenance(tmp_path / "twice")["lineage"]] == [
        list(INCREMENT_IDS), ["next"]]


def test_a_source_that_recorded_no_build_inputs_is_not_given_what_it_never_said(
    world: World,
) -> None:
    """A release built before `build_inputs`: the pins, the dbSNP files named as attested, and
    nothing of its axis's origin, its rules or its Analyses' assemblies. It pins the next."""
    from tests.test_dense_increment import _attestation

    held = provenance(world.source)["build_inputs"]
    set_provenance(world.source, build_inputs=None)
    record = _attestation(world.source, world.root / "record.json",
                          dbsnp_inputs=held["dbsnp_inputs"])
    with _own_chain(world.chain):
        cli(*world.increment_args(world.root / "attested", "--source-record", str(record)))
    world.complete(world.root / "attested", world.increment.with_name("attested-completed"))
    add = ["--add", str(world.root / "attested-completed")]
    other = json.loads(record.read_text())
    (world.root / "other.json").write_text(json.dumps({**other, "attested_by": "another"}))
    assert "not the attestation the Increment was built with" in refused(*_args(
        world, world.root / "no", *add, "--source-record", str(world.root / "other.json")))
    out = world.root / "out"
    with answer_proof_stood_down():
        _splice(world, out, *add, "--source-record", str(record))
    keys = ("cpra_normal_form", "byte_genome_sha256", "dbsnp", "dbsnp_inputs")
    assert provenance(out)["build_inputs"] == {
        **{key: held[key] for key in keys}, "attested": ["dbsnp_inputs"]}
    world.source = out
    cli(*world.build_args(world.manifest("next", {"next": (source_rows(1), "hg38")}),
                          world.root / "next", "--increment-of", str(out)))


# ── the fixed-axis rebuild ──────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def rebuilt(built: World) -> Path:
    """One build of SOURCE's Analyses and the Increment's on SOURCE's axis, completed against
    the same panel (ADR 0125 §3). `added-19`'s file is given already lifted, which here moves
    nothing: a joint build drops every key two assemblies declare, and a splice has none to."""
    axis = built.root / "axis.txt"
    axis.write_text(CPRA_MARKER + "\n".join(axis_cpras(built.source)) + "\n", encoding="utf-8")
    manifest = built.manifest("union", {
        **{a: (source_rows(i), "hg38") for i, a in enumerate(SOURCE_IDS)},
        "added-38": (increment_rows("added-38"), "hg38"),
        "added-19": (increment_rows("added-19"), "hg38"),
    })
    with residual_se():
        cli(*built.build_args(manifest, built.root / "union.observed",
                              "--variant-reference", str(axis)))
    built.complete(built.root / "union.observed", built.root / "union")
    return built.root / "union"


def test_a_splice_is_what_a_rebuild_on_the_source_s_axis_would_be(
    built: World, added: tuple[Path, dict[str, Any]], rebuilt: Path,
) -> None:
    """Every variant, name, Z, score, mask and count, to the bit. What may differ, and does:

    - a row SOURCE's completion added, that only an added Analysis observes, has no
      `source_cpra`: the axis files are SOURCE's bytes (ADR 0125 §1);
    - an EAF Baseline SOURCE had is the median of SOURCE's Analyses, not of all five; a filled
      one is the rebuild's. So a residual `eaf` code differs, and its value by a coding step;
    - the SE model is fitted through that baseline, so an SE differs by a coding step;
    - what is read from the coded frequencies: an Analysis's lowest, and its orientation
      check, which an add's Analyses take against SOURCE's baselines.
    """
    out, _ = added
    assert _ids(rebuilt) == _ids(out)
    files, others_files = _axis_files(out), _axis_files(rebuilt)
    assert {name for name in files if files[name] != others_files[name]} == {
        "variants.tsv.gz", "variants.tsv.gz.tbi", "variant_source_cpra_state.npy"}
    assert axis_cpras(out) == axis_cpras(rebuilt)
    assert [cpra for cpra, origin in source_cpras(out).items()
            if origin != source_cpras(rebuilt)[cpra]] == [ADDED_BY_PANEL[0]]
    assert source_cpras(out)[ADDED_BY_PANEL[0]] is None
    theirs, mine = zarr_values(rebuilt), zarr_values(out)
    for name in ("on_panel", "eaf_reference", "z", "r2_pred"):
        assert mine[name] == theirs[name], name
    ours, others = _planes(out), _planes(rebuilt)
    filled = np.isnan(_planes(built.source)["eaf_baseline"])
    np.testing.assert_array_equal(ours["eaf_baseline"][filled], others["eaf_baseline"][filled])
    assert (ours["eaf_baseline"][~filled] != others["eaf_baseline"][~filled]).any()
    for analysis in _ids(out):
        a, b = cells(out, analysis), cells(rebuilt, analysis)
        assert a.keys() == b.keys()
        got, want = np.array(list(a.values())), np.array(list(b.values()))
        np.testing.assert_array_equal(got[:, 0], want[:, 0])
        np.testing.assert_allclose(got[:, 1], want[:, 1], rtol=8e-3)
        np.testing.assert_allclose(got[:, 2], want[:, 2], atol=2e-3)
    tables = [read_analyses(store / "analyses.tsv").rows for store in (out, rebuilt)]
    floor = "completion_observed_maf_floor"
    judged = {"eaf_orientation", "eaf_orientation_r", "eaf_orientation_n", "eaf_orientation_basis",
              floor}
    for row, want_row in zip(*tables, strict=True):
        differ = {key: (row[key], want_row.get(key)) for key in row
                  if row[key] != want_row.get(key)}
        assert differ.keys() <= judged, (row["analysis_id"], differ)
        assert float(row[floor]) == pytest.approx(float(want_row[floor]), abs=2e-3)
    admission = [provenance(store)["admission"] for store in (out, rebuilt)]
    assert admission[0] == admission[1]
    assert admission[0]["dropped"]["off_axis"] == sum(OFF_AXIS.values())


# ── the passes ──────────────────────────────────────────────────────────────────────


def test_workers_write_the_release_one_process_writes(
    built: World, added: tuple[Path, dict[str, Any]], tmp_path: Path,
) -> None:
    with answer_proof_stood_down():
        _splice(built, tmp_path / "serial", "--add", str(built.increment), "--n-workers", "1")
    assert zarr_values(tmp_path / "serial") == zarr_values(added[0])


def _sharded(release: Path) -> Path:
    """Stored in shards of 200 rows, as its record then says, which a splice writes in too."""
    dense = provenance(release)["dense"]
    set_provenance(release, dense={**dense, "chunk_shape": [100, 2], "shard_shape": [200, 2]})
    return rechunked(release, (200, 2), (100, 2), group_path="data.zarr")


def _assert_each_plane_read_once(reads: Reads, source: Path, increment: Path) -> None:
    """Every stored chunk of every plane; the Increment's SEs are its exact ones."""
    for release, planes in ((source, PLANES), (increment, ("z", "se_exact", "eaf", "r2_pred"))):
        for plane in planes:
            counts = reads.chunk_reads(release, f"data.zarr/{plane}")
            assert counts and set(counts.values()) == {1}, (release.name, plane, counts)


def test_the_splice_reads_each_plane_once_a_pass(
    world: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The surgery and the proof each read SOURCE's planes once and the Increment's once, in
    bands split across the workers; the plan reads of the Increment's only what the fit and
    the filled baselines need, in one pass together (ADR 0125 §9)."""
    from opengwasdb.splice import release as splice

    source, increment = _sharded(world.source), _sharded(world.increment)
    # The Increment is pinned to SOURCE by its content, which storing it again changed.
    held = provenance(increment)["increment_source"]
    set_provenance(increment, increment_source={
        **held, "source_fingerprint": release_fingerprint(source)})
    monkeypatch.setattr(banding, "DECODED_BAND_BYTES", banding.BYTES_PER_CELL * 5 * 200)
    assert zarr.open_array(str(source / "data.zarr" / "z")).shape[0] > 5 * 200

    with counted_reads(monkeypatch, tmp_path / "planned", rendezvous=2) as reads:
        plan = plan_splice(source, add=increment, n_workers=2)
    for plane in ("eaf", "r2_pred", "se_exact"):
        assert reads.times(increment, f"data.zarr/{plane}") <= 2.0, plane
    assert not reads.chunk_reads(source, "data.zarr/z")

    splice.copy_release(source, tmp_path / "staged", splice._left_out(source))
    with counted_reads(monkeypatch, tmp_path / "surgery", rendezvous=2) as reads:
        splice._splice_dense(plan, source, tmp_path / "staged", n_workers=2)
    _assert_each_plane_read_once(reads, source, increment)
    assert len(reads.processes(source, "data.zarr/z")) == 2

    out = tmp_path / "out"
    with answer_proof_stood_down():
        _splice(world, out, "--add", str(increment), "--defer-proof")
        manifest = manifest_of(out)
        with counted_reads(monkeypatch, tmp_path / "proof", rendezvous=2) as reads:
            prove_splice(plan, out, ReleaseIdentity(
                manifest["store_id"], manifest["release_id"]), n_workers=2)
    _assert_each_plane_read_once(reads, source, increment)


def _moved_baseline(out: Path) -> None:
    _set_array(out, "eaf_baseline", 10, 0.4)


def _moved_reference(out: Path) -> None:
    _set_array(out, "eaf_reference", 0, 0.4)


def _another_position(out: Path) -> None:
    held = np.load(out / "variant_position.npy")
    held[-1] += 1
    np.save(out / "variant_position.npy", held)


@pytest.mark.parametrize(("change", "said"), [
    (_moved_baseline, "eaf_baseline"), (_moved_reference, "eaf_reference"),
    (_another_position, "variant_position.npy"),
])
def test_the_proof_holds_every_variant_file_and_array_to_the_source_s(
    built: World, added: tuple[Path, dict[str, Any]], tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch, change: Callable[[Path], None], said: str,
) -> None:
    """`--prove-only`, on a release a deferred splice left, runs the same proof apart."""
    out = tmp_path / "copy"
    shutil.copytree(added[0], out)
    plan = plan_splice(built.source, add=built.increment)
    manifest = manifest_of(out)
    identity = ReleaseIdentity(manifest["store_id"], manifest["release_id"])
    with answer_proof_stood_down():
        prove_splice(plan, out, identity)
        change(out)
        with pytest.raises(SpliceProofError) as failed:
            prove_splice(plan, out, identity)
    assert any(said in found for found in failed.value.differences), failed.value.differences


def test_a_deferred_splice_is_proved_apart(world: World) -> None:
    out = world.root / "deferred"
    report = _splice(world, out, "--add", str(world.increment), "--defer-proof")
    assert "proof" not in {phase["name"] for phase in report["phases"]}
    assert provenance(out)["lineage"][-1]["proof"] == "deferred"
    cli(*_args(world, out, "--add", str(world.increment), "--prove-only"))


# ── what is derived ─────────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def tiered(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """The contract world's Dense study (`cpra_contract_world`) with a Rho Matrix, Clumps and
    an Indexed Variant Subset: `a` and `c` completed, `b`, which reports an N for each row,
    their Increment."""
    from tests import cpra_contract_world as contract

    root = tmp_path_factory.mktemp("dense-tiers")
    out: dict[str, Any] = {"root": root}
    with contract.committed_chain(), residual_se():
        inputs = contract.write_inputs(root / "inputs")
        out["references"] = contract._naming(inputs)
        (root / "sources").mkdir()

        def build(name: str, ids: str, *extra: str) -> Path:
            manifest = contract.write_vcf_manifest(
                root / "sources", {a: contract.ANALYSES[a] for a in ids}, name)
            cli("build-dense-vcf", str(manifest), str(root / f"{name}.observed"),
                *out["references"], "--store-id", "contract", "--release-id", f"{name}-observed",
                "--allow-unverified-eaf", "--admission-record", str(root / f"{name}.admission"),
                *extra)
            cli("complete-dense", str(root / f"{name}.observed"), str(root / name),
                *out["references"], "--ld-panel", str(inputs.panel), "--min-cor", "0",
                "--release-id", name)
            return root / name

        source = out["source"] = build("source", "ac")
        listing = root / "third.txt"
        listing.write_text("\n".join(axis_cpras(source)[::3]) + "\n", encoding="utf-8")
        ld = str(inputs.ld.genotype_store)
        out["post"] = ["--ld-store", f"EUR={ld}", "--ld-store-mt", f"EUR={ld}",
                       "--indexed-subset", f"third={listing},skip"]
        cli("build-dense-rho", str(source))
        contract.clump(inputs, source)
        cli("build-indexed-subset", str(source), "third", "--variant-list", str(listing),
            "--reference-assembly", "GRCh38")
        out["increment"] = build("increment", "b", "--increment-of", str(source))
    return out


def test_a_splice_rebuilds_what_is_derived_and_keeps_each_row_s_n(
    tiered: dict[str, Any],
) -> None:
    """Rho between kept Analyses is SOURCE's; between a kept and an added one, what the owner
    estimates of the spliced release at the same rows. Clumps and the subset are their owners',
    and `b` brings an `n` grid to a release that had none."""
    root, source = tiered["root"], tiered["source"]
    run = ["splice-release", str(source), *tiered["references"], *tiered["post"],
           "--n-workers", "2"]
    report = json.loads(cli(*run, str(root / "wide"), "--add", str(tiered["increment"])))
    phases = [phase["name"] for phase in report["phases"]]
    assert {"rho", "clumps", "indexed_subsets"} <= set(phases)
    assert not {"overflow", "shared_axis", "by_variant"} & set(phases)
    wide, before = zarr_values(root / "wide"), zarr_values(source)
    ids = _ids(root / "wide")
    assert ids == ["a", "c", "b"]
    assert wide["rho/variant_index"] == before["rho/variant_index"]
    pairs, was = (np.frombuffer(held["rho/n_null"][1], held["rho/n_null"][0])
                  for held in (wide, before))
    assert len(was) == 1 and len(pairs) == 3 and pairs[0] == was[0]
    assert "overflow_only" not in open_store(root / "wide").arrays(mode="r")["rho"].attrs
    assert report["post_steps"]["n_loci_5e8"] > 0

    assert "n" not in before and manifest_of(root / "wide")["encoding"]["n_grid"][
        "analysis_index"] == [2]
    given = zarr_values(tiered["increment"])["n"][1]
    assert wide["n"][1] == given and len(set(np.frombuffer(given, np.uint32).tolist())) > 2

    # Every index an owner makes is the one it makes of the spliced release from nothing.
    again = root / "again"
    shutil.copytree(root / "wide", again)
    cli("build-indexed-subset", str(again), "third", "--variant-list", str(root / "third.txt"),
        "--reference-assembly", "GRCh38", "--overwrite")
    held = zarr_values(again)
    subset = [name for name in held if name.startswith("indexed_subsets/")]
    assert subset and all(held[name] == wide[name] for name in subset)

    # Out again: SOURCE's planes and derived data, to the bit, and no `n` grid.
    records = [arg for name in ("source", "increment")
               for arg in ("--admission-record", str(root / f"{name}.admission"))]
    run[1] = str(root / "wide")
    cli(*run, str(root / "back"), "--drop", "b", *records)
    after = zarr_values(root / "back")
    assert after.keys() == before.keys()
    differs = {name for name in after if after[name] != before[name]}
    assert differs <= {"eaf_baseline", "indexed_subsets/third/eaf_baseline"}, differs


# ── refusals ────────────────────────────────────────────────────────────────────────


def _set_array(store: Path, name: str, row: int, value: float) -> None:
    group = zarr.open_group(str(store / "data.zarr"), mode="a")
    held = np.asarray(group[name][:])
    assert held[row] != value
    held[row] = value
    group[name][:] = held


def _completed_otherwise(world: World) -> None:
    held = provenance(world.increment)["completion"]
    set_provenance(world.increment, completion={**held, "min_cor": 0.5})


def _capped(world: World) -> None:
    held = provenance(world.increment)["completion"]
    set_provenance(world.increment, completion={**held, "max_components": 200})


def _verified_otherwise(world: World) -> None:
    held = provenance(world.increment)["eaf_orientation"]
    set_provenance(world.increment, eaf_orientation={**held, "min_overlap": 7})


def _rows_uncounted(world: World) -> None:
    rows = provenance(world.increment)["increment_rows"]["analyses"]
    set_provenance(world.increment, increment_rows={"analyses": rows[:1]})


def _source_changed(world: World) -> None:
    set_provenance(world.source, note="edited since")


def _other_store(world: World) -> None:
    manifest = manifest_of(world.increment)
    (world.increment / "manifest.json").write_text(json.dumps({**manifest, "store_id": "other"}))


def _other_files(world: World) -> None:
    held = provenance(world.increment)["build_inputs"]
    set_provenance(world.increment, build_inputs={**held, "byte_genome_sha256": "0" * 64})


def _no_exact_se(world: World) -> None:
    shutil.rmtree(world.increment / "data.zarr" / "se_exact")


@pytest.mark.parametrize(("change", "said"), [
    (_completed_otherwise, "completion.min_cor"),
    (_capped, "completion.max_components"),
    (_verified_otherwise, "eaf_orientation.min_overlap"),
    (_rows_uncounted, "increment_rows: does not say"),
    (_source_changed, "not the release this Increment was built for"),
    (_other_store, "store_id"),
    (_other_files, "byte_genome_sha256"),
    (_no_exact_se, "se_exact"),
    (lambda w: set_analyses_cells(w.increment, "assigned_ancestry", "EUR"), "filter's fallback"),
    (lambda w: _set_array(w.increment, "eaf_reference", 0, 0.123), "dense eaf_reference"),
    (lambda w: _set_array(w.increment, "on_panel", 40, 1), "dense on_panel"),
], ids=lambda value: getattr(value, "__name__", "") if callable(value) else "")
def test_an_increment_not_built_and_completed_as_its_release_is_refused(
    world: World, change: Callable[[World], None], said: str,
) -> None:
    add = ["--add", str(world.increment), "--plan"]
    cli(*_args(world, world.root / "no", *add))
    change(world)
    assert said in refused(*_args(world, world.root / "no", *add))


def test_an_increment_on_another_axis_is_refused(world: World) -> None:
    """Row for row, by the axis itself, whatever the Increment's records say."""
    from opengwasdb.splice.add import _same_dense
    from opengwasdb.splice.release import InputManifests

    source, mine = (InputManifests.read(side, path).release()
                    for side, path in (("SOURCE", world.source), ("Increment", world.increment)))
    assert not list(_same_dense(source, mine))
    other = InputManifests.read("Increment", world.observed).release()
    assert not any("axes differ" in fault for fault in _same_dense(source, other))
    short = world.root / "short"
    base = world.manifest("short", {"short": (source_rows(0)[:-1], "hg38")})
    cli(*world.build_args(base, short))
    other = InputManifests.read("Increment", short).release()
    assert any("the Dense axes differ from row" in fault for fault in _same_dense(source, other))


def test_a_release_with_no_fixed_axis_is_not_spliced(world: World) -> None:
    from dataclasses import replace

    from opengwasdb.splice.release import SpliceError, _refuse_scope

    source = world.source
    world.source = world.root / "source.observed"
    assert "observed_only; splice takes a Reference-Completed release only" in refused(
        *_args(world, world.root / "no", "--drop", DROPPED))
    with pytest.raises(SpliceError, match="a Dense release of format 0.3.0; splice takes"):
        _refuse_scope(source, replace(open_store(source).manifest, format_version="0.3.0"))
    world.source = source
    assert "observed_only" in refused(
        *_args(world, world.root / "no", "--add", str(world.observed)))


def test_a_kept_cell_coded_where_the_source_has_no_baseline_refuses_the_splice(
    world: World,
) -> None:
    """The filled baseline would give it a frequency no source reported. `validate` finds such
    a release too: its cell reads as having no frequency."""
    row = axis_cpras(world.source).index(ADDED_BY_PANEL[0])
    group = zarr.open_group(str(world.source / "data.zarr"), mode="a")
    codes = np.asarray(group["eaf"][:])
    assert cells(world.source, "base-0")[ADDED_BY_PANEL[0]], "fixture: an imputed cell"
    codes[row, 0] = 5
    group["eaf"][:] = codes
    scores = np.asarray(group["r2_pred"][:])
    scores[row, 0] = R2_NONE
    group["r2_pred"][:] = scores
    held = provenance(world.increment)["increment_source"]
    set_provenance(world.increment, increment_source={
        **held, "source_fingerprint": release_fingerprint(world.source)})
    said = refused(*_args(world, world.root / "no", "--add", str(world.increment)))
    assert f"SOURCE holds a residual eaf code at row {row}" in said
    assert not (world.root / "no").exists()

    from opengwasdb.validation import validate_store

    found = [f for f in validate_store(world.source).findings
             if f.rule == "side_tables.eaf_baseline"]
    assert len(found) == 1 and "1 cell(s) hold a residual code" in found[0].message


# ── what a drop needs to restate Admission ──────────────────────────────────────────


def _edited_record(world: World, **changed: Any) -> list[str]:
    """SOURCE's build's record with its first Analysis's row changed."""
    held = json.loads((world.root / "source.observed.admission" / "admission.json").read_text())
    held["analyses"][0].update(changed)
    path = world.root / "edited.json"
    path.write_text(json.dumps(held))
    return ["--admission-record", str(path)]


def test_a_drop_restates_admission_from_the_builds_own_records(
    built: World, added: tuple[Path, dict[str, Any]], tmp_path: Path,
) -> None:
    """A Dense release holds its totals alone. The records its builds wrote say what each
    Analysis was counted, and are believed only where they add up to those totals."""
    out, _ = added
    spliced = World(built.root)
    spliced.source = out
    drop = ["--drop", "added-19"]
    records = [*_record(built), "--admission-record",
               str(built.root / "increment.observed.admission")]
    assert "Give --admission-record" in refused(*_args(spliced, tmp_path / "no", *drop))
    assert "names 2 of the release's Analyses" in refused(
        *_args(spliced, tmp_path / "no", *drop, *_record(built)))
    with answer_proof_stood_down():
        _splice(spliced, tmp_path / "out", *drop, *records)
    totals = provenance(tmp_path / "out")["admission"]["dropped"]
    assert totals["off_axis"] == OFF_AXIS["added-38"]
    assert provenance(out)["admission"]["dropped"]["off_axis"] == sum(OFF_AXIS.values())


def test_a_record_that_is_not_the_build_s_is_not_believed(world: World) -> None:
    drop = ["--drop", DROPPED, "--plan"]
    cli(*_args(world, world.root / "no", *drop, *_edited_record(world)))
    held = json.loads((world.root / "source.observed.admission" / "admission.json").read_text())
    counts = held["analyses"][0]["dropped"]
    for changed, said in (
        ({"dropped": {**counts, "ref_mismatch": counts.get("ref_mismatch", 0) + 1}},
         "the counts are not the release's"),
        ({"analysis_id": "another"}, "names 1 of the release's Analyses"),
        ({"analysis_id": "base-2"}, "duplicate key"),
        ({"dropped": {"no_such_reason": 1}}, "no_such_reason"),
    ):
        assert said in refused(
            *_args(world, world.root / "no", *drop, *_edited_record(world, **changed))), changed


def test_an_entry_that_changed_no_membership_leaves_the_totals_proven(world: World) -> None:
    """OGS-00009's: its effects were rescaled, no Analysis added or dropped. Its build's totals
    are still its Analyses', so an add can restate them."""
    entry = {"operation": "rescale-effects", "added": [], "dropped": []}
    set_provenance(world.source, lineage=[entry])
    held = provenance(world.increment)["increment_source"]
    set_provenance(world.increment, increment_source={
        **held, "source_fingerprint": release_fingerprint(world.source)})
    add = ["--add", str(world.increment), "--plan"]
    cli(*_args(world, world.root / "no", *add))
    set_provenance(world.source, lineage=[{**entry, "dropped": ["gone"]}])
    set_provenance(world.increment, increment_source={
        **held, "source_fingerprint": release_fingerprint(world.source)})
    assert "cannot establish Admission counts" in refused(*_args(world, world.root / "no", *add))
