"""`ogdb rewrite-release` derives a 0.3.0 release from a 0.2.3 one, and with
`--convert-legacy` from a 0.2.0 Dense one, and proves it (#467, #492).

The `store_reader_digests` releases are built (0.3.0) and turned back into the 0.2.3
releases their builds would have written (`format_0_2_3.as_0_2_3`). One round trip
rewrites the Reference-Completed Hybrid, both of whose components carry what 0.3.0
drops: the result is 0.3.0, carries the build's sidecars and not the fixed-width pair,
lacks exactly what 0.3.0 drops (ADR 0102, #471: `index.sqlite` but where it holds
`completion_quality`, and every tier's `abs_z` and `p_value`), answers every question
of `opengwasdb.store.query_digests` exactly as its source does, and validates clean;
the source's files are byte-identical before and after.

The legacy conversion's sources are the Dense releases in the shape of the hosted
0.2.0 Stores (`format_0_2_0.as_0_2_0`): stamped 0.2.0, no `n_missing_se_out_of_range`,
a blank `source_alid` on every row and a chain label in provenance, with SEs above
65,504 stored as exact exceptions (`plant_se`), one of them a top hit. A conversion masks
and counts exactly those cells, names an unlifted release's own ALIDs (state 1), records
its deviations, proves every answer equal to the source's with exactly those changes,
and validates with the recorded rules as warnings.

Under the legacy ruling of 1 Dec 2026 each path keeps one round trip and its refusals,
checked by name; a rewrite whose staged copy answers one question differently is refused
before anything is published.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import shutil
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest
from format_0_2_0 import a_top_hit, as_0_2_0, plant_se, round_se_exceptions
from format_0_2_3 import as_0_2_3, components, write_variant_offsets
from one_source_releases import QUESTIONS
from typer.testing import CliRunner

from opengwasdb.cli.main import app
from opengwasdb.query import query_store
from opengwasdb.store import rewrite
from opengwasdb.store.legacy_conversion import LegacyConversion
from opengwasdb.store.open import DENSE_COMPONENT_COPIES, open_store
from opengwasdb.store.query_digests import differences, probed_alids, release_digests
from opengwasdb.store.rewrite import (
    RewriteError,
    RewriteStep,
    RewriteVerificationError,
    rewrite_release,
)
from opengwasdb.store_reader.alid_sidecar import (
    ALID_SIDECAR_FILENAMES,
    KEY_WIDTH,
    AlidSidecar,
    write_alid_sidecar,
)
from opengwasdb.store_reader.analyses import read_analyses
from opengwasdb.store_reader.associations import Cells, DenseGridReader, State
from opengwasdb.store_reader.position_sidecar import (
    POSITION_SIDECAR_FILENAMES,
)
from opengwasdb.store_reader.source_alid_sidecar import (
    SOURCE_ALID_SIDECAR_FILENAMES,
    SourceAlidSidecar,
)
from opengwasdb.validation import validate_store
from opengwasdb.validation.rule import Severity
from opengwasdb.variants.legacy_table import iter_variant_records

FIXED_WIDTH = ("variant_alid_bytes.npy", "variant_alid_rows.npy")


@pytest.fixture(scope="module")
def built(digest_releases: dict[str, Path]) -> dict[str, Path]:
    """The six releases as this build writes them: 0.3.0. Never written to."""
    return digest_releases


@pytest.fixture(scope="module")
def sources(built: dict[str, Path], tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Each release as a 0.2.3 build wrote it. Never written to: copy one to change it."""
    root = tmp_path_factory.mktemp("rewrite-sources")
    return {
        name: as_0_2_3(Path(shutil.copytree(path, root / name))) for name, path in built.items()
    }


def _version(directory: Path) -> str:
    return json.loads((directory / "manifest.json").read_text(encoding="utf-8"))["format_version"]


def _files(release: Path) -> dict[str, str]:
    """Every file under `release`, by its relative path, as a sha256 of its bytes."""
    return {
        path.relative_to(release).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(release.rglob("*"))
        if path.is_file()
    }


#: The release the round trip rewrites: both components, each with what 0.3.0 drops.
ROUND_TRIP = "hybrid_completed"

#: The range questions a digest release cannot pose: one chromosome, so no boundary,
#: and no position two variants share. `test_the_proof_asks_every_range_question`
#: asks these through the rewrite.
NOT_POSED = ["boundary/before", "boundary/after", "shared", "shared/from_before",
             "shared/to_after"]


def test_a_rewrite_answers_every_question_as_its_source_and_drops_what_0_3_0_does_not_carry(
    built: dict[str, Path], sources: dict[str, Path], tmp_path: Path
):
    """The source is untouched; the rewrite answers as it does, carries a build's
    sidecars byte for byte (none in the Dense Component, #472) and validates clean."""
    name = ROUND_TRIP
    source = sources[name]
    before, reference = _files(source), release_digests(source)
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        destination = rewrite_release(source, tmp_path / name)
    said = printed.getvalue()
    empty = reference["shapes"]["phewas/1:1:A:C/all"]
    answered = [shape for shape, digests in reference["shapes"].items() if digests != empty]
    assert len(answered) > 20, "a source of empty answers would prove nothing"

    assert f"Published {destination} as 0.3.0" in said, "the rewrite's output was not caught"
    assert f"it cannot pose {', '.join(NOT_POSED)}:" in said, said
    assert _files(source) == before, "the rewrite wrote its source"
    assert differences(reference, release_digests(destination)) == []
    release_ids = set()
    for directory in components(destination):
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["format_version"] == "0.3.0"
        if directory.name == "dense":
            # A Hybrid's Dense Component keeps no copy of the shared axis (#472).
            assert not DENSE_COMPONENT_COPIES & {p.name for p in directory.iterdir()}
            assert sorted(p.name for p in directory.iterdir()) == sorted(
                {"manifest.json", "data.zarr", "dense_to_shared.npy"}
                | ({"index.sqlite"} if name.endswith("completed") else set())
            ), directory
        else:
            assert all((directory / f).exists() for f in ALID_SIDECAR_FILENAMES), directory
            assert all((directory / f).exists() for f in POSITION_SIDECAR_FILENAMES), directory
        assert not any((directory / f).exists() for f in FIXED_WIDTH), directory
        assert not (directory / "variant_offsets.npy").exists(), directory
        assert (source / directory.relative_to(destination) / "variant_offsets.npy").exists()
        assert "row_offsets" not in json.dumps(manifest["provenance"].get("dense", {}))
        record = manifest["provenance"]["format_rewrite"]
        assert record["source_release_id"] != manifest["release_id"]
        assert (record["from_format_version"], record["to_format_version"]) == ("0.2.3", "0.3.0")
        assert record["steps"] == [step.name for step in rewrite.STEPS]
        assert record["steps"][:2] == ["alid_sidecar", "position_sidecar"]
        assert {"provenance_index", "tier_stored_p"} <= set(record["steps"])
        assert record["steps"][-1] == "variant_offsets", "it checks the sidecars the others wrote"
        assert record["range_questions_not_posed"] == NOT_POSED
        assert record["range_question_narrowed"] is None, "every fixture's whole range is asked"
        release_ids.add(manifest["release_id"])
    assert len(release_ids) == 1, "a Hybrid's two manifests name one release"
    result = validate_store(destination)
    assert result.ok, result.errors
    _assert_drops_exactly_what_0_3_0_does_not_carry(source, destination, built[name])
    for sidecar in (
        *ALID_SIDECAR_FILENAMES, *POSITION_SIDECAR_FILENAMES, *SOURCE_ALID_SIDECAR_FILENAMES
    ):
        assert (destination / sidecar).read_bytes() == (built[name] / sidecar).read_bytes()
        assert not (destination / "dense" / sidecar).exists(), sidecar


def _tier_arrays(directory: Path) -> set[str]:
    """Every `data.zarr/top_hits/<tier>/<array>` the component holds."""
    return {
        path.parent.relative_to(directory).as_posix()
        for path in (directory / "data.zarr" / "top_hits").glob("*/*/zarr.json")
    }


def _tables(index: Path) -> set[str]:
    with closing(sqlite3.connect(index)) as connection:
        listed = connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
        return {row[0] for row in listed}


def _quality_rows(index: Path) -> list[tuple]:
    with closing(sqlite3.connect(index)) as connection:
        return sorted(connection.execute("SELECT * FROM completion_quality").fetchall())


def _assert_drops_exactly_what_0_3_0_does_not_carry(
    source: Path, destination: Path, build: Path
) -> None:
    """The completed Hybrid keeps `index.sqlite` only in its Dense Component, for
    `completion_quality`, and no tier its `abs_z` or `p_value` (ADR 0102, #471)."""
    for directory in components(source):
        relative = directory.relative_to(source)
        staged = destination / relative
        # Fixtures asserted meaningful: the 0.2.3 source carries every component dropped.
        stored_p = {t for t in _tier_arrays(directory) if t.endswith(("/abs_z", "/p_value"))}
        assert stored_p and len(stored_p) == 2 * len({t.rsplit("/", 1)[0] for t in stored_p})
        assert {"metadata", "variant_aliases"} <= _tables(directory / "index.sqlite")
        assert _tier_arrays(staged) == _tier_arrays(directory) - stored_p
        keeps_index = not (directory / "dense").is_dir()
        assert (staged / "index.sqlite").exists() is keeps_index, staged
        if keeps_index:
            assert _tables(staged / "index.sqlite") == {"completion_quality"}
            rows = _quality_rows(staged / "index.sqlite")
            assert rows and rows == _quality_rows(directory / "index.sqlite")
    # What a 0.3.0 build writes, file for file: the rewrite and the builders agree on
    # what the format carries.
    assert set(_files(destination)) == set(_files(build))


def test_the_proof_asks_every_range_question(
    range_releases: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Three chromosomes, a shared position and a gap: the rewrite asks all eleven range
    questions of source and staged release alike, and they answer the same."""
    source = as_0_2_3(Path(shutil.copytree(range_releases["dense"], tmp_path / "source")))
    asked: list[dict] = []

    def recording(path):
        digests = release_digests(path)
        asked.append(digests)
        return digests

    monkeypatch.setattr(rewrite, "release_digests", recording)
    destination = rewrite_release(source, tmp_path / "rewritten")

    assert len(asked) == 2, "the source and the staged release"
    for digests in asked:
        names = {key.split("/", 1)[1].rsplit("/", 1)[0] for key in digests["range_probes"]}
        assert names == QUESTIONS
        assert len(digests["range_probes"]) == 2 * len(QUESTIONS), "Observed-Only and not"
        assert digests["unposed_range_questions"] == []
    assert differences(asked[0], asked[1]) == []
    for directory in components(destination):
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["provenance"]["format_rewrite"]["range_questions_not_posed"] == []


def test_a_source_before_0_2_3_is_refused_and_told_to_rebuild(sources, tmp_path):
    source = Path(shutil.copytree(sources["ragged_observed"], tmp_path / "source"))
    manifest = source / "manifest.json"
    manifest.write_text(
        manifest.read_text(encoding="utf-8").replace('"0.2.3"', '"0.2.2"'), encoding="utf-8"
    )
    with pytest.raises(RewriteError, match="rebuild it"):
        rewrite_release(source, tmp_path / "rewritten")
    assert not (tmp_path / "rewritten").exists()


def test_a_hybrid_with_a_component_already_rewritten_is_refused(sources, tmp_path):
    source = Path(shutil.copytree(sources["hybrid_observed"], tmp_path / "source"))
    nested = source / "dense" / "manifest.json"
    nested.write_text(
        nested.read_text(encoding="utf-8").replace('"0.2.3"', '"0.3.0"'), encoding="utf-8"
    )
    with pytest.raises(RewriteError, match="dense/manifest.json: format_version is already"):
        rewrite_release(source, tmp_path / "rewritten")


def _swap_two_alids(context: rewrite.RewriteContext) -> None:
    """Name two rows of the same ALID length by each other's ALID: a wrong answer
    that looks like a right one, since the sidecar stays well formed."""
    directory = context.staged
    sidecar = AlidSidecar.open(directory)
    assert sidecar is not None
    alids = sidecar.alids(np.arange(sidecar.n_rows)).tolist()
    del sidecar
    by_length: dict[int, int] = {}
    for row, alid in enumerate(alids):
        if len(alid) in by_length:
            other = by_length[len(alid)]
            alids[row], alids[other] = alids[other], alids[row]
            break
        by_length[len(alid)] = row
    else:
        raise AssertionError("fixture: no two ALIDs of one length")
    write_alid_sidecar(directory, alids)


def test_a_rewrite_whose_answers_differ_is_not_published(sources, tmp_path):
    source = sources["dense_observed"]
    before = _files(source)
    corrupt = RewriteStep("swap_two_alids", "a step that changes an answer", _swap_two_alids)

    with pytest.raises(RewriteVerificationError, match="differently from its source") as refused:
        rewrite_release(source, tmp_path / "rewritten", steps=(*rewrite.STEPS, corrupt))

    # The table still names every row as before; a lookup by ALID, which the sidecar
    # answers, is what moved.
    assert "shapes/phewas/" in str(refused.value)
    assert not (tmp_path / "rewritten").exists()
    assert [p.name for p in tmp_path.iterdir()] == [], "the staging directory must be removed"
    assert _files(source) == before


def test_the_cli_rewrites_and_refuses_by_name(sources, tmp_path):
    runner = CliRunner()
    destination = tmp_path / "rewritten"

    command = ["rewrite-release", str(sources["ragged_observed"]), str(destination)]
    done = runner.invoke(app, command)
    again = runner.invoke(app, command)

    assert done.exit_code == 0, done.output
    assert "every answer matches" in done.output
    assert _version(destination) == "0.3.0"
    assert again.exit_code == 1
    assert "already exists" in again.output


@pytest.fixture(scope="module")
def long_alid_source(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A 0.2.3 Dense release holding ALIDs over 32 bytes, two sharing their 24-byte key:
    the ones only the sidecar's full-byte compare tells apart."""
    from test_long_alid_0_3_0 import LONG_ALIDS, _dense

    source = as_0_2_3(_dense(tmp_path_factory.mktemp("long-alids")))
    keys = [alid.encode()[:KEY_WIDTH] for alid in LONG_ALIDS]
    assert len(set(keys)) < len(keys), "fixture: two long ALIDs must share a key"
    assert set(LONG_ALIDS) <= set(probed_alids(_variants(source))), "the proof must ask them"
    return source


def _variants(release: Path) -> dict[int, dict[str, str]]:
    from opengwasdb.query import query_store

    with query_store(release) as q:
        return q.variants_table()


def _plant_a_search_bug(monkeypatch: pytest.MonkeyPatch) -> None:
    """Answer every ALID that shares a key with the first ALID holding it."""
    monkeypatch.setattr(
        AlidSidecar, "_row_in_run", lambda self, lo, hi, query: int(self.order[lo])
    )


def test_the_step_refuses_a_sidecar_whose_search_misses_a_row(
    long_alid_source, tmp_path, monkeypatch
):
    _plant_a_search_bug(monkeypatch)
    with pytest.raises(RewriteError, match="do not resolve to their own row") as refused:
        rewrite_release(long_alid_source, tmp_path / "rewritten")
    assert type(refused.value) is RewriteError, "the step, not the proof, must catch it"
    assert not (tmp_path / "rewritten").exists()


def test_the_step_refuses_a_position_sidecar_that_misplaces_a_row(
    sources, tmp_path, monkeypatch
):
    """A writer that places a row elsewhere is caught by the step's read-back."""
    real = rewrite.write_position_sidecar

    def misplacing(directory, chromosomes, positions, *, chromosome_key):
        real(directory, chromosomes, [positions[0] + 1, *positions[1:]],
             chromosome_key=chromosome_key)

    monkeypatch.setattr(rewrite, "write_position_sidecar", misplacing)
    with pytest.raises(RewriteError, match="places 1 of the table's") as refused:
        rewrite_release(sources["ragged_observed"], tmp_path / "rewritten")
    assert type(refused.value) is RewriteError, "the step, not the proof, must catch it"
    assert not (tmp_path / "rewritten").exists()


def _source_copy(sources: dict[str, Path], tmp_path: Path, name: str) -> Path:
    return Path(shutil.copytree(sources[name], tmp_path / "source"))


def _execute(index: Path, *statements: str) -> None:
    with closing(sqlite3.connect(index)) as connection:
        for statement in statements:
            connection.execute(statement)
        connection.commit()


def test_an_alias_the_rsid_index_lacks_is_refused_not_dropped(sources, tmp_path):
    """Dropping `variant_aliases` would turn this rsID's answer into a miss (#471)."""
    source = _source_copy(sources, tmp_path, "dense_observed")
    _execute(
        source / "index.sqlite",
        "INSERT INTO variant_aliases(alias, variant_index) VALUES ('rs424242', 0)",
    )
    assert len(release_digests(source)["shapes"]), "the source still answers"
    with pytest.raises(RewriteError, match=r"1 variant_aliases rsID\(s\) are not in the rsID"):
        rewrite_release(source, tmp_path / "rewritten")
    assert not (tmp_path / "rewritten").exists()


def test_a_stored_p_value_that_disagrees_with_z_is_refused(sources, tmp_path):
    from opengwasdb.store import arrays as store_arrays

    source = _source_copy(sources, tmp_path, "ragged_observed")
    root = store_arrays.open_group_for_write(source / "data.zarr", "a")
    tier = root["top_hits"]["p_5e_04"]
    assert tier["p_value"].shape[0], "the fixture tier holds a row"
    p_value = tier["p_value"][:]
    p_value[0] *= 2
    tier["p_value"][:] = p_value
    with pytest.raises(RewriteError, match="p_5e_04: its stored abs_z and p_value are not"):
        rewrite_release(source, tmp_path / "rewritten")


# ── Indexed Variant Subsets (#472 fix round 1) ───────────────────────────────


def _with_subset(source: Path, tmp_path: Path) -> Path:
    """Build the subset `hm3` on the 0.2.3 `source`, over three of its Dense rows, and
    return the subset group; the source must validate with it."""
    from opengwasdb.layouts.dense.indexed_subsets import build_indexed_subset
    from opengwasdb.store.open import open_store
    from opengwasdb.store_reader.indexed import indexed_subset_namespace_path

    holder = source / "dense" if (source / "dense" / "manifest.json").exists() else source
    axis = open_store(holder).variant_axis(aliases=False)
    try:
        alids = [record.alid for record in axis.all()][:3]
    finally:
        axis.close()
    listed = tmp_path / "hm3.txt"
    listed.write_text("\n".join(alids) + "\n", encoding="utf-8")
    build_indexed_subset(
        source, "hm3", listed,
        reference_assembly=open_store(source).manifest.reference_assembly,
    )
    result = validate_store(source)
    assert result.ok, result.errors
    return indexed_subset_namespace_path(source) / "hm3"


# ── --convert-legacy: a 0.2.0 Dense release (#492) ──────────────────────────

UNLIFTED = LegacyConversion(lifted=False)
LIFTED = LegacyConversion(lifted=True)






def _quiet_cell(release: Path, avoid: tuple[int, int]) -> tuple[int, int]:
    """An observed cell no tier holds, other than `avoid`."""
    q = query_store(release)
    try:
        tiered = q.top_hits(threshold=5e-4)
        held = set(
            zip(tiered["variant_index"].tolist(), tiered["analysis_index"].tolist(), strict=True)
        )
        for analysis_id in [row["analysis_id"] for row in q.analyses_table().values()]:
            found = q.analysis(analysis_id, observed_only=True)
            for row, col in zip(found["variant_index"].tolist(), found["analysis_index"].tolist(),
                                strict=True):
                if (row, col) not in held and (row, col) != avoid:
                    return int(row), int(col)
    finally:
        q.close()
    raise AssertionError("the fixture must hold an observed cell no tier holds")


def _legacy(sources: dict[str, Path], tmp_path: Path, name: str) -> tuple[Path, list]:
    """`name` as a 0.2.0 release, with two SEs above 65,504 planted: one a top hit."""
    source = as_0_2_0(Path(shutil.copytree(sources[name], tmp_path / "source")))
    hit = a_top_hit(source)
    quiet = _quiet_cell(source, hit)
    plant_se(source, *hit, 1.0e5)
    plant_se(source, *quiet, 70_000.0)
    return source, [hit, quiet]


def _states(release: Path, cells: list) -> list[int]:
    store = open_store(release)
    completed = store.manifest.completion_state.value == "reference_completed"
    grid = DenseGridReader.open(
        store.arrays(), store.manifest.encoding, requires_mask=completed
    )
    rows, cols = (np.asarray(axis, dtype=np.int64) for axis in zip(*cells, strict=True))
    found = grid.inspect(Cells.pairs(rows, cols), expect_spaces=grid.spaces)
    return [int(state) for state in found.state], found.se


def _count(release: Path) -> dict[str, str]:
    return {
        row["analysis_index"]: row.get("n_missing_se_out_of_range", "<absent>")
        for row in read_analyses(release / "analyses.tsv").rows
    }


def _missing_counted(release: Path) -> int:
    """Every `completion_quality` row's `n_missing`, summed."""
    from opengwasdb.index.release_index import ReleaseIndex

    with ReleaseIndex(release) as index:
        return sum(int(row[3]) for row in index.completion_quality())


def _hits(release: Path) -> set[tuple[int, int]]:
    q = query_store(release)
    try:
        found = q.top_hits(threshold=5e-4)
        return set(
            zip(found["variant_index"].tolist(), found["analysis_index"].tolist(), strict=True)
        )
    finally:
        q.close()


def test_an_unlifted_0_2_0_release_is_masked_counted_and_named(sources, tmp_path):
    """The round trip, on the completed release: an observed one is converted by
    `lifted` and `rounded`."""
    source, cells = _legacy(sources, tmp_path, "dense_completed")
    states, se = _states(source, cells)
    assert states == [State.OBSERVED, State.OBSERVED] and (se > 65_504).all(), "planted"
    assert cells[0] in _hits(source) and cells[1] not in _hits(source)
    assert set(_count(source).values()) == {"<absent>"}
    rows = list(iter_variant_records(source / "variants.tsv.gz"))
    assert rows and all(r.source_alid is None for r in rows), "every source row is blank"
    before = _files(source)

    destination = rewrite_release(source, tmp_path / "converted", legacy=UNLIFTED)

    assert _files(source) == before, "the conversion wrote its source"
    manifest = json.loads((destination / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["format_version"] == "0.3.0"
    record = manifest["provenance"]["converted_from"]
    assert record["source_format_version"] == "0.2.0"
    assert record["deviations"] == ["variant_table.indel_order"]
    assert "se_exceptions_rounded" not in record, "its exceptions hold their own values"
    assert (record["lifted"], record["se_out_of_range_masked"]) == (False, 2)
    assert manifest["provenance"]["format_rewrite"]["steps"][:2] == [
        "se_out_of_range", "own_source_alid",
    ]
    assert _states(destination, cells)[0] == [State.MISSING, State.MISSING]
    counted = {str(c): str(sum(1 for _, a in cells if a == c)) for c in range(2)}
    assert _count(destination) == counted
    assert _hits(destination) == _hits(source) - {cells[0]}
    hit_column = {r["analysis_index"]: r["n_hits_5e4"] for r in read_analyses(
        destination / "analyses.tsv").rows}
    assert int(hit_column[str(cells[0][1])]) == int({r["analysis_index"]: r["n_hits_5e4"] for r in
        read_analyses(source / "analyses.tsv").rows}[str(cells[0][1])]) - 1
    sidecar = SourceAlidSidecar.open(destination)
    assert sidecar is not None and set(np.asarray(sidecar.state).tolist()) == {1}
    assert _missing_counted(destination) == _missing_counted(source) + 2
    q = query_store(destination)
    try:
        assert all(row["source_alid"] == row["alid"] for row in q.variants_table().values())
    finally:
        q.close()
    result = validate_store(destination)
    assert result.ok, result.errors


@pytest.fixture(scope="module")
def lifted(sources: dict[str, Path], tmp_path_factory: pytest.TempPathFactory) -> Path:
    """`dense_observed` as a 0.2.0 release, converted `--lifted` once for the module.
    Never written to: copy it to change it."""
    root = tmp_path_factory.mktemp("lifted")
    source, _cells = _legacy(sources, root, "dense_observed")
    return rewrite_release(source, root / "converted", legacy=LIFTED)


def test_a_converted_release_fails_every_other_rule_as_before(lifted, tmp_path):
    destination = Path(shutil.copytree(lifted, tmp_path / "converted"))
    table = read_analyses(destination / "analyses.tsv")
    lines = (destination / "analyses.tsv").read_text(encoding="utf-8").splitlines()
    column = table.fieldnames.index("n_missing_se_out_of_range")
    blanked = [
        "\t".join(v if i != column or n == 0 else "" for i, v in enumerate(line.split("\t")))
        for n, line in enumerate(lines)
    ]
    (destination / "analyses.tsv").write_text("\n".join(blanked) + "\n", encoding="utf-8")

    result = validate_store(destination)

    assert "analyses.se_out_of_range_count" in result.failed()


def test_without_the_recorded_deviation_the_same_release_fails(lifted, tmp_path):
    """The warning is the record's, not the conversion's: drop the rule from
    `deviations` and the lifted release fails it again."""
    destination = Path(shutil.copytree(lifted, tmp_path / "converted"))
    path = destination / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["provenance"]["converted_from"]["deviations"] = ["variant_table.indel_order"]
    path.write_text(json.dumps(manifest), encoding="utf-8")

    assert validate_store(destination).failed() == {"variant_table.source_alid"}


def _skip_last_cell(monkeypatch: pytest.MonkeyPatch) -> None:
    from opengwasdb.store import legacy_masking

    real = legacy_masking.mask_cells

    def all_but_last(group, positions, *args):
        real(group, positions[:-1], *args)

    monkeypatch.setattr(legacy_masking, "mask_cells", all_but_last)


def test_the_proof_refuses_a_conversion_that_masks_one_cell_too_few(
    sources, tmp_path, monkeypatch
):
    source, _cells = _legacy(sources, tmp_path, "dense_completed")
    _skip_last_cell(monkeypatch)

    with pytest.raises(RewriteVerificationError) as refused:
        rewrite_release(source, tmp_path / "converted", legacy=UNLIFTED)

    assert any(d.startswith("shapes/") for d in refused.value.differences)
    assert not (tmp_path / "converted").exists()


def test_a_subset_holding_a_masked_cell_answers_it_missing(sources, tmp_path):
    staged = Path(shutil.copytree(sources["dense_completed"], tmp_path / "with-subset"))
    _with_subset(staged, tmp_path)
    source = as_0_2_0(Path(shutil.copytree(staged, tmp_path / "source")))
    plant_se(source, 0, 0, 1.0e5)

    destination = rewrite_release(source, tmp_path / "converted", legacy=UNLIFTED)

    q = query_store(destination)
    try:
        answered = q.analysis(q.analyses_table()[0]["analysis_id"], indexed_subset="hm3")
    finally:
        q.close()
    assert 0 not in answered["variant_index"].tolist()
    result = validate_store(destination)
    assert result.ok, result.errors


def test_a_0_2_0_dense_release_is_refused_without_the_flag(sources, tmp_path):
    source, _cells = _legacy(sources, tmp_path, "dense_observed")
    with pytest.raises(RewriteError, match="--convert-legacy"):
        rewrite_release(source, tmp_path / "converted")
    assert not (tmp_path / "converted").exists()


def test_a_0_2_3_release_is_refused_with_the_flag(sources, tmp_path):
    with pytest.raises(RewriteError, match="without --convert-legacy"):
        rewrite_release(sources["dense_observed"], tmp_path / "converted", legacy=UNLIFTED)


def test_a_legacy_release_not_dense_is_refused(sources, tmp_path):
    source = Path(shutil.copytree(sources["hybrid_completed"], tmp_path / "source"))
    for manifest in source.rglob("manifest.json"):
        manifest.write_text(
            manifest.read_text(encoding="utf-8").replace('"0.2.3"', '"0.2.0"'), "utf-8"
        )
    with pytest.raises(RewriteError, match="only a Dense release"):
        rewrite_release(source, tmp_path / "converted", legacy=UNLIFTED)


def test_an_imputed_cell_above_the_bound_is_refused(sources, tmp_path):
    source = as_0_2_0(Path(shutil.copytree(sources["dense_completed"], tmp_path / "source")))
    q = query_store(source)
    try:
        found = q.range_phewas("1", 1, 10**9)
        imputed = found["association_status"] == "imputed"
        assert imputed.any(), "the fixture must hold an imputed cell"
        row, col = (int(found[k][imputed][0]) for k in ("variant_index", "analysis_index"))
    finally:
        q.close()
    plant_se(source, row, col, 1.0e5)

    with pytest.raises(RewriteError, match="imputed cell"):
        rewrite_release(source, tmp_path / "converted", legacy=UNLIFTED)


def test_an_unlifted_conversion_of_a_table_naming_another_alid_is_refused(sources, tmp_path):
    from opengwasdb.variants.axis import rewrite_source_alid_column

    source = as_0_2_0(Path(shutil.copytree(sources["dense_observed"], tmp_path / "source")))
    rewrite_source_alid_column(source, lambda row, alid, held: "1:1:C:T" if row == 5 else None)
    write_variant_offsets(source)

    with pytest.raises(RewriteError, match="converted with --lifted"):
        rewrite_release(source, tmp_path / "converted", legacy=UNLIFTED)
    assert not (tmp_path / "converted").exists()


def test_the_cli_needs_a_lift_answer_and_only_with_the_flag(sources, tmp_path):
    """The flags are checked before the release is read: no conversion runs."""
    runner = CliRunner()
    args = ["rewrite-release", str(sources["dense_observed"]), str(tmp_path / "converted")]

    asked = runner.invoke(app, [*args, "--convert-legacy"])
    assert asked.exit_code == 2 and "--lifted or --not-lifted" in asked.output
    stray = runner.invoke(app, [*args, "--lifted"])
    assert stray.exit_code == 2 and "for --convert-legacy only" in stray.output
    assert not (tmp_path / "converted").exists()


def test_the_range_question_is_bounded_by_variants_and_by_cells():
    """A large release's range PheWAS is cut to `RANGE_ROWS_ASKED` variants and to
    `RANGE_CELLS_ASKED` cells; a small one is asked over its whole span (#492)."""
    from ogquery import digests as query_digests  # the owner of the private `_range_last` (#475)

    records = [{"chromosome": "1", "position": p} for p in range(1, 30_001)]
    records.append({"chromosome": "2", "position": 25_000})
    assert query_digests._range_last(records[:500] + records[-1:], 2)["position"] == 25_000
    assert query_digests._range_last(records, 2)["position"] == 10_000
    assert query_digests._range_last(records, 2_514)["position"] == 2_500_000 // 2_514
    assert query_digests._range_last(records, 241)["position"] == 10_000, "OGS-00015's"


ROUNDED = "side_tables.se_exceptions_rounded"


@pytest.fixture(scope="module")
def rounded(sources: dict[str, Path], tmp_path_factory: pytest.TempPathFactory):
    """`dense_observed` as a 0.2.0 release whose every SE is an exception rounded to
    `float16` (#355), two of them above 65,504, converted `--not-lifted` once. Never
    written to: copy it to change it."""
    root = tmp_path_factory.mktemp("rounded")
    source = as_0_2_0(Path(shutil.copytree(sources["dense_observed"], root / "source")))
    n_exceptions = round_se_exceptions(source)
    hit = a_top_hit(source)
    plant_se(source, *hit, 1.0e5)
    plant_se(source, *_quiet_cell(source, hit), 70_000.0)
    return source, n_exceptions, rewrite_release(source, root / "converted", legacy=UNLIFTED)


def test_a_rounded_se_exception_table_is_recorded_and_warns(rounded):
    source, n_exceptions, destination = rounded
    assert n_exceptions >= 1_000, "the rule judges a table of 1,000 exceptions or more"
    assert validate_store(source).warnings, "the 0.2.0 source is warned"
    assert any(ROUNDED in w or "rounded to float16" in w for w in validate_store(source).warnings)

    record = json.loads((destination / "manifest.json").read_text(encoding="utf-8"))[
        "provenance"]["converted_from"]
    assert record["deviations"] == ["variant_table.indel_order", ROUNDED]
    assert (record["se_exceptions_rounded"], record["se_exceptions"]) == (
        n_exceptions - 2, n_exceptions - 2,
    ), "every exception but the two masked is a float16 value"
    result = validate_store(destination)
    assert result.ok, result.errors
    warned = {f.rule for f in result.findings if f.severity is Severity.WARNING}
    assert warned == {ROUNDED, "eaf_orientation.unverified"}, warned
    (finding,) = [f for f in result.findings if f.rule == ROUNDED]
    assert "--convert-legacy" in finding.message and "rebuild the release" in finding.message


def test_a_converted_release_not_listing_the_rounding_fails_it(rounded, tmp_path):
    _source, _n, converted = rounded
    destination = Path(shutil.copytree(converted, tmp_path / "converted"))
    path = destination / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["provenance"]["converted_from"]["deviations"] = ["variant_table.indel_order"]
    path.write_text(json.dumps(manifest), encoding="utf-8")

    assert validate_store(destination).failed() == {ROUNDED}


def test_the_downgrade_takes_only_the_conversions_rules(lifted, tmp_path):
    """The review's forge: blank `n_missing_se_out_of_range` and list the rule that
    catches it. The rule is not lowered, and `manifest.converted_from` fails the list."""
    destination = Path(shutil.copytree(lifted, tmp_path / "converted"))
    table = read_analyses(destination / "analyses.tsv")
    column = table.fieldnames.index("n_missing_se_out_of_range")
    lines = (destination / "analyses.tsv").read_text(encoding="utf-8").splitlines()
    (destination / "analyses.tsv").write_text("\n".join(
        "\t".join(v if i != column or n == 0 else "" for i, v in enumerate(line.split("\t")))
        for n, line in enumerate(lines)
    ) + "\n", encoding="utf-8")
    path = destination / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["provenance"]["converted_from"]["deviations"].append("analyses.se_out_of_range_count")
    path.write_text(json.dumps(manifest), encoding="utf-8")

    result = validate_store(destination)

    assert result.failed() == {"analyses.se_out_of_range_count", "manifest.converted_from"}
    assert any("which no conversion records" in e for e in result.errors)


def test_a_completed_release_without_on_panel_is_refused_not_counted_off_panel(
    sources, tmp_path
):
    source, _cells = _legacy(sources, tmp_path, "dense_completed")
    shutil.rmtree(source / "data.zarr" / "on_panel")

    with pytest.raises(RewriteError, match="no on_panel"):
        rewrite_release(source, tmp_path / "converted", legacy=UNLIFTED)
    assert not (tmp_path / "converted").exists()


LIFTED_CONTIG = "variant_table.lifted_contig"


def _edit_record(release: Path, tmp_path: Path, edit) -> Path:
    destination = Path(shutil.copytree(release, tmp_path / "converted"))
    path = destination / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    edit(manifest["provenance"]["converted_from"])
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return destination


def test_the_deviation_recorded_on_an_unlifted_release_is_refused(rounded, tmp_path):
    """`rounded` is converted `--not-lifted`: a lifted-contig deviation is forged on it."""
    _source, _n, converted = rounded

    def forge(record: dict) -> None:
        record["deviations"].append(LIFTED_CONTIG)
        record["lifted_contig_unjudged"] = 3

    result = validate_store(_edit_record(converted, tmp_path, forge))

    assert result.failed() == {"manifest.converted_from"}
    assert any("does not say the release was lifted" in e for e in result.errors), result.errors


