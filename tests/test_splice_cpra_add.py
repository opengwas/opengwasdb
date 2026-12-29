"""CPRA splice through the same Build and Completion entry points as the Registry."""

import json
import os
import shutil
from pathlib import Path
from typing import Any

import pytest
from ogquery.cpra_query import RsidAliasWarning
from ogquery.genome import ByteGenome
from ogquery.release import open_release
from typer.testing import CliRunner

from opengwasdb.cli.main import app
from opengwasdb.model.digests import compute_file_sha256
from opengwasdb.store.fingerprint import release_fingerprint
from opengwasdb.variants.dbsnp_build import cpra_dbsnp_identity, dbsnp_input_paths
from tests.cli_output import normalize_cli_output
from tests.cpra_genome import contig
from tests.cpra_hybrid_cases import _HEADER, _VCF, _row
from tests.dbsnp_writer_fixtures import dbsnp_writer_table, primary_genome
from tests.pass2_fixtures import write_vcf
from tests.splice_releases import answer_proof_stood_down, scores_of
from tests.test_cpra_completion import _project_on_the_first_eigenvector
from tests.test_cpra_panel_completion import _digest, native_panel


def _cli(*args: str) -> str:
    result = CliRunner().invoke(app, list(args))
    assert result.exit_code == 0, (result.output, result.exception)
    return result.stdout


def _source_record(
    source: Path, reference: Path, dbsnp: Path, output: Path, *, panel: Path | None = None,
) -> Path:
    """The attestation an Increment of `source` is built with (ADR 0112 §11); `panel` the
    reference panel `source` was built with, if one."""
    manifest = open_release(source).manifest
    provenance = manifest.provenance
    output.write_text(json.dumps({
        "format_version": manifest.format_version,
        "store_id": manifest.store_id,
        "release_id": manifest.release_id,
        "source_fingerprint": release_fingerprint(source),
        "cpra_normal_form": manifest.cpra_normal_form_entry,
        "dbsnp": cpra_dbsnp_identity(provenance["dbsnp"]),
        "dbsnp_inputs": {key: compute_file_sha256(path)
                        for key, path in dbsnp_input_paths(dbsnp).items()},
        "source_assembly": "GRCh38",
        "variant_reference_sha256": compute_file_sha256(reference),
        "reference_panel_sha256": None if panel is None else compute_file_sha256(panel),
        "ld_panel_digest": provenance["completion"]["ld_panel_digest"],
        "attested_by": "fixture",
        "evidence": {"fixture": "native CPRA add"},
    }))
    return output


def _spy_hashing(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Every path any hashing owner is asked to hash while ``monkeypatch`` holds (#536): the
    dbSNP table's data files must never appear, only its provenance."""
    from opengwasdb.completion import naming
    from opengwasdb.layouts.hybrid import build as hybrid_build
    from opengwasdb.layouts.hybrid import checkpoint as hybrid_checkpoint
    from opengwasdb.splice import cpra as splice_cpra
    from opengwasdb.variants import dbsnp_build

    seen: list[str] = []
    for owner, name in (
        (dbsnp_build, "compute_file_sha256"), (splice_cpra, "compute_file_sha256"),
        (naming, "compute_file_sha256"), (hybrid_build, "input_identity"),
        (hybrid_checkpoint, "input_identity"),
    ):
        real = getattr(owner, name, None)
        if real is None:  # the owner no longer hashes at all
            continue

        def wrapped(path: str | Path, *args: object, _real: Any = real) -> object:
            seen.append(str(path))
            return _real(path, *args)

        monkeypatch.setattr(owner, name, wrapped)
    return seen


@pytest.fixture
def hashed_files(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """What is hashed while a test runs (`_spy_hashing`); `_seed` records its own build's."""
    return _spy_hashing(monkeypatch)


#: Where `_seed` records what its builds hashed, relative to its directory where they can be.
SEED_HASHED = "seed-hashed-files.json"


@pytest.fixture
def completed_pair(_seed: Path, tmp_path: Path) -> tuple[Path, Path, Path, list[str]]:
    """A private copy, at `tmp_path`, of `_seed`'s directory: SOURCE, the Increment, the
    attestation and the reference pair."""
    shutil.copytree(_seed, tmp_path, dirs_exist_ok=True)
    references = ["--byte-genome", str(tmp_path / "genome"),
                  "--dbsnp", str(tmp_path / "dbsnp" / "table")]
    return tmp_path / "source", tmp_path / "increment", tmp_path / "source.json", references


@pytest.fixture(scope="module")
def _seed(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A completed CPRA SOURCE of four Analyses and a completed Increment of one, built
    once for the module through the Registry's commands, against a CPRA-native panel."""
    tmp_path = tmp_path_factory.mktemp("cpra-add")
    with pytest.MonkeyPatch.context() as patched:
        hashed = _spy_hashing(patched)
        _build_seed(tmp_path)
    (tmp_path / SEED_HASHED).write_text(json.dumps([
        str(Path(p).relative_to(tmp_path)) if Path(p).is_relative_to(tmp_path) else p
        for p in hashed
    ]), encoding="utf-8")
    return tmp_path


@pytest.fixture(scope="module")
def _pre587_seed(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """`_seed`'s releases, but SOURCE's `base-0` keeps per-variant N (11,000 and 12,000 by
    turns, its `sample_size` 10,000), and SOURCE is completed as before #587's ruling (`45ea0397`,
    OGS-00011's SOURCE): its reference N each Analysis's `sample_size`, and no
    `completion_reference_n` column. The Increment is completed as now, recording one."""
    tmp_path = tmp_path_factory.mktemp("cpra-add-pre587")
    _build_seed(tmp_path, base_0_n="12000", before_587=True)
    return tmp_path


@pytest.fixture
def pre587_pair(_pre587_seed: Path, tmp_path: Path) -> tuple[Path, Path, Path, list[str]]:
    """A private copy of `_pre587_seed`'s directory, as `completed_pair` is of `_seed`'s."""
    shutil.copytree(_pre587_seed, tmp_path, dirs_exist_ok=True)
    references = ["--byte-genome", str(tmp_path / "genome"),
                  "--dbsnp", str(tmp_path / "dbsnp" / "table")]
    return tmp_path / "source", tmp_path / "increment", tmp_path / "source.json", references


def _completed_before_587(patch: pytest.MonkeyPatch) -> None:
    """Complete as before #587's ruling: each Analysis's reference N its `sample_size`, the
    largest stored N ignored, and no `completion_reference_n` recorded."""
    from opengwasdb.completion import block, r2_score
    from opengwasdb.layouts.dense import complete as dense_complete
    from opengwasdb.layouts.ragged import complete as ragged_complete

    def by_sample_size(analyses: Any, largest: Any = None) -> Any:
        return r2_score.reference_sample_sizes(analyses)

    patch.setattr(block, "reference_sample_sizes", by_sample_size)
    for module in (dense_complete, ragged_complete):
        patch.setattr(module, "reference_n_text", lambda *_args: None)


def _build_seed(tmp_path: Path, *, base_0_n: str | None = None,
                before_587: bool = False) -> None:
    genome = primary_genome(tmp_path / "genome")
    dbsnp = dbsnp_writer_table(tmp_path / "dbsnp", genome)
    panel = native_panel(tmp_path / "ld-panel", _digest(genome))
    sequence = contig()
    common = [("1", pos, sequence[pos - 1], "A" if sequence[pos - 1] != "A" else "C",
               0.38, 0.1, 0.1 + 0.02 * (pos % 35)) for pos in range(101_000, 101_520)]
    common.append(("1", 100_003, "T", "C", 0.5, 0.1, 0.2))
    inc_vcf = write_vcf(tmp_path / "increment.vcf", sorted([
        *common,
        ("1", 100_013, "C", "T", -0.9, 0.1, 0.4),
        ("1", 100_023, "C", "T", 0.2, 0.1, 0.3),  # The Byte Genome's REF here is G.
    ], key=lambda row: row[1]))
    # Two more of the panel's rows, so every source Analysis has tags and completion imputes
    # its other two: scored cells for the add to carry (#562).
    tags = [("1", 100_004, "CA", "C", 0.3, 0.1, 0.3), ("1", 100_011, "C", "T", 0.4, 0.1, 0.7)]
    source_rows = sorted([*common, *tags], key=lambda row: row[1])
    bad_source_rows = [
        ("1", 100_023, "C", "T", 0.2, 0.1, 0.3),
        ("1", 100_024, "C", "T", 0.2, 0.1, 0.3),
    ]
    def rows_of(i: int) -> list[Any]:
        return [(chrom, pos, ref, alt, effect, se, af + i * 0.002)
                for chrom, pos, ref, alt, effect, se, af in sorted(
                    source_rows + (bad_source_rows if i == 1 else []), key=lambda row: row[1])]

    sources = [
        write_vcf(tmp_path / f"base-{i}.vcf", rows_of(i), sample_sizes=(
            [base_0_n if k % 2 else "11000" for k in range(len(rows_of(i)))]
            if i == 0 and base_0_n is not None else None))
        for i in range(4)
    ]
    source_input = tmp_path / "source.tsv"
    source_input.write_text(
        _HEADER + "".join(_row(f"base-{i}", path, _VCF) for i, path in enumerate(sources)),
        encoding="utf-8",
    )
    inc_input = tmp_path / "increment.tsv"
    inc_input.write_text(_HEADER + _row("added", inc_vcf, _VCF), encoding="utf-8")
    axis = tmp_path / "axis.tsv.gz"
    reference = ["--byte-genome", str(genome), "--dbsnp", str(dbsnp)]
    _cli("extract-variant-reference", str(source_input), "--output-path", str(axis), *reference)
    build = [*reference, "--variant-reference", str(axis), "--store-id", "fixture"]
    complete = [*reference, "--ld-panel", str(panel), "--min-cor", "0"]
    source = tmp_path / "source"
    observed = tmp_path / "source.observed"
    _cli("build-hybrid", str(source_input), str(observed), *build, "--release-id", "base-observed",
         "--admission-record", str(tmp_path / "base-admission"))
    with pytest.MonkeyPatch.context() as patch:
        _project_on_the_first_eigenvector(patch)  # the fit's own projection, so it imputes
        if before_587:
            _completed_before_587(patch)
        _cli("complete-hybrid", str(observed), str(source), *complete,
             "--release-id", "base-complete")
    record = _source_record(source, axis, dbsnp, tmp_path / "source.json")
    observed_inc = tmp_path / "increment.observed"
    increment = tmp_path / "increment"
    _cli("build-hybrid", str(inc_input), str(observed_inc), *build, "--release-id", "inc-observed",
         "--admission-record", str(tmp_path / "inc-admission"), "--increment-of", str(source),
         "--source-record", str(record), "--checkpoint")
    with pytest.MonkeyPatch.context() as patch:
        _project_on_the_first_eigenvector(patch)
        _cli("complete-hybrid", str(observed_inc), str(increment), *complete,
             "--release-id", "inc-complete", "--increment-of", str(source))
    assert (record, reference) == (tmp_path / "source.json", [
        "--byte-genome", str(genome), "--dbsnp", str(tmp_path / "dbsnp" / "table")])


def test_native_cpra_add_writes_signed_overflow_and_proves_both_inputs(
    completed_pair: tuple[Path, Path, Path, list[str]], tmp_path: Path,
    hashed_files: list[str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, increment, record, references = completed_pair
    original = release_fingerprint(source), release_fingerprint(increment)
    kept_scores = scores_of(source, ["base-0", "base-1"])
    destination = tmp_path / "spliced"
    cpra = "1:100013:C:T"
    with open_release(source).query() as query:
        assert not query.variants([cpra])
        held = query.lookup(["1:100003:T:C"], ["base-0"])
        assert held.count == 1
    args = ["splice-release", str(source), str(destination), "--add", str(increment), *references,
            "--source-record", str(record)]
    plan = json.loads(_cli(*args, "--plan"))
    assert plan["variants_added"] == [cpra]
    assert not destination.exists()

    unions = _spied_unions(monkeypatch)
    genome_hashes = _spied_genome_hashes(monkeypatch, Path(references[1]))
    for mode in ([], ["--prove-only"]):
        unions.clear()
        genome_hashes.clear()
        receipt = json.loads(_cli(*args, *mode))
        # The plan merges the CPRA union once a run; the axis writer and the names proof
        # take the plan's, never merging it again (#599).
        assert len(unions) == 1, (mode, unions)
        # The splice hashes the Byte Genome's bytes once a run, verifying it; its stamp
        # stands for that hash after, to the last check (#599: three 3.1 GB hashes a
        # splice). `validate` verifies the genome it is handed for itself.
        assert genome_hashes == ["verify", "validate"], (mode, genome_hashes)
        proof = receipt["proof"]["answer_proof"]
        assert proof["differences"] == proof["added"]["differences"] == 0
        assert proof["added"]["new_alids_asked"] == 1
        assert receipt["validate"]["ok"]
    assert original == (release_fingerprint(source), release_fingerprint(increment))
    # #536: the Increment build, its checkpoint, both completions, the full splice and its
    # proof read the table through the recorded receipt: no data file is ever hashed. The
    # builds ran once for the module, and `_seed` recorded what they hashed.
    table = Path(references[3])
    seeded = json.loads((table.parents[1] / SEED_HASHED).read_text(encoding="utf-8"))
    assert seeded and hashed_files, "the spies saw the Byte Genome and the other inputs hashed"
    hashed = [*hashed_files, *(str(table.parents[1] / path) for path in seeded)]
    assert {Path(p).name for p in hashed if Path(p).is_relative_to(table)} <= {
        "provenance.json"
    }, hashed
    release = open_release(destination)
    source_dropped = open_release(source).manifest.provenance["admission"]["dropped"]
    increment_dropped = open_release(increment).manifest.provenance["admission"]["dropped"]
    assert source_dropped["ref_mismatch"] == 2 and increment_dropped["ref_mismatch"] == 1
    expected_dropped = {reason: count + increment_dropped[reason]
                        for reason, count in source_dropped.items()}
    for component in (release, release.dense_component()):
        assert component.manifest.provenance["admission"]["dropped"] == expected_dropped
    lineage = release.manifest.provenance["lineage"][-1]
    assert (lineage["source_fingerprint"], lineage["increment_fingerprint"]) == original
    with release.query() as query:
        with pytest.warns(RsidAliasWarning):
            assert [(row["cpra"], row["rsid"]) for row in query.variants(["rs101"]).values()] == [
                (cpra, "rs14"),
            ]
        added = query.lookup([cpra], ["added"])
        assert added.count == 1
        assert added["z"].tolist() == pytest.approx([-9.0], abs=0.01)
        kept = query.lookup(["1:100003:T:C"], ["base-0"])
        assert kept["z"].tolist() == held["z"].tolist()
        assert kept["eaf"].tolist() == held["eaf"].tolist()
    # Splicing an Analysis in leaves every remaining cell its status, score and effective N.
    assert scores_of(destination, ["base-0", "base-1"]) == kept_scores

    payload = table / "snv_rsid.npy"
    stat = payload.stat()
    os.utime(payload, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    # These three are refused at the shared preflight; the next block moves the file after it.
    for mode in (["--plan"], ["--prove-only"], []):
        elsewhere = [*args[:2], str(tmp_path / "refused"), *args[3:]]
        refused = CliRunner().invoke(app, [*elsewhere, *mode])
        assert refused.exit_code == 1 and "snv_rsid.npy mtime_ns is" in refused.output, mode
    os.utime(payload, ns=(stat.st_atime_ns, stat.st_mtime_ns))

    # A consumed file changing after preflight, before the publication or proof check.
    from opengwasdb.splice.cpra import CpraSpliceReferences

    check = CpraSpliceReferences.require_unchanged

    def moved_then_checked(self: CpraSpliceReferences) -> None:
        os.utime(payload, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
        check(self)

    with monkeypatch.context() as patch:
        patch.setattr(CpraSpliceReferences, "require_unchanged", moved_then_checked)
        for mode in ([], ["--prove-only"]):
            late = str(tmp_path / "late") if not mode else str(destination)
            attempt = CliRunner().invoke(app, [*args[:2], late, *args[3:], *mode])
            assert attempt.exit_code == 1 and "snv_rsid.npy" in attempt.output, (mode, attempt)
            assert mode or not (tmp_path / "late").exists()
            os.utime(payload, ns=(stat.st_atime_ns, stat.st_mtime_ns))

    _prove_refuses_tampering(args, increment, destination)


def test_the_union_names_each_row_once_and_refuses_what_the_record_loop_refused() -> None:
    """The CPRA union merged a window at a time (#599) keeps the record loop's rules: a
    fresh row takes its input's CPRA and `source_cpra`; a row both inputs hold takes the
    Increment's `source_cpra` where SOURCE held none, a change, in Increment row order;
    a row named two ways, or given two `source_cpra`s, is refused."""
    import numpy as np

    from opengwasdb.splice.cpra import _merge_window
    from opengwasdb.variants.dbsnp import DbsnpError

    def union() -> tuple[Any, Any, list[dict[str, str | None]]]:
        keys = np.full(4, None, dtype=object)
        origins = np.full(4, None, dtype=object)
        changes: list[dict[str, str | None]] = []
        _merge_window(keys, origins, changes, np.array([0, 1, 2]),
                      np.array(["1:1:A:C", "1:2:A:G", "1:3:C:T"], dtype=object),
                      np.array([None, "1:20:A:G", None], dtype=object))
        return keys, origins, changes

    keys, origins, changes = union()
    _merge_window(keys, origins, changes, np.array([3, 2, 0, 1]),
                  np.array(["1:4:G:T", "1:3:C:T", "1:1:A:C", "1:2:A:G"], dtype=object),
                  np.array([None, "1:30:C:T", "1:10:A:C", None], dtype=object))
    assert keys.tolist() == ["1:1:A:C", "1:2:A:G", "1:3:C:T", "1:4:G:T"]
    assert origins.tolist() == ["1:10:A:C", "1:20:A:G", "1:30:C:T", None]
    assert [c["alid"] for c in changes] == ["1:3:C:T", "1:1:A:C"]
    assert changes[0] == {"alid": "1:3:C:T", "field": "source_cpra", "before": None,
                          "after": "1:30:C:T"}
    keys, origins, changes = union()
    with pytest.raises(DbsnpError, match="union row 1 maps both 1:2:A:G and 1:2:A:T"):
        _merge_window(keys, origins, changes, np.array([1]),
                      np.array(["1:2:A:T"], dtype=object), np.array([None], dtype=object))
    keys, origins, changes = union()
    with pytest.raises(DbsnpError, match="1:2:A:G: SOURCE and Increment hold conflicting "
                       "source_cpra values '1:20:A:G' and '1:21:A:G'"):
        _merge_window(keys, origins, changes, np.array([1]),
                      np.array(["1:2:A:G"], dtype=object), np.array(["1:21:A:G"], dtype=object))


def test_the_union_s_none_masks_never_build_a_python_list() -> None:
    """The masks over the 49.9M-row CPRA axis (`is_none`: the union's, the merge's and the
    names proof's) are numpy, never a Python list of the axis (#599 fix round 1)."""
    import numpy as np

    from opengwasdb.splice.cpra import is_none

    class Unlisted(np.ndarray):
        def tolist(self) -> Any:  # a Python list of the axis is the cost being refused
            raise AssertionError("is_none built a Python list")

    values = np.array([[None, "1:1:A:C"], ["1:2:A:G", None]], dtype=object).view(Unlisted)
    assert np.asarray(is_none(values)).tolist() == [[True, False], [False, True]]
    assert not is_none(np.array(["", "None", 0], dtype=object)).any()


def _spied_unions(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Each CPRA union merged (`splice.cpra.cpra_union_rows`), wherever it is called from."""
    from opengwasdb.splice import cpra as splice_cpra
    from opengwasdb.splice import proof as splice_proof
    from opengwasdb.splice import release as splice

    merged: list[str] = []
    real = splice_cpra.cpra_union_rows

    def spied(*args: Any, **kwargs: Any) -> Any:
        merged.append(str(args[0]))
        return real(*args, **kwargs)

    for module in (splice, splice_cpra, splice_proof):
        if hasattr(module, "cpra_union_rows"):
            monkeypatch.setattr(module, "cpra_union_rows", spied)
    return merged


def _spied_genome_hashes(monkeypatch: pytest.MonkeyPatch, genome: Path) -> list[str]:
    """Each hash of the Byte Genome's bytes while ``monkeypatch`` holds: a verification
    (`ByteGenome`'s own pass; "validate" where `validate` asks it), or a whole-file
    SHA-256 of it by the splice ("sha256")."""
    import traceback

    from ogquery.genome import ByteGenome

    from opengwasdb.splice import cpra as splice_cpra

    seen: list[str] = []
    real_compute, real_sha = ByteGenome._compute, splice_cpra.compute_file_sha256

    def compute(self: Any) -> Any:
        if getattr(self, "_computed", None) is None:
            callers = [frame.filename for frame in traceback.extract_stack()]
            seen.append("validate" if any(f.endswith("store/convert.py") for f in callers)
                        else "verify")
        return real_compute(self)

    def sha(path: str | Path, *args: object) -> object:
        if Path(path).resolve() == genome.resolve():
            seen.append("sha256")
        return real_sha(path, *args)

    monkeypatch.setattr(ByteGenome, "_compute", compute)
    monkeypatch.setattr(splice_cpra, "compute_file_sha256", sha)
    return seen


def _prove_refuses_tampering(args: list[str], increment: Path, destination: Path) -> None:
    manifest_path = increment / "manifest.json"
    original = manifest_path.read_text()
    manifest = json.loads(original)
    manifest["provenance"]["fixture_note"] = "changed after writing the splice"
    manifest_path.write_text(json.dumps(manifest))
    changed_increment = CliRunner().invoke(app, [*args, "--prove-only"])
    assert changed_increment.exit_code == 1
    assert "increment_fingerprint differ" in changed_increment.output
    manifest_path.write_text(original)

    for component in (destination, destination / "dense"):
        path = component / "manifest.json"
        data = json.loads(path.read_text())
        data["provenance"]["admission"]["dropped"]["ref_mismatch"] = 0
        path.write_text(json.dumps(data))
    changed_totals = CliRunner().invoke(app, [*args, "--prove-only"])
    assert changed_totals.exit_code == 1
    assert "per-Analysis Admission counts differ from totals" in changed_totals.output


def test_an_attested_axis_digest_is_held_to_sources_recorded_one(
    completed_pair: tuple[Path, Path, Path, list[str]], tmp_path: Path,
) -> None:
    """SOURCE's build recorded its Variant Reference's SHA-256 (ADR 0112 §3), so an
    attestation giving another is refused before the Increment build reads a source."""
    source, _increment, record, references = completed_pair
    recorded = open_release(source).manifest.provenance["build_inputs"]
    attested = json.loads(record.read_text())
    assert recorded["variant_reference_sha256"] == attested["variant_reference_sha256"]
    wrong = tmp_path / "wrong.json"
    wrong.write_text(json.dumps({**attested, "variant_reference_sha256": "0" * 64}))
    output = tmp_path / "refused.observed"
    result = CliRunner().invoke(app, [
        "build-hybrid", str(tmp_path / "increment.tsv"), str(output), *references,
        "--variant-reference", str(tmp_path / "axis.tsv.gz"), "--store-id", "fixture",
        "--release-id", "refused", "--admission-record", str(tmp_path / "refused-admission"),
        "--increment-of", str(source), "--source-record", str(wrong),
    ])
    assert result.exit_code != 0
    # Rich boxes and wraps the usage error at the console's width, with colour on a CI
    # terminal: the diagnostic is matched with ANSI and box framing collapsed.
    diagnostic = "CPRA --source-record variant_reference_sha256 differs from SOURCE's build_inputs"
    assert diagnostic in normalize_cli_output(result.output)
    assert not output.exists()


@pytest.mark.parametrize("linked", ["panel", "ancestry"])
def test_an_increment_completes_against_the_panel_its_preflight_gated(
    completed_pair: tuple[Path, Path, Path, list[str]], tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch, linked: str,
) -> None:
    """SOURCE's native panel is named through a link, at the panel's root or at its ancestry,
    which is pointed at another valid native panel on the same genome once the Increment's
    preflight has gated the first against SOURCE's digest. The Dense Component reads only the
    files of the panel the preflight gated: through the root's link, which the gate resolved, it
    completes against them and records SOURCE's digest; through the ancestry's, where they are
    gone, it is refused. No file of the other panel is opened either way."""
    from opengwasdb.completion import ld_panel
    from opengwasdb.layouts.hybrid import complete as hybrid

    source, _increment, _record, references = completed_pair
    gated, genome = tmp_path / "ld-panel", tmp_path / "genome"
    other = native_panel(tmp_path / "other-panel", _digest(genome), shift=50_000)
    with ByteGenome.open(genome) as handle:
        assert ld_panel.panel_digest(other, "EUR", handle) != ld_panel.panel_digest(
            gated, "EUR", handle
        )
    named, link = (
        (tmp_path / "linked-panel", tmp_path / "linked-panel") if linked == "panel"
        else (tmp_path / "linked-root", tmp_path / "linked-root" / "EUR")
    )
    link.parent.mkdir(exist_ok=True)
    link.symlink_to(gated if linked == "panel" else gated / "EUR", target_is_directory=True)
    opened = tmp_path / "opened.log"
    real_opener = ld_panel.panel_file_opener

    def logged(path: str, flags: int) -> int:
        with opened.open("a") as log:  # a file, so a forked worker's opens are counted too
            log.write(f"{Path(path).resolve()}\n")
        return real_opener(path, flags)

    monkeypatch.setattr(ld_panel, "panel_file_opener", logged)
    dense = hybrid._complete_dense_component

    def retargeted(*args: object, **kwargs: object) -> object:
        link.unlink()
        link.symlink_to(other if linked == "panel" else other / "EUR", target_is_directory=True)
        return dense(*args, **kwargs)

    monkeypatch.setattr(hybrid, "_complete_dense_component", retargeted)
    out = tmp_path / "again"
    result = CliRunner().invoke(app, [
        "complete-hybrid", str(tmp_path / "increment.observed"), str(out), *references,
        "--ld-panel", str(named), "--min-cor", "0", "--release-id", "inc-complete",
        "--increment-of", str(source),
    ])
    paths = [Path(line) for line in opened.read_text().splitlines()]
    assert [p for p in paths if p.is_relative_to(gated.resolve()) and p.suffix == ".tsv"]
    assert not [p for p in paths if p.is_relative_to(other.resolve())]
    if linked == "ancestry":
        assert result.exit_code != 0 and not (out / "manifest.json").exists()
        assert "LD panel changed" in str(result.exception), result.exception
        return
    assert result.exit_code == 0, (result.output, result.exception)
    digests = [
        json.loads((path / "manifest.json").read_text())["provenance"]["completion"]
        ["ld_panel_digest"] for path in (source, out / "dense")
    ]
    assert digests[0] == digests[1]


@pytest.mark.parametrize("killed_in", ["_run_block", "publishing"])
def test_an_interrupted_increment_completion_resumes_through_one_panel_gate(
    completed_pair: tuple[Path, Path, Path, list[str]], tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch, killed_in: str,
) -> None:
    """#599 review round 4: a resumed Increment's preflight gates SOURCE's panel, and its
    Dense pass holds the checkpoint to that gated panel and its bound inputs rather than
    hashing the panel again (on the EUR panel a second gate reads 843 GB). Killed in its first
    LD block, or with the Hybrid finished and only its publication left (where the resume
    checks the pass's inputs alone), the resume hashes the panel's files once."""
    from opengwasdb.completion import hybrid_checkpoint, ld_panel
    from opengwasdb.layouts.dense import complete as dense_complete
    from tests.cpra_hybrid_cases import _killed, _resumed

    source, _increment, _record, references = completed_pair
    out = tmp_path / "again"
    args = [
        "complete-hybrid", str(tmp_path / "increment.observed"), str(out), *references,
        "--ld-panel", str(tmp_path / "ld-panel"), "--min-cor", "0", "--release-id",
        "inc-complete", "--increment-of", str(source),
    ]
    owner = (dense_complete if killed_in == "_run_block" else hybrid_checkpoint.Finalisation)
    checkpoint = _killed(monkeypatch, args, owner, killed_in)
    gates: list[int] = []
    real = ld_panel._sha256_each

    def counted(files: Any) -> Any:
        files = list(files)
        gates.append(len(files))
        return real(files)

    monkeypatch.setattr(ld_panel, "_sha256_each", counted)
    _resumed(checkpoint)
    assert (out / "manifest.json").exists()
    assert len(gates) == 1 and gates[0] > 0, gates


@pytest.mark.parametrize("mode", [["--plan"], []], ids=["plan", "write"])
def test_native_cpra_destination_inside_the_increment_is_refused_before_anything_is_made(
    completed_pair: tuple[Path, Path, Path, list[str]], mode: list[str],
) -> None:
    """ADR 0112 §1: DEST under a missing directory of the Increment is refused, by --plan
    and by the write, before any parent is made; neither input changes."""
    source, increment, record, references = completed_pair
    before = release_fingerprint(source), release_fingerprint(increment)
    destination = increment / "missing" / "spliced"
    result = CliRunner().invoke(app, [
        "splice-release", str(source), str(destination), *references, "--drop", "base-1",
        "--add", str(increment), "--source-record", str(record), *mode,
    ])
    assert result.exit_code == 1, result.output
    assert "lies inside the Increment" in result.output
    assert not (increment / "missing").exists()
    assert before == (release_fingerprint(source), release_fingerprint(increment))


def test_native_cpra_add_pins_judge_source_as_the_splice_read_it(
    completed_pair: tuple[Path, Path, Path, list[str]], tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A 0.4.0 add's pins are Build's (`IncrementTarget`), judged on SOURCE as the splice
    first read it and by the fingerprint the splice took: `--plan` inventories SOURCE once,
    never again for the pins, and a fact amended into SOURCE while the add's checks run
    never reaches the pins; the plan refuses it, naming the change (#597). Unamended, it
    plans."""
    from opengwasdb.layouts.hybrid import increment as increment_module
    from opengwasdb.splice import add as splice_add
    from opengwasdb.splice import release as splice
    from opengwasdb.store.open import open_store

    source, increment, record, references = completed_pair
    command = ["splice-release", str(source), str(tmp_path / "plan" / "spliced"), *references,
               "--drop", "base-1", "--add", str(increment), "--source-record", str(record),
               "--plan"]
    walks: list[Path] = []
    judged: list[Any] = []
    for owner in (splice, increment_module):
        def walked(path: Any, _real: Any = owner.release_fingerprint) -> Any:
            walks.append(Path(path).resolve())
            return _real(path)
        monkeypatch.setattr(owner, "release_fingerprint", walked)
    real_pins = increment_module._cpra_source_pins

    def pinned(root: Any, *args: Any, **kwargs: Any) -> Any:
        judged.append(root.manifest.provenance)
        return real_pins(root, *args, **kwargs)

    monkeypatch.setattr(increment_module, "_cpra_source_pins", pinned)
    control = CliRunner().invoke(app, command)
    assert control.exit_code == 0, control.output
    assert walks.count(source.resolve()) == 1, "SOURCE is inventoried once"
    assert judged, "the pins were judged"
    real_records = splice_add._refuse_uncarried_records
    amendment = {"amended": "as the add is checked"}

    def amended_once_checked(*args: Any, **kwargs: Any) -> Any:
        done = real_records(*args, **kwargs)
        open_store(source).amend_provenance({"catalogue": amendment})
        return done

    monkeypatch.setattr(splice_add, "_refuse_uncarried_records", amended_once_checked)
    judged.clear()
    result = CliRunner().invoke(app, command)
    assert result.exit_code == 1, result.output
    assert "SOURCE's manifest.json changed after the splice first read it" in " ".join(
        result.stderr.split())
    assert judged and not [p for p in judged if p.get("catalogue") == amendment]
    assert not (tmp_path / "plan").exists()


def test_native_cpra_splice_restates_admission_for_current_membership(
    completed_pair: tuple[Path, Path, Path, list[str]], tmp_path: Path,
) -> None:
    """Each splice restates SOURCE's and the Increment's Admission counts for the
    Analyses it holds, for a drop, a drop with an add, and a drop of that. The answer
    proof is stood down: `test_native_cpra_add_writes_signed_overflow_and_proves_both_
    inputs` proves it, through the write and `--prove-only`."""
    source, increment, record, references = completed_pair
    with answer_proof_stood_down():
        _restates_admission(source, increment, record, references, tmp_path)


def _restates_admission(
    source: Path, increment: Path, record: Path, references: list[str], tmp_path: Path,
) -> None:
    original = release_fingerprint(source), release_fingerprint(increment)
    assert open_release(source).manifest.provenance["admission"]["dropped"]["ref_mismatch"] == 2
    assert open_release(increment).manifest.provenance["admission"]["dropped"]["ref_mismatch"] == 1
    assert (source / "admission-counts.json").read_bytes() == (
        tmp_path / "source.observed" / "admission-counts.json"
    ).read_bytes()
    assert (increment / "admission-counts.json").read_bytes() == (
        tmp_path / "increment.observed" / "admission-counts.json"
    ).read_bytes()
    for addition in ([], ["--add", str(increment), "--source-record", str(record)]):
        # `--plan` refuses, as the write does, without SOURCE's reference pair (ADR 0112 §1).
        unplanned = tmp_path / "unplanned"
        refused = CliRunner().invoke(app, ["splice-release", str(source), str(unplanned),
                                           "--drop", "base-1", *addition, "--plan"])
        assert refused.exit_code == 1, refused.output
        assert "requires --byte-genome and --dbsnp" in refused.output
        assert not unplanned.exists()
    for name, addition, count in (
        ("drop", [], 0),
        ("mixed", ["--add", str(increment), "--source-record", str(record)], 1),
    ):
        destination = tmp_path / name
        args = ["splice-release", str(source), str(destination), *references, "--drop", "base-1",
                *addition]
        receipt = json.loads(_cli(*args))
        assert receipt["validate"]["ok"]
        release = open_release(destination)
        for component in (release, release.dense_component()):
            assert component.manifest.provenance["admission"]["dropped"]["ref_mismatch"] == count
        records = json.loads((destination / "admission-counts.json").read_text())["analyses"]
        assert records == {
            **dict.fromkeys(("base-0", "base-2", "base-3"), {}),
            **({"added": {"ref_mismatch": 1}} if name == "mixed" else {}),
        }
    again = tmp_path / "successive-drop"
    _cli("splice-release", str(tmp_path / "mixed"), str(again), *references, "--drop", "added")
    assert open_release(again).manifest.provenance["admission"]["dropped"]["ref_mismatch"] == 0
    assert original == (release_fingerprint(source), release_fingerprint(increment))
    corrupt = tmp_path / "corrupt"
    shutil.copytree(source, corrupt)
    _refuses_bad_membership_inputs(corrupt, references, tmp_path / "unwritten")
    older = tmp_path / "older"
    shutil.copytree(source, older)
    _refuses_an_earlier_rule_set(older, references, tmp_path / "unwritten-older")


def _refuses_an_earlier_rule_set(source: Path, references: list[str], destination: Path) -> None:
    """A Hybrid consistently built under `admission/17` reads, and validates as one to
    rebuild, but is never spliced: the splice writes `admission/18`'s record, and the two
    rule sets admit different rows (#540, ADR 0112)."""
    summary = source / "admission-counts.json"
    payload = json.loads(summary.read_text())
    assert payload["rules"] == "admission/18", "fixture: the writer's rule set"
    payload["rules"] = "admission/17"
    summary.write_text(json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n")
    for component in (source, source / "dense"):
        manifest = component / "manifest.json"
        raw = json.loads(manifest.read_text())
        raw["provenance"]["admission"]["rules"] = "admission/17"
        raw["provenance"]["admission_counts_sha256"] = compute_file_sha256(summary)
        manifest.write_text(json.dumps(raw))
    fault = CliRunner().invoke(app, ["splice-release", str(source), str(destination),
                                     *references, "--drop", "base-1", "--plan"])
    assert fault.exit_code == 1
    assert "was built under Admission rules 'admission/17', not 'admission/18'" in fault.output
    assert not destination.exists()


def _refuses_bad_membership_inputs(source: Path, references: list[str], destination: Path) -> None:
    args = ["splice-release", str(source), str(destination), *references,
            "--drop", "base-1", "--plan"]
    summary = source / "admission-counts.json"
    payload = json.loads(summary.read_text())
    payload["analyses"]["other"] = payload["analyses"].pop("base-0")
    summary.write_text(json.dumps(payload))
    fault = CliRunner().invoke(app, args)
    assert fault.exit_code == 1
    assert "SHA-256 differs from the manifest Admission digest" in fault.output

    for component in (source, source / "dense"):
        manifest = component / "manifest.json"
        raw = json.loads(manifest.read_text())
        raw["provenance"]["admission_counts_sha256"] = compute_file_sha256(summary)
        manifest.write_text(json.dumps(raw))
    fault = CliRunner().invoke(app, args)
    assert fault.exit_code == 1 and "must name each current Analysis once" in fault.output

    summary.unlink()
    for component in (source, source / "dense"):
        manifest = component / "manifest.json"
        raw = json.loads(manifest.read_text())
        del raw["provenance"]["admission_counts_sha256"]
        manifest.write_text(json.dumps(raw))
    fault = CliRunner().invoke(app, args)
    assert fault.exit_code == 1
    assert "cannot establish Admission counts for the kept Analyses" in fault.output
    assert not destination.exists()


@pytest.mark.parametrize(
    ("eaf", "baseline"),
    [
        (0.8875816464, 0.8846014738),  # the reviewer's: re-coded to 0.8877779245 (#568)
        (0.9900000095, 0.985),
        (0.0123, 0.0121),
    ],
)
def test_a_spliced_analysis_s_applied_floor_holds_through_its_re_coding(
    eaf: float, baseline: float
) -> None:
    """A splice codes an added Analysis's frequency once more under SOURCE's
    `int8_residual` plan (ADR 0112 §5), so the floor its completion applied, the MAF of the
    Increment's `float32` frequency, is held to the spliced release's minimum within that
    plan's half step and the decoded frequency's own `float32` rounding, which is the
    frequency's, not its complement's (#568 fix round 2): an EAF near 1 has a coarser
    spacing than its MAF. The codec does the re-coding here; nothing is hand-computed.
    Twice the half step away fails, and a component no splice re-coded is held exactly."""
    import numpy as np

    from opengwasdb.encoding.codec import coded_eaf_logits, residual_quotients
    from opengwasdb.store_reader.encoding.codec import expit
    from opengwasdb.store_reader.encoding.plan import EafEncoding
    from opengwasdb.validation.rules.floors import holds_applied_floor

    plan = EafEncoding("int8_residual", residual_range=0.5)
    half = plan.worst_case_relative_error
    exact = np.array([eaf], dtype=np.float32)
    held = np.array([baseline], dtype=np.float32)
    code = np.rint(residual_quotients(exact, held, plan.step))
    recoded = expit(coded_eaf_logits(code, held, plan.step)).astype(np.float32)
    floor, lowest = (float(min(f, 1.0 - f)) for f in (exact[0], recoded[0]))
    assert floor != lowest, "fixture: the re-coding moved the frequency"
    assert holds_applied_floor(floor, [(lowest, half), (np.inf, half)])
    far = float(expit(np.array([np.log(lowest / (1.0 - lowest)) - 4.0 * half]))[0])
    assert not holds_applied_floor(far, [(lowest, half)])
    assert not holds_applied_floor(floor, [(lowest, 0.0)])
    assert holds_applied_floor(lowest, [(lowest, 0.0), (0.4, half)])


def test_a_source_completed_before_587_is_asked_at_the_reference_n_it_applied(
    pre587_pair: tuple[Path, Path, Path, list[str]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OGS-00011's case (owner ruling, #599 fix round 2): SOURCE records no
    `completion_reference_n`, keeps per-variant N, and `base-0` is `variant_level` with a
    largest N (12,000) that is not its `sample_size` (10,000). ogquery refuses its imputed
    rows (`MissingSampleSize`): SOURCE does not record which rule its completion applied.
    It applied `sample_size` (before #587), which the splice fills and states by one owner
    (`splice.reference_n.filled_value`), so SOURCE's walk is asked at that N for each kept
    Analysis that needs it (`reference_ns`, ogquery's #599 lane), every column compared,
    and the splice is proved. An N the release contradicts is ogquery's to refuse, and
    the refusal is the proof's failure, by name: never a skip, and never ogquery's guess."""
    import csv

    from ogquery.associations import MissingSampleSize

    from opengwasdb.splice import proof as splice_proof
    from opengwasdb.splice.release import plan_splice
    from opengwasdb.store import query_digests

    source, increment, record, references = pre587_pair
    table = (source / "analyses.tsv").read_text(encoding="utf-8")
    rows = {row["analysis_id"]: row for row in csv.DictReader(table.splitlines(), delimiter="\t")}
    assert "completion_reference_n" not in next(iter(rows.values()))
    assert rows["base-0"]["sample_size_scope"] == "variant_level", rows["base-0"]
    assert rows["base-0"]["sample_size"] == "10000" and rows["base-0"]["completed_against"]
    with open_release(source).query() as query, pytest.raises(MissingSampleSize):
        query.analysis("base-0")
    plan = plan_splice(source, add=increment, source_record=json.loads(record.read_text()))
    assert plan.reference_n_fill is not None and "base-0" in plan.reference_n_fill
    stated = splice_proof.stated_reference_ns(plan)
    assert stated == {"base-0": 10000.0}

    walked: list[tuple[str, Any]] = []
    real = query_digests.projected_answers

    def projected_answers(path: Any, reference: Any, **kwargs: Any) -> Any:
        walked.append((Path(path).name, kwargs.get("reference_ns")))
        return real(path, reference, **kwargs)

    monkeypatch.setattr(query_digests, "projected_answers", projected_answers)
    args = ["splice-release", str(source), str(source.parent / "spliced"), "--add",
            str(increment), *references, "--source-record", str(record), "--n-workers", "1"]
    receipt = json.loads(_cli(*args))
    proof = receipt["proof"]["answer_proof"]
    assert proof["differences"] == proof["added"]["differences"] == 0, proof
    assert (source.name, stated) in walked, walked
    assert all(n is None for name, n in walked if name != source.name), walked

    # An analysis_level Analysis's reference N is its sample_size under either rule: a
    # stated N it contradicts is refused by ogquery, and the proof fails naming it, from a
    # forked walk as in one process.
    level = next(aid for aid, row in rows.items()
                 if row["sample_size_scope"] == "analysis_level" and row["completed_against"])
    monkeypatch.setattr(splice_proof, "stated_reference_ns",
                        lambda _plan: {**stated, level: 1.0})
    monkeypatch.setattr(splice_proof, "PAIR_BYTES", {"source": 2**20, "added": 2**20})
    for workers in ("1", "2"):
        args[2], args[-1] = str(source.parent / f"contradicted-{workers}"), workers
        refused = CliRunner().invoke(app, args)
        assert refused.exit_code == 1, (refused.exit_code, refused.output, refused.exception)
        assert "SOURCE refuses the reference N" in refused.output, refused.output
        assert f"{level}: stated reference N 1" in refused.output, refused.output
        assert not Path(args[2]).exists()
