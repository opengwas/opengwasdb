"""`repair-sample-sizes` writes into a release built without per-variant N what the
N-aware builder writes (#588, ADR 0117, spec §21.4).

One 0.4.0 GWAS-SSF study, built by `build-dense-vcf`, as OGS-00011 was built: `const`
(N the same on every row), `vary` (N varies, is missing on one row, fractional on two,
on a duplicate row, and on a row Admission drops for its SE), `none` (no N column),
`notn` (an `n` column the manifest says is no sample size) and `near` (N varies below
the rounding). The release the builder writes with N is the answer. The same release
with its N taken out, as a build before #585 left it, is what the repair is given.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import weakref
from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import zarr
from typer.testing import CliRunner

from opengwasdb.cli.main import app
from opengwasdb.layouts.dense.build_vcf import build_dense_from_vcf_manifest
from opengwasdb.layouts.dense.sample_size import write_dense_grid
from opengwasdb.layouts.ragged.by_variant import build_variant_index, component_n_axis
from opengwasdb.model.analyses import write_analysis_columns
from opengwasdb.overview import refresh_overview_html
from opengwasdb.readers.interface import AssociationBatch, SourceReader, StreamTally
from opengwasdb.store import sample_size_repair as repair_module
from opengwasdb.store.sample_size_repair import (
    OPERATION,
    ReadOnce,
    RepairInputs,
    SampleSizeRepairRefusal,
    repair_sample_sizes,
)
from opengwasdb.store.swap import ReleaseSwap
from opengwasdb.store_reader.analyses import read_analyses
from opengwasdb.store_reader.encoding.plan import N_MISSING
from opengwasdb.validation.validate import validate_store
from tests.cpra_stores import analyses_column
from tests.dbsnp_writer_fixtures import primary_genome, study_dbsnp
from tests.test_dense_sample_size import NOT_N
from tests.test_dense_sample_size import STUDY as DENSE_STUDY
from tests.test_hm_unplaced import HEADER as HM_HEADER

_SSF_COLUMNS = (
    "chromosome", "base_pair_location", "effect_allele", "other_allele", "beta",
    "standard_error", "effect_allele_frequency",
)

#: #585's study, with one more `vary` row: the same association again, collapsed, its
#: first row's N kept. Each row: (position, effect allele = ALT, other allele = REF,
#: beta, SE, N as the file spells it, or None for a source with no N column).
STUDY: dict[str, list[tuple[int, str, str, float, float, str | None]]] = {
    **DENSE_STUDY, "vary": [*DENSE_STUDY["vary"], (100_001, "A", "G", 0.2, 0.1, "7000")],
    # A phenotype SD of 2 (`source_provided`): its stored SEs are its source's halved.
    "scaled": [
        (100_001, "A", "G", 0.4, 0.2, "3000"),
        (100_009, "A", "G", 0.4, 0.2, "3100"),
    ],
}

#: Each Analysis's `original_sd_method` and `original_sd` other than the default.
PHENOTYPE_SD = {"scaled": ("source_provided", "2")}

#: The repaired release's flagged Analyses, which the N-aware build flags too.
FLAGGED = ["vary", "near", "scaled"]


def _gwas_ssf(rows: list[tuple[Any, ...]]) -> str:
    """``rows`` as a GWAS-SSF file, with an `n` column where they carry N."""
    carries_n = rows[0][5] is not None
    header = [*_SSF_COLUMNS, *(["n"] if carries_n else [])]
    body = [
        [1, pos, ea, oa, beta, se, 0.3, *([n] if carries_n else [])]
        for pos, ea, oa, beta, se, n in rows
    ]
    return "".join("\t".join(map(str, line)) + "\n" for line in [header, *body])


def write_study(tmp: Path, study: dict[str, list[Any]] = STUDY) -> Path:
    """A build manifest of ``study``'s GWAS-SSF sources, as OGS-00011's names its."""
    lines = [
        "trait_id\tfile_path\ttrait_name\tn\tstored_effect_scale\toriginal_sd_method"
        "\toriginal_sd\tsource_assembly\tsource_reader_capability"
        "\tsample_size_column_exclusion_reason"
    ]
    for analysis, rows in study.items():
        source = tmp / f"{analysis}.tsv"
        source.write_text(_gwas_ssf(rows), encoding="utf-8")
        reason = NOT_N if analysis == "notn" else ""
        method, sd = PHENOTYPE_SD.get(analysis, ("declared_standardised", ""))
        lines.append(
            f"{analysis}\t{source}\t{analysis}\t10000\tsd\t{method}\t{sd}\thg38"
            f"\topengwasdb.gwas-ssf\t{reason}"
        )
    manifest = tmp / "manifest.tsv"
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return manifest


def build(manifest: Path, store: Path, genome: Path) -> Path:
    build_dense_from_vcf_manifest(
        manifest, store, store_id="n", release_id="r1", byte_genome=genome,
        dbsnp=study_dbsnp(genome),
    )
    return store


def strip_n(store: Path) -> None:
    """The release as a build before #585 left it: no grid, no declaration, no
    `provenance.sample_size`, every Analysis `analysis_level`."""
    shutil.rmtree(store / "data.zarr" / "n")
    path = store / "manifest.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    del data["encoding"]["n_grid"]
    del data["provenance"]["sample_size"]
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    n_rows = len(read_analyses(store / "analyses.tsv").rows)
    scopes = {"sample_size_scope": ["analysis_level"] * n_rows}
    write_analysis_columns(store / "analyses.tsv", scopes)
    refresh_overview_html(store, read_analyses(store / "analyses.tsv"))


@pytest.fixture(scope="module")
def genome(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return primary_genome(tmp_path_factory.mktemp("genome") / "grch38.bytes")


@pytest.fixture(scope="module")
def built(genome: Path, tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """(the N-aware build, the same release built without N), with the manifest."""
    tmp = tmp_path_factory.mktemp("repair-study")
    manifest = write_study(tmp)
    with_n = build(manifest, tmp / "with-n" / "dense.opengwasdb", genome)
    bare = tmp / "bare" / "dense.opengwasdb"
    shutil.copytree(with_n, bare)
    shutil.copytree(_record(with_n), _record(bare))
    strip_n(bare)
    return with_n, bare


def _record(store: Path) -> Path:
    return store.with_name(f"{store.name}.admission")


@pytest.fixture
def bare(built: tuple[Path, Path], tmp_path: Path) -> Path:
    """A fresh copy of the release built without N, with its Admission Record."""
    store = tmp_path / "release" / "dense.opengwasdb"
    shutil.copytree(built[1], store)
    shutil.copytree(_record(built[1]), _record(store))
    return store


@pytest.fixture
def inputs(built: tuple[Path, Path], genome: Path) -> RepairInputs:
    return RepairInputs(
        manifest=built[0].parent.parent / "manifest.tsv", byte_genome=genome,
        dbsnp=study_dbsnp(genome),
    )


def _manifest(store: Path) -> dict[str, Any]:
    return json.loads((store / "manifest.json").read_text(encoding="utf-8"))


def _grid(store: Path) -> np.ndarray:
    return np.asarray(zarr.open_group(str(store / "data.zarr"), mode="r")["n"][:])


def _digests(store: Path) -> dict[str, str]:
    """Every file of a release by its relative path, hashed."""
    return {
        str(path.relative_to(store)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(store.rglob("*")) if path.is_file()
    }


def _beside(store: Path) -> list[str]:
    return sorted(p.name for p in store.parent.iterdir() if p.name.startswith(f".{store.name}."))


def test_the_fixture_is_a_release_with_n_and_its_twin_without(built: tuple[Path, Path]) -> None:
    with_n, bare = built
    assert analyses_column(with_n, "sample_size_scope") == {
        "const": "analysis_level", "vary": "variant_level", "none": "analysis_level",
        "notn": "analysis_level", "near": "variant_level", "scaled": "variant_level",
    }
    assert _grid(with_n).shape[1] == 3
    assert not (bare / "data.zarr" / "n").exists()
    assert "n_grid" not in _manifest(bare)["encoding"]
    assert set(analyses_column(bare, "sample_size_scope").values()) == {"analysis_level"}
    assert validate_store(bare).ok


def test_the_repaired_release_holds_what_the_n_aware_builder_writes(
    built: tuple[Path, Path], bare: Path, inputs: RepairInputs
) -> None:
    with_n = built[0]
    run = repair_sample_sizes(bare, inputs)
    assert run.flagged == FLAGGED
    np.testing.assert_array_equal(_grid(bare), _grid(with_n))
    assert read_analyses(bare / "analyses.tsv").rows == read_analyses(with_n / "analyses.tsv").rows
    repaired, answer = _manifest(bare), _manifest(with_n)
    assert repaired["encoding"] == answer["encoding"]
    assert repaired["provenance"]["sample_size"] == answer["provenance"]["sample_size"]
    assert validate_store(bare).ok
    assert _beside(bare) == []


def test_the_repair_records_itself_as_a_new_release(bare: Path, inputs: RepairInputs) -> None:
    before = _manifest(bare)
    run = repair_sample_sizes(bare, inputs)
    after = _manifest(bare)
    assert after["release_id"] == run.release_id != before["release_id"]
    (entry,) = after["provenance"]["lineage"]
    assert (entry["source_release_id"], entry["added"], entry["dropped"]) == ("r1", [], [])
    record = after["provenance"]["sample_size_repair"]
    assert record["flagged"] == FLAGGED
    by_id = {a["analysis_id"]: a for a in record["analyses"]}
    assert by_id["vary"]["rows_matched"] == 5
    assert by_id["vary"]["rows_unmatched"] == 0
    assert by_id["none"]["outcome"] == "no_n_column"
    assert by_id["const"]["outcome"] == "raw_constant"
    # What a reader holds the record to (a splice, #597) is what the writer wrote.
    from opengwasdb.store.sample_size_repair import record_faults

    assert record_faults(record) == []


def test_into_writes_a_repaired_copy_and_leaves_the_source_as_it_was(
    built: tuple[Path, Path], bare: Path, inputs: RepairInputs, tmp_path: Path
) -> None:
    before = _digests(bare)
    into = tmp_path / "repaired" / "dense.opengwasdb"
    into.parent.mkdir()
    run = repair_sample_sizes(bare, inputs, into=into)
    assert run.flagged == FLAGGED
    assert _digests(bare) == before
    np.testing.assert_array_equal(_grid(into), _grid(built[0]))
    assert _beside(into) == []


def test_into_takes_a_subset_of_analyses(
    bare: Path, inputs: RepairInputs, tmp_path: Path
) -> None:
    into = tmp_path / "subset.opengwasdb"
    run = repair_sample_sizes(bare, inputs, into=into, analyses=["vary", "const"])
    assert [a.analysis_id for a in run.analyses] == ["const", "vary"]
    assert analyses_column(into, "sample_size_scope")["near"] == "analysis_level"
    assert _manifest(into)["encoding"]["n_grid"]["analysis_index"] == [1]


def _set_manifest(store: Path, **values: Any) -> None:
    data = _manifest(store)
    data.update(values)
    (store / "manifest.json").write_text(json.dumps(data, indent=2), encoding="utf-8")


def _completed(store: Path) -> None:
    _set_manifest(store, completion_state="reference_completed")


def _format_0_3(store: Path) -> None:
    _set_manifest(store, format_version="0.3.1")


def _carrying_n(store: Path) -> None:
    data = _manifest(store)
    data["encoding"]["n_grid"] = {"kind": "uint32", "analysis_index": [1]}
    _set_manifest(store, encoding=data["encoding"])


def _stale_beside(store: Path) -> None:
    (store.parent / f".{store.name}.partial.tmp.124844").mkdir()


def _live_release_lock(store: Path) -> None:
    locks = store.parent / ".release-locks"
    locks.mkdir()
    (locks / "n.lock").write_text(f"pid {os.getpid()}, started 20261211T071830Z\n")


@pytest.mark.parametrize(
    ("damage", "named"),
    [
        (_completed, "Reference-Completed"),
        (_format_0_3, "format 0.3.1"),
        (_carrying_n, "already carries per-variant N"),
        (_stale_beside, ".partial.tmp.124844"),
        (_live_release_lock, "held by the live process"),
    ],
)
def test_a_release_the_repair_cannot_act_on_is_refused_with_nothing_written(
    bare: Path, inputs: RepairInputs, damage: Any, named: str
) -> None:
    damage(bare)
    before = _digests(bare)
    with pytest.raises(SampleSizeRepairRefusal, match=named):
        repair_sample_sizes(bare, inputs)
    assert _digests(bare) == before
    assert [p for p in _beside(bare) if OPERATION in p] == []


def test_analyses_without_into_is_refused(bare: Path, inputs: RepairInputs) -> None:
    with pytest.raises(SampleSizeRepairRefusal, match="--into"):
        repair_sample_sizes(bare, inputs, analyses=["vary"])


def test_a_release_lock_naming_a_dead_process_is_ignored_and_said(
    bare: Path, inputs: RepairInputs, caplog: pytest.LogCaptureFixture
) -> None:
    dead = subprocess.Popen(["true"])
    dead.wait()
    locks = bare.parent / ".release-locks"
    locks.mkdir()
    (locks / "n.lock").write_text(f"pid {dead.pid}, started 20261211T071830Z\n")
    assert repair_sample_sizes(bare, inputs).flagged == FLAGGED
    assert "ignoring the stale release lock" in caplog.text


def test_a_cell_whose_row_no_longer_agrees_refuses_naming_it(
    bare: Path, genome: Path, tmp_path: Path
) -> None:
    """A source row whose z is not its cell's is not its row: the cell meets none."""
    sources = tmp_path / "sources"
    sources.mkdir()
    edited = {**STUDY, "vary": [
        (pos, ea, oa, 0.9 if pos == 100_002 else beta, se, n)
        for pos, ea, oa, beta, se, n in STUDY["vary"]
    ]}
    inputs = RepairInputs(write_study(sources, edited), genome, study_dbsnp(genome))
    before = _digests(bare)
    with pytest.raises(SampleSizeRepairRefusal, match=r"'vary'.*1:100002:A:C.*z=2"):
        repair_sample_sizes(bare, inputs)
    assert _digests(bare) == before
    assert _beside(bare) == []


def _with_n(analysis: str, n: dict[int, str]) -> dict[str, list[Any]]:
    """`STUDY` with ``analysis``'s N at each position of ``n`` spelt so instead."""
    return {**STUDY, analysis: [
        (pos, ea, oa, beta, se, n.get(pos, row_n))
        for pos, ea, oa, beta, se, row_n in STUDY[analysis]
    ]}


#: `const`'s rows' positions: every one of them holds the same N.
_CONST = [row[0] for row in STUDY["const"]]


@pytest.mark.parametrize(
    ("study", "refusal"),
    [
        # A constant column of study counts, 25 against a sample_size of 10,000: the N-aware
        # builder refuses it (#587), and a repair that stamped it `raw_constant` let it
        # through (final review, 23 Dec).
        (_with_n("const", dict.fromkeys(_CONST, "25")),
         r"'const'.*largest N 25 is under 1% of its sample_size 10000"),
        (_with_n("const", dict.fromkeys(_CONST, "0.5")), r"'const'.*N 0\.5, below 1"),
        # The same judge refuses a varying column as the builder does, and says so as a
        # refusal: nothing written, the command's exit 1.
        (_with_n("vary", {100_002: "0.6"}), r"'vary'.*1:100002:A:C holds N 0\.6, below 1"),
    ],
    ids=["constant-under-1pc", "constant-below-one", "varying-below-one"],
)
def test_a_column_the_n_aware_builder_refuses_refuses_the_repair(
    bare: Path, genome: Path, tmp_path: Path, study: dict[str, list[Any]], refusal: str
) -> None:
    """The repair judges every column the builder judges, constant or not, through the one
    judge (`judge_sample_sizes`); `notn`, whose manifest says its column is no sample size,
    is excluded as it is in every case here."""
    sources = tmp_path / "sources"
    sources.mkdir()
    inputs = RepairInputs(write_study(sources, study), genome, study_dbsnp(genome))
    before = _digests(bare)
    with pytest.raises(SampleSizeRepairRefusal, match=refusal):
        repair_sample_sizes(bare, inputs)
    assert _digests(bare) == before
    assert _beside(bare) == []


def _died_before_swapping(store: Path, staged: Path, backup: Path) -> None:
    shutil.copytree(store, staged)
    (staged / "half-written").write_text("a file the dead run left in its copy")


def _died_between_renames(store: Path, staged: Path, backup: Path) -> None:
    shutil.copytree(store, staged)
    store.rename(backup)


def _died_after_the_first_rename_with_no_copy(store: Path, staged: Path, backup: Path) -> None:
    store.rename(backup)


@pytest.mark.parametrize(
    "interrupt",
    [_died_before_swapping, _died_between_renames, _died_after_the_first_rename_with_no_copy],
)
def test_the_next_run_recovers_an_interrupted_swap_and_completes(
    built: tuple[Path, Path], bare: Path, inputs: RepairInputs, interrupt: Any
) -> None:
    before = _digests(bare)
    swap = ReleaseSwap(bare, OPERATION)
    interrupt(bare, swap.staged, swap.backup)
    if not bare.exists():
        assert _digests(swap.backup) == before
    run = repair_sample_sizes(bare, inputs)
    assert run.recovered
    assert not (bare / "half-written").exists()
    np.testing.assert_array_equal(_grid(bare), _grid(built[0]))
    assert _beside(bare) == []


def test_a_run_that_died_after_its_swap_is_complete(
    built: tuple[Path, Path], bare: Path, inputs: RepairInputs
) -> None:
    swap = ReleaseSwap(bare, OPERATION)
    original = shutil.copytree(bare, bare.with_name("original"))
    repair_sample_sizes(bare, inputs)
    original.rename(swap.backup)
    run = repair_sample_sizes(bare, inputs)
    assert run.recovered and run.analyses == []
    np.testing.assert_array_equal(_grid(bare), _grid(built[0]))
    assert _beside(bare) == []


def test_a_death_in_the_swap_puts_the_original_back(
    bare: Path, inputs: RepairInputs, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = _digests(bare)
    renames: list[Path] = []
    real = Path.rename

    def rename(self: Path, target: Any) -> Any:
        renames.append(self)
        if self.name.endswith(".staged"):
            raise OSError("killed between the renames")
        return real(self, target)

    monkeypatch.setattr(Path, "rename", rename)
    with pytest.raises(OSError, match="killed"):
        repair_sample_sizes(bare, inputs)
    monkeypatch.undo()
    assert _digests(bare) == before
    assert _beside(bare) == [f".{bare.name}.{OPERATION}.staged"]


def test_a_failure_while_writing_leaves_nothing_beside_the_release(
    bare: Path, inputs: RepairInputs, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = _digests(bare)

    def fail(*_args: Any) -> None:
        raise RuntimeError("the disk filled")

    monkeypatch.setattr(repair_module, "write_dense_grid", fail)
    with pytest.raises(RuntimeError, match="disk filled"):
        repair_sample_sizes(bare, inputs)
    assert _digests(bare) == before
    assert _beside(bare) == []


# ── The key join (plan 588-join): each stored cell's row, by key and z ────────────

#: The main-column layout: `hm_code` beside harmonised main columns, where codes 10 and
#: 11 declare `other_allele` the reference. Each row: position, effect, other, beta, SE,
#: EAF, hm_code, N; the cell each forms and its N are in `JOIN_N`.
JOIN_MAIN = [
    # Keys to 1:100001:G:A ahead of the row that cell holds, and its z agrees, but its
    # EAF is below the Analysis's MAF floor: Admission dropped it, as GCST90503108's
    # 1:143891791:C:T row of EAF 0.000265 (owner's acceptance A, 13 Dec).
    (100_001, "A", "G", 0.2, 0.1, 0.001, "10", 9999),
    (100_001, "A", "G", 0.2, 0.1, 0.3, "10", 1000),   # SNV, effect ALT
    (100_003, "T", "C", 0.3, 0.1, 0.3, "12", 1100),   # SNV, effect REF, undeclared
    (100_013, "C", "CA", 0.4, 0.1, 0.3, "10", 1200),  # code-10 deletion
    (100_010, "TA", "T", 0.5, 0.1, 0.3, "11", 1300),  # code-11 insertion
    (100_007, "A", "AA", 0.6, 0.1, 0.3, "10", 1400),  # deletion in AAAA, shifted left
    (100_009, "A", "G", 0.7, 0.1, 0.3, "10", 1500),   # agreeing duplicates: the first's N
    (100_009, "A", "G", 0.7, 0.1, 0.3, "10", 1600),
]
#: The `hm_*` layout's columns (`test_hm_unplaced.HEADER`), with N.
JOIN_HM_HEADER = [*HM_HEADER, "n"]
JOIN_HM = [
    # Code 15 at 1:100015:C:A, ahead of the placed row there, with another z: dbSNP names
    # no 1:100015:C:A, so the build dropped it (`hm_unplaced`); the join keys it to the
    # cell and the z proof turns it away.
    [*["NA"] * 11, "15", "NA", "0.5", "1", "100015", "A", "C", "0.3", "-0.3", "0.05",
     "NA", "NA", "NA", "7777"],
    # Placed by the harmoniser (code 10): 1:100015:C:A, z 0.1 / 0.05.
    ["1_100015_C_A", "rs1", "1", "100015", "C", "A", "0.1", "NA", "NA", "NA", "0.3", "10",
     "rs1", "0.01", "1", "100015", "A", "C", "0.3", "0.1", "0.05", "NA", "NA", "NA", "2000"],
    # Code 15, placed nowhere: read at its raw position, which dbSNP names rs14.
    [*["NA"] * 11, "15", "rs14", "0.5", "1", "100013", "T", "C", "0.2", "0.1", "0.05",
     "NA", "NA", "NA", "2100"],
]
#: Each stored cell's N, by Analysis and CPRA, worked by hand.
JOIN_N = {
    "main": {
        "1:100001:G:A": 1000, "1:100003:T:C": 1100, "1:100013:CA:C": 1200,
        "1:100010:T:TA": 1300, "1:100004:CA:C": 1400, "1:100009:G:A": 1500,
    },
    "hm": {"1:100015:C:A": 2000, "1:100013:C:T": 2100},
}


def _join_study(tmp: Path, main: list[tuple[Any, ...]] = JOIN_MAIN) -> Path:
    """`JOIN_MAIN` and `JOIN_HM` as GWAS-SSF sources, and their manifest: `main` keeps
    rows of MAF 0.01 or more."""
    header = [*_SSF_COLUMNS, "hm_code", "n"]
    lines = [[1, *row[:5], row[5], *row[6:]] for row in main]
    (tmp / "main.tsv").write_text("".join(
        "\t".join(map(str, line)) + "\n" for line in [header, *lines]
    ), encoding="utf-8")
    (tmp / "hm.tsv").write_text("".join(
        "\t".join(line) + "\n" for line in [JOIN_HM_HEADER, *JOIN_HM]
    ), encoding="utf-8")
    manifest = tmp / "manifest.tsv"
    manifest.write_text(
        "trait_id\tfile_path\ttrait_name\tn\tstored_effect_scale\toriginal_sd_method"
        "\toriginal_sd\tsource_assembly\tsource_reader_capability\tmaf_threshold\n"
        + "".join(
            f"{a}\t{tmp / f'{a}.tsv'}\t{a}\t10000\tsd\tdeclared_standardised\t\thg38"
            f"\topengwasdb.gwas-ssf\t{maf}\n" for a, maf in (("main", "0.01"), ("hm", "NaN"))
        ),
        encoding="utf-8",
    )
    return manifest


@pytest.fixture(scope="module")
def joined(genome: Path, tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """(the join study as the N-aware build writes it, the same release without N)."""
    tmp = tmp_path_factory.mktemp("join-study")
    manifest = _join_study(tmp)
    with_n = build(manifest, tmp / "with-n" / "dense.opengwasdb", genome)
    bare = tmp / "bare" / "dense.opengwasdb"
    shutil.copytree(with_n, bare)
    strip_n(bare)
    return with_n, bare


def _n_by_cpra(store: Path) -> dict[str, dict[str, int]]:
    """Each flagged Analysis's stored N, by the CPRA of each row that holds one."""
    from ogquery.cpra_sidecar import CpraSidecar

    grid = _grid(store)
    sidecar = CpraSidecar.open(store)
    assert sidecar is not None
    cpras = [str(c) for c in sidecar.alids(np.arange(grid.shape[0]))]
    ids = {int(r["analysis_index"]): r["analysis_id"]
           for r in read_analyses(store / "analyses.tsv").rows}
    flagged = _manifest(store)["encoding"]["n_grid"]["analysis_index"]
    return {
        ids[index]: {cpras[i]: int(grid[i, j]) for i in np.flatnonzero(grid[:, j] != N_MISSING)}
        for j, index in enumerate(flagged)
    }


def test_the_join_study_is_built_with_every_case_s_cell(joined: tuple[Path, Path]) -> None:
    assert _n_by_cpra(joined[0]) == JOIN_N


def test_the_join_finds_each_cell_s_row_by_key_and_z(
    joined: tuple[Path, Path], genome: Path, tmp_path: Path
) -> None:
    store = tmp_path / "release" / "dense.opengwasdb"
    shutil.copytree(joined[1], store)
    manifest = joined[0].parent.parent / "manifest.tsv"
    run = repair_sample_sizes(store, RepairInputs(manifest, genome, study_dbsnp(genome)))
    assert run.flagged == ["main", "hm"]
    assert _n_by_cpra(store) == JOIN_N
    found = {a.analysis_id: (a.rows_matched, a.rows_unmatched) for a in run.analyses}
    assert found == {"main": (6, 0), "hm": (2, 1)}


def test_a_cell_no_row_reaches_refuses_its_analysis_by_name(
    joined: tuple[Path, Path], genome: Path, tmp_path: Path
) -> None:
    store = tmp_path / "release" / "dense.opengwasdb"
    shutil.copytree(joined[1], store)
    source = tmp_path / "source"
    source.mkdir()
    without = [row for row in JOIN_MAIN if row[0] != 100_010]
    manifest = _join_study(source, without)
    before = _digests(store)
    with pytest.raises(SampleSizeRepairRefusal, match=r"'main'.*1:100010:T:TA.*z=5"):
        repair_sample_sizes(store, RepairInputs(manifest, genome, study_dbsnp(genome)))
    assert _digests(store) == before


class _Batches:
    """A batched reader of three small batches of two rows, each with ``sizes``' N
    (None: no N column in that batch), kept by weak reference so a test sees whether
    anything still holds them."""

    sample_size_column = "n"

    def __init__(self, sizes: tuple[list[float] | None, ...]) -> None:
        self.sizes = sizes
        self.yielded: list[weakref.ref[AssociationBatch]] = []

    def stream_association_batches(
        self, tally: StreamTally | None = None
    ) -> Iterator[AssociationBatch]:
        for start, n in zip((100, 200, 300), self.sizes, strict=True):
            batch = _batch(start, n)
            self.yielded.append(weakref.ref(batch))
            yield batch


def _batch(start: int, n: list[float] | None) -> AssociationBatch:
    rows = 2
    values = np.arange(rows, dtype=np.float64) + start
    return AssociationBatch(
        ["1"] * rows, list(range(start, start + rows)), ["A"] * rows, ["G"] * rows,
        values, values / 10, np.full(rows, 0.5), np.full(rows, np.nan),
        np.zeros(rows, np.int8), n=None if n is None else np.asarray(n),
    )


def test_a_source_read_once_is_spilled_not_held(tmp_path: Path) -> None:
    """The repair reads a source once for both routing passes (OGS-00011's largest is
    75 million rows): its batches go to disk as read and come back one at a time."""
    reader = _Batches(([10.0, 12.0], [11.0, 11.0], None))
    spill = tmp_path / "0.batches"
    read = ReadOnce(cast(SourceReader, reader), spill)
    assert len(reader.yielded) == 3
    assert [ref() for ref in reader.yielded] == [None, None, None]
    assert (read.n_rows, read.raw_varies) == (6, True)
    for _pass in range(2):
        replayed = list(read.stream_association_batches())
        assert [list(b.position) for b in replayed] == [[100, 101], [200, 201], [300, 301]]
        assert replayed[1].n is not None and replayed[2].n is None
    read.close()
    assert not spill.exists()


@pytest.mark.parametrize(("sizes", "varies"), [
    (([11.0, 11.0], [11.0, 11.0], [11.0, 11.0]), False),
    (([11.0, 11.0], [11.0, 12.0], [11.0, 11.0]), True),
    (([11.0, 11.0], [11.0, 11.0], None), True),
    (([11.0, np.nan], [11.0, 11.0], [11.0, 11.0]), True),
    ((None, None, None), False),
], ids=["constant", "differs", "a_batch_without_n", "a_row_without_n", "no_n"])
def test_a_source_s_n_varies_if_any_row_differs_or_lacks_it(
    sizes: tuple[list[float] | None, ...], varies: bool, tmp_path: Path
) -> None:
    read = ReadOnce(cast(SourceReader, _Batches(sizes)), tmp_path / "0.batches")
    assert read.raw_varies is varies


def test_a_file_the_repair_does_not_write_changed_in_the_copy_refuses(
    bare: Path, inputs: RepairInputs, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Full validation is replaced by proof that only N and its metadata changed."""
    stamp = repair_module._stamp

    def stamp_and_stray(*args: Any) -> str:
        staged = args[1]
        (staged / "variant_cpra_offsets.npy").touch()
        return stamp(*args)

    monkeypatch.setattr(repair_module, "_stamp", stamp_and_stray)
    before = _digests(bare)
    with pytest.raises(SampleSizeRepairRefusal, match=r"does not write \(variant_cpra_offsets"):
        repair_sample_sizes(bare, inputs)
    assert _digests(bare) == before
    assert _beside(bare) == []


@pytest.mark.parametrize("layout", ["dense", "hybrid"])
def test_the_grid_is_read_once_and_written_from_memory_mapped_columns(
    layout: str, request: pytest.FixtureRequest, genome: Path, inputs: RepairInputs,
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """#586's writer reads a band at a time; the repair hands it spilled columns, never a
    grid held in memory (OGS-00011's would be 13.7 million rows by ~818 Analyses). The
    Dense grid's cells are read once, a read a band on the workers, never once an
    Analysis (#599: OGS-00011's 955 varying Analyses each read their whole chunk column,
    6.15 h), and the by-variant copy is rebuilt on the run's workers."""
    from store_reads import reads_in_every_process

    from opengwasdb.encoding import banding

    handed: list[type] = []
    writer = write_dense_grid
    indexed: list[int] = []
    index = repair_module.build_variant_index

    def recording(group: Any, columns: Any, n_rows: int, **kwargs: Any) -> None:
        handed.extend(type(column) for column in columns)
        writer(group, columns, n_rows, **kwargs)

    def index_recording(*args: Any, n_workers: int = 1, **kwargs: Any) -> Any:
        indexed.append(n_workers)
        return index(*args, n_workers=n_workers, **kwargs)

    monkeypatch.setattr(repair_module, "write_dense_grid", recording)
    monkeypatch.setattr(repair_module, "build_variant_index", index_recording)
    monkeypatch.setattr(banding, "DECODED_BAND_BYTES", 1)  # a band a chunk high
    if layout == "dense":
        store, run_inputs = request.getfixturevalue("bare"), inputs
        grid = store / "data.zarr"
    else:
        hybrid = request.getfixturevalue("hybrid")
        store = request.getfixturevalue("bare_hybrid")
        run_inputs = _hybrid_inputs(hybrid, genome, inputs.manifest)
        grid = store / "dense" / "data.zarr"
    z = zarr.open_array(str(grid / "z"), mode="r")
    with reads_in_every_process(monkeypatch, tmp_path / "reads") as reads:
        repair_sample_sizes(store, run_inputs, n_workers=2)
    assert handed == [np.memmap] * len(FLAGGED)
    assert indexed == ([] if layout == "dense" else [2])
    z_reads = reads.get(str(z.store_path), [])
    bands = -(-z.shape[0] // z.chunks[0])
    assert len(z_reads) == bands, f"{len(z_reads)} reads of z's {bands} row bands"


def test_the_command_prints_its_run(bare: Path, inputs: RepairInputs) -> None:
    result = CliRunner().invoke(app, [
        "repair-sample-sizes", str(bare), str(inputs.manifest),
        "--byte-genome", str(inputs.byte_genome), "--dbsnp", str(inputs.dbsnp),
    ])
    assert result.exit_code == 0, result.output
    printed = json.loads(result.stdout.strip().splitlines()[-1])
    assert printed["flagged"] == FLAGGED


def test_the_command_refuses_with_exit_1(bare: Path, inputs: RepairInputs) -> None:
    result = CliRunner().invoke(app, [
        "repair-sample-sizes", str(bare), str(inputs.manifest),
        "--byte-genome", str(inputs.byte_genome), "--dbsnp", str(inputs.dbsnp),
        "--analyses", "vary",
    ])
    assert result.exit_code == 1
    assert "--into" in result.output


@pytest.fixture(scope="module")
def hybrid(
    built: tuple[Path, Path], genome: Path, tmp_path_factory: pytest.TempPathFactory
) -> tuple[Path, Path]:
    """(the study as `build-hybrid` writes it with N, the same release built without N)
    on `none`'s sites: `vary` spans both components, one row on the panel and four
    overflow, and the panel's rows are not the shared axis's first, so `dense_to_shared`
    moves them."""
    tmp = tmp_path_factory.mktemp("repair-hybrid")
    manifest = built[0].parent.parent / "manifest.tsv"
    panel = tmp / "panel.tsv"
    lines = manifest.read_text(encoding="utf-8").splitlines(True)
    panel.write_text(lines[0] + next(line for line in lines if line.startswith("none\t")))
    reference = tmp / "panel.variant-ref.tsv.gz"
    dbsnp = str(study_dbsnp(genome))
    extracted = CliRunner().invoke(app, [
        "extract-variant-reference", str(panel), "--output-path", str(reference),
        "--byte-genome", str(genome), "--dbsnp", dbsnp,
    ])
    assert extracted.exit_code == 0, extracted.output
    with_n = tmp / "with-n" / "hybrid.opengwasdb"
    result = CliRunner().invoke(app, [
        "build-hybrid", str(manifest), str(with_n), "--variant-reference", str(reference),
        "--byte-genome", str(genome), "--dbsnp", dbsnp, "--store-id", "h", "--release-id", "r",
        "--admission-record", str(_record(with_n)),
    ])
    assert result.exit_code == 0, result.output
    bare = tmp / "bare" / "hybrid.opengwasdb"
    shutil.copytree(with_n, bare)
    strip_hybrid_n(bare)
    return with_n, bare


def strip_hybrid_n(store: Path) -> None:
    """A Hybrid as `build-hybrid` left it before #586: no `n` in either component, no
    declaration, no `provenance.sample_size`, every Analysis `analysis_level`, and a
    by-variant copy built from an Overflow with no `n` plane."""
    shutil.rmtree(store / "dense" / "data.zarr" / "n")
    shutil.rmtree(store / "data.zarr" / "ragged" / "n")
    shutil.rmtree(store / "data.zarr" / "ragged" / "by_variant")
    build_variant_index(store, n_axis=component_n_axis(store))
    manifests = ((store / "manifest.json", "n"), (store / "dense" / "manifest.json", "n_grid"))
    for path, key in manifests:
        data = json.loads(path.read_text(encoding="utf-8"))
        del data["encoding"][key]
        data["provenance"].pop("sample_size", None)
        path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    n_rows = len(read_analyses(store / "analyses.tsv").rows)
    scopes = {"sample_size_scope": ["analysis_level"] * n_rows}
    write_analysis_columns(store / "analyses.tsv", scopes)
    refresh_overview_html(store, read_analyses(store / "analyses.tsv"))


#: Every array a Hybrid keeps N in.
HYBRID_N = ("dense/data.zarr/n", "data.zarr/ragged/n", "data.zarr/ragged/by_variant/n")


def _array(store: Path, relative: str) -> np.ndarray:
    return np.asarray(zarr.open_array(str(store / relative), mode="r")[:])


@pytest.fixture
def bare_hybrid(hybrid: tuple[Path, Path], tmp_path: Path) -> Path:
    store = tmp_path / "release" / "hybrid.opengwasdb"
    shutil.copytree(hybrid[1], store)
    return store


def _hybrid_inputs(hybrid: tuple[Path, Path], genome: Path, manifest: Path) -> RepairInputs:
    reference = hybrid[0].parent.parent / "panel.variant-ref.tsv.gz"
    return RepairInputs(manifest, genome, study_dbsnp(genome), reference)


def test_the_hybrid_fixture_is_a_release_with_n_and_its_twin_without(
    hybrid: tuple[Path, Path],
) -> None:
    with_n, bare = hybrid
    assert len(np.load(with_n / "dense" / "dense_to_shared.npy")) == 2
    assert _manifest(with_n / "dense")["encoding"]["n_grid"]["analysis_index"] == [1, 4, 5]
    assert all((with_n / relative).is_dir() for relative in HYBRID_N)
    assert not any((bare / relative).exists() for relative in HYBRID_N)
    assert "n" not in _manifest(bare)["encoding"]
    assert validate_store(bare).ok


def test_a_repaired_hybrid_holds_what_build_hybrid_writes_with_n(
    hybrid: tuple[Path, Path], bare_hybrid: Path, genome: Path, inputs: RepairInputs
) -> None:
    with_n = hybrid[0]
    run = repair_sample_sizes(bare_hybrid, _hybrid_inputs(hybrid, genome, inputs.manifest))
    assert run.flagged == FLAGGED
    for relative in HYBRID_N:
        np.testing.assert_array_equal(_array(bare_hybrid, relative), _array(with_n, relative))
    rows = read_analyses(bare_hybrid / "analyses.tsv").rows
    assert rows == read_analyses(with_n / "analyses.tsv").rows
    for component in (Path("."), Path("dense")):
        repaired, answer = _manifest(bare_hybrid / component), _manifest(with_n / component)
        assert repaired["encoding"] == answer["encoding"]
        sample_size = repaired["provenance"].get("sample_size")
        assert sample_size == answer["provenance"].get("sample_size")
    assert validate_store(bare_hybrid).ok
    assert _beside(bare_hybrid) == []


def test_prove_only_matches_every_row_of_a_hybrid_across_both_components(
    hybrid: tuple[Path, Path], bare_hybrid: Path, genome: Path, inputs: RepairInputs
) -> None:
    before = _digests(bare_hybrid)
    hybrid_inputs = _hybrid_inputs(hybrid, genome, inputs.manifest)
    run = repair_sample_sizes(bare_hybrid, hybrid_inputs, prove_only=True)
    assert run.flagged == FLAGGED
    vary = next(a for a in run.analyses if a.analysis_id == "vary")
    assert (vary.rows_matched, vary.rows_unmatched, vary.cells_unreached) == (5, 0, 0)
    assert _digests(bare_hybrid) == before
    assert _beside(bare_hybrid) == []
