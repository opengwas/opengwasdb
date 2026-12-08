"""`build-dense --byte-genome` writes format 0.4.0 (#517, spec §2, §4.0, §5).

An association TSV names an effect and an other allele and declares neither the
reference, so each site's REF is the genome's (spec §4.0: "alleles of one length, none
declared"). Each value below is worked by hand from `tests/cpra_genome.py` and the rows,
and read back through ogquery's 0.4.0 reader.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import pytest
from ogquery.genome import write_byte_genome
from ogquery.indexed import list_indexed_subsets
from typer.testing import CliRunner, Result

from opengwasdb.build.cpra_build import ByteGenomeRefused
from opengwasdb.build.eaf_orientation import DEFAULT_MIN_OVERLAP, EafOrientationError
from opengwasdb.build.observed import build_dense_observed_from_manifest
from opengwasdb.cli.main import app
from tests.cpra_genome import BACKGROUND, contig
from tests.cpra_stores import (
    DENSE_STUDY_ROWS,
    assert_records_its_observed_floors,
    assert_subset,
    assert_values,
    dense_study,
    dense_study_manifest,
    source_cpras,
    values,
)
from tests.dbsnp_writer_fixtures import primary_genome, study_dbsnp

pytestmark = pytest.mark.filterwarnings("ignore::ogquery.format.MixedCpraNormalForms")

_EXPECTED = {
    "1:100011:C:T": ("a", -2.0, 0.7),
    "1:100003:T:C": ("a", 5.0, 0.2),
    "1:100009:G:A": ("a", -3.0, 0.6),
    "1:100013:C:T": ("a", 2.0, 0.1),
    "1:100015:C:A": ("b", 2.0, 0.2),
}


@pytest.fixture(scope="module")
def genome(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return primary_genome(tmp_path_factory.mktemp("genome") / "grch38.bytes")


_HM3 = ["X:16007829:G:A", "X:16021005:G:C", "X:16022568:G:C", "X:16029456:C:T"]
_HM3_SUBSTITUTION = "X:16029460:TG:AC"


@pytest.fixture(scope="module")
def hm3_dense(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Recreate the #566 handoff's four identities on synthetic GRCh38 sequence."""
    tmp = tmp_path_factory.mktemp("dense-hm3")
    genome = tmp / "grch38.bytes"
    bases = bytearray(b"T" * 16_029_461)
    for pos, ref in [
        (16_007_829, b"G"), (16_021_005, b"G"), (16_022_568, b"G"),
        (16_029_456, b"C"), (16_029_460, b"TG"),
    ]:
        bases[pos - 1:pos - 1 + len(ref)] = ref
    write_byte_genome(
        genome,
        [("1", [contig()]), *((str(chrom), ["ACGT"]) for chrom in range(2, 23)),
         ("X", [bases.decode("ascii")]), ("Y", ["ACGT"]), ("MT", ["ACGT"])],
        assembly="GRCh38", provenance={"source": {"path": "synthetic #566 handoff fixture"}},
    )
    rows = {"a": [
        ("X", 16_007_829, "G", "A", 0.2, 0.1, 0.25),
        ("X", 16_021_005, "G", "C", 0.6, 0.2, 0.3),
        ("X", 16_022_568, "C", "G", 0.4, 0.1, 0.4),
        ("X", 16_029_456, "T", "C", 38.2712, 1.0, 0.25),
        ("X", 16_029_460, "AC", "TG", 0.2, 0.1, 0.2),
    ]}
    store = tmp / "dense.opengwasdb"
    build_dense_observed_from_manifest(
        dense_study_manifest(tmp, rows), store, store_id="cpra", release_id="hm3",
        reference_assembly="GRCh38", byte_genome=genome, dbsnp=study_dbsnp(genome),
    )
    assert_values(values(store), {
        "X:16007829:G:A": ("a", -2, 0.75),
        "X:16021005:G:C": ("a", -3, 0.7),
        "X:16022568:G:C": ("a", 4, 0.4),
        "X:16029456:C:T": ("a", 38.2712, 0.25),
        _HM3_SUBSTITUTION: ("a", 2, 0.2),
    })
    return store


def _build_subset(store: Path, path: Path, name: str, content: str) -> Result:
    path.write_text(content, encoding="utf-8")
    return CliRunner().invoke(app, [
        "build-indexed-subset", str(store), name, "--variant-list", str(path),
        "--reference-assembly", "GRCh38",
    ])


def test_indexed_subset_build_resolves_all_four_handoff_cpras(
    hm3_dense: Path, tmp_path: Path,
) -> None:
    path = tmp_path / "hm3.txt"
    content = "\n".join([_HM3[-1], "", *_HM3[:3], "X:16007829:G:T", "X:16029460:TG:T"]) + "\n"
    result = _build_subset(hm3_dense, path, "hm3", content)
    assert result.exit_code == 0, result.output
    summary = json.loads(result.output.strip().splitlines()[-1])
    assert (
        summary["requested_count"], summary["resolved_count"], summary["absent_count"]
    ) == (6, 4, 2)
    assert summary["overflow_only"] == {"policy": "refuse", "n_overflow_only": 0, "sample": []}
    subset = assert_subset(hm3_dense, "hm3", _HM3, 0, (
        [-2, -3, 4, 38.2712], [0.1, 0.2, 0.1, 1], [0.75, 0.7, 0.4, 0.25],
    ))
    assert subset.input_sha256 == hashlib.sha256(content.encode()).hexdigest()
    assert (subset.requested_count, subset.resolved_count, subset.absent_count) == (6, 4, 2)
    assert subset.n_overflow_only == 0


@pytest.mark.parametrize(("content", "diagnostic"), [
    ("X:16007829:A:G\nX:16021005:C:G\nX:16022568:C:G", "X:16007829:G:A"),
    ("X:016029456:C:T", "no leading zero"),
    ("chrX:16029456:c:t", "duplicate CPRA"),
])
def test_indexed_subset_invalid_cpra_list_fails_with_line(
    hm3_dense: Path, tmp_path: Path, content: str, diagnostic: str,
) -> None:
    path = tmp_path / "bad.txt"
    result = _build_subset(hm3_dense, path, "bad", f"{_HM3[-1]}\n\n{content}\n")
    assert result.exit_code == 1, result.output
    assert f"{path}:3:" in result.output
    assert diagnostic in result.output
    assert "bad" not in list_indexed_subsets(hm3_dense)


def test_build_dense_reads_back_as_cpras_signed_for_alt(cpra_dense_store: Path) -> None:
    assert sum(map(len, DENSE_STUDY_ROWS.values())) == 8  # the fixture holds what it names
    assert_values(values(cpra_dense_store), _EXPECTED)


def test_build_dense_s_rows_are_their_own_source_cpras(cpra_dense_store: Path) -> None:
    """build-dense lifts nothing: each row's `source_cpra` is its own CPRA (state 1)."""
    assert source_cpras(cpra_dense_store) == {cpra: cpra for cpra in _EXPECTED}


def test_build_dense_stamps_0_4_0_and_writes_no_0_3_name(cpra_dense_store: Path) -> None:
    manifest = json.loads((cpra_dense_store / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["format_version"] == "0.4.0"
    assert manifest["cpra_normal_form"]["signed_for"] == "alt"
    assert manifest["provenance"]["admission"]["rules"] == "admission/18"
    names = {path.name for path in cpra_dense_store.iterdir()}
    assert {"variant_cpra_utf8.npy", "variant_source_cpra_state.npy"} <= names
    assert "variant_rsid_index.npy" in names
    assert "variant_rsid_bytes.npy" not in names
    assert not {n for n in names if "alid" in n}


def test_build_dense_records_each_analysis_s_observed_maf_floor(cpra_dense_store: Path) -> None:
    """`build-dense` records each Analysis's Observed MAF Floor (#568): a's rarest stored
    association is `1:100013:C:T` at EAF 0.1; b stores one, at 0.2."""
    assert_records_its_observed_floors(cpra_dense_store, {"a": 0.1, "b": 0.2})


def test_build_dense_refuses_a_0_4_0_release_off_grch38(genome: Path, tmp_path: Path) -> None:
    with pytest.raises(ByteGenomeRefused, match="GRCh37"):
        dense_study(tmp_path, genome, assembly="GRCh37")


def test_dense_eaf_consensus_checks_alt_oriented_columns(genome: Path, tmp_path: Path) -> None:
    """Analysis c's EAF, ALT-oriented, opposes the consensus: a 0.4.0 build refuses it,
    and the 0.3 build, which cannot orient it, records it unverified."""
    rows = {"a": [], "b": [], "c": []}
    for i in range(DEFAULT_MIN_OVERLAP):
        pos = 110_001 + i
        ref = BACKGROUND[(pos - 1) % len(BACKGROUND)]
        alt = "A" if ref != "A" else "C"
        eaf = 0.12 + i / 1000
        rows["a"].append(("1", pos, alt, ref, 0.2, 0.1, eaf))
        rows["b"].append(("1", pos, ref, alt, -0.2, 0.1, 1 - eaf))
        rows["c"].append(("1", pos, alt, ref, 0.2, 0.1, 1 - eaf))
    manifest = dense_study_manifest(tmp_path, rows)
    store = tmp_path / "dense.opengwasdb"
    with pytest.raises(EafOrientationError, match="consensus.*c: r = -1.0000"):
        build_dense_observed_from_manifest(
            manifest, store, store_id="cpra", release_id="r1",
            byte_genome=genome, dbsnp=study_dbsnp(genome), reference_assembly="GRCh38",
        )
    assert not store.exists()
    build_dense_observed_from_manifest(
        manifest, store, store_id="legacy", release_id="r1", reference_assembly="GRCh38",
    )
    evidence = json.loads((store / "manifest.json").read_text())["provenance"]["eaf_orientation"]
    assert [a["outcome"] for a in evidence["analyses"]] == ["unverified"] * 3
    with (store / "analyses.tsv").open() as handle:
        analyses = list(csv.DictReader(handle, delimiter="\t"))
    assert [a["eaf_orientation"] for a in analyses] == ["unverified"] * 3
