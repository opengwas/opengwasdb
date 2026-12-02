"""The Ragged builders write format 0.4.0 given a Byte Genome (#517, spec §4.0, §5).

`build-ragged-ssf` settles the sites of the rows it admitted, each under its own row's
declaration (a harmonised file's `hm_code`), and lifts an hg19 source's indel by its span.
A BESD `.esi`'s A1 (the effect allele) and A2 declare no reference, so each ESI row's REF
is the genome's, and every probe's z and stored `.esi` frequency are signed for ALT
through the one orientation rule (`flipped_for_alt`). Each value is worked by hand from
`tests/cpra_genome.py` and the rows, and read back through ogquery's 0.4.0 reader: the
builder <-> reader round trip of each Ragged builder at 0.4.0.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest

from opengwasdb.admission.record import admission_record_for
from opengwasdb.layouts.ragged.build_besd import build_ragged_from_besd
from tests.admission_helpers import lift_collision_ledger
from tests.besd_fixtures import write_besd_sparse_3f, write_epi, write_esi
from tests.cpra_stores import assert_values, dropped, source_cpras, values
from tests.dbsnp_writer_fixtures import dbsnp_writer_table, run_ragged_writer
from tests.dbsnp_writer_fixtures import genome as genome
from tests.liftover_fixtures import write_collision_chain, write_two_strand_chain
from tests.ssf_builds import declare_scale

pytestmark = pytest.mark.filterwarnings("ignore::ogquery.format.MixedCpraNormalForms")

# ── Ragged SSF ────────────────────────────────────────────────────────────────

_HEADER = (
    "chromosome\tbase_pair_location\tother_allele\teffect_allele\tbeta\tstandard_error"
    "\teffect_allele_frequency\thm_code"
)
#: Analysis "a", on GRCh38: (chromosome, position, other, effect, beta, SE, EAF, hm_code).
_A = [
    # A second ALT at 1:100003, read first: 1:100003:T:G sorts after 1:100003:T:C, and the
    # axis is written in spec §4.0's order (chromosome, position, REF, ALT). z = 1.
    ("1", 100_003, "T", "G", 0.1, 0.1, 0.5, "12"),
    # Code 10 declares C, the genome's: 1:100011:C:T, effect allele ALT. z = -2.
    ("1", 100_011, "C", "T", -0.2, 0.1, 0.7, "10"),
    # Code 12 declares nothing: T is the genome's, 1:100003:T:C, effect ALT. z = 5.
    ("1", 100_003, "T", "C", 0.5, 0.1, 0.2, "12"),
    # Code 12: G is the genome's and the effect allele, so the row is flipped to ALT A:
    # z = -(0.3 / 0.1) = -3, EAF 1 - 0.4 = 0.6.
    ("1", 100_009, "A", "G", 0.3, 0.1, 0.4, "12"),
    # Code 11 declares CA, the genome's: trimmed to the SNV 1:100013:C:T. z = 2.
    ("1", 100_013, "CA", "TA", 0.4, 0.2, 0.1, "11"),
    # Code 10 declares AA: the deletion is left-aligned to 1:100004:CA:C. z = 2.
    ("1", 100_007, "AA", "A", 0.1, 0.05, 0.3, "10"),
    # Code 10 declares C at a genome G: ref_mismatch.
    ("1", 100_017, "C", "T", 0.3, 0.1, 0.5, "10"),
]
#: Analysis "b", on hg19 chr3, lifted by the forward identity chain onto GRCh38 chr3.
_B = [
    # A lifted deletion: projected, re-anchored and left-aligned to 3:100004:CA:C. z = 2.
    ("3", 100_007, "AA", "A", 0.2, 0.1, 0.6, "10"),
    # A lifted SNV, effect allele ALT: 3:100009:G:A. z = 3.
    ("3", 100_009, "G", "A", 0.3, 0.1, 0.5, "10"),
    # A lifted SNV undeclared, its effect allele C the genome's: 3:100011:C:T, flipped:
    # z = -3, EAF 0.6.
    ("3", 100_011, "T", "C", 0.3, 0.1, 0.4, "12"),
]
_EXPECTED = {
    "1:100003:T:G": ("a", 1.0, 0.5),
    "1:100011:C:T": ("a", -2.0, 0.7),
    "1:100003:T:C": ("a", 5.0, 0.2),
    "1:100009:G:A": ("a", -3.0, 0.6),
    "1:100013:C:T": ("a", 2.0, 0.1),
    "1:100004:CA:C": ("a", 2.0, 0.3),
    "3:100004:CA:C": ("b", 2.0, 0.6),
    "3:100009:G:A": ("b", 3.0, 0.5),
    "3:100011:C:T": ("b", -3.0, 0.6),
}
#: A GRCh38 row's `source_cpra` is its own CPRA; a lifted row's its source locus, the
#: allele whose projection is REF first.
_SOURCE = {
    **{cpra: cpra for cpra in _EXPECTED if cpra.startswith("1:")},
    "3:100004:CA:C": "3:100007:AA:A",
    "3:100009:G:A": "3:100009:G:A",
    "3:100011:C:T": "3:100011:C:T",
}


def _source(path: Path, rows: list[tuple[object, ...]]) -> None:
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        fh.write(_HEADER + "\n" + "".join("\t".join(map(str, r)) + "\n" for r in rows))


def _build(tmp: Path, genome: Path | None, analyses: dict[str, tuple[str, list]]) -> Path:
    source_dir = tmp / "source"
    source_dir.mkdir()
    lines = ["analysis_index\tanalysis_id\tfiltered_file\tsource_genome_build"]
    for index, (analysis, (build, rows)) in enumerate(analyses.items()):
        _source(source_dir / f"{analysis}.tsv.gz", rows)
        lines.append(f"{index}\t{analysis}\t{analysis}.tsv.gz\t{build}")
    manifest = tmp / "manifest.tsv"
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    store = tmp / "ragged.opengwasdb"
    declare_scale(manifest)
    chain = write_two_strand_chain(tmp / "two_strand.chain")
    args = [
        "build-ragged-ssf", str(manifest), str(source_dir), str(store),
        "--admission-record", str(admission_record_for(store)),
        "--store-id", "cpra", "--release-id", "r1", "--association-coverage", "cis_and_signals",
        "--allow-unverified-eaf", "--chain-file", str(chain),
    ]
    run_ragged_writer(args, genome, tmp / "dbsnp")
    return store


@pytest.fixture(scope="module")
def ragged(genome: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    tmp = tmp_path_factory.mktemp("ragged")
    return _build(tmp, genome, {"a": ("hg38", _A), "b": ("hg19", _B)})


def test_a_ragged_ssf_build_reads_back_as_cpras_signed_for_alt(ragged: Path) -> None:
    """The builder <-> reader round trip at format 0.4.0."""
    assert len(_A) == 7 and len(_B) == 3  # the fixture holds what it names
    assert json.loads((ragged / "manifest.json").read_text())["format_version"] == "0.4.0"
    assert_values(values(ragged), _EXPECTED)


def test_a_ragged_ssf_build_records_each_source_cpra(ragged: Path) -> None:
    assert source_cpras(ragged) == _SOURCE


# ── Ragged BESD ──────────────────────────────────────────────────────────────

#: (chromosome, bp, a1 = the effect allele, a2, `.esi` frequency of a1), with the probe's
#: (beta, SE) at it.
_GRCH38 = [
    # 1:100011 is C: REF C, a1 T ALT. z = 0.2 / 0.1 = 2, EAF 0.7.
    (("1", 100_011, "T", "C", "0.7"), (0.2, 0.1)),
    # 1:100009 is G: a1 G is REF, so the row is flipped to ALT A: z = -3, EAF 0.6.
    (("1", 100_009, "G", "A", "0.4"), (0.3, 0.1)),
    # A/C at a genome T: neither is REF (allele_not_reference).
    (("1", 100_003, "A", "C", "0.5"), (0.2, 0.1)),
    # A substitution sharing its trailing base, at genome CA: the SNV 1:100013:C:T, a1 T
    # ALT. z = 0.4 / 0.2 = 2, EAF 0.1.
    (("1", 100_013, "TA", "CA", "0.1"), (0.4, 0.2)),
]


def _file_set(directory: Path, rows: list) -> Path:
    directory.mkdir()
    write_esi(directory / "test.esi", [
        {"chr": c, "snp_id": f"rs{i}", "bp": bp, "a1": a1, "a2": a2, "freq": f}
        for i, ((c, bp, a1, a2, f), _) in enumerate(rows, start=1)
    ])
    # The probe sits on its rows' chromosome, so an hg19 probe's position lifts too.
    write_epi(directory / "test.epi", [{"chr": rows[0][0][0], "probe_id": "p1", "bp": 100_000}])
    write_besd_sparse_3f(
        directory / "test.besd", 1, [[(i, b, s) for i, (_, (b, s)) in enumerate(rows)]]
    )
    return directory / "test"


def _build_besd(tmp: Path, genome: Path | None, rows: list, build: str = "hg38") -> Path:
    store = tmp / "besd.opengwasdb"
    args = [
        "build-ragged-besd", str(_file_set(tmp / "source", rows)), str(store),
        "--admission-record", str(admission_record_for(store)),
        "--store-id", "cpra", "--release-id", "r1", "--association-coverage", "cis",
        "--source-build", build, "--store-esi-eaf", "--allow-unverified-eaf",
        "--chain-file", str(write_two_strand_chain(tmp / "two.chain")),
    ]
    run_ragged_writer(args, genome, tmp / "dbsnp")
    return store


@pytest.fixture(scope="module")
def besd(genome: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _build_besd(tmp_path_factory.mktemp("besd"), genome, _GRCH38)


def test_a_besd_build_reads_back_as_cpras_signed_for_alt(besd: Path) -> None:
    """The builder <-> reader round trip at format 0.4.0."""
    assert len(_GRCH38) == 4  # the fixture holds what it names
    assert json.loads((besd / "manifest.json").read_text())["format_version"] == "0.4.0"
    assert_values(values(besd), {
        "1:100009:G:A": ("p1", -3.0, 0.6),
        "1:100011:C:T": ("p1", 2.0, 0.7),
        "1:100013:C:T": ("p1", 2.0, 0.1),
    })
    assert source_cpras(besd) == {
        cpra: cpra for cpra in ("1:100009:G:A", "1:100011:C:T", "1:100013:C:T")
    }


def test_a_besd_collision_ledger_names_the_ref_second_target_as_cpra(
    genome: Path, tmp_path: Path,
) -> None:
    # The chain puts 501 and 1001 at 5501, where the Byte Genome has T.
    prefix = _file_set(tmp_path / "source", [
        (("1", 501, "C", "T", "0.4"), (0.2, 0.1)),
        (("1", 1_001, "C", "T", "0.6"), (0.2, 0.1)),
        (("1", 1_501, "G", "T", "0.7"), (0.3, 0.1)),
    ])
    write_epi(prefix.with_suffix(".epi"), [{"chr": "1", "probe_id": "p1", "bp": 501}])
    store = tmp_path / "besd.opengwasdb"
    build_ragged_from_besd(
        prefix, store, store_id="cpra", release_id="r1", association_coverage="cis",
        source_build="hg19", chain_file=write_collision_chain(tmp_path / "collision.chain"),
        byte_genome=genome, dbsnp=dbsnp_writer_table(tmp_path / "dbsnp", genome),
    )
    assert set(values(store)) == {"1:6001:T:G"}
    assert dropped(store) == {"p1": {"lift_collision": 2}}
    assert lift_collision_ledger(store) == [
        "target_cpra\tsource_key\trsid",
        "1:5501:T:C\t1:501:C:T\trs1",
        "1:5501:T:C\t1:1001:C:T\trs2",
    ]


