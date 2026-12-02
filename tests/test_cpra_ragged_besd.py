"""`build-ragged-besd --byte-genome` writes format 0.4.0 (#517, spec §4.0, §5).

A `.esi`'s A1 (the effect allele) and A2 declare no reference, so each ESI row's REF is
the genome's. Every probe's z and the stored `.esi` frequency are signed for ALT through
the one orientation rule (`flipped_for_alt`). Each value is worked by hand from
`tests/cpra_genome.py` and read back through ogquery's 0.4.0 reader.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from ogquery.cpra_query import RsidAliasWarning
from ogquery.genome import ByteGenome
from ogquery.release import open_release

from opengwasdb.admission.record import admission_record_for
from opengwasdb.layouts.ragged.build_besd import build_ragged_from_besd
from tests.admission_helpers import lift_collision_ledger
from tests.besd_fixtures import write_besd_sparse_3f, write_epi, write_esi
from tests.cpra_stores import assert_values, dropped, manifest_drops, source_cpras, values
from tests.dbsnp_writer_fixtures import (
    LIFT_RSID_CASES,
    assert_named_axis_validates,
    dbsnp_writer_table,
    lift_rsid_dbsnp,
    run_ragged_writer,
)
from tests.dbsnp_writer_fixtures import genome as genome
from tests.liftover_fixtures import write_collision_chain, write_two_strand_chain

pytestmark = pytest.mark.filterwarnings("ignore::ogquery.format.MixedCpraNormalForms")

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
#: On hg19 chr3, lifted by the forward identity chain: 3:100009 is G, a1 A is ALT: z = 3.
_HG19 = [(("3", 100_009, "A", "G", "0.5"), (0.3, 0.1))]


def _file_set(directory: Path, rows: list, ids: list[str] | None = None) -> Path:
    """A BESD file set of one probe, ``p1``, at ``rows``: ESI row ``i`` named ``ids[i]``,
    else ``rs{i + 1}``."""
    directory.mkdir()
    names = ids or [f"rs{i}" for i in range(1, len(rows) + 1)]
    write_esi(directory / "test.esi", [
        {"chr": c, "snp_id": name, "bp": bp, "a1": a1, "a2": a2, "freq": f}
        for name, ((c, bp, a1, a2, f), _) in zip(names, rows, strict=True)
    ])
    # The probe sits on its rows' chromosome, so an hg19 probe's position lifts too.
    write_epi(directory / "test.epi", [{"chr": rows[0][0][0], "probe_id": "p1", "bp": 100_000}])
    write_besd_sparse_3f(
        directory / "test.besd", 1, [[(i, b, s) for i, (_, (b, s)) in enumerate(rows)]]
    )
    return directory / "test"


def _build(
    tmp: Path, genome: Path | None, rows: list, build: str = "hg38",
    *, ids: list[str] | None = None, dbsnp: Path | None = None,
) -> Path:
    tmp.mkdir(exist_ok=True)
    store = tmp / "besd.opengwasdb"
    args = [
        "build-ragged-besd", str(_file_set(tmp / "source", rows, ids)), str(store),
        "--admission-record", str(admission_record_for(store)),
        "--store-id", "cpra", "--release-id", "r1", "--association-coverage", "cis",
        "--source-build", build, "--store-esi-eaf", "--allow-unverified-eaf",
        "--chain-file", str(write_two_strand_chain(tmp / "two.chain")),
    ]
    run_ragged_writer(args, genome, tmp / "dbsnp", dbsnp)
    return store


@pytest.fixture(scope="module")
def besd(genome: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _build(tmp_path_factory.mktemp("besd"), genome, _GRCH38)


def test_a_besd_build_reads_back_as_cpras_signed_for_alt(besd: Path) -> None:
    assert len(_GRCH38) == 4  # the fixture holds what it names
    assert_values(values(besd), {
        "1:100009:G:A": ("p1", -3.0, 0.6),
        "1:100011:C:T": ("p1", 2.0, 0.7),
        "1:100013:C:T": ("p1", 2.0, 0.1),
    })
    assert source_cpras(besd) == {
        cpra: cpra for cpra in ("1:100009:G:A", "1:100011:C:T", "1:100013:C:T")
    }


def test_a_besd_build_counts_each_row_that_forms_no_cpra(besd: Path) -> None:
    assert dropped(besd) == {"p1": {"allele_not_reference": 1}}
    assert manifest_drops(besd) == {"allele_not_reference": 1}


def test_a_besd_build_stamps_0_4_0_and_uses_dbsnp_names(besd: Path, genome: Path) -> None:
    manifest = json.loads((besd / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["format_version"] == "0.4.0"
    names = {path.name for path in besd.iterdir()}
    assert {"variant_cpra_utf8.npy", "variant_source_cpra_state.npy"} <= names
    assert not {n for n in names if "alid" in n}
    assert names.isdisjoint({"variant_rsid_bytes.npy", "variant_rsid_rows.npy"})
    assert manifest["provenance"]["dbsnp"]["variants"] == {
        "named": 2, "absent": 1, "disputed": 1,
    }
    with open_release(besd).query() as query:
        current = query.variants(["rs14"])
        with pytest.warns(RsidAliasWarning, match="identifier=rs101 rsid=rs14"):
            assert query.variants(["rs101"]) == current
        assert [r["rsid"] for r in query.variants(["rs12"]).values()] == ["rs12"]
        assert query.variants(["rs1", "rs2", "rs4", "rs13"]) == {}
    assert [(row["cpra"], row["rsid"]) for row in current.values()] == [
        ("1:100013:C:T", "rs14"),
    ]
    assert_named_axis_validates(besd, genome, besd.parent / "dbsnp" / "table")


def test_a_lifted_besd_row_names_its_source_locus(genome: Path, tmp_path: Path) -> None:
    store = _build(tmp_path, genome, _HG19, build="hg19")
    assert_values(values(store), {"3:100009:G:A": ("p1", 3.0, 0.5)})
    assert source_cpras(store) == {"3:100009:G:A": "3:100009:G:A"}


def test_a_lifted_esi_row_whose_rs_name_dbsnp_places_far_away_is_dropped(
    genome: Path, tmp_path: Path
) -> None:
    """#543: a lifted `.esi` row is judged by its own SNP ID (`LIFT_RSID_CASES`), and a
    dropped row is counted under its probe. A GRCh38 file set's far rs9001 is never asked."""
    table = lift_rsid_dbsnp(tmp_path / "dbsnp", genome)
    # The fixture plants what it names (`test_cpra_builds` asserts the table's placements).
    assert ByteGenome.open(genome).fetch("3", 20_000, 20_001) == "T"
    rows = [(("3", p, "C", "T", "0.5"), (0.2, 0.1)) for p, _, _ in LIFT_RSID_CASES]
    store = _build(
        tmp_path / "lifted", genome, rows, build="hg19",
        ids=[rsid for _, rsid, _ in LIFT_RSID_CASES], dbsnp=table,
    )
    assert_values(values(store), {
        f"3:{p}:T:C": ("p1", 2.0, 0.5) for p, _, far in LIFT_RSID_CASES if not far
    })
    assert dropped(store) == {"p1": {"lift_rsid_disagrees": 5}}
    assert manifest_drops(store) == {"lift_rsid_disagrees": 5}
    native = _build(
        tmp_path / "native", genome, [(("1", 20_045, "C", "T", "0.4"), (0.3, 0.1))],
        ids=["rs9001"], dbsnp=table,
    )
    assert_values(values(native), {"1:20045:T:C": ("p1", 3.0, 0.4)})
    assert dropped(native) == {"p1": {}}
    # Two lifted spellings of 3:20001 T/C claim one CPRA: every entry of the group drops
    # (spec §4.1), the first's far rs9001 notwithstanding; the second, rs9006, is not
    # in dbSNP, so it is never admitted in the first's place. 3:20005 (rs9002, near) is
    # kept.
    collided = _build(
        tmp_path / "collided", genome, [
            (("3", 20_001, "C", "T", "0.5"), (0.2, 0.1)),
            (("3", 20_001, "T", "C", "0.5"), (0.4, 0.1)),
            (("3", 20_005, "C", "T", "0.5"), (0.2, 0.1)),
        ], build="hg19", ids=["rs9001", "rs9006", "rs9002"], dbsnp=table,
    )
    assert_values(values(collided), {"3:20005:T:C": ("p1", 2.0, 0.5)})
    assert dropped(collided) == {"p1": {"off_axis": 2}}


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


def test_without_a_byte_genome_a_besd_build_writes_0_3_0(tmp_path: Path) -> None:
    manifest = json.loads(
        (_build(tmp_path, None, _GRCH38) / "manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["format_version"] == "0.3.0" and "cpra_normal_form" not in manifest
