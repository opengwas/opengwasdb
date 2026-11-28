"""dbSNP's rsids joined on the CPRA: the derivation owner (#524, ADR 0109).

A tiny dbSNP VCF and byte genome are written here, with every case the derivation must
handle planted in them; each test first asserts its planted rows are present, so it
cannot pass by never reaching the path it tests.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pysam
import pytest
from ogquery.cpra import to_cpra
from ogquery.genome import ByteGenome, write_byte_genome

from opengwasdb.variants import dbsnp
from opengwasdb.variants.dbsnp import (
    DbsnpRsids,
    MalformedDbsnpRecord,
    RsidTooWide,
    Tally,
    alias_index,
    keep_resolvable_merges,
    parse_rsid,
    read_merge_links,
    resolve_merges,
    rsid_index,
)

# 1-based:  1 T, 2 T, 3 G, 4 C, 5 A, 6 C, 7 A, 8 C, 9 A, 10 G,
#          11 T, 12 N, 13 A, 14 C, 15 G, 16 T, 17 A, 18 A, 19 A, 20 A
CONTIG_1 = "TTGCACACAGTNACGTAAAA"
CONTIG_2 = "ACGTACGT"
#: The byte genome holds every primary contig, as the real one does; these hold no row.
OTHER_CONTIGS = [*map(str, range(3, 23)), "X", "Y", "MT"]

# POS, ID, REF, ALT, dbSNPBuildID, on NC_000001.11 unless named.
RECORDS_1 = [
    (3, "rs10", "G", "A,C", "150"),  # multi-allelic SNV: two rows
    (3, "rs41", "GC", "G", "151"),  # an indel already in normal form
    (4, "rs11", "C", "T", "150"),
    (5, "rs60", "G", "T", "152"),  # the genome carries A: ref_mismatch
    (7, "rs40", "ACA", "A", "153"),  # CA deleted from CACACA, right-shifted: respelt
    (12, "rs61", "C", "T", "153"),  # the genome carries N: off_sequence
    (13, "rs50", "AC", "A,ACC", "154"),  # split: AC/ACC trims to A/AC
    (13, "rs51", "AC", "A", "155"),  # 1:13:AC:A given rs50 and rs51: a dispute
    (15, "rs20", "G", "T", "156"),
    (15, "rs21", "G", "T", "156"),  # 1:15:G:T given rs20 and rs21: a dispute
    (16, "rs30", "T", "A", "157"),
    (16, "rs30", "T", "A", "157"),  # the same name twice: collapsed
    (17, "rs62", "A", ".", "."),  # no ALT
    (18, "rs63", "A", "AN", "157"),  # an N in ALT
    (19, "rs64", "AA", "TA", "157"),  # a biallelic substitution trimmed to an SNV
]
RECORDS_2 = [(2, "rs80", "C", "G", "157")]
RECORD_UNPLACED = (5, "rs70", "A", "G", "157")

FORMED = {
    "1:3:G:A": 10,
    "1:3:G:C": 10,
    "1:3:GC:G": 41,
    "1:4:C:T": 11,
    "1:3:GCA:G": 40,  # respelt from 1:7:ACA:A
    "1:13:A:AC": 50,  # respelt from 1:13:AC:ACC
    "1:16:T:A": 30,
    "1:19:A:T": 64,  # respelt from 1:19:AA:TA
    "2:2:C:G": 80,
}
DISPUTED = {"1:15:G:T": "rs20,rs21", "1:13:AC:A": "rs50,rs51"}


@pytest.fixture
def genome_path(tmp_path: Path) -> Path:
    return write_byte_genome(
        tmp_path / "genome.bytes",
        [("1", [CONTIG_1]), ("2", [CONTIG_2])] + [(c, ["ACGT"]) for c in OTHER_CONTIGS],
        assembly="GRCh38",
        provenance={"test": "tests/test_dbsnp.py"},
    )


@pytest.fixture
def genome(genome_path: Path):
    with ByteGenome.open(genome_path) as opened:
        yield opened


def _line(record: tuple[int, str, str, str, str]) -> str:
    return "\t".join(str(field) for field in record) + "\n"


@pytest.fixture
def vcf(tmp_path: Path) -> Path:
    header = [
        "##fileformat=VCFv4.2",
        "##dbSNP_BUILD_ID=157",
        "##reference=GRCh38.p14",
        '##INFO=<ID=dbSNPBuildID,Number=1,Type=Integer,Description="First build">',
        "##contig=<ID=NC_000001.11>",
        "##contig=<ID=NC_000002.12>",
        "##contig=<ID=NT_187361.1>",
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO",
    ]

    def row(contig: str, record: tuple[int, str, str, str, str]) -> str:
        pos, rsid, ref, alt, build = record
        info = "." if build == "." else f"dbSNPBuildID={build}"
        return f"{contig}\t{pos}\t{rsid}\t{ref}\t{alt}\t.\t.\t{info}"

    rows = [row("NC_000001.11", r) for r in RECORDS_1]
    rows += [row("NC_000002.12", r) for r in RECORDS_2]
    rows.append(row("NT_187361.1", RECORD_UNPLACED))
    plain = tmp_path / "dbsnp.vcf"
    plain.write_text("\n".join(header + rows) + "\n")
    return Path(pysam.tabix_index(str(plain), preset="vcf", force=True))


MERGES = [
    {"refsnp_id": "100", "into": ["200"]},  # 100 → 200 → 11: a chain
    {"refsnp_id": "200", "into": ["11"]},
    {"refsnp_id": "500", "into": ["600"]},  # 500 → 600 → 500: a cycle
    {"refsnp_id": "600", "into": ["500"]},
    {"refsnp_id": "700", "into": ["10", "11"]},  # two targets: refused
    {"refsnp_id": "800", "into": ["700"]},  # through a refused rsid
    {"refsnp_id": "900", "into": ["10"]},  # and 900 → 1000 below: branched
    {"refsnp_id": "1000", "into": ["11"], "older": ["900", "1100"]},  # 1100 → 1000 → 11
    {"refsnp_id": "10", "into": ["11"]},  # 10 is live in the VCF: a name, not an alias
    {"refsnp_id": "1200", "into": ["99999"]},  # 99999 names no CPRA
]


def _merge_lines() -> list[str]:
    return [
        json.dumps(
            {
                "refsnp_id": m["refsnp_id"],
                "merged_snapshot_data": {"merged_into": m["into"]},
                "dbsnp1_merges": [{"merged_rsid": r} for r in m.get("older", [])],
            }
        )
        for m in MERGES
    ]


# --- seam 1: the derivation ----------------------------------------------------------


def test_a_genome_without_every_primary_contig_is_refused(tmp_path: Path, vcf: Path) -> None:
    partial = write_byte_genome(
        tmp_path / "partial.bytes", [("1", [CONTIG_1])], assembly="GRCh38", provenance={}
    )
    with pytest.raises(dbsnp.DbsnpError, match="holds no 2"):
        dbsnp.derive_dbsnp_rsids(
            vcf, tmp_path / "unread.json.bz2", partial, tmp_path / "out", command="t", version="t"
        )
    assert not (tmp_path / "out").exists() and not list(tmp_path.glob(".out.partial-*"))


def test_the_planted_rows_reach_the_derivation(genome: ByteGenome) -> None:
    """The fixture is meaningful: the genome holds what the planted rows assume."""
    assert genome.fetch("1", 2, 9) == "GCACACA"
    assert genome.fetch("1", 11, 12) == "N"
    assert genome.fetch("1", 4, 5) == "A"  # rs60 declares G here
    assert to_cpra("1", 7, "ACA", "A", sequence=genome, declared_ref="a1").cpra == "1:3:GCA:G"
    assert sum(len(r[3].split(",")) for r in RECORDS_1) == 17


def test_derive_contig_splits_drops_withholds_and_counts(genome: ByteGenome) -> None:
    table = dbsnp.derive_contig("1", [_line(r) for r in RECORDS_1], genome)
    counts = table.tally.counts
    assert counts["records"] == len(RECORDS_1)
    assert counts["rows"] == 17
    assert counts["not_formed.ref_mismatch"] == 1
    assert counts["not_formed.off_sequence"] == 1
    assert counts["not_formed.alt_missing"] == 1
    assert counts["not_formed.allele_not_acgt"] == 1
    assert counts["respelt.shifted"] == 1
    assert counts["respelt.split_trimmed"] == 1
    assert counts["respelt.trimmed"] == 1
    assert counts["disputes"] == 2
    assert counts["duplicates_collapsed"] == 1
    assert {line.split("\t")[0]: line.split("\t")[1] for line in table.disputes} == DISPUTED
    assert any(line.startswith("shifted\t1:7:ACA:A\t1:3:GCA:G\trs40") for line in table.respelt)
    assert set(table.seen_rsids.tolist()) >= {10, 20, 21, 60, 61, 62, 63}


def test_the_snv_verdicts_are_to_cpras(genome: ByteGenome) -> None:
    """The bulk SNV path gives each SNV the verdict `to_cpra` gives it."""
    snvs = [(3, "G", "A"), (4, "C", "T"), (5, "G", "T"), (12, "C", "T"), (15, "G", "T")]
    lines = [
        _line((pos, f"rs{9000 + i}", ref, alt, "157")) for i, (pos, ref, alt) in enumerate(snvs)
    ]
    table = dbsnp.derive_contig("1", lines, genome)
    for pos, ref, alt in snvs:
        status = to_cpra("1", pos, ref, alt, sequence=genome, declared_ref="a1").status
        assert table.tally.counts["status.ok" if status == "ok" else f"not_formed.{status}"] >= 1
    assert table.tally.counts["status.ok"] == 3


def test_a_malformed_identifier_and_a_wide_rs_number_are_refused() -> None:
    assert parse_rsid("rs3") == 3
    for bad in ("rs", "rs0", "rs01", "ss12", "rs1;rs2", "12"):
        with pytest.raises(MalformedDbsnpRecord):
            parse_rsid(bad)
    with pytest.raises(RsidTooWide):
        parse_rsid(f"rs{dbsnp.RSID_MAX + 1}")


# --- seam 2: the merged pairs --------------------------------------------------------


def test_merge_chains_resolve_to_the_current_rsid_or_are_refused() -> None:
    merged, target, tally = read_merge_links(_merge_lines())
    assert tally.counts["records"] == len(MERGES)
    assert {(100, 200), (200, 11), (1100, 1000), (900, 1000)} <= set(
        zip(merged.tolist(), target.tolist(), strict=True)
    )
    merged, current = resolve_merges(merged, target, tally)
    pairs = dict(zip(merged.tolist(), current.tolist(), strict=True))
    assert pairs[100] == 11 and pairs[200] == 11 and pairs[1100] == 11
    assert not {500, 600, 700, 800, 900} & set(pairs)
    assert tally.counts["refused.cycle"] == 2
    assert tally.counts["refused.targets_not_one"] == 1
    assert tally.counts["refused.via_refused"] == 1
    assert tally.counts["refused.branched"] == 1
    assert list(merged) == sorted(set(merged.tolist()))


def test_an_alias_is_dropped_when_its_rsid_is_live_or_its_current_names_nothing() -> None:
    merged, target, tally = read_merge_links(_merge_lines())
    merged, current = resolve_merges(merged, target, tally)
    assert {10, 1200} <= set(merged.tolist())
    live = np.array(sorted({10, 11, 20, 21}), dtype=np.uint32)
    named = np.array([10, 11], dtype=np.uint32)
    merged, current = keep_resolvable_merges(merged, current, live=live, named=named, tally=tally)
    assert 10 not in merged.tolist() and 1200 not in merged.tolist()
    assert tally.counts["dropped.merged_rsid_live"] == 1
    assert tally.counts["dropped.current_not_named"] == 1


# --- seam 3: sorting, lookup and the derived table ------------------------------------


def test_the_derived_table_is_sorted_and_finds_each_planted_cpra(
    tmp_path: Path, vcf: Path, genome_path: Path
) -> None:
    merged_json = tmp_path / "refsnp-merged.json.bz2"
    import bz2

    merged_json.write_bytes(bz2.compress(("\n".join(_merge_lines()) + "\n").encode()))
    output = tmp_path / "derived"
    derived = dbsnp.derive_dbsnp_rsids(
        vcf, merged_json, genome_path, output, command="test", version="test", workers=2
    )
    assert derived.path == output and not list(tmp_path.glob(".derived.partial-*"))
    table = DbsnpRsids(output)
    assert np.all(np.diff(table.snv_key.astype(np.int64)) > 0)
    asked = [*FORMED, *DISPUTED, "1:4:C:G", "1:5:A:T", "1:7:ACA:A"]
    found = table.lookup(asked)
    for i, cpra in enumerate(asked):
        expected = FORMED.get(cpra)
        assert bool(found.named[i]) == (expected is not None), cpra
        if expected is not None:
            assert int(found.rsid[i]) == expected, cpra
        assert bool(found.disputed[i]) == (cpra in DISPUTED), cpra
    assert 70 not in {int(r) for r in found.rsid}  # the unplaced contig's row
    provenance = table.provenance
    assert provenance["byte_genome"]["sequence_digest"] == ByteGenome.open(genome_path).digest()
    assert provenance["dbsnp"]["dbSNP_BUILD_ID"] == "157"
    assert len(provenance["dbsnp"]["vcf"]["sha256"]) == 64
    assert provenance["rows"]["snv_rows"] + provenance["rows"]["other_rows"] == len(FORMED)
    assert provenance["max_rsid_by_dbsnp_build"]["157"] == 80
    assert dict(
        zip(table.merged_rsid.tolist(), table.merged_current_rsid.tolist(), strict=True)
    ) == {100: 11, 200: 11, 1000: 11, 1100: 11}
    with gzip.open(output / dbsnp.NOT_FORMED, "rt") as stream:
        assert len(stream.readlines()) == 4
    with pytest.raises(FileExistsError):
        dbsnp.derive_dbsnp_rsids(
            vcf, merged_json, genome_path, output, command="test", version="test"
        )


# --- a Store's indexes ---------------------------------------------------------------


def test_the_rsid_index_is_sorted_with_its_rows_and_skips_unnamed_rows() -> None:
    rsids = np.array([30, 0, 10, 30, 20], dtype=np.uint32)
    named = np.array([True, False, True, True, True])
    values, rows = rsid_index(rsids, named)
    assert values.tolist() == [10, 20, 30, 30]
    assert rows.tolist() == [2, 4, 0, 3]
    assert values.dtype == np.uint32 and rows.dtype == np.uint32


def test_the_alias_index_keeps_pairs_whose_current_rsid_the_store_holds() -> None:
    merged = np.array([5, 7, 9], dtype=np.uint32)
    current = np.array([30, 40, 30], dtype=np.uint32)
    store = np.array([10, 20, 30], dtype=np.uint32)
    kept_merged, kept_current = alias_index(merged, current, store)
    assert kept_merged.tolist() == [5, 9] and kept_current.tolist() == [30, 30]


def test_collapse_withholds_a_key_given_two_rsids() -> None:
    keys = np.array([3, 1, 2, 1, 2], dtype=np.uint64)
    rsids = np.array([7, 5, 6, 5, 8], dtype=np.uint32)
    tally = Tally()
    kept, names, disputed = dbsnp.collapse(keys, rsids, tally)
    assert kept.tolist() == [1, 3] and names.tolist() == [5, 7]
    assert disputed == [(2, [6, 8])]
    assert tally.counts["duplicates_collapsed"] == 1


def test_the_cli_derives_once_and_refuses_to_overwrite(
    tmp_path: Path, vcf: Path, genome_path: Path
) -> None:
    import bz2

    from typer.testing import CliRunner

    from opengwasdb.cli.main import app

    merged_json = tmp_path / "refsnp-merged.json.bz2"
    merged_json.write_bytes(bz2.compress(("\n".join(_merge_lines()) + "\n").encode()))
    args = [
        "derive-dbsnp-rsids",
        str(vcf),
        str(merged_json),
        str(tmp_path / "out"),
        "--byte-genome",
        str(genome_path),
        "--workers",
        "2",
    ]
    first = CliRunner().invoke(app, args)
    assert first.exit_code == 0, first.output
    summary = json.loads(first.stdout)
    assert summary["disputes"] == 2
    assert summary["rows"]["snv_rows"] + summary["rows"]["other_rows"] == len(FORMED)
    provenance = DbsnpRsids(tmp_path / "out").provenance
    assert provenance["command"].startswith("opengwasdb derive-dbsnp-rsids ")
    again = CliRunner().invoke(app, args)
    assert again.exit_code == 1
    assert "never overwritten" in again.output
