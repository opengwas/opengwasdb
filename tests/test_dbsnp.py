"""dbSNP's rsids joined on the CPRA: the derivation owner (#524, ADR 0110).

A tiny dbSNP VCF and byte genome are written here, with every case the derivation must
handle planted in them; each test first asserts its planted rows are present, so it
cannot pass by never reaching the path it tests.
"""

from __future__ import annotations

import gzip
import json
import os
from pathlib import Path

import numpy as np
import pysam
import pytest
from ogquery.cpra import to_cpra
from ogquery.genome import ByteGenome, write_byte_genome

from opengwasdb.variants import dbsnp, dbsnp_build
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
    (4, "rs21", "C", "A", "156"),  # rs21 alone names 1:4:C:A, though dropped at 1:15:G:T
    (5, "rs60", "G", "T", "152"),  # the genome carries A: ref_mismatch
    (7, "rs40", "ACA", "A", "153"),  # CA deleted from CACACA, right-shifted: respelt
    (12, "rs61", "C", "T", "153"),  # the genome carries N: off_sequence
    (13, "rs50", "AC", "A,ACC", "154"),  # split: AC/ACC trims to A/AC
    (13, "rs51", "AC", "A", "155"),  # 1:13:AC:A given rs50 and rs51: a dispute
    (15, "rs20", "G", "T", "156"),
    (15, "rs25", "G", "T", "157"),
    (15, "rs21", "G", "T", "156"),  # 1:15:G:T given rs20, rs21 and rs25: named rs20
    (16, "rs30", "T", "A", "157"),
    (16, "rs30", "T", "A", "157"),  # the same name twice: collapsed
    (17, "rs62", "A", ".", "."),  # no ALT
    (18, "rs63", "A", "AN", "157"),  # an N in ALT
    (19, "rs64", "AA", "TA", "157"),  # a biallelic substitution trimmed to an SNV
    (20, "rs53", "A", "G", "157"),
    (20, "rs51", "A", "G", "155"),  # rs51 loses 1:13:AC:A to rs50 but wins 1:20:A:G
]
RECORDS_2 = [(2, "rs80", "C", "G", "157")]
RECORD_UNPLACED = (5, "rs70", "A", "G", "157")

FORMED = {
    "1:3:G:A": 10,
    "1:3:G:C": 10,
    "1:3:GC:G": 41,
    "1:4:C:T": 11,
    "1:4:C:A": 21,  # rs21's own CPRA, though rs21 is dropped at 1:15:G:T
    "1:3:GCA:G": 40,  # respelt from 1:7:ACA:A
    "1:13:A:AC": 50,  # respelt from 1:13:AC:ACC
    "1:16:T:A": 30,
    "1:19:A:T": 64,  # respelt from 1:19:AA:TA
    "2:2:C:G": 80,
    "1:13:AC:A": 50,  # disputed: the lowest of rs50 and rs51
    "1:15:G:T": 20,  # disputed: the lowest of rs20, rs21 and rs25
    "1:20:A:G": 51,  # disputed: the lowest of rs51 and rs53
}
#: Each disputed CPRA's rsids, and the one that names it: the lowest (ADR 0110 §1).
DISPUTED = {
    "1:15:G:T": ("rs20,rs21,rs25", "rs20"),
    "1:13:AC:A": ("rs50,rs51", "rs50"),
    "1:20:A:G": ("rs51,rs53", "rs51"),
}
#: Live rsids dropped at a disputed CPRA that name no CPRA of their own.
DROPPED = {25, 53}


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
    {"refsnp_id": "1300", "into": ["20"]},  # into rs20, which names a disputed CPRA
    {"refsnp_id": "1400", "into": ["25"]},  # into rs25, dropped at 1:15:G:T, naming nothing
    {"refsnp_id": "1500", "into": ["21"]},  # into rs21, dropped there, naming 1:4:C:A alone
    {"refsnp_id": "1600", "into": ["51"]},  # into rs51, which loses one dispute, wins another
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


def _write_merged(path: Path, lines: list[str] | None = None) -> Path:
    import bz2

    lines = _merge_lines() if lines is None else lines
    path.write_bytes(bz2.compress(("\n".join(lines) + "\n").encode()))
    return path


def _derive(vcf: Path, merged_json: Path, genome_path: Path, output: Path):
    return dbsnp.derive_dbsnp_rsids(
        vcf,
        merged_json,
        genome_path,
        output,
        command="test",
        version="test",
        commit="abc123",
        workers=2,
    )


# --- seam 1: the derivation ----------------------------------------------------------


def test_a_genome_without_every_primary_contig_is_refused(tmp_path: Path, vcf: Path) -> None:
    partial = write_byte_genome(
        tmp_path / "partial.bytes", [("1", [CONTIG_1])], assembly="GRCh38", provenance={}
    )
    with pytest.raises(dbsnp.DbsnpError, match="holds no 2"):
        dbsnp.derive_dbsnp_rsids(
            vcf,
            tmp_path / "unread.json.bz2",
            partial,
            tmp_path / "out",
            command="t",
            version="t",
            commit="t",
        )
    assert not (tmp_path / "out").exists() and not list(tmp_path.glob(".out.partial-*"))


def test_the_planted_rows_reach_the_derivation(genome: ByteGenome) -> None:
    """The fixture is meaningful: the genome holds what the planted rows assume."""
    assert genome.fetch("1", 2, 9) == "GCACACA"
    assert genome.fetch("1", 11, 12) == "N"
    assert genome.fetch("1", 4, 5) == "A"  # rs60 declares G here
    assert to_cpra("1", 7, "ACA", "A", sequence=genome, declared_ref="a1").cpra == "1:3:GCA:G"
    assert sum(len(r[3].split(",")) for r in RECORDS_1) == 21
    assert [r[1] for r in RECORDS_1 if r[0] == 15] == ["rs20", "rs25", "rs21"]


def test_derive_contig_splits_drops_names_disputes_and_counts(genome: ByteGenome) -> None:
    table = dbsnp.derive_contig("1", [_line(r) for r in RECORDS_1], genome)
    counts = table.tally.counts
    assert counts["records"] == len(RECORDS_1)
    assert counts["rows"] == 21
    assert counts["not_formed.ref_mismatch"] == 1
    assert counts["not_formed.off_sequence"] == 1
    assert counts["not_formed.alt_missing"] == 1
    assert counts["not_formed.allele_not_acgt"] == 1
    assert counts["respelt.shifted"] == 1
    assert counts["respelt.split_trimmed"] == 1
    assert counts["respelt.trimmed"] == 1
    assert counts["disputes.resolved"] == 3
    assert counts["disputes.rsids_dropped"] == 4
    assert counts["duplicates_collapsed"] == 1
    listed = {cpra: (names, chosen) for cpra, names, chosen in map(_fields, table.disputes)}
    assert listed == DISPUTED
    assert any(line.startswith("shifted\t1:7:ACA:A\t1:3:GCA:G\trs40") for line in table.respelt)
    assert set(table.seen_rsids.tolist()) >= {10, 20, 21, 60, 61, 62, 63}


def _fields(line: str) -> tuple[str, ...]:
    return tuple(line.split("\t"))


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
    # Digits other than ASCII's (a superscript two, Arabic-Indic one-two) are no rs
    # number: `int` would read the second as 12, another rsid's (#543 review). Nor is
    # one of more digits than any rsid has, 4,301 of which `int` refuses to read.
    for bad in (
        "rs", "rs0", "rs01", "ss12", "rs1;rs2", "12", "rs\u00b2", "rs\u0661\u0662",
        "rs" + "9" * 21, "rs" + "1" * 4_301,
    ):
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
    named = np.array([10, 11, 20, 21, 51], dtype=np.uint32)
    merged, current = keep_resolvable_merges(merged, current, live=live, named=named, tally=tally)
    assert not {10, 1200, 1400} & set(merged.tolist())
    # A merge into a dropped duplicate follows it (ADR 0110 §3): it finds the CPRA the
    # duplicate alone names (rs21), or the CPRA it wins in another dispute (rs51), and
    # nothing where the duplicate names none (rs25).
    pairs = dict(zip(merged.tolist(), current.tolist(), strict=True))
    assert (pairs[1500], pairs[1600]) == (21, 51)
    assert tally.counts["dropped.merged_rsid_live"] == 1
    assert tally.counts["dropped.current_not_named"] == 2


# --- seam 3: sorting, lookup and the derived table ------------------------------------


def test_the_derived_table_is_sorted_and_finds_each_planted_cpra(
    tmp_path: Path, vcf: Path, genome_path: Path
) -> None:
    merged_json = tmp_path / "refsnp-merged.json.bz2"
    _write_merged(merged_json)
    output = tmp_path / "derived"
    derived = _derive(vcf, merged_json, genome_path, output)
    assert derived.path == output and not list(tmp_path.glob(".derived.partial-*"))
    table = DbsnpRsids(output)
    assert np.all(np.diff(table.snv_key.astype(np.int64)) > 0)
    # 1:4:C:G and 1:3:GC:T share a site and REF with a row the table holds, not its ALT
    asked = [*FORMED, "1:4:C:G", "1:3:GC:T", "1:3:GC:GT", "1:5:A:T", "1:7:ACA:A"]
    assert {"1:4:C:T", "1:3:GC:G"} <= set(FORMED)
    found = table.lookup(asked)
    for i, cpra in enumerate(asked):
        expected = FORMED.get(cpra)
        assert bool(found.named[i]) == (expected is not None), cpra
        if expected is not None:
            assert int(found.rsid[i]) == expected, cpra
        assert bool(found.disputed[i]) == (cpra in DISPUTED), cpra
    assert 70 not in {int(r) for r in found.rsid}  # the unplaced contig's row
    # A dropped rsid is no name and no alias: an rsid query finds nothing for it.
    held = {*table.snv_rsid.tolist(), *table.other_rsid.tolist(), *table.merged_rsid.tolist()}
    assert {20, 21, 50, 51} <= held and not DROPPED & held
    provenance = table.provenance
    assert provenance["byte_genome"]["sequence_digest"] == ByteGenome.open(genome_path).digest()
    assert provenance["dbsnp"]["dbSNP_BUILD_ID"] == "157"
    assert len(provenance["dbsnp"]["vcf"]["sha256"]) == 64
    assert provenance["dbsnp"]["vcf_index"]["path"] == f"{vcf}.tbi"
    assert provenance["excluded_contigs"]["records_by_contig"] == {"NT_187361.1": 1}
    assert provenance["opengwasdb_commit"] == "abc123"
    assert provenance["rows"]["snv_rows"] + provenance["rows"]["other_rows"] == len(FORMED)
    assert provenance["disputes"] == {"resolved": 3, "rsids_dropped": 4}
    with gzip.open(output / dbsnp.DISPUTES, "rt") as stream:
        assert {line.split("\t")[0]: tuple(line.rstrip("\n").split("\t")[1:])
                for line in stream} == DISPUTED
    assert provenance["max_rsid_by_dbsnp_build"]["157"] == 80
    assert dict(
        zip(table.merged_rsid.tolist(), table.merged_current_rsid.tolist(), strict=True)
    ) == {100: 11, 200: 11, 1000: 11, 1100: 11, 1300: 20, 1500: 21, 1600: 51}
    with gzip.open(output / dbsnp.NOT_FORMED, "rt") as stream:
        assert len(stream.readlines()) == 4
    with pytest.raises(FileExistsError):
        _derive(vcf, merged_json, genome_path, output)


# --- a Store's indexes ---------------------------------------------------------------


def test_the_rsid_index_is_sorted_with_its_rows_and_skips_unnamed_rows() -> None:
    rsids = np.array([30, 0, 10, 30, 20], dtype=np.uint32)
    named = np.array([True, False, True, True, True])
    values, rows = rsid_index(rsids, named)
    assert values.tolist() == [10, 20, 30, 30]
    assert rows.tolist() == [2, 4, 0, 3]
    assert values.dtype == np.uint32 and rows.dtype == np.int32


def test_the_alias_index_keeps_pairs_whose_current_rsid_the_store_holds() -> None:
    merged = np.array([5, 7, 9], dtype=np.uint32)
    current = np.array([30, 40, 30], dtype=np.uint32)
    store = np.array([10, 20, 30], dtype=np.uint32)
    kept_merged, kept_current = alias_index(merged, current, store)
    assert kept_merged.tolist() == [5, 9] and kept_current.tolist() == [30, 30]


def test_collapse_names_a_key_given_several_rsids_by_the_lowest() -> None:
    """Key 2 is given rs9, rs6 and rs8: rs6 names it. rs8, dropped there, alone names key 4."""
    keys = np.array([3, 1, 2, 1, 2, 2, 4], dtype=np.uint64)
    rsids = np.array([7, 5, 9, 5, 6, 8, 8], dtype=np.uint32)
    tally = Tally()
    kept, names, disputed = dbsnp.collapse(keys, rsids, tally)
    assert kept.tolist() == [1, 2, 3, 4] and names.tolist() == [5, 6, 7, 8]
    assert disputed == [(2, [6, 8, 9])]
    assert tally.counts["duplicates_collapsed"] == 1


def test_the_cli_derives_once_and_refuses_to_overwrite(
    tmp_path: Path, vcf: Path, genome_path: Path
) -> None:
    from typer.testing import CliRunner

    from opengwasdb.cli.main import app

    merged_json = _write_merged(tmp_path / "refsnp-merged.json.bz2")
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
    assert (summary["disputes"], summary["rsids_dropped"]) == (3, 4)
    assert summary["rows"]["snv_rows"] + summary["rows"]["other_rows"] == len(FORMED)
    provenance = DbsnpRsids(tmp_path / "out").provenance
    assert provenance["command"].startswith("opengwasdb derive-dbsnp-rsids ")
    again = CliRunner().invoke(app, args)
    assert again.exit_code == 1
    assert "never overwritten" in again.output


def test_sorted_unique_is_np_unique() -> None:
    pieces = [np.array([5, 3, 3], dtype=np.uint32), np.array([9, 1, 5], dtype=np.uint32)]
    assert dbsnp.sorted_unique(pieces).tolist() == [1, 3, 5, 9]
    assert dbsnp.sorted_unique([np.zeros(0, dtype=np.uint32)]).tolist() == []


# --- review round 1 ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "cpra",
    [
        "1:4294967300:C:T",  # 2**32 + 4: packs as 1:4:C:T if masked
        "1:4294967296:C:T",
        "1:0:C:T",
        "1:04:C:T",
        "1:\u00b2:C:T",
        "chr1:4:C:T",
        "23:4:C:T",
        "HLA-A:4:C:T",
    ],
)
def test_a_cpra_whose_key_would_not_be_exact_is_refused(cpra: str) -> None:
    with pytest.raises(dbsnp.DbsnpError):
        dbsnp.split_cpra(cpra)


def test_a_value_past_its_packed_field_is_refused_not_masked() -> None:
    assert dbsnp.split_cpra("1:4294967295:C:T")[1] == 2**32 - 1
    assert dbsnp.snv_keys(1, 4, 1, 3) != dbsnp.snv_keys(1, 2**32 - 1, 1, 3)
    for bad in (
        lambda: dbsnp.snv_keys(1, 2**32 + 4, 1, 3),
        lambda: dbsnp.snv_keys(2**28, 4, 1, 3),
        lambda: dbsnp.snv_keys(1, 4, 4, 3),
        lambda: dbsnp.snv_keys(1, -1, 1, 3),
        lambda: dbsnp.site_keys(1, 2**32 + 4),
    ):
        with pytest.raises(dbsnp.DbsnpError, match="does not fit"):
            bad()


def test_a_lookup_past_the_position_field_is_refused_not_found(
    tmp_path: Path, vcf: Path, genome_path: Path
) -> None:
    table = DbsnpRsids(
        _derive(vcf, _write_merged(tmp_path / "m.json.bz2"), genome_path, tmp_path / "derived").path
    )
    assert int(table.lookup(["1:4:C:T"]).rsid[0]) == 11  # what a masked key would find
    with pytest.raises(dbsnp.DbsnpError):
        table.lookup(["1:4294967300:C:T"])


def test_a_merge_into_rs0_is_refused_and_counted() -> None:
    lines = [
        json.dumps({"refsnp_id": "1300", "merged_snapshot_data": {"merged_into": ["0"]}}),
        json.dumps({"refsnp_id": "1400", "merged_snapshot_data": {"merged_into": ["1300"]}}),
    ]
    merged, target, tally = read_merge_links(lines)
    assert tally.counts["refused.target_zero"] == 1
    merged, current = resolve_merges(merged, target, tally)
    assert len(merged) == 0
    assert tally.counts["refused.via_refused"] == 1


def _chain(start: int, links: int) -> list[str]:
    return [
        json.dumps(
            {
                "refsnp_id": str(start + i),
                "merged_snapshot_data": {"merged_into": [str(start + i + 1)]},
            }
        )
        for i in range(links)
    ]


@pytest.mark.parametrize("links", [65, 300])
def test_a_long_acyclic_chain_resolves_to_its_end(links: int) -> None:
    merged, target, tally = read_merge_links(_chain(1000, links))
    assert len(merged) == links
    merged, current = resolve_merges(merged, target, tally)
    assert merged.tolist() == list(range(1000, 1000 + links))
    assert set(current.tolist()) == {1000 + links}
    assert tally.counts["refused.cycle"] == 0
    assert tally.counts["chains_followed"] == links - 1


def test_a_real_cycle_and_a_chain_into_it_are_refused() -> None:
    lines = [
        *_chain(10, 99),
        json.dumps({"refsnp_id": "109", "merged_snapshot_data": {"merged_into": ["10"]}}),
        json.dumps({"refsnp_id": "5", "merged_snapshot_data": {"merged_into": ["50"]}}),
        *_chain(500, 2),
    ]
    merged, target, tally = read_merge_links(lines)
    merged, current = resolve_merges(merged, target, tally)
    assert dict(zip(merged.tolist(), current.tolist(), strict=True)) == {500: 502, 501: 502}
    assert tally.counts["refused.cycle"] == 101  # 100 on the cycle, 5 leading into it


def _write_bcftools(tmp_path: Path, body: str) -> str:
    script = tmp_path / "bcftools"
    script.write_text("#!/bin/sh\n" + body)
    script.chmod(0o755)
    return str(script)


def test_a_query_that_floods_stderr_cannot_stall(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Far more stderr than a pipe holds, written before any stdout: read from a pipe
    after stdout, it stalls the query; sent to a file, it cannot."""
    import threading

    flood = "head -c 4000000 /dev/zero | tr '\\0' x >&2\nprintf '1\\trs1\\tA\\tC\\t157\\n'\n"
    monkeypatch.setattr(dbsnp, "_bcftools", lambda: _write_bcftools(tmp_path, flood))
    lines: list[str] = []
    reader = threading.Thread(
        target=lambda: lines.extend(dbsnp.contig_lines(tmp_path / "x.vcf.gz", "NC_000001.11")),
        daemon=True,
    )
    reader.start()
    reader.join(timeout=20)
    assert not reader.is_alive(), "contig_lines stalled on a full stderr pipe"
    assert lines == ["1\trs1\tA\tC\t157\n"]


def test_a_failed_query_raises_with_its_diagnostic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    failing = "echo 'region not found' >&2\nexit 3\n"
    monkeypatch.setattr(dbsnp, "_bcftools", lambda: _write_bcftools(tmp_path, failing))
    with pytest.raises(dbsnp.DbsnpError, match="region not found"):
        list(dbsnp.contig_lines(tmp_path / "x.vcf.gz", "NC_000001.11"))


def _derived_table(tmp_path: Path, vcf: Path, genome_path: Path, *, legacy: bool = False) -> Path:
    """A derived table; ``legacy`` strips `order_verified` (as `cpra-rsids-v4` has none), so
    opening it scans the order in full and trusts no recorded size or mtime (#536)."""
    merged_json = _write_merged(tmp_path / "refsnp-merged.json.bz2")
    path = _derive(vcf, merged_json, genome_path, tmp_path / "derived").path
    if legacy:
        provenance = json.loads((path / dbsnp.PROVENANCE).read_text())
        assert dbsnp.ORDER_VERIFIED in provenance
        del provenance[dbsnp.ORDER_VERIFIED]
        (path / dbsnp.PROVENANCE).write_text(json.dumps(provenance))
    return path


def _spoil_lines(old: str, new: str):
    """A spoiler of `disputes.tsv.gz` that replaces line ``old`` (which it asserts is there)
    by ``new``, or appends ``new`` where ``old`` is empty."""

    def spoil(lines: list[str]) -> list[str]:
        if not old:
            return [*lines, new]
        assert old in lines
        return [new if line == old else line for line in lines]

    return spoil


def _set_version(value: object):
    def spoil(provenance: dict) -> dict:
        assert provenance["format_version"] == dbsnp.FORMAT_VERSION == 2
        if value is _ABSENT:
            del provenance["format_version"]
        else:
            provenance["format_version"] = value
        return provenance

    return spoil


_ABSENT = object()
_NOT_LEAST = "two or more distinct rsids and name their least"
_RS20 = "1:15:G:T\trs20,rs21,rs25\trs20"


@pytest.mark.parametrize(
    ("name", "spoil", "message"),
    [
        (dbsnp.SNV_KEY, lambda a: a[::-1].copy(), "does not rise strictly"),
        (dbsnp.MERGED_RSID, lambda a: a[::-1].copy(), "does not rise strictly"),
        (dbsnp.OTHER_SITE, lambda a: a[::-1].copy(), "falls"),
        (dbsnp.SNV_KEY, lambda a: a.astype(np.int64), "not one-dimensional"),
        (dbsnp.SNV_RSID, lambda a: a.reshape(-1, 1), "not one-dimensional"),
        (dbsnp.SNV_RSID, lambda a: np.where(np.arange(len(a)) == 0, 0, a).astype(a.dtype), "rs0"),
        # A table derived when a dispute was withheld (version 1, `cpra-rsids-v3`), or of
        # no version, or one whose version is not the integer 2 (ADR 0110 §1, #541).
        (dbsnp.PROVENANCE, _set_version(1), "format_version 1; this engine reads 2"),
        (dbsnp.PROVENANCE, _set_version(True), "format_version True; this engine reads 2"),
        (dbsnp.PROVENANCE, _set_version(2.0), "format_version 2.0; this engine reads 2"),
        (dbsnp.PROVENANCE, _set_version(_ABSENT), "declares no format_version"),
        # A dispute's chosen rsid is the numeric least of those listed, and the one held.
        (dbsnp.DISPUTES, _spoil_lines(_RS20, "1:15:G:T\trs20,rs21,rs25"), _NOT_LEAST),
        (dbsnp.DISPUTES, _spoil_lines(_RS20, "1:15:G:T\trs20,rs21,rs25\trs21"), _NOT_LEAST),
        (dbsnp.DISPUTES, _spoil_lines(_RS20, "1:15:G:T\trs25,rs20,rs21\trs25"), _NOT_LEAST),
        (dbsnp.DISPUTES, _spoil_lines(_RS20, "1:15:G:T\trs20,rs20\trs20"), _NOT_LEAST),
        (dbsnp.DISPUTES, _spoil_lines("", "1:15:G:T\trs20,rs99\trs20"), "1:15:G:T is listed twice"),
        (dbsnp.DISPUTES, _spoil_lines(_RS20, "1:15:G:T\trs19,rs20\trs19"), "rs19, but .* rs20"),
        (dbsnp.DISPUTES, _spoil_lines("", "1:4:C:G\trs7,rs8\trs7"), "1:4:C:G .*rs7, but .* none"),
    ],
)
def test_a_table_its_lookup_would_misread_refuses_to_open(
    tmp_path: Path, vcf: Path, genome_path: Path, name: str, spoil, message: str
) -> None:
    path = _derived_table(tmp_path, vcf, genome_path, legacy=True)
    asked = ["1:15:G:T", "1:13:AC:A", "1:4:C:G"]
    found = DbsnpRsids(path).lookup(asked)  # it opens and reads as derived
    assert found.rsid.tolist() == [20, 50, 0] and found.disputed.tolist() == [True, True, False]
    if name == dbsnp.DISPUTES:
        with gzip.open(path / name, "rt") as stream:
            lines = stream.read().splitlines()
        with gzip.open(path / name, "wt") as stream:
            stream.write("".join(f"{line}\n" for line in spoil(lines)))
    elif name == dbsnp.PROVENANCE:
        spoilt = spoil(json.loads((path / name).read_text()))
        (path / name).write_text(json.dumps(spoilt))
    else:
        original = np.load(path / name)
        spoiled = spoil(original)
        assert len(original) > 1
        assert (spoiled.dtype, spoiled.shape) != (original.dtype, original.shape) or not (
            np.array_equal(spoiled, original)
        )
        np.save(path / name, spoiled)
    with pytest.raises(dbsnp.UnreadableDbsnpRsids, match=message):
        DbsnpRsids(path).lookup(asked)


def test_a_site_whose_alleles_are_out_of_order_refuses_to_open(
    tmp_path: Path, vcf: Path, genome_path: Path
) -> None:
    """Two rows of one site swapped: the sites still rise, the REF:ALT bytes do not."""
    path = _derived_table(tmp_path, vcf, genome_path, legacy=True)
    table = DbsnpRsids(path)
    site, offsets = np.asarray(table.other_site), np.asarray(table.other_alleles_offsets)
    utf8 = np.asarray(table.other_alleles_utf8)
    pairs = [dbsnp.alleles_at(utf8, offsets, i) for i in range(len(site))]
    shared = [i for i in range(len(site) - 1) if site[i] == site[i + 1]]
    assert shared, "the fixture plants a site with two rows that are not SNVs"
    i = shared[0]
    pairs[i], pairs[i + 1] = pairs[i + 1], pairs[i]
    np.save(path / dbsnp.OTHER_ALLELES_UTF8, np.frombuffer(b"".join(pairs), np.uint8))
    lengths = np.array([len(p) for p in pairs], dtype=np.uint64)
    np.save(
        path / dbsnp.OTHER_ALLELES_OFFSETS,
        np.concatenate([np.zeros(1, np.uint64), np.cumsum(lengths, dtype=np.uint64)]),
    )
    with pytest.raises(dbsnp.UnreadableDbsnpRsids, match="REF:ALT order"):
        DbsnpRsids(path)


# --- #536: verify once at derivation, check the recorded identity on each open ----------


def _change_keeping_size_and_mtime(path: Path, name: str, edit) -> None:
    """Rewrite array ``name`` through ``edit`` so its size and mtime are what they were."""
    before = (path / name).stat()
    np.save(path / name, edit(np.load(path / name)))
    os.utime(path / name, ns=(before.st_atime_ns, before.st_mtime_ns))
    after = (path / name).stat()
    assert (after.st_size, after.st_mtime_ns) == (before.st_size, before.st_mtime_ns)


def _record_sha256(path: Path, name: str) -> None:
    """Make the provenance's receipt for ``name`` match the file, as a careful forger would."""
    import hashlib

    provenance = json.loads((path / dbsnp.PROVENANCE).read_text())
    provenance["outputs"][name]["sha256"] = hashlib.sha256((path / name).read_bytes()).hexdigest()
    (path / dbsnp.PROVENANCE).write_text(json.dumps(provenance))


def test_a_derived_table_records_each_files_size_mtime_and_the_order_check(
    tmp_path: Path, vcf: Path, genome_path: Path
) -> None:
    path = _derived_table(tmp_path, vcf, genome_path)
    provenance = json.loads((path / dbsnp.PROVENANCE).read_text())
    assert provenance[dbsnp.ORDER_VERIFIED] == {"engine_version": "test"}
    for name, entry in provenance["outputs"].items():
        stat = (path / name).stat()
        assert (entry["bytes"], entry["mtime_ns"]) == (stat.st_size, stat.st_mtime_ns), name
    assert {dbsnp.SNV_KEY, dbsnp.DISPUTES} <= set(provenance["outputs"])


def test_derivation_refuses_to_publish_a_table_whose_own_receipt_is_incomplete(
    tmp_path: Path, vcf: Path, genome_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = dbsnp._output_checksums

    def drops_a_key(pool: object, out: Path) -> dict:
        outputs = real(pool, out)
        del outputs[dbsnp.NOT_FORMED]["mtime_ns"]
        return outputs

    monkeypatch.setattr(dbsnp, "_output_checksums", drops_a_key)
    merged_json = _write_merged(tmp_path / "refsnp-merged.json.bz2")
    with pytest.raises(dbsnp.DbsnpError, match=rf"{dbsnp.NOT_FORMED} receipt lacks mtime_ns"):
        _derive(vcf, merged_json, genome_path, tmp_path / "derived")
    assert not (tmp_path / "derived").exists()


@pytest.mark.parametrize("change", ["size", "mtime"])
def test_opening_a_table_whose_file_size_or_mtime_changed_is_refused_naming_the_file(
    tmp_path: Path, vcf: Path, genome_path: Path, change: str
) -> None:
    path = _derived_table(tmp_path, vcf, genome_path)
    DbsnpRsids(path)  # opens as derived
    target = path / dbsnp.OTHER_RSID
    if change == "size":
        np.save(target, np.concatenate([np.load(target), np.array([99], dtype=np.uint32)]))
        # np.save rewrites the mtime too: only the size is the cause being tested
        stat = target.stat()
        recorded = json.loads((path / dbsnp.PROVENANCE).read_text())["outputs"][dbsnp.OTHER_RSID]
        os.utime(target, ns=(stat.st_atime_ns, recorded["mtime_ns"]))
    else:
        stat = target.stat()
        os.utime(target, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    with pytest.raises(dbsnp.UnreadableDbsnpRsids, match=rf"{dbsnp.OTHER_RSID} {change}"):
        DbsnpRsids(path)


def test_a_verified_table_opens_without_the_order_scan_or_a_warning(
    tmp_path: Path, vcf: Path, genome_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import warnings

    path = _derived_table(tmp_path, vcf, genome_path)

    def scanned(*args: object) -> None:
        raise AssertionError("the order scan ran on a table derivation verified")

    monkeypatch.setattr(dbsnp, "table_order_problem", scanned)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert DbsnpRsids(path).verified


def test_a_table_without_provenance_is_refused_and_one_without_the_new_fields_scans_in_full(
    tmp_path: Path, vcf: Path, genome_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _derived_table(tmp_path, vcf, genome_path, legacy=True)
    scans = []
    real = dbsnp.table_order_problem
    monkeypatch.setattr(dbsnp, "table_order_problem", lambda *a: scans.append(1) or real(*a))
    with pytest.warns(UserWarning, match="derive it again|Derive it again"):
        table = DbsnpRsids(path)
    assert scans and not table.verified
    (path / dbsnp.PROVENANCE).unlink()
    with pytest.raises(dbsnp.UnreadableDbsnpRsids, match="no readable provenance.json"):
        DbsnpRsids(path)


def test_validate_reference_passes_a_clean_table_and_finds_what_an_open_cannot(
    tmp_path: Path, vcf: Path, genome_path: Path
) -> None:
    clean = _derived_table(tmp_path, vcf, genome_path)
    assert dbsnp.validate_reference(clean) == []
    before = {p.name: p.read_bytes() for p in clean.iterdir()}
    # An edit that kept size and mtime: the open trusts the record, the re-check does not.
    _change_keeping_size_and_mtime(
        clean, dbsnp.SNV_RSID, lambda a: np.where(np.arange(len(a)) == 0, a + 1000, a)
    )
    assert DbsnpRsids(clean).verified
    problems = dbsnp.validate_reference(clean)
    assert len(problems) == 1 and problems[0].startswith(f"{dbsnp.SNV_RSID}: SHA-256")
    assert before.keys() == {p.name for p in clean.iterdir()}  # it wrote nothing
    assert {p.name: p.read_bytes() for p in clean.iterdir() if p.name != dbsnp.SNV_RSID} == {
        n: b for n, b in before.items() if n != dbsnp.SNV_RSID
    }


def test_validate_reference_finds_a_planted_order_fault_a_forged_receipt_hides(
    tmp_path: Path, vcf: Path, genome_path: Path
) -> None:
    path = _derived_table(tmp_path, vcf, genome_path)
    _change_keeping_size_and_mtime(path, dbsnp.SNV_KEY, lambda a: a[::-1].copy())
    _record_sha256(path, dbsnp.SNV_KEY)  # the hash now agrees; only the scan can tell
    DbsnpRsids(path)  # an open does not look: the scan was done at derivation
    assert any("does not rise strictly" in p for p in dbsnp.validate_reference(path))


def test_validate_reference_reports_a_changed_mtime_and_an_order_fault_together(
    tmp_path: Path, vcf: Path, genome_path: Path
) -> None:
    path = _derived_table(tmp_path, vcf, genome_path)
    target = path / dbsnp.SNV_KEY
    np.save(target, np.load(target)[::-1].copy())  # same size; the mtime moves with the write
    _record_sha256(path, dbsnp.SNV_KEY)
    recorded = json.loads((path / dbsnp.PROVENANCE).read_text())["outputs"][dbsnp.SNV_KEY]
    assert target.stat().st_mtime_ns != recorded["mtime_ns"]
    problems = dbsnp.validate_reference(path)
    assert any(p.startswith(f"{dbsnp.SNV_KEY} mtime_ns is") for p in problems), problems
    assert any("does not rise strictly" in p for p in problems), problems

    # A file the re-check cannot read costs it that file's findings, not the others'.
    with gzip.open(path / dbsnp.DISPUTES, "rb") as stream:
        whole = stream.read()
    (path / dbsnp.DISPUTES).unlink()
    gone = dbsnp.validate_reference(path)
    assert any(p.startswith(f"{dbsnp.DISPUTES} is unreadable") for p in gone), gone
    assert any(p.startswith(f"{dbsnp.SNV_KEY} mtime_ns is") for p in gone), gone
    (path / dbsnp.DISPUTES).write_bytes(gzip.compress(whole)[:-12])  # a truncated gzip
    cut = dbsnp.validate_reference(path)
    assert any(p.startswith(f"{dbsnp.DISPUTES} is unreadable") for p in cut), cut
    assert any(p.startswith(f"{dbsnp.SNV_KEY} mtime_ns is") for p in cut), cut
    assert any("does not rise strictly" in p for p in cut), cut


def test_the_digests_are_the_recorded_ones_only_while_the_receipt_the_files_are_held_to_agrees(
    tmp_path: Path, vcf: Path, genome_path: Path
) -> None:
    """One check on every path: a receipt replaced after the open is read, and held to the
    files, by the same call that returns its digests."""
    path = _derived_table(tmp_path, vcf, genome_path)
    table = DbsnpRsids(path)
    digests = dbsnp_build.dbsnp_input_digests(table)
    outputs = json.loads((path / dbsnp.PROVENANCE).read_text())["outputs"]
    assert digests[f"dbsnp/{dbsnp.SNV_RSID}"] == outputs[dbsnp.SNV_RSID]["sha256"]
    receipt = json.loads((path / dbsnp.PROVENANCE).read_text())
    receipt["outputs"][dbsnp.SNV_RSID].update(
        sha256="f" * 64, mtime_ns=receipt["outputs"][dbsnp.SNV_RSID]["mtime_ns"] + 1
    )
    (path / dbsnp.PROVENANCE).write_text(json.dumps(receipt))
    with pytest.raises(dbsnp.UnreadableDbsnpRsids, match=rf"{dbsnp.SNV_RSID} mtime_ns is"):
        dbsnp_build.dbsnp_input_digests(table)
    with pytest.raises(dbsnp.UnreadableDbsnpRsids, match=rf"{dbsnp.SNV_RSID} mtime_ns is"):
        dbsnp_build.dbsnp_input_identities(path)


def test_the_identities_are_what_was_compared_not_a_second_look_at_the_file(
    tmp_path: Path, vcf: Path, genome_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A file that grows after its stat matched the receipt comes back as the receipt
    records it, never with a new size beside the old SHA-256."""
    path = _derived_table(tmp_path, vcf, genome_path)
    recorded = json.loads((path / dbsnp.PROVENANCE).read_text())["outputs"][dbsnp.SNV_RSID]
    target = path / dbsnp.SNV_RSID
    real, stats = Path.stat, []

    def stat_then_grow(self: Path, *args: object, **kwargs: object) -> os.stat_result:
        found = real(self, *args, **kwargs)
        if self == target:
            stats.append(found.st_size)
            if len(stats) == 1:
                with self.open("ab") as stream:
                    stream.write(b"\0")
        return found

    monkeypatch.setattr(Path, "stat", stat_then_grow)
    identity = dbsnp_build.dbsnp_input_identities(path)[f"dbsnp/{dbsnp.SNV_RSID}"]
    monkeypatch.undo()
    assert stats and target.stat().st_size == recorded["bytes"] + 1  # it did grow
    assert (identity["size"], identity["mtime_ns"], identity["sha256"]) == (
        recorded["bytes"], recorded["mtime_ns"], recorded["sha256"])


@pytest.mark.parametrize("key", ["bytes", "mtime_ns", "sha256"])
@pytest.mark.parametrize("name", [dbsnp.NOT_FORMED, dbsnp.RESPELT, dbsnp.SNV_KEY])
def test_a_verified_table_whose_receipt_lacks_a_key_for_any_file_is_refused(
    tmp_path: Path, vcf: Path, genome_path: Path, name: str, key: str
) -> None:
    path = _derived_table(tmp_path, vcf, genome_path)
    receipt = json.loads((path / dbsnp.PROVENANCE).read_text())
    assert {"bytes", "mtime_ns", "sha256"} <= set(receipt["outputs"][name])
    del receipt["outputs"][name][key]
    (path / dbsnp.PROVENANCE).write_text(json.dumps(receipt))
    with pytest.raises(dbsnp.UnreadableDbsnpRsids, match=rf"{name} .*{key}"):
        DbsnpRsids(path)


def test_the_cli_validate_reference_exits_one_naming_the_problem(
    tmp_path: Path, vcf: Path, genome_path: Path
) -> None:
    from typer.testing import CliRunner

    from opengwasdb.cli.main import app

    path = _derived_table(tmp_path, vcf, genome_path)
    clean = CliRunner().invoke(app, ["validate-reference", "--dbsnp", str(path)])
    assert clean.exit_code == 0, clean.output
    _change_keeping_size_and_mtime(path, dbsnp.MERGED_RSID, lambda a: a + 1)
    bad = CliRunner().invoke(app, ["validate-reference", "--dbsnp", str(path)])
    assert bad.exit_code == 1 and f"{dbsnp.MERGED_RSID}: SHA-256" in bad.output


def test_a_long_shared_prefix_is_ordered_by_its_whole_bytes() -> None:
    """Two rows of one site agreeing on their first 8 bytes are compared in full."""
    pairs = [b"A:CCCCCCCA", b"A:CCCCCCCC"]
    utf8 = np.frombuffer(b"".join(pairs), np.uint8)
    offsets = np.array([0, 10, 20], dtype=np.uint64)
    site = np.array([7, 7], dtype=np.uint64)
    empty = np.zeros(0, dtype=np.uint64)
    merged = np.zeros(0, dtype=np.uint32)
    assert dbsnp.table_order_problem(empty, site, utf8, offsets, merged) is None
    swapped = np.frombuffer(b"".join(pairs[::-1]), np.uint8)
    assert "REF:ALT order" in str(dbsnp.table_order_problem(empty, site, swapped, offsets, merged))


def test_one_input_derives_the_same_bytes_and_records_them(
    tmp_path: Path, vcf: Path, genome_path: Path
) -> None:
    import hashlib

    merged_json = _write_merged(tmp_path / "refsnp-merged.json.bz2")
    first = _derive(vcf, merged_json, genome_path, tmp_path / "first")
    second = _derive(vcf, merged_json, genome_path, tmp_path / "second")
    outputs = first.provenance["outputs"]
    names = sorted(p.name for p in first.path.iterdir() if p.name != dbsnp.PROVENANCE)
    assert sorted(outputs) == names and dbsnp.DISPUTES in names
    for name in names:
        data = (first.path / name).read_bytes()
        assert data == (second.path / name).read_bytes(), name
        assert hashlib.sha256(data).hexdigest() == outputs[name]["sha256"], name
    # the mtime is when each file was written, so it differs between derivations
    assert {n: {k: v for k, v in e.items() if k != "mtime_ns"}
            for n, e in second.provenance["outputs"].items()} == {
        n: {k: v for k, v in e.items() if k != "mtime_ns"} for n, e in outputs.items()}
    for name in (dbsnp.DISPUTES, dbsnp.NOT_FORMED, dbsnp.RESPELT):
        header = (first.path / name).read_bytes()[:10]
        # Two derivations in one second share a timestamp, so the header is read
        # directly: no modification time, and no file name (FLG.FNAME, 0x08).
        assert header[4:8] == bytes(4) and not header[3] & 0x08, name


@pytest.mark.parametrize("chunk", [1, 2, 3])
def test_the_order_checks_see_a_fall_across_a_chunk_boundary(
    monkeypatch: pytest.MonkeyPatch, chunk: int
) -> None:
    monkeypatch.setattr(dbsnp, "_RISE_CHUNK", chunk)
    monkeypatch.setattr(dbsnp, "_ORDER_CHUNK", chunk)
    assert dbsnp._strictly_rising(np.array([1, 2, 3, 4, 5], dtype=np.uint64))
    for falls_at in range(1, 5):
        values = np.arange(1, 6, dtype=np.uint64)
        values[falls_at] = values[falls_at - 1]
        assert not dbsnp._strictly_rising(values), falls_at
        assert dbsnp._never_falls(values), falls_at
    pairs = [b"A:C", b"A:G", b"A:T", b"A:G"]  # the last pair of the one site falls
    utf8 = np.frombuffer(b"".join(pairs), np.uint8)
    offsets = np.arange(0, 13, 3, dtype=np.uint64)
    site = np.full(4, 9, dtype=np.uint64)
    assert "rows 2 and 3" in str(dbsnp._site_alleles_problem(site, utf8, offsets))


@pytest.mark.parametrize(
    ("pairs", "unrising"),
    [
        ([b"A:C", b"A:C"], 0),  # equal: not strictly rising
        ([b"A:CCCCCCCC", b"A:CCCCCCCC"], 0),  # equal, past one window
        ([b"A:CCCCCC", b"A:CCCCCCA"], None),  # a prefix sorts first
        ([b"A:CCCCCCA", b"A:CCCCCC"], 0),
        ([b"A:" + b"C" * 30 + b"A", b"A:" + b"C" * 30 + b"G"], None),  # told apart in window 3
        ([b"A:" + b"C" * 30 + b"G", b"A:" + b"C" * 30 + b"A"], 0),
        ([b"AC:A", b"A:CC", b"A:C"], 0),  # "AC:A" > "A:CC" as ":" sorts before "C"
    ],
)
def test_rows_of_one_site_are_compared_by_their_whole_bytes(
    pairs: list[bytes], unrising: int | None
) -> None:
    utf8 = np.frombuffer(b"".join(pairs), np.uint8)
    offsets = np.concatenate([[0], np.cumsum([len(p) for p in pairs])]).astype(np.uint64)
    site = np.zeros(len(pairs), dtype=np.uint64)
    expected = None if unrising is None else f"rows {unrising} and {unrising + 1}"
    problem = dbsnp._site_alleles_problem(site, utf8, offsets)
    assert (problem is None) if expected is None else (expected in str(problem))
    assert (pairs == sorted(set(pairs))) == (unrising is None)


def test_the_index_lists_its_contigs_and_a_missing_index_is_refused(
    tmp_path: Path, vcf: Path
) -> None:
    assert dbsnp.index_contigs(vcf) == ["NC_000001.11", "NC_000002.12", "NT_187361.1"]
    assert dbsnp.count_excluded_records(vcf) == {"NT_187361.1": 1}
    bare = tmp_path / "bare.vcf.gz"
    bare.write_bytes(vcf.read_bytes())
    with pytest.raises(dbsnp.DbsnpError, match="no readable tabix index"):
        dbsnp.index_contigs(bare)


# --- round 2: ogquery owns SNV settlement and CPRA spelling ------------------------------


def test_snvs_are_settled_by_to_cpra_snvs_in_bounded_calls(
    genome: ByteGenome, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The derivation reads no REF itself: every SNV is settled by ogquery's
    `to_cpra_snvs`, called on chunks so no call holds a contig's CPRA strings at once,
    and the verdicts do not depend on the chunk size."""
    calls: list[int] = []
    real = dbsnp.to_cpra_snvs

    def spy(chrom, positions, a1, a2, declared_ref, *, genome):
        calls.append(len(positions))
        return real(chrom, positions, a1, a2, declared_ref, genome=genome)

    monkeypatch.setattr(dbsnp, "to_cpra_snvs", spy)
    lines = [_line(r) for r in RECORDS_1]
    whole = dbsnp.derive_contig("1", lines, genome)
    snvs = [(r[2], a) for r in RECORDS_1 for a in r[3].split(",") if len(r[2]) == len(a) == 1]
    assert sum(calls) == sum(1 for _ref, alt in snvs if alt != ".") == 13
    monkeypatch.setattr(dbsnp, "_SNV_CHUNK", 2)
    calls.clear()
    chunked = dbsnp.derive_contig("1", lines, genome)
    assert max(calls) <= 2 and len(calls) > 1
    assert chunked.tally.counts == whole.tally.counts
    assert chunked.snv_key.tolist() == whole.snv_key.tolist()
    assert chunked.not_formed == whole.not_formed


def test_a_dispute_is_spelt_by_format_cpra(
    genome: ByteGenome, monkeypatch: pytest.MonkeyPatch
) -> None:
    spelt: list[tuple[str, int, str, str]] = []
    real = dbsnp.format_cpra

    def spy(chrom: str, pos: int, ref: str, alt: str) -> str:
        spelt.append((chrom, pos, ref, alt))
        return real(chrom, pos, ref, alt)

    monkeypatch.setattr(dbsnp, "format_cpra", spy)
    table = dbsnp.derive_contig("1", [_line(r) for r in RECORDS_1], genome)
    assert {line.split("\t")[0] for line in table.disputes} == set(DISPUTED)
    assert {("1", 15, "G", "T"), ("1", 13, "AC", "A")} <= set(spelt)


# --- where dbSNP places an rsid (#543) ----------------------------------------------------

#: Where the fixture's table places each rsid, as (contig code, position), from the records
#: above: the CPRAs it names by the rsid, and those a dispute lists it at (ADR 0110 §1).
PLACED = {
    10: {(1, 3)},  # 1:3:G:A and 1:3:G:C
    41: {(1, 3)},  # an indel, in the table of other CPRAs
    21: {(1, 4), (1, 15)},  # names 1:4:C:A; dropped at 1:15:G:T, which still places it
    25: {(1, 15)},  # dropped at 1:15:G:T and named nowhere: placed by the dispute alone
    51: {(1, 13), (1, 20)},  # loses 1:13:AC:A to rs50, wins 1:20:A:G
    80: {(2, 2)},
    70: set(),  # its record is on a contig that is not primary
    99999: set(),  # never in the VCF
    1200: set(),  # merged into rs99999, which names nothing, so the table keeps no merge
    # Wider than the table's uint32 rsids: in no table, never read as the rs10 or rs0
    # they would wrap to (#543 review).
    2**32 + 10: set(),
    2**33: set(),
}


@pytest.mark.parametrize("chunk, bucket_bits", [(1 << 24, 22), (2, 1)])
def test_an_rsid_is_placed_at_every_cpra_the_table_names_by_it_or_lists_it_at(
    tmp_path: Path, vcf: Path, genome_path: Path, monkeypatch: pytest.MonkeyPatch,
    chunk: int, bucket_bits: int,
) -> None:
    """The second case scans two rsids at a time through a one-bit filter, so every value
    passes the filter and chunks end mid-contig: the answer is the same."""
    table = DbsnpRsids(
        _derive(vcf, _write_merged(tmp_path / "m.json.bz2"), genome_path, tmp_path / "d").path
    )
    assert int(table.lookup(["1:15:G:T"]).rsid[0]) == 20 and 21 in table.listed_at("1:15:G:T")
    monkeypatch.setattr(dbsnp, "_SCAN_CHUNK", chunk)
    monkeypatch.setattr(dbsnp, "_SCAN_BUCKET_BITS", bucket_bits)
    found = table.placements(PLACED)
    assert {rsid: set(places) for rsid, places in found.items()} == PLACED


def test_the_nearest_placement_follows_a_merge_and_says_where_none_is_on_the_contig(
    tmp_path: Path, vcf: Path, genome_path: Path
) -> None:
    """rs100 was merged (through rs200) into rs11, which names 1:4:C:T; rs1200 into rs99999,
    which names nothing, so the table holds no merge of it; rs80 is on chr2 alone."""
    table = DbsnpRsids(
        _derive(vcf, _write_merged(tmp_path / "m.json.bz2"), genome_path, tmp_path / "d").path
    )
    # An rsid past any table's range (one past int64's, one past uint64's, which wraps to
    # rs100 if narrowed) merges into nothing and is placed nowhere: never an error.
    wide = [2**63, 2**64 + 100]
    assert table.merged_into([100, 1200, *wide]) == {100: 11}
    assert table.placements(wide) == dict.fromkeys(wide, frozenset())
    asked = [(21, "1", 12), (21, "1", 4), (100, "1", 10), (80, "1", 2), (80, "2", 9),
             (1200, "1", 4), (99999, "1", 4), (25, "1", 1), (11, "1", 4), (2**32 + 11, "1", 4),
             *((rsid, "1", 4) for rsid in wide)]
    near = table.nearest_placements(
        [r for r, _, _ in asked], [c for _, c, _ in asked], [p for _, _, p in asked]
    )
    # rs11 names 1:4:C:T; 2**32 + 11, which a uint32 would read as 11, is in no table.
    assert near.held.tolist() == [
        True, True, True, True, True, False, False, True, True, False, False, False,
    ]
    assert near.distance.tolist() == [3, 0, 6, -1, 7, -1, -1, 14, 0, -1, -1, -1]
