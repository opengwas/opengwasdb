"""A GWAS Catalog row its harmoniser could not place is dropped and counted (#410).

In the Catalog's pre-GWAS-SSF layout -- the study's alleles in the main columns,
the harmonised ones in `hm_*` columns -- a row whose `hm_code` is 15 ("No
matching variants in reference VCF; Not orientated") carries `NA` in every
`hm_*` column, and its main-column position is whatever the submitter or an
earlier lift wrote. On real files that position is often wrong: a GRCh37
position left unlifted, or a position on an alt or random scaffold under the
primary chromosome's label (OGS-00011 stored `1:5:G:T rs138647955`, lifted onto
`chr4_GL000008v2_random:5`). Every read path drops such a row and names it
`hm_unplaced`; none falls back to the submitter's position, except a 0.4.0 build's,
which keeps it where that position and its rsid check out against dbSNP (#542, below).

The rows below are copied from real sources: GCST90014325 (`1:5`, `1:2864`) and
GCST90012790 (`1:13124793`, GRCh37 for rs373657650).
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

import pytest
from ogquery.genome import ByteGenome

import opengwasdb.readers.gwas_ssf as gwas_ssf
from opengwasdb.admission import AnalysisRules, Gate, Reason, admission_record_for
from opengwasdb.layouts.dense.build_vcf import build_dense_from_vcf_manifest
from opengwasdb.layouts.hybrid.build import build_hybrid_from_vcf_manifest
from opengwasdb.model.enums import StoredEffectScale
from opengwasdb.readers.gwas_ssf import GWAS_SSF_CAPABILITY, GwasSsfReader
from opengwasdb.readers.interface import StreamTally
from opengwasdb.readers.registry import SourceSpec, open_source_flagging_unplaced
from opengwasdb.variants.axis import VariantAxis
from opengwasdb.variants.dbsnp import DISPUTES, DbsnpRsids
from opengwasdb.variants.reference import CPRA_MARKER
from opengwasdb.variants.routing import LiftedUnion, RoutedColumn, route_variants
from opengwasdb.variants.routing.cpra import CpraSettlement
from tests.cpra_stores import assert_values, manifest_drops, values
from tests.dbsnp_writer_fixtures import primary_genome, study_dbsnp

pytestmark = pytest.mark.assembly_gaps

#: The pre-GWAS-SSF harmonised header, as GCST90014325 spells it.
HEADER = [
    "hm_variant_id", "hm_rsid", "hm_chrom", "hm_pos", "hm_other_allele", "hm_effect_allele",
    "hm_beta", "hm_odds_ratio", "hm_ci_lower", "hm_ci_upper", "hm_effect_allele_frequency",
    "hm_code", "variant_id", "p_value", "chromosome", "base_pair_location", "effect_allele",
    "other_allele", "effect_allele_frequency", "beta", "standard_error", "odds_ratio",
    "ci_lower", "ci_upper",
]
_NA = ["NA"] * 11


def _placed(chrom: str, pos: int, other: str, effect: str, code: str, rsid: str) -> list[str]:
    """A row the harmoniser placed: its `hm_*` cells filled."""
    hm = [f"{chrom}_{pos}_{other}_{effect}", rsid, chrom, str(pos), other, effect, "0.1",
          "NA", "NA", "NA", "0.3"]
    return [*hm, code, rsid, "0.01", chrom, str(pos), effect, other, "0.3", "0.1", "0.05",
            "NA", "NA", "NA"]


def _unplaced(chrom: str, pos: int, effect: str, other: str, rsid: str) -> list[str]:
    """A code-15 row: every `hm_*` cell `NA`, the submitter's position in the main columns."""
    return [*_NA, "15", rsid, "0.8", chrom, str(pos), effect, other, "0.08", "-0.004",
            "0.018", "NA", "NA", "NA"]


ROWS = [
    _placed("1", 1_000_000, "A", "G", "10", "rs1"),
    _placed("1", 2_000_000, "C", "T", "11", "rs2"),
    _unplaced("1", 5, "G", "T", "rs138647955"),
    _unplaced("1", 13_124_793, "A", "G", "rs373657650"),
    _unplaced("1", 2_864, "G", "A", "rs373657650"),
]
PLACED = {"1:1000000:A:G", "1:2000000:C:T"}
PLACED_SITES = {("1", 1_000_000), ("1", 2_000_000)}
#: How each code-15 row is named: ``chromosome:position:other:effect``, as the source spells it.
UNPLACED_KEYS = ["1:5:T:G", "1:13124793:G:A", "1:2864:A:G"]
UNPLACED_POSITIONS = {5, 13_124_793, 2_864}


@pytest.fixture()
def source(tmp_path: Path) -> Path:
    """The rows gzipped with CR LF line ends, as the Catalog ships them."""
    path = tmp_path / "GCST-hm.h.tsv.gz"
    lines = ["\t".join(cells) for cells in [HEADER, *ROWS]]
    path.write_bytes(gzip.compress(("\r\n".join(lines) + "\r\n").encode("utf-8")))
    return path


def test_the_fixture_is_the_hm_columns_layout_with_code_15_rows(source: Path) -> None:
    assert gwas_ssf._declaration(source) == gwas_ssf.HM_COLUMNS_REFERENCE
    with gzip.open(source, "rt", encoding="utf-8") as fh:
        header, *rows = [line.rstrip("\r\n").split("\t") for line in fh]
    code = header.index("hm_code")
    assert sorted(row[code] for row in rows) == ["10", "11", "15", "15", "15"]
    # A code-15 row's position is on a primary chromosome label, so no contig rule drops it.
    position = header.index("base_pair_location")
    assert {int(row[position]) for row in rows if row[code] == "15"} == UNPLACED_POSITIONS


def _faults(tally: StreamTally) -> list[tuple[str, str]]:
    return list(tally.faults.rows)


def test_associations_drop_and_name_each_code_15_row(source: Path) -> None:
    tally = StreamTally()
    associations = list(GwasSsfReader(source).stream_associations(tally))
    assert {(a.chromosome, a.position) for a in associations} == PLACED_SITES
    assert _faults(tally) == [(key, "hm_unplaced") for key in UNPLACED_KEYS]


def test_association_batches_drop_and_name_each_code_15_row(source: Path) -> None:
    tally = StreamTally()
    batches = list(GwasSsfReader(source).stream_association_batches(tally))
    sites = {
        (str(c), int(p))
        for batch in batches
        for c, p in zip(batch.chromosome, batch.position, strict=True)
    }
    assert sites == PLACED_SITES
    assert _faults(tally) == [(key, "hm_unplaced") for key in UNPLACED_KEYS]


def test_the_variant_and_metrics_projections_leave_code_15_rows_out(source: Path) -> None:
    reader = GwasSsfReader(source)
    assert {(v.chromosome, v.position) for v in reader.stream_variants()} == PLACED_SITES
    assert {m.alid for m in reader.stream_metrics()} == PLACED
    assert {str(a) for chunk in reader.stream_metric_chunks() for a in chunk.alid} == PLACED


def test_a_gate_counts_and_logs_the_drops_as_hm_unplaced(source: Path) -> None:
    tally = StreamTally()
    list(GwasSsfReader(source).stream_associations(tally))
    gate = Gate(AnalysisRules("a"))
    gate.streamed(tally)
    assert gate.counts.dropped == {Reason.HM_UNPLACED: 3}
    assert gate.counts.examined == 3
    assert gate.dropped == [(key, Reason.HM_UNPLACED) for key in UNPLACED_KEYS]


def test_a_build_stores_no_code_15_row_at_its_submitted_position(
    tmp_path: Path, source: Path
) -> None:
    manifest = tmp_path / "manifest.tsv"
    manifest.write_text(
        "trait_id\ttrait_name\tfile_path\tn\tstored_effect_scale\toriginal_sd_method"
        "\toriginal_sd\tsource_reader_capability\tsource_assembly\n"
        f"a\tTrait\t{source}\t1000\tlog_or\tbinary_trait\t\t{GWAS_SSF_CAPABILITY}\thg38\n",
        encoding="utf-8",
    )
    store = tmp_path / "store.opengwasdb"
    build_dense_from_vcf_manifest(manifest, store, store_id="s", release_id="r")
    assert {v.alid for v in VariantAxis(store).all()} == PLACED
    record = admission_record_for(store)
    (analysis,) = json.loads((record / "admission.json").read_text())["analyses"]
    assert analysis["dropped"] == {"hm_unplaced": 3}
    assert (analysis["examined"], analysis["admitted"]) == (5, 2)


def _coded(directory: Path, code: str) -> Path:
    """A placed row, and one at `1:2500000` whose `hm_code` is ``code``, every `hm_*` cell NA."""
    row = [*_NA, code, "rs3", "0.5", "1", "2500000", "G", "A", "0.3", "0.1", "0.05",
           "NA", "NA", "NA"]
    path = directory / f"GCST-hm-{code}.h.tsv.gz"
    lines = ["\t".join(cells) for cells in [HEADER, ROWS[0], row]]
    path.write_bytes(gzip.compress(("\r\n".join(lines) + "\r\n").encode("utf-8")))
    return path


def _read_both_ways(path: Path) -> tuple[set[tuple[str, int]], list[tuple[str, str]]]:
    """The sites and faults of the per-row read, asserted equal to the batches'."""
    rows, batches = StreamTally(), StreamTally()
    sites = {(a.chromosome, a.position) for a in GwasSsfReader(path).stream_associations(rows)}
    batched = {
        (str(c), int(p))
        for batch in GwasSsfReader(path).stream_association_batches(batches)
        for c, p in zip(batch.chromosome, batch.position, strict=True)
    }
    assert sites == batched
    assert _faults(rows) == _faults(batches)
    return sites, _faults(rows)


@pytest.mark.parametrize(
    "code",
    [
        # "Required fields are not known; Not orientated" (EBI's harmonisation codes).
        "14",
        # "Multiple matching variants in reference VCF; Not orientated".
        "16",
    ],
)
def test_a_row_of_another_code_the_harmoniser_placed_nowhere_is_dropped(
    tmp_path: Path, code: str
) -> None:
    sites, faults = _read_both_ways(_coded(tmp_path, code))
    assert sites == {("1", 1_000_000)}
    assert faults == [("1:2500000:A:G", "hm_unplaced")]


@pytest.mark.parametrize("code", ["9", "17", "18"])
def test_a_palindrome_code_places_its_row_and_it_is_kept(tmp_path: Path, code: str) -> None:
    sites, faults = _read_both_ways(_coded(tmp_path, code))
    assert sites == {("1", 1_000_000), ("1", 2_500_000)}
    assert faults == []


# A 0.4.0 build checks an unplaced row's raw position against dbSNP (#542).
#
# Owner's ruling (1 Dec 2026): a 0.4.0 build keeps a row whose `hm_code` is 14, 15 or 16
# where the CPRA its raw position forms with the Byte Genome is one dbSNP names, and any
# rsid it carries is dbSNP's for that CPRA (the one it names it by, an rsid merged into
# that one, or one its dispute lists). Every other such row is dropped as before.
#
# The genome is `tests/cpra_genome.py`'s window (100003 T, 100009 G, 100011 C, 100013 C,
# 100015 C, 100016 A, 100019 T). The dbSNP table is `tests/dbsnp_writer_fixtures.py`'s:
# 1:100003:T:C and T:G rs10 (rs100 merged into it), 1:100011:C:T disputed between rs12
# and rs13 (rs12 chosen), 1:100013:C:T rs14, 1:100016:A:G rs16; nothing at 100009 or 100019.


def _unplaced_at(
    chrom: str, pos: int, effect: str, other: str, rsid: str, code: str, beta: float, eaf: float
) -> list[str]:
    """A row of ``code`` whose `hm_*` cells are NA: its main-column position and rsid only."""
    return [*_NA, code, rsid, "0.5", chrom, str(pos), effect, other, str(eaf), str(beta),
            "0.05", "NA", "NA", "NA"]


#: Each unplaced row: (chromosome, position, effect, other, rsid, beta, EAF).
_CHECKED_OUT = [
    # dbSNP names 1:100013:C:T rs14, the row's own rsid. Effect T is ALT: z = 0.1/0.05.
    ("1", 100_013, "T", "C", "rs14", 0.10, 0.2),
    # rs100 was merged into rs10, which names 1:100003:T:C. Effect T is REF: flipped.
    ("1", 100_003, "T", "C", "rs100", 0.15, 0.3),
    # 1:100011:C:T is disputed: rs12 chosen, rs13 the name it beat, listed in disputes.tsv.gz.
    ("1", 100_011, "T", "C", "rs13", 0.20, 0.4),
    # No rsid; dbSNP names the CPRA (rs16).
    ("1", 100_016, "G", "A", "NA", 0.25, 0.1),
]
_NOT_CHECKED_OUT = [
    # A GRCh37-like position: GRCh38 has G there, so it forms 1:100009:G:A, which dbSNP
    # does not name.
    ("1", 100_009, "A", "G", "rs14", 0.30, 0.5),
    # dbSNP names 1:100003:T:G rs10, and places rs14 elsewhere (1:100013).
    ("1", 100_003, "G", "T", "rs14", 0.35, 0.5),
    # No rsid, and dbSNP names no 1:100019:T:A.
    ("1", 100_019, "A", "T", "NA", 0.40, 0.5),
]
#: What each kept row stores: its CPRA, z and EAF signed for ALT, worked by hand.
_KEPT = {
    "1:100015:C:A": ("a", 2.0, 0.3),  # the placed row: hm 10, untouched by #542
    "1:100013:C:T": ("a", 2.0, 0.2),
    "1:100003:T:C": ("a", -3.0, 0.7),
    "1:100011:C:T": ("a", 4.0, 0.4),
    "1:100016:A:G": ("a", 5.0, 0.1),
}
#: Each dropped row's key as the source spells it (``chromosome:position:other:effect``).
_DROPPED_KEYS = ["1:100009:G:A", "1:100003:T:G", "1:100019:T:A"]


def _checked_source(directory: Path, code: str) -> Path:
    rows = [_placed("1", 100_015, "C", "A", "10", "rs1")] + [
        _unplaced_at(c, p, e, o, r, code, b, f)
        for c, p, e, o, r, b, f in _CHECKED_OUT + _NOT_CHECKED_OUT
    ]
    path = directory / f"GCST-hm-{code}-checked.h.tsv.gz"
    lines = ["\t".join(cells) for cells in [HEADER, *rows]]
    path.write_bytes(gzip.compress(("\r\n".join(lines) + "\r\n").encode("utf-8")))
    return path


@pytest.fixture(scope="module")
def grch38(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return primary_genome(tmp_path_factory.mktemp("genome") / "grch38.bytes")


def test_the_dbsnp_fixture_names_what_the_unplaced_rows_are_checked_against(
    grch38: Path,
) -> None:
    table = DbsnpRsids(study_dbsnp(grch38))
    found = table.lookup(
        ["1:100013:C:T", "1:100003:T:C", "1:100011:C:T", "1:100016:A:G",
         "1:100009:G:A", "1:100003:T:G", "1:100019:T:A"]
    )
    assert found.named.tolist() == [True, True, True, True, False, True, False]
    assert found.rsid.tolist()[:4] == [14, 10, 12, 16]
    assert found.rsid.tolist()[5] == 10
    assert found.disputed.tolist()[2]
    merged = zip(table.merged_rsid.tolist(), table.merged_current_rsid.tolist(), strict=True)
    assert dict(merged) == {100: 10, 101: 14, 116: 16}
    with gzip.open(table.path / DISPUTES, "rt", encoding="ascii") as stream:
        assert stream.read() == "1:100011:C:T\trs12,rs13\trs12\n"


def _build_checked(builder: str, source: Path, genome: Path, directory: Path) -> Path:
    manifest = directory / "manifest.tsv"
    manifest.write_text(
        "trait_id\ttrait_name\tfile_path\tn\tstored_effect_scale\toriginal_sd_method"
        "\toriginal_sd\tsource_reader_capability\tsource_assembly\n"
        f"a\tTrait\t{source}\t1000\tsd\tdeclared_standardised\t\t{GWAS_SSF_CAPABILITY}\thg38\n",
        encoding="utf-8",
    )
    store = directory / f"{builder}.opengwasdb"
    options: dict[str, Any] = {
        "store_id": "s", "release_id": "r", "byte_genome": genome, "dbsnp": study_dbsnp(genome),
    }
    if builder == "dense":
        build_dense_from_vcf_manifest(manifest, store, **options)
    else:
        panel = directory / "panel.txt"
        panel.write_text(CPRA_MARKER + "1:100015:C:A\n", encoding="utf-8")
        build_hybrid_from_vcf_manifest(manifest, store, variant_reference=panel, **options)
    return store


@pytest.mark.filterwarnings("ignore::ogquery.format.MixedCpraNormalForms")
@pytest.mark.parametrize("builder", ["dense", "hybrid"])
@pytest.mark.parametrize("code", ["14", "15", "16"])
def test_a_0_4_0_build_keeps_an_unplaced_row_that_checks_out_against_dbsnp(
    tmp_path: Path, grch38: Path, builder: str, code: str
) -> None:
    store = _build_checked(builder, _checked_source(tmp_path, code), grch38, tmp_path)
    assert_values(values(store), _KEPT)
    (analysis,) = json.loads((admission_record_for(store) / "admission.json").read_text())[
        "analyses"
    ]
    assert analysis["hm_unplaced_verified"] == 4
    assert {k: v for k, v in analysis["dropped"].items() if v} == {"hm_unplaced": 3}
    assert (analysis["examined"], analysis["admitted"]) == (8, 5)
    assert manifest_drops(store) == {"hm_unplaced": 3}


def _route_checked(
    source: Path, genome: Path, dbsnp: DbsnpRsids | None
) -> tuple[list[str], RoutedColumn]:
    spec = SourceSpec("a", str(source), GWAS_SSF_CAPABILITY, "hg38", StoredEffectScale.SD)
    with ByteGenome.open(genome) as opened:
        routing = route_variants(
            [spec], LiftedUnion(), readers=open_source_flagging_unplaced,
            cpra=CpraSettlement.noted(opened, dbsnp),
        )
        cpras = list(routing.cpras)
        table = routing.table([cpras], keep_unmatched=True)
    return cpras, table.route_reader(open_source_flagging_unplaced(spec), StreamTally())


def test_settlement_drops_each_unplaced_row_that_does_not_check_out(
    tmp_path: Path, grch38: Path
) -> None:
    cpras, routed = _route_checked(
        _checked_source(tmp_path, "15"), grch38, DbsnpRsids(study_dbsnp(grch38))
    )
    assert sorted(cpras) == sorted(_KEPT)
    assert sorted(routed.hm_unplaced) == sorted(_DROPPED_KEYS)
    assert routed.hm_unplaced_verified == 4


def test_settlement_with_no_dbsnp_table_drops_every_unplaced_row(
    tmp_path: Path, grch38: Path
) -> None:
    cpras, routed = _route_checked(_checked_source(tmp_path, "15"), grch38, None)
    assert cpras == ["1:100015:C:A"]
    unplaced = _CHECKED_OUT + _NOT_CHECKED_OUT
    assert sorted(routed.hm_unplaced) == sorted(f"{c}:{p}:{o}:{e}" for c, p, e, o, *_ in unplaced)
    assert routed.hm_unplaced_verified == 0


@pytest.mark.parametrize(
    "rsid,kept",
    [("rs14", True), ("rs101", True), ("NA", True), ("rs16", False), ("rs99", False)],
)
def test_a_site_is_kept_only_if_every_rsid_its_unplaced_rows_carry_is_dbsnps(
    tmp_path: Path, grch38: Path, rsid: str, kept: bool
) -> None:
    """Two sources' unplaced rows at 1:100013:C:T, one carrying dbSNP's rs14. The other's
    rsid decides the site: rs101 (merged into rs14) or none keeps both; rs16 (dbSNP's
    for 1:100016) or rs99 (dbSNP's for nothing) drops both, since nothing says which
    source spelt the position right."""
    first = _one_unplaced(tmp_path / "first.h.tsv.gz", "rs14")
    second = _one_unplaced(tmp_path / "second.h.tsv.gz", rsid)
    specs = [
        SourceSpec(name, str(path), GWAS_SSF_CAPABILITY, "hg38", StoredEffectScale.SD)
        for name, path in (("first", first), ("second", second))
    ]
    with ByteGenome.open(grch38) as opened:
        routing = route_variants(
            specs, LiftedUnion(), readers=open_source_flagging_unplaced,
            cpra=CpraSettlement.noted(opened, DbsnpRsids(study_dbsnp(grch38))),
        )
        cpras = list(routing.cpras)
        table = routing.table([cpras], keep_unmatched=True)
    assert cpras == (["1:100013:C:T", "1:100015:C:A"] if kept else ["1:100015:C:A"])
    for spec in specs:
        routed = table.route_reader(open_source_flagging_unplaced(spec), StreamTally())
        assert (routed.hm_unplaced_verified, list(routed.hm_unplaced)) == (
            (1, []) if kept else (0, ["1:100013:C:T"])
        )


def _one_unplaced(path: Path, rsid: str) -> Path:
    rows = [_placed("1", 100_015, "C", "A", "10", "rs1"),
            _unplaced_at("1", 100_013, "T", "C", rsid, "15", 0.1, 0.2)]
    lines = ["\t".join(cells) for cells in [HEADER, *rows]]
    path.write_bytes(gzip.compress(("\r\n".join(lines) + "\r\n").encode("utf-8")))
    return path


def test_a_0_3_0_build_still_drops_every_unplaced_row(tmp_path: Path) -> None:
    """A build that names no Byte Genome, and so no dbSNP table, keeps today's rule."""
    source = _checked_source(tmp_path, "15")
    manifest = tmp_path / "manifest.tsv"
    manifest.write_text(
        "trait_id\ttrait_name\tfile_path\tn\tstored_effect_scale\toriginal_sd_method"
        "\toriginal_sd\tsource_reader_capability\tsource_assembly\n"
        f"a\tTrait\t{source}\t1000\tsd\tdeclared_standardised\t\t{GWAS_SSF_CAPABILITY}\thg38\n",
        encoding="utf-8",
    )
    store = tmp_path / "store.opengwasdb"
    build_dense_from_vcf_manifest(manifest, store, store_id="s", release_id="r")
    # A 0.3.0 axis is keyed by ALID, its alleles in sorted order.
    assert {v.alid for v in VariantAxis(store).all()} == {"1:100015:A:C"}
    (analysis,) = json.loads((admission_record_for(store) / "admission.json").read_text())[
        "analyses"
    ]
    assert analysis["dropped"] == {"hm_unplaced": 7}
    assert analysis["hm_unplaced_verified"] == 0


def test_a_flagging_reader_reads_an_unplaced_snv_at_its_raw_position(tmp_path: Path) -> None:
    """Asked to flag them (#542), a reader yields an unplaced SNV at its main-column
    position, marked unplaced on both reading paths; an unplaced row that names no SNV
    (here an indel, whose reference a code-15 row cannot declare) is still dropped as
    `hm_unplaced`, so every row it cannot keep is counted as it always was."""
    indel = [*_NA, "15", "rs5", "0.5", "1", "3000000", "AT", "A", "0.3", "0.1", "0.05",
             "NA", "NA", "NA"]
    path = tmp_path / "GCST-hm-flagged.h.tsv.gz"
    rows = [ROWS[0], _unplaced("1", 5, "G", "T", "rs138647955"), indel]
    lines = ["\t".join(cells) for cells in [HEADER, *rows]]
    path.write_bytes(gzip.compress(("\r\n".join(lines) + "\r\n").encode("utf-8")))
    reader = GwasSsfReader(path, flag_unplaced=True)
    by_row, by_batch = StreamTally(), StreamTally()
    flagged = {(a.chromosome, a.position, a.unplaced) for a in reader.stream_associations(by_row)}
    batched = {
        (str(c), int(p), bool(u))
        for batch in reader.stream_association_batches(by_batch)
        for c, p, u in zip(
            batch.chromosome, batch.position,
            [False] * len(batch) if batch.unplaced is None else batch.unplaced, strict=True,
        )
    }
    assert flagged == batched == {("1", 1_000_000, False), ("1", 5, True)}
    assert _faults(by_row) == _faults(by_batch) == [("1:3000000:A:AT", "hm_unplaced")]
    assert {(v.position, v.unplaced) for v in reader.stream_variants()} == {
        (1_000_000, False), (5, True),
    }
    # The metrics projection, which no settlement reads, never flags.
    assert {m.alid for m in reader.stream_metrics()} == {"1:1000000:A:G"}
