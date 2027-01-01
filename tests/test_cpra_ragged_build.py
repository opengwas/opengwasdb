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
import hashlib
import json
import re
import tempfile
from collections.abc import Sequence
from functools import partial
from pathlib import Path
from typing import Any

import pytest
from ogquery.genome import ByteGenome, write_byte_genome
from ogquery.release import open_release

from opengwasdb.admission.record import admission_record_for
from opengwasdb.build import eaf_orientation
from opengwasdb.build.eaf_orientation import DEFAULT_MIN_OVERLAP
from opengwasdb.layouts.ragged import build_besd_sets
from opengwasdb.layouts.ragged.besd_file_sets import BesdFileSetError, read_file_sets
from opengwasdb.layouts.ragged.build_besd import build_ragged_from_besd
from opengwasdb.layouts.ragged.build_besd_sets import build_ragged_from_besd_sets
from opengwasdb.readers.indel_references import IndelReferences
from opengwasdb.validation import validate_store
from opengwasdb.variants.routing.lift_rsid import LiftRsidCheck
from tests.admission_helpers import lift_collision_ledger
from tests.besd_fixtures import write_besd_sparse_3f, write_epi, write_esi
from tests.cpra_genome import contig
from tests.cpra_stores import (
    analyses_column,
    assert_records_its_observed_floors,
    assert_values,
    axis_cpras,
    dropped,
    manifest_drops,
    source_cpras,
    values,
)
from tests.dbsnp_writer_fixtures import (
    LIFT_RSID_CASES,
    dbsnp_writer_table,
    lift_rsid_dbsnp,
    primary_genome,
    run_ragged_writer,
)
from tests.dbsnp_writer_fixtures import genome as genome
from tests.extraction_fixtures import cpra_artifact_preamble
from tests.liftover_fixtures import (
    STRAND_CHAIN_SIZE,
    write_alt_target_chain,
    write_collision_chain,
    write_two_strand_chain,
)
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
    # #540: code 10 declares T at a genome C, the effect allele: kept with REF taken from
    # GRCh38, 3:100015:C:T, flipped: z = -(0.5 / 0.1) = -5, EAF 1 - 0.2 = 0.8, and counted
    # `lift_reference_changed`.
    ("3", 100_015, "T", "C", 0.5, 0.1, 0.2, "10"),
    # Code 10 declares A at a genome C, neither allele: `lift_reference_mismatch`.
    ("3", 100_013, "A", "G", 0.7, 0.1, 0.5, "10"),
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
    "3:100015:C:T": ("b", -5.0, 0.8),
}
#: A GRCh38 row's `source_cpra` is its own CPRA; a lifted row's its source locus, the
#: allele whose projection is REF first.
_SOURCE = {
    **{cpra: cpra for cpra in _EXPECTED if cpra.startswith("1:")},
    "3:100004:CA:C": "3:100007:AA:A",
    "3:100009:G:A": "3:100009:G:A",
    "3:100011:C:T": "3:100011:C:T",
    "3:100015:C:T": "3:100015:C:T",
}


def _source(path: Path, rows: list[tuple[object, ...]]) -> None:
    """A GWAS-SSF file of ``rows``, each in `_HEADER`'s order, and then, where one is
    longer, the `rsid` it carries."""
    header = _HEADER + ("\trsid" if any(len(r) > 8 for r in rows) else "")
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        fh.write(header + "\n" + "".join("\t".join(map(str, r)) + "\n" for r in rows))


def _build(
    tmp: Path, genome: Path | None, analyses: dict[str, tuple[str, list]],
    chain: Path | None = None, *, dbsnp: Path | None = None,
) -> Path:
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
    chain = chain or write_two_strand_chain(tmp / "two_strand.chain")
    args = [
        "build-ragged-ssf", str(manifest), str(source_dir), str(store),
        "--admission-record", str(admission_record_for(store)),
        "--store-id", "cpra", "--release-id", "r1", "--association-coverage", "cis_and_signals",
        "--allow-unverified-eaf", "--chain-file", str(chain),
    ]
    run_ragged_writer(args, genome, tmp / "dbsnp", dbsnp)
    return store


@pytest.fixture(scope="module")
def ragged(genome: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    tmp = tmp_path_factory.mktemp("ragged")
    return _build(tmp, genome, {"a": ("hg38", _A), "b": ("hg19", _B)})


def test_a_ragged_ssf_build_reads_back_as_cpras_signed_for_alt(
    ragged: Path, genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The builder <-> reader round trip at format 0.4.0. A lifted SNV whose declared REF
    GRCh38 does not carry, but whose other allele it does, is kept and counted (#540)."""
    assert len(_A) == 7 and len(_B) == 5  # the fixture holds what it names
    assert json.loads((ragged / "manifest.json").read_text())["format_version"] == "0.4.0"
    assert_values(values(ragged), _EXPECTED)
    assert dropped(ragged) == {"a": {"ref_mismatch": 1}, "b": {"lift_reference_mismatch": 1}}
    summary = json.loads((admission_record_for(ragged) / "admission.json").read_text("utf-8"))
    assert [row["lift_reference_changed"] for row in summary["analyses"]] == [0, 1]
    # A settlement that drops 3:100015 is refused, naming the Analysis and the site as its
    # source spells it (CONTRIBUTING's fail-loud rule, #540).
    (tmp_path / "refused").mkdir()
    with monkeypatch.context() as patched:
        patched.setattr(
            "opengwasdb.variants.cpra._change_lifted_references", lambda *_args: None
        )
        # `_build` runs the CLI, which reports the refusal it raised.
        with pytest.raises(
            AssertionError,
            match=r"LiftMismatchCarriesAllele\(\"Analysis 'b': source site 3:100015:T:C: 1 ",
        ):
            _build(tmp_path / "refused", genome, {"b": ("hg19", _B)})
        # So is one of a lift collision's sites, which the collision's own settlement
        # meets first: hg19 1:501 and 1:1001 T/C, code 10 declaring T, both lift to
        # 1:100011, a C.
        chain = write_two_strand_chain(tmp_path / "collided.chain")
        with chain.open("a", encoding="utf-8") as handle:
            for start, chain_id in ((500, 3), (1_000, 4)):
                handle.write(
                    f"chain 900 chr1 {STRAND_CHAIN_SIZE} + {start} {start + 1} "
                    f"chr1 {STRAND_CHAIN_SIZE} + 100010 100011 {chain_id}\n1\n\n"
                )
        collided = [
            ("1", 501, "T", "C", 0.5, 0.1, 0.2, "10"), ("1", 1_001, "T", "C", 0.5, 0.1, 0.2, "10"),
        ]
        (tmp_path / "collided").mkdir()
        with pytest.raises(
            AssertionError,
            match=r"LiftMismatchCarriesAllele\(\"Analysis 'c': source site 1:501:T:C: 2 ",
        ):
            _build(tmp_path / "collided", genome, {"b": ("hg19", _B), "c": ("hg19", collided)},
                   chain=chain)


def test_each_ragged_build_records_each_analysis_s_observed_maf_floor(
    ragged: Path, besd: Path
) -> None:
    """`build-ragged-ssf` and `build-ragged-besd` record each Analysis's Observed MAF Floor
    (#568): in the SSF study a's rarest stored row is `1:100013:C:T` at 0.1 and b's
    `3:100015:C:T` at 0.8 (MAF 0.2); the BESD probe's is `1:100013:C:T` at 0.1."""
    assert_records_its_observed_floors(ragged, {"a": 0.1, "b": 0.2})
    assert_records_its_observed_floors(besd, {"p1": 0.1})


def test_a_ragged_ssf_build_records_each_source_cpra(ragged: Path) -> None:
    assert source_cpras(ragged) == _SOURCE


def test_a_lifted_row_whose_own_source_rsid_dbsnp_places_far_away_is_dropped(
    genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#543: a Ragged SSF build judges each lifted row by the rsid it carries
    (`LIFT_RSID_CASES`). Two Analyses report hg19 3:20001 T/C: `lifted` as rs9001, which
    dbSNP places 150,000 bp away, so its row is dropped, and `other` as rs9002, placed
    49,996 bp away, so its row is kept. A GRCh38 Analysis's rs9001 is never asked, and
    each lifted row is judged once: one pass of the table for each lifted Analysis."""
    judged: list[list[str]] = []
    disagreeing = LiftRsidCheck.disagreeing

    def counted(check: LiftRsidCheck, cpras: Sequence[str], rsids: Sequence[str]) -> Any:
        judged.append(list(cpras))
        return disagreeing(check, cpras, rsids)

    monkeypatch.setattr(LiftRsidCheck, "disagreeing", counted)
    table = lift_rsid_dbsnp(tmp_path / "dbsnp", genome)
    # The fixture plants what it names (the cases' own placements are asserted by
    # `test_a_lifted_site_whose_source_rsid_dbsnp_places_far_away_is_dropped`).
    assert ByteGenome.open(genome).fetch("3", 20_000, 20_001) == "T"
    lifted = [(
        "3", p, "T", "C", 0.2, 0.1, 0.5, "10", rsid if rsid != "." else "",
    ) for p, rsid, _ in LIFT_RSID_CASES]
    other = [("3", 20_001, "T", "C", 0.4, 0.1, 0.5, "10", "rs9002")]
    native = [("1", 20_045, "T", "C", 0.3, 0.1, 0.4, "10", "rs9001")]
    store = _build(
        tmp_path, genome,
        {"lifted": ("hg19", lifted), "other": ("hg19", other), "native": ("hg38", native)},
        dbsnp=table,
    )
    kept = {f"3:{p}:T:C": ("lifted", 2.0, 0.5) for p, _, far in LIFT_RSID_CASES if not far}
    # One cell each: `lifted`'s row at 3:20001 is gone, `other`'s kept.
    assert_values(values(store), {
        **kept, "3:20001:T:C": ("other", 4.0, 0.5), "1:20045:T:C": ("native", 3.0, 0.4),
    })
    assert dropped(store) == {"lifted": {"lift_rsid_disagrees": 5}, "other": {}, "native": {}}
    assert manifest_drops(store) == {"lift_rsid_disagrees": 5}
    assert sorted(len(cpras) for cpras in judged) == [1, len(LIFT_RSID_CASES)]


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


def _build_besd(
    tmp: Path, genome: Path | None, rows: list, build: str = "hg38",
    *, ids: list[str] | None = None, dbsnp: Path | None = None, indels: Path | None = None,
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
    args += [] if indels is None else ["--indel-references", str(indels)]
    run_ragged_writer(args, genome, tmp / "dbsnp", dbsnp)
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


def test_a_lifted_esi_row_whose_rs_name_dbsnp_places_far_away_is_dropped(
    genome: Path, tmp_path: Path
) -> None:
    """#543: a lifted `.esi` row is judged by its own SNP ID (`LIFT_RSID_CASES`), and a
    dropped row is counted under its probe. A GRCh38 file set's far rs9001 is never asked."""
    table = lift_rsid_dbsnp(tmp_path / "dbsnp", genome)
    # The fixture plants what it names (`test_cpra_builds` asserts the table's placements).
    assert ByteGenome.open(genome).fetch("3", 20_000, 20_001) == "T"
    rows = [(("3", p, "C", "T", "0.5"), (0.2, 0.1)) for p, _, _ in LIFT_RSID_CASES]
    store = _build_besd(
        tmp_path / "lifted", genome, rows, build="hg19",
        ids=[rsid for _, rsid, _ in LIFT_RSID_CASES], dbsnp=table,
    )
    assert_values(values(store), {
        f"3:{p}:T:C": ("p1", 2.0, 0.5) for p, _, far in LIFT_RSID_CASES if not far
    })
    assert dropped(store) == {"p1": {"lift_rsid_disagrees": 5}}
    assert manifest_drops(store) == {"lift_rsid_disagrees": 5}
    native = _build_besd(
        tmp_path / "native", genome, [(("1", 20_045, "C", "T", "0.4"), (0.3, 0.1))],
        ids=["rs9001"], dbsnp=table,
    )
    assert_values(values(native), {"1:20045:T:C": ("p1", 3.0, 0.4)})
    assert dropped(native) == {"p1": {}}
    # Two lifted spellings of 3:20001 T/C claim one CPRA: every entry of the group drops
    # (spec §4.1), the first's far rs9001 notwithstanding; the second, rs9006, is not
    # in dbSNP, so it is never admitted in the first's place. 3:20005 (rs9002, near) is
    # kept.
    collided = _build_besd(
        tmp_path / "collided", genome, [
            (("3", 20_001, "C", "T", "0.5"), (0.2, 0.1)),
            (("3", 20_001, "T", "C", "0.5"), (0.4, 0.1)),
            (("3", 20_005, "C", "T", "0.5"), (0.2, 0.1)),
        ], build="hg19", ids=["rs9001", "rs9006", "rs9002"], dbsnp=table,
    )
    assert_values(values(collided), {"3:20005:T:C": ("p1", 2.0, 0.5)})
    assert dropped(collided) == {"p1": {"off_axis": 2}}

    # A version-2 Variant Reference checks the lift only where it was extracted against
    # the build's own table: one naming another table, or none, is refused before a row
    # is read, as Dense and Hybrid refuse it (#542, #543). `named_build` holds the check,
    # and the Dense test builds through it from an artifact naming its own table.
    kept = sorted(values(store))
    assert len(kept) == len(LIFT_RSID_CASES) - 5  # the fixture keeps what it names
    rows = "".join(
        f"{cpra}\t3\t{cpra.split(':')[1]}\tT\tC\t3:{p}:C:T\t\n"
        for cpra, (p, _, _) in zip(
            kept, [case for case in LIFT_RSID_CASES if not case[2]], strict=True
        )
    )
    marker, named, *rest = cpra_artifact_preamble(genome, table).splitlines(keepends=True)
    label, identity = named.split("\t", 1)
    assert label == "#dbsnp"  # the preamble names the build's table; another differs from it
    other = json.dumps({**json.loads(identity), "vcf_sha256": "0" * 64}, sort_keys=True)
    prefix = tmp_path / "lifted" / "source" / "test"
    for name, preamble, said in (
        ("other", [marker, f"{label}\t{other}\n", *rest], "extracted against dbSNP table {"),
        ("none", [marker, *rest], "extracted against no dbSNP table"),
    ):
        artifact = tmp_path / f"{name}.variant-ref.tsv.gz"
        with gzip.open(artifact, "wt", encoding="utf-8") as handle:
            handle.write("".join(preamble) + rows)
        built = tmp_path / f"{name}.opengwasdb"
        with pytest.raises(ValueError, match=re.escape(said)):
            build_ragged_from_besd(
                prefix, built, store_id="cpra", release_id="r1", association_coverage="cis",
                source_build="hg19", store_esi_eaf=True, allow_unverified_eaf=True,
                chain_file=tmp_path / "lifted" / "two.chain", variant_reference=artifact,
                byte_genome=genome, dbsnp=table,
            )
        assert not built.exists()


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


# ── Ragged BESD, its indels' references named (ADR 0129) ─────────────────────


def _indel_table(path: Path, rows: list[tuple[str, int, str, str]]) -> Path:
    """An `--indel-references` table of ``rows``, with a column no reader needs."""
    path.write_text(
        "snp_id\tchromosome\tposition\tref\talt\n"
        + "".join("\t".join(("rs", *map(str, row))) + "\n" for row in rows),
        encoding="utf-8",
    )
    return path


def test_a_besd_indel_is_stored_where_its_reference_is_named(
    genome: Path, tmp_path: Path
) -> None:
    """Each named indel is checked against GRCh38, normalised and signed for ALT whichever
    of its alleles is `a1`; an SNV beside them is as it was, and an unnamed one drops."""
    rows = [
        _GRCH38[0],
        # In the homopolymer both readings fit the genome, so only the table can say.
        # Named a deletion: 1:100004:CA:C, a1 A the ALT. z = 2, EAF 0.3.
        (("1", 100_007, "A", "AA", "0.3"), (0.1, 0.05)),
        # a1 G is the reference: 1:100009:G:GT, flipped. z = -(0.3 / 0.1), EAF 1 - 0.4.
        (("1", 100_009, "g", "GT", "0.4"), (0.3, 0.1)),
        # Named TA at a genome TT.
        (("1", 100_019, "T", "TA", "0.5"), (0.2, 0.1)),
        # Not in the table.
        (("1", 100_015, "C", "CAA", "0.5"), (0.2, 0.1)),
    ]
    named = [("chr1", 100_007, "AA", "A"), ("1", 100_009, "G", "GT"), ("1", 100_019, "TA", "T"),
             ("1", 100_021, "A", "AC")]
    store = _build_besd(
        tmp_path / "deletion", genome, rows, indels=_indel_table(tmp_path / "a.tsv", named)
    )
    others = {"1:100011:C:T": ("p1", 2.0, 0.7), "1:100009:G:GT": ("p1", -3.0, 0.6)}
    assert_values(values(store), {**others, "1:100004:CA:C": ("p1", 2.0, 0.3)})
    assert dropped(store) == {
        "p1": {"indel_reference_mismatch": 1, "indel_reference_undeclared": 1}
    }
    block = json.loads((store / "manifest.json").read_text())["provenance"]["indel_references"]
    assert {k: v for k, v in block.items() if k.startswith("n_")} == {
        "n_indels": 4, "n_esi_rows_declared": 3, "n_esi_rows_undeclared": 1,
    }
    # Named an insertion instead, the same row is another variant, signed the other way.
    named[0] = ("1", 100_007, "A", "AA")
    insertion = _build_besd(
        tmp_path / "insertion", genome, rows, indels=_indel_table(tmp_path / "b.tsv", named)
    )
    assert_values(values(insertion), {**others, "1:100004:C:CA": ("p1", -2.0, 0.7)})
    # Two spellings of one deletion claim one CPRA, and neither is kept (spec §4.1).
    twice = _build_besd(
        tmp_path / "twice", genome, [
            rows[0], rows[1], (("1", 100_005, "AA", "A", "0.7"), (0.1, 0.05)),
        ], indels=_indel_table(
            tmp_path / "c.tsv", [("1", 100_007, "AA", "A"), ("1", 100_005, "AA", "A")]
        ),
    )
    assert_values(values(twice), {"1:100011:C:T": ("p1", 2.0, 0.7)})
    assert dropped(twice) == {"p1": {"off_axis": 2}}


def test_a_lifted_besd_indel_is_placed_by_its_reference_span(tmp_path: Path) -> None:
    """hg19 chr3 lifts forward and chr2 onto the reverse strand, where the indel is
    re-anchored: hg19 2:899992:CT:C, in TTTT, is GRCh38's 2:100004:CA:C, in AAAA."""
    genome = primary_genome(tmp_path / "grch38.bytes", chr2=contig())
    first = STRAND_CHAIN_SIZE - 100_009 + 1
    assert first == 899_992
    rows = [
        (("3", 100_007, "A", "AA", "0.3"), (0.1, 0.05)),
        # a1 CT is the reference: flipped. z = -(0.4 / 0.1), EAF 1 - 0.25.
        (("2", first, "CT", "C", "0.25"), (0.4, 0.1)),
        # An SNV beside it: hg19 G/A at GRCh38 C (100011), so C>T with a1 A the ALT.
        (("2", first - 2, "A", "G", "0.1"), (0.5, 0.1)),
        # Named TA at a genome TT.
        (("3", 100_019, "T", "TA", "0.5"), (0.2, 0.1)),
        (("3", 100_015, "C", "CAA", "0.5"), (0.2, 0.1)),
        # The other role of a1 on each strand: a1 G the reference, and a1 AA the ALT of
        # hg19 2:899991:A:AA, GRCh38's 2:100009:G:GT.
        (("3", 100_009, "G", "GT", "0.4"), (0.3, 0.1)),
        (("2", first - 1, "AA", "A", "0.2"), (0.6, 0.1)),
    ]
    store = _build_besd(
        tmp_path / "lifted", genome, rows, build="hg19", indels=_indel_table(
            tmp_path / "indels.tsv",
            [("3", 100_007, "AA", "A"), ("2", first, "CT", "C"), ("3", 100_019, "TA", "T"),
             ("3", 100_009, "G", "GT"), ("2", first - 1, "A", "AA")],
        ),
    )
    assert_values(values(store), {
        "2:100004:CA:C": ("p1", -4.0, 0.75),
        "2:100011:C:T": ("p1", 5.0, 0.1),
        "3:100004:CA:C": ("p1", 2.0, 0.3),
        "3:100009:G:GT": ("p1", -3.0, 0.6),
        "2:100009:G:GT": ("p1", 6.0, 0.2),
    })
    assert source_cpras(store) == {
        "3:100009:G:GT": "3:100009:G:GT",
        "2:100009:G:GT": "2:899991:A:AA",
        "2:100004:CA:C": "2:899992:CT:C",
        "2:100011:C:T": "2:899990:G:A",
        "3:100004:CA:C": "3:100007:AA:A",
    }
    assert dropped(store) == {
        "p1": {"lift_reference_mismatch": 1, "indel_reference_undeclared": 1}
    }
    # An indel the chain puts on an alt contig is counted there, in both records.
    prefix = _file_set(tmp_path / "alt", [
        (("3", 100_011, "T", "C", "0.5"), (0.2, 0.1)), (("5", 1_000, "G", "GA", "0.5"), (0.2, 0.1)),
    ])
    away = tmp_path / "away.opengwasdb"
    build_ragged_from_besd(
        prefix, away, store_id="cpra", release_id="r1", association_coverage="cis",
        source_build="hg19", chain_file=write_alt_target_chain(tmp_path / "alt.chain"),
        byte_genome=genome, dbsnp=dbsnp_writer_table(tmp_path / "dbsnp", genome),
        indel_references=_indel_table(tmp_path / "alt.tsv", [("5", 1_000, "G", "GA")]),
    )
    assert dropped(away) == {"p1": {"lift_off_primary": 1}}
    lift = json.loads((away / "manifest.json").read_text())["provenance"]["lift"]
    assert (lift["n_lifted"], lift["n_off_primary"]) == (2, 1)


def test_an_indel_spelt_elsewhere_in_its_repeat_shares_its_lift_collision(
    tmp_path: Path
) -> None:
    """hg19 1:504 and 1:1004 both lift to 5504, a lift collision; 1:506 lifts to 5506, in the
    same run of A, so its deletion is the collided CPRA and goes too."""
    bases = contig()
    bases = bases[:5_500] + "GTCAAAAG" + bases[5_508:]  # A at 5504-5507
    genome = tmp_path / "run.bytes"
    write_byte_genome(
        genome,
        [("1", [bases]), *((c, ["ACGT"]) for c in [*map(str, range(2, 23)), "X", "Y", "MT"])],
        assembly="GRCh38", provenance={"fixture": "run"},
    )
    rows = [(("1", p, "A", "AA", "0.4"), (0.2, 0.1)) for p in (504, 1_004, 506)]
    # 1:504 is spelt twice, and only the second spelling has an rsid: the ledger has both.
    rows += [
        (("1", 1_501, "G", "T", "0.7"), (0.3, 0.1)), (("1", 504, "AA", "A", "0.6"), (0.2, 0.1)),
    ]
    prefix = _file_set(tmp_path / "source", rows, ["local", "rs2", "rs3", "rs4", "rs777"])
    write_epi(prefix.with_suffix(".epi"), [{"chr": "1", "probe_id": "p1", "bp": 501}])
    store = tmp_path / "besd.opengwasdb"
    build_ragged_from_besd(
        prefix, store, store_id="cpra", release_id="r1", association_coverage="cis",
        source_build="hg19", chain_file=write_collision_chain(tmp_path / "collision.chain"),
        byte_genome=genome, dbsnp=dbsnp_writer_table(
            tmp_path / "dbsnp", genome, include_study_sites=False
        ),
        indel_references=_indel_table(
            tmp_path / "indels.tsv", [("1", p, "AA", "A") for p in (504, 1_004, 506)]
        ),
    )
    assert lift_collision_ledger(store)[1:] == [
        "1:5503:CA:C\t1:504:A:AA\trs777", "1:5503:CA:C\t1:1004:A:AA\trs2",
    ]
    assert set(values(store)) == {"1:6001:T:G"}
    assert dropped(store) == {"p1": {"lift_collision": 3, "off_axis": 1}}
    lift = json.loads((store / "manifest.json").read_text())["provenance"]["lift"]
    assert (lift["n_collisions"], lift["n_collision_groups"]) == (4, 1)


@pytest.mark.parametrize(("rows", "said"), [
    ([("1", 100_007, "AA", "A"), ("1", 100_007, "A", "AA")], "both alleles as its reference"),
    ([("1", 100_007, "A", "C")], "is no indel"),
    ([("1", 100_007, "A", "<DEL>")], ":2: "),
    ([("1", 0, "AA", "A")], "is not a position"),
    ([("1", 100_007, "AA", "A "), ("1", 100_007, "A", "AA")], "a cell holds a space"),
    ([("1", 100_008, "AA", "A")], "names none of the .esi's 1 indels"),
])
def test_an_indel_reference_table_that_cannot_be_trusted_is_refused(
    genome: Path, tmp_path: Path, rows: list, said: str
) -> None:
    prefix = _file_set(tmp_path / "source", [(("1", 100_007, "A", "AA", "0.3"), (0.1, 0.05))])
    table = _indel_table(tmp_path / "indels.tsv", rows)
    build = partial(
        build_ragged_from_besd, prefix, tmp_path / "out", store_id="cpra", release_id="r1",
        association_coverage="cis", indel_references=table,
    )
    with pytest.raises(ValueError, match=re.escape(said)):
        build(byte_genome=genome, dbsnp=dbsnp_writer_table(tmp_path / "dbsnp", genome))
    with pytest.raises(ValueError, match="indel_references needs byte_genome"):
        build()
    table.write_text("chromosome\tposition\tref\talt\tref\n1\t100007\tA\tAA\tAA\n")
    with pytest.raises(ValueError, match="lacks or repeats"):
        IndelReferences(table)
    assert not (tmp_path / "out").exists()


# ── Ragged BESD, several file sets in one Store (ADR 0130) ───────────────────

#: Each tissue's own frequencies and its own variants, with each indel's reference named.
_TISSUES = {
    "liver": ([
        *_GRCH38,
        # Named a deletion in this set: 1:100004:CA:C, a1 A the ALT.
        (("1", 100_007, "A", "AA", "0.3"), (0.1, 0.05)),
        # Strong enough for a Top-Hit tier: z = 7.
        (("1", 100_015, "T", "C", "0.25"), (0.7, 0.1)),
    ], [("1", 100_007, "AA", "A")]),
    "blood": ([
        # Before every variant of liver's on the axis: liver's Variant Indexes all move.
        (("1", 20_045, "C", "T", "0.15"), (0.6, 0.1)),
        # Liver's 1:100011:C:T, at blood's own frequency, and its effect the other way.
        (("1", 100_011, "T", "C", "0.02"), (-0.9, 0.1)),
        # Liver's 1:100009:G:A twice over, so blood keeps neither; liver keeps its own.
        (("1", 100_009, "G", "A", "0.5"), (0.3, 0.1)),
        (("1", 100_009, "A", "G", "0.5"), (0.3, 0.1)),
        # The same indel row as liver's, which blood's own table names an insertion.
        (("1", 100_007, "A", "AA", "0.35"), (0.1, 0.05)),
        (("3", 20_005, "C", "T", "0.45"), (0.2, 0.1)),
    ], [("1", 100_007, "A", "AA")]),
}


def _file_sets(tmp: Path, tissues: dict[str, tuple[list, list]] = _TISSUES) -> Path:
    """A table of a file set a tissue, its paths relative to it; every set's probe is p1."""
    tmp.mkdir(exist_ok=True)
    lines = ["besd_prefix\ttissue\tindel_references"]
    for tissue, (rows, indels) in tissues.items():
        _file_set(tmp / tissue, rows)
        named = _indel_table(tmp / f"{tissue}.indels.tsv", indels).name if indels else ""
        lines.append(f"{tissue}/test\t{tissue}\t{named}")
    table = tmp / "sets.tsv"
    table.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return table


def _sets_args(source: Path, store: Path, workers: int) -> list[str]:
    return [
        "build-ragged-besd", str(source), str(store), "--n-workers", str(workers),
        "--admission-record", str(admission_record_for(store)), "--store-id", "cpra",
        "--release-id", "r1", "--association-coverage", "cis", "--store-esi-eaf",
    ]


def _answers(found: Any, cpras: Sequence[str], ids: Sequence[str]) -> dict[Any, list[float]]:
    return {
        (ids[int(a)], cpras[int(v)]): [float(z), float(se), float(eaf)]
        for a, v, z, se, eaf in zip(
            *(found[name] for name in ("analysis_index", "variant_index", "z", "se", "eaf")),
            strict=True,
        )
    }


def _queried(store: Path) -> tuple[dict, dict, dict]:
    """What the release answers of each Analysis, of each variant, and of its top hits, each
    ``{(analysis, cpra): [z, se, eaf]}``."""
    cpras = axis_cpras(store)
    with open_release(store).query() as q:
        ids = [row["analysis_id"] for row in q.analyses_table().values()]
        read = partial(_answers, cpras=cpras, ids=ids)
        by_variant: dict[Any, list[float]] = {}
        for cpra in cpras:
            by_variant |= read(q.phewas(cpra))
        return read(q.analysis(ids)), by_variant, read(q.top_hits(threshold=5e-8))


@pytest.mark.parametrize("workers", [1, 3])
def test_a_store_of_several_file_sets_answers_as_each_set_s_own_store(
    genome: Path, tmp_path: Path, workers: int
) -> None:
    """Every Analysis answers what the Store of its own set does, by Analysis, by variant
    and as top hits, and a variant both tissues measured has each one's own frequency."""
    table = _file_sets(tmp_path / "sets")
    joined = tmp_path / "joined.opengwasdb"
    run_ragged_writer(
        [*_sets_args(table, joined, workers), "--file-sets"], genome, tmp_path / "dbsnp"
    )
    alone: list[dict] = [{}, {}, {}]
    drops: dict[str, dict[str, int]] = {}
    axes = {}
    for tissue in _TISSUES:
        store = tmp_path / f"{tissue}.opengwasdb"
        run_ragged_writer([
            *_sets_args(table.parent / tissue / "test", store, 1), "--tissue", tissue,
            "--indel-references", str(table.parent / f"{tissue}.indels.tsv"),
        ], genome, tmp_path / f"dbsnp-{tissue}")
        for held, found in zip(alone, _queried(store), strict=True):
            held |= found
        drops |= dropped(store)
        axes[tissue] = axis_cpras(store)
    # The fixture holds what it names: neither axis holds the other, they share a variant,
    # a set drops what the other keeps, and each has a top hit.
    liver, blood = (set(axes[tissue]) for tissue in _TISSUES)
    assert liver - blood and blood - liver and liver & blood == {"1:100011:C:T"}
    assert "1:100009:G:A" in liver and drops["p1::blood"] == {"off_axis": 2}
    assert {analysis for analysis, _ in alone[2]} == {"p1::liver", "p1::blood"}

    for got, want in zip(_queried(joined), alone, strict=True):
        assert sorted(got) == sorted(want)
        for cell, values_ in want.items():
            assert got[cell][0] == values_[0], cell
            # SE and frequency are coded against the whole Store's model (spec §6a).
            assert got[cell] == pytest.approx(values_, rel=5e-3), cell
    shared = _queried(joined)[1]
    assert shared["p1::liver", "1:100011:C:T"][2] == pytest.approx(0.7, rel=5e-3)
    assert shared["p1::blood", "1:100011:C:T"][2] == pytest.approx(0.02, rel=5e-3)
    assert dropped(joined) == drops
    assert set(axis_cpras(joined)) == liver | blood
    assert validate_store(joined).errors == []
    # Provenance names each set, in the table's order, and the files it was read from.
    manifest = json.loads((joined / "manifest.json").read_text())
    named = manifest["provenance"]["source_besd_file_sets"]
    assert [(s["tissue"], s["n_associations"]) for s in named] == [("liver", 5), ("blood", 4)]
    for found in named:
        for suffix, digest in found["sha256"].items():
            member = Path(found["prefix"]).with_suffix(f".{suffix}")
            assert hashlib.sha256(member.read_bytes()).hexdigest() == digest
    assert not list(tmp_path.glob(".joined*"))  # neither a spill nor a stage is left


def _refused(table: Path, genome: Path, **options: Any) -> str:
    """What a build of ``table`` refuses with, having left nothing behind."""
    store = table.parent / "refused.opengwasdb"
    names = Path(tempfile.mkdtemp(dir=table.parent))
    with pytest.raises(BesdFileSetError) as refusal:
        build_ragged_from_besd_sets(
            table, store, store_id="cpra", release_id="r1", association_coverage="cis",
            byte_genome=genome, dbsnp=dbsnp_writer_table(names / "dbsnp", genome),
            overwrite=True, n_workers=2, **options,
        )
    assert not store.exists() and not list(table.parent.glob(".refused*"))
    return str(refusal.value)


def test_a_set_whose_frequencies_run_against_the_reference_is_refused_by_name(
    genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each set's frequencies are checked on their own: one that reports the other allele's
    stops the build naming that set, however many agree. The reference is read once."""
    # 600 T>C sites on the genome's background, whose reference frequencies vary.
    freqs = {30_001 + 4 * i: 0.05 + 0.9 * ((i * 37) % 600) / 600 for i in range(600)}
    assert len(freqs) >= DEFAULT_MIN_OVERLAP
    assert ByteGenome.open(genome).fetch("1", 30_000, 30_001) == "T"
    reference = tmp_path / "reference.tsv"
    # By ALID, each the frequency of its A1, C: the ALT here.
    reference.write_text(
        "alid\teaf\n" + "".join(f"1:{p}:C:T\t{f:.6f}\n" for p, f in freqs.items())
    )
    agreeing = [(("1", p, "C", "T", f"{f:.6f}"), (0.2, 0.1)) for p, f in freqs.items()]
    flipped = [(("1", p, "C", "T", f"{1 - f:.6f}"), (0.2, 0.1)) for p, f in freqs.items()]
    table = _file_sets(tmp_path / "sets", {"liver": (agreeing, []), "blood": (flipped, [])})
    said = _refused(table, genome, store_esi_eaf=True, eaf_reference=reference)
    assert "tissue 'blood'" in said and "anti-correlated with the reference" in said
    assert "liver" not in said
    # With the frequencies as the reference has them, the same two sets build.
    write_esi(table.parent / "blood" / "test.esi", [
        {"chr": c, "snp_id": f"rs{i}", "bp": bp, "a1": a1, "a2": a2, "freq": f}
        for i, ((c, bp, a1, a2, f), _) in enumerate(agreeing)
    ])
    reads: list[str] = []
    rows = eaf_orientation.iter_eaf_reference

    def counted(path: Path, **options: Any) -> Any:
        reads.append(str(path))
        return rows(path, **options)

    monkeypatch.setattr(eaf_orientation, "iter_eaf_reference", counted)
    built = build_ragged_from_besd_sets(
        table, tmp_path / "built.opengwasdb", store_id="cpra", release_id="r1",
        association_coverage="cis", byte_genome=genome, store_esi_eaf=True,
        dbsnp=dbsnp_writer_table(tmp_path / "dbsnp", genome), eaf_reference=reference,
    )
    assert (built.n_analyses, built.n_associations) == (2, 1_200)
    assert reads == [str(reference)]
    assert set(analyses_column(tmp_path / "built.opengwasdb", "eaf_orientation").values()) == {
        "passed"
    }


def test_an_analysis_two_file_sets_hold_is_refused_naming_both(
    genome: Path, tmp_path: Path
) -> None:
    table = _file_sets(tmp_path)
    text = table.read_text(encoding="utf-8")
    table.write_text(text.replace("\tblood\t", "\tliver\t"), encoding="utf-8")
    said = _refused(table, genome)
    assert "'p1::liver'" in said
    assert str(tmp_path / "liver" / "test") in said and str(tmp_path / "blood" / "test") in said


def test_an_analyses_table_covers_every_file_set_in_its_own_tissue(
    genome: Path, tmp_path: Path
) -> None:
    """One `--analyses` table names every set's Analyses, in any order, each with its own
    sample size; a row that gives another set's tissue is refused."""
    table, analyses = _file_sets(tmp_path), tmp_path / "analyses.tsv"
    rows = "analysis_id\ttissue\tsample_size\np1::blood\tblood\t800\np1::liver\t{}\t200\n"
    analyses.write_text(rows.format("blood"), encoding="utf-8")
    said = _refused(table, genome, analyses_path=analyses)
    assert "'p1::liver' has tissue 'blood'" in said and "is 'liver'" in said
    analyses.write_text(rows.format("liver").replace("::", "__"), encoding="utf-8")
    with pytest.raises(ValueError, match="manifest has IDs not in BESD .*p1__blood"):
        _refused(table, genome, analyses_path=analyses)
    store = tmp_path / "out.opengwasdb"
    build_ragged_from_besd_sets(
        table, store, store_id="cpra", release_id="r1", association_coverage="cis",
        byte_genome=genome, dbsnp=dbsnp_writer_table(tmp_path / "names", genome),
        analyses_path=analyses, id_separator="__",
    )
    assert analyses_column(store, "sample_size") == {"p1__liver": "200", "p1__blood": "800"}
    assert analyses_column(store, "tissue") == {"p1__liver": "liver", "p1__blood": "blood"}
    with pytest.raises(ValueError, match="id_separator ' '"):
        build_ragged_from_besd(
            tmp_path / "liver" / "test", store, store_id="cpra", release_id="r1",
            association_coverage="cis", tissue="liver", id_separator=" ",
        )


@pytest.mark.parametrize(("phase", "suffix"), [
    ("ingest_besd", "esi"),
    # After the parent took each probe's gene and position from it, and before a worker
    # reads it: the same probes, so only the file itself says it is another.
    ("analysis_records", "epi"),
])
def test_a_file_set_that_changes_while_it_is_read_is_refused(
    genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, phase: str, suffix: str
) -> None:
    table = _file_sets(tmp_path)
    real = getattr(build_besd_sets, phase)

    def rewritten(*args: Any) -> Any:
        found = real(*args)
        with (tmp_path / "blood" / f"test.{suffix}").open("a") as handle:
            handle.write("\n")
        return found

    monkeypatch.setattr(build_besd_sets, phase, rewritten)
    assert "its files changed while the build read them" in _refused(table, genome)


@pytest.mark.parametrize(("old", "new", "said"), [
    ("indel_references", "indel_reference", "its header is"),
    ("besd_prefix\ttissue", "tissue\ttissue", "its header is"),
    ("\tblood\t", "\t \t", ":3: tissue is blank"),
    ("blood/test", "liver/test", "liver/test"),
    ("blood/test", "absent/test", "absent/test.esi"),
    ("blood.indels.tsv", "absent.tsv", "absent.tsv"),
    ("\tblood\tblood.indels.tsv", "\tblood", "cells"),
])
def test_a_table_of_file_sets_that_cannot_be_trusted_is_refused(
    tmp_path: Path, old: str, new: str, said: str
) -> None:
    table = _file_sets(tmp_path)
    assert [s.tissue for s in read_file_sets(table)] == list(_TISSUES)
    text = table.read_text(encoding="utf-8")
    assert old in text
    table.write_text(text.replace(old, new, 1), encoding="utf-8")
    with pytest.raises(BesdFileSetError, match=re.escape(said)):
        read_file_sets(table)


@pytest.mark.parametrize("given", [
    ["--tissue", "liver"], ["--indel-references", "indels.tsv"], ["--source-build", "hg19"],
    ["--sample-size-table", "n.tsv"], [],
])
def test_an_option_several_file_sets_have_no_one_meaning_for_is_refused(
    genome: Path, tmp_path: Path, given: list[str]
) -> None:
    from typer.testing import CliRunner

    from opengwasdb.cli.main import app

    store = tmp_path / "out.opengwasdb"
    args = [*_sets_args(tmp_path / "sets.tsv", store, 1), "--file-sets", *given]
    if given:
        args += ["--byte-genome", str(genome), "--dbsnp", str(genome)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 2 and not store.exists(), result.output
