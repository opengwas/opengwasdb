"""`build-ragged-ssf --byte-genome` writes format 0.4.0 (#517, spec §4.0, §5).

A Ragged build settles the sites of the rows it admitted, each under its own row's
declaration (a harmonised file's `hm_code`), and lifts an hg19 source's indel by its span.
Each value below is worked by hand from `tests/cpra_genome.py` and the rows, and read back
through ogquery's 0.4.0 reader.
"""

from __future__ import annotations

import gzip
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from ogquery.genome import ByteGenome
from ogquery.release import open_release

from opengwasdb.admission.record import admission_record_for
from opengwasdb.variants.routing.lift_rsid import LiftRsidCheck
from tests.cpra_stores import assert_values, dropped, manifest_drops, source_cpras, values
from tests.dbsnp_writer_fixtures import (
    LIFT_RSID_CASES,
    assert_named_axis_validates,
    lift_rsid_dbsnp,
    primary_genome,
    run_ragged_writer,
)
from tests.dbsnp_writer_fixtures import genome as genome
from tests.liftover_fixtures import STRAND_CHAIN_SIZE, write_two_strand_chain
from tests.ssf_builds import declare_scale

pytestmark = pytest.mark.filterwarnings("ignore::ogquery.format.MixedCpraNormalForms")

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


def test_a_ragged_ssf_build_reads_back_as_cpras_signed_for_alt(ragged: Path) -> None:
    assert len(_A) == 7 and len(_B) == 3  # the fixture holds what it names
    assert_values(values(ragged), _EXPECTED)


def test_a_ragged_ssf_build_counts_each_row_under_its_own_declaration(ragged: Path) -> None:
    assert dropped(ragged) == {"a": {"ref_mismatch": 1}, "b": {}}
    assert manifest_drops(ragged) == {"ref_mismatch": 1}


def test_a_ragged_ssf_build_records_each_source_cpra(ragged: Path) -> None:
    assert source_cpras(ragged) == _SOURCE


def test_a_ragged_ssf_build_stamps_0_4_0_and_uses_dbsnp_names(ragged: Path, genome: Path) -> None:
    manifest = json.loads((ragged / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["format_version"] == "0.4.0"
    assert manifest["cpra_normal_form"]["signed_for"] == "alt"
    names = {path.name for path in ragged.iterdir()}
    assert {"variant_cpra_utf8.npy", "variant_source_cpra_state.npy"} <= names
    assert not {n for n in names if "alid" in n}
    assert names.isdisjoint({"variant_rsid_bytes.npy", "variant_rsid_rows.npy"})
    assert manifest["provenance"]["dbsnp"]["variants"] == {
        "named": 4, "absent": 5, "disputed": 1,
    }
    with open_release(ragged).query() as query:
        names_by_cpra = {
            row["cpra"]: row["rsid"] for row in query.variants(list(_EXPECTED)).values()
        }
    assert names_by_cpra == dict.fromkeys(_EXPECTED) | {
        "1:100003:T:C": "rs10", "1:100003:T:G": "rs10", "1:100013:C:T": "rs14",
        "1:100011:C:T": "rs12",  # given rs12 and rs13 by dbSNP: the lowest names it
    }
    assert_named_axis_validates(ragged, genome, ragged.parent / "dbsnp" / "table")


def test_without_a_byte_genome_a_ragged_ssf_build_writes_0_3_0(tmp_path: Path) -> None:
    snvs = [row for row in _A if len(row[2]) == len(row[3]) == 1]
    store = _build(tmp_path, None, {"a": ("hg38", snvs)})
    manifest = json.loads((store / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["format_version"] == "0.3.0" and "cpra_normal_form" not in manifest


def _reverse_genome(path: Path) -> Path:
    """GRCh38 chr2 for the two-strand chain's reverse chain (hg19 p lifts to 1,000,001 - p,
    complemented): `C` but for `T` at 999,001 (hg19 1,000) and `A` at 998,001 (hg19 2,000)
    and 997,001 (hg19 3,000)."""
    bases = bytearray(b"C" * STRAND_CHAIN_SIZE)
    bases[999_000], bases[998_000], bases[997_000] = ord("T"), ord("A"), ord("A")
    return primary_genome(path, chr2=bytes(bases))


def test_a_reverse_strand_lift_is_signed_for_alt_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The lift re-signs a reverse-strand row for its GRCh38 A1 before the settlement's flip,
    which is for the row as its reader signed it: the two must not both apply.

    - hg19 2:1000 A/G, effect G, `hm_code` 10: projected T/C at 2:999001, REF T declared and
      the genome's, effect allele C ALT: 2:999001:T:C, z = 0.2 / 0.1 = 2, EAF 0.2.
    - hg19 2:2000 C/T, effect T, code 12: projected G/A at 2:998001, whose base is A, the
      effect allele, so the row is flipped to ALT G: z = -3, EAF 0.6; its `source_cpra` is
      the hg19 locus, T (projecting to REF A) first.
    - hg19 2:3000 C/T, effect T, code 10 declares C: projected G/A at 2:997001, whose base
      is A, the projected effect allele, not the declared G. Kept with REF taken from
      GRCh38 (#540), flipped to ALT G: z = -(0.5 / 0.1) = -5, EAF 1 - 0.2 = 0.8, and
      counted `lift_reference_changed`; its `source_cpra` is 2:3000:T:C.
    - hg19 2:4000 C/T, code 10: projected G/A at 2:996001, whose base is C, neither
      allele: `lift_reference_mismatch`."""
    genome = _reverse_genome(tmp_path / "reverse.bytes")
    with ByteGenome.open(genome) as held:  # the fixture holds the bases named above
        bases = [held.fetch("2", p - 1, p) for p in (999_001, 998_001, 997_001, 996_001)]
    assert bases == list("TAAC")
    rows = [
        ("2", 1_000, "A", "G", 0.2, 0.1, 0.2, "10"),
        ("2", 2_000, "C", "T", 0.3, 0.1, 0.4, "12"),
        ("2", 3_000, "C", "T", 0.5, 0.1, 0.2, "10"),
        ("2", 4_000, "C", "T", 0.7, 0.1, 0.5, "10"),
    ]
    # A settlement that drops 2:3000 is refused, naming the Analysis and the site as its
    # source spells it (CONTRIBUTING's fail-loud rule, #540).
    (tmp_path / "refused").mkdir()
    with monkeypatch.context() as patched:
        patched.setattr(
            "opengwasdb.variants.cpra._change_lifted_references", lambda *_args: None
        )
        # `_build` runs the CLI, which reports the refusal it raised.
        with pytest.raises(
            AssertionError,
            match=r"LiftMismatchCarriesAllele\(\"Analysis 'r': source site 2:3000:C:T: 1 ",
        ):
            _build(tmp_path / "refused", genome, {"r": ("hg19", rows)})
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
            _build(tmp_path / "collided", genome, {"r": ("hg19", rows), "c": ("hg19", collided)},
                   chain=chain)
    store = _build(tmp_path, genome, {"r": ("hg19", rows)})
    assert_values(values(store), {
        "2:999001:T:C": ("r", 2.0, 0.2), "2:998001:A:G": ("r", -3.0, 0.6),
        "2:997001:A:G": ("r", -5.0, 0.8),
    })
    assert source_cpras(store) == {
        "2:999001:T:C": "2:1000:A:G", "2:998001:A:G": "2:2000:T:C",
        "2:997001:A:G": "2:3000:T:C",
    }
    assert dropped(store) == {"r": {"lift_reference_mismatch": 1}}
    summary = json.loads((admission_record_for(store) / "admission.json").read_text("utf-8"))
    assert [row["lift_reference_changed"] for row in summary["analyses"]] == [1]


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
