"""Every builder writes format 0.4.0 when given a Byte Genome (#517, spec §2, §4.0, §5).

A tiny study goes through each builder with the genome `tests/cpra_genome.py` describes,
and is read back through ogquery's 0.4.0 reader. Every CPRA, REF, ALT and ALT-signed
value below is worked by hand from that genome and the source rows: the reader's answer
is compared with literals, never with what the builder computed.
"""

from __future__ import annotations

import gzip
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from ogquery.alid import RSID_WIDTH
from ogquery.format import CpraNormalForm, CpraSequence
from ogquery.genome import ByteGenome, ByteGenomeMismatch, write_byte_genome
from ogquery.release import open_release

from opengwasdb.admission.record import admission_record_for
from opengwasdb.admission.rules import Reason
from opengwasdb.build.cpra_build import ByteGenomeRefused, CpraDeclarations, open_cpra_build
from opengwasdb.layouts.dense.build_vcf import build_dense_from_vcf_manifest
from opengwasdb.layouts.hybrid.build import build_hybrid_from_vcf_manifest
from opengwasdb.layouts.release_manifest import observed_only_release_manifest
from opengwasdb.store.open import RSID_INTEGER_FILENAMES
from opengwasdb.store_reader.encoding.plan import EncodingMeasurements, StoreEncoding
from opengwasdb.store_reader.enums import AssociationCoverage, PrimaryStorageLayout
from opengwasdb.variants.cpra import LiftMismatchCarriesAllele
from opengwasdb.variants.dbsnp import DbsnpRsids
from opengwasdb.variants.reference import CPRA_MARKER
from tests.cpra_stores import (
    assert_values,
    dropped,
    manifest_drops,
    unharmonised_ssf,
    values,
)
from tests.dbsnp_writer_fixtures import (
    LIFT_RSID_CASES,
    lift_rsid_dbsnp,
    primary_genome,
    study_dbsnp,
)
from tests.liftover_fixtures import write_two_strand_chain
from tests.pass2_fixtures import write_vcf
from tests.store_digest import files_digest, matches_pin
from tests.test_cpra_hybrid import _build_hybrid, write_study
from tests.test_hm_unplaced import _build_checked, _checked_source

pytestmark = pytest.mark.filterwarnings("ignore::ogquery.format.MixedCpraNormalForms")

@pytest.fixture(scope="module")
def genome(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return primary_genome(tmp_path_factory.mktemp("genome") / "grch38.bytes")


#: Analysis "a", on GRCh38. GWAS-VCF declares REF, and its effect allele is ALT (`ES`).
_GRCH38_ROWS = [
    # An SNV whose REF sorts first: 0.3 signed it for C, 0.4.0 for ALT T, as the source.
    ("1", 100_011, "C", "T", -0.2, 0.1, 0.7),
    # An SNV whose ALT sorts first.
    ("1", 100_003, "T", "C", 0.5, 0.1, 0.2),
    # A substitution sharing its trailing base: trimmed to the SNV 1:100013:C:T.
    ("1", 100_013, "CA", "TA", 0.4, 0.2, 0.1),
    # A deletion of one A from the AAAA run: left-aligned to 1:100004:CA:C.
    ("1", 100_007, "AA", "A", 0.1, 0.05, 0.3),
    # A declared REF the genome contradicts (G): dropped as ref_mismatch.
    ("1", 100_017, "C", "T", 0.3, 0.1, 0.5),
]
#: Analysis "b", on hg19 chr3, lifted by a forward identity chain onto GRCh38 chr3.
_HG19_ROWS = [
    # A lifted deletion: projected, re-anchored and left-aligned to 3:100004:CA:C.
    ("3", 100_007, "AA", "A", 0.2, 0.1, 0.6),
    # A lifted SNV.
    ("3", 100_009, "G", "A", 0.3, 0.1, 0.5),
]

#: Each CPRA the release holds, with its (Analysis, z, EAF), worked by hand: z = ES / SE,
#: signed for ALT, and EAF the ALT's frequency, as each GWAS-VCF reports them.
_EXPECTED = {
    "1:100003:T:C": ("a", 5.0, 0.2),
    "1:100004:CA:C": ("a", 2.0, 0.3),
    "1:100011:C:T": ("a", -2.0, 0.7),
    "1:100013:C:T": ("a", 2.0, 0.1),
    "3:100004:CA:C": ("b", 2.0, 0.6),
    "3:100009:G:A": ("b", 3.0, 0.5),
}
#: Each row's `source_cpra`: a GRCh38 row its own CPRA; a lifted row the source's locus,
#: the allele whose projection is REF first.
_SOURCE_CPRA = {
    "1:100003:T:C": "1:100003:T:C",
    "1:100004:CA:C": "1:100004:CA:C",
    "1:100011:C:T": "1:100011:C:T",
    "1:100013:C:T": "1:100013:C:T",
    "3:100004:CA:C": "3:100007:AA:A",
    "3:100009:G:A": "3:100009:G:A",
}


@pytest.fixture(scope="module")
def dense_vcf(genome: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    return build_study(tmp_path_factory.mktemp("dense_vcf"), genome)


def build_study(
    tmp: Path, genome: Path | None, hg19_rows: list[tuple[Any, ...]] = _HG19_ROWS,
    *, dbsnp: Path | None = None,
) -> Path:
    """The study above as a Dense VCF build, with ``genome`` as its `--byte-genome` (0.4.0),
    or with none (0.3.0, which refuses a lifted indel: ``hg19_rows`` then leaves it out)."""
    tmp.mkdir(parents=True, exist_ok=True)
    a = write_vcf(tmp / "a.vcf", _GRCH38_ROWS)
    b = write_vcf(tmp / "b.vcf", hg19_rows)
    manifest = tmp / "manifest.tsv"
    manifest.write_text(
        "trait_id\tfile_path\ttrait_name\tn\tstored_effect_scale\toriginal_sd_method"
        "\tsource_assembly\n"
        f"a\t{a}\tA\t10000\tsd\tdeclared_standardised\thg38\n"
        f"b\t{b}\tB\t10000\tsd\tdeclared_standardised\thg19\n",
        encoding="utf-8",
    )
    store = tmp / "dense.opengwasdb"
    build_dense_from_vcf_manifest(
        manifest, store, store_id="cpra", release_id="r1",
        chain_file=write_two_strand_chain(tmp / "two_strand.chain"), byte_genome=genome,
        dbsnp=None if genome is None else dbsnp or study_dbsnp(genome),
    )
    return store


def test_a_dense_vcf_build_reads_back_as_cpras_signed_for_alt(dense_vcf: Path) -> None:
    # The fixture plants what it names: each row of each source is in it.
    assert len(_GRCH38_ROWS) == 5 and len(_HG19_ROWS) == 2
    assert_values(values(dense_vcf), _EXPECTED)


def test_a_dense_vcf_build_records_each_source_cpra(dense_vcf: Path) -> None:
    axis = open_release(dense_vcf).variant_axis(aliases=False)
    rows = np.arange(axis.n_variants, dtype=np.int64)
    identity = axis.identity_by_indices(rows, expect_space=axis.index_space)
    sources = axis.source_alids_by_indices(rows, expect_space=axis.index_space)
    assert dict(zip(identity["cpra"], sources.tolist(), strict=True)) == _SOURCE_CPRA
    for row, cpra in enumerate(identity["cpra"]):
        chrom, pos, ref, alt = cpra.split(":")
        assert (identity["ref"][row], identity["alt"][row]) == (ref, alt)


def test_a_0_4_0_manifest_declares_its_form_reference_and_admission(
    dense_vcf: Path, genome: Path
) -> None:
    manifest = json.loads((dense_vcf / "manifest.json").read_text(encoding="utf-8"))
    with ByteGenome.open(genome) as held:
        digest = held.digest()
        source = held.provenance
    sidecar = json.loads(genome.with_name(genome.name + ".json").read_text(encoding="utf-8"))
    assert manifest["format_version"] == "0.4.0"
    assert manifest["cpra_normal_form"] == {
        "alleles": "ref_alt", "signed_for": "alt", "indels": "left_aligned",
        "sequence": {"assembly": "GRCh38", "digest": digest},
    }
    assert manifest["provenance"]["reference_sequence"] == {
        "assembly": "GRCh38", "digest": digest, "sha256": sidecar["data_sha256"],
        "format": "ogquery-byte-genome", "format_version": "1.0", "path": str(genome),
        "source": source,
    }
    admission = manifest["provenance"]["admission"]
    assert admission["rules"] == "admission/18"
    # One key per reason of the rule set, and no other (the manifest sorts its keys).
    assert sorted(admission["dropped"]) == sorted(str(reason) for reason in Reason)
    assert all(type(count) is int for count in admission["dropped"].values())
    assert admission["dropped"]["ref_mismatch"] == 1
    assert sum(admission["dropped"].values()) == 1
    # ogquery's reader opens it and reads the same form.
    form = open_release(dense_vcf).variant_axis(aliases=False).cpra_normal_form
    assert form == CpraNormalForm("ref_alt", "alt", "left_aligned", CpraSequence("GRCh38", digest))


def test_a_0_4_0_release_has_cpra_names_and_integer_rsid_indexes(dense_vcf: Path) -> None:
    names = {path.name for path in dense_vcf.iterdir()}
    assert {"variant_cpra_utf8.npy", "variant_source_cpra_state.npy"} <= names
    assert {name for name in names if "rsid" in name} == RSID_INTEGER_FILENAMES
    assert not {name for name in names if "alid" in name}


def test_the_byte_genome_is_the_switch_and_each_side_writes_one_series(
    genome: Path, tmp_path: Path
) -> None:
    """The same study (less the lifted indel 0.3.0 refuses) built without `--byte-genome` is
    a 0.3.0 release, by name, stamp and value: ALIDs signed for A1, `source_alid`, the rsid
    index, no CPRA name nor 0.4.0 entry. With it, a 0.4.0 release and no 0.3 name. The
    switch is `cpra_build.switched_build`."""
    snv_only = [row for row in _HG19_ROWS if len(row[2]) == len(row[3]) == 1]
    assert len(snv_only) == len(_HG19_ROWS) - 1
    old = build_study(tmp_path / "old", None, snv_only)
    new_store = build_study(tmp_path / "new", genome, snv_only)
    new_names = {path.name for path in new_store.iterdir()}
    assert {"variant_cpra_utf8.npy", "variant_source_cpra_state.npy"} <= new_names
    assert "variant_rsid_index.npy" in new_names
    assert "variant_rsid_bytes.npy" not in new_names
    assert not {n for n in new_names if "alid" in n}
    names = {path.name for path in old.iterdir()}
    assert {"variant_alid_utf8.npy", "variant_source_alid_state.npy"} <= names
    assert {"variant_rsid_bytes.npy", "variant_rsid_rows.npy"} <= names
    assert not {n for n in names if "cpra" in n}
    manifest = json.loads((old / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["format_version"] == "0.3.0"
    assert "cpra_normal_form" not in manifest
    assert not {"reference_sequence", "admission"} & set(manifest["provenance"])
    new = json.loads((new_store / "manifest.json").read_text(encoding="utf-8"))
    assert new["format_version"] == "0.4.0" and "cpra_normal_form" in new
    axis = open_release(old).variant_axis(aliases=False)
    assert not axis.keys_are_cpra
    rows = np.arange(axis.n_variants, dtype=np.int64)
    alids = list(axis.identity_by_indices(rows, expect_space=axis.index_space)["alid"])
    # 1:100011 C/T: the 0.3 ALID is signed for A1 C, the source's effect T negated (-2 at
    # 0.4.0, signed for ALT T); 1:100017, which 0.4.0 drops as ref_mismatch, is kept.
    assert "1:100017:C:T" in alids
    with open_release(old).query() as q:
        ids = [row["analysis_id"] for row in q.analyses_table().values()]
        found = q.lookup(["1:100011:C:T"], ids)
        assert [float(z) for z in found["z"]] == pytest.approx([2.0], abs=1e-3)


# --- seam 2: per-declaration routing, counted per source ----------------------------------


#: Source A, a GWAS-VCF: it declares REF of every row.
_DECLARED_ROWS = [
    # An indel A declares: kept, left-aligned to 1:100004:CA:C.
    ("1", 100_007, "AA", "A", 0.1, 0.05, 0.3),
    # A/C at a genome T: A declares REF A, which GRCh38 contradicts (ref_mismatch).
    ("1", 100_003, "A", "C", 0.2, 0.1, 0.5),
    # A/G at a genome G: A declares REF A, which GRCh38 contradicts (ref_mismatch).
    ("1", 100_009, "A", "G", 0.4, 0.1, 0.5),
]
#: Source B, an unharmonised GWAS-SSF file of the same tuples, declaring nothing: rows are
#: (chromosome, position, other allele, effect allele, beta, SE, effect-allele frequency).
_UNDECLARED_ROWS = [
    # The indel, undeclared: never formed (the layout's own reason, read by the reader).
    ("1", 100_007, "AA", "A", 0.1, 0.05, 0.3),
    # A/C at a genome T: neither allele is GRCh38's (allele_not_reference).
    ("1", 100_003, "A", "C", 0.2, 0.1, 0.5),
    # A/G at a genome G, undeclared: G is REF, so 1:100009:G:A; B's effect allele G is REF,
    # so its row is flipped: z = -(0.3 / 0.1) = -3, EAF = 1 - 0.4 = 0.6.
    ("1", 100_009, "A", "G", 0.3, 0.1, 0.4),
]


@pytest.fixture(scope="module")
def declared_and_not(genome: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _declared_and_not(tmp_path_factory.mktemp("declared_and_not"), genome)


def _declared_and_not(tmp: Path, genome: Path) -> Path:
    a = write_vcf(tmp / "a.vcf", _DECLARED_ROWS)
    b = unharmonised_ssf(tmp / "b.tsv", _UNDECLARED_ROWS)
    manifest = tmp / "manifest.tsv"
    manifest.write_text(
        "trait_id\tfile_path\ttrait_name\tn\tstored_effect_scale\toriginal_sd_method"
        "\tsource_reader_capability\tsource_assembly\n"
        f"a\t{a}\tA\t10000\tsd\tdeclared_standardised\topengwasdb.gwas-vcf\thg38\n"
        f"b\t{b}\tB\t10000\tsd\tdeclared_standardised\topengwasdb.gwas-ssf\thg38\n",
        encoding="utf-8",
    )
    store = tmp / "dense.opengwasdb"
    build_dense_from_vcf_manifest(
        manifest, store, store_id="cpra", release_id="r1",
        byte_genome=genome, dbsnp=study_dbsnp(genome),
    )
    return store


def test_each_source_is_admitted_or_dropped_under_its_own_declaration(
    declared_and_not: Path,
) -> None:
    # The fixture plants one tuple each way in both sources.
    assert [r[:4] for r in _DECLARED_ROWS] == [r[:4] for r in _UNDECLARED_ROWS]
    # The indel A declares is kept; the A/G B leaves undeclared is admitted from B alone,
    # signed for ALT (B's effect allele is REF, so its row is flipped).
    assert_values(
        values(declared_and_not),
        {"1:100004:CA:C": ("a", 2.0, 0.3), "1:100009:G:A": ("b", -3.0, 0.6)},
    )
    assert dropped(declared_and_not) == {
        "a": {"ref_mismatch": 2},
        "b": {"allele_not_reference": 1, "indel_ssf_unharmonised": 1},
    }
    assert manifest_drops(declared_and_not) == {
        "ref_mismatch": 2, "allele_not_reference": 1, "indel_ssf_unharmonised": 1,
    }


def _build_lifted_dense(tmp_path: Path, manifest: Path, genome: Path) -> Path:
    store = tmp_path / "dense.opengwasdb"
    build_dense_from_vcf_manifest(
        manifest, store, store_id="cpra", release_id="r1",
        byte_genome=genome, dbsnp=study_dbsnp(genome),
        chain_file=write_two_strand_chain(tmp_path / "two_strand.chain"),
    )
    return store


def test_a_lifted_cpra_s_source_cpra_is_the_first_in_rank_then_site_order(
    genome: Path, tmp_path: Path
) -> None:
    """Spec §4.0: a lifted row several placements reached takes the first in `(rank, site)`
    order. Two hg19 deletions of one A from chr3's AAAA run, at distinct loci, both form
    3:100004:CA:C without colliding. The earlier source's locus, 3:100007, sorts after the
    later source's, 3:100006: the rank decides, not the site."""
    early = write_vcf(tmp_path / "early.vcf", [("3", 100_007, "AA", "A", 0.2, 0.1, 0.6)])
    late = write_vcf(tmp_path / "late.vcf", [("3", 100_006, "AA", "A", 0.4, 0.1, 0.6)])
    manifest = tmp_path / "manifest.tsv"
    manifest.write_text(
        "trait_id\tfile_path\ttrait_name\tn\tstored_effect_scale\toriginal_sd_method"
        "\tsource_assembly\n"
        f"early\t{early}\tEarly\t10000\tsd\tdeclared_standardised\thg19\n"
        f"late\t{late}\tLate\t10000\tsd\tdeclared_standardised\thg19\n",
        encoding="utf-8",
    )
    store = _build_lifted_dense(tmp_path, manifest, genome)
    axis = open_release(store).variant_axis(aliases=False)
    rows = np.arange(axis.n_variants, dtype=np.int64)
    identity = axis.identity_by_indices(rows, expect_space=axis.index_space)
    sources = axis.source_alids_by_indices(rows, expect_space=axis.index_space)
    # Both rows reached the one CPRA, and site order alone would have named 3:100006.
    assert list(identity["cpra"]) == ["3:100004:CA:C"]
    assert sources.tolist() == ["3:100007:AA:A"]


def test_a_lifted_snv_whose_grch38_base_is_its_alt_is_kept_re_signed_and_counted(
    genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#540, chr3 lifted by the identity chain (100011 is C, 100015 is C):

    - 3:100011 T/C declares REF T, which GRCh38 does not carry, but its ALT C it does: kept
      at 3:100011:C:T with REF taken from GRCh38. Its effect allele C is now REF, so it is
      signed for T: z = -(0.6 / 0.1) = -6, EAF = 1 - 0.25 = 0.75; counted
      `lift_reference_changed`, not dropped;
    - 3:100015 A/G: GRCh38 carries neither allele, so `lift_reference_mismatch`.

    A second Analysis, `twice`, reports 3:100011 T/C twice with different values: the count
    is taken before duplicates resolve, so it counts two rows, and both are then dropped
    as `duplicate_conflicting`, leaving it no stored cell (spec §4.1)."""
    lifted = write_vcf(tmp_path / "lifted.vcf", [
        ("3", 100_011, "T", "C", 0.6, 0.1, 0.25),
        ("3", 100_015, "A", "G", 0.7, 0.1, 0.5),
    ])
    twice = write_vcf(tmp_path / "twice.vcf", [
        ("3", 100_011, "T", "C", 0.6, 0.1, 0.25),
        ("3", 100_011, "T", "C", 0.9, 0.1, 0.25),
    ])
    manifest = tmp_path / "manifest.tsv"
    manifest.write_text(
        "trait_id\tfile_path\ttrait_name\tn\tstored_effect_scale\toriginal_sd_method"
        "\tsource_assembly\n"
        f"lifted\t{lifted}\tLifted\t10000\tsd\tdeclared_standardised\thg19\n"
        f"twice\t{twice}\tTwice\t10000\tsd\tdeclared_standardised\thg19\n",
        encoding="utf-8",
    )
    # A settlement that drops a site GRCh38 carries the ALT of is refused, naming the
    # Analysis that read it and the site as its source spells it (CONTRIBUTING, #540).
    (tmp_path / "refused").mkdir()
    with monkeypatch.context() as patched:
        patched.setattr(
            "opengwasdb.variants.cpra._change_lifted_references", lambda *_args: None
        )
        with pytest.raises(
            LiftMismatchCarriesAllele,
            match=r"^Analysis 'lifted': source site 3:100011:T:C: 1 lifted SNV",
        ):
            _build_lifted_dense(tmp_path / "refused", manifest, genome)
    store = _build_lifted_dense(tmp_path, manifest, genome)
    assert_values(values(store), {"3:100011:C:T": ("lifted", -6.0, 0.75)})
    axis = open_release(store).variant_axis(aliases=False)
    rows = np.arange(axis.n_variants, dtype=np.int64)
    assert axis.source_alids_by_indices(rows, expect_space=axis.index_space).tolist() == [
        "3:100011:C:T"
    ]
    assert dropped(store) == {
        "lifted": {"lift_reference_mismatch": 1}, "twice": {"duplicate_conflicting": 2},
    }
    record = json.loads((admission_record_for(store) / "admission.json").read_text("utf-8"))
    assert [row["lift_reference_changed"] for row in record["analyses"]] == [1, 2]


def _lift_rsid_study(
    tmp: Path, genome: Path | None, table: Path | None,
    cases: list[tuple[int, str, bool]] = LIFT_RSID_CASES,
) -> Path:
    """#543's study (`_lift_rsid_manifest`) as a Dense VCF build."""
    store = tmp / "dense.opengwasdb"
    build_dense_from_vcf_manifest(
        _lift_rsid_manifest(tmp, cases), store, store_id="cpra", release_id="r1",
        byte_genome=genome, dbsnp=table,
        chain_file=write_two_strand_chain(tmp / "two_strand.chain"),
    )
    return store


def _lift_rsid_manifest(tmp: Path, cases: list[tuple[int, str, bool]]) -> Path:
    """#543's study: `lifted`, hg19 chr3's `LIFT_RSID_CASES`, each T/C (z 2, EAF 0.5), and
    `native`, GRCh38 1:20045 T/C (z 3, EAF 0.4) named rs9001, which dbSNP places 150,000 bp
    from `lifted`'s 3:20001 and on another chromosome."""
    lifted = write_vcf(
        tmp / "lifted.vcf",
        [("3", p, "T", "C", 0.2, 0.1, 0.5) for p, _, _ in cases],
        [rsid for _, rsid, _ in cases],
    )
    native = write_vcf(tmp / "native.vcf", [("1", 20_045, "T", "C", 0.3, 0.1, 0.4)], ["rs9001"])
    manifest = tmp / "manifest.tsv"
    manifest.write_text(
        "trait_id\tfile_path\ttrait_name\tn\tstored_effect_scale\toriginal_sd_method"
        "\tsource_assembly\n"
        f"lifted\t{lifted}\tLifted\t10000\tsd\tdeclared_standardised\thg19\n"
        f"native\t{native}\tNative\t10000\tsd\tdeclared_standardised\thg38\n",
        encoding="utf-8",
    )
    return manifest


def test_a_lifted_site_whose_source_rsid_dbsnp_places_far_away_is_dropped(
    genome: Path, tmp_path: Path
) -> None:
    """#543, the owner's ruling of 2 Dec 2026: a lifted site whose source rsid dbSNP places
    100,000 bp or more from its lifted position, or only on another chromosome, is dropped
    as `lift_rsid_disagrees`. A merged-away rsid is placed where its current rsid is, and a
    name a dispute lists is placed at that CPRA. `LIFT_RSID_CASES` names each case. A GRCh38
    source carrying the same far rsid is never asked."""
    table = lift_rsid_dbsnp(tmp_path / "dbsnp", genome)
    bases = ByteGenome.open(genome)
    # The fixture plants what it names: each site is T on GRCh38, as is each placement but
    # 3:120040's, an A, which makes rs9011's place 99,999 bp from its site.
    sites = [position for position, _, _ in LIFT_RSID_CASES]
    assert {bases.fetch("3", p - 1, p) for p in [*sites, 70_005, 120_037, 170_001]} == {"T"}
    assert bases.fetch("3", 120_039, 120_040) == "A" and bases.fetch("1", 20_044, 20_045) == "T"
    rsids = DbsnpRsids(table)
    found = rsids.lookup(["3:170017:T:C", "3:20033:T:C", "3:20029:T:G", "3:120040:A:G"])
    assert found.disputed.tolist() == [True, False, False, False]
    assert found.rsid.tolist() == [9015, 9009, 9008, 9011]
    assert rsids.listed_at("3:170017:T:C") == {9015, 9050}
    assert rsids.merged_into([9004]) == {9004: 9014}
    store = _lift_rsid_study(tmp_path, genome, table)
    kept = {
        f"3:{p}:T:C": ("lifted", 2.0, 0.5) for p, _, far in LIFT_RSID_CASES if not far
    }
    assert_values(values(store), {**kept, "1:20045:T:C": ("native", 3.0, 0.4)})
    assert dropped(store) == {"lifted": {"lift_rsid_disagrees": 5}, "native": {}}
    assert manifest_drops(store) == {"lift_rsid_disagrees": 5}


def test_without_a_dbsnp_table_no_lifted_site_is_asked_where_dbsnp_places_its_rsid(
    tmp_path: Path,
) -> None:
    """#543: a build with no dbSNP table (0.3.0, no `--byte-genome`) keeps every lifted
    site as before, its far rsids with it."""
    # A 0.3.0 axis stores rsids as ASCII of at most `RSID_WIDTH` bytes and refuses any
    # other ID (`write_variant_axis`), so the cases naming none in other digits, and the
    # one of 4,301 digits, are left out here.
    cases = [
        case for case in LIFT_RSID_CASES
        if case[1].isascii() and len(case[1]) <= RSID_WIDTH
    ]
    assert len(cases) == len(LIFT_RSID_CASES) - 3
    store = _lift_rsid_study(tmp_path, None, None, cases)
    axis = open_release(store).variant_axis(aliases=False)
    rows = np.arange(axis.n_variants, dtype=np.int64)
    alids = set(axis.identity_by_indices(rows, expect_space=axis.index_space)["alid"])
    assert alids == {f"3:{p}:C:T" for p, _, _ in cases} | {"1:20045:C:T"}


def test_source_cpra_is_the_first_admitted_placement_by_its_own_declaration(
    genome: Path, tmp_path: Path
) -> None:
    """The review's case: `(rank, site)` is among the placements that reached the CPRA, each
    ranked by its own declaration. chr3:100008-100009 is AG, lifted by the identity chain.

    - the first source declares REF AA of the substitution 3:100008:AA:AG:
      `lift_reference_mismatch` (a lifted substitution's REF is never taken from GRCh38,
      #540; a lifted SNV's would be, so this case needs a substitution);
    - the middle source declares REF AG of 3:100008:AG:AA, which trims to 3:100009:G:A;
    - the last source leaves 3:100008:AA:AG undeclared, which trims to 3:100009:G:A.

    The tuple 3:100008:AA:AG was first read at rank 0, but under the declaration that
    dropped it; admitted, it is rank 2. The first admitted placement is the middle
    source's."""
    first = write_vcf(tmp_path / "first.vcf", [("3", 100_008, "AA", "AG", 0.2, 0.1, 0.6)])
    middle = write_vcf(tmp_path / "middle.vcf", [("3", 100_008, "AG", "AA", 0.3, 0.1, 0.6)])
    last = unharmonised_ssf(
        tmp_path / "last.tsv", [("3", 100_008, "AA", "AG", 0.4, 0.1, 0.6)]
    )
    manifest = tmp_path / "manifest.tsv"
    manifest.write_text(
        "trait_id\tfile_path\ttrait_name\tn\tstored_effect_scale\toriginal_sd_method"
        "\tsource_reader_capability\tsource_assembly\n"
        f"first\t{first}\tF\t10000\tsd\tdeclared_standardised\topengwasdb.gwas-vcf\thg19\n"
        f"middle\t{middle}\tM\t10000\tsd\tdeclared_standardised\topengwasdb.gwas-vcf\thg19\n"
        f"last\t{last}\tL\t10000\tsd\tdeclared_standardised\topengwasdb.gwas-ssf\thg19\n",
        encoding="utf-8",
    )
    store = _build_lifted_dense(tmp_path, manifest, genome)
    assert dropped(store) == {
        "first": {"lift_reference_mismatch": 1}, "middle": {}, "last": {},
    }
    axis = open_release(store).variant_axis(aliases=False)
    rows = np.arange(axis.n_variants, dtype=np.int64)
    identity = axis.identity_by_indices(rows, expect_space=axis.index_space)
    sources = axis.source_alids_by_indices(rows, expect_space=axis.index_space)
    assert list(identity["cpra"]) == ["3:100009:G:A"]
    assert sources.tolist() == ["3:100008:AG:AA"]


# --- seam 4: the stamp, and the genome checked before a source is read -------------------


def _manifest(cpra: CpraDeclarations | None) -> dict[str, Any]:
    manifest = observed_only_release_manifest(
        PrimaryStorageLayout.DENSE, store_id="s", release_id="r",
        encoding=StoreEncoding.decide(EncodingMeasurements(n_analyses=1)),
        association_coverage=AssociationCoverage.GWAS, reference_assembly="GRCh38",
        provenance={"builder": "test"}, cpra=cpra,
    )
    return dict(manifest.to_dict())


def test_cpra_declarations_are_written_exactly_under_0_4_0(genome: Path) -> None:
    """No build writes CPRA keys under a 0.3.0 stamp, nor 0.3 keys under 0.4.0: the one
    manifest constructor stamps by whether it is given the declarations."""
    build = open_cpra_build(genome)
    declared = build.declared({})
    with_cpra, without = _manifest(declared), _manifest(None)
    assert with_cpra["format_version"] == "0.4.0"
    assert with_cpra["cpra_normal_form"] == declared.normal_form
    assert with_cpra["provenance"]["admission"] == declared.admission
    assert without["format_version"] == "0.3.0"
    assert "cpra_normal_form" not in without
    assert not {"reference_sequence", "admission"} & set(without["provenance"])


def test_the_recorded_hashes_are_the_verified_bytes_never_a_second_sidecar_read(
    genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A sidecar rewritten after `verify` (a file replaced mid-build) never reaches the
    manifest: the build records the hashes of the bytes it verified, from the handle."""
    import hashlib
    import shutil

    copy = Path(shutil.copy(genome, tmp_path / "g.bytes"))
    shutil.copy(genome.with_name(genome.name + ".json"), tmp_path / "g.bytes.json")
    verify = ByteGenome.verify

    def verify_then_rewrite(self: ByteGenome) -> None:
        verify(self)
        sidecar = tmp_path / "g.bytes.json"
        recorded = json.loads(sidecar.read_text(encoding="utf-8"))
        sidecar.write_text(json.dumps({**recorded, "data_sha256": "f" * 64}), encoding="utf-8")

    monkeypatch.setattr(ByteGenome, "verify", verify_then_rewrite)
    build = open_cpra_build(copy)
    assert build.data_sha256 == hashlib.sha256(copy.read_bytes()).hexdigest()


def test_a_byte_genome_of_another_assembly_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "hg19.bytes"
    write_byte_genome(path, [("1", ["ACGT"])], assembly="GRCh37", provenance={})
    with pytest.raises(ByteGenomeRefused, match="GRCh37"):
        open_cpra_build(path)


def test_a_byte_genome_unlike_its_sidecar_is_refused_before_any_source_is_read(
    genome: Path, tmp_path: Path
) -> None:
    tampered = tmp_path / "tampered.bytes"
    data = bytearray(genome.read_bytes())
    data[100_002] = ord("A") if data[100_002] != ord("A") else ord("C")  # 1:100003, T
    tampered.write_bytes(bytes(data))
    sidecar = genome.with_name(genome.name + ".json")
    tampered.with_name(tampered.name + ".json").write_bytes(sidecar.read_bytes())
    manifest = tmp_path / "manifest.tsv"
    manifest.write_text(
        "trait_id\tfile_path\ttrait_name\tn\tstored_effect_scale\toriginal_sd_method"
        "\tsource_assembly\n"
        f"a\t{tmp_path / 'no-such.vcf'}\tA\t10000\tsd\tdeclared_standardised\thg38\n",
        encoding="utf-8",
    )
    # The source does not exist: refusing the genome first is what the test sees.
    with pytest.raises(ByteGenomeMismatch, match="sequence digest"):
        build_dense_from_vcf_manifest(
            manifest, tmp_path / "s.opengwasdb", store_id="s", release_id="r",
            byte_genome=tampered, dbsnp=study_dbsnp(genome),
        )


# --- §9.1: the EAF orientation check is ALT-oriented ------------------------------------


def _alt_flipped_consensus() -> dict[str, dict[str, float]]:
    """600 SNVs: half whose REF sorts first (A1 is REF), half whose ALT does. Analysis
    "flipped" runs opposite to b and c between the two halves, and shares their noise
    within each half."""
    noise = np.random.default_rng(517).normal(0.0, 0.08, 600)
    out: dict[str, dict[str, float]] = {"flipped": {}, "b": {}, "c": {}}
    for i, e in enumerate(noise.tolist()):
        a1_is_ref = i % 2 == 0
        cpra = f"1:{1_000_000 + i}:{'A:G' if a1_is_ref else 'G:A'}"
        out["flipped"][cpra] = (0.7 if a1_is_ref else 0.3) + e
        out["b"][cpra] = out["c"][cpra] = (0.3 if a1_is_ref else 0.7) + e
    return out


def test_an_alt_frequency_opposite_its_consensus_fails_the_build() -> None:
    """The review's 600-site case: in ALT, "flipped" correlates negatively with the others
    and the build fails; turned to A1 first, as round 1 did, it would have passed."""
    from opengwasdb.build.eaf_orientation import EafOrientationError, verify_eaf_orientation

    observations = _alt_flipped_consensus()
    cpras = list(observations["b"])
    alt_x = np.array([observations["flipped"][c] for c in cpras])
    alt_c = np.array([observations["b"][c] for c in cpras])
    complement = np.array([c.endswith("A:G") for c in cpras])
    a1_x = np.where(complement, 1 - alt_x, alt_x)
    a1_c = np.where(complement, 1 - alt_c, alt_c)
    # The fixture is what it says: negative in ALT, positive in A1.
    assert np.corrcoef(alt_x, alt_c)[0, 1] < -0.5 < 0.5 < np.corrcoef(a1_x, a1_c)[0, 1]
    with pytest.raises(EafOrientationError):
        verify_eaf_orientation(observations, keys_are_cpras=True)


def test_the_reference_is_compared_by_each_cpra_s_alt_frequency() -> None:
    from opengwasdb.build.eaf_orientation import EafReference, alt_reference

    reference = EafReference("ref", "x", 1, 0.5, {"1:100:A:G": 0.2})
    alt = alt_reference(reference, ["1:100:A:G", "1:100:G:A", "1:200:C:T"])
    # 1:100:A:G: A1 A is REF, so ALT G's frequency is 0.8; 1:100:G:A's ALT is A1, 0.2.
    assert alt.eaf == pytest.approx({"1:100:A:G": 0.8, "1:100:G:A": 0.2})


# --- §21.5: lift_collisions.tsv names its targets by CPRA --------------------------------


def test_a_0_4_0_lift_collision_ledger_names_its_target_cpra(
    genome: Path, tmp_path: Path
) -> None:
    """`write_collision_chain` lifts hg19 1:501 and 1:1001 both to 1:5501, where the genome
    holds T (the background: position p is "TGCA"[(p - 1) % 4]); T/C there is the CPRA
    1:5501:T:C. Both sources are dropped, and the ledger names them under `target_cpra`."""
    from tests.admission_helpers import lift_collision_ledger
    from tests.lift_collision_fixtures import named_row
    from tests.liftover_fixtures import vcf_manifest, write_collision_chain
    from tests.residual_fixtures import write_gwas_vcf_with_eaf

    rows = [
        named_row(501, "T", "C", "rs_first"),
        named_row(1_001, "T", "C", "rs_second"),
        named_row(1_501, "T", "G", "rs_clean"),  # 1:6001, T: 1:6001:T:G alone
    ]
    vcfs = {"a": write_gwas_vcf_with_eaf(tmp_path / "a.vcf", rows)}
    store = tmp_path / "dense.opengwasdb"
    build_dense_from_vcf_manifest(
        vcf_manifest(tmp_path, vcfs, assembly="hg19"), store, store_id="s", release_id="r",
        chain_file=write_collision_chain(tmp_path / "forward.chain"),
        byte_genome=genome, dbsnp=study_dbsnp(genome),
    )
    assert list(values(store)) == ["1:6001:T:G"]
    ledger = lift_collision_ledger(store)
    assert ledger[0] == "target_cpra\tsource_key\trsid"
    assert sorted(ledger[1:]) == [
        "1:5501:T:C\t1:1001:T:C\trs_second", "1:5501:T:C\t1:501:T:C\trs_first",
    ]


# --- #537: settled as columns, the fixture builds write the Stores they did ---------------

#: The pins `test_each_0_4_0_fixture_build_writes_the_store_it_did` compares with: each
#: build's Store Release (`store_digest`), Admission Record and drops, written by the code
#: at 7e7c2f8, before #537 settled sites as columns and wrote the CPRA axis from them.
_CPRA_GOLDEN = Path(__file__).parent / "golden" / "cpra_stores.json"


def _hybrid_lift_rsid(tmp: Path, genome: Path) -> Path:
    """#543's study as a Hybrid build, on a plain Variant Reference holding the one lifted
    CPRA it keeps; the rest of what it admits goes to the Overflow."""
    panel = tmp / "panel.txt"
    panel.write_text(CPRA_MARKER + "3:20005:T:C\n", encoding="utf-8")
    store = tmp / "hybrid.opengwasdb"
    build_hybrid_from_vcf_manifest(
        _lift_rsid_manifest(tmp, LIFT_RSID_CASES), store, variant_reference=panel,
        chain_file=write_two_strand_chain(tmp / "two_strand.chain"), store_id="cpra",
        release_id="r1", byte_genome=genome, dbsnp=lift_rsid_dbsnp(tmp / "dbsnp", genome),
    )
    return store


def _hybrid_study(tmp: Path, _genome: Path) -> Path:
    """`test_cpra_hybrid`'s study as a Hybrid build, its extracted Variant Reference
    re-written with no time in its gzip header, so the manifest's digest of that input
    is the same bytes each run."""
    study = write_study(tmp)
    reference = study[2]
    reference.write_bytes(gzip.compress(gzip.decompress(reference.read_bytes()), mtime=0))
    return _build_hybrid(tmp, study)


#: Each pinned build, and the drops that show it reached what it is pinned for: a lifted
#: indel and a REF mismatch; each declaration's drops; #543's `lift_rsid_disagrees`; #542's
#: unplaced rows, kept (counted `hm_unplaced_verified`) and dropped.
_PINNED_BUILDS: dict[str, tuple[Callable[[Path, Path], Path], set[str]]] = {
    "dense_study": (build_study, {"ref_mismatch"}),
    "dense_declared_and_not": (
        _declared_and_not, {"ref_mismatch", "allele_not_reference", "indel_ssf_unharmonised"},
    ),
    "dense_lift_rsid": (
        lambda tmp, genome: _lift_rsid_study(tmp, genome, lift_rsid_dbsnp(tmp / "db", genome)),
        {"lift_rsid_disagrees"},
    ),
    "dense_unplaced": (
        lambda tmp, genome: _build_checked("dense", _checked_source(tmp, "15"), genome, tmp),
        {"hm_unplaced"},
    ),
    "hybrid_study": (_hybrid_study, {"ref_mismatch", "allele_not_reference"}),
    "hybrid_lift_rsid": (_hybrid_lift_rsid, {"lift_rsid_disagrees"}),
    "hybrid_unplaced": (
        lambda tmp, genome: _build_checked("hybrid", _checked_source(tmp, "15"), genome, tmp),
        {"hm_unplaced"},
    ),
}


@pytest.mark.parametrize("name", list(_PINNED_BUILDS))
def test_each_0_4_0_fixture_build_writes_the_store_it_did(
    genome: Path, tmp_path: Path, name: str
) -> None:
    """#537: settling a placement's sites as columns, and writing the CPRA axis from them,
    changes no byte of what a build writes: every array's values, every other file of the
    Store Release and its Admission Record, and each Analysis's drops by reason, as the
    code before it wrote them (`_CPRA_GOLDEN`)."""
    build, reached = _PINNED_BUILDS[name]
    store = build(tmp_path, genome)
    record = json.loads((admission_record_for(store) / "admission.json").read_text("utf-8"))
    # The fixture reaches what it is pinned for, and admits rows.
    assert reached <= manifest_drops(store).keys()
    assert all(row["admitted"] for row in record["analyses"])
    if name.endswith("_unplaced"):
        assert [row["hm_unplaced_verified"] for row in record["analyses"]] == [4]
    if name.endswith("_lift_rsid"):
        assert "3:20005:T:C" in values(store)
    matches_pin(name, store, {
        "admission": files_digest(admission_record_for(store)), "dropped": dropped(store),
    }, _CPRA_GOLDEN)
