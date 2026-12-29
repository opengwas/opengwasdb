"""Every builder writes format 0.4.0 when given a Byte Genome (#517, spec §2, §4.0, §5).

A tiny study goes through each builder with the genome `tests/cpra_genome.py` describes,
and is read back through ogquery's 0.4.0 reader. Every CPRA, REF, ALT and ALT-signed
value below is worked by hand from that genome and the source rows: the reader's answer
is compared with literals, never with what the builder computed.
"""

from __future__ import annotations

import gzip
import json
import re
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
    assert_records_its_observed_floors,
    assert_values,
    axis_cpras,
    dropped,
    manifest_drops,
    matches_cpra_pin,
    unharmonised_ssf,
    values,
)
from tests.dbsnp_writer_fixtures import (
    LIFT_RSID_CASES,
    lift_rsid_dbsnp,
    primary_genome,
    study_dbsnp,
)
from tests.extraction_fixtures import extract_from_manifest
from tests.liftover_fixtures import write_two_strand_chain
from tests.pass2_fixtures import write_vcf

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
    *, dbsnp: Path | None = None, grch38_rows: list[tuple[Any, ...]] = _GRCH38_ROWS,
) -> Path:
    """The study above as a Dense VCF build, with ``genome`` as its `--byte-genome` (0.4.0),
    or with none (0.3.0, which refuses a lifted indel: ``hg19_rows`` then leaves it out)."""
    tmp.mkdir(parents=True, exist_ok=True)
    a = write_vcf(tmp / "a.vcf", grch38_rows)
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


def test_a_dense_vcf_build_records_each_source_cpra(dense_vcf: Path) -> None:
    axis = open_release(dense_vcf).variant_axis(aliases=False)
    rows = np.arange(axis.n_variants, dtype=np.int64)
    identity = axis.identity_by_indices(rows, expect_space=axis.index_space)
    sources = axis.source_alids_by_indices(rows, expect_space=axis.index_space)
    assert dict(zip(identity["cpra"], sources.tolist(), strict=True)) == _SOURCE_CPRA
    for row, cpra in enumerate(identity["cpra"]):
        chrom, pos, ref, alt = cpra.split(":")
        assert (identity["ref"][row], identity["alt"][row]) == (ref, alt)


def test_a_0_4_0_dense_vcf_build_records_what_an_increment_would_be_pinned_to(
    dense_vcf: Path, genome: Path, tmp_path: Path
) -> None:
    """`provenance.build_inputs` (spec §2c, ADR 0125 §5); a 0.3.0 build records none."""
    from opengwasdb.model.digests import compute_file_sha256
    from opengwasdb.variants.dbsnp_build import dbsnp_input_paths

    manifest = json.loads((dense_vcf / "manifest.json").read_text(encoding="utf-8"))
    inputs = manifest["provenance"]["build_inputs"]
    assert inputs["variant_reference_sha256"] is None
    assert inputs["byte_genome_sha256"] == compute_file_sha256(genome)
    assert inputs["cpra_normal_form"] == manifest["cpra_normal_form"]
    assert inputs["dbsnp_inputs"] == {
        name: compute_file_sha256(path)
        for name, path in dbsnp_input_paths(study_dbsnp(genome)).items()
    }
    assert [row["source_assembly"] for row in inputs["source_assembly"]] == ["hg38", "hg19"]
    assert set(inputs["build_rules"]) == {"admission", "effect_consistency"}
    older = build_study(tmp_path / "older", None, _HG19_ROWS[1:])
    provenance = json.loads((older / "manifest.json").read_text(encoding="utf-8"))["provenance"]
    assert "build_inputs" not in provenance


def test_a_0_4_0_dense_vcf_build_records_each_analysis_s_observed_maf_floor(
    dense_vcf: Path, tmp_path: Path
) -> None:
    """`analyses.tsv` records each Analysis's Observed MAF Floor at build time (#568): a's
    rarest stored association is `1:100013:C:T` at EAF 0.1, b's `3:100004:CA:C` at 0.6
    (MAF 0.4). A 0.3 build records none, so its `analyses.tsv` is as before."""
    assert_records_its_observed_floors(dense_vcf, {"a": 0.1, "b": 0.4})
    older = build_study(tmp_path / "older", None, hg19_rows=_HG19_ROWS[1:])
    assert json.loads((older / "manifest.json").read_text())["format_version"] == "0.3.0"
    assert "observed_maf_floor" not in (older / "analyses.tsv").read_text().split("\n")[0]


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
    tmp = tmp_path_factory.mktemp("declared_and_not")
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


def _build_lifted_dense(tmp_path: Path, manifest: Path, genome: Path) -> Path:
    store = tmp_path / "dense.opengwasdb"
    build_dense_from_vcf_manifest(
        manifest, store, store_id="cpra", release_id="r1",
        byte_genome=genome, dbsnp=study_dbsnp(genome),
        chain_file=write_two_strand_chain(tmp_path / "two_strand.chain"),
    )
    return store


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
    as `duplicate_conflicting` (spec §4.1), leaving it its one other row. A Hybrid build of the
    same study keeps, drops and counts the same."""
    lifted = write_vcf(tmp_path / "lifted.vcf", [
        ("3", 100_011, "T", "C", 0.6, 0.1, 0.25),
        ("3", 100_015, "A", "G", 0.7, 0.1, 0.5),
    ])
    twice = write_vcf(tmp_path / "twice.vcf", [
        ("3", 100_011, "T", "C", 0.6, 0.1, 0.25),
        ("3", 100_011, "T", "C", 0.9, 0.1, 0.25),
        ("3", 100_009, "G", "A", 0.3, 0.1, 0.5),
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
    kept = {"3:100009:G:A": ("twice", 3.0, 0.5), "3:100011:C:T": ("lifted", -6.0, 0.75)}
    store = _build_lifted_dense(tmp_path, manifest, genome)
    assert_values(values(store), kept)
    axis = open_release(store).variant_axis(aliases=False)
    rows = np.arange(axis.n_variants, dtype=np.int64)
    assert axis.source_alids_by_indices(rows, expect_space=axis.index_space).tolist() == list(kept)
    assert dropped(store) == {
        "lifted": {"lift_reference_mismatch": 1}, "twice": {"duplicate_conflicting": 2},
    }
    record = json.loads((admission_record_for(store) / "admission.json").read_text("utf-8"))
    assert [row["lift_reference_changed"] for row in record["analyses"]] == [1, 2]
    # A Hybrid build counts its own rows: the same study, on a plain Variant Reference
    # holding the CPRAs it keeps, keeps, drops and counts the same.
    panel = tmp_path / "panel.txt"
    panel.write_text(CPRA_MARKER + "\n".join(kept) + "\n", encoding="utf-8")
    hybrid = tmp_path / "hybrid.opengwasdb"
    build_hybrid_from_vcf_manifest(
        manifest, hybrid, variant_reference=panel, store_id="cpra", release_id="r1",
        chain_file=write_two_strand_chain(tmp_path / "hybrid.chain"), byte_genome=genome,
        dbsnp=study_dbsnp(genome),
    )
    assert_values(values(hybrid), kept)
    assert dropped(hybrid) == dropped(store)
    record = json.loads((admission_record_for(hybrid) / "admission.json").read_text("utf-8"))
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
    matches_cpra_pin("dense_lift_rsid", store)

    # Through a Variant Reference extracted against the same table, the build is the same:
    # extraction drops each far lift too, so none is left on the axis with no association.
    manifest, chain = tmp_path / "manifest.tsv", tmp_path / "two_strand.chain"
    reference = tmp_path / "study.variant-ref.tsv.gz"
    extract_from_manifest(manifest, reference, byte_genome=genome, dbsnp=table, chain_file=chain)
    build = {"store_id": "cpra", "release_id": "r1", "byte_genome": genome, "chain_file": chain}
    artifact = tmp_path / "artifact.opengwasdb"
    build_dense_from_vcf_manifest(
        manifest, artifact, variant_reference=reference, dbsnp=table, **build
    )
    assert axis_cpras(artifact) == axis_cpras(store)
    assert_values(values(artifact), {**kept, "1:20045:T:C": ("native", 3.0, 0.4)})
    assert dropped(artifact) == dropped(store)
    # A build naming another table refuses the artifact, and so does one given an artifact
    # that names none, as one extracted before it was recorded.
    with gzip.open(reference, "rt", encoding="utf-8") as handle:
        marker, named, *rest = handle.readlines()
    unnamed = tmp_path / "unnamed.variant-ref.tsv.gz"
    with gzip.open(unnamed, "wt", encoding="utf-8") as handle:
        handle.writelines([marker, *rest])
    for given, other, said in (
        (reference, study_dbsnp(genome), "extracted against dbSNP table {"),
        (unnamed, table, "extracted against no dbSNP table"),
    ):
        refused = tmp_path / "refused.opengwasdb"
        with pytest.raises(ValueError, match=re.escape(said)):
            build_dense_from_vcf_manifest(
                manifest, refused, variant_reference=given, dbsnp=other, **build
            )
        assert not refused.exists()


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


# --- seam 4: the stamp, and the genome checked before a source is read -------------------


def _manifest(cpra: CpraDeclarations | None) -> dict[str, Any]:
    manifest = observed_only_release_manifest(
        PrimaryStorageLayout.DENSE, store_id="s", release_id="r",
        encoding=StoreEncoding.decide(EncodingMeasurements(n_analyses=1)),
        association_coverage=AssociationCoverage.GWAS, reference_assembly="GRCh38",
        provenance={"builder": "test"}, cpra=cpra,
    )
    return dict(manifest.to_dict())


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


def test_the_reference_is_compared_by_each_cpra_s_alt_frequency() -> None:
    from opengwasdb.build.eaf_orientation import EafReference, alt_reference

    reference = EafReference("ref", "x", 1, 0.5, {"1:100:A:G": 0.2})
    alt = alt_reference(reference, ["1:100:A:G", "1:100:G:A", "1:200:C:T"])
    # 1:100:A:G: A1 A is REF, so ALT G's frequency is 0.8; 1:100:G:A's ALT is A1, 0.2.
    assert alt.eaf == pytest.approx({"1:100:A:G": 0.8, "1:100:G:A": 0.2})


# --- §21.5: lift_collisions.tsv names its targets by CPRA --------------------------------


# --- #537: settled as columns, each pinned build writes the Store it did ------------------
# `matches_cpra_pin` holds a build to what the code before #537 wrote (and says what it
# compares). The builds pinned are ones the tests already make: here the study, the
# declared and undeclared sources and #543's study, in Dense and in Hybrid; in
# `test_cpra_hybrid` its study; in `test_hm_unplaced` #542's rows, in both layouts.


def test_the_dense_study_writes_the_store_it_did(dense_vcf: Path) -> None:
    # The fixture holds what it names: the study keeps its lifted indel.
    assert "3:100004:CA:C" in values(dense_vcf)
    matches_cpra_pin("dense_study", dense_vcf)


def test_the_declared_and_undeclared_study_writes_the_store_it_did(
    declared_and_not: Path,
) -> None:
    # The fixture holds what it names: each declaration drops its rows.
    assert set(manifest_drops(declared_and_not)) == {
        "ref_mismatch", "allele_not_reference", "indel_ssf_unharmonised",
    }
    matches_cpra_pin("dense_declared_and_not", declared_and_not)


def test_a_hybrid_build_drops_a_lifted_site_whose_source_rsid_dbsnp_places_far_away(
    genome: Path, tmp_path: Path
) -> None:
    """#543 in a Hybrid build, on a plain Variant Reference holding the one lifted CPRA it
    keeps; whatever else it admits goes to the Overflow. It drops what the Dense build
    drops (`test_a_lifted_site_whose_source_rsid_dbsnp_places_far_away_is_dropped`)."""
    panel = tmp_path / "panel.txt"
    panel.write_text(CPRA_MARKER + "3:20005:T:C\n", encoding="utf-8")
    store = tmp_path / "hybrid.opengwasdb"
    build_hybrid_from_vcf_manifest(
        _lift_rsid_manifest(tmp_path, LIFT_RSID_CASES), store, variant_reference=panel,
        chain_file=write_two_strand_chain(tmp_path / "two_strand.chain"), store_id="cpra",
        release_id="r1", byte_genome=genome,
        dbsnp=lift_rsid_dbsnp(tmp_path / "dbsnp", genome),
    )
    kept = {
        f"3:{p}:T:C": ("lifted", 2.0, 0.5) for p, _, far in LIFT_RSID_CASES if not far
    }
    assert_values(values(store), {**kept, "1:20045:T:C": ("native", 3.0, 0.4)})
    assert dropped(store) == {"lifted": {"lift_rsid_disagrees": 5}, "native": {}}
    matches_cpra_pin("hybrid_lift_rsid", store)
