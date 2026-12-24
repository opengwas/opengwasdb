"""Tests for opengwasdb.readers (issue #19; extended by #20, #21, #84):
capability resolution, the GWAS-VCF and GWAS-SSF readers, the in-memory
fake, and the conformance suite all three share.
"""

from __future__ import annotations

import gzip
import math
import subprocess
from pathlib import Path

import numpy as np
import pytest

import opengwasdb.readers.finngen as finngen_module
import opengwasdb.readers.gwas_ssf as gwas_ssf_module
import opengwasdb.readers.tabular as tabular_module
from opengwasdb.build.phenotype_sd import estimate_phenotype_sd
from opengwasdb.model.enums import OriginalSdMethod, StoredEffectScale
from opengwasdb.readers import (
    FakeReader,
    FinnGenR13Reader,
    GwasSsfReader,
    GwasVcfReader,
    ReaderAssociation,
    SiteMetrics,
    UnsignedZScoreError,
    resolve_reader,
    site_metrics_arrays,
)


def _write_vcf(path: Path, body: str, study_type: str = "Continuous") -> None:
    """Write a minimal GWAS-VCF fixture to ``path``, including AF alongside
    the effect/precision fields ``tests/test_vcf_source.py`` already uses."""
    header = f"""\
##fileformat=VCFv4.2
##FILTER=<ID=PASS,Description="All filters passed">
##FORMAT=<ID=ES,Number=A,Type=Float,Description="Effect size relative to ALT">
##FORMAT=<ID=SE,Number=A,Type=Float,Description="Standard error of effect size">
##FORMAT=<ID=EZ,Number=A,Type=Float,Description="Z-score, if used to derive EFFECT/SE">
##FORMAT=<ID=AF,Number=A,Type=Float,Description="Alternate allele frequency">
##SAMPLE=<ID=STUDY1,StudyType={study_type}>
#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tSTUDY1
"""
    path.write_text(header + body, encoding="utf-8")


def _bgzip_index(vcf: Path) -> Path:
    """Compress + tabix-index a plain VCF (what extract_at_sites's `-R` needs),
    matching ``tests/test_ancestry_assignment.py``'s identical helper for
    ``extract_af_at_sites`` -- both readers hit the same bcftools -R
    requirement."""
    out = vcf.with_suffix(".vcf.gz")
    subprocess.run(
        ["bcftools", "view", str(vcf), "-Oz", "-o", str(out), "--write-index=tbi"],
        check=True,
        capture_output=True,
    )
    return out


# --- resolve_reader(): the single, documented resolution point ---


_SSF_HEADER = [
    "chromosome",
    "base_pair_location",
    "effect_allele",
    "other_allele",
    "beta",
    "standard_error",
    "effect_allele_frequency",
]


def _write_ssf(path: Path, rows: list[dict]) -> None:
    """Write a filtered/harmonised GWAS-SSF ``.tsv.gz`` fixture."""
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        fh.write("\t".join(_SSF_HEADER) + "\n")
        for row in rows:
            fh.write("\t".join(str(row.get(col, "")) for col in _SSF_HEADER) + "\n")


def _variant_bytes(reader: FinnGenR13Reader | GwasSsfReader) -> bytes:
    """Serialize the reader output exactly as a builder-facing byte stream."""
    return b"".join(
        f"{variant.chromosome}\t{variant.position}\t{variant.ref}\t{variant.alt}\t{variant.rsid}\n".encode()
        for variant in reader.stream_variants()
    )


def _legacy_variant_bytes(variants) -> bytes:
    return b"".join(
        f"{variant.chromosome}\t{variant.position}\t{variant.ref}\t{variant.alt}\t{variant.rsid}\n".encode()
        for variant in variants
    )


def test_resolve_reader_rejects_unknown_capability(tmp_path):
    with pytest.raises(
        ValueError,
        match=(
            r"unknown source reader capability '.*'; "
            r"known: opengwasdb\.association-tsv, opengwasdb\.besd, opengwasdb\.column-map, "
            r"opengwasdb\.finngen-r13, "
            r"opengwasdb\.gwas-ssf, opengwasdb\.gwas-vcf"
        ),
    ):
        resolve_reader(
            "opengwasdb.some-future-format", tmp_path / "study.vcf", StoredEffectScale.SD
        )


# --- Shared conformance suite: same assertions against GwasVcfReader and FakeReader ---


def _gwas_vcf_reader(tmp_path: Path) -> GwasVcfReader:
    vcf = tmp_path / "study.vcf"
    _write_vcf(
        vcf,
        # REF=A, ALT=G -> A1=A, effect allele (ALT=G) is A2 -> z negated, AF flipped.
        "1\t100\t.\tA\tG\t.\tPASS\t.\tES:SE:AF\t1.0:0.5:0.30\n"
        # REF=G, ALT=A -> A1=A, effect allele (ALT=A) is A1 -> no flip.
        "1\t200\t.\tG\tA\t.\tPASS\t.\tES:SE:AF\t1.0:0.5:0.70\n",
    )
    # Bgzip+index: stream_associations works on a plain VCF, but
    # extract_at_sites's bcftools -R region lookup requires an index.
    return GwasVcfReader(_bgzip_index(vcf), StoredEffectScale.SD)


def _gwas_ssf_reader(tmp_path: Path) -> GwasSsfReader:
    path = tmp_path / "study.tsv.gz"
    _write_ssf(
        path,
        [
            # effect_allele=G, other_allele=A -> A1=A, effect (G) is A2 ->
            # z negated, af flipped -- same fixture shape as _gwas_vcf_reader.
            {
                "chromosome": "1", "base_pair_location": 100,
                "effect_allele": "G", "other_allele": "A",
                "beta": 1.0, "standard_error": 0.5, "effect_allele_frequency": 0.30,
            },
            # effect_allele=A, other_allele=G -> A1=A -> no flip.
            {
                "chromosome": "1", "base_pair_location": 200,
                "effect_allele": "A", "other_allele": "G",
                "beta": 1.0, "standard_error": 0.5, "effect_allele_frequency": 0.70,
            },
        ],
    )
    return GwasSsfReader(path, StoredEffectScale.SD)


def _fake_reader() -> FakeReader:
    return FakeReader(
        associations=[
            ReaderAssociation(
                chromosome="1",
                position=100,
                ref="A",
                alt="G",
                z=-2.0,
                se=0.5,
                stored_effect_scale=StoredEffectScale.SD,
            ),
            ReaderAssociation(
                chromosome="1",
                position=200,
                ref="G",
                alt="A",
                z=2.0,
                se=0.5,
                stored_effect_scale=StoredEffectScale.SD,
            ),
        ],
        sites={
            "1:100:A:G": SiteMetrics(af=0.70, se=0.5),
            "1:200:A:G": SiteMetrics(af=0.70, se=0.5),
        },
    )


def _finngen_reader() -> FinnGenR13Reader:
    # Captured verbatim from the public R13 AB1_ACTINOMYCOSIS endpoint.
    return FinnGenR13Reader(
        Path(__file__).parent / "fixtures" / "finngen_r13.tsv",
        StoredEffectScale.SD,
    )


@pytest.fixture(params=["gwas_vcf", "fake", "gwas_ssf", "finngen_r13"])
def reader(request, tmp_path):
    if request.param == "gwas_vcf":
        return _gwas_vcf_reader(tmp_path)
    if request.param == "gwas_ssf":
        return _gwas_ssf_reader(tmp_path)
    if request.param == "finngen_r13":
        return _finngen_reader()
    return _fake_reader()


def _malformed_fake_reader() -> FakeReader:
    """A frequency outside [0, 1] violates ReaderAssociation's own invariant --
    raised at construction, which is what lets "rejection of malformed input"
    be a genuinely shared, reader-agnostic conformance check rather than one
    only a file-parsing reader can exercise. (An unusable SE is not malformed:
    it is the source's, and Association Admission drops and logs the row.)"""
    return FakeReader(
        associations=[
            ReaderAssociation(
                chromosome="1",
                position=100,
                ref="A",
                alt="G",
                z=1.0,
                se=0.5,
                stored_effect_scale=StoredEffectScale.SD,
                eaf=1.5,
            )
        ]
    )


@pytest.fixture
def malformed_reader_factory():
    """Only the fake is exercised here: GWAS-VCF's own malformed-input
    rejection (an unrecognised header StudyType) no longer exists as of
    issue #17 -- `stored_effect_scale` is supplied by the caller at
    construction, not derived from the file's header, so `GwasVcfReader` has
    no remaining file-content validation of its own to reject on. A zero-arg
    callable rather than an already-built reader, so the fake's construction
    ValueError is caught by the test's own `pytest.raises`, not by fixture
    setup."""
    return _malformed_fake_reader


def test_reader_conformance_rejects_malformed_input(malformed_reader_factory):
    with pytest.raises(ValueError):
        list(malformed_reader_factory().stream_associations())


def test_reader_conformance(reader):
    """Every reader orients associations and frequencies to A1, holds no negative SE,
    extracts only the sites asked for, and streams a variant for each association
    (issue #20)."""
    associations = list(reader.stream_associations())
    assert len(associations) >= 2
    assert all(a.se >= 0 for a in associations)
    by_position = {a.position: a for a in associations}
    if isinstance(reader, FinnGenR13Reader):
        assert by_position[13668].z == pytest.approx(1.99175 / 1.46977)
        assert by_position[19234].z == pytest.approx(2.16344 / 10.5777)
        sites = reader.extract_at_sites(["1:13668:A:G", "1:19234:A:G"])
        assert sites["1:13668:A:G"].af == pytest.approx(0.00596897)
        assert sites["1:19234:A:G"].af == pytest.approx(1.0 - 6.76508e-05)
        requested = "1:13668:A:G"
    else:
        assert by_position[100].z == pytest.approx(-2.0)
        assert by_position[200].z == pytest.approx(2.0)
        sites = reader.extract_at_sites(["1:100:A:G", "1:200:A:G"])
        assert sites["1:100:A:G"].af == pytest.approx(0.70)
        assert sites["1:200:A:G"].af == pytest.approx(0.70)
        requested = "1:100:A:G"
    assert all(metrics.se >= 0 for metrics in sites.values())
    assert set(reader.extract_at_sites([requested])) == {requested}
    assoc_positions = {(a.chromosome, a.position, a.ref, a.alt) for a in associations}
    assert assoc_positions <= {v.site for v in reader.stream_variants()}


def test_finngen_variant_projection_preserves_exact_output_without_parsing_statistics(
    tmp_path, monkeypatch
):
    path = tmp_path / "finngen.tsv"
    path.write_text(
        '"extra"\t"alt"\t"rsids"\t"pos"\t"#chrom"\t"ref"\t'
        '"beta"\t"sebeta"\t"af_alt"\t"pval"\t"mlogp"\t"nearest_genes"\n'
        "x\tA\trs100,rs101\t100\t1\tG\tbad-beta\tbad-se\tbad-af\tbad-p\tbad-m\tGENE1\n"
        "x\tG\t.\t200\t1\tA\tbad-beta\tbad-se\tbad-af\tbad-p\tbad-m\tGENE2\n"
        "x\tA\trs102\t100\t1\tG\tbad-beta\tbad-se\tbad-af\tbad-p\tbad-m\tGENE1\n"
        "x\tC\trsX\t300\t23\tA\tbad-beta\tbad-se\tbad-af\tbad-p\tbad-m\tGENEX\n"
        "x\tC\trsBadChrom\t400\t\tA\tbad-beta\tbad-se\tbad-af\tbad-p\tbad-m\tGENE\n"
        "x\tC\trsBadPos\t0\t1\tA\tbad-beta\tbad-se\tbad-af\tbad-p\tbad-m\tGENE\n"
        "x\tN\trsBadAllele\t500\t1\tA\tbad-beta\tbad-se\tbad-af\tbad-p\tbad-m\tGENE\n"
        '"x"\t"A"\t"rsQuoted"\t"600"\t"1"\t"G"\tbad-beta\tbad-se\tbad-af\tbad-p\tbad-m\tGENE\n',
        encoding="utf-8",
    )

    legacy = _legacy_variant_bytes(finngen_module.stream_full_row_variants(path))

    def fail_if_called(value):
        raise AssertionError(f"variant projection parsed association statistic {value!r}")

    monkeypatch.setattr(tabular_module, "parse_finite_float", fail_if_called)
    monkeypatch.setattr(tabular_module, "parse_positive_float", fail_if_called)
    monkeypatch.setattr(tabular_module, "parse_af", fail_if_called)

    projected = _variant_bytes(FinnGenR13Reader(path))

    assert projected == legacy == (
        b"1\t100\tG\tA\trs100\n"
        b"1\t200\tA\tG\t\n"
        b"1\t100\tG\tA\trs102\n"
        b"X\t300\tA\tC\trsX\n"
        b"1\t600\tG\tA\trsQuoted\n"
    )


# --- GWAS-VCF manifest authority (issue #17) ---


def test_gwas_vcf_reader_extract_at_sites_with_no_sites_returns_empty(tmp_path):
    vcf = tmp_path / "study.vcf"
    _write_vcf(vcf, "1\t100\t.\tA\tG\t.\tPASS\t.\tES:SE:AF\t1.0:0.5:0.30\n")

    assert GwasVcfReader(vcf, StoredEffectScale.SD).extract_at_sites([]) == {}


# --- GWAS-SSF reader (issue #84) ---


def test_gwas_ssf_reader_extract_at_sites_with_no_sites_returns_empty(tmp_path):
    path = tmp_path / "study.tsv.gz"
    _write_ssf(
        path,
        [
            {
                "chromosome": "1", "base_pair_location": 100,
                "effect_allele": "G", "other_allele": "A",
                "beta": 1.0, "standard_error": 0.5, "effect_allele_frequency": 0.30,
            }
        ],
    )

    assert GwasSsfReader(path, StoredEffectScale.SD).extract_at_sites([]) == {}


@pytest.mark.parametrize(
    ("reader_type", "header"),
    [
        (FinnGenR13Reader, "#chrom\tpos\tref\n"),
        (GwasSsfReader, "chromosome\tbase_pair_location\tother_allele\n"),
    ],
)
def test_projected_variant_reader_fails_loudly_when_identity_column_is_missing(
    tmp_path, reader_type, header
):
    path = tmp_path / "missing-required-column.tsv"
    path.write_text(header, encoding="utf-8")

    with pytest.raises(ValueError, match="missing required variant columns"):
        list(reader_type(path).stream_variants())


@pytest.mark.parametrize(
    ("rsid", "variant_id", "expected"),
    [
        # GCST004988 names 1:905 this way; GCST010723 names it plain rs199633771.
        ("", "rs199633771:13122834:C:T", "rs199633771"),
        # GCST004030 at 21:16858252.
        ("", "rs34994416;rs199928265", "rs34994416"),
        ("", "esv1;nsv2", ""),
    ],
)
def test_gwas_ssf_names_a_variant_by_its_plain_rs_identifier(
    tmp_path, rsid, variant_id, expected
):
    """Issue #306: a compound `rsN:pos:a:b` id names `rsN`, and a `;` list names
    its first rs item, in the projection a build harvests and the full-row
    parser alike -- so two sources writing one name two ways agree on it."""
    path = tmp_path / "study.tsv"
    path.write_text(
        "chromosome\tbase_pair_location\tother_allele\teffect_allele\trsid\tvariant_id\n"
        f"1\t100\tA\tG\t{rsid}\t{variant_id}\n",
        encoding="utf-8",
    )

    projected = [variant.rsid for variant in GwasSsfReader(path).stream_variants()]
    legacy = [variant.rsid for variant in gwas_ssf_module.stream_full_row_variants(path)]

    assert projected == legacy == [expected]


# --- Site extraction: orientation, palindromes, liftover (issue #21) ---


def _af_se_vcf(tmp_path: Path, rows: list[str]) -> Path:
    header = (
        "##fileformat=VCFv4.2\n"
        '##FORMAT=<ID=AF,Number=A,Type=Float,Description="Allele frequency">\n'
        '##FORMAT=<ID=SE,Number=A,Type=Float,Description="Standard error">\n'
        "##SAMPLE=<ID=S1,StudyType=Continuous>\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\n"
    )
    path = tmp_path / "af_se_study.vcf"
    path.write_text(header + "".join(rows), encoding="utf-8")
    return path


class _FakeLiftover:
    """Stand-in for pyliftover.LiftOver: shifts chr1 positions by +64620."""

    def convert_coordinate(self, chrom, pos0):  # noqa: D401
        if chrom != "chr1":
            return []
        return [("chr1", pos0 + 64620, "+", 0)]


class _AmbiguousLiftover:
    def convert_coordinate(self, chrom, pos0):
        return [(chrom, pos0 + 100, "+", 100), (chrom, pos0 + 200, "+", 99)]


def test_extract_at_sites_refuses_ambiguous_liftover_mapping(tmp_path):
    vcf = _af_se_vcf(
        tmp_path,
        ["1\t1000\t.\tC\tA\t.\tPASS\t.\tAF:SE\t0.25:0.1\n"],
    )

    with pytest.raises(ValueError, match="ambiguous liftover"):
        GwasVcfReader(vcf, liftover=_AmbiguousLiftover()).extract_at_sites(
            {"1:1100:G:T"}
        )


def test_extract_at_sites_refuses_indel_liftover_without_allele_projection(tmp_path):
    vcf = _af_se_vcf(
        tmp_path,
        ["1\t1000\t.\tCA\tC\t.\tPASS\t.\tAF:SE\t0.25:0.1\n"],
    )

    with pytest.raises(ValueError, match="biallelic SNP"):
        GwasVcfReader(vcf, liftover=_FakeLiftover()).extract_at_sites(
            {"1:65620:C:CA"}
        )


# --- site_metrics_arrays + phenotype-SD estimator, end-to-end (issue #21 AC4) ---


def test_phenotype_sd_estimator_driven_end_to_end_from_a_real_analysis(tmp_path):
    """Ancestry assignment and SD estimation share one extraction call: this
    drives `estimate_phenotype_sd` entirely from `GwasVcfReader.extract_at_sites`
    output for a real (fixture) GWAS-VCF, not synthetic se/af arrays built by
    hand as `tests/test_phenotype_sd.py` does."""
    rng = np.random.default_rng(7)
    n = 300
    sample_size = 20_000.0
    sd_true = 2.5
    afs = rng.uniform(0.05, 0.5, n)
    # se implied by the asymptotic SE model the ADR-0029 estimator inverts:
    # se = sd / sqrt(2*af*(1-af)*N).
    ses = sd_true / np.sqrt(2.0 * afs * (1.0 - afs) * sample_size)

    rows = [
        f"1\t{1000 + i}\t.\tC\tA\t.\tPASS\t.\tAF:SE\t{af:.6g}:{se:.6g}\n"
        for i, (af, se) in enumerate(zip(afs, ses, strict=True))
    ]
    vcf = _bgzip_index(_af_se_vcf(tmp_path, rows))
    wanted = {f"1:{1000 + i}:A:C" for i in range(n)}

    sites = GwasVcfReader(vcf, StoredEffectScale.SD).extract_at_sites(wanted)
    assert len(sites) == n

    se_arr, af_arr = site_metrics_arrays(sites)
    result = estimate_phenotype_sd(
        OriginalSdMethod.ESTIMATED_FROM_SOURCE_MAF, sample_size, se=se_arr, af=af_arr
    )

    assert result.method is OriginalSdMethod.ESTIMATED_FROM_SOURCE_MAF
    assert result.sd == pytest.approx(sd_true, rel=1e-2)


# --- FakeReader: usable with no bcftools/fixture VCF dependency ---


# --- Metrics projection: the one-pass resolver's row stream (issue #207) ---


def _metrics_fields(rows) -> list[tuple]:
    """Rows as comparable tuples, so two streams can be compared field for field.

    `rsid` is deliberately not one of them: it is the one field the metrics seam
    does not carry, and the parity claim is about the nine it does.
    """
    return [
        (
            row.chromosome,
            row.position,
            row.ref,
            row.alt,
            row.alid,
            row.flipped,
            row.af_alt,
            row.beta,
            row.se,
        )
        for row in rows
    ]


def _metrics_rows(path: Path) -> list[tuple]:
    return _metrics_fields(GwasSsfReader(path).stream_metrics())


def _reference_metrics_rows(path: Path) -> list[tuple]:
    return _metrics_fields(gwas_ssf_module.stream_full_row_metrics(path))


def _write_metrics_fixture(path: Path, rows: list[str], header: str | None = None) -> None:
    columns = header or "\t".join(_SSF_HEADER)
    path.write_text(columns + "\n" + "".join(row + "\n" for row in rows), encoding="utf-8")


# Every row here is one the projection has to agree about: a plain row, a row
# whose effect allele is not the canonical A1 (so `flipped` is load-bearing), a
# lowercase allele, a `chr`-prefixed chromosome, an indel, and rows the
# full-row parser drops outright (bad position, identical alleles, too few
# cells). A projection tested only on well-formed rows would not have been
# tested at all.
_METRICS_FIXTURE_ROWS = [
    "1\t100\tA\tC\t0.10\t0.20\t0.30\t10",
    "1\t200\tC\tA\t0.11\t0.21\t0.31\t10",
    "1\t300\ta\tc\t0.12\t0.22\t0.32\t10",
    "chr1\t400\tA\tC\t0.13\t0.23\t0.33\t10",
    # Deletions whose harmoniser code, 11 or 10, declares the other allele the
    # reference (ADR 0079), and an indel whose code 12 declares none.
    "1\t500\tA\tCG\t0.14\t0.24\t0.34\t11",
    "1\t550\tA\tCG\t0.14\t0.24\t0.34\t10",
    "1\t560\tA\tCG\t0.14\t0.24\t0.34\t12",
    "1\t0\tA\tC\t0.15\t0.25\t0.35\t10",
    "1\t600\tA\tA\t0.16\t0.26\t0.36\t10",
    "1\t700\tA\tC\t0.17\t0.27",
    "1\t800\tA\tC\tNA\t0.28\t1.4\t10",
    "1\t900\tA\tC\t0.19\tNA\t0.39\t10",
]


def test_gwas_ssf_metrics_projection_keeps_rows_the_association_stream_drops(tmp_path):
    """The reason the metrics seam exists, asserted rather than assumed.

    A row carrying a frequency and a standard error but no usable beta is
    evidence for ancestry assignment and none for the SD estimator; a file
    naming no effect column yields no associations at all, so a resolver built
    on that stream would lose ancestry evidence the source actually carries.
    """
    path = tmp_path / "no-beta-column.tsv"
    _write_metrics_fixture(
        path,
        ["1\t100\tA\tC\t0.20\t0.30"],
        header="\t".join(column for column in _SSF_HEADER if column != "beta"),
    )

    metrics = _metrics_rows(path)
    associations = list(GwasSsfReader(path).stream_associations())

    assert len(metrics) == 1, "the metrics stream must see the row"
    assert metrics[0][7] is None, "the row has no beta, and none is fabricated"
    assert metrics[0][6] == pytest.approx(0.30)
    assert associations == [], "a file naming no effect column yields no associations"


def test_metrics_projection_fails_loudly_when_identity_column_is_missing(tmp_path):
    path = tmp_path / "missing-allele-column.tsv"
    _write_metrics_fixture(
        path,
        ["1\t100\tA\tC\t0.10\t0.20\t0.30"],
        header="\t".join(column for column in _SSF_HEADER if column != "other_allele"),
    )

    with pytest.raises(ValueError, match=r"missing required variant columns"):
        list(GwasSsfReader(path).stream_metrics())


# --- Effect source: beta or odds_ratio (issue #213) ---


# --- `BETA`, an enumerated spelling of `beta` (issue #214) ---


# --- z-score derivation: beta from a signed z, EAF and per-row N (issue #215) ---

_Z_HEADER = (
    "chromosome\tbase_pair_location\teffect_allele\tother_allele\t"
    "z\teffect_allele_frequency\tn"
)


def test_gwas_ssf_reader_z_derivation_uses_the_rows_own_n(tmp_path):
    """A larger per-row N must give a smaller SE; no study-level scalar is used."""
    path = tmp_path / "z-n.tsv"
    _write_metrics_fixture(
        path,
        [
            "1\t100\tA\tG\t-2.0\t0.25\t1000",
            "1\t200\tA\tC\t-2.0\t0.25\t4000",
        ],
        header=_Z_HEADER,
    )

    metrics = _metrics_rows(path)

    assert len(metrics) == 2
    small_n_se = metrics[0][8]
    large_n_se = metrics[1][8]
    assert small_n_se == pytest.approx(1.0 / math.sqrt(2 * 0.25 * 0.75 * (1000 + 4)))
    assert large_n_se == pytest.approx(1.0 / math.sqrt(2 * 0.25 * 0.75 * (4000 + 4)))
    assert small_n_se > large_n_se, "the row with N=4000 must be more precise"
    # The full-row parser must use the row's own N too, not only the projection.
    assert metrics == _reference_metrics_rows(path)


def test_gwas_ssf_reader_rejects_an_unsigned_z_score_column(tmp_path):
    """A z column with no negative value is not a signed z; refuse it outright."""
    path = tmp_path / "z-unsigned.tsv"
    _write_metrics_fixture(
        path,
        ["1\t100\tA\tG\t0.5\t0.25\t1000", "1\t200\tA\tC\t2.0\t0.25\t1000"],
        header=_Z_HEADER,
    )

    reader = GwasSsfReader(path, StoredEffectScale.SD)

    with pytest.raises(UnsignedZScoreError):
        list(reader.stream_associations())
    with pytest.raises(UnsignedZScoreError):
        list(reader.stream_metrics())
    with pytest.raises(UnsignedZScoreError):
        list(reader.stream_metric_chunks())


def test_gwas_ssf_reader_reads_a_z_score_sign_as_python_does(tmp_path):
    """A z the source spells negative is negative, whatever pandas' default float parser says.

    The default parser of pandas 2.2 to 3.0 reads `-0.0000000000000000001` as `-0.0`, which is
    not negative, so the guard refused this signed column; 3.1's reads `-1e-19`. The guard
    parses as the projections do (`float_precision="round_trip"`), which is Python's `float`.
    """
    path = tmp_path / "z-tiny-negative.tsv"
    _write_metrics_fixture(
        path,
        ["1\t100\tA\tG\t-0.0000000000000000001\t0.25\t1000", "1\t200\tA\tC\t1.0\t0.25\t1000"],
        header=_Z_HEADER,
    )
    assert float("-0.0000000000000000001") < 0.0, "the column's only negative value"
    reader = GwasSsfReader(path, StoredEffectScale.SD)

    assert len(list(reader.stream_associations())) == 2
    assert sum(len(batch.position) for batch in reader.stream_association_batches()) == 2
    assert sum(len(chunk.alid) for chunk in reader.stream_metric_chunks()) == 2
    metrics = _metrics_fields(reader.stream_metrics())
    assert len(metrics) == 2
    assert metrics == _reference_metrics_rows(path)


