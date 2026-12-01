"""An insertion and a deletion at one position are two variants (issue #381).

FinnGen r13 BMI_IRN reports `1:827587 G>GGGGCC` and `GGGGCC>G`, two alleles of a
repeat. A sorted ALID spelt both `1:827587:G:GGGGCC`, so Association Admission
kept the insertion and dropped the deletion (#357). An indel's ALID now spells
its reference allele first (ADR 0079): the
pair is `1:827587:G:GGGGCC` and `1:827587:GGGGCC:G`, and a build that reads a
source declaring its reference stores both rows: a GWAS-VCF or FinnGen source,
or a GWAS-SSF row whose harmoniser code is 10 or 11 in the layout that holds
harmonised alleles in its main columns. A source that declares no reference
cannot place either, so both are dropped and logged, under a reason that says
why: `indel_reference_undeclared`, or the GWAS-SSF layout's own.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from admission_helpers import record_analyses

from opengwasdb.layouts.dense.build_vcf import build_dense_from_vcf_manifest
from opengwasdb.query import query_store
from opengwasdb.readers.column_map import load_column_map

#: Each reader of a format, and the Column Map that reads it as that reader does.
FINNGEN = [
    pytest.param("opengwasdb.finngen-r13", None, id="finngen-reader"),
    pytest.param("opengwasdb.column-map", "finngen-r13", id="finngen-map"),
]

#: ``(chrom, pos, ref, alt, beta, se, af_alt)`` as BMI_IRN reports them; the
#: effect is the `alt` allele's.
INSERTION = ("1", "827587", "G", "GGGGCC", "-0.00115727", "0.0135908", "0.00828552")
DELETION = ("1", "827587", "GGGGCC", "G", "0.0226233", "0.05058", "0.000487289")
#: An SNV elsewhere, so the Store holds a variant whatever the pair resolves to.
CONTROL = ("1", "900000", "A", "G", "0.2", "0.1", "0.3")
INSERTION_ALID = "1:827587:G:GGGGCC"
DELETION_ALID = "1:827587:GGGGCC:G"
CONTROL_ALID = "1:900000:A:G"
#: Each indel's z on its ALID's alleles. Both are signed for their reference
#: allele, A1, and FinnGen's beta is for the alt, so both are negated.
INSERTION_Z = 0.00115727 / 0.0135908
DELETION_Z = -0.0226233 / 0.05058
CONTROL_Z = -2.0
#: Within the z code's resolution.
Z_RESOLUTION = 1e-3


def _rows(deletion_first: bool) -> list[tuple[str, ...]]:
    pair = [DELETION, INSERTION] if deletion_first else [INSERTION, DELETION]
    return [*pair, CONTROL]


def _finngen(path: Path, rows: list[tuple[str, ...]]) -> Path:
    lines = ["#chrom\tpos\tref\talt\trsids\tnearest_genes\tpval\tmlogp\tbeta\tsebeta\taf_alt"]
    lines += [f"{c}\t{p}\t{r}\t{a}\t\t\t0.5\t0.3\t{b}\t{s}\t{f}" for c, p, r, a, b, s, f in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _gwas_vcf(path: Path, rows: list[tuple[str, ...]]) -> Path:
    import test_dense_vcf_build as dense_fixture

    path.write_text(
        dense_fixture._vcf_header("Continuous")
        + "".join(
            f"{c}\t{p}\t.\t{r}\t{a}\t.\tPASS\t.\tES:SE:AF\t{b}:{s}:{f}\n"
            for c, p, r, a, b, s, f in rows
        ),
        encoding="utf-8",
    )
    return path


def _gwas_ssf(path: Path, rows: list[tuple[str, ...]], hm_code: str = "11") -> Path:
    lines = [
        "chromosome\tbase_pair_location\teffect_allele\tother_allele\tbeta"
        "\tstandard_error\teffect_allele_frequency\tp_value\thm_code"
    ]
    lines += [f"{c}\t{p}\t{a}\t{r}\t{b}\t{s}\t{f}\t0.5\t{hm_code}" for c, p, r, a, b, s, f in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _manifest(tmp_path: Path, source: Path, capability: str) -> Path:
    manifest = tmp_path / "manifest.tsv"
    manifest.write_text(
        "trait_id\tfile_path\ttrait_name\tn\tstored_effect_scale"
        "\toriginal_sd_method\toriginal_sd\tsource_reader_capability\tsource_assembly\n"
        f"bmi_irn\t{source}\tBMI_IRN\t500000\tsd\tdeclared_standardised\t\t{capability}"
        "\tGRCh38\n",
        encoding="utf-8",
    )
    return manifest


def _z_by_alid(store: Path) -> dict[str, float]:
    query = query_store(store)
    try:
        result = query.analysis("bmi_irn")
        variants = query.variants_table()
    finally:
        query.close()
    return {
        variants[int(index)]["alid"]: float(z)
        for index, z in zip(result["variant_index"], result["z"], strict=True)
    }


def _dense(
    tmp_path: Path, source: Path, capability: str, column_map: str | None = None
) -> tuple[dict[str, float], dict]:
    """A Dense Store of one Analysis from ``source``: its z by ALID, and its record."""
    store = tmp_path / "store.opengwasdb"
    build_dense_from_vcf_manifest(
        _manifest(tmp_path, source, capability), store, store_id="s", release_id="r",
        column_map=None if column_map is None else load_column_map(column_map),
    )
    (analysis,) = record_analyses(store)
    return _z_by_alid(store), analysis


def _assert_two_variants(z_by_alid: dict[str, float], analysis: dict) -> None:
    assert z_by_alid == pytest.approx(
        {INSERTION_ALID: INSERTION_Z, DELETION_ALID: DELETION_Z, CONTROL_ALID: CONTROL_Z},
        abs=Z_RESOLUTION,
    )
    assert analysis["dropped"] == {}
    assert (analysis["examined"], analysis["admitted"]) == (3, 3)


@pytest.mark.parametrize(("capability", "column_map"), FINNGEN[:1])
@pytest.mark.parametrize("deletion_first", [True], ids=["deletion-first"])
def test_a_dense_build_stores_finngen_s_insertion_and_deletion_as_two_variants(
    tmp_path: Path, deletion_first: bool, capability: str, column_map: str | None
):
    source = _finngen(tmp_path / "bmi_irn.tsv", _rows(deletion_first))

    z_by_alid, analysis = _dense(tmp_path, source, capability, column_map)

    _assert_two_variants(z_by_alid, analysis)


def _ssf_rows(rows: list[tuple[str, ...]], hm_code: str | None = None) -> list[dict]:
    """Filtered GWAS-SSF rows, with a harmoniser code when one is given."""
    code = {} if hm_code is None else {"hm_code": hm_code}
    return [
        {"chromosome": c, "base_pair_location": int(p), "effect_allele": a,
         "other_allele": r, "beta": float(b), "standard_error": float(s),
         "effect_allele_frequency": float(f), **code}
        for c, p, r, a, b, s, f in rows
    ]


