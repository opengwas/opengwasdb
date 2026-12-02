"""An indel's ALID spells its reference allele first (issue #381, ADR 0079).

FinnGen R13 BMI_IRN reports two variants at `1:827587`: the insertion
`G>GGGGCC` and the deletion `GGGGCC>G`. A sorted ALID spelt both
`1:827587:G:GGGGCC`, so the deletion read as the insertion flipped. Written
reference first, they are two ALIDs. SNVs, and substitutions whose two alleles
are one length, stay sorted.
"""

from __future__ import annotations

import pytest

from opengwasdb.admission.rules import LOGGED, Reason
from opengwasdb.store_reader.alid_sidecar import AlidSidecar, write_alid_sidecar
from opengwasdb.store_reader.source_alid_sidecar import write_source_alid_sidecar
from opengwasdb.variants.legacy_table import iter_variant_records
from opengwasdb.variants.normalise import (
    UndeclaredReference,
    canonical_alid,
)


def test_admission_logs_an_undeclared_indel_under_its_own_reason() -> None:
    reason = Reason(UndeclaredReference.reason)
    assert reason in LOGGED
    order = list(Reason)
    assert order.index(Reason.ALLELE_INVALID) < order.index(reason) < order.index(
        Reason.SE_UNUSABLE
    )


# --- Every Source Reader, on BMI_IRN's pair ---------------------------------

#: ``(chrom, pos, ref, alt, beta)``, beta for `alt`, SE 0.5: the insertion and
#: the deletion at `1:827587`, an SNV whose `alt` sorts first, and a two-base
#: substitution.
PAIR_ROWS = [
    ("1", 827587, "G", "GGGGCC", -0.1),
    ("1", 827587, "GGGGCC", "G", 0.2),
    ("1", 1000, "G", "A", 0.3),
    ("1", 2000, "AC", "GT", 0.4),
]
#: Each row's ALID and stored z when its source declares `ref` the reference:
#: an indel is signed for its reference allele, so its `alt` beta is negated.
DECLARED = [
    ("1:827587:G:GGGGCC", 0.2),
    ("1:827587:GGGGCC:G", -0.4),
    ("1:1000:A:G", 0.6),
    ("1:2000:AC:GT", -0.8),
]
#: What a source that declares no reference yields.
UNDECLARED = DECLARED[2:]


def _faults(reason: str) -> list[list[str]]:
    """The pair's two indels, each named by its source key and ``reason``."""
    return [["1:827587:G:GGGGCC", reason], ["1:827587:GGGGCC:G", reason]]


UNDECLARED_FAULTS = _faults("indel_reference_undeclared")


def _finngen_text() -> str:
    lines = ["#chrom\tpos\tref\talt\trsids\tpval\tbeta\tsebeta\taf_alt"]
    lines += [f"{c}\t{p}\t{r}\t{a}\t\t0.5\t{b}\t0.5\t0.3" for c, p, r, a, b in PAIR_ROWS]
    return "\n".join(lines) + "\n"


def _ssf_text(code: str | None) -> str:
    """A GWAS-SSF file in the main-column layout, every row harmoniser ``code``,
    or with no harmoniser columns at all when ``code`` is None."""
    header = "chromosome\tbase_pair_location\teffect_allele\tother_allele\tbeta\tstandard_error"
    header += "\teffect_allele_frequency"
    tail = "" if code is None else f"\t{code}"
    lines = [header + ("" if code is None else "\thm_code")]
    lines += [f"{c}\t{p}\t{a}\t{r}\t{b}\t0.5\t0.3{tail}" for c, p, r, a, b in PAIR_ROWS]
    return "\n".join(lines) + "\n"


def _ssf_hm_columns_text(code: str = "10") -> str:
    """A GWAS-SSF file in the layout that keeps the study's alleles in the main
    columns and the harmonised ones in `hm_*` columns beside them."""
    lines = [
        "hm_chrom\thm_pos\thm_other_allele\thm_effect_allele\thm_beta\thm_code"
        "\tchromosome\tbase_pair_location\teffect_allele\tother_allele\tbeta"
        "\tstandard_error\teffect_allele_frequency"
    ]
    lines += [
        f"{c}\t{p}\t{r}\t{a}\t{b}\t{code}\t{c}\t{p}\t{a}\t{r}\t{b}\t0.5\t0.3"
        for c, p, r, a, b in PAIR_ROWS
    ]
    return "\n".join(lines) + "\n"


def _vcf_text() -> str:
    import test_dense_vcf_build as dense_fixture

    return dense_fixture._vcf_header("Continuous") + "".join(
        f"{c}\t{p}\t.\t{r}\t{a}\t.\tPASS\t.\tES:SE:AF\t{b}:0.5:0.3\n"
        for c, p, r, a, b in PAIR_ROWS
    )


def _association_tsv_text() -> str:
    lines = ["chromosome\tposition\teffect_allele\tother_allele\tbeta\tse\teaf"]
    lines += [f"{c}\t{p}\t{a}\t{r}\t{b}\t0.5\t0.3" for c, p, r, a, b in PAIR_ROWS]
    return "\n".join(lines) + "\n"


def _reader(tmp_path, kind: str):
    from opengwasdb.model.enums import StoredEffectScale
    from opengwasdb.readers.column_map import load_column_map
    from opengwasdb.readers.registry import resolve_reader

    texts = {
        "finngen": ("finngen.tsv", _finngen_text(), "opengwasdb.finngen-r13", None),
        "finngen-map": ("finngen.tsv", _finngen_text(), "opengwasdb.column-map", "finngen-r13"),
        "gwas-vcf": ("trait.vcf", _vcf_text(), "opengwasdb.gwas-vcf", None),
        "gwas-ssf-code-11": ("ssf.tsv", _ssf_text("11"), "opengwasdb.gwas-ssf", None),
        "gwas-ssf-code-10": ("ssf.tsv", _ssf_text("10"), "opengwasdb.gwas-ssf", None),
        "gwas-ssf-code-12": ("ssf.tsv", _ssf_text("12"), "opengwasdb.gwas-ssf", None),
        "gwas-ssf-code-missing": ("ssf.tsv", _ssf_text("NA"), "opengwasdb.gwas-ssf", None),
        "gwas-ssf-hm-columns": ("ssf.tsv", _ssf_hm_columns_text(), "opengwasdb.gwas-ssf", None),
        "gwas-ssf-unharmonised": ("ssf.tsv", _ssf_text(None), "opengwasdb.gwas-ssf", None),
        "gwas-ssf-map": ("ssf.tsv", _ssf_text("11"), "opengwasdb.column-map", "gwas-ssf"),
        "association-tsv": ("records.tsv", _association_tsv_text(),
                            "opengwasdb.association-tsv", None),
    }
    name, text, capability, column_map = texts[kind]
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return resolve_reader(
        capability, path, StoredEffectScale.SD,
        column_map=None if column_map is None else load_column_map(column_map),
    )


@pytest.mark.parametrize(
    ("kind", "expected", "faults", "kept_by_hm_code"),
    [
        ("finngen", DECLARED, [], 0),
        ("association-tsv", UNDECLARED, UNDECLARED_FAULTS, 0),
    ],
)
def test_every_reader_spells_an_indel_by_its_declared_reference_or_drops_it(
    tmp_path, kind: str, expected: list[tuple[str, float]], faults: list[list[str]],
    kept_by_hm_code: int,
) -> None:
    """Every projection of a reader agrees: the batches, the associations, the
    variants Pass 1 harvests, and the resolver's metric blocks."""
    from opengwasdb.readers.interface import StreamTally

    reader = _reader(tmp_path, kind)
    tally = StreamTally()
    batches = list(reader.stream_batches(tally))
    alids = [str(alid) for batch in batches for alid in batch.alid]
    zs = [float(z) for batch in batches for z in batch.z]

    assert alids == [alid for alid, _ in expected]
    assert zs == pytest.approx([z for _, z in expected])
    assert [list(row) for row in tally.faults.rows] == faults
    assert tally.indel_rows_kept_by_hm_code == kept_by_hm_code
    associations = list(reader.stream_associations(StreamTally()))
    assert [
        canonical_alid(a.chromosome, a.position, a.ref, a.alt) for a in associations
    ] == alids
    assert [a.z for a in associations] == pytest.approx(zs)
    assert [
        canonical_alid(v.chromosome, v.position, v.ref, v.alt) for v in reader.stream_variants()
    ] == alids
    chunks = list(reader.stream_metric_chunks())
    assert [str(alid) for chunk in chunks for alid in chunk.alid] == alids


# --- Reference Completion: a panel indel names no ALID ------------------------


DELETION_AT_950000 = "1:950000:GGGGCC:G"


# --- validate: an indel ALID against the table's own orientation --------------


def _observed_deletion_store(tmp_path, layout: str = "dense"):
    """A 0.2.2 Store whose variant table holds a deletion: Dense from FinnGen,
    Ragged from GWAS-SSF (harmoniser code 10), Hybrid from GWAS-VCF with the
    deletion in its Ragged Overflow, off the Dense Component's axis."""
    import test_indel_pairs as pair
    from admission_helpers import ragged_ssf_store

    from opengwasdb.layouts.dense.build_vcf import build_dense_from_vcf_manifest
    from opengwasdb.layouts.hybrid.build import build_hybrid_from_vcf_manifest

    rows = [
        ("1", "900000", "A", "G", "0.2", "0.1", "0.3"),
        ("1", "950000", "GGGGCC", "G", "0.3", "0.1", "0.2"),
    ]
    if layout == "ragged":
        store, _result = ragged_ssf_store(tmp_path, pair._ssf_rows(rows, hm_code="10"))
        return store
    store = tmp_path / "store.opengwasdb"
    if layout == "hybrid":
        panel = tmp_path / "panel.txt"
        panel.write_text("1:900000:A:G\n", encoding="utf-8")
        build_hybrid_from_vcf_manifest(
            pair._manifest(tmp_path, pair._gwas_vcf(tmp_path / "trait.vcf", rows),
                           "opengwasdb.gwas-vcf"),
            store, reference_panel=panel, store_id="s", release_id="r",
        )
        return store
    build_dense_from_vcf_manifest(
        pair._manifest(tmp_path, pair._finngen(tmp_path / "trait.tsv", rows),
                       "opengwasdb.finngen-r13"),
        store, store_id="s", release_id="r",
    )
    return store


def _rewrite_table(store, edit) -> None:
    """Rewrite `variants.tsv.gz` line by line, keeping its offsets and tabix true."""
    import gzip

    import numpy as np
    import pysam

    path = store / "variants.tsv.gz"
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        lines = fh.read().splitlines(keepends=True)
    offsets = []
    with pysam.BGZFile(str(path), "w") as handle:
        for line in lines:
            if not line.startswith("#"):
                offsets.append(handle.tell())
                line = edit(line)
            handle.write(line.encode("utf-8"))
    if (store / "variant_offsets.npy").exists():  # a 0.2 release's only (#469)
        np.save(store / "variant_offsets.npy", np.asarray(offsets, dtype=np.uint64))
    pysam.tabix_index(
        str(path), seq_col=0, start_col=1, end_col=1, meta_char="#", zerobased=False,
        force=True,
    )
    if AlidSidecar.open(store) is not None:
        # A 0.3.0 release written so: its ALID and `source_alid` sidecars name the rows
        # the table does (#467, #470).
        records = list(iter_variant_records(path))
        write_alid_sidecar(store, [r.alid for r in records])
        write_source_alid_sidecar(
            store, [r.source_alid for r in records], [r.alid for r in records]
        )


def _sorted_deletion(line: str, *, source_alid: str | None = None) -> str:
    """The deletion's row with its ALID spelt sorted, as before #381."""
    fields = line.rstrip("\n").split("\t")
    if fields[5] != "1:950000:GGGGCC:G":
        return line
    fields[5] = "1:950000:G:GGGGCC"
    if source_alid is not None:
        fields[3], fields[4], fields[7] = "G", "GGGGCC", source_alid
    return "\t".join(fields) + "\n"


def test_a_sorted_deletion_its_source_alid_spells_reference_first_fails(tmp_path) -> None:
    """A table that spells the deletion sorted throughout, effect and other
    alleles too, still records its source's reference first."""
    from opengwasdb.validation.validate import validate_store

    store = _observed_deletion_store(tmp_path)
    _rewrite_table(store, lambda line: _sorted_deletion(line, source_alid="1:949000:GGGGCC:G"))

    result = validate_store(store)

    assert result.failed() == {"variant_table.indel_order"}
    assert "source_alid 1:949000:GGGGCC:G" in result.errors[0]


