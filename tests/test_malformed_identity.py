"""A malformed identity is dropped and logged, the same on every reader (#365).

A row whose chromosome is missing, or whose allele lies outside A, C, G and T,
names no variant an ALID can spell. Before #365 the GWAS-VCF build streams
validated no allele and `normalise_chromosome` kept `NA` and `.` as contigs, so
such a row became an ALID such as `NA:2000:A:G`; the tabular readers dropped
the allele rows unseen, and `build-dense` refused the source. Now every reader
leaves the row out of both of its streams and names it, and Association
Admission counts and logs it under `chromosome_missing` or `allele_invalid`.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import besd_fixtures
import pytest

from opengwasdb.admission import admission_record_for
from opengwasdb.layouts.ragged.build_besd import build_ragged_from_besd
from opengwasdb.readers.gwas_ssf import GwasSsfReader
from opengwasdb.readers.interface import SourceReader
from opengwasdb.store_reader.identity import (
    InvalidAllele,
    MissingChromosome,
    normalise_allele,
    normalise_chromosome,
)
from opengwasdb.variants.legacy_table import iter_variant_records

#: ``(chromosome, position, ref, alt)``: one well-formed row, then one of each
#: malformation.
ROWS = [
    ("1", 1000, "A", "G"),
    ("NA", 2000, "A", "G"),
    ("1", 3000, "N", "G"),
    ("1", 4000, "A", "*"),
]
#: Each malformed row's source key and reason, in source order.
DROPPED = [
    ["NA:2000:A:G", "chromosome_missing"],
    ["1:3000:N:G", "allele_invalid"],
    ["1:4000:A:*", "allele_invalid"],
]


def test_a_missing_value_token_is_no_chromosome():
    for spelling in ("NA", ".", "", "NaN", "chrNA"):
        with pytest.raises(MissingChromosome):
            normalise_chromosome(spelling)


def test_an_alt_or_random_contig_is_a_chromosome():
    """The hg19 lift's alt and random contigs are #376's, not this rule's."""
    assert normalise_chromosome("11_KI270927v1_alt") == "11_KI270927v1_alt"
    assert normalise_chromosome("chr1_KI270706v1_random") == "1_KI270706v1_random"


def test_an_allele_outside_the_alphabet_is_invalid():
    for allele in ("N", "*", "<DEL>", "-", ""):
        with pytest.raises(InvalidAllele):
            normalise_allele(allele)


def _ssf(tmp_path: Path) -> SourceReader:
    path = tmp_path / "trait_a.tsv.gz"
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        fh.write("chromosome\tbase_pair_location\teffect_allele\tother_allele\tbeta\tstandard_error\n")
        fh.writelines(f"{c}\t{p}\t{alt}\t{ref}\t1.0\t0.5\n" for c, p, ref, alt in ROWS)
    return GwasSsfReader(path)


def _record(store: Path) -> tuple[dict, list[list[str]]]:
    """A one-Analysis Store's record entry, and its logged drops."""
    record = admission_record_for(store)
    (analysis,) = json.loads((record / "admission.json").read_text(encoding="utf-8"))["analyses"]
    with gzip.open(record / "dropped" / "0.tsv.gz", "rt", encoding="utf-8") as fh:
        logged = [line.rstrip("\n").split("\t") for line in fh][1:]
    return analysis, logged


def _alids(store: Path) -> list[str]:
    return [record.alid for record in iter_variant_records(store / "variants.tsv.gz")]


def test_a_dense_build_drops_a_malformed_row_rather_than_refusing_its_source(tmp_path: Path):
    """`build-dense` used to refuse the whole source over one such row."""
    from dense_sources import build_dense_fixture

    source = tmp_path / "records.tsv"
    source.write_text(
        "analysis_id\tchromosome\tposition\teffect_allele\tother_allele\tz\tse\n"
        + "".join(f"A\t{c}\t{p}\t{alt}\t{ref}\t2.0\t0.1\n" for c, p, ref, alt in ROWS),
        encoding="utf-8",
    )
    store = tmp_path / "dense.opengwasdb"
    build_dense_fixture(
        [source], store, store_id="s", release_id="r", reference_assembly="GRCh38"
    )

    analysis, logged = _record(store)
    assert (analysis["examined"], analysis["admitted"]) == (4, 1)
    assert logged == DROPPED
    assert _alids(store) == ["1:1000:A:G"]


def test_a_besd_build_logs_each_probe_s_row_at_a_malformed_esi_row(tmp_path: Path):
    """An ESI row is every probe's, so each probe's row there is its own drop,
    named by ESI index; the row is not lifted or placed, and so not `off_axis`."""
    fixture = tmp_path / "fixture"
    fixture.mkdir()
    snps: list[besd_fixtures.EsiRow] = [
        {"chr": c, "snp_id": f"rs{i}", "bp": p, "a1": alt, "a2": ref}
        for i, (c, p, ref, alt) in enumerate(ROWS)
    ]
    besd_fixtures.write_esi(fixture / "test.esi", snps)
    besd_fixtures.write_epi(fixture / "test.epi", [{"chr": "1", "probe_id": "ENSG0", "bp": 1000}])
    besd_fixtures.write_besd_sparse_3f(
        fixture / "test.besd", 1, [[(i, 0.1, 0.02) for i in range(len(ROWS))]]
    )
    store = tmp_path / "besd.opengwasdb"
    build_ragged_from_besd(
        fixture / "test", store, store_id="s", release_id="r",
        association_coverage="cis_and_signals",
    )

    analysis, logged = _record(store)
    assert (analysis["examined"], analysis["admitted"]) == (4, 1)
    assert logged == [["esi:1", "chromosome_missing"], ["esi:2", "allele_invalid"],
                      ["esi:3", "allele_invalid"]]
    assert _alids(store) == ["1:1000:A:G"]


def _truncated_ssf(tmp_path: Path) -> SourceReader:
    path = tmp_path / "trait_a.tsv"
    path.write_text(
        "chromosome\tbase_pair_location\teffect_allele\tother_allele\tbeta\tstandard_error\n"
        "1\t1000\tG\tA\t1.0\t0.5\n"
        "1\t2000\tG\n"
        "1\t3000\n",
        encoding="utf-8",
    )
    return GwasSsfReader(path)


