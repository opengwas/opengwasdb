"""Variant Reference version 2 (spec §4.0, #517): every key a CPRA, normal by shape.

A 0.4.0 build reads version 2 alone; a 0.3 build refuses it. A version-2 key keeps its
REF:ALT order (version 1 sorts an SNV's alleles), and one `trim_alleles` would change is
refused, naming its row.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from opengwasdb.layouts.dense.build_vcf import build_dense_from_vcf_manifest
from opengwasdb.variants.reference import (
    CPRA_MARKER,
    REFERENCE_FIRST_MARKER,
    UnsupportedReferenceVersion,
    iter_reference_alids,
    read_variant_reference,
)
from tests.cpra_genome import write_genome

_HEADER = "#cpra\tchromosome\tposition\tref\talt\trouted_source_keys\treoriented_keys\n"


def _write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def test_a_version_2_artifact_keeps_each_cpra_as_written(tmp_path: Path) -> None:
    """An SNV whose ALT sorts first stays REF:ALT (version 1 would sort it to 1:100003:C:T),
    and an indel needs no other marker. The lifted key's statistics are for REF."""
    path = _write(
        tmp_path / "v2.variant-ref.tsv",
        CPRA_MARKER + _HEADER
        + "1:100003:T:C\t1\t100003\tT\tC\t\t\n"
        + "1:100004:CA:C\t1\t100004\tCA\tC\t1:100007:AA:A;1:100004:CA:C\t1:100007:AA:A\n",
    )
    reference = read_variant_reference(path, cpras=True)
    assert reference.version == 2
    assert reference.alids == ["1:100003:T:C", "1:100004:CA:C"]
    assert reference.source_lookup[("1", 100_007, "AA", "A")] == "1:100004:CA:C"
    assert reference.reoriented == frozenset({("1", 100_007, "AA", "A")})
    assert list(iter_reference_alids(path, cpras=True)) == reference.alids


def test_a_version_2_list_holds_one_cpra_a_line(tmp_path: Path) -> None:
    path = _write(tmp_path / "v2.txt", CPRA_MARKER + "1:100003:T:C\n1:100004:CA:C\n")
    assert read_variant_reference(path, cpras=True).alids == ["1:100003:T:C", "1:100004:CA:C"]


@pytest.mark.parametrize(
    ("key", "line"),
    [("1:100013:CA:TA", 3), ("1:100004:CAA:CA", 3)],
    ids=["shared trailing base", "indel sharing two leading bases"],
)
def test_a_version_2_key_that_is_not_normal_by_shape_is_refused_naming_its_row(
    tmp_path: Path, key: str, line: int
) -> None:
    path = _write(tmp_path / "v2.txt", CPRA_MARKER + "1:100003:T:C\n" + key + "\n")
    with pytest.raises(ValueError, match=rf"v2\.txt:{line}: '{key}' is not a CPRA normal"):
        read_variant_reference(path, cpras=True)
    with pytest.raises(ValueError, match="normal by shape"):
        list(iter_reference_alids(path, cpras=True))


def test_a_version_2_header_names_no_rsid(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "v2.tsv",
        CPRA_MARKER + _HEADER.replace("reoriented_keys", "reoriented_keys\trsid")
        + "1:100003:T:C\t1\t100003\tT\tC\t\t\trs1\n",
    )
    with pytest.raises(ValueError, match="no 'alid', 'a1', 'a2' or 'rsid' column"):
        read_variant_reference(path, cpras=True)


@pytest.mark.parametrize(
    "text",
    [REFERENCE_FIRST_MARKER + "1:100003:C:T\n", "1:100003:C:T\n", "#alid\n1:100003:C:T\n"],
    ids=["version 1", "undeclared list", "undeclared table"],
)
def test_a_0_4_0_build_refuses_any_reference_but_version_2(tmp_path: Path, text: str) -> None:
    path = _write(tmp_path / "ref.txt", text)
    with pytest.raises(UnsupportedReferenceVersion, match="a 0.4.0 build reads a version-2"):
        read_variant_reference(path, cpras=True)
    with pytest.raises(UnsupportedReferenceVersion):
        list(iter_reference_alids(path, cpras=True))
    # A 0.3 build reads it as before.
    assert read_variant_reference(path).alids == ["1:100003:C:T"]


def test_a_0_3_build_refuses_version_2(tmp_path: Path) -> None:
    path = _write(tmp_path / "v2.txt", CPRA_MARKER + "1:100003:T:C\n")
    with pytest.raises(UnsupportedReferenceVersion, match="a 0.3 build reads version 1"):
        read_variant_reference(path)
    with pytest.raises(UnsupportedReferenceVersion):
        list(iter_reference_alids(path))


def test_a_0_4_0_build_refuses_a_version_1_reference_before_reading_a_source(
    tmp_path: Path,
) -> None:
    genome = write_genome(tmp_path / "grch38.bytes")
    reference = _write(tmp_path / "v1.txt", REFERENCE_FIRST_MARKER + "1:100003:C:T\n")
    manifest = _write(
        tmp_path / "manifest.tsv",
        "trait_id\tfile_path\ttrait_name\tn\tstored_effect_scale\toriginal_sd_method"
        "\tsource_assembly\n"
        f"a\t{tmp_path / 'no-such.vcf'}\tA\t10000\tsd\tdeclared_standardised\thg38\n",
    )
    # The source does not exist: refusing the reference first is what the test sees.
    with pytest.raises(UnsupportedReferenceVersion, match="is version 1"):
        build_dense_from_vcf_manifest(
            manifest, tmp_path / "s.opengwasdb", store_id="s", release_id="r",
            byte_genome=genome, variant_reference=reference,
            dbsnp=tmp_path / "unused-dbsnp",
        )
