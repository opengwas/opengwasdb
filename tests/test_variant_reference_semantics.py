"""Variant References declare their indel semantics before routing (#381)."""

import gzip
from pathlib import Path

import pytest

from opengwasdb.variants.reference import read_variant_reference

MARKER = "#opengwasdb-variant-reference\t1\n"


def _reference(tmp_path: Path, shape: str, marked: bool, alids: list[str]) -> Path:
    text = MARKER if marked else ""
    if shape == "artifact":
        text += "#alid\tchromosome\tposition\ta1\ta2\trouted_source_keys\treoriented_keys\n"
        text += "".join(f"{alid}\t" + "\t".join(alid.split(":")) + "\t\t\n" for alid in alids)
    elif shape == "table":
        text += "#rsid\talid\n" + "".join(f"rs1\t{alid}\n" for alid in alids)
    else:
        text += "\n".join(alids) + "\n"
    path = tmp_path / "reference.tsv.gz"
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.write(text)
    return path


def test_an_unmarked_indel_is_refused_before_it_can_define_a_routing(tmp_path: Path) -> None:
    """An unmarked list cannot say whether it spelt a deletion sorted, as the
    insertion's ALID, or reference first (#381, #382), so it is refused."""
    shape, indel = "plain", "1:827587:GGGGCC:G"
    reference = _reference(tmp_path, shape, False, ["1:100:A:G", indel])

    with pytest.raises(ValueError, match=rf"{indel}.*regenerated.*reference-first"):
        read_variant_reference(reference)


def test_an_unsupported_declaration_is_refused(tmp_path: Path) -> None:
    declaration = "0"
    path = tmp_path / "unsupported.txt"
    path.write_text(f"#opengwasdb-variant-reference\t{declaration}\n1:100:A:G\n")

    with pytest.raises(ValueError, match="unsupported semantics marker"):
        read_variant_reference(path)


def test_a_late_declaration_cannot_authorize_earlier_rows(tmp_path: Path) -> None:
    path = tmp_path / "late.txt"
    path.write_text("1:100:A:G\n" + MARKER + "1:827587:G:GGGGCC\n")

    with pytest.raises(ValueError, match="misplaced semantics marker"):
        read_variant_reference(path)


def test_a_detached_table_does_not_inherit_a_nearby_format_stamp(tmp_path: Path) -> None:
    reference = _reference(tmp_path, "table", False, ["1:827587:G:GGGGCC"])
    (tmp_path / "manifest.json").write_text('{"format_version": "0.2.2"}')

    with pytest.raises(ValueError, match="1:827587:G:GGGGCC.*regenerated"):
        read_variant_reference(reference)


