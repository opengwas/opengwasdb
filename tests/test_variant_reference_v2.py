"""Variant Reference version 2 (spec §4.0, #517): every key a CPRA, normal by shape.

A 0.4.0 build reads version 2 alone; a 0.3 build refuses it. A version-2 key keeps its
REF:ALT order (version 1 sorts an SNV's alleles), and one `trim_alleles` would change is
refused, naming its row.
"""

from __future__ import annotations

import gzip
import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from opengwasdb.cli.main import app
from opengwasdb.layouts.dense.build_vcf import build_dense_from_vcf_manifest
from opengwasdb.variants.reference import (
    CPRA_MARKER,
    REFERENCE_FIRST_MARKER,
    UnsupportedReferenceVersion,
    convert_variant_reference,
    iter_reference_alids,
    read_variant_reference,
    write_variant_reference,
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


# Conversion of a version-1 reference (stores#577): the window's bases are tests/cpra_genome.py's.
COMMIT = "abc1234"


def convert(source: Path, out: Path, genome: Path):
    return convert_variant_reference(source, out, byte_genome=genome, engine_commit=COMMIT)


_V1_KEYS = (
    "1:100002:A:G\n"  # SNV, REF (A) first and already sorted: kept as it is
    "1:100003:C:T\n"  # sorted SNV: the genome's base at 100003 is T, so REF is second
    "1:100004:CA:C\n"  # a deletion already left-aligned
    "1:100007:AA:A\n"  # the same deletion, spelt within the homopolymer: merges onto it
    "1:100009:A:T\n"  # neither allele is the genome's G at 100009
    "1:100003:G:GA\n"  # an insertion declaring REF G where the genome has T
    "1:100002:A:G\n"  # a repeated row
    "2:100002:A:G\n"  # a contig the genome does not hold
    "1:100007:AA:A\n"  # a repeat of a spelling that already merged
)


def _convert(tmp_path: Path):
    genome = write_genome(tmp_path / "grch38.bytes")
    source = _write(tmp_path / "v1.txt", REFERENCE_FIRST_MARKER + _V1_KEYS)
    out = tmp_path / "out" / "v2.cpra.txt.gz"
    return source, out, genome, convert(source, out, genome)


def test_a_version_1_reference_converts_to_a_version_2_list_that_reads_back(
    tmp_path: Path,
) -> None:
    source, out, _genome, report = _convert(tmp_path)
    reference = read_variant_reference(out, cpras=True)
    assert reference.version == 2
    assert reference.alids == ["1:100002:A:G", "1:100003:T:C", "1:100004:CA:C"]
    assert (report.read, report.kept, report.respelt, report.merged) == (9, 3, 3, 3)
    assert report.refused == {"allele_not_reference": 1, "contig_not_held": 1, "ref_mismatch": 1}
    assert report.per_chromosome == {"1": 3}
    assert source.read_text().startswith(REFERENCE_FIRST_MARKER)  # the input is untouched
    assert report.dispositions.read_text().startswith("disposition\tkey\t")
    assert "peak_rss_kib" in json.loads(report.provenance.read_text())
    header = out.read_bytes()[:10]
    assert header[3] == 0 and header[4:8] == b"\0\0\0\0"  # no filename flag, mtime 0
    # The same keys give the same bytes under another name and directory: the gzip header
    # carries neither the file's name nor a time.
    again = convert(source, tmp_path / "other" / "x.gz", _genome)
    assert again.output.read_bytes() == out.read_bytes()
    first, second = tmp_path / "a.gz", tmp_path / "b" / "c.gz"
    for target in (first, second):
        write_variant_reference(target, reference.alids, {}, reoriented=(), cpras=True,
                                plain_list=True)
    assert first.read_bytes() == second.read_bytes()


def test_a_merge_and_each_refusal_is_listed_never_lost(tmp_path: Path) -> None:
    _source, out, _genome, _report = _convert(tmp_path)
    rows = (out.parent / (out.name + ".dispositions.tsv")).read_text().splitlines()
    assert rows[0] == "disposition\tkey\tcpra\treason\tother_key"
    assert sorted(rows[1:]) == [
        "merged\t1:100002:A:G\t1:100002:A:G\tduplicate_key\t1:100002:A:G",
        "merged\t1:100007:AA:A\t1:100004:CA:C\tduplicate_key\t1:100004:CA:C",
        "merged\t1:100007:AA:A\t1:100004:CA:C\tmultiple_keys_one_cpra\t1:100004:CA:C",
        "refused\t1:100003:G:GA\t\tref_mismatch\t",
        "refused\t1:100009:A:T\t\tallele_not_reference\t",
        "refused\t2:100002:A:G\t\tcontig_not_held\t",
    ]


def test_the_conversion_records_its_inputs_and_counts(tmp_path: Path) -> None:
    source, out, genome, _report = _convert(tmp_path)
    provenance = json.loads((out.parent / (out.name + ".json")).read_text())
    sidecar = json.loads(Path(str(genome) + ".json").read_text())
    assert provenance["input"]["path"] == str(source)
    assert provenance["input"]["bytes"] == source.stat().st_size
    assert len(provenance["input"]["sha256"]) == 64
    assert provenance["byte_genome"]["sequence_digest"] == sidecar["sequence_digest"]
    assert provenance["counts"] == {
        "read": 9, "kept": 3, "respelt": 3, "merged": 3, "refused": 3,
        "refused_by_reason": {"allele_not_reference": 1, "contig_not_held": 1, "ref_mismatch": 1},
        "per_chromosome": {"1": 3},
    }
    assert {"opengwasdb", "ogquery"} <= set(provenance["versions"])
    assert provenance["engine_commit"] == COMMIT
    with gzip.open(out, "rb") as listing:
        assert provenance["output"]["content_sha256"] == hashlib.sha256(listing.read()).hexdigest()


def test_only_a_version_1_reference_converts(tmp_path: Path) -> None:
    genome = write_genome(tmp_path / "grch38.bytes")
    version_2 = _write(tmp_path / "v2.txt", CPRA_MARKER + "1:100003:T:C\n")
    with pytest.raises(UnsupportedReferenceVersion):
        convert(version_2, tmp_path / "out.txt.gz", genome)
    assert not (tmp_path / "out.txt.gz").exists()


def test_the_convert_command_writes_the_list_and_its_sidecars(tmp_path: Path) -> None:
    genome = write_genome(tmp_path / "grch38.bytes")
    source = _write(tmp_path / "v1.txt", REFERENCE_FIRST_MARKER + _V1_KEYS)
    out = tmp_path / "v2.cpra.txt.gz"
    result = CliRunner().invoke(
        app, ["convert-variant-reference", str(source), str(out), "--byte-genome", str(genome)]
    )
    assert result.exit_code == 0, result.output
    assert read_variant_reference(out, cpras=True).alids[1] == "1:100003:T:C"
    summary = json.loads(result.output)
    assert Path(summary["dispositions"]).read_text().startswith("disposition\tkey\tcpra\t")
    from opengwasdb.build.resolve_manifest import _get_git_hash

    record = json.loads(Path(summary["provenance"]).read_text())
    assert {"counts", "versions"} <= set(record)
    assert record["engine_commit"] == _get_git_hash() != ""
    again = CliRunner().invoke(
        app, ["convert-variant-reference", str(source), str(out), "--byte-genome", str(genome)]
    )
    assert again.exit_code == 1 and "exists" in again.output


def test_an_input_whose_rows_are_all_refused_fails_but_keeps_its_ledger(tmp_path: Path) -> None:
    genome = write_genome(tmp_path / "grch38.bytes")
    source = _write(tmp_path / "v1.txt", REFERENCE_FIRST_MARKER + "1:100009:A:T\n2:100002:A:G\n")
    out = tmp_path / "out.cpra.txt.gz"
    with pytest.raises(ValueError, match="every row"):
        convert(source, out, genome)
    assert not out.exists() and not Path(str(out) + ".json").exists()
    ledger = Path(str(out) + ".dispositions.tsv").read_text().splitlines()
    assert sorted(ledger[1:]) == [
        "refused\t1:100009:A:T\t\tallele_not_reference\t",
        "refused\t2:100002:A:G\t\tcontig_not_held\t",
    ]


def test_a_failing_sidecar_publishes_nothing_and_an_existing_sidecar_blocks_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    genome = write_genome(tmp_path / "grch38.bytes")
    source = _write(tmp_path / "v1.txt", REFERENCE_FIRST_MARKER + _V1_KEYS)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    out = out_dir / "v2.cpra.txt.gz"
    from opengwasdb.variants import reference

    def broken(*_args: object, **_kwargs: object) -> dict[str, object]:
        raise OSError("disk full")

    monkeypatch.setattr(reference, "_conversion_record", broken)
    with pytest.raises(OSError, match="disk full"):
        convert(source, out, genome)
    assert list(out_dir.iterdir()) == []  # no list, no sidecar, no temporary
    monkeypatch.undo()
    calls = iter(range(10))
    real: Callable[..., tuple[int, str]] = reference.tempfile.mkstemp

    def second_fails(*args: Any, **kwargs: Any) -> tuple[int, str]:
        if next(calls) == 1:
            raise OSError("no inodes")
        return real(*args, **kwargs)

    monkeypatch.setattr(reference.tempfile, "mkstemp", second_fails)
    with pytest.raises(OSError, match="no inodes"):
        convert(source, out, genome)
    assert list(out_dir.iterdir()) == []  # the first staged file did not leak
    monkeypatch.undo()
    Path(str(out) + ".json").write_text("keep me")
    with pytest.raises(FileExistsError):
        convert(source, out, genome)
    assert Path(str(out) + ".json").read_text() == "keep me"
    assert sorted(p.name for p in out_dir.iterdir()) == ["v2.cpra.txt.gz.json"]
