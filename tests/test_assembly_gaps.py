"""No Store holds a variant where GRCh38 has no sequence (#410).

GRCh38 has no sequence in its assembly gaps, the runs of `N` that start every
chromosome (chr1 1-10,000) and fill each centromere, and none past a contig's
end. A source row on GRCh38 placed there is dropped and counted at admission
(`in_assembly_gap`, `past_contig_end`), and `validate` fails a release that
holds one (`variant_table.assembly_gap`). A single `N` base is not a gap: it is
an IUPAC ambiguity code UCSC's FASTA writes as `N`, and real variants sit on it
(`17:83128871:G:T` rs9747886, held by OGS-00008, -09, -11 and -27).

Every expected boundary below is a literal from the N runs of UCSC's
`hg38.fa.gz` (sha256 `c1dd8706...27d4`), read once on 27 Nov 2026.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest
from liftover_fixtures import vcf_manifest, vcf_row
from residual_fixtures import write_gwas_vcf_with_eaf

import opengwasdb.variants.assembly_gaps as assembly_gaps
import opengwasdb.variants.routing.union as union
from opengwasdb.admission import admission_record_for
from opengwasdb.layouts.dense.build_vcf import build_dense_from_vcf_manifest
from opengwasdb.validation.validate import validate_store
from opengwasdb.variants.assembly_gaps import grch38
from opengwasdb.variants.axis import VariantAxis

pytestmark = pytest.mark.assembly_gaps

#: chr21's length in GRCh38.
CHR21_LENGTH = 46_709_983
GAP_RULE = "variant_table.assembly_gap"


# --- the gap table ------------------------------------------------------------


def test_the_derivation_reads_runs_of_two_or_more_n(tmp_path: Path) -> None:
    fasta = tmp_path / "tiny.fa.gz"
    body = ">chr1\nNNNNACGTnnAC\nGNTA\n>chr1_KI270706v1_random\nNNNN\n>chrM\nACNNA\n"
    fasta.write_bytes(gzip.compress(body.encode("ascii")))
    lengths, runs = assembly_gaps.derive(fasta)
    assert lengths == {"1": 16, "MT": 5}
    # 1-based, inclusive: chr1's NNNN, its nn, not its single N; chrM's NN.
    assert runs == [("1", 1, 4), ("1", 9, 10), ("MT", 3, 4)]


def test_outside_the_suite_the_package_reads_the_committed_table_with_its_gaps() -> None:
    """The suite's gap-free table is its own fixture's (tests/conftest.py): a process
    that never loads the suite reads the committed table, gaps and all."""
    import subprocess
    import sys

    probe = (
        "from opengwasdb.variants import assembly_gaps as g; t = g.grch38(); "
        "print(g.GRCH38_TABLE.name, g.GRCH38_TABLE.parent.name, "
        "sum(len(s) for s, _ in t.gaps.values()), len(t.lengths))"
    )
    ran = subprocess.run(
        [sys.executable, "-I", "-c", probe], capture_output=True, text=True, check=True,
        cwd=Path(assembly_gaps.__file__).parents[2],
    )
    assert ran.stdout.split() == ["grch38-assembly-gaps.tsv", "variants", "786", "25"]


def test_nothing_in_the_package_points_the_table_elsewhere() -> None:
    """`GRCH38_TABLE` and its recorded checksum are each assigned once, where they are
    defined; only the suite's fixture repoints them, so no code path can load the
    gap-free table."""
    import re

    write = re.compile(
        r"\bGRCH38_TABLE(_SHA256)?\s*(:[^=]*)?=(?!=)|setattr\(.*GRCH38_TABLE"
    )
    package = Path(assembly_gaps.__file__).parents[1]
    writes = [
        (str(path.relative_to(package)), line.split("=", 1)[0].strip())
        for path in sorted(package.rglob("*.py"))
        for line in path.read_text(encoding="utf-8").splitlines()
        if write.search(line)
    ]
    assert writes == [
        ("variants/assembly_gaps.py", "GRCH38_TABLE: Final"),
        ("variants/assembly_gaps.py", "GRCH38_TABLE_SHA256: Final"),
    ]


def test_the_committed_table_is_the_one_its_checksum_records() -> None:
    import hashlib

    digest = hashlib.sha256(assembly_gaps.GRCH38_TABLE.read_bytes()).hexdigest()
    assert digest == assembly_gaps.GRCH38_TABLE_SHA256


def test_a_table_that_lost_rows_is_refused_not_read_as_fewer_gaps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A table cut to its header is refused by its checksum."""
    lines = assembly_gaps.GRCH38_TABLE.read_text(encoding="utf-8").splitlines()
    damaged = tmp_path / "grch38-assembly-gaps.tsv"
    header = [line for line in lines if line.startswith(("#", "kind"))]
    damaged.write_text("\n".join(header) + "\n", encoding="utf-8")
    assert damaged.read_text() != assembly_gaps.GRCH38_TABLE.read_text()
    monkeypatch.setattr(assembly_gaps, "GRCH38_TABLE", damaged)
    with pytest.raises(ValueError, match="sha256"):
        grch38()


# --- admission ----------------------------------------------------------------


def _grch38_vcf_build(directory: Path, rows: list[str]) -> Path:
    vcf = write_gwas_vcf_with_eaf(directory / "a.vcf", rows)
    store = directory / "store.opengwasdb"
    build_dense_from_vcf_manifest(
        vcf_manifest(directory, {"a": vcf}, assembly="hg38"), store, store_id="s", release_id="r"
    )
    return store


GAP_ROWS = [
    vcf_row("1", 5, "G", "T"), vcf_row("1", 9_999, "G", "T"), vcf_row("1", 10_001, "G", "T"),
    vcf_row("21", CHR21_LENGTH + 1, "G", "T"),
]


def test_a_build_drops_and_counts_grch38_rows_outside_the_sequence(tmp_path: Path) -> None:
    store = _grch38_vcf_build(tmp_path, GAP_ROWS)
    assert {v.alid for v in VariantAxis(store).all()} == {"1:10001:G:T"}
    record = admission_record_for(store)
    (analysis,) = json.loads((record / "admission.json").read_text())["analyses"]
    assert analysis["dropped"] == {"in_assembly_gap": 2, "past_contig_end": 1}
    assert (analysis["examined"], analysis["admitted"]) == (4, 1)


# --- validate -----------------------------------------------------------------


def _release_holding(directory: Path, monkeypatch: pytest.MonkeyPatch, rows: list[str]) -> Path:
    """A 0.3.0 release a build that judged no position wrote: what OGS-00011 is."""
    monkeypatch.setattr(assembly_gaps, "sequence_of", lambda _assembly: None)
    monkeypatch.setattr(union, "off_sequence_sites", lambda _sites: set())
    return _grch38_vcf_build(directory, rows)


def _gap_findings(store: Path) -> list[str]:
    return [f.message for f in validate_store(store, rules=[GAP_RULE]).of(GAP_RULE)]


def test_validate_fails_a_release_holding_a_variant_in_a_gap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = _release_holding(
        tmp_path, monkeypatch, [vcf_row("1", 5, "G", "T"), vcf_row("1", 10_001, "G", "T")]
    )
    assert "1:5:G:T" in {v.alid for v in VariantAxis(store).all()}
    result = validate_store(store, rules=[GAP_RULE])
    assert GAP_RULE in result.failed()
    (message,) = _gap_findings(store)
    assert "1 variant(s)" in message and "1:5:G:T" in message


def _relabelled(directory: Path, monkeypatch: pytest.MonkeyPatch, assembly: str) -> Path:
    """A release holding `1:5:G:T` whose manifest names ``assembly``."""
    store = _release_holding(
        directory, monkeypatch, [vcf_row("1", 5, "G", "T"), vcf_row("1", 10_001, "G", "T")]
    )
    manifest = store / "manifest.json"
    written = json.loads(manifest.read_text(encoding="utf-8"))
    written["reference_assembly"] = assembly
    manifest.write_text(json.dumps(written), encoding="utf-8")
    return store


def test_validate_says_it_cannot_judge_a_release_whose_assembly_it_cannot_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Not a quiet pass: the rule is skipped, and says why."""
    assembly = ""
    result = validate_store(_relabelled(tmp_path, monkeypatch, assembly), rules=[GAP_RULE])
    assert GAP_RULE not in result.failed()
    (reason,) = result.skipped[GAP_RULE]
    assert "names no assembly" in reason and repr(assembly) in reason


