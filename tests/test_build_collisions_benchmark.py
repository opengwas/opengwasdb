"""Tests for the build-collision reader of the OGS-00009/OGS-00010 comparison (#312, #325).

A collision row holds one of two source variants' statistics. The reader must
name which one from the source VCFs, and refuse to report a row whose statistics
match neither rather than attribute it to one.
"""

from __future__ import annotations

from pathlib import Path

import pysam

from benchmarks._build_collisions import describe_collision

ALID = "7:5000:A:G"


def _vcf(tmp_path: Path) -> Path:
    plain = tmp_path / "source.vcf"
    plain.write_text(
        "##fileformat=VCFv4.2\n"
        "##contig=<ID=7,length=100000>\n"
        '##FORMAT=<ID=ES,Number=A,Type=Float,Description="ES">\n'
        '##FORMAT=<ID=SE,Number=A,Type=Float,Description="SE">\n'
        '##FORMAT=<ID=EZ,Number=A,Type=Float,Description="EZ">\n'
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS\n"
        "7\t100\trsA\tA\tG\t.\tPASS\t.\tES:SE\t0.2:0.1\n"
        "7\t200\trsB\tC\tT\t.\tPASS\t.\tES:SE\t-0.3:0.1\n"
        "7\t300\trsC\tG\tT\t.\tPASS\t.\tEZ:ES:SE\t1.5:0.9:0.1\n",
        encoding="utf-8",
    )
    return Path(pysam.tabix_index(str(plain), preset="vcf", force=True))


def _lift(key: tuple[str, int, str, str]) -> tuple[str, bool] | None:
    """Both sources land on ALID; the second through a reverse block, so it swaps."""
    return {("7", 100, "A", "G"): (ALID, False), ("7", 200, "C", "T"): (ALID, True)}.get(key)


def _sources(chrom: str, pos: int) -> list[tuple[str, int, str]]:
    assert (chrom, pos) == ("7", 5000)
    return [("7", 100, "+"), ("7", 200, "-"), ("7", 300, "+")]


def test_describe_collision_flags_statistics_matching_neither_source(tmp_path):
    vcf = _vcf(tmp_path)
    record = describe_collision(ALID, lift=_lift, sources=_sources, vcfs={"a1": vcf},
                                stored_z=lambda *_: 0.5)
    assert record["matches_neither"] is True
    assert record["statistics_from"] == "not determined"


