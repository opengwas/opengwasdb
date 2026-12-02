"""`opengwasdb.ld.build.mt_calls` (#519, ADR 0109 decision 12): MT's haploid hard calls.

MT's hard calls come from the sparse MatrixTable's reads: ALT at an alt fraction ≥ 0.95, REF at
≤ 0.05, at depth ≥ 10. The expectations are literals worked from those thresholds, which
`opengwasdb/ld/build/mt_calls.py` owns; `opengwasdb ld mt-calls` runs it.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest
from ogquery.ld.format import InputError

from opengwasdb.ld.build import mt_calls


@pytest.mark.parametrize(
    ("gt", "ad", "dp", "expected"),
    [("1/1", "0,9", "9", (".", "depth_floor")), ("0/0", "0,0", "0", (".", "no_data"))],
)
def test_an_mt_entry_is_called_by_its_read_fraction_at_depth_10(
    gt: str, ad: str, dp: str, expected: tuple[str, str]
) -> None:
    assert mt_calls.mt_call(gt, ad, dp) == expected


def test_mt_calls_writes_haploid_calls_and_counts_each_class(tmp_path: Path) -> None:
    dense = tmp_path / "dense.vcf.gz"
    rows = [
        "##fileformat=VCFv4.2",
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\ts1\ts2\ts3\ts4",
        "chrM\t150\t.\tC\tT\t.\t.\t.\tGT:AD:DP\t1/1:0,40:40\t0/0:.:30\t0/1:20,20:40\t./.:.:.",
        "chrM\t200\t.\tA\tG\t.\t.\t.\tGT:AD:DP\t0/0:.:5\t./.:.:.\t1/1:1,60:61\t./.:.:.",
    ]
    with gzip.open(dense, "wt") as handle:
        handle.write("\n".join(rows) + "\n")
    out = tmp_path / "calls.vcf.gz"
    counts = mt_calls.write_mt_calls(dense, out)
    with gzip.open(out, "rt") as handle:
        body = [line.rstrip("\n").split("\t") for line in handle if not line.startswith("##")]
    assert body[0][9:] == ["s1", "s2", "s3", "s4"]
    assert [r[9:] for r in body[1:]] == [["1", "0", ".", "."], [".", ".", "1", "."]]
    assert [r[8] for r in body[1:]] == ["GT", "GT"]
    assert counts["entries"] == {
        "alt": 2,
        "depth_floor": 1,
        "heteroplasmic": 1,
        "no_data": 3,
        "ref_block": 1,
    }
    assert counts["calls_dropped_by_the_depth_floor"] == 1
    assert counts["records"] == 2 and counts["samples"] == 4
    assert counts["samples_without_any_call"] == ["s4"], "s4 has no call at any record"
    assert json.loads(Path(f"{out}.counts.json").read_text()) == counts


@pytest.mark.parametrize("dropped", ["AD"])
def test_a_record_whose_format_lacks_gt_ad_or_dp_is_refused_naming_it(
    tmp_path: Path, dropped: str
) -> None:
    """Without AD every entry would read as a reference block, and without DP every block as
    `no_data`: a FORMAT lacking any of the three is refused, never read as missing (#519
    standards review S5). The first record is whole, so the refusal names the second."""
    keys = [k for k in ("GT", "AD", "DP") if k != dropped]
    entry = {"GT": "1/1", "AD": "0,40", "DP": "40"}
    dense = tmp_path / "dense.vcf.gz"
    rows = [
        "##fileformat=VCFv4.2",
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\ts1",
        "chrM\t150\t.\tC\tT\t.\t.\t.\tGT:AD:DP\t1/1:0,40:40",
        f"chrM\t200\t.\tA\tG\t.\t.\t.\t{':'.join(keys)}\t{':'.join(entry[k] for k in keys)}",
    ]
    with gzip.open(dense, "wt") as handle:
        handle.write("\n".join(rows) + "\n")
    with pytest.raises(InputError, match=f"chrM:200 A>G: its FORMAT .* has no {dropped}"):
        mt_calls.write_mt_calls(dense, tmp_path / "calls.vcf.gz")


def dense_fixture(path: Path) -> Path:
    """A dense chrM VCF of 25 samples: at two records s01-s12 REF and s13-s24 ALT by 40 reads,
    s25 with no reads anywhere (so `samples_without_any_call`)."""
    ref, alt, none = "0/0:40,0:40", "1/1:0,40:40", "./.:.:."
    samples = [f"s{i:02d}" for i in range(1, 26)]
    entries = "\t".join([ref] * 12 + [alt] * 12 + [none])
    rows = [
        "##fileformat=VCFv4.2",
        "\t".join(
            ["#CHROM", "POS", "ID", "REF", "ALT", "QUAL", "FILTER", "INFO", "FORMAT", *samples]
        ),
        f"chrM\t100\t.\tA\tG\t.\t.\t.\tGT:AD:DP\t{entries}",
        f"chrM\t300\t.\tC\tT\t.\t.\t.\tGT:AD:DP\t{entries}",
    ]
    with gzip.open(path, "wt") as handle:
        handle.write("\n".join(rows) + "\n")
    return path
