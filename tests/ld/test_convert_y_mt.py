"""`scripts/ld/convert_y_mt.py` (#519, ADR 0109): Y and MT converted to complete variants only.

The owner ruled that Y and MT keep complete variants only (plink2 `--geno 0`), with the dropped
variants counted and recorded; MT's hard calls come from the sparse MatrixTable's reads, ALT at
an alt fraction ≥ 0.95, REF at ≤ 0.05, at depth ≥ 10. The rule's expectations here are literals
worked from those thresholds. plink2 is a fake that writes small filesets and drops the variants
`$FAKE_DROP` names on its `--geno 0` pass.
"""

from __future__ import annotations

import gzip
import json
import stat
import sys
from pathlib import Path

import pytest
from ld_script_modules import SCRIPTS, load_script

if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
convert = load_script("convert_y_mt")

FAKE = """#!/bin/sh
if [ "$1" = "--version" ]; then echo "PLINK fake 1"; exit 0; fi
echo "$@" >> "$FAKE_ARGV"
pfile=""
while [ $# -gt 0 ]; do
  case "$1" in --keep) keep=$2;; --out) out=$2;; --pfile) pfile=$2;; esac
  shift
done
header='#CHROM\\tPOS\\tID\\tREF\\tALT\\tFILTER'
if [ -z "$pfile" ]; then
  printf '#IID\\tSEX\\n' > "$out.psam"
  tail -n +2 "$keep" | while read -r i; do printf '%s\\t1\\n' "$i" >> "$out.psam"; done
  printf "$header\\n" > "$out.pvar"
  for v in $FAKE_VARIANTS; do printf 'c\\t1\\t%s\\tA\\tG\\t.\\n' "$v" >> "$out.pvar"; done
else
  cp "$pfile.psam" "$out.psam"
  grep -v -F -x -e "c	1	$FAKE_DROP	A	G	." "$pfile.pvar" > "$out.pvar"
fi
echo pgen > "$out.pgen"
"""


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Roots under tmp_path; EUR's keep file of four samples (two male, two female), the sex
    file, Y's source VCF and MT's hard calls; the fake plink2."""
    for variable, name in (
        ("OPENGWASDB_LD_PGEN_V2", "pgen"),
        ("OPENGWASDB_LD_KEEP", "keep"),
        ("OPENGWASDB_LD_SCRATCH", "scratch"),
        ("OPENGWASDB_LD_REFERENCE", "reference"),
    ):
        (tmp_path / name).mkdir()
        monkeypatch.setenv(variable, str(tmp_path / name))
    (tmp_path / "keep" / "EUR.keep").write_text("#IID\nm1\nf1\nm2\nf2\n")
    (tmp_path / "keep" / "sex.tsv").write_text("#IID\tSEX\nm1\t1\nf1\t2\nm2\t1\nf2\t2\nx\t0\n")
    for name in (convert.Y_VCF, convert.MT_CALLS):
        (tmp_path / "reference" / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / "reference" / name).write_text("vcf")
    monkeypatch.setenv("FAKE_ARGV", str(tmp_path / "argv"))
    monkeypatch.setenv("FAKE_VARIANTS", "Y:10:A:G Y:20:A:G Y:30:A:G")
    monkeypatch.setenv("FAKE_DROP", "Y:20:A:G")
    plink2 = tmp_path / "plink2"
    plink2.write_text(FAKE)
    plink2.chmod(plink2.stat().st_mode | stat.S_IXUSR)
    return plink2


# ------------------------------------------------------------------------------ the MT rule


@pytest.mark.parametrize(
    ("gt", "ad", "dp", "expected"),
    [
        ("1/1", "0,40", "40", ("1", "alt")),
        ("0/1", "1,39", "40", ("1", "alt")),  # 39/40 = 0.975 >= 0.95
        ("0/1", "2,38", "40", ("1", "alt")),  # 38/40 = 0.95, the edge, is ALT
        ("0/1", "3,37", "40", (".", "heteroplasmic")),  # 0.925
        ("0/1", "20,20", "40", (".", "heteroplasmic")),
        ("0/0", "38,2", "40", ("0", "ref")),  # 2/40 = 0.05, the edge, is REF
        ("0/1", "37,3", "40", (".", "heteroplasmic")),  # 0.075
        ("1/1", "0,9", "9", (".", "depth_floor")),  # an ALT call below depth 10
        ("1/1", "0,10", "10", ("1", "alt")),  # depth 10 is enough
        ("0/0", ".", "25", ("0", "ref_block")),  # a reference block of depth 25
        ("0/0", ".", "9", (".", "depth_floor")),  # a reference block below depth 10
        ("0/0", ".", ".", (".", "no_data")),
        ("./.", ".", ".", (".", "no_data")),
        ("0/0", "0,0", "0", (".", "no_data")),
        ("0/1", "3,1", "4", (".", "heteroplasmic")),  # mixed reads are missing at any depth
    ],
)
def test_an_mt_entry_is_called_by_its_read_fraction_at_depth_10(
    gt: str, ad: str, dp: str, expected: tuple[str, str]
) -> None:
    assert convert.mt_call(gt, ad, dp) == expected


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
    counts = convert.write_mt_calls(dense, out)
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


# ------------------------------------------------------------------------------ males-keep


def test_the_y_keep_file_is_the_panel_s_kept_males(world: Path, tmp_path: Path) -> None:
    assert convert.write_males_keep("EUR") == "EUR: 2 of 4 kept samples are male"
    assert (tmp_path / "keep" / "EUR.males.keep").read_text() == "#IID\nm1\nm2\n"


def test_a_kept_sample_of_unknown_sex_stops_the_y_keep_file(world: Path, tmp_path: Path) -> None:
    (tmp_path / "keep" / "EUR.keep").write_text("#IID\nm1\nx\n")
    with pytest.raises(SystemExit, match="unknown sex"):
        convert.write_males_keep("EUR")


# ------------------------------------------------------------------------------ convert


def test_y_is_converted_from_males_with_geno_0_and_its_drops_recorded(
    world: Path, tmp_path: Path
) -> None:
    convert.write_males_keep("EUR")
    said = convert.convert_one(world, "EUR", "Y", 2, 1000)
    assert said == "EUR chrY: converted, 2 samples, 2 variants kept, 1 dropped"
    first, second = (line.split() for line in (tmp_path / "argv").read_text().splitlines())
    out = tmp_path / "pgen" / "EUR" / "chrY"
    assert first[first.index("--keep") + 1] == str(tmp_path / "keep" / "EUR.males.keep")
    assert first[first.index("--update-sex") + 1] == str(tmp_path / "keep" / "sex.tsv")
    assert "--set-invalid-haploid-missing" in first
    assert first[first.index("--out") + 1] == f"{out}.all"
    assert second[:6] == ["--pfile", f"{out}.all", "--geno", "0", "--make-pgen", "pvar-cols=filter"]
    dropped = json.loads(Path(f"{out}.dropped.json").read_text())
    assert dropped["dropped"] == ["Y:20:A:G"] and dropped["variants_dropped"] == 1
    assert dropped["variants_before"] == 3 and dropped["variants_kept"] == 2
    assert not Path(f"{out}.all.pgen").exists(), "the every-variant fileset is removed"
    stamp = json.loads(Path(f"{out}.stamp.json").read_text())
    assert stamp["complete"] == " ".join(second[:8])


def test_mt_is_converted_from_every_kept_sample_with_geno_0(world: Path, tmp_path: Path) -> None:
    said = convert.convert_one(world, "EUR", "MT", 2, 1000)
    assert said == "EUR chrMT: converted, 4 samples, 2 variants kept, 1 dropped"
    first = (tmp_path / "argv").read_text().splitlines()[0].split()
    assert first[first.index("--keep") + 1] == str(tmp_path / "keep" / "EUR.keep")
    assert first[first.index("--vcf") + 1] == str(tmp_path / "reference" / convert.MT_CALLS)
    assert "--update-sex" not in first


def test_a_converted_fileset_with_a_matching_stamp_is_not_converted_again(
    world: Path, tmp_path: Path
) -> None:
    convert.convert_one(world, "EUR", "MT", 2, 1000)
    assert convert.convert_one(world, "EUR", "MT", 2, 1000) == "EUR chrMT: skipped, stamp matches"
    assert len((tmp_path / "argv").read_text().splitlines()) == 2


def test_y_without_its_males_keep_file_stops(world: Path) -> None:
    with pytest.raises(SystemExit, match="males.keep: missing"):
        convert.convert_one(world, "EUR", "Y", 2, 1000)
