"""X's conversion with the real plink2 (#519, ADR 0109 D3; build-inputs §3, §10).

plink2 refuses a chrX VCF that holds PAR variants unless `--split-par` is given. So X is split
on hg38's PARs, a male's heterozygous call outside them is set missing while they are split off
(`--set-invalid-haploid-missing`), and they are merged back (`--merge-par`): every PAR variant
ends on X with its X position, and a male's PAR heterozygote survives. A fake plink2 cannot
show any of this, so these tests run the dev environment's plink2 (b.1.4), and each expected
value is read back by plink2's own `--export A`, not by the engine's reader.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

from opengwasdb.ld.build.conversion import Plink2, convert_x, x_male_het_record
from opengwasdb.variants.ploidy import X_PARS

#: The dev environment's plink2 (pyproject's dev feature); without it these tests fail, not skip.
PLINK2 = shutil.which("plink2")

(A1, B1), (A2, B2) = X_PARS
HEADER = "\t".join(["#CHROM", "POS", "ID", "REF", "ALT", "QUAL", "FILTER", "INFO", "FORMAT"])


def convert(tmp_path: Path, rows: list[tuple[int, list[str]]]) -> Path:
    """`rows` (position, GT of M1 M2 F1 F2) as a chrX VCF, converted by `convert_x`."""
    lines = [
        "##fileformat=VCFv4.2",
        "##contig=<ID=chrX,length=156040895>",
        HEADER + "\tM1\tM2\tF1\tF2",
    ]
    lines += [f"chrX\t{p}\t.\tA\tG\t.\tPASS\t.\tGT\t" + "\t".join(gt) for p, gt in rows]
    (tmp_path / "x.vcf").write_text("\n".join(lines) + "\n")
    (tmp_path / "A.keep").write_text("#IID\nM1\nM2\nF1\nF2\n")
    (tmp_path / "sex.tsv").write_text("#IID\tSEX\nM1\t1\nM2\t1\nF1\t2\nF2\t2\n")
    out = tmp_path / "pgen" / "chrX"
    assert PLINK2 is not None, "plink2 is in the dev environment: pixi install -e dev"
    convert_x(
        Plink2(Path(PLINK2), 1, 1000),
        tmp_path / "x.vcf",
        tmp_path / "A.keep",
        out,
        tmp_path / "sex.tsv",
        tmp_path / "logs" / "chrX.log",
    )
    return out


def pvar(out: Path) -> list[list[str]]:
    lines = Path(f"{out}.pvar").read_text().splitlines()
    return [line.split("\t")[:3] for line in lines if not line.startswith("#")]


def exported(out: Path, tmp_path: Path) -> dict[str, list[str]]:
    """Each sample's ALT (G) counts by plink2's `--export A`, told to count G (it counts REF
    by default), NA where missing."""
    assert PLINK2 is not None, "plink2 is in the dev environment: pixi install -e dev"
    prefix = tmp_path / "export"
    alleles = tmp_path / "alt.txt"
    alleles.write_text("".join(f"{row[2]}\tG\n" for row in pvar(out)))
    subprocess.run(
        [
            PLINK2,
            "--pfile",
            str(out),
            "--export",
            "A",
            "--export-allele",
            str(alleles),
            "--out",
            str(prefix),
        ],
        check=True,
        capture_output=True,
    )
    rows = Path(f"{prefix}.raw").read_text().splitlines()[1:]
    return {row.split("\t")[1]: row.split("\t")[6:] for row in rows}


def test_x_keeps_its_pars_on_x_and_a_male_s_par_heterozygote(tmp_path: Path) -> None:
    """A PAR1 variant where M1 is heterozygous, two non-PAR variants (M1 heterozygous at the
    first, which `--set-invalid-haploid-missing` makes missing) and a PAR2 variant."""
    out = convert(
        tmp_path,
        [
            (100_000, ["0/1", "0/0", "0/1", "1/1"]),
            (3_000_000, ["0/1", "0/0", "0/1", "1/1"]),
            (3_000_100, ["1/1", "0/0", "0/0", "0/1"]),
            (155_800_000, ["0/1", "1/1", "1/1", "0/0"]),
        ],
    )
    assert pvar(out) == [
        ["X", "100000", "X:100000:A:G"],
        ["X", "3000100", "X:3000100:A:G"],
        ["X", "155800000", "X:155800000:A:G"],
    ], "the PARs' variants are on X at their X positions; M1's non-PAR heterozygote's is dropped"
    calls = exported(out, tmp_path)
    assert calls["M1"] == ["1", "2", "1"], "M1's PAR heterozygotes stay; no call is missing"
    assert calls["M2"] == ["0", "0", "2"]
    assert calls["F1"] == ["1", "0", "2"] and calls["F2"] == ["2", "1", "0"]
    assert not list(out.parent.glob("chrX.x?.*")), "the intermediate filesets are removed"


def test_plink2_s_par_bounds_are_the_engine_s(tmp_path: Path) -> None:
    """A male's heterozygous call survives exactly inside `X_PARS`: at each PAR's first and
    last base, and its site is dropped one base outside PAR1's end and PAR2's start."""
    positions = [A1, B1, B1 + 1, A2 - 1, A2, B2]
    out = convert(tmp_path, [(p, ["0/1", "1/1", "0/0", "0/1"]) for p in positions])
    inside = [p for p in positions if A1 <= p <= B1 or A2 <= p <= B2]
    assert [row[1] for row in pvar(out)] == [str(p) for p in inside]
    assert set(exported(out, tmp_path)["M1"]) == {"1"}, "every call kept is M1's heterozygote"
    record = json.loads(x_male_het_record(out).read_text())
    assert [site["id"] for site in record["sites"]] == [f"X:{B1 + 1}:A:G", f"X:{A2 - 1}:A:G"]


def test_a_male_s_non_par_heterozygote_drops_its_site_and_is_recorded(tmp_path: Path) -> None:
    """Owner ruling, 1 Dec 2026 (ADR 0109): a non-PAR X variant with a heterozygous male among the
    kept samples is dropped, and the drop is recorded with the males that caused it. A female's
    heterozygote, a male's PAR heterozygote and a call missing in the source change nothing."""
    out = convert(
        tmp_path,
        [
            (100_000, ["0/1", "0/0", "0/1", "1/1"]),  # PAR1: M1 heterozygous, kept
            (3_000_000, ["0/1", "0/0", "0/0", "1/1"]),  # M1 heterozygous: dropped
            (3_000_100, ["0/0", "0/0", "0/1", "1/1"]),  # only F1 heterozygous: kept
            (3_000_200, ["0/1", "1|0", "1/1", "0/0"]),  # M1 and M2: dropped, both named
            (3_000_300, ["./.", "1/1", "0/0", "0/0"]),  # missing in the source: kept, not filled
        ],
    )
    assert [row[1] for row in pvar(out)] == ["100000", "3000100", "3000300"]
    calls = exported(out, tmp_path)
    assert calls["M1"] == ["1", "0", "NA"], (
        "the source's own missing call is neither filled nor hidden"
    )
    assert calls["F1"] == ["1", "1", "0"]
    assert set(calls) == {"M1", "M2", "F1", "F2"}, "every sample stays on X"
    assert json.loads(x_male_het_record(out).read_text()) == {
        "chromosome": "X",
        "rule": (
            "a non-PAR X variant with a heterozygous male among the kept samples is dropped "
            "(ADR 0109, owner ruling 1 Dec 2026)"
        ),
        "dropped": 2,
        "sites": [
            {"id": "X:3000000:A:G", "iids": ["M1"]},
            {"id": "X:3000200:A:G", "iids": ["M1", "M2"]},
        ],
        "samples_sha256": hashlib.sha256(b"F1\nF2\nM1\nM2\n").hexdigest(),
    }


def test_no_male_heterozygote_records_zero_drops(tmp_path: Path) -> None:
    out = convert(
        tmp_path,
        [
            (100_000, ["0/1", "0/0", "0/1", "1/1"]),
            (3_000_100, ["1/1", "0/0", "0/1", "0/1"]),
        ],
    )
    assert len(pvar(out)) == 2
    record = json.loads(x_male_het_record(out).read_text())
    assert record["dropped"] == 0 and record["sites"] == []
    assert not list(out.parent.glob("chrX.x?.*")), "no intermediate file is left"
