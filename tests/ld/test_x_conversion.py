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

from opengwasdb.ld.build.conversion import (
    Plink2,
    conversion_inputs,
    convert_x,
    stamp_matches,
    write_stamp,
    x_steps,
)
from opengwasdb.ld.build.record import x_drops_record, x_duplicates_record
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


def drops(out: Path) -> dict[str, object]:
    return dict(json.loads(x_drops_record(Path(f"{out}.pgen")).read_text()))


def test_x_drops_a_male_s_non_par_heterozygote_and_keeps_everything_else(tmp_path: Path) -> None:
    """Owner ruling 1 Dec 2026 (ADR 0109): a non-PAR X variant with a heterozygous male among the
    kept samples is dropped and recorded with the males that caused it. PAR heterozygotes survive
    at each PAR's first and last base; one base outside either PAR, and X:10,000 and X:156,030,896
    that plink2's own split calls PAR but ADR 0109 does not, they go. A female's heterozygote and
    a call missing in the source change nothing: neither is dropped nor filled."""
    het = ["0/1", "1/1", "0/0", "0/1"]
    out = convert(
        tmp_path,
        [
            (A1 - 1, het),  # X:10,000: outside the engine's PAR1: dropped
            (A1, het),  # PAR1's first base: kept
            (B1, het),  # PAR1's last base: kept
            (B1 + 1, het),  # dropped
            (3_000_100, ["0/0", "0/0", "0/1", "1/1"]),  # only F1 heterozygous: kept
            (3_000_200, ["0/1", "1|0", "1/1", "0/0"]),  # M1 and M2: dropped, both named
            (3_000_300, ["./.", "1/1", "0/0", "0/0"]),  # missing in the source: kept, not filled
            (A2 - 1, het),  # dropped
            (A2, het),  # PAR2's first base: kept
            (B2, het),  # PAR2's last base: kept
            (B2 + 1, het),  # X:156,030,896: dropped
        ],
    )
    kept = [A1, B1, 3_000_100, 3_000_300, A2, B2]
    assert [row[1] for row in pvar(out)] == [str(p) for p in kept]
    calls = exported(out, tmp_path)
    assert calls["M1"] == ["1", "1", "0", "NA", "1", "1"], "PAR hets stay; the source's NA stays"
    assert calls["F1"] == ["0", "0", "1", "0", "0", "0"]
    assert set(calls) == {"M1", "M2", "F1", "F2"}, "every sample stays on X"
    assert drops(out) == {
        "chromosome": "X",
        "rule": (
            "a non-PAR X variant with a heterozygous male among the kept samples is dropped "
            "(ADR 0109, owner ruling 1 Dec 2026)"
        ),
        "dropped": 5,
        "sites": [
            {"id": f"X:{A1 - 1}:A:G", "iids": ["M1"]},
            {"id": f"X:{B1 + 1}:A:G", "iids": ["M1"]},
            {"id": "X:3000200:A:G", "iids": ["M1", "M2"]},
            {"id": f"X:{A2 - 1}:A:G", "iids": ["M1"]},
            {"id": f"X:{B2 + 1}:A:G", "iids": ["M1"]},
        ],
        "samples_sha256": hashlib.sha256(b"F1\nF2\nM1\nM2\n").hexdigest(),
    }


def test_no_male_heterozygote_records_zero_and_only_its_own_files_are_removed(
    tmp_path: Path,
) -> None:
    (tmp_path / "pgen").mkdir()
    bystander = tmp_path / "pgen" / "chrX.x4.qc"
    bystander.write_text("not the conversion's")
    out = convert(tmp_path, [(A1, ["0/1", "0/0", "0/1", "1/1"]), (3_000_100, ["1/1"] * 4)])
    assert len(pvar(out)) == 2
    assert drops(out)["dropped"] == 0 and drops(out)["sites"] == []
    assert bystander.exists(), "a file that is not the conversion's is not deleted"
    assert sorted(p.name for p in out.parent.iterdir() if p.name.startswith("chrX.x")) == [
        "chrX.x-duplicates.json",
        "chrX.x-male-het.json",
        "chrX.x4.qc",
    ], "the conversion's intermediate files are removed"


def duplicates(out: Path) -> dict[str, object]:
    return dict(json.loads(x_duplicates_record(Path(f"{out}.pgen")).read_text()))


def test_identical_duplicate_records_are_kept_once_and_recorded(tmp_path: Path) -> None:
    """Owner ruling 3 Dec 2026 (ADR 0109): a record repeated by CPRA ID whose every copy is
    byte-identical in its genotypes is kept once, and the record lists the ID."""
    same = ["0/0", "1/1", "0/1", "1/1"]
    out = convert(
        tmp_path,
        [(3_000_000, same), (3_000_000, same), (3_000_000, same), (3_000_100, ["1/1"] * 4)],
    )
    assert [row[2] for row in pvar(out)] == ["X:3000000:A:G", "X:3000100:A:G"]
    assert exported(out, tmp_path)["F1"] == ["1", "2"]
    assert duplicates(out) == {
        "chromosome": "X",
        "rule": (
            "a record duplicated by ID is kept once when every copy is identical, and every "
            "copy is dropped when any differs (ADR 0109, owner ruling 3 Dec 2026)"
        ),
        "kept_once": 1,
        "dropped": 0,
        "kept_once_ids": ["X:3000000:A:G"],
        "dropped_ids": [],
    }


def test_duplicates_that_differ_are_all_dropped_and_recorded(tmp_path: Path) -> None:
    """One duplicated ID whose copies differ in a genotype (every copy goes), beside one whose
    copies are identical (kept once) and a clean record."""
    same = ["0/0", "1/1", "0/0", "1/1"]
    out = convert(
        tmp_path,
        [
            (3_000_000, ["0/0", "1/1", "0/0", "1/1"]),
            (3_000_000, ["0/0", "1/1", "0/1", "1/1"]),
            (3_000_100, same),
            (3_000_100, same),
            (3_000_200, same),
        ],
    )
    assert [row[2] for row in pvar(out)] == ["X:3000100:A:G", "X:3000200:A:G"]
    made = duplicates(out)
    assert (made["kept_once"], made["dropped"]) == (1, 1)
    assert made["kept_once_ids"] == ["X:3000100:A:G"]
    assert made["dropped_ids"] == ["X:3000000:A:G"]
    assert drops(out)["dropped"] == 0, "no male heterozygote: the male-het record is unchanged"


def test_no_duplicates_records_zero_of_each(tmp_path: Path) -> None:
    out = convert(tmp_path, [(3_000_000, ["1/1"] * 4), (3_000_100, ["0/0"] * 4)])
    made = duplicates(out)
    assert (made["kept_once"], made["dropped"]) == (0, 0)
    assert made["kept_once_ids"] == [] and made["dropped_ids"] == []
    assert sorted(p.name for p in out.parent.iterdir() if p.name.startswith("chrX.x")) == [
        "chrX.x-duplicates.json",
        "chrX.x-male-het.json",
    ], "only the two records remain: plink2's duplicate list is scratch and is removed"


def test_a_duplicate_with_a_male_heterozygote_is_one_decision_not_a_refusal(
    tmp_path: Path,
) -> None:
    """Copies that differ were once refused as a shared ID with one heterozygous male; now
    both go as duplicates before the male-het step, so nothing is left to refuse."""
    out = convert(
        tmp_path,
        [
            (3_000_000, ["0/1", "0/0", "0/0", "1/1"]),
            (3_000_000, ["0/0", "0/0", "0/0", "1/1"]),
            (3_000_100, ["1/1", "0/0", "0/1", "1/1"]),
        ],
    )
    assert [row[2] for row in pvar(out)] == ["X:3000100:A:G"]
    assert duplicates(out)["dropped_ids"] == ["X:3000000:A:G"]
    assert drops(out)["dropped"] == 0


def test_a_stamp_made_by_the_steps_before_duplicates_no_longer_matches(tmp_path: Path) -> None:
    """The de-duplication is in X's first command, so the stamp of an X conversion made by the
    old steps (the same command without `--rm-dup`) is not today's and the conversion is redone."""
    assert PLINK2 is not None
    (tmp_path / "x.vcf").write_text("##fileformat=VCFv4.2\n")
    (tmp_path / "A.keep").write_text("#IID\nM1\n")
    out = tmp_path / "chrX"
    plink2 = Path(PLINK2)
    new = x_steps(tmp_path / "x.vcf", tmp_path / "A.keep", out, tmp_path / "sex.tsv")[0]
    assert new[new.index("--rm-dup") : new.index("--rm-dup") + 3] == [
        "--rm-dup",
        "exclude-mismatch",
        "list",
    ]
    old = [
        a
        for at, a in enumerate(new)
        if at not in range(new.index("--rm-dup"), new.index("--rm-dup") + 3)
    ]
    keep, source = tmp_path / "A.keep", tmp_path / "x.vcf"
    write_stamp(out, conversion_inputs(plink2, old, source, keep))
    assert not stamp_matches(out, conversion_inputs(plink2, new, source, keep))
    write_stamp(out, conversion_inputs(plink2, new, source, keep))
    assert stamp_matches(out, conversion_inputs(plink2, new, source, keep))
