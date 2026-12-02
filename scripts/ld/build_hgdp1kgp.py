#!/usr/bin/env python3
"""Convert the five HGDP+1kGP panels' phased BCFs to pgen filesets (ogld#7; build-inputs §3, §10).

    pixi run -e dev python scripts/ld/build_hgdp1kgp.py convert  [--panel AFR ...] [--chrom Y ...]
                                                                 [--jobs 8]

`convert` turns each panel's phased v2 BCFs into one pgen fileset per chromosome: the 22 autosomes,
and X (#519, ADR 0109); and Y and MT, which v2 lacks, from gnomAD v3.1.2's unphased callset by
the package's conversion (`opengwasdb.ld.build.haploid`, `opengwasdb ld convert`): Y from
`chrY.vcf.bgz` with the sex file, MT from the hard calls `opengwasdb ld mt-calls` writes to
`$OPENGWASDB_LD_REFERENCE/hgdp1kgp-hg38/derived/chrM.hardcalls.vcf.gz`. Each holds complete
variants only, from its effective keep (`<prefix>.keep`), which the Y or MT Store is built with;
what each step dropped is in `<prefix>.conversion.json`.

v2 holds X as three BCFs, PAR1, non-PAR and PAR2; they are concatenated in that order
(`bcftools concat`) into one X fileset, since a build holds a chromosome in one fileset and keeps
a PAR variant on X, and converted by `opengwasdb.ld.build.conversion.convert_x` (the PARs split
off, a male's heterozygote outside them set missing and its site dropped, the PARs merged back
onto X) with
`--update-sex` from `scripts/ld/make_sex_file.py`'s file (`$OPENGWASDB_LD_KEEP/sex.tsv`), since
the build counts a male's one X copy. v2 has no Y or MT.
An autosome's command is `opengwasdb.ld.build.conversion.conversion_args`, build-inputs §3's;
X is converted in three plink2 steps (`conversion.x_steps`: `--split-par hg38`, then
`--set-invalid-haploid-missing`, then `--merge-par --exclude` the sites `convert_x` found a male
heterozygous at, between two `--missing` counts that find them): a non-PAR X variant with a
heterozygous male among the kept samples is dropped, every sample stays, and each drop is recorded
in `<prefix>.x-male-het.json` (ADR 0109, owner ruling 1 Dec 2026), which the build carries into the
Store's provenance (`variant_filters.ploidy.conversions`). Each runs with the panel's unrelated keep
file (§10, ADR 0088 decision 11); this script adds only plink2's threads and memory. A fileset
is current only when its stamp (`<prefix>.stamp.json`, `conversion.stamp_matches`) records
today's commands (every X step), source checksum, keep file hash and plink2 version. The stamp
is written after plink2 exits 0 and the fileset holds exactly the keep file's samples, so a
conversion that failed, or was cut short, has none and is converted again. A conversion that
finishes with other samples than the keep file's stops the run.

The LD Stores and Genotype Stores are built from these filesets in opengwas/opengwasdb-stores
(`pixi run ld-stores build`, `tools/ld-stores/`; opengwasdb-stores#541), which runs
`opengwasdb ld build` and `opengwasdb ld validate` and writes each Store's record. This script's
`build` step moved there.

Where things live, each overridable and each in `scripts/ld/test_panel/roots.py`:
`$OPENGWASDB_LD_PHASED_V2`, `$OPENGWASDB_LD_KEEP`, `$OPENGWASDB_LD_PLINK2`, the recipe's
`$OPENGWASDB_LD_PGEN_V2` (the filesets) and `$OPENGWASDB_LD_SCRATCH` (the logs; each timing line
carries `uptime`).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from make_sex_file import SEX_NAME
from test_panel.roots import root, tool

from opengwasdb.ld.build import haploid
from opengwasdb.ld.build.conversion import (
    Plink2,
    conversion_args,
    conversion_inputs,
    convert_x,
    run_plink2,
    source_checksum,
    stamp_matches,
    write_stamp,
    x_steps,
)
from opengwasdb.ld.build.record import sha256, x_drops_current

#: AFR first: it has the most variants, so its chr6 is the memory to watch.
PANELS = ("AFR", "EUR", "EAS", "SAS", "AMR")
CHROMS: tuple[int | str, ...] = (*range(1, 23), "X")
#: Y and MT, converted by `opengwasdb.ld.build.haploid` from the unphased callset.
HAPLOID = haploid.CHROMOSOMES
Y_VCF = "hgdp1kgp-hg38/source/gnomad.genomes.v3.1.2.hgdp_tgp.chrY.vcf.bgz"
MT_CALLS = "hgdp1kgp-hg38/derived/chrM.hardcalls.vcf.gz"
CONVERT_THREADS = 4
CONVERT_MEMORY_MB = 16000
MAX_CONVERSIONS = 8
BCF = "hgdp1kgp_chr{chrom}.filtered.SNV_INDEL.phased.shapeit5.bcf"
#: X's three BCFs in v2, in the order they are concatenated: PAR1, non-PAR, PAR2.
X_BCFS = (
    "hgdp1kgp_chrX_par1.shapeit5_common.bcf",
    "hgdp1kgp_chrX_non_par.full.shapeit5_rare.bcf",
    "hgdp1kgp_chrX_par2.shapeit5_common.bcf",
)


def prefix(panel: str, chrom: int | str) -> Path:
    return root("OPENGWASDB_LD_PGEN_V2") / panel / f"chr{chrom}"


def store_path(panel: str) -> Path:
    """Where a published HGDP+1kGP LD Store is, the one place its name is spelt.
    opengwas/opengwasdb-stores builds and records them (`tools/ld-stores/`); `scripts/ld/bench/`
    and the acceptance runs read them."""
    return root("OPENGWASDB_LD_STORES") / f"hgdp1kgp-v2-{panel}-k10.store"


def keep_file(panel: str) -> Path:
    return root("OPENGWASDB_LD_KEEP") / f"{panel}.keep"


def keep_iids(keep: Path) -> list[str]:
    """A keep file's IIDs: one per line under the `#IID` header."""
    lines = keep.read_text().splitlines()
    if not lines or lines[0] != "#IID":
        raise SystemExit(f"{keep}: not a keep file (first line must be '#IID')")
    return lines[1:]


def psam_iids(psam: Path) -> list[str]:
    rows = [line for line in psam.read_text().splitlines() if line]
    if not rows or not rows[0].startswith("#"):
        raise SystemExit(f"{psam}: no header")
    columns = rows[0].lstrip("#").split("\t")
    at = columns.index("IID") if "IID" in columns else 0
    return [row.split("\t")[at] for row in rows[1:]]


def uptime() -> str:
    return subprocess.run(["uptime"], capture_output=True, text=True, check=True).stdout.strip()


def log_line(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write(text + "\n")


def fileset_files(out: Path) -> list[Path]:
    return [Path(f"{out}.{ext}") for ext in ("pgen", "pvar", "psam")]


def check_fileset(name: str, out: Path, keep: Path) -> None:
    """A finished conversion has all three files and exactly the keep file's samples."""
    for path in fileset_files(out):
        if not path.exists():
            raise SystemExit(f"{name}: plink2 exited 0 but {path} is missing")
    got, want = psam_iids(Path(f"{out}.psam")), keep_iids(keep)
    if len(got) != len(want):
        raise SystemExit(f"{name}: converted {len(got)} samples; the keep file has {len(want)}")
    if sorted(got) != sorted(want):
        raise SystemExit(f"{name}: the converted samples are not the keep file's")


def sources(chrom: int | str) -> list[Path]:
    """The v2 BCFs of `chrom`, each of which must be there: X's three, or an autosome's one."""
    names = X_BCFS if chrom == "X" else (BCF.format(chrom=chrom),)
    found = [root("OPENGWASDB_LD_PHASED_V2") / name for name in names]
    for bcf in found:
        if not bcf.exists():
            raise SystemExit(f"{bcf}: missing")
    return found


def sex_file(chrom: int | str) -> Path | None:
    """X's and Y's `--update-sex` file, which must be there; None for an autosome or MT."""
    if chrom not in ("X", "Y"):
        return None
    sex = root("OPENGWASDB_LD_KEEP") / SEX_NAME
    if not sex.exists():
        raise SystemExit(f"{sex}: missing; write it with scripts/ld/make_sex_file.py")
    return sex


def steps(
    chrom: int | str, source: Path, keep: Path, out: Path, sex: Path | None
) -> list[list[str]]:
    """The plink2 steps of `chrom`: X's three (`conversion.x_steps`), an autosome's one."""
    if chrom == "X":
        assert sex is not None, "sex_file gives X its sex file"
        return x_steps(source, keep, out, sex)
    return [conversion_args(source, keep, out, sex)]


def stamp_inputs(
    plink2: Path, commands: list[list[str]], bcfs: list[Path], keep: Path, sex: Path | None
) -> dict[str, str]:
    """What the fileset depends on: every plink2 step, X's every source BCF, and its sex file."""
    inputs = conversion_inputs(plink2, commands[0], bcfs[0], keep)
    if len(commands) > 1:
        inputs["then"] = " ; ".join(" ".join(args) for args in commands[1:])
    if len(bcfs) > 1:
        inputs["source"] = ";".join(source_checksum(bcf) for bcf in bcfs)
    if sex is not None:
        inputs["sex"] = sha256(sex)
    return inputs


def run_conversion(
    plink2: Path,
    chrom: int | str,
    bcfs: list[Path],
    source: Path,
    files: tuple[Path, Path, Path | None],
    log: Path,
    sizes: tuple[int, int],
) -> None:
    """X's BCFs concatenated into `source` (removed after), then plink2 on `source` to `files`'
    (out, keep, sex): X by `conversion.convert_x`, an autosome by its one command."""
    out, keep, sex = files
    try:
        if len(bcfs) > 1:
            subprocess.run(
                [str(tool("bcftools")), "concat", "-Ob", "-o", str(source), *map(str, bcfs)],
                check=True,
            )
        if chrom == "X":
            assert sex is not None, "sex_file gives X its sex file"
            convert_x(Plink2(plink2, *sizes), source, keep, out, sex, log)
        else:
            run_plink2(plink2, conversion_args(source, keep, out, sex), log, *sizes)
    finally:
        if len(bcfs) > 1:
            source.unlink(missing_ok=True)


def convert_haploid(plink2: Path, panel: str, chrom: str, threads: int, memory_mb: int) -> str:
    """Y or MT by the package's conversion, which stamps, records and checks its own fileset."""
    source = root("OPENGWASDB_LD_REFERENCE") / (Y_VCF if chrom == "Y" else MT_CALLS)
    job = haploid.Job(chrom, source, keep_file(panel), prefix(panel, chrom), panel, sex_file(chrom))
    timing = root("OPENGWASDB_LD_SCRATCH") / "convert.log"
    log_line(timing, f"{panel} chr{chrom} start {uptime()}")
    try:
        record = haploid.convert(job, Plink2(plink2, threads, memory_mb))
    finally:
        log_line(timing, f"{panel} chr{chrom} end {uptime()}")
    kept = record["kept"]
    assert isinstance(kept, dict)
    return f"{panel} chr{chrom}: {kept['samples']} samples, {kept['variants']} variants kept"


def current(chrom: int | str, out: Path, inputs: dict[str, str]) -> bool:
    """`out` is made and its stamp is today's; X's drop record must also be there and whole (the
    record is part of what X's conversion makes: `haploid.convert` checks its own the same way)."""
    made = stamp_matches(out, inputs) and all(p.exists() for p in fileset_files(out))
    return made and (chrom != "X" or x_drops_current(Path(f"{out}.pgen")))


def convert_one(plink2: Path, panel: str, chrom: int | str, threads: int, memory_mb: int) -> str:
    if chrom in HAPLOID:
        return convert_haploid(plink2, panel, str(chrom), threads, memory_mb)
    out, keep = prefix(panel, chrom), keep_file(panel)
    bcfs, sex = sources(chrom), sex_file(chrom)
    source = bcfs[0] if len(bcfs) == 1 else Path(f"{out}.concat.bcf")
    commands = steps(chrom, source, keep, out, sex)
    inputs = stamp_inputs(plink2, commands, bcfs, keep, sex)
    name = f"{panel} chr{chrom}"
    if current(chrom, out, inputs):
        return f"{name}: skipped, stamp matches"
    Path(f"{out}.stamp.json").unlink(missing_ok=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    timing = root("OPENGWASDB_LD_SCRATCH") / "convert.log"
    log_line(timing, f"{name} start {uptime()}")
    log = root("OPENGWASDB_LD_SCRATCH") / "convert" / f"{panel}.chr{chrom}.log"
    try:
        run_conversion(plink2, chrom, bcfs, source, (out, keep, sex), log, (threads, memory_mb))
    finally:
        log_line(timing, f"{name} end {uptime()}")
    check_fileset(name, out, keep)
    write_stamp(out, inputs)
    return f"{name}: converted, {len(keep_iids(keep))} samples"


def run_all[T](work: Sequence[T], fn: Callable[[T], str], workers: int) -> None:
    """`fn` over `work`, `workers` at a time, each result printed as it arrives. On the first
    failure the items not yet started are cancelled, those running finish, and it is raised."""
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(fn, item) for item in work]
        for done in as_completed(futures):
            try:
                print(done.result(), flush=True)
            except BaseException:
                pool.shutdown(wait=False, cancel_futures=True)
                raise


def convert(
    panels: list[str],
    jobs: int,
    threads: int,
    memory_mb: int,
    chroms: Sequence[int | str] = (*CHROMS, *HAPLOID),
) -> None:
    if not 1 <= jobs <= MAX_CONVERSIONS:
        raise SystemExit(f"--jobs must be 1 to {MAX_CONVERSIONS} (the node is shared)")
    plink2 = tool("plink2")
    work = [(p, c) for p in panels for c in chroms]
    run_all(work, lambda w: convert_one(plink2, *w, threads, memory_mb), jobs)


def parse(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("convert")
    one.add_argument("--panel", action="append", choices=PANELS, help="default: all five")
    one.add_argument(
        "--chrom",
        action="append",
        choices=[str(c) for c in (*CHROMS, *HAPLOID)],
        help="default: 1-22, X, Y and MT",
    )
    one.add_argument("--jobs", type=int, default=MAX_CONVERSIONS)
    one.add_argument("--threads", type=int, default=CONVERT_THREADS)
    one.add_argument("--memory", type=int, default=CONVERT_MEMORY_MB)
    args = parser.parse_args(argv)
    args.panel = list(dict.fromkeys(args.panel or PANELS))
    named = list(dict.fromkeys(args.chrom or []))
    args.chrom = [int(c) if c.isdigit() else c for c in named] or [*CHROMS, *HAPLOID]
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse(argv)
    convert(args.panel, args.jobs, args.threads, args.memory, args.chrom)


if __name__ == "__main__":
    main(sys.argv[1:])
