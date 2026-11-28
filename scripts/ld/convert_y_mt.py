#!/usr/bin/env python3
"""Convert HGDP+1kGP's Y and MT to pgen filesets of complete variants only (#519, ADR 0109).

    pixi run -e dev python scripts/ld/convert_y_mt.py males-keep [--panel EUR ...]
    pixi run -e dev python scripts/ld/convert_y_mt.py mt-calls [--dense D] [--out F]
    pixi run -e dev python scripts/ld/convert_y_mt.py convert [--panel EUR ...] [--chrom Y]

Phased v2 has neither Y nor MT, so both come from gnomAD v3.1.2's unphased HGDP+1kGP callset, which
has missing calls; a build refuses a missing call (build-inputs §7). The owner ruled (28 November
2026) that Y and MT keep complete variants only, plink2's `--geno 0`, with the variants dropped
counted and recorded. So each conversion runs plink2 twice: once to a fileset of every variant
(`<prefix>.all`, removed after), then `--geno 0` from it to `<prefix>`. The IDs in the first
and not the second are written to `<prefix>.dropped.json`, with their count, beside the stamp.

- **Y** (`chrY.vcf.bgz`): the panel's males alone (`males-keep`: the unrelated keep file's
  samples whose sex file row is 1, `{panel}.males.keep`), since a Y Store holds Y from males
  (ADR 0109, decision 5), with `--update-sex` so the build sees them male, and
  `--set-invalid-haploid-missing`, so a heterozygous call in a male is missing, and its variant
  is dropped by `--geno 0`, rather than refused by the build.
- **MT**: hard calls (`mt-calls`) from the dense chrM VCF `export_mt_dense_vcf.py` writes from the
  sparse MatrixTable (owner ruling: MT from the sparse table). Each entry is called haploid:
  ALT where the alt-read fraction is ≥ 0.95, REF where it is ≤ 0.05 (owner ruling D2), at depth
  ≥ 10 (taken by the orchestrator; the owner may veto); a reference block of depth ≥ 10 is REF;
  a heteroplasmic entry, one below the depth floor and one with no reads are missing. The counts
  of each, the calls the depth floor drops among them, go to `<out>.counts.json`.

The conversion is `build_hgdp1kgp.py`'s (`test_panel.tools.conversion_args`) with these flags
added, and is stamped the same way: a fileset is current only when its stamp records today's
commands, source checksum, keep file, sex file and plink2 version.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import IO

from build_hgdp1kgp import (
    CONVERT_MEMORY_MB,
    CONVERT_THREADS,
    PANELS,
    check_fileset,
    fileset_files,
    keep_file,
    keep_iids,
    log_line,
    prefix,
    run_all,
    uptime,
)
from make_sex_file import SEX_NAME
from test_panel.roots import root, tool
from test_panel.tools import (
    conversion_args,
    conversion_inputs,
    run_plink2,
    sha256,
    stamp_matches,
    write_stamp,
)

CHROMS = ("Y", "MT")
MAX_CONVERSIONS = 4
SOURCE_DIR = "hgdp1kgp-hg38/source"
Y_VCF = f"{SOURCE_DIR}/gnomad.genomes.v3.1.2.hgdp_tgp.chrY.vcf.bgz"
DERIVED_DIR = "hgdp1kgp-hg38/derived"
MT_DENSE = f"{DERIVED_DIR}/chrM.dense.vcf.bgz"
MT_CALLS = f"{DERIVED_DIR}/chrM.hardcalls.vcf.gz"
#: The MT hard-call rule (ADR 0109, decision 12).
ALT_FRACTION_MIN = 0.95
REF_FRACTION_MAX = 0.05
DEPTH_MIN = 10
COMPLETE = "plink2 --geno 0: complete variants only (owner ruling on #519, 28 November 2026)"
MALE = "1"


# ------------------------------------------------------------------------------ males-keep


def males_keep_file(panel: str) -> Path:
    return root("OPENGWASDB_LD_KEEP") / f"{panel}.males.keep"


def sex_codes() -> dict[str, str]:
    """The sex file's SEX code by IID (`make_sex_file.py`), which must be there."""
    sex = root("OPENGWASDB_LD_KEEP") / SEX_NAME
    if not sex.exists():
        raise SystemExit(f"{sex}: missing; write it with scripts/ld/make_sex_file.py")
    rows = [line.split("\t") for line in sex.read_text().splitlines()[1:] if line]
    return {iid: code for iid, code in rows}


def write_males_keep(panel: str) -> str:
    """The panel's kept males, in keep-file order; a kept sample of unknown sex is refused, since
    it is neither in a Y Store nor safely out of it."""
    codes = sex_codes()
    kept = keep_iids(keep_file(panel))
    unknown = [iid for iid in kept if codes.get(iid) not in ("1", "2")]
    if unknown:
        raise SystemExit(f"{panel}: {len(unknown)} kept sample(s) of unknown sex: {unknown[:3]}")
    males = [iid for iid in kept if codes[iid] == MALE]
    males_keep_file(panel).write_text("#IID\n" + "".join(f"{iid}\n" for iid in males))
    return f"{panel}: {len(males)} of {len(kept)} kept samples are male"


# ------------------------------------------------------------------------------ mt-calls


def mt_call(gt: str, ad: str, dp: str) -> tuple[str, str]:
    """One dense chrM entry's haploid hard call and its class: `alt`, `ref` (by read fraction),
    `ref_block` (a reference block deep enough), `heteroplasmic`, `depth_floor` (a call the
    depth floor drops) or `no_data`."""
    reads = _reads(ad)
    if reads is None:
        return _by_block(gt, dp)
    if sum(reads) == 0:
        return ".", "no_data"
    return _by_fraction(reads)


def _reads(ad: str) -> list[int] | None:
    """An entry's REF and ALT read counts, or None where `AD` is missing (a reference block)."""
    parts = ad.split(",")
    return None if not ad or "." in parts else [int(x) for x in parts]


def _by_fraction(reads: list[int]) -> tuple[str, str]:
    depth = sum(reads)
    fraction = reads[1] / depth
    if REF_FRACTION_MAX < fraction < ALT_FRACTION_MIN:
        return ".", "heteroplasmic"
    if depth < DEPTH_MIN:
        return ".", "depth_floor"
    return ("1", "alt") if fraction >= ALT_FRACTION_MIN else ("0", "ref")


def _by_block(gt: str, dp: str) -> tuple[str, str]:
    """A reference block's entry: hom-REF with its block's depth."""
    if set(gt.replace("|", "/").split("/")) != {"0"} or dp in ("", "."):
        return ".", "no_data"
    return ("0", "ref_block") if int(dp) >= DEPTH_MIN else (".", "depth_floor")


def _records(dense: Path) -> Iterator[list[str]]:
    with gzip.open(dense, "rt") as handle:
        for line in handle:
            yield line.rstrip("\n").split("\t")


def _entry(sample: str, at: dict[str, int]) -> tuple[str, str]:
    fields = sample.split(":")

    def get(name: str) -> str:
        i = at.get(name)
        return fields[i] if i is not None and i < len(fields) else "."

    return mt_call(get("GT"), get("AD"), get("DP"))


class _Tally:
    """What `write_mt_calls` counts as it goes: each class, the records, and which samples have
    had any call."""

    def __init__(self) -> None:
        self.entries: Counter[str] = Counter()
        self.samples: list[str] = []
        self.called_any: list[bool] = []
        self.records = 0

    def header(self, fields: list[str], vcf: IO[str]) -> None:
        self.samples = fields[9:]
        self.called_any = [False] * len(self.samples)
        vcf.write("##fileformat=VCFv4.2\n##contig=<ID=chrM,length=16569>\n")
        vcf.write('##FORMAT=<ID=GT,Number=1,Type=String,Description="Hard call">\n')
        vcf.write("\t".join(fields) + "\n")

    def record(self, fields: list[str], vcf: IO[str]) -> None:
        at = {name: i for i, name in enumerate(fields[8].split(":"))}
        called = [_entry(s, at) for s in fields[9:]]
        self.entries.update(klass for _, klass in called)
        pairs = zip(self.called_any, called, strict=True)
        self.called_any = [a or c != "." for a, (c, _) in pairs]
        vcf.write("\t".join([*fields[:5], ".", ".", ".", "GT", *(c for c, _ in called)]) + "\n")
        self.records += 1

    def uncalled(self) -> list[str]:
        return [s for s, a in zip(self.samples, self.called_any, strict=True) if not a]


def write_mt_calls(dense: Path, out: Path) -> dict[str, object]:
    """`dense`'s entries called by `mt_call`, as a haploid VCF at `out` (GT only), and the counts
    of each class, written to `<out>.counts.json` and returned."""
    tally = _Tally()
    with gzip.open(out, "wt") as vcf:
        for fields in _records(dense):
            if fields[0] == "#CHROM":
                tally.header(fields, vcf)
            elif not fields[0].startswith("##"):
                tally.record(fields, vcf)
    counts: dict[str, object] = {
        "source": str(dense),
        "source_sha256": sha256(dense),
        "rule": {
            "alt_fraction_min": ALT_FRACTION_MIN,
            "ref_fraction_max": REF_FRACTION_MAX,
            "depth_min": DEPTH_MIN,
            "ruled": "fractions: owner ruling D2; depth floor: taken by the orchestrator, the "
            "owner may veto (ADR 0109, decision 12)",
        },
        "records": tally.records,
        "samples": len(tally.samples),
        # A sample with no call at any record: `--geno 0` over a keep file holding one drops
        # every MT variant (#519 stage 3 measured 949 such samples, 828 of them HGDP).
        "samples_without_any_call": tally.uncalled(),
        "entries": dict(sorted(tally.entries.items())),
        "calls_dropped_by_the_depth_floor": tally.entries["depth_floor"],
    }
    Path(f"{out}.counts.json").write_text(json.dumps(counts, indent=1) + "\n")
    return counts


# ------------------------------------------------------------------------------ convert


def source(chrom: str) -> Path:
    """Y's VCF, or MT's hard calls, which must be there."""
    path = root("OPENGWASDB_LD_REFERENCE") / (Y_VCF if chrom == "Y" else MT_CALLS)
    if not path.exists():
        raise SystemExit(f"{path}: missing" + ("; write it with mt-calls" if chrom == "MT" else ""))
    return path


def first_pass(chrom: str, panel: str, out: Path) -> tuple[list[str], Path, Path | None]:
    """The first plink2 command (every variant, to `<out>.all`), its keep file and sex file."""
    everything = Path(f"{out}.all")
    if chrom == "MT":
        keep = keep_file(panel)
        return conversion_args(source(chrom), keep, everything), keep, None
    keep, sex = males_keep_file(panel), root("OPENGWASDB_LD_KEEP") / SEX_NAME
    for needed in (keep, sex):
        if not needed.exists():
            raise SystemExit(f"{needed}: missing; write it with males-keep / make_sex_file.py")
    args = conversion_args(source(chrom), keep, everything, sex)
    return [*args, "--set-invalid-haploid-missing"], keep, sex


def complete_args(out: Path) -> list[str]:
    """The second plink2 command: `<out>.all`'s complete variants only, to `out`."""
    return [
        "--pfile",
        f"{out}.all",
        "--geno",
        "0",
        "--make-pgen",
        "pvar-cols=filter",
        "--out",
        str(out),
    ]


def variant_ids(pvar: Path) -> list[str]:
    return [
        line.split("\t")[2]
        for line in pvar.read_text().splitlines()
        if line and not line.startswith("#")
    ]


def record_dropped(chrom: str, out: Path) -> dict[str, object]:
    """The variants `--geno 0` dropped, by ID, and their count, at `<out>.dropped.json`."""
    before = variant_ids(Path(f"{out}.all.pvar"))
    kept = set(variant_ids(Path(f"{out}.pvar")))
    dropped = [v for v in before if v not in kept]
    record: dict[str, object] = {
        "chromosome": chrom,
        "filter": COMPLETE,
        "variants_before": len(before),
        "variants_kept": len(kept),
        "variants_dropped": len(dropped),
        "dropped": dropped,
    }
    Path(f"{out}.dropped.json").write_text(json.dumps(record, indent=1) + "\n")
    return record


def convert_one(plink2: Path, panel: str, chrom: str, threads: int, memory_mb: int) -> str:
    out = prefix(panel, chrom)
    first, keep, sex = first_pass(chrom, panel, out)
    second = complete_args(out)
    inputs = conversion_inputs(plink2, first, source(chrom), keep)
    inputs["complete"] = " ".join(second)
    if sex is not None:
        inputs["sex"] = sha256(sex)
    name = f"{panel} chr{chrom}"
    current = [*fileset_files(out), Path(f"{out}.dropped.json")]
    if stamp_matches(out, inputs) and all(p.exists() for p in current):
        return f"{name}: skipped, stamp matches"
    Path(f"{out}.stamp.json").unlink(missing_ok=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    timing = root("OPENGWASDB_LD_SCRATCH") / "convert.log"
    log = root("OPENGWASDB_LD_SCRATCH") / "convert" / f"{panel}.chr{chrom}.log"
    log_line(timing, f"{name} start {uptime()}")
    try:
        run_plink2(plink2, first, log, threads, memory_mb)
        run_plink2(plink2, second, log, threads, memory_mb)
    finally:
        log_line(timing, f"{name} end {uptime()}")
    check_fileset(name, out, keep)
    dropped = record_dropped(chrom, out)
    for path in fileset_files(Path(f"{out}.all")):
        path.unlink(missing_ok=True)
    write_stamp(out, inputs)
    return (
        f"{name}: converted, {len(keep_iids(keep))} samples, "
        f"{dropped['variants_kept']} variants kept, {dropped['variants_dropped']} dropped"
    )


def convert(panels: list[str], chroms: list[str], jobs: int, threads: int, memory_mb: int) -> None:
    if not 1 <= jobs <= MAX_CONVERSIONS:
        raise SystemExit(f"--jobs must be 1 to {MAX_CONVERSIONS} (the node is shared)")
    plink2 = tool("plink2")
    work = [(p, c) for p in panels for c in chroms]
    run_all(work, lambda w: convert_one(plink2, *w, threads, memory_mb), jobs)


def parse(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    sub = parser.add_subparsers(dest="command", required=True)
    males = sub.add_parser("males-keep")
    males.add_argument("--panel", action="append", choices=PANELS, help="default: all five")
    calls = sub.add_parser("mt-calls")
    calls.add_argument("--dense", type=Path, help=f"default: $OPENGWASDB_LD_REFERENCE/{MT_DENSE}")
    calls.add_argument("--out", type=Path, help=f"default: $OPENGWASDB_LD_REFERENCE/{MT_CALLS}")
    one = sub.add_parser("convert")
    one.add_argument("--panel", action="append", choices=PANELS, help="default: all five")
    one.add_argument("--chrom", action="append", choices=CHROMS, help="default: Y and MT")
    one.add_argument("--jobs", type=int, default=2)
    one.add_argument("--threads", type=int, default=CONVERT_THREADS)
    one.add_argument("--memory", type=int, default=CONVERT_MEMORY_MB)
    args = parser.parse_args(argv)
    if args.command != "mt-calls":
        args.panel = list(dict.fromkeys(args.panel or PANELS))
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse(argv)
    if args.command == "males-keep":
        for panel in args.panel:
            print(write_males_keep(panel), flush=True)
    elif args.command == "mt-calls":
        reference = root("OPENGWASDB_LD_REFERENCE")
        counts = write_mt_calls(
            args.dense or reference / MT_DENSE, args.out or reference / MT_CALLS
        )
        print(json.dumps(counts["entries"]), flush=True)
    else:
        chroms = list(dict.fromkeys(args.chrom or CHROMS))
        convert(args.panel, chroms, args.jobs, args.threads, args.memory)


if __name__ == "__main__":
    main(sys.argv[1:])
