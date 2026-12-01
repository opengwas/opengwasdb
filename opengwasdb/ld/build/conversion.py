"""Converting a VCF or BCF to a pgen fileset with plink2 (build-inputs §3), and its stamp.

The one owner of build-inputs §3's command (`conversion_args`) and of how a conversion runs and is
reused: `run_plink2` runs plink2 with its threads and memory and keeps its log, and a fileset is
current only when the stamp beside it (`<prefix>.stamp.json`) records today's command, source
checksum, keep file and plink2 version (`conversion_inputs`, `stamp_matches`). These moved here
from `scripts/ld/test_panel/tools.py` (#519), so that the package's Y and MT conversion
(`opengwasdb.ld.build.haploid`) and the recipe scripts run the same command; the scripts import
them from here.

plink2 is a program on the host, not a Python dependency: a caller names its binary.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from opengwasdb.ld.build.inputs import Samples, psam_iids
from opengwasdb.ld.build.record import sha256

#: plink2's shorthand for hg38's PARs (`--split-par`), the bounds `--merge-par` undoes: the
#: engine's `X_PARS` (`opengwasdb.variants.ploidy`; `tests/ld/test_x_conversion.py`).
SPLIT_PAR: Final = "hg38"


class ToolFailed(RuntimeError):
    """plink2 (or another program a conversion runs) exited non-zero, or would not say its
    version; the message carries the command and the end of its stderr."""


@dataclass(frozen=True)
class Plink2:
    """The plink2 binary a conversion runs, with its thread and memory bounds (the node is
    shared, so neither is left to plink2's own default of every core)."""

    binary: Path
    threads: int
    memory_mb: int

    def run(self, args: list[str], log: Path) -> str:
        return run_plink2(self.binary, args, log, self.threads, self.memory_mb)


def conversion_args(
    source: str | Path,
    keep: Path | None,
    out: Path,
    sex: Path | None = None,
    *,
    split_par: bool = False,
) -> list[str]:
    """The VCF/BCF-to-pgen conversion `docs/spec/build-inputs.md` §3 documents, for hard calls.

    - `--bcf` for a `.bcf`, else `--vcf`; no `dosage=`, because the HGDP+1kGP callsets carry GT
      only, so the pgen holds hard calls.
    - `--keep` is optional: a fileset may hold more samples than one panel.
    - `--max-alleles 2` drops a record that is still multi-allelic; these sources are split.
    - `--set-all-var-ids @:#:$r:$a` names every variant `chrom:pos:REF:ALT`: v2's ID column is
      `.`, and plink2's own outputs (pruning lists, clumps) name variants by ID. A REF or ALT
      over 1,000 bases stops the conversion rather than truncating an ID into a duplicate.
    - `pvar-cols=filter` writes CHROM, POS, ID, REF, ALT and always FILTER, even when every
      value is `.` (v2's are). A build that requires PASS refuses a pvar without the column, so
      it must be there to say the source had nothing to filter. No INFO: the builder reads none
      from a sequenced panel, and gnomAD's runs to several kB a record.
    - `--update-sex`, for X and Y (ADR 0109): the build counts a male's one copy, so it needs
      every kept sample's sex in the psam.
    - `--split-par hg38`, X's first step only (`split_par`, `x_steps`): plink2 refuses a chrX
      source holding PAR variants without it.
    """
    flag = "--bcf" if str(source).endswith(".bcf") else "--vcf"
    keep_args = ["--keep", str(keep)] if keep is not None else []
    sex_args = ["--update-sex", str(sex)] if sex is not None else []
    split_args = ["--split-par", SPLIT_PAR] if split_par else []
    return [
        flag,
        str(source),
        *keep_args,
        *sex_args,
        *split_args,
        "--max-alleles",
        "2",
        "--set-all-var-ids",
        "@:#:$r:$a",
        "--new-id-max-allele-len",
        "1000",
        "--make-pgen",
        "pvar-cols=filter",
        "--out",
        str(out),
    ]


#: What X's conversion does with a male's heterozygous call outside the PARs, recorded beside the
#: fileset (`x_male_het_record`): the site is dropped (ADR 0109, owner ruling 1 Dec 2026).
X_MALE_HET_RULE: Final = (
    "a non-PAR X variant with a heterozygous male among the kept samples is dropped "
    "(ADR 0109, owner ruling 1 Dec 2026)"
)


def x_steps(source: str | Path, keep: Path, out: Path, sex: Path) -> list[list[str]]:
    """X's three plink2 steps (ADR 0109 D3; build-inputs §3): convert with the PARs split off
    (`--split-par hg38`, to `<out>.x1`); set a male's heterozygous call missing while they are
    (`--set-invalid-haploid-missing`, to `<out>.x2`), so only one outside the PARs is; then merge
    the PARs back onto X with their X positions (`--merge-par`, to `out`), leaving out the sites
    `convert_x` found that call at (`<out>.x3.exclude`). The exclusion is in the command, so the
    stamp of an X conversion made before the rule is not today's."""
    split, haploid = _x_part(out, 1), _x_part(out, 2)
    repack = ["--make-pgen", "pvar-cols=filter", "--out"]
    return [
        conversion_args(source, keep, split, sex, split_par=True),
        ["--pfile", str(split), "--set-invalid-haploid-missing", *repack, str(haploid)],
        [
            "--pfile",
            str(haploid),
            "--exclude",
            str(_x_part(out, 3).with_suffix(".x3.exclude")),
            "--merge-par",
            *repack,
            str(out),
        ],
    ]


def x_male_het_record(out: Path) -> Path:
    """Where X's conversion records the sites it dropped, beside the fileset at `out`."""
    return out.with_name(f"{out.name}.x-male-het.json")


def convert_x(
    plink2: Plink2, source: Path, keep: Path, out: Path, sex: Path, log: Path
) -> dict[str, Any]:
    """X to the fileset at `out` by `x_steps`, each step's log beside `log` (`.1`, `.2`, `.3`).

    A non-PAR variant at which a kept male is heterozygous is dropped, not filled: the sites are
    the ones `--set-invalid-haploid-missing` made newly missing, and the sites and the males
    that caused them are written to `x_male_het_record(out)` and returned (`dropped`, `sites`).
    A call missing in the source stays missing. The intermediate filesets are removed, whether
    or not a step failed."""
    out.parent.mkdir(parents=True, exist_ok=True)
    split, haploid = _x_part(out, 1), _x_part(out, 2)
    first, second, third = x_steps(source, keep, out, sex)
    try:
        plink2.run(first, _step_log(log, "1"))
        plink2.run(second, _step_log(log, "2"))
        sites = _male_het_sites(plink2, split, haploid, log)
        _x_part(out, 3).with_suffix(".x3.exclude").write_text("".join(f"{i}\n" for i in sites))
        plink2.run(third, _step_log(log, "3"))
        record = {
            "chromosome": "X",
            "rule": X_MALE_HET_RULE,
            "dropped": len(sites),
            "sites": [{"id": i, "iids": iids} for i, iids in sites.items()],
            "samples_sha256": Samples(tuple(psam_iids(Path(f"{out}.psam"), out.name))).sha256(),
        }
        x_male_het_record(out).write_text(json.dumps(record, indent=1) + "\n")
        return record
    finally:
        for leftover in out.parent.glob(f"{out.name}.x?.*"):
            leftover.unlink()


def _step_log(log: Path, step: str) -> Path:
    return log.with_name(f"{log.stem}.{step}{log.suffix}")


def _x_part(out: Path, step: int) -> Path:
    return out.with_name(f"{out.name}.x{step}")


def _vmiss(plink2: Plink2, pfile: Path, log: Path, step: str) -> dict[str, int]:
    """Each variant's missing-call count in `pfile`, by ID, from plink2's `--missing`."""
    miss = pfile.with_name(f"{pfile.name}.miss")
    plink2.run(
        ["--pfile", str(pfile), "--missing", "variant-only", "--out", str(miss)],
        _step_log(log, step),
    )
    lines = Path(f"{miss}.vmiss").read_text().splitlines()
    header = lines[0].lstrip("#").split()
    id_at, count_at = header.index("ID"), header.index("MISSING_CT")
    return {row.split()[id_at]: int(row.split()[count_at]) for row in lines[1:]}


def _male_het_sites(plink2: Plink2, split: Path, haploid: Path, log: Path) -> dict[str, list[str]]:
    """The variants `--set-invalid-haploid-missing` newly made missing a call at (`haploid`
    against `split`, which it was made from), each with the males heterozygous there in `split`,
    in the pvar's order. One no male is heterozygous at is a contradiction and stops."""
    before = _vmiss(plink2, split, log, "2a")
    after = _vmiss(plink2, haploid, log, "2b")
    if set(before) != set(after):
        raise ToolFailed(f"{haploid}: not the variants of {split} after setting calls missing")
    sites = [i for i, missing in after.items() if missing > before[i]]
    found = _males_at(plink2, split, sites, log) if sites else {}
    nobody = [site for site, iids in found.items() if not iids]
    if nobody:
        raise ToolFailed(
            f"{haploid}: no heterozygous male at {len(nobody)} dropped sites: {nobody[:5]}"
        )
    return found


def _males_at(plink2: Plink2, split: Path, sites: list[str], log: Path) -> dict[str, list[str]]:
    """The IIDs of the males heterozygous (plink2's `--export A` dosage 1) at each of `sites`."""
    listed, het = split.with_name(f"{split.name}.sites"), split.with_name(f"{split.name}.het")
    listed.write_text("".join(f"{i}\n" for i in sites))
    plink2.run(
        ["--pfile", str(split), "--keep-males", "--extract", str(listed), "--export", "A"]
        + ["--out", str(het)],
        _step_log(log, "2c"),
    )
    rows = [line.split() for line in Path(f"{het}.raw").read_text().splitlines()]
    if len(rows[0]) != 6 + len(sites):
        raise ToolFailed(f"{het}.raw: {len(rows[0]) - 6} variants, not the {len(sites)} dropped")
    return {site: [r[1] for r in rows[1:] if r[6 + at] == "1"] for at, site in enumerate(sites)}


def run(cmd: list[str], log: Path) -> str:
    """Run `cmd`, writing it and its output to `log`; a non-zero exit raises `ToolFailed`."""
    log.parent.mkdir(parents=True, exist_ok=True)
    done = subprocess.run(cmd, capture_output=True, text=True, check=False)
    log.write_text(" ".join(cmd) + "\n\n" + done.stdout + done.stderr)
    if done.returncode != 0:
        raise ToolFailed(f"failed ({done.returncode}): {' '.join(cmd)}\n{done.stderr[-2000:]}")
    return done.stdout


def run_plink2(binary: Path, args: list[str], log: Path, threads: int, memory_mb: int) -> str:
    return run([str(binary), *args, "--threads", str(threads), "--memory", str(memory_mb)], log)


def version(binary: Path) -> str:
    out = subprocess.run([str(binary), "--version"], capture_output=True, text=True, check=False)
    text = (out.stdout or out.stderr).strip()
    if out.returncode != 0 or not text:
        raise ToolFailed(f"{binary} --version failed ({out.returncode}): {out.stderr[-500:]}")
    return text.splitlines()[0].strip()


def source_checksum(path: Path) -> str:
    """A downloaded source's verified checksum (ADR 0088's `.complete`, JSON with its crc32c), or
    else its SHA-256. Another download's `.complete` (gnomAD's chrY VCF has a text one) records no
    checksum, so the file is hashed."""
    complete = Path(f"{path}.complete")
    recorded = _crc32c(complete) if complete.exists() else None
    return f"crc32c:{recorded}" if recorded is not None else "sha256:" + sha256(path)


def _crc32c(complete: Path) -> str | None:
    try:
        found = json.loads(complete.read_text())
    except json.JSONDecodeError:
        return None
    return str(found["crc32c"]) if isinstance(found, dict) and "crc32c" in found else None


def conversion_inputs(
    binary: Path, args: list[str], source: Path, keep: Path | None
) -> dict[str, str]:
    """What a conversion's output depends on: the command, the source, the samples, plink2."""
    return {
        "command": " ".join(args),
        "source": source_checksum(source),
        "keep": sha256(keep) if keep is not None else "",
        "plink2": version(binary),
    }


def stamp_matches(target: Path, inputs: dict[str, str]) -> bool:
    """A cached `target` is reused only when the inputs recorded beside it are today's."""
    stamp = Path(f"{target}.stamp.json")
    return stamp.exists() and json.loads(stamp.read_text()) == inputs


def write_stamp(target: Path, inputs: dict[str, str]) -> None:
    Path(f"{target}.stamp.json").write_text(json.dumps(inputs, indent=1, sort_keys=True) + "\n")
