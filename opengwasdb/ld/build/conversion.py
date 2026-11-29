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
from typing import Final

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


def x_steps(source: str | Path, keep: Path, out: Path, sex: Path) -> list[list[str]]:
    """X's three plink2 steps (ADR 0109 D3; build-inputs §3): convert with the PARs split off
    (`--split-par hg38`, to `<out>.x1`); set a male's heterozygous call missing while they are
    (`--set-invalid-haploid-missing`, to `<out>.x2`), so only one outside the PARs is; then merge
    the PARs back onto X with their X positions (`--merge-par`, to `out`)."""
    split, haploid = _x_part(out, 1), _x_part(out, 2)
    repack = ["--make-pgen", "pvar-cols=filter", "--out"]
    return [
        conversion_args(source, keep, split, sex, split_par=True),
        ["--pfile", str(split), "--set-invalid-haploid-missing", *repack, str(haploid)],
        ["--pfile", str(haploid), "--merge-par", *repack, str(out)],
    ]


def convert_x(plink2: Plink2, source: Path, keep: Path, out: Path, sex: Path, log: Path) -> None:
    """X to the fileset at `out` by `x_steps`, each step's log beside `log` (`.1`, `.2`, `.3`).
    The intermediate filesets are removed, whether or not a step failed."""
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        for step, args in enumerate(x_steps(source, keep, out, sex), start=1):
            plink2.run(args, log.with_name(f"{log.stem}.{step}{log.suffix}"))
    finally:
        for part in (_x_part(out, 1), _x_part(out, 2)):
            for suffix in (".pgen", ".pvar", ".psam", ".log"):
                Path(f"{part}{suffix}").unlink(missing_ok=True)


def _x_part(out: Path, step: int) -> Path:
    return out.with_name(f"{out.name}.x{step}")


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
