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
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Final, NamedTuple

import numpy as np

from opengwasdb.ld.build.inputs import Samples, psam_iids
from opengwasdb.ld.build.record import sha256, x_drops_record, x_duplicates_record
from opengwasdb.variants.ploidy import Zone, zones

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
    rm_dup: bool = False,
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
    - `--rm-dup exclude-mismatch list`, X's first step only (`rm_dup`, `x_steps`): a record
      repeated by ID is kept once when every copy is identical and every copy goes when any
      differs (ADR 0109, owner ruling 3 Dec 2026); plink2 lists the IDs in `<out>.rmdup.list`.
    """
    flag = "--bcf" if str(source).endswith(".bcf") else "--vcf"
    keep_args = ["--keep", str(keep)] if keep is not None else []
    sex_args = ["--update-sex", str(sex)] if sex is not None else []
    split_args = ["--split-par", SPLIT_PAR] if split_par else []
    dup_args = ["--rm-dup", "exclude-mismatch", "list"] if rm_dup else []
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
        *dup_args,
        "--new-id-max-allele-len",
        "1000",
        "--make-pgen",
        "pvar-cols=filter",
        "--out",
        str(out),
    ]


#: What X's conversion does with a male's heterozygous call outside the PARs, recorded beside the
#: fileset (`record.x_drops_record`): the site is dropped (ADR 0109, owner ruling 1 Dec 2026).
X_MALE_HET_RULE: Final = (
    "a non-PAR X variant with a heterozygous male among the kept samples is dropped "
    "(ADR 0109, owner ruling 1 Dec 2026)"
)


#: What X's conversion does with a record repeated by CPRA ID, recorded beside the fileset
#: (`record.x_duplicates_record`; ADR 0109, owner ruling 3 Dec 2026).
X_DUPLICATE_RULE: Final = (
    "a record duplicated by ID is kept once when every copy is identical, and every copy is "
    "dropped when any differs (ADR 0109, owner ruling 3 Dec 2026)"
)


def x_steps(source: str | Path, keep: Path, out: Path, sex: Path) -> list[list[str]]:
    """X's three plink2 steps (ADR 0109 D3; build-inputs §3): convert with the PARs split off
    (`--split-par hg38`, to `<out>.x1`) and a duplicated record kept once or dropped
    (`--rm-dup exclude-mismatch list`); set a male's heterozygous call missing while they are
    (`--set-invalid-haploid-missing`, to `<out>.x2`), so only one outside them is; then merge
    the PARs back onto X with their X positions (`--merge-par`, to `out`), leaving out the sites
    `convert_x` found a heterozygous male at (`x_exclude_path`). The exclusion is in the command,
    so the stamp of an X conversion made before either rule is not today's."""
    split, haploid = _x_part(out, 1), _x_part(out, 2)
    repack = ["--make-pgen", "pvar-cols=filter", "--out"]
    return [
        conversion_args(source, keep, split, sex, split_par=True, rm_dup=True),
        ["--pfile", str(split), "--set-invalid-haploid-missing", *repack, str(haploid)],
        [
            *["--pfile", str(haploid), "--exclude", str(x_exclude_path(out)), "--merge-par"],
            *repack,
            str(out),
        ],
    ]


def x_exclude_path(out: Path) -> Path:
    """The IDs `convert_x` leaves out of X's last step: the one owner of this path, for the
    command (`x_steps`) and for the file written."""
    return out.with_name(f"{out.name}.x3.exclude")


def convert_x(plink2: Plink2, source: Path, keep: Path, out: Path, sex: Path, log: Path) -> None:
    """X to the fileset at `out` by `x_steps`, each step's log beside `log` (`.1`, `.2`, `.3`).

    A non-PAR variant at which a kept male is heterozygous is dropped, not filled. Non-PAR is the
    engine's (`opengwasdb.variants.ploidy`), not plink2's split: the sites are those
    `--set-invalid-haploid-missing` made newly missing, and the heterozygous males at the bases
    plink2's split calls PAR but the engine does not (X:1-10,000 and from X:156,030,896). The
    sites and the males that caused them are written to `record.x_drops_record` beside the
    fileset. A call missing in the source stays missing. Only this conversion's own intermediate
    files are removed, whether or not a step failed."""
    out.parent.mkdir(parents=True, exist_ok=True)
    record_path = x_drops_record(Path(f"{out}.pgen"))
    record_path.unlink(missing_ok=True)
    x_duplicates_record(Path(f"{out}.pgen")).unlink(missing_ok=True)
    first, second, third = x_steps(source, keep, out, sex)
    try:
        plink2.run(first, _step_log(log, "1"))
        _write_duplicates(out, _step_log(log, "1"))
        plink2.run(second, _step_log(log, "2"))
        sites = _male_het_sites(plink2, _x_part(out, 1), _x_part(out, 2), log)
        x_exclude_path(out).write_text("".join(f"{i}\n" for i, _ in sites))
        plink2.run(third, _step_log(log, "3"))
        record = {
            "chromosome": "X",
            "rule": X_MALE_HET_RULE,
            "dropped": len(sites),
            "sites": [{"id": i, "iids": iids} for i, iids in sites],
            "samples_sha256": Samples(tuple(psam_iids(Path(f"{out}.psam"), out.name))).sha256(),
        }
        record_path.write_text(json.dumps(record, indent=1) + "\n")
    finally:
        for leftover in _scratch(out):
            leftover.unlink(missing_ok=True)


#: What plink2 says when `--rm-dup` found nothing to list: it then writes no list file.
_NO_DUPLICATES: Final = "Skipping --rm-dup since no duplicate IDs are present"


def _write_duplicates(out: Path, step_log: Path) -> None:
    """The duplicated IDs plink2's `--rm-dup exclude-mismatch list` found in step 1, beside the
    fileset: an ID still in step 1's pvar was kept once (its copies were identical), one gone
    had a differing copy and every copy went. plink2 writes no list when there are none, and says
    so in `step_log`; a missing list without that sentence stops, since it would read as none."""
    split = _x_part(out, 1)
    listed = _listed_duplicates(split.with_name(f"{split.name}.rmdup.list"), step_log)
    present = {r.id for r in _pvar_records(Path(f"{split}.pvar"))}
    kept = sorted(i for i in listed if i in present)
    gone = sorted(i for i in listed if i not in present)
    record = {
        "chromosome": "X",
        "rule": X_DUPLICATE_RULE,
        "kept_once": len(kept),
        "dropped": len(gone),
        "kept_once_ids": kept,
        "dropped_ids": gone,
    }
    x_duplicates_record(Path(f"{out}.pgen")).write_text(json.dumps(record, indent=1) + "\n")


def _listed_duplicates(listing: Path, step_log: Path) -> list[str]:
    if listing.is_file():
        return [line for line in listing.read_text().splitlines() if line]
    if _NO_DUPLICATES in step_log.read_text():
        return []
    raise ToolFailed(f"{listing} was not written and {step_log} does not say none were found")


def _step_log(log: Path, step: str) -> Path:
    return log.with_name(f"{log.stem}.{step}{log.suffix}")


def _x_part(out: Path, step: int) -> Path:
    return out.with_name(f"{out.name}.x{step}")


def _scratch(out: Path) -> list[Path]:
    """Every intermediate file `convert_x` makes, by name: the two filesets, their `--missing`
    reports and logs, the heterozygote export and its lists, and the exclusion list."""
    split, haploid = _x_part(out, 1), _x_part(out, 2)
    suffixes = (".pgen", ".pvar", ".psam", ".log", ".miss.vmiss", ".miss.log")
    named = [Path(f"{part}{suffix}") for part in (split, haploid) for suffix in suffixes]
    named += [Path(f"{split}{suffix}") for suffix in (".sites", ".het.raw", ".het.log")]
    named.append(Path(f"{split}.rmdup.list"))
    return [*named, x_exclude_path(out)]


class _Record(NamedTuple):
    """One pvar record, by its row."""

    chrom: str
    pos: int
    id: str


def _pvar_records(pvar: Path) -> list[_Record]:
    """The pvar's records in row order: a repeated ID is allowed (build-inputs §2), so a record
    is its row, never its ID."""
    rows = (line.split("\t") for line in pvar.read_text().splitlines() if not line.startswith("#"))
    return [_Record(row[0], int(row[1]), row[2]) for row in rows]


def _vmiss(plink2: Plink2, pfile: Path, log: Path, step: str) -> list[int]:
    """Each record's missing-call count in `pfile`, in its row order, from plink2's `--missing`.
    The report must cover the fileset's every record and name its IDs in its order: a header-only
    or short report would read as no missing call at all."""
    miss = pfile.with_name(f"{pfile.name}.miss")
    plink2.run(
        ["--pfile", str(pfile), "--missing", "variant-only", "--out", str(miss)],
        _step_log(log, step),
    )
    lines = Path(f"{miss}.vmiss").read_text().splitlines()
    header = lines[0].lstrip("#").split()
    id_at, count_at = header.index("ID"), header.index("MISSING_CT")
    rows = [line.split() for line in lines[1:]]
    ids = [r.id for r in _pvar_records(Path(f"{pfile}.pvar"))]
    if len(rows) != len(ids):
        raise ToolFailed(f"{miss}.vmiss covers {len(rows)} of {len(ids)} variants of {pfile}")
    if [row[id_at] for row in rows] != ids:
        raise ToolFailed(f"{miss}.vmiss names other variants, or in another order, than {pfile}")
    return [int(row[count_at]) for row in rows]


def _male_het_sites(
    plink2: Plink2, split: Path, haploid: Path, log: Path
) -> list[tuple[str, list[str]]]:
    """The records `convert_x` drops, in row order, each as (ID, the males heterozygous there in
    `split`): those `--set-invalid-haploid-missing` newly made missing a call at (`haploid`
    against `split`, which it was made from), and those outside the engine's PARs that plink2's
    split holds in one (`_edge_records`) with a heterozygous male. A record the missing count
    flags that no male is heterozygous at is a contradiction and stops; so does a dropped ID that
    other records share, since the exclusion is by ID."""
    records = _pvar_records(split.with_name(f"{split.name}.pvar"))
    before = _vmiss(plink2, split, log, "2a")
    after = _vmiss(plink2, haploid, log, "2b")
    flagged = [i for i in range(len(records)) if after[i] > before[i]]
    candidates = sorted({*flagged, *_edge_records(records)})
    found = _males_at(plink2, split, records, candidates, log) if candidates else {}
    _refuse_unexplained(records, flagged, found, haploid)
    dropped = [i for i in candidates if found[i]]
    _refuse_shared_ids(records, dropped, split)
    return [(records[i].id, found[i]) for i in dropped]


def _refuse_unexplained(
    records: list[_Record], flagged: list[int], found: dict[int, list[str]], haploid: Path
) -> None:
    nobody = [records[i].id for i in flagged if not found[i]]
    if nobody:
        raise ToolFailed(f"{haploid}: no heterozygous male at {len(nobody)} dropped: {nobody[:5]}")


def _edge_records(records: list[_Record]) -> list[int]:
    """The rows plink2's `--split-par hg38` holds in a PAR but the engine's PAR bounds
    (`opengwasdb.variants.ploidy.X_PARS`, ADR 0109) do not: X:1-10,000 and from X:156,030,896,
    where a male's heterozygote is not set missing and so is not found by the missing count."""
    labelled = [i for i, r in enumerate(records) if r.chrom != "X"]
    zone = zones("X", np.array([records[i].pos for i in labelled], dtype=np.int64))
    return [i for i, z in zip(labelled, zone, strict=True) if z == Zone.X_HEMIZYGOUS]


def _refuse_shared_ids(records: list[_Record], dropped: list[int], split: Path) -> None:
    """The last step leaves out IDs, so a dropped record whose ID another record also has, one
    with no heterozygous male, would take that record with it: refused, naming the ID."""
    total = Counter(r.id for r in records)
    going = Counter(records[i].id for i in dropped)
    shared = sorted(i for i, n in going.items() if n != total[i])
    if shared:
        raise ToolFailed(
            f"{split}: {shared[0]} is the ID of {total[shared[0]]} records and only "
            f"{going[shared[0]]} has a heterozygous male: a drop by ID would take a clean record "
            f"with it ({len(shared)} such IDs)"
        )


def _males_at(
    plink2: Plink2, split: Path, records: list[_Record], rows: list[int], log: Path
) -> dict[int, list[str]]:
    """The IIDs of the males heterozygous (plink2's `--export A` dosage 1) at each of `rows`.
    The export holds every record with one of their IDs, in pvar order: its columns are matched
    to rows by position, not by name."""
    wanted = {records[i].id for i in rows}
    listed, het = split.with_name(f"{split.name}.sites"), split.with_name(f"{split.name}.het")
    listed.write_text("".join(f"{i}\n" for i in sorted(wanted)))
    plink2.run(
        ["--pfile", str(split), "--keep-males", "--extract", str(listed), "--export", "A"]
        + ["--out", str(het)],
        _step_log(log, "2c"),
    )
    held = [i for i, r in enumerate(records) if r.id in wanted]
    return _het_iids(Path(f"{het}.raw"), held, rows)


def _het_iids(raw: Path, held: list[int], rows: list[int]) -> dict[int, list[str]]:
    """`--export A`'s heterozygous (dosage 1) IIDs at `rows`, whose columns are `held`'s."""
    lines = [line.split() for line in raw.read_text().splitlines()]
    if len(lines[0]) != 6 + len(held):
        raise ToolFailed(f"{raw}: {len(lines[0]) - 6} variants, not the {len(held)} asked for")
    column = {row: 6 + at for at, row in enumerate(held)}
    return {i: [r[1] for r in lines[1:] if r[column[i]] == "1"] for i in rows}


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
