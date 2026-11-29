"""MT's haploid hard calls from the sparse MatrixTable's reads (ADR 0109, decision 12; #519).

`opengwasdb ld mt-calls` runs it on the dense chrM VCF `scripts/ld/export_mt_dense_vcf.py` writes
(Hail) from gnomAD v3.1.2's HGDP+1kGP sparse MatrixTable (owner ruling: MT from the sparse
table). Each entry is called haploid: ALT where the alt-read fraction is ≥ 0.95, REF where it is
≤ 0.05 (owner ruling D2), at depth ≥ 10 (taken by the orchestrator; the owner may veto); a
reference block of depth ≥ 10 is REF; a heteroplasmic entry, one below the depth floor and one
with no reads are missing. Nothing is filled in.

The counts of each class, and the samples with no call at any record (`samples_without_any_call`,
which MT's keep leaves out: `opengwasdb.ld.build.haploid`), go to `<out>.counts.json`. This moved
here from `scripts/ld/convert_y_mt.py` (#519), so that its writer and its reader are one module's.
"""

from __future__ import annotations

import gzip
import io
import json
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import IO, Final

from ogquery.ld.format import InputError

from opengwasdb.ld.build.record import sha256

#: The MT hard-call rule (ADR 0109, decision 12).
_ALT_FRACTION_MIN: Final = 0.95
_REF_FRACTION_MAX: Final = 0.05
_DEPTH_MIN: Final = 10
#: The counts' key naming the samples with no call at any record.
UNCOVERED: Final = "samples_without_any_call"


def counts_path(calls: Path) -> Path:
    """Where `write_mt_calls` records the counts of the calls at `calls`."""
    return Path(f"{calls}.counts.json")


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
    if _REF_FRACTION_MAX < fraction < _ALT_FRACTION_MIN:
        return ".", "heteroplasmic"
    if depth < _DEPTH_MIN:
        return ".", "depth_floor"
    return ("1", "alt") if fraction >= _ALT_FRACTION_MIN else ("0", "ref")


def _by_block(gt: str, dp: str) -> tuple[str, str]:
    """A reference block's entry: hom-REF with its block's depth."""
    if set(gt.replace("|", "/").split("/")) != {"0"} or dp in ("", "."):
        return ".", "no_data"
    return ("0", "ref_block") if int(dp) >= _DEPTH_MIN else (".", "depth_floor")


def _records(dense: Path) -> Iterator[list[str]]:
    with gzip.open(dense, "rt") as handle:
        for line in handle:
            yield line.rstrip("\n").split("\t")


#: The FORMAT keys a dense entry is called from; a record lacking one is refused.
_FORMAT_KEYS: Final = ("GT", "AD", "DP")


def _format(fields: list[str]) -> dict[str, int]:
    """Each FORMAT key's index in the record's entries, refused unless it names GT, AD and DP:
    without AD every entry would read as a reference block, and without DP every block as
    `no_data`, silently."""
    at = {name: i for i, name in enumerate(fields[8].split(":"))}
    for key in _FORMAT_KEYS:
        if key not in at:
            raise InputError(
                f"chrM:{fields[1]} {fields[3]}>{fields[4]}: its FORMAT {fields[8]} has no {key}; "
                f"MT's hard calls are made from {', '.join(_FORMAT_KEYS)} (ADR 0109, decision 12)"
            )
    return at


def _entry(sample: str, at: dict[str, int]) -> tuple[str, str]:
    """One entry's call. A trailing value the entry leaves off is missing, as VCF says."""
    fields = sample.split(":")

    def get(name: str) -> str:
        i = at[name]
        return fields[i] if i < len(fields) else "."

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
        at = _format(fields)
        called = [_entry(s, at) for s in fields[9:]]
        self.entries.update(klass for _, klass in called)
        pairs = zip(self.called_any, called, strict=True)
        self.called_any = [a or c != "." for a, (c, _) in pairs]
        vcf.write("\t".join([*fields[:5], ".", ".", ".", "GT", *(c for c, _ in called)]) + "\n")
        self.records += 1

    def uncalled(self) -> list[str]:
        return [s for s, a in zip(self.samples, self.called_any, strict=True) if not a]


@contextmanager
def _deterministic_gzip(out: Path) -> Iterator[IO[str]]:
    """A text gzip at `out` whose header holds mtime 0 and no file name, so the same calls are
    the same bytes: their SHA-256 is MT's conversion's source checksum, and a header with the
    write's time would make every run's calls new (`haploid._stamp`)."""
    with (
        out.open("wb") as raw,
        gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as packed,
        io.TextIOWrapper(packed, encoding="utf-8", newline="") as text,
    ):
        yield text


def write_mt_calls(dense: Path, out: Path) -> dict[str, object]:
    """`dense`'s entries called by `mt_call`, as a haploid VCF at `out` (GT only, the same bytes
    for the same `dense`), and the counts of each class, written to `<out>.counts.json` and
    returned."""
    tally = _Tally()
    with _deterministic_gzip(out) as vcf:
        for fields in _records(dense):
            if fields[0] == "#CHROM":
                tally.header(fields, vcf)
            elif not fields[0].startswith("##"):
                tally.record(fields, vcf)
    counts: dict[str, object] = {
        "source": str(dense),
        "source_sha256": sha256(dense),
        "rule": {
            "alt_fraction_min": _ALT_FRACTION_MIN,
            "ref_fraction_max": _REF_FRACTION_MAX,
            "depth_min": _DEPTH_MIN,
            "ruled": "fractions: owner ruling D2; depth floor: taken by the orchestrator, the "
            "owner may veto (ADR 0109, decision 12)",
        },
        "records": tally.records,
        "samples": len(tally.samples),
        # A sample with no call at any record: `--geno 0` over a keep file holding one drops
        # every MT variant (#519 stage 3 measured 949 such samples, 828 of them HGDP).
        UNCOVERED: tally.uncalled(),
        "entries": dict(sorted(tally.entries.items())),
        "calls_dropped_by_the_depth_floor": tally.entries["depth_floor"],
    }
    counts_path(out).write_text(json.dumps(counts, indent=1) + "\n")
    return counts
