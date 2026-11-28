"""Measure option C: every ALID `chrom:pos:REF:ALT` on GRCh38, statistics signed for ALT (#517).

The owner's decision of 28 Nov 2026 (issue #517, ADR 0108 as revised) spells every
variant, SNVs included, as its normalised VCF representation on GRCh38 and signs its
statistics for ALT. Today an SNV's alleles are sorted, an indel's reference comes first
(ADR 0079; sorted in the seven converted Stores), and a statistic is signed for the
ALID's first allele, A1. So, on the Stores `measure_indel_normalisation.py` measured,
read through the Variant Table's owner (`iter_variant_records`), every row is put
against the GRCh38 base or span at its position:

- **REF is A1**: the ALID's allele order stands (an indel may still be respelt by left
  alignment, `normalise_indel`), and the row is **re-signed**: its statistics refer to
  A1, which becomes REF, not ALT.
- **REF is A2**: the ALID is **respelt** (its alleles swap), and the row keeps its sign:
  A1 becomes ALT.
- **Strand flip**: neither allele is the genome's, but a reverse complement is. Ruled
  28 Nov: dropped, never complemented, as `allele_not_reference`.
- **Neither**: no allele, nor its reverse complement, is the genome's: dropped the same
  way.
- An equal-length substitution is **trimmed first** (`parsimonious`, ruled 28 Nov), so
  `CC:TC` is classified as the SNV `C:T`.
- A sorted Store's indel may fit **both** readings; the Store does not say which allele
  its source called the reference.
- An indel whose declared reference GRCh38 does not carry is a **REF mismatch**.

Rows are counted in all and, apart, where the Store names a `source_alid` (a row a
source spelt; a blank one is completion's or a conversion's, measure_indel_normalisation
classes them). A re-signed row's cells are counted as variants and the Store's
Analyses (at most variants x Analyses cells); the arrays are not read.

The genome is the derived primary-contig FASTA, written once as one memory-mapped byte
array (`GenomeBytes`, measurement-only: #517's owner does not exist yet). Each Store's
lookup is timed apart from reading its table: the SNV lookup as one array index over
the Store's sites, twice (the first pass faults the map's pages in, the second is
warm), and every indel's left shift through `normalise_indel` over the same memory map.

Processes: the parent and at most 7 pool workers.

Usage:

    pixi run -e dev python benchmarks/measure_ref_alt.py \\
        --source-fasta /data/opengwasdb/work/ogld/scratch/10/downloads/hg38.fa.gz \\
        --work /data/opengwasdb/work/orchestrate/opengwasdb-367/scratch/479 \\
        --store OGS-00013=/data/opengwasdb/stores/OGS-00013/store.opengwasdb ... \\
        --workers 7
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from benchmarks._artifact import artifact_header, labelled_stores, write_artifact
from benchmarks.measure_indel_normalisation import pooled_store_args, prepare_reference
from opengwasdb.ld.build.record import sha256
from opengwasdb.store_reader.analyses import read_analyses
from opengwasdb.variants.fasta_sequence import FastaSequence
from opengwasdb.variants.left_align import (
    ReferenceAlleleMismatch,
    UnreadableReferenceBase,
    normalise_indel,
)
from opengwasdb.variants.legacy_table import iter_variant_records

DEFAULT_OUTPUT = Path("docs/benchmark-output/opengwasdb_517_ref_alt.json")
EXAMPLES = 8
_REVCOMP = str.maketrans("ACGT", "TGCA")


def revcomp(allele: str) -> str:
    return allele.translate(_REVCOMP)[::-1]


# --- the genome, memory-mapped -------------------------------------------------------


@dataclass(frozen=True)
class GenomeBytes:
    """The primary contigs, upper-cased, end to end in one file: measurement-only."""

    path: Path
    offsets: dict[str, int]
    lengths: dict[str, int]
    sequence_digest: str

    def array(self) -> np.memmap:
        return np.memmap(self.path, dtype=np.uint8, mode="r")


class MappedSequence:
    """`ReferenceSequence` over `GenomeBytes`, for `normalise_indel`."""

    def __init__(self, genome: GenomeBytes) -> None:
        self._genome = genome
        self._bytes = genome.array()

    def fetch(self, chrom: str, start: int, end: int) -> str:
        offset, length = self._genome.offsets[chrom], self._genome.lengths[chrom]
        if not 0 <= start <= end <= length:
            raise ValueError(f"{chrom}:{start + 1}-{end} is outside {chrom} ({length})")
        return bytes(self._bytes[offset + start : offset + end]).decode("ascii")

    def digest(self) -> str:
        return self._genome.sequence_digest


def prepare_genome(derived: Path, work: Path) -> GenomeBytes:
    """`derived`'s contigs as one byte file beside it, made once and reused."""
    path = work / "GRCh38.primary.upper.bytes"
    stamp = work / "GRCh38.primary.upper.bytes.json"
    derived_sha = sha256(derived)
    if stamp.exists() and path.exists():
        recorded = json.loads(stamp.read_text())
        if recorded["derived_sha256"] == derived_sha:
            return GenomeBytes(path, recorded["offsets"], recorded["lengths"], recorded["digest"])
    offsets: dict[str, int] = {}
    lengths: dict[str, int] = {}
    with closing(FastaSequence(derived)) as fasta, path.open("wb") as out:
        for contig in fasta.contigs:
            offsets[contig], lengths[contig] = out.tell(), fasta.length(contig)
            for start in range(0, lengths[contig], 1 << 24):
                end = min(start + (1 << 24), lengths[contig])
                out.write(fasta.fetch(contig, start, end).encode("ascii"))
        digest = fasta.digest()
    stamp.write_text(
        json.dumps(
            {
                "derived_sha256": derived_sha,
                "offsets": offsets,
                "lengths": lengths,
                "digest": digest,
            },
            indent=2,
        )
        + "\n"
    )
    return GenomeBytes(path, offsets, lengths, digest)


# --- one Store -----------------------------------------------------------------------


@dataclass
class Rows:
    """A Store's rows by kind: SNVs and substitutions as arrays, indels as tuples."""

    fixed: dict[str, list[Any]] = field(default_factory=lambda: defaultdict(list))
    indels: list[tuple[str, int, str, str, bool]] = field(default_factory=list)
    n_variants: int = 0
    off_primary: int = 0
    unsorted_snvs: int = 0


def read_rows(store: Path, contigs: set[str]) -> Rows:
    rows = Rows()
    for record in iter_variant_records(store / "variants.tsv.gz"):
        rows.n_variants += 1
        a1, a2 = record.effect_allele, record.other_allele
        if record.chromosome not in contigs:
            rows.off_primary += 1
            continue
        named = record.source_alid is not None
        if len(a1) != len(a2):
            rows.indels.append((record.chromosome, record.position, a1, a2, named))
            continue
        rows.unsorted_snvs += len(a1) == 1 and a1 > a2
        pos, a1, a2, kind = parsimonious(record.position, a1, a2)
        for key, value in zip(
            ("chrom", "pos", "a1", "a2", "named", "kind"),
            (record.chromosome, pos, a1, a2, named, kind),
            strict=True,
        ):
            rows.fixed[key].append(value)
    return rows


def parsimonious(pos: int, a1: str, a2: str) -> tuple[int, str, str, str]:
    """An equal-length pair trimmed as VCF's parsimony trims it: shared trailing bases,
    then shared leading ones, so `CC:TC` is the SNV `C:T` (#517's normal form, ruled
    28 Nov). Measurement-only: #517's owner does not exist yet. Returns the kind: `snv`,
    `substitution_snv` (a substitution trimming makes an SNV) or `substitution`."""
    if len(a1) == 1:
        return pos, a1, a2, "snv"
    while len(a1) > 1 and a1[-1] == a2[-1]:
        a1, a2 = a1[:-1], a2[:-1]
    while len(a1) > 1 and a1[0] == a2[0]:
        a1, a2, pos = a1[1:], a2[1:], pos + 1
    return pos, a1, a2, "substitution_snv" if len(a1) == 1 else "substitution"


class Tally:
    def __init__(self) -> None:
        self.counts: dict[str, Counter[str]] = defaultdict(Counter)
        self.examples: dict[str, list[Any]] = defaultdict(list)

    def add(self, kind: str, outcome: str, named: bool, n: int = 1) -> None:
        self.counts[kind][outcome] += n
        if named:
            self.counts[f"{kind}_named"][outcome] += n

    def example(self, key: str, value: Any) -> None:
        if len(self.examples[key]) < EXAMPLES:
            self.examples[key].append(value)


def _outcome(a1: str, a2: str, genome: str) -> str:
    if not set(genome) <= set("ACGT"):
        return "genome_not_acgt"
    if genome == a1:
        return "ref_is_a1"
    if genome == a2:
        return "ref_is_a2"
    if genome in (revcomp(a1), revcomp(a2)):
        return "strand_flip"
    return "neither"


def classify_fixed(rows: Rows, genome: GenomeBytes, tally: Tally) -> tuple[float, float]:
    """SNVs and equal-length substitutions against the genome span. Returns the seconds
    of what a build would do for its SNV sites, one gather from the memory map at
    integer-coded positions (`_gather`): its first pass, which faults the map's pages
    in, and a second, warm one. The rest is this measurement's own."""
    if not rows.fixed["pos"]:
        return 0.0, 0.0
    labels, code = np.unique(np.array(rows.fixed["chrom"], dtype=object), return_inverse=True)
    offset = np.array([genome.offsets[c] for c in labels], dtype=np.int64)
    length = np.array([genome.lengths[c] for c in labels], dtype=np.int64)
    pos = np.array(rows.fixed["pos"], dtype=np.int64)
    width = np.array([len(a) for a in rows.fixed["a1"]], dtype=np.int64)
    inside = pos - 1 + width <= length[code]
    one = np.flatnonzero((width == 1) & inside)
    data = genome.array()
    first, letters = _gather(data, offset, code[one], pos[one])
    warm, _again = _gather(data, offset, code[one], pos[one])
    spans: list[str | None] = [None] * len(pos)
    for i, letter in zip(one.tolist(), letters.tobytes().decode("ascii"), strict=True):
        spans[i] = letter
    for i in np.flatnonzero((width > 1) & inside).tolist():
        start = offset[code[i]] + pos[i] - 1
        spans[i] = bytes(data[start : start + width[i]]).decode("ascii")
    for i, genome_span in enumerate(spans):
        _tally_fixed(rows, i, genome_span, tally)
    return first, warm


def _gather(
    data: np.memmap, offset: np.ndarray, code: np.ndarray, pos: np.ndarray
) -> tuple[float, np.ndarray]:
    """The genome's base at each SNV site, as a build would read it: timed."""
    start = time.perf_counter()
    letters = np.asarray(data[offset[code] + pos - 1])
    return time.perf_counter() - start, letters


def _tally_fixed(rows: Rows, i: int, genome_span: str | None, tally: Tally) -> None:
    a1, a2, named = rows.fixed["a1"][i], rows.fixed["a2"][i], rows.fixed["named"][i]
    kind = rows.fixed["kind"][i]
    outcome = "outside_contig" if genome_span is None else _outcome(a1, a2, genome_span)
    tally.add(kind, outcome, named)
    if outcome in ("neither", "strand_flip", "ref_is_a2") or kind != "snv":
        alid = f"{rows.fixed['chrom'][i]}:{rows.fixed['pos'][i]}:{a1}:{a2}"
        tally.example(f"{kind}_{outcome}", [alid, genome_span])
    if kind == "snv" and a1 + a2 in ("AT", "CG"):
        tally.add("snv_palindromic", outcome, named)


def classify_indels(rows: Rows, genome: GenomeBytes, sorted_spelling: bool, tally: Tally) -> float:
    """Each indel's reading and its left shift: returns seconds spent in `normalise_indel`."""
    sequence = MappedSequence(genome)
    seconds = 0.0
    for chrom, pos, a1, a2, named in rows.indels:
        if sorted_spelling:
            readings = [ref for ref in (a1, a2) if _fits(sequence, chrom, pos, ref)]
        else:  # a reference-first Store's A1 is the declared reference (ADR 0079)
            readings = [a1] if _fits(sequence, chrom, pos, a1) else []
        outcome = _indel_outcome(a1, readings, sorted_spelling)
        tally.add("indel", outcome, named)
        if outcome in ("ref_mismatch", "neither", "both_fit_unsettled") and named:
            tally.example(f"indel_{outcome}", f"{chrom}:{pos}:{a1}:{a2}")
        if len(readings) != 1:
            continue
        ref = readings[0]
        alt = a2 if ref == a1 else a1
        start = time.perf_counter()
        try:
            moved = normalise_indel(chrom, pos, ref, alt, sequence=sequence)
        except (ReferenceAlleleMismatch, UnreadableReferenceBase, ValueError):
            tally.add("indel", "normalise_refused", named)
            continue
        finally:
            seconds += time.perf_counter() - start
        if moved != (pos, ref, alt):
            tally.add("indel", "left_shift_respelt", named)
    return seconds


def _fits(sequence: MappedSequence, chrom: str, pos: int, allele: str) -> bool:
    try:
        return sequence.fetch(chrom, pos - 1, pos - 1 + len(allele)) == allele
    except ValueError:
        return False


def _indel_outcome(a1: str, readings: list[str], sorted_spelling: bool) -> str:
    if not readings:
        return "neither" if sorted_spelling else "ref_mismatch"
    if len(readings) == 2:
        return "both_fit_unsettled"
    return "ref_is_a1" if readings[0] == a1 else "ref_is_a2"


def measure_store(job: tuple[str, Path, GenomeBytes]) -> dict[str, Any]:
    label, store, genome = job
    manifest = json.loads((store / "manifest.json").read_text())
    converted = manifest.get("provenance", {}).get("converted_from")
    deviations = converted.get("deviations", []) if isinstance(converted, dict) else []
    sorted_spelling = "variant_table.indel_order" in deviations
    started = time.perf_counter()
    rows = read_rows(store, set(genome.offsets))
    read_seconds = time.perf_counter() - started
    tally = Tally()
    gather_first, gather_warm = classify_fixed(rows, genome, tally)
    indel_seconds = classify_indels(rows, genome, sorted_spelling, tally)
    return {
        "label": label,
        "path": str(store),
        "format_version": manifest["format_version"],
        "indel_spelling": "sorted" if sorted_spelling else "reference_first",
        "n_analyses": len(read_analyses(store / "analyses.tsv").rows),
        "n_variants": rows.n_variants,
        "n_snv_and_substitution_sites": len(rows.fixed["pos"]),
        "n_indel_sites": len(rows.indels),
        "off_primary": rows.off_primary,
        "snvs_not_sorted_today": rows.unsorted_snvs,
        "counts": {kind: dict(sorted(c.items())) for kind, c in sorted(tally.counts.items())},
        "examples": dict(tally.examples),
        "seconds": {
            "read_variant_table": round(read_seconds, 1),
            "ref_lookup_snv_first_pass": round(gather_first, 3),
            "ref_lookup_snv_warm": round(gather_warm, 3),
            "ref_lookup_indel_left_shift": round(indel_seconds, 1),
        },
    }


# --- the summary ---------------------------------------------------------------------


def summary(result: dict[str, Any]) -> dict[str, Any]:
    """One Store's line: respelt, re-signed, strand flips, neither, REF mismatches."""
    counts = {k: Counter(v) for k, v in result["counts"].items()}
    snv, sub, indel = (
        counts.get("snv", Counter()),
        counts.get("substitution", Counter()),
        counts.get("indel", Counter()),
    )
    trimmed = counts.get("substitution_snv", Counter())
    resigned = snv["ref_is_a1"] + sub["ref_is_a1"] + trimmed["ref_is_a1"] + indel["ref_is_a1"]
    unplaced = ("strand_flip", "neither", "genome_not_acgt", "outside_contig")
    return {
        "store": result["label"],
        "indel_spelling": result["indel_spelling"],
        "variants": result["n_variants"],
        "analyses": result["n_analyses"],
        "snvs": sum(snv.values()),
        "snvs_respelt": snv["ref_is_a2"],
        "indels_respelt_order": indel["ref_is_a2"],
        "indels_respelt_left_shift": indel["left_shift_respelt"],
        "substitutions": sum(sub.values()) + sum(trimmed.values()),
        "substitutions_trimmed_to_snv": sum(trimmed.values()),
        "substitutions_trimmed_neither_strand": trimmed["neither"],
        "substitutions_untrimmed_neither_strand": sub["neither"],
        "variants_resigned": resigned,
        "cells_resigned_at_most": resigned * result["n_analyses"],
        "strand_flips": snv["strand_flip"] + sub["strand_flip"] + trimmed["strand_flip"],
        "neither": snv["neither"] + sub["neither"] + trimmed["neither"] + indel["neither"],
        "neither_named": sum(
            counts.get(f"{kind}_named", Counter())["neither"]
            for kind in ("snv", "substitution", "substitution_snv", "indel")
        ),
        "allele_not_reference": sum(c[o] for c in (snv, sub, trimmed) for o in unplaced)
        + indel["neither"],
        "indel_ref_mismatch": indel["ref_mismatch"],
        "indels_unsettled": indel["both_fit_unsettled"],
        "off_primary": result["off_primary"],
    }


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    args = pooled_store_args(__doc__, argv, DEFAULT_OUTPUT)
    header = artifact_header("benchmarks/measure_ref_alt.py", argv)
    started = time.monotonic()
    reference = prepare_reference(args.source_fasta, args.work)
    genome = prepare_genome(Path(reference["derived"]), args.work)
    jobs = [(label, path, genome) for label, path in labelled_stores(args.store)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(measure_store, jobs))
    write_artifact(
        args.output,
        {
            **header,
            "reference": reference,
            "genome_bytes": {"path": str(genome.path), "sequence_digest": genome.sequence_digest},
            "workers": args.workers,
            "seconds": round(time.monotonic() - started, 1),
            "summary": [summary(r) for r in results],
            "stores": results,
        },
    )


if __name__ == "__main__":
    main()
