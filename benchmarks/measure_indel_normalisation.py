#!/usr/bin/env python3
"""Count the indel ALIDs that trimming and left alignment against GRCh38 would respell or merge.

Issue #479, question 1, and the evidence ADR 0108 weighs for questions 2 to 5. No
format trims or left-aligns an ALID's alleles (spec §4), so one indel spelt at two
positions in a repeat, or with extra shared bases, is two ALIDs and never joins.
The script reads Stores, panel tables and Admission Records and writes nothing
into them.

Four kinds of source, each read through the package's own owner:

- a **Store Release** (`--store`): its Store Variant Table through
  `opengwasdb.variants.legacy_table.iter_variant_records`, its format through
  `store_reader.format`. Each indel is put in one provenance class by what the
  Store records (ADR 0105 §8), never by a blank `source_alid` alone: `observed`
  (a source spelt it); `completion_added` (blank, in a Store whose blank rows
  number exactly `provenance.completion.n_variants_new`, or which its archived
  observed-only predecessor, `--observed-predecessor`, does not hold); `no_source`
  (blank in a Hybrid, whose completion fills cells but adds no rows: a Variant
  Reference row no source observed, a sample of which is read through the Store
  Reader to hold no observed cell). A Store it cannot classify is refused.
- an **LD panel indel-reference table** (`--panel-table`), read through
  `completion.ld_panel.indel_reference_rows`, so ADR 0079 §6's provenance check
  runs; each settled key's ALID is `canonical_panel_alid`'s, its key `indel_key`'s.
- a **lift** (`--lift-source`): a GRCh37 Hail variant export read by
  `ld.build.importing.lift.variant_chromosomes`, its indels projected by the
  engine's own `build.liftover.lifted_rows`, as a build projected them (ADR 0079
  §3). That first-base lift is what this measured, and #479 made `lifted_rows`
  refuse an indel instead (`IndelLiftRefused`, ADR 0108 §3): the option runs at
  `739f8759`, the commit the published artifact records, and stops, naming that
  commit, at any later one.
- **dropped indels** (`--dropped-indels`): the distinct keys an Admission Record
  logged as dropped for an undeclared reference, the rows question 4 would recover.

Every reference-first ALID is formed by `variants.normalise.canonical_alid` (ADR
0079), every sorted one by `sorted_alid_alleles`.

**Reference-first sources.** Each indel is read against the FASTA. A row whose A1
GRCh38 does not carry is a REF mismatch: counted, listed and excluded. The rest are
normalised by `bcftools norm -f <GRCh38> -m-any -c e` (a mismatch would abort it)
and, as an independent check and for question 2, by the owner's trim
(`variants.left_align.trim_alleles`) and this script's own `rolls`: an indel's
minimal form, how far it shifts left (VCF's left shift) and right (SPDI/VRS full
justification spans both). On the one row set, each normal form's respelt and
widened rows are counted. Merges count the distinct
pre-normalisation ALIDs that collapse onto one normal form.

**Sorted Stores** (converted from 0.2.0, deviation `variant_table.indel_order`)
are reported apart. A1 is not the reference there, so each indel is normalised
under a reading GRCh38 allows, and where both readings fit, under both, to show
the pair's normal form does not depend on the reading.

**Joins.** Across reference-first sources only, on reference-first ALIDs: an
insertion and the deletion of one sequence stay two variants (ADR 0079 §1).
Joined-before counts each shared variant once, by its normal form; a sample of the
gained joins is written.

**Completion's second row.** For a merge of an observed row with a
completion-added or no-source row, the Store Reader reads both rows' cells: the
Analyses with an observed cell on one spelling and an imputed cell on the other.

`rolls` is a measurement-only helper: SPDI/VRS full justification has no owner in
`opengwasdb/`, and VCF's left shift is `variants.left_align.normalise_indel`'s.

The process cap: the parent, at most 7 pool workers and one `bcftools` per worker
make at most 15 processes; no other child runs while the pool does.

Usage:

    pixi run -e dev python benchmarks/measure_indel_normalisation.py \\
        --source-fasta /data/opengwasdb/work/ogld/scratch/10/downloads/hg38.fa.gz \\
        --work /data/opengwasdb/work/orchestrate/opengwasdb-367/scratch/479 \\
        --store OGS-00011=/data/opengwasdb/stores/OGS-00011/store.opengwasdb ... \\
        --observed-predecessor OGS-00009=.../replaced/20261023T190459Z/store.opengwasdb \\
        --panel-table ukb-eur=/data/opengwasdb/reference/ld/ukb/indel_reference.tsv.gz ... \\
        --lift-source panukb-hg19=.../ogld/scratch/10/variants-autosomes.tsv.bgz \\
        --dropped-indels OGS-00006=.../OGS-00006/store.opengwasdb.admission ... \\
        --output docs/benchmark-output/opengwasdb_479_indel_normalisation.json
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path
from typing import Any

import pysam

from benchmarks._artifact import LoadSampler, artifact_header, labelled_stores, write_artifact
from opengwasdb.build.liftover import IndelLiftRefused, lifted_rows
from opengwasdb.completion.ld_panel import (
    canonical_panel_alid,
    indel_key,
    indel_reference_record,
    indel_reference_rows,
)
from opengwasdb.ld.build.importing.lift import variant_chromosomes
from opengwasdb.ld.build.record import sha256
from opengwasdb.store_reader.format import REFERENCE_FIRST_INDELS_SINCE, parse_format_version
from opengwasdb.store_reader.identity import (
    CANONICAL_CHROMOSOMES,
    is_primary_contig,
    normalise_chromosome,
)
from opengwasdb.variants.left_align import trim_alleles
from opengwasdb.variants.legacy_table import iter_variant_records
from opengwasdb.variants.normalise import canonical_alid, sorted_alid_alleles

DEFAULT_OUTPUT = Path("docs/benchmark-output/opengwasdb_479_indel_normalisation.json")
#: The last commit whose `lifted_rows` placed an indel, so `--lift-source` measured it.
FIRST_BASE_LIFT_COMMIT = "739f8759"
EXAMPLES = 8
ROLL_CAP = 2000
MAX_WORKERS = 7  # parent + 7 workers + one bcftools each = 15 processes
SAMPLE_NO_SOURCE = 1000
UNDECLARED_REASONS = {
    "indel_reference_undeclared",
    "indel_ssf_unharmonised",
    "indel_ssf_hm_columns",
    "indel_ssf_hm_code",
}
NORM_SUMMARY = re.compile(r"Lines\s+(\S+):\s+(\S+)")
JOINED_CLASSES = {"observed", "settled", "lift_plus", "lift_minus"}


# --- the reference -----------------------------------------------------------


def prepare_reference(source: Path, work: Path) -> dict[str, Any]:
    """The derived FASTA (primary contigs, Store labels, upper case), made once and reused."""
    derived = work / "GRCh38.primary.upper.fa"
    stamp = work / "GRCh38.primary.upper.json"
    source_sha = sha256(source)
    if stamp.exists() and derived.exists():
        recorded: dict[str, Any] = json.loads(stamp.read_text())
        if recorded["source_sha256"] == source_sha and recorded["derived_sha256"] == sha256(
            derived
        ):
            return recorded
    _write_primary(source, derived)
    pysam.faidx(str(derived))
    fai = derived.parent / (derived.name + ".fai")
    contigs = [line.split("\t")[0] for line in fai.read_text().splitlines()]
    if sorted(contigs) != sorted(CANONICAL_CHROMOSOMES):
        raise SystemExit(f"{derived}: contigs {contigs} are not the 25 primary ones")
    info = {
        "source": str(source),
        "source_sha256": source_sha,
        "derived": str(derived),
        "derived_sha256": sha256(derived),
        "derivation": "chr1-22, chrX, chrY, chrM renamed 1-22, X, Y, MT; upper-cased",
        "contigs": contigs,
    }
    stamp.write_text(json.dumps(info, indent=2) + "\n")
    return info


def _write_primary(source: Path, derived: Path) -> None:
    keep = False
    with gzip.open(source, "rt") as stream, derived.open("w") as out:
        for line in stream:
            if line.startswith(">"):
                name = line[1:].split()[0]
                keep = is_primary_contig(name)
                if keep:
                    out.write(f">{normalise_chromosome(name)}\n")
            elif keep:
                out.write(line.upper())


# --- sources -------------------------------------------------------------------


@dataclass(frozen=True)
class Indel:
    chrom: str
    pos: int
    a1: str  # the reference in a reference-first source; the sorted-first allele otherwise
    a2: str
    cls: str
    blank: bool = False


@dataclass
class Source:
    label: str
    kind: str
    sorted_spelling: bool = False
    n_variants: int = 0
    indels: list[Indel] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)
    path: Path | None = None


def read_store(label: str, store: Path, predecessor: Path | None) -> Source:
    manifest = json.loads((store / "manifest.json").read_text())
    if parse_format_version(manifest["format_version"]) < REFERENCE_FIRST_INDELS_SINCE:
        raise SystemExit(f"{label}: format {manifest['format_version']} sorts every indel")
    provenance = manifest.get("provenance", {})
    converted = provenance.get("converted_from")
    deviations = converted.get("deviations", []) if isinstance(converted, dict) else []
    completion = provenance.get("completion")
    source = Source(
        label,
        "store",
        sorted_spelling="variant_table.indel_order" in deviations,
        path=store,
        meta={
            "path": str(store),
            "format_version": manifest["format_version"],
            "primary_layout": manifest.get("primary_layout"),
            "completion_state": manifest.get("completion_state"),
            "completion_n_variants_new": (completion or {}).get("n_variants_new"),
            "converted_deviations": deviations,
            "variants_tsv_sha256": sha256(store / "variants.tsv.gz"),
        },
    )
    blank_rows = 0
    substitutions = 0
    for record in iter_variant_records(store / "variants.tsv.gz"):
        source.n_variants += 1
        blank = record.source_alid is None
        blank_rows += blank
        if len(record.effect_allele) == len(record.other_allele):
            substitutions += len(record.effect_allele) > 1
        else:
            source.indels.append(
                Indel(
                    record.chromosome,
                    record.position,
                    record.effect_allele,
                    record.other_allele,
                    "observed",
                    blank,
                )
            )
    source.meta["blank_source_alid_rows"] = blank_rows
    source.meta["equal_length_substitutions"] = substitutions
    source.meta["indel_spelling"] = "sorted" if source.sorted_spelling else "reference_first"
    _classify_blank(source, blank_rows, predecessor)
    return source


def _classify_blank(source: Source, blank_rows: int, predecessor: Path | None) -> None:
    """Put each blank-`source_alid` indel in the class the Store's own record proves."""
    added = source.meta["completion_n_variants_new"]
    if blank_rows == 0:
        source.meta["blank_rows_are"] = "none"
    elif added is not None and blank_rows == added:
        source.meta["blank_rows_are"] = (
            "completion_added: the blank rows number provenance.completion.n_variants_new"
        )
        _relabel(source, lambda _indel: "completion_added")
    elif predecessor is not None:
        held = {_pair_key(i) for i in read_store_indels(predecessor)}
        source.meta["blank_rows_are"] = (
            f"observed where the observed-only predecessor {predecessor} holds them "
            f"({len(held):,} indels), else completion_added"
        )
        _relabel(source, lambda i: "observed" if _pair_key(i) in held else "completion_added")
    elif source.meta["primary_layout"] == "hybrid" and added is None:
        source.meta["blank_rows_are"] = "no_source: a Hybrid's completion adds no rows"
        _relabel(source, lambda _indel: "no_source")
        source.meta["no_source_check"] = _check_no_source(source)
    else:
        raise SystemExit(
            f"{source.label}: {blank_rows} blank source_alid rows, completion records "
            f"{added} new variants, and no predecessor is given: they cannot be classified"
        )


def _relabel(source: Source, cls: Callable[[Indel], str]) -> None:
    source.indels = [
        Indel(i.chrom, i.pos, i.a1, i.a2, cls(i), True) if i.blank else i for i in source.indels
    ]


def _pair_key(indel: Indel) -> tuple[str, int, str, str]:
    first, second = sorted_alid_alleles(indel.a1, indel.a2)
    return indel.chrom, indel.pos, first, second


def read_store_indels(store: Path) -> Iterator[Indel]:
    for record in iter_variant_records(store / "variants.tsv.gz"):
        if len(record.effect_allele) != len(record.other_allele):
            yield Indel(
                record.chromosome,
                record.position,
                record.effect_allele,
                record.other_allele,
                "observed",
            )


def _check_no_source(source: Source) -> dict[str, Any]:
    """A sample of no-source rows, read through the Store Reader: none may hold an
    observed cell."""
    from opengwasdb.store.open import open_store

    assert source.path is not None
    query = open_store(source.path).query()
    rows = [i for i in source.indels if i.cls == "no_source"]
    sample = random.Random(479).sample(rows, min(SAMPLE_NO_SOURCE, len(rows)))
    statuses: Counter[str] = Counter()
    for indel in sample:
        cells = query.phewas(_alid(indel, source.sorted_spelling))["association_status"]
        statuses.update(set(cells.tolist()))
    if statuses.get("observed"):
        raise SystemExit(f"{source.label}: a sampled no-source row holds an observed cell")
    return {"rows": len(rows), "sampled": len(sample), "sampled_rows_with_status": dict(statuses)}


def read_panel_table(label: str, table: Path) -> Source:
    """An indel-reference table (ADR 0079 §6), opened by completion's own provenance check."""
    meta = {"path": str(table), "sha256": indel_reference_record(table)["sha256"]}
    source = Source(label, "panel_table", meta=meta)
    outcomes: Counter[str] = Counter()
    for chromosome, pos, allele1, allele2, reference, outcome in indel_reference_rows(table):
        source.n_variants += 1
        outcomes[outcome] += 1
        key = indel_key(chromosome, pos, allele1, allele2)
        if key is None:
            raise SystemExit(f"{table}: {chromosome}:{pos}:{allele1}:{allele2} names no indel key")
        chrom, position, first, second = key
        alid = canonical_panel_alid(f"{chrom}:{position}:{first}:{second}", reference)
        if alid is None:
            source.indels.append(Indel(chrom, position, first, second, "unsettled"))
        else:
            _chrom, _pos, a1, a2 = alid.split(":")
            source.indels.append(Indel(chrom, position, a1, a2, "settled"))
    source.meta["outcomes"] = dict(sorted(outcomes.items()))
    return source


def read_lift_source(label: str, path: Path) -> Source:
    """A GRCh37 Hail export's indels, projected by the engine's own `lifted_rows`."""
    source = Source(label, "lift", meta={"path": str(path), "sha256": sha256(path)})
    keys: list[tuple[str, int, str, str]] = []
    for _chrom, rows in variant_chromosomes(path):
        source.n_variants += len(rows)
        keys += [(r.chrom, r.position, r.ref, r.alt) for r in rows if len(r.ref) != len(r.alt)]
    try:
        lifted, attempts, failures = lifted_rows(keys, chain_file=None)
    except IndelLiftRefused as refused:
        raise SystemExit(
            f"{label}: --lift-source measures the first-base indel lift, which `lifted_rows` "
            f"now refuses ({refused}); run it at {FIRST_BASE_LIFT_COMMIT}, the commit its "
            "published artifact records"
        ) from refused
    off_primary = 0
    for key in keys:
        row = lifted.get(key)
        if row is None:
            continue
        if not is_primary_contig(row.chromosome):
            off_primary += 1
            continue
        cls = "lift_plus" if row.strand == "+" else "lift_minus"
        source.indels.append(
            Indel(row.chromosome, row.position, row.effect_allele, row.other_allele, cls)
        )
    projected = Counter(_alid(i, False) for i in source.indels)
    source.meta |= {
        "chain": "pyliftover built-in hg19->hg38",
        "lift_attempts": attempts,
        "lift_failures": failures,
        "lift_off_primary": off_primary,
        "projection_collisions": sum(n - 1 for n in projected.values() if n > 1),
    }
    return source


def read_dropped(label: str, admission: Path) -> Source:
    """The distinct keys an Admission Record logged as indels dropped for no declared
    reference. A key's allele order is the source's, so it is kept sorted."""
    source = Source(label, "dropped", meta={"path": str(admission)})
    seen: dict[tuple[str, int, str, str], str] = {}
    reasons: Counter[str] = Counter()
    for part in sorted((admission / "dropped").glob("*.tsv.gz")):
        with gzip.open(part, "rt") as handle:
            next(handle)
            for line in handle:
                key_text, reason = line.rstrip("\n").split("\t")
                if reason not in UNDECLARED_REASONS:
                    continue
                reasons[reason] += 1
                chrom, pos, first, second = key_text.split(":")
                key = (chrom, int(pos), *sorted_alid_alleles(first, second))
                seen.setdefault(key, reason)
    source.meta["dropped_rows_by_reason"] = dict(sorted(reasons.items()))
    source.indels = [Indel(c, p, a, b, reason) for (c, p, a, b), reason in seen.items()]
    source.n_variants = len(source.indels)
    source.sorted_spelling = True
    return source


# --- the genome's view -----------------------------------------------------------


def _alid(indel: Indel, sorted_spelling: bool) -> str:
    if sorted_spelling:
        return _unordered(indel.chrom, indel.pos, indel.a1, indel.a2)
    return canonical_alid(indel.chrom, indel.pos, indel.a1, indel.a2)


def _unordered(chrom: str, pos: int, ref: str, alt: str) -> str:
    first, second = sorted_alid_alleles(ref, alt)
    return f"{chrom}:{pos}:{first}:{second}"


def fits(fasta: pysam.FastaFile, chrom: str, pos: int, allele: str) -> bool:
    return fasta.fetch(chrom, pos - 1, pos - 1 + len(allele)) == allele


def shape(a1: str, a2: str) -> str:
    longer, shorter = (a1, a2) if len(a1) > len(a2) else (a2, a1)
    if not longer.startswith(shorter):
        return "unanchored"
    return "deletion" if longer == a1 else "insertion"


def reading(fasta: pysam.FastaFile, indel: Indel) -> str:
    """Which spellings GRCh38 allows: A1 as the reference, A2, both, or neither."""
    if indel.chrom not in fasta.references:
        return "off_primary"
    first = fits(fasta, indel.chrom, indel.pos, indel.a1)
    second = fits(fasta, indel.chrom, indel.pos, indel.a2)
    return {(True, False): "a1", (False, True): "a2", (True, True): "both"}.get(
        (first, second), "neither"
    )


@dataclass(frozen=True)
class Justified:
    vcf: tuple[int, str, str]  # VCF's left-shifted, anchored form
    left: int
    right: int
    capped: bool


def rolls(fasta: pysam.FastaFile, chrom: str, start: int, moved: str, deletion: bool) -> Justified:
    """Measurement-only (no owner in opengwasdb/): how far a simple indel's moved
    bases shift left and right along GRCh38, and its VCF left-shifted form."""
    left_window = fasta.fetch(chrom, max(0, start - ROLL_CAP), start)
    cur, left = moved, 0
    while left < len(left_window) and left_window[-1 - left] == cur[-1]:
        cur, left = cur[-1] + cur[:-1], left + 1
    end = start + (len(moved) if deletion else 0)
    right_window = fasta.fetch(chrom, end, end + ROLL_CAP)
    rcur, right = moved, 0
    while right < len(right_window) and right_window[right] == rcur[0]:
        rcur, right = rcur[1:] + rcur[0], right + 1
    s_left = start - left
    anchor = fasta.fetch(chrom, s_left - 1, s_left)
    ref, alt = (anchor + cur, anchor) if deletion else (anchor, anchor + cur)
    return Justified((s_left, ref, alt), left, right, left >= ROLL_CAP or right >= ROLL_CAP)


def justify(fasta: pysam.FastaFile, chrom: str, pos: int, ref: str, alt: str) -> Justified | None:
    """None for an unanchored delins: both alleles keep bases once trimmed, and neither
    VCF nor VRS shifts it."""
    first, deleted, inserted = trim_alleles(pos, ref, alt, keep=0)
    start = first - 1  # 0-based
    if deleted and inserted:
        return None
    return rolls(fasta, chrom, start, deleted or inserted, bool(deleted))


def _bin(width: int) -> str:
    for edge in (0, 1, 2, 5, 10, 20, 50, 100, 500, 1999):
        if width <= edge:
            return f"<={edge}"
    return ">1999"


# --- bcftools norm ---------------------------------------------------------------


def bcftools_norm(
    rows: list[tuple[str, int, str, str]], fasta: Path, work: Path, tag: str
) -> tuple[list[tuple[int, str, str]], dict[str, Any]]:
    """Each (chrom, pos, REF, ALT)'s normalised (pos, ref, alt), in order. Every REF
    must fit GRCh38: `-c e` aborts on one that does not."""
    vcf_in, vcf_out, log = (work / f"{tag}.{s}" for s in ("in.vcf", "norm.vcf", "norm.log"))
    contigs = [line.split("\t") for line in Path(str(fasta) + ".fai").read_text().splitlines()]
    with vcf_in.open("w") as out:
        out.write("##fileformat=VCFv4.2\n")
        out.writelines(f"##contig=<ID={name},length={length}>\n" for name, length, *_ in contigs)
        out.write("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n")
        out.writelines(f"{c}\t{p}\t{n}\t{r}\t{a}\t.\t.\t.\n" for n, (c, p, r, a) in enumerate(rows))
    command = ["bcftools", "norm", "-f", str(fasta), "-m-any", "-c", "e"]
    with log.open("w") as err:
        subprocess.run([*command, "-Ov", "-o", str(vcf_out), str(vcf_in)], stderr=err, check=True)
    normalised: list[tuple[int, str, str] | None] = [None] * len(rows)
    with vcf_out.open() as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            _chrom, pos, ident, ref, alt = line.split("\t", 5)[:5]
            if normalised[int(ident)] is not None or "," in alt:
                raise SystemExit(f"{tag}: bcftools wrote record {ident} twice or multi-allelic")
            normalised[int(ident)] = (int(pos), ref, alt)
    if any(value is None for value in normalised):
        raise SystemExit(f"{tag}: bcftools dropped records")
    summary = NORM_SUMMARY.search(log.read_text())
    account = {
        "command": " ".join(command),
        "summary": dict(
            zip(summary.group(1).split("/"), map(int, summary.group(2).split("/")), strict=True)
        )
        if summary
        else None,
    }
    vcf_in.unlink()
    vcf_out.unlink()
    return [value for value in normalised if value is not None], account


# --- analysis --------------------------------------------------------------------


@dataclass
class Tally:
    counts: dict[str, Counter[str]] = field(default_factory=lambda: defaultdict(Counter))
    examples: dict[str, list[Any]] = field(default_factory=lambda: defaultdict(list))
    widths: Counter[str] = field(default_factory=Counter)

    def example(self, key: str, value: Any) -> None:
        if len(self.examples[key]) < EXAMPLES:
            self.examples[key].append(value)


def readings(fasta: pysam.FastaFile, source: Source, tally: Tally) -> list[tuple[Indel, str]]:
    """Each indel with its reading. A declared reference GRCh38 does not carry, or an
    indel neither reading fits, is a REF mismatch: counted, listed and excluded."""
    eligible = []
    for indel in source.indels:
        seen = reading(fasta, indel)
        declared = not source.sorted_spelling and indel.cls != "unsettled"
        tally.counts[indel.cls]["indels"] += 1
        tally.counts[indel.cls][f"reading_{shape(indel.a1, indel.a2)}_{seen}"] += 1
        if seen in ("neither", "off_primary") or (seen == "a2" and declared):
            tally.counts[indel.cls]["ref_mismatch_excluded"] += 1
            tally.example(f"{indel.cls}_ref_mismatch", _alid(indel, not declared))
            continue
        eligible.append((indel, seen))
    return eligible


def compare_forms(
    tally: Tally, cls: str, old: str, new: str, mine: str | None, just: Justified | None
) -> None:
    """VCF's left shift (bcftools, checked against `rolls`) beside full justification,
    on one row."""
    counts = tally.counts[cls]
    respelt = new != old
    counts["normalised"] += 1
    counts["vcf_respelt"] += respelt
    if just is None:
        counts["unanchored_delins"] += 1
        counts["unanchored_delins_vcf_respelt"] += respelt
        counts["full_respelt"] += respelt
        tally.example(f"{cls}_unanchored_delins", f"{old} -> {new}")
        return
    counts["vcf_agrees_with_rolls" if mine == new else "vcf_differs_from_rolls"] += 1
    if mine != new:
        tally.example(f"{cls}_vcf_differs_from_rolls", f"{old}: bcftools {new}, rolls {mine}")
    width = just.left + just.right
    counts["full_widened"] += width > 0
    counts["full_respelt"] += respelt or width > 0
    counts["roll_capped"] += just.capped
    tally.widths[_bin(width)] += 1
    if respelt:
        moved = "shifted" if new.split(":")[1] != old.split(":")[1] else "trimmed"
        counts[f"vcf_{moved}"] += 1
        tally.example(f"{cls}_vcf_{moved}", f"{old} -> {new}")


def merges(groups: dict[str, set[str]], classes: dict[str, str], tally: Tally) -> list[list[str]]:
    """Distinct pre-normalisation ALIDs that collapse onto one normal form."""
    mixed = []
    for new, olds in sorted(groups.items()):
        if len(olds) < 2:
            continue
        mix = "+".join(sorted({classes[o] for o in olds}))
        tally.counts["merges"][f"groups_{mix}"] += 1
        tally.counts["merges"][f"alids_{mix}"] += len(olds)
        tally.counts["merges"]["groups"] += 1
        tally.counts["merges"]["alids_collapsing"] += len(olds) - 1
        tally.example(f"merge_{mix}", f"{' + '.join(sorted(olds))} -> {new}")
        if "observed" in mix and ("completion_added" in mix or "no_source" in mix):
            mixed.append(sorted(olds))
    return mixed


def analyse_reference_first(source: Source, fasta_path: Path, work: Path) -> dict[str, Any]:
    fasta = pysam.FastaFile(str(fasta_path))
    tally = Tally()
    eligible = [i for i, _seen in readings(fasta, source, tally) if i.cls != "unsettled"]
    rows = [(i.chrom, i.pos, i.a1, i.a2) for i in eligible]
    normal, account = bcftools_norm(rows, fasta_path, work, source.label)
    groups: dict[str, set[str]] = defaultdict(set)
    classes: dict[str, str] = {}
    olds: set[str] = set()
    changed: dict[str, str] = {}
    for indel, (pos, ref, alt) in zip(eligible, normal, strict=True):
        old = canonical_alid(indel.chrom, indel.pos, indel.a1, indel.a2)
        new = canonical_alid(indel.chrom, pos, ref, alt)
        just = justify(fasta, indel.chrom, indel.pos, indel.a1, indel.a2)
        mine = None if just is None else canonical_alid(indel.chrom, *just.vcf)
        compare_forms(tally, indel.cls, old, new, mine, just)
        groups[new].add(old)
        classes[old] = indel.cls
        if indel.cls in JOINED_CLASSES:
            olds.add(old)
            if new != old:
                changed[old] = new
    mixed = merges(groups, classes, tally)
    return _result(source, tally, account, mixed, (olds, changed) if olds else None)


def analyse_sorted(source: Source, fasta_path: Path, work: Path) -> dict[str, Any]:
    """A Store that sorts its indels: each normalised under a reading GRCh38 allows, and
    under both where both fit, the two answers compared as unordered pairs."""
    fasta = pysam.FastaFile(str(fasta_path))
    tally = Tally()
    eligible = readings(fasta, source, tally)
    first = [_oriented(i, seen, prefer_long=True) for i, seen in eligible]
    both = [n for n, (_i, seen) in enumerate(eligible) if seen == "both"]
    second = [_oriented(eligible[n][0], "both", prefer_long=False) for n in both]
    normal, account = bcftools_norm(first, fasta_path, work, source.label)
    other, _ = bcftools_norm(second, fasta_path, work, f"{source.label}.other")
    disagree = sum(
        _unordered(first[n][0], *normal[n]) != _unordered(second[k][0], *other[k])
        for k, n in enumerate(both)
    )
    # Assigned, not merged with `|=`: a Counter union drops a zero, and a zero here is
    # the finding.
    tally.counts["orientation"]["both_fit_rows"] = len(both)
    tally.counts["orientation"]["readings_disagree"] = disagree
    groups: dict[str, set[str]] = defaultdict(set)
    classes: dict[str, str] = {}
    for (indel, _seen), row, (pos, ref, alt) in zip(eligible, first, normal, strict=True):
        old, new = _alid(indel, True), _unordered(indel.chrom, pos, ref, alt)
        just = justify(fasta, *row)
        mine = None if just is None else _unordered(indel.chrom, *just.vcf)
        compare_forms(tally, indel.cls, old, new, mine, just)
        groups[new].add(old)
        classes[old] = indel.cls
    mixed = merges(groups, classes, tally)
    return _result(source, tally, account, mixed, None)


def _oriented(indel: Indel, seen: str, *, prefer_long: bool) -> tuple[str, int, str, str]:
    """The indel with a reference GRCh38 carries: the one that fits, or where both do,
    the longer (a deletion) or the shorter (an insertion)."""
    longer, shorter = sorted((indel.a1, indel.a2), key=len, reverse=True)
    if seen == "both":
        ref = longer if prefer_long else shorter
    else:
        ref = indel.a1 if seen == "a1" else indel.a2
    alt = indel.a2 if ref == indel.a1 else indel.a1
    return indel.chrom, indel.pos, ref, alt


def analyse_dropped(source: Source, fasta_path: Path, _work: Path) -> dict[str, Any]:
    """Question 4 on the rows actually dropped: which readings GRCh38 allows each key."""
    fasta = pysam.FastaFile(str(fasta_path))
    tally = Tally()
    for indel in source.indels:
        seen = reading(fasta, indel)
        verdict = "genome_orients" if seen in ("a1", "a2") else f"genome_{seen}"
        if verdict == "genome_orients":
            verdict += "_" + shape(*_oriented(indel, seen, prefer_long=True)[2:])
        for cls in (indel.cls, "all"):
            tally.counts[cls]["keys"] += 1
            tally.counts[cls][verdict] += 1
        tally.example(f"{indel.cls}_{verdict}", _alid(indel, True))
    return _result(source, tally, None, [], None)


def doubled_cells(source: Source, mixed: list[list[str]]) -> dict[str, Any]:
    """Analyses with an observed cell on one spelling and an imputed cell on another,
    read through the Store Reader."""
    if not mixed or source.path is None:
        return {"groups": 0}
    from opengwasdb.store.open import open_store

    query = open_store(source.path).query()
    total = 0
    per_group: list[dict[str, Any]] = []
    for olds in mixed:
        status: dict[int, set[str]] = defaultdict(set)
        rows = []
        for alid in olds:
            cells = query.phewas(alid)
            rows.append(int(cells["variant_index"][0]) if len(cells["variant_index"]) else None)
            for analysis, cell in zip(
                cells["analysis_index"].tolist(), cells["association_status"].tolist(), strict=True
            ):
                status[analysis].add(cell)
        both = sum({"observed", "imputed"} <= kinds for kinds in status.values())
        total += both
        if len(per_group) < EXAMPLES:
            per_group.append({"alids": olds, "rows": rows, "analyses_observed_and_imputed": both})
    return {"groups": len(mixed), "analyses_observed_and_imputed": total, "examples": per_group}


def _result(
    source: Source,
    tally: Tally,
    account: dict[str, Any] | None,
    mixed: list[list[str]],
    joinable: tuple[set[str], dict[str, str]] | None,
) -> dict[str, Any]:
    return {
        "label": source.label,
        "kind": source.kind,
        "indel_spelling": "sorted" if source.sorted_spelling else "reference_first",
        "meta": source.meta,
        "n_variants": source.n_variants,
        "counts": {k: dict(sorted(c.items())) for k, c in sorted(tally.counts.items())},
        "full_justification_widening": dict(tally.widths),
        "examples": dict(sorted(tally.examples.items())),
        "bcftools": account,
        "completion_second_row": doubled_cells(source, mixed),
        "_joinable": joinable,
    }


def run_one(
    kind: str, label: str, path: Path, extra: Path | None, fasta: Path, work: Path
) -> dict[str, Any]:
    started = time.monotonic()
    readers: dict[str, Callable[[], Source]] = {
        "store": lambda: read_store(label, path, extra),
        "panel_table": lambda: read_panel_table(label, path),
        "lift": lambda: read_lift_source(label, path),
        "dropped": lambda: read_dropped(label, path),
    }
    source = readers[kind]()
    print(f"{label}: {source.n_variants:,} rows, {len(source.indels):,} indels", flush=True)
    if kind == "dropped":
        result = analyse_dropped(source, fasta, work)
    elif source.sorted_spelling:
        result = analyse_sorted(source, fasta, work)
    else:
        result = analyse_reference_first(source, fasta, work)
    result["seconds"] = round(time.monotonic() - started, 1)
    return result


# --- across sources --------------------------------------------------------------


def cross_joins(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Per pair of reference-first sources, the indel variants both hold, before and after.

    Joined-before counts each shared variant once, by its normal form, so a merge never
    reads as a lost join. Normalisation is a function of the ALID and the genome, so a
    shared ALID has one normal form in both sources; a disagreement is refused.
    """
    joinable = {r["label"]: r["_joinable"] for r in results if r["_joinable"]}
    news = {
        label: (olds - changed.keys()) | set(changed.values())
        for label, (olds, changed) in joinable.items()
    }
    inverse = {label: _inverse(changed) for label, (_olds, changed) in joinable.items()}
    rows = []
    for left, right in combinations(sorted(joinable), 2):
        (lolds, lmap), (rolds, rmap) = joinable[left], joinable[right]
        before: set[str] = set()
        for alid in lolds & rolds:
            normal = lmap.get(alid, alid)
            if normal != rmap.get(alid, alid):
                raise SystemExit(f"{alid} normalises differently in {left} and {right}")
            before.add(normal)
        after = news[left] & news[right]
        if not before <= after:
            raise SystemExit(f"{left} and {right}: a join was lost")
        gained = sorted(after - before)
        rows.append(
            {
                "pair": [left, right],
                "joined_before": len(before),
                "joined_after": len(after),
                "gained": len(gained),
                "gained_examples": [
                    {
                        "normal": alid,
                        left: _spellings(alid, lolds, inverse[left]),
                        right: _spellings(alid, rolds, inverse[right]),
                    }
                    for alid in gained[:3]
                ],
            }
        )
    return rows


def _inverse(changed: dict[str, str]) -> dict[str, list[str]]:
    inverse: dict[str, list[str]] = defaultdict(list)
    for old, new in changed.items():
        inverse[new].append(old)
    return inverse


def _spellings(alid: str, olds: set[str], inverse: dict[str, list[str]]) -> list[str]:
    return sorted(inverse.get(alid, []) + ([alid] if alid in olds else []))


def _jobs(args: argparse.Namespace) -> list[tuple[str, str, Path, Path | None]]:
    predecessors = dict(labelled_stores(args.observed_predecessor))
    jobs: list[tuple[str, str, Path, Path | None]] = [
        ("store", label, path, predecessors.get(label))
        for label, path in labelled_stores(args.store)
    ]
    for kind, entries in (
        ("panel_table", args.panel_table),
        ("lift", args.lift_source),
        ("dropped", args.dropped_indels),
    ):
        jobs += [(kind, label, path, None) for label, path in labelled_stores(entries)]
    return jobs


def reference_parser(doc: str | None, *labelled: str) -> argparse.ArgumentParser:
    """The #479 scripts' shared options: the source FASTA, the scratch directory, and
    each repeatable ``LABEL=PATH`` option named."""
    parser = argparse.ArgumentParser(description=(doc or "").splitlines()[0])
    parser.add_argument("--source-fasta", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    for option in labelled:
        parser.add_argument(option, action="append", default=[], metavar="LABEL=PATH")
    return parser


def pooled_store_args(
    doc: str | None, argv: list[str], default_output: Path, *labelled: str
) -> argparse.Namespace:
    """`reference_parser` with `--store` and ``labelled``, `--workers` within the
    16-process cap (`MAX_WORKERS`) and `--output`: the #479 pooled scripts' options."""
    parser = reference_parser(doc, "--store", *labelled)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--output", type=Path, default=default_output)
    args = parser.parse_args(argv)
    if not args.store:
        raise SystemExit("name at least one --store")
    if not 1 <= args.workers <= MAX_WORKERS:
        raise SystemExit(f"--workers must be 1 to {MAX_WORKERS} (the 16-process cap)")
    return args


def main(argv: list[str] | None = None) -> None:
    parser = reference_parser(
        __doc__,
        "--store",
        "--observed-predecessor",
        "--panel-table",
        "--lift-source",
        "--dropped-indels",
    )
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    if not 1 <= args.workers <= MAX_WORKERS:
        raise SystemExit(f"--workers must be 1 to {MAX_WORKERS}: the process cap is 16")
    header = artifact_header("benchmarks/measure_indel_normalisation.py", sys.argv)
    args.work.mkdir(parents=True, exist_ok=True)
    bcftools = subprocess.run(
        ["bcftools", "--version"], capture_output=True, text=True, check=True
    ).stdout.splitlines()[:2]
    reference = prepare_reference(args.source_fasta, args.work)
    fasta = Path(reference["derived"])
    with LoadSampler() as load, ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [
            pool.submit(run_one, kind, label, path, extra, fasta, args.work)
            for kind, label, path, extra in _jobs(args)
        ]
        results = [future.result() for future in futures]
    joins = cross_joins(results)
    for result in results:
        del result["_joinable"]
    write_artifact(
        args.output,
        {
            **header,
            "bcftools": bcftools,
            "reference": reference,
            "workers": args.workers,
            "load": load.samples,
            "sources": results,
            "cross_joins": joins,
        },
    )


if __name__ == "__main__":
    main()
