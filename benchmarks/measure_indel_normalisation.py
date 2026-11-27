#!/usr/bin/env python3
"""Count the indel ALIDs that trimming and left alignment against GRCh38 would respell or merge.

Issue #479, question 1. No format trims or left-aligns an ALID's alleles (spec §4),
so the same indel spelt at two positions in a repeat, or with extra shared bases,
is two ALIDs and never joins. This script measures how often that happens on
published Store Releases and on the LD panels' indel-reference tables. It changes
nothing it reads.

For each Store it streams `variants.tsv.gz`, keeps the indels (alleles of unequal
length; from format 0.2.2 their ALID spells the reference allele first, ADR 0079),
writes them as a VCF whose REF is A1, and runs

    bcftools norm -f <GRCh38> -m-any -c w

over it. A normalised record whose `chr:pos:REF:ALT` differs from the ALID is a
respelling; two ALIDs of one Store that normalise to one are a merge. Rows whose
`source_alid` is `.` were added by Reference Completion (or blanked by a lift
collision, spec §4), so each count is split by origin: `observed` (a source
reported it) and `panel` (completion added it).

Beside bcftools, every indel is read against the FASTA directly: whether A1 (the
declared reference) matches the genome, and whether A2 would. That is the evidence
for questions 3-5: a REF mismatch is a declared reference the genome disagrees
with, and an indel both readings fit is one the genome cannot orient.

For question 2 each normalised indel is rolled right along the genome: the number
of bases it can move is how far SPDI/VRS full justification would widen it.

Seven published Stores were converted from 0.2.0 and still sort their indels (the
deviation `variant_table.indel_order` in their provenance); each Store's
`indel_spelling` says which. Respelling and merging do not depend on which allele
is first; the genome's reading of a sorted Store's A1 says nothing about a
declaration.

A lift source (`--lift-source`) is a GRCh37 variant index whose indels are lifted
by the engine's own `opengwasdb.build.liftover.lifted_rows`, as a build projects
them (ADR 0079 §3), split by the chain block's strand: whether GRCh38 still
carries the projected reference, and how many respell after the lift.

Across sources, the indels each holds (a Store's observed ones, a panel table's
settled ones, a lift's) are intersected before and after normalisation, as
variants on a key blind to which allele is first: the gain is the joins
normalisation creates.

The FASTA is UCSC hg38 (`chr1`..., soft-masked). The script writes a derived copy
holding only 1-22, X, Y and MT (renamed to the Store's labels, `chrM` as `MT`),
upper-cased, and records both files' sha256.

Usage:

    pixi run -e dev python benchmarks/measure_indel_normalisation.py \\
        --source-fasta /data/opengwasdb/work/ogld/scratch/10/downloads/hg38.fa.gz \\
        --work /data/opengwasdb/work/orchestrate/opengwasdb-367/scratch/479 \\
        --store OGS-00009=/data/opengwasdb/stores/OGS-00009/store.opengwasdb ... \\
        --panel-table ukb-eur=/data/opengwasdb/reference/ld/ukb/indel_reference.tsv.gz ... \\
        --lift-source panukb-hg19=.../ogld/scratch/10/variants-autosomes.tsv.bgz \\
        --output docs/benchmark-output/opengwasdb_479_indel_normalisation.json
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path
from typing import Any

import pysam

from benchmarks._artifact import LoadSampler, artifact_header, labelled_stores, write_artifact

DEFAULT_OUTPUT = Path("docs/benchmark-output/opengwasdb_479_indel_normalisation.json")
PRIMARY = {f"chr{c}": str(c) for c in range(1, 23)} | {"chrX": "X", "chrY": "Y", "chrM": "MT"}
EXAMPLES = 8
ROLL_CAP = 2000
MIN_FORMAT = (0, 2, 2)


# --- the reference -----------------------------------------------------------


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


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
    contigs = [
        line.split("\t")[0]
        for line in (derived.parent / (derived.name + ".fai")).read_text().splitlines()
    ]
    if sorted(contigs) != sorted(PRIMARY.values()):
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
    with (
        subprocess.Popen(["zcat", str(source)], stdout=subprocess.PIPE, text=True) as zcat,
        derived.open("w") as out,
    ):
        assert zcat.stdout is not None
        for line in zcat.stdout:
            if line.startswith(">"):
                name = line[1:].split()[0]
                keep = name in PRIMARY
                if keep:
                    out.write(f">{PRIMARY[name]}\n")
            elif keep:
                out.write(line.upper())
    if zcat.returncode != 0:
        raise SystemExit(f"zcat {source} exited {zcat.returncode}")


# --- reading indels ------------------------------------------------------------


@dataclass(frozen=True)
class Indel:
    chrom: str
    pos: int
    a1: str  # the reference allele the ALID spells first
    a2: str
    origin: str  # observed | panel | settled | unsettled
    lifted: bool = False

    @property
    def alid(self) -> str:
        return f"{self.chrom}:{self.pos}:{self.a1}:{self.a2}"


@dataclass
class Source:
    label: str
    kind: str
    n_variants: int = 0
    n_trimmable_substitutions: int = 0
    trimmable_substitution_examples: list[str] = field(default_factory=list)
    indels: list[Indel] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)


def _format_tuple(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in text.split("."))


def read_store(label: str, store: Path) -> Source:
    manifest = json.loads((store / "manifest.json").read_text())
    version = manifest["format_version"]
    if _format_tuple(version) < MIN_FORMAT:
        raise SystemExit(
            f"{label}: format {version} sorts its indels; 0.2.2 on spell the reference first"
        )
    provenance = manifest.get("provenance", {})
    completion = (
        provenance.get("completion") if isinstance(provenance.get("completion"), dict) else {}
    )
    converted = provenance.get("converted_from")
    deviations = converted.get("deviations", []) if isinstance(converted, dict) else []
    source = Source(
        label,
        "store",
        meta={
            "path": str(store),
            "format_version": version,
            "primary_layout": manifest.get("primary_layout"),
            "builder": provenance.get("builder"),
            "chain_file": provenance.get("chain_file"),
            "completion_state": manifest.get("completion_state"),
            "ld_panel_id": (completion or {}).get("ld_panel_id"),
            "variants_tsv_sha256": sha256(store / "variants.tsv.gz"),
            # A release converted from 0.2.0 keeps its sorted indels and records it
            # as a deviation (`rewrite-release --convert-legacy`): A1 is then not
            # the reference, so its genome readings say nothing about a declaration.
            "indel_spelling": "sorted"
            if "variant_table.indel_order" in deviations
            else "reference_first",
            "converted_deviations": deviations,
        },
    )
    for row in _table_rows(store / "variants.tsv.gz"):
        _take(source, *row)
    return source


def _table_rows(path: Path) -> Iterator[tuple[str, str]]:
    """Each row's (alid, source_alid)."""
    with subprocess.Popen(["zcat", str(path)], stdout=subprocess.PIPE, text=True) as zcat:
        assert zcat.stdout is not None
        header = zcat.stdout.readline().lstrip("#").rstrip("\n").split("\t")
        for name in ("alid", "source_alid"):
            if name not in header:
                raise SystemExit(f"{path}: no {name} column in {header}")
        alid, source_alid, width = header.index("alid"), header.index("source_alid"), len(header)
        for line in zcat.stdout:
            cells = line.rstrip("\n").split("\t")
            if len(cells) != width:
                raise SystemExit(f"{path}: row of {len(cells)} cells, header has {width}: {line!r}")
            yield cells[alid], cells[source_alid]
    if zcat.returncode != 0:
        raise SystemExit(f"zcat {path} exited {zcat.returncode}")


def _take(source: Source, alid: str, source_alid: str) -> None:
    chrom, pos, a1, a2 = alid.split(":")
    source.n_variants += 1
    if len(a1) == len(a2):
        if len(a1) > 1 and (a1[0] == a2[0] or a1[-1] == a2[-1]):
            source.n_trimmable_substitutions += 1
            if len(source.trimmable_substitution_examples) < EXAMPLES:
                source.trimmable_substitution_examples.append(alid)
        return
    origin = "panel" if source_alid == "." else "observed"
    source.indels.append(
        Indel(chrom, int(pos), a1, a2, origin, lifted=source_alid not in (".", alid))
    )


def read_panel_table(label: str, table: Path) -> Source:
    """An indel-reference table (ADR 0079 §6): settled keys reference first, the rest sorted."""
    source = Source(label, "panel_table", meta={"path": str(table), "sha256": sha256(table)})
    with gzip.open(table, "rt") as handle:
        header = handle.readline().lstrip("#").rstrip("\n").split("\t")
        for line in handle:
            row = dict(zip(header, line.rstrip("\n").split("\t"), strict=True))
            source.n_variants += 1
            first, second = row["allele1"], row["allele2"]
            settled = row["outcome"].startswith("settled")
            if settled:
                if row["reference"] not in (first, second):
                    raise SystemExit(
                        f"{table}: reference {row['reference']!r} is neither allele of {row}"
                    )
                second = first if row["reference"] == second else second
                first = row["reference"]
            origin = "settled" if settled else "unsettled"
            source.indels.append(
                Indel(row["chromosome"], int(row["position"]), first, second, origin)
            )
            source.meta.setdefault("outcomes", Counter())[row["outcome"]] += 1
    return source


def read_lift_source(label: str, path: Path) -> Source:
    """A GRCh37 variant index's indels, lifted by the engine's own `lifted_rows`.

    The index is Pan-UKB's (`locus` `chr:pos`, `alleles` a JSON pair, reference
    first, as Hail writes it). Each indel is projected as a build projects it
    (ADR 0079 §3): the chain places its first base, and on a reverse-strand block
    its alleles are complemented. Origin `lift_plus` or `lift_minus` is the block's
    strand, so the genome's reading of each says whether the projection still
    spells GRCh38's reference first.
    """
    from opengwasdb.build.liftover import lifted_rows

    source = Source(label, "lift", meta={"path": str(path), "sha256": sha256(path)})
    keys: list[tuple[str, int, str, str]] = []
    with gzip.open(path, "rt") as handle:
        header = handle.readline().rstrip("\n").split("\t")
        locus, alleles = header.index("locus"), header.index("alleles")
        for line in handle:
            cells = line.rstrip("\n").split("\t")
            source.n_variants += 1
            ref, alt = json.loads(cells[alleles])
            if len(ref) != len(alt):
                chrom, pos = cells[locus].split(":")
                keys.append((chrom, int(pos), ref, alt))
    rows, attempts, failures = lifted_rows(keys, chain_file=None)
    source.meta |= {"chain": "pyliftover built-in hg19->hg38", "lift_attempts": attempts}
    source.meta["lift_failures"] = failures
    source.meta["lift_off_primary"] = 0
    for key in keys:
        row = rows.get(key)
        if row is None:
            continue
        if row.chromosome not in PRIMARY.values():
            source.meta["lift_off_primary"] += 1
            continue
        origin = "lift_plus" if row.strand == "+" else "lift_minus"
        source.indels.append(
            Indel(row.chromosome, row.position, row.effect_allele, row.other_allele, origin, True)
        )
    return source


# --- the genome's view of each indel ------------------------------------------


def fits(fasta: pysam.FastaFile, indel: Indel, allele: str) -> bool:
    return fasta.fetch(indel.chrom, indel.pos - 1, indel.pos - 1 + len(allele)) == allele


def genome_reading(fasta: pysam.FastaFile, indel: Indel) -> str:
    """Which spellings the genome allows: A1 as the reference, A2 as it, both, or neither."""
    first, second = fits(fasta, indel, indel.a1), fits(fasta, indel, indel.a2)
    return {(True, False): "a1_only", (False, True): "a2_only", (True, True): "both"}.get(
        (first, second), "neither"
    )


def right_roll(fasta: pysam.FastaFile, chrom: str, pos: int, ref: str, alt: str) -> int:
    """How many bases a left-aligned indel can move right: SPDI/VRS widen it by this much."""
    shorter, longer = sorted((ref, alt), key=len)
    if not longer.startswith(shorter):
        return -1
    moved = longer[len(shorter) :]
    start = pos - 1 + len(ref)  # 0-based first genome base after the reference allele
    window = fasta.fetch(chrom, start, start + ROLL_CAP)
    shift = 0
    while shift < len(window) and window[shift] == moved[shift % len(moved)]:
        shift += 1
    return shift


# --- bcftools norm --------------------------------------------------------------


NORM_SUMMARY = re.compile(r"Lines\s+(\S+):\s+(\S+)")


def bcftools_norm(
    indels: list[Indel], fasta: Path, work: Path, label: str
) -> tuple[list[tuple[int, str, str]], dict[str, Any]]:
    """Each indel's normalised (pos, ref, alt), in input order, and bcftools' own account."""
    vcf_in, vcf_out, log = (
        work / f"{label}.{suffix}" for suffix in ("in.vcf", "norm.vcf", "norm.log")
    )
    contigs = [line.split("\t") for line in Path(str(fasta) + ".fai").read_text().splitlines()]
    with vcf_in.open("w") as out:
        out.write("##fileformat=VCFv4.2\n")
        out.writelines(f"##contig=<ID={name},length={length}>\n" for name, length, *_ in contigs)
        out.write("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n")
        out.writelines(
            f"{i.chrom}\t{i.pos}\t{n}\t{i.a1}\t{i.a2}\t.\t.\t.\n" for n, i in enumerate(indels)
        )
    with log.open("w") as err:
        subprocess.run(
            [
                "bcftools",
                "norm",
                "-f",
                str(fasta),
                "-m-any",
                "-c",
                "w",
                "-Ov",
                "-o",
                str(vcf_out),
                str(vcf_in),
            ],
            stderr=err,
            check=True,
        )
    normalised: list[tuple[int, str, str] | None] = [None] * len(indels)
    with vcf_out.open() as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            _chrom, pos, ident, ref, alt = line.split("\t", 5)[:5]
            if normalised[int(ident)] is not None or "," in alt:
                raise SystemExit(f"{label}: bcftools wrote record {ident} twice or multi-allelic")
            normalised[int(ident)] = (int(pos), ref, alt)
    missing = [n for n, value in enumerate(normalised) if value is None]
    if missing:
        raise SystemExit(
            f"{label}: bcftools dropped {len(missing)} records, first {indels[missing[0]].alid}"
        )
    text = log.read_text()
    summary = NORM_SUMMARY.search(text)
    account = {
        "summary": dict(
            zip(summary.group(1).split("/"), map(int, summary.group(2).split("/")), strict=True)
        )
        if summary
        else None,
        "ref_mismatch_warnings": sum(
            1
            for line in text.splitlines()
            if "mismatch" in line.lower() and "lines" not in line.lower()
        ),
        "log": str(log),
    }
    vcf_in.unlink()
    vcf_out.unlink()
    return [value for value in normalised if value is not None], account


# --- per-source analysis --------------------------------------------------------


def trim(pos: int, ref: str, alt: str) -> tuple[int, str, str]:
    """Drop shared trailing bases, then shared leading ones down to one anchor base."""
    while len(ref) > 1 and len(alt) > 1 and ref[-1] == alt[-1]:
        ref, alt = ref[:-1], alt[:-1]
    while len(ref) > 1 and len(alt) > 1 and ref[0] == alt[0]:
        ref, alt, pos = ref[1:], alt[1:], pos + 1
    return pos, ref, alt


def _change_class(indel: Indel, pos: int, ref: str, alt: str) -> str:
    """How bcftools' answer differs: not at all, by trimming alone, by a shift alone, or both."""
    if (pos, ref, alt) == (indel.pos, indel.a1, indel.a2):
        return "unchanged"
    if (pos, ref, alt) == trim(indel.pos, indel.a1, indel.a2):
        return "trimmed"
    if (len(ref), len(alt)) == (len(indel.a1), len(indel.a2)):
        return "shifted"
    return "trimmed_and_shifted"


def _shape(indel: Indel) -> str:
    longer, shorter = (
        (indel.a1, indel.a2) if len(indel.a1) > len(indel.a2) else (indel.a2, indel.a1)
    )
    if not longer.startswith(shorter):
        return "complex"
    return "deletion" if longer == indel.a1 else "insertion"


def _example(store: dict[str, list[str]], key: str, value: str) -> None:
    if len(store[key]) < EXAMPLES:
        store[key].append(value)


def analyse(source: Source, fasta_path: Path, work: Path) -> dict[str, Any]:
    started = time.monotonic()
    fasta = pysam.FastaFile(str(fasta_path))
    primary = set(fasta.references)
    off_primary = Counter(i.origin for i in source.indels if i.chrom not in primary)
    source.indels = [i for i in source.indels if i.chrom in primary]
    normalised, account = bcftools_norm(source.indels, fasta_path, work, source.label)
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    examples: dict[str, list[str]] = defaultdict(list)
    groups: dict[str, list[Indel]] = defaultdict(list)
    rolls: dict[str, Counter[str]] = defaultdict(Counter)
    new_keys: dict[str, set[str]] = defaultdict(set)
    old_keys: dict[str, set[str]] = defaultdict(set)
    renamed: dict[str, str] = {}
    for indel, (pos, ref, alt) in zip(source.indels, normalised, strict=True):
        origin = indel.origin
        reading = genome_reading(fasta, indel)
        change = _change_class(indel, pos, ref, alt)
        shape = _shape(indel)
        new = f"{indel.chrom}:{pos}:{ref}:{alt}"
        counts[origin]["indels"] += 1
        counts[origin][f"shape_{shape}"] += 1
        counts[origin][f"genome_{reading}"] += 1
        counts[origin][f"genome_{shape}_{reading}"] += 1
        counts[origin][f"change_{change}"] += 1
        counts[origin][f"change_{shape}_{change}"] += 1
        if indel.lifted:
            counts[origin]["lifted"] += 1
            counts[origin][f"lifted_genome_{reading}"] += 1
            counts[origin][f"lifted_change_{change}"] += 1
        if (shape, reading) not in (("insertion", "a1_only"), ("deletion", "both")):
            _example(examples, f"{origin}_genome_{shape}_{reading}", indel.alid)
        if change != "unchanged":
            _example(examples, f"{origin}_{change}", f"{indel.alid} -> {new}")
        if reading in ("a1_only", "both"):
            rolls[origin][
                f"{shape} {_roll_bin(right_roll(fasta, indel.chrom, pos, ref, alt))}"
            ] += 1
        groups[new].append(indel)
        old_key, new_key = (
            join_key(indel.chrom, indel.pos, indel.a1, indel.a2),
            join_key(indel.chrom, pos, ref, alt),
        )
        old_keys[origin].add(old_key)
        new_keys[origin].add(new_key)
        if old_key != new_key:
            renamed[old_key] = new_key
    merges = _merges(groups, examples)
    return {
        "label": source.label,
        "kind": source.kind,
        "meta": _plain(source.meta),
        "n_variants": source.n_variants,
        "n_indels_off_primary": dict(off_primary),
        "n_trimmable_substitutions": source.n_trimmable_substitutions,
        "trimmable_substitution_examples": source.trimmable_substitution_examples,
        "by_origin": {origin: dict(sorted(c.items())) for origin, c in sorted(counts.items())},
        "right_roll": {origin: dict(c) for origin, c in sorted(rolls.items())},
        "merges": merges,
        "examples": dict(sorted(examples.items())),
        "bcftools": account,
        "seconds": round(time.monotonic() - started, 1),
        "_sets": {origin: (old_keys[origin], new_keys[origin]) for origin in old_keys},
        "_renamed": renamed,
    }


def _roll_bin(shift: int) -> str:
    if shift < 0:
        return "complex"
    if shift >= ROLL_CAP:
        return f">={ROLL_CAP}"
    for edge in (0, 1, 2, 5, 10, 20, 50, 100, 500):
        if shift <= edge:
            return f"<={edge}"
    return f"<{ROLL_CAP}"


def _merges(groups: dict[str, list[Indel]], examples: dict[str, list[str]]) -> dict[str, Any]:
    """ALIDs that normalise onto one: groups, the rows they hold, and which origins meet."""
    merged = Counter[str]()
    for new, members in groups.items():
        if len(members) < 2:
            continue
        mix = "+".join(sorted({m.origin for m in members}))
        merged[f"groups_{mix}"] += 1
        merged[f"alids_{mix}"] += len(members)
        merged["groups"] += 1
        merged["alids"] += len(members)
        merged["alids_lost"] += len(members) - 1
        _example(examples, f"merge_{mix}", " + ".join(m.alid for m in members) + f" -> {new}")
    return dict(sorted(merged.items()))


def _plain(value: Any) -> Any:
    if isinstance(value, Counter):
        return dict(sorted(value.items()))
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    return value


def run_one(kind: str, label: str, path: Path, fasta: Path, work: Path) -> dict[str, Any]:
    readers = {"store": read_store, "panel_table": read_panel_table, "lift": read_lift_source}
    source = readers[kind](label, path)
    print(f"{label}: {source.n_variants:,} variants, {len(source.indels):,} indels", flush=True)
    return analyse(source, fasta, work)


# --- across sources -------------------------------------------------------------


JOINED_ORIGINS = {
    "store": ("observed",),
    "panel_table": ("settled",),
    "lift": ("lift_plus", "lift_minus"),
}


def join_key(chrom: str, pos: int, first: str, second: str) -> str:
    """An indel's site and alleles, sorted: blind to which allele is the reference.

    Seven published Stores still sort their indels (converted from 0.2.0), so an
    ALID-level join would count that known deviation, not normalisation. Sorted,
    an insertion and the deletion of one sequence share a key in every source
    alike, so the difference before and after is normalisation's alone.
    """
    a, b = sorted((first, second))
    return f"{chrom}:{pos}:{a}:{b}"


def _joined(result: dict[str, Any]) -> tuple[set[str], set[str]]:
    old: set[str] = set()
    new: set[str] = set()
    for origin in JOINED_ORIGINS[result["kind"]]:
        before, after = result["_sets"].get(origin, (set(), set()))
        old |= before
        new |= after
    return old, new


def cross_joins(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Per pair of sources, the indels both hold, as variants, before and after normalisation.

    Before counts each variant once however many spellings of it the two share
    (each shared key mapped to its normal form), so a merge never reads as a lost join.
    """
    renamed: dict[str, str] = {}
    for result in results:
        renamed |= result["_renamed"]
    sets = {r["label"]: _joined(r) for r in results}
    rows = []
    for left, right in combinations(sorted(sets), 2):
        before = len({renamed.get(key, key) for key in sets[left][0] & sets[right][0]})
        after = len(sets[left][1] & sets[right][1])
        rows.append(
            {
                "pair": [left, right],
                "joined_before": before,
                "joined_after": after,
                "gained": after - before,
            }
        )
    return rows


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source-fasta", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--store", action="append", default=[], metavar="LABEL=PATH")
    parser.add_argument("--panel-table", action="append", default=[], metavar="LABEL=PATH")
    parser.add_argument("--lift-source", action="append", default=[], metavar="LABEL=PATH")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    header = artifact_header("benchmarks/measure_indel_normalisation.py", sys.argv)
    args.work.mkdir(parents=True, exist_ok=True)
    bcftools = subprocess.run(
        ["bcftools", "--version"], capture_output=True, text=True, check=True
    ).stdout.splitlines()[:2]
    reference = prepare_reference(args.source_fasta, args.work)
    fasta = Path(reference["derived"])
    jobs = [("store", *entry) for entry in labelled_stores(args.store)]
    jobs += [("panel_table", *entry) for entry in labelled_stores(args.panel_table)]
    jobs += [("lift", *entry) for entry in labelled_stores(args.lift_source)]
    with LoadSampler() as load, ProcessPoolExecutor(max_workers=min(args.workers, 16)) as pool:
        futures = [
            pool.submit(run_one, kind, label, path, fasta, args.work) for kind, label, path in jobs
        ]
        results = [future.result() for future in futures]
    joins = cross_joins(results)
    for result in results:
        del result["_sets"], result["_renamed"]
    write_artifact(
        args.output,
        {
            **header,
            "bcftools": bcftools,
            "command": "bcftools norm -f <derived> -m-any -c w",
            "reference": reference,
            "load": load.samples,
            "sources": results,
            "cross_joins": joins,
        },
    )


if __name__ == "__main__":
    main()
