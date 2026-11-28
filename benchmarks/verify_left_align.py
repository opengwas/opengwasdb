"""Verify `opengwasdb.variants.left_align` against `bcftools norm -f` on real indels (#479).

ADR 0108's owner of an indel's VCF normal form, `normalise_indel`, is held to
`bcftools norm -f <GRCh38> -m-any -c e` (bcftools 1.24) on indels the published
Stores hold. The default suite cannot do this: it needs the 3 GB FASTA.

**The rows.** Every indel of each `--store`, read through the Variant Table's
owner (`iter_variant_records`, as `measure_indel_normalisation.py` reads them). Rows
whose declared reference GRCh38 does not carry must make `normalise_indel` raise
`ReferenceAlleleMismatch`; they are checked apart, since `-c e` aborts on one. The
rest go through bcftools, and `--n` rows are compared: **every row bcftools respells,
and then a seeded random sample of the rows it leaves alone**, so the check is weighted
towards the rows that move. A row agrees when `normalise_indel` gives bcftools' exact
`(pos, ref, alt)`.

**The digest.** `FastaSequence.digest()` on the derived FASTA (primary contigs, Store
labels, upper case; `measure_indel_normalisation.prepare_reference`) must equal the
digest this script computes, by its own streaming parse, from the LD import's
gzip-compressed, soft-masked, `chr`-named source: the definition says neither
naming, case, line width nor compression enters it.

Processes: the parent and one `bcftools` at a time.

Usage:

    pixi run -e dev python benchmarks/verify_left_align.py \\
        --source-fasta /data/opengwasdb/work/ogld/scratch/10/downloads/hg38.fa.gz \\
        --work /data/opengwasdb/work/orchestrate/opengwasdb-367/scratch/479 \\
        --store OGS-00011=/data/opengwasdb/stores/OGS-00011/store.opengwasdb \\
        --store OGS-00004=/data/opengwasdb/stores/OGS-00004/store.opengwasdb \\
        --output docs/benchmark-output/opengwasdb_479_left_align_verification.json
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import random
import sys
import time
from collections import Counter
from contextlib import closing
from pathlib import Path
from typing import Any

import pysam

from benchmarks._artifact import artifact_header, labelled_stores, write_artifact
from benchmarks.measure_indel_normalisation import (
    PRIMARY,
    bcftools_norm,
    fits,
    prepare_reference,
    read_store_indels,
)
from opengwasdb.store_reader.identity import chromosome_sort_key
from opengwasdb.variants.left_align import (
    FastaSequence,
    ReferenceAlleleMismatch,
    normalise_indel,
)

DEFAULT_OUTPUT = Path("docs/benchmark-output/opengwasdb_479_left_align_verification.json")
EXAMPLES = 8


def streamed_digest(source: Path) -> str:
    """`FastaSequence.digest`'s definition, computed apart: one pass over the gzip FASTA."""
    contigs: dict[str, tuple[int, Any]] = {}
    label: str | None = None
    with gzip.open(source, "rt") as stream:
        for line in stream:
            if line.startswith(">"):
                label = PRIMARY.get(line[1:].split()[0])
                if label is not None:
                    contigs[label] = (0, hashlib.sha256())
            elif label is not None:
                bases = line.strip().upper()
                length, digest = contigs[label]
                digest.update(bases.encode("ascii"))
                contigs[label] = (length + len(bases), digest)
    lines = hashlib.sha256()
    for name in sorted(contigs, key=chromosome_sort_key):
        length, digest = contigs[name]
        lines.update(f"{name}\t{length}\t{digest.hexdigest()}\n".encode("ascii"))
    return lines.hexdigest()


def verify(
    stores: list[tuple[str, Path]], fasta_path: Path, work: Path, n: int, seed: int
) -> dict[str, Any]:
    fasta = pysam.FastaFile(str(fasta_path))
    matching: list[tuple[str, int, str, str]] = []
    mismatching: list[tuple[str, int, str, str]] = []
    per_store: dict[str, int] = {}
    for label, store in stores:
        count = 0
        for indel in read_store_indels(store):
            row = (indel.chrom, indel.pos, indel.a1, indel.a2)
            (matching if fits(fasta, indel.chrom, indel.pos, indel.a1) else mismatching).append(row)
            count += 1
        per_store[label] = count
    normal, account = bcftools_norm(matching, fasta_path, work, "verify_left_align")
    respelt = [
        i for i, (row, out) in enumerate(zip(matching, normal, strict=True)) if row[1:] != out
    ]
    kept = sorted(set(range(len(matching))) - set(respelt))
    random.Random(seed).shuffle(kept)
    chosen = respelt + kept[: max(0, n - len(respelt))]

    tally: Counter[str] = Counter()
    disagreements: list[dict[str, Any]] = []
    examples: list[dict[str, Any]] = []
    with closing(FastaSequence(fasta_path)) as sequence:
        for i in chosen:
            chrom, pos, ref, alt = matching[i]
            ours = normalise_indel(chrom, pos, ref, alt, sequence=sequence)
            theirs = normal[i]
            moved = "respelt" if (pos, ref, alt) != theirs else "unchanged"
            tally[f"{moved}_checked"] += 1
            if ours == theirs:
                tally[f"{moved}_agree"] += 1
                if moved == "respelt" and len(examples) < EXAMPLES:
                    examples.append({"given": matching[i], "normal_form": list(theirs)})
            else:
                disagreements.append(
                    {"given": matching[i], "bcftools": list(theirs), "normalise_indel": list(ours)}
                )
        for chrom, pos, ref, alt in mismatching:
            try:
                normalise_indel(chrom, pos, ref, alt, sequence=sequence)
            except ReferenceAlleleMismatch:
                tally["reference_mismatch_refused"] += 1
            else:
                disagreements.append({"given": [chrom, pos, ref, alt], "expected": "refused"})
        digest = sequence.digest()
    return {
        "indels_read": per_store,
        "reference_matching": len(matching),
        "reference_mismatching": len(mismatching),
        "bcftools": account,
        "bcftools_respelt": len(respelt),
        "checked": len(chosen),
        "tally": dict(sorted(tally.items())),
        "disagreements": disagreements,
        "respelt_examples": examples,
        "digest": digest,
    }


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source-fasta", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--store", action="append", required=True, metavar="LABEL=PATH")
    parser.add_argument("--n", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=479)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    header = artifact_header("benchmarks/verify_left_align.py", argv)
    started = time.monotonic()
    reference = prepare_reference(args.source_fasta, args.work)
    result = verify(
        labelled_stores(args.store), Path(reference["derived"]), args.work, args.n, args.seed
    )
    source_digest = streamed_digest(args.source_fasta)
    result["digest_from_source_stream"] = source_digest
    result["digest_agrees"] = source_digest == result["digest"]
    result["agrees"] = not result["disagreements"] and result["digest_agrees"]
    write_artifact(
        args.output,
        {
            **header,
            "reference": reference,
            "seconds": round(time.monotonic() - started, 1),
            **result,
        },
    )
    if not result["agrees"]:
        raise SystemExit("normalise_indel disagrees with bcftools, or the digests differ")


if __name__ == "__main__":
    main()
