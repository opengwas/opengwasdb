"""Measure the owner's alternative indel spelling: alphabetical alleles and an I/D flag (#479).

The owner asked (27 Nov 2026) whether an indel's ALID could keep the alphabetical
rule SNVs use and carry the reference fact in a fifth field:

    1:1000:A:AGG:I   the reference is the shorter allele (A)
    1:1000:A:AGG:D   the reference is the longer allele (AGG)

so A1, the effect allele, is the alphabetically first allele of every variant. This
script measures that scheme against today's reference-first spelling (ADR 0079) on
the Stores and panel indel-reference tables `measure_indel_normalisation.py`
measured, read through the same owners (`read_store`, `read_panel_table`):

- **Reference-first Stores.** For every indel row: the scheme's ALID (every one
  changes, by its fifth field), whether its allele order changes, which is exactly
  when **A1 flips** and its statistics would be re-signed (the reference sorts
  second), by provenance class and by shape; the flag (defined whenever the alleles
  differ in length); a round trip back to the reference-first ALID, which is what
  SPDI and VRS are computed from; and any two rows the scheme would spell alike.
- **Sorted Stores** (the converted ones recording `variant_table.indel_order`): their
  alleles are already alphabetical, so no A1 flips, but their rows do not say which
  allele is the reference. GRCh38 settles the flag only where one reading fits.
- **Equal-length substitutions** (`CC:TC`): no flag is defined; they keep four fields.
- **Panels.** A settled panel indel's scheme ALID is its table's sorted pair with the
  flag its `reference` column gives; an unsettled one has none. Joins between every
  reference-first Store and every panel, and between Stores, are counted in both
  spellings, on 64-bit hashes of the ALIDs.
- **Prefix twins.** Sites where one Store holds both flags of one sorted pair: an
  insertion and the deletion of one sequence, which any consumer that drops the
  fifth field reads as one variant.

`flag_alid` and `reference_first` are measurement-only: no owner of the scheme exists.

Processes: the parent and at most 7 pool workers.

Usage:

    pixi run -e dev python benchmarks/measure_indel_flag_scheme.py \\
        --source-fasta /data/opengwasdb/work/ogld/scratch/10/downloads/hg38.fa.gz \\
        --work /data/opengwasdb/work/orchestrate/opengwasdb-367/scratch/479 \\
        --store OGS-00011=/data/opengwasdb/stores/OGS-00011/store.opengwasdb ... \\
        --observed-predecessor OGS-00009=.../replaced/20261023T190459Z/store.opengwasdb \\
        --panel-table ukb-eur=/data/opengwasdb/reference/ld/ukb/indel_reference.tsv.gz ...
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pysam

from benchmarks._artifact import artifact_header, labelled_stores, write_artifact
from benchmarks.measure_indel_normalisation import (
    Indel,
    Source,
    prepare_reference,
    read_panel_table,
    read_store,
    reading,
    reference_parser,
    shape,
)
from opengwasdb.variants.normalise import canonical_alid, sorted_alid_alleles

DEFAULT_OUTPUT = Path("docs/benchmark-output/opengwasdb_479_indel_flag_scheme.json")
MAX_WORKERS = 7
EXAMPLES = 5


def flag_alid(chrom: str, pos: int, ref: str, alt: str) -> str:
    """The scheme's ALID for an indel whose reference is ``ref``: measurement-only."""
    first, second = sorted_alid_alleles(ref, alt)
    if len(ref) == len(alt):
        raise ValueError(f"{chrom}:{pos}:{ref}:{alt}: alleles of one length take no flag")
    return f"{chrom}:{pos}:{first}:{second}:{'I' if len(ref) < len(alt) else 'D'}"


def reference_first(scheme: str) -> str:
    """The reference-first ALID a scheme ALID names: the shorter allele is the reference
    under `I`, the longer under `D`. What SPDI and VRS are computed from."""
    chrom, pos, first, second, flag = scheme.split(":")
    shorter, longer = sorted((first, second), key=len)
    ref, alt = (shorter, longer) if flag == "I" else (longer, shorter)
    return canonical_alid(chrom, pos, ref, alt)


def _hashes(alids: list[str]) -> np.ndarray:
    return np.unique(
        np.fromiter(
            (int.from_bytes(hashlib.blake2b(a.encode(), digest_size=8).digest()) for a in alids),
            dtype=np.uint64,
            count=len(alids),
        )
    )


class Tally:
    def __init__(self) -> None:
        self.counts: dict[str, Counter[str]] = defaultdict(Counter)
        self.examples: dict[str, list[Any]] = defaultdict(list)

    def example(self, key: str, value: Any) -> None:
        if len(self.examples[key]) < EXAMPLES:
            self.examples[key].append(value)


def _declared(indel: Indel, tally: Tally, scheme_of: dict[str, str]) -> tuple[str, str]:
    """One reference-first row: today's ALID and the scheme's, with every count."""
    counts = tally.counts[indel.cls]
    counts["indels"] += 1
    form = shape(indel.a1, indel.a2)
    counts[f"shape_{form}"] += 1
    if min(len(indel.a1), len(indel.a2)) > 1:
        counts["both_alleles_longer_than_1"] += 1
    today = canonical_alid(indel.chrom, indel.pos, indel.a1, indel.a2)
    scheme = flag_alid(indel.chrom, indel.pos, indel.a1, indel.a2)
    counts[f"flag_{scheme[-1]}"] += 1
    if sorted_alid_alleles(indel.a1, indel.a2)[0] != indel.a1:
        counts["a1_flips"] += 1
        counts[f"a1_flips_{form}"] += 1
        tally.example(f"{indel.cls}_a1_flip_{form}", [today, scheme])
    if reference_first(scheme) != today:
        counts["round_trip_failures"] += 1
        tally.example("round_trip_failure", [today, scheme])
    if scheme_of.setdefault(scheme, today) != today:
        counts["scheme_collisions"] += 1
        tally.example("scheme_collision", [scheme_of[scheme], today, scheme])
    return today, scheme


def _sorted_row(indel: Indel, tally: Tally, fasta: pysam.FastaFile) -> None:
    """One sorted row: the flag exists only where GRCh38 allows exactly one reading."""
    counts = tally.counts[indel.cls]
    counts["indels"] += 1
    seen = reading(fasta, indel)
    counts[f"genome_reading_{seen}"] += 1
    if seen in ("a1", "a2"):
        counts["flag_settled_by_genome"] += 1
    else:
        counts["flag_unsettled"] += 1


def _prefix_twins(scheme_of: dict[str, str], tally: Tally) -> None:
    """Sites where the Store holds both flags of one sorted pair: an insertion and the
    deletion of one sequence. A consumer that drops the fifth field reads them as one
    variant, as sorted spelling did before ADR 0079; each such twin is one key two
    variants share."""
    flags = Counter(scheme.rsplit(":", 1)[0] for scheme in scheme_of)
    twins = [prefix for prefix, n in flags.items() if n > 1]
    tally.counts["all_rows"]["prefix_twins"] = len(twins)
    for prefix in twins[:EXAMPLES]:
        tally.example("prefix_twin", [scheme_of[f"{prefix}:I"], scheme_of[f"{prefix}:D"]])


def measure_store(job: tuple[str, Path, Path | None, Path]) -> dict[str, Any]:
    label, store, predecessor, fasta_path = job
    source = read_store(label, store, predecessor)
    tally = Tally()
    observed_today: list[str] = []
    observed_scheme: list[str] = []
    if source.sorted_spelling:
        fasta = pysam.FastaFile(str(fasta_path))
        for indel in source.indels:
            _sorted_row(indel, tally, fasta)
    else:
        scheme_of: dict[str, str] = {}
        for indel in source.indels:
            pair = _declared(indel, tally, scheme_of)
            if indel.cls == "observed":
                observed_today.append(pair[0])
                observed_scheme.append(pair[1])
        _prefix_twins(scheme_of, tally)
    return {
        "label": label,
        "kind": "sorted" if source.sorted_spelling else "reference_first",
        "meta": source.meta,
        "n_variants": source.n_variants,
        "counts": {cls: dict(sorted(c.items())) for cls, c in sorted(tally.counts.items())},
        "examples": dict(tally.examples),
        "_today": _hashes(observed_today),
        "_scheme": _hashes(observed_scheme),
    }


def measure_panel(job: tuple[str, Path]) -> dict[str, Any]:
    label, table = job
    source: Source = read_panel_table(label, table)
    tally = Tally()
    today: list[str] = []
    scheme: list[str] = []
    for indel in source.indels:
        counts = tally.counts[indel.cls]
        counts["indels"] += 1
        if indel.cls != "settled":
            continue  # no reference: no reference-first ALID today, no flag under the scheme
        # The table's own sorted pair and the flag its `reference` column gives.
        first, second = sorted_alid_alleles(indel.a1, indel.a2)
        flag = "I" if len(indel.a1) < len(indel.a2) else "D"
        from_table = f"{indel.chrom}:{indel.pos}:{first}:{second}:{flag}"
        alid = canonical_alid(indel.chrom, indel.pos, indel.a1, indel.a2)
        if from_table != flag_alid(indel.chrom, indel.pos, indel.a1, indel.a2):
            counts["table_flag_disagrees"] += 1
        if reference_first(from_table) != alid:
            counts["round_trip_failures"] += 1
        counts["a1_flips"] += first != indel.a1
        today.append(alid)
        scheme.append(from_table)
    return {
        "label": label,
        "kind": "panel_table",
        "meta": source.meta,
        "counts": {cls: dict(sorted(c.items())) for cls, c in sorted(tally.counts.items())},
        "_today": _hashes(today),
        "_scheme": _hashes(scheme),
    }


def joins(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Variants two reference-first sources share, counted in both spellings."""
    joinable = [r for r in results if r["kind"] in ("reference_first", "panel_table")]
    rows = []
    for left, right in combinations(joinable, 2):
        if left["kind"] == right["kind"] == "panel_table":
            continue
        today = len(np.intersect1d(left["_today"], right["_today"], assume_unique=True))
        scheme = len(np.intersect1d(left["_scheme"], right["_scheme"], assume_unique=True))
        rows.append({"pair": [left["label"], right["label"]], "today": today, "scheme": scheme})
    return rows


def a1_flip_table(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    table = []
    for result in results:
        if result["kind"] == "panel_table":
            continue
        counts = result["counts"]
        indels = sum(c.get("indels", 0) for c in counts.values())
        flips = sum(c.get("a1_flips", 0) for c in counts.values())
        observed = counts.get("observed", {})
        table.append(
            {
                "store": result["label"],
                "kind": result["kind"],
                "indels": indels,
                "a1_flips": flips,
                "observed_indels": observed.get("indels", 0),
                "observed_a1_flips": observed.get("a1_flips", 0),
                "observed_deletions": observed.get("shape_deletion", 0),
                "equal_length_substitutions": result["meta"]["equal_length_substitutions"],
                "prefix_twins": counts.get("all_rows", {}).get("prefix_twins", 0),
            }
        )
    return table


def _jobs(args: argparse.Namespace, fasta: Path) -> tuple[list[Any], list[Any]]:
    predecessors = dict(labelled_stores(args.observed_predecessor))
    stores = [
        (label, path, predecessors.get(label), fasta) for label, path in labelled_stores(args.store)
    ]
    panels = list(labelled_stores(args.panel_table))
    return stores, panels


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    parser = reference_parser(__doc__, "--store", "--observed-predecessor", "--panel-table")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    if not args.store:
        raise SystemExit("name at least one --store")
    if not 1 <= args.workers <= MAX_WORKERS:
        raise SystemExit(f"--workers must be 1 to {MAX_WORKERS} (the 16-process cap)")
    header = artifact_header("benchmarks/measure_indel_flag_scheme.py", argv)
    started = time.monotonic()
    reference = prepare_reference(args.source_fasta, args.work)
    stores, panels = _jobs(args, Path(reference["derived"]))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(measure_store, stores)) + list(pool.map(measure_panel, panels))
    joined = joins(results)
    flips = a1_flip_table(results)
    for result in results:
        del result["_today"], result["_scheme"]
    write_artifact(
        args.output,
        {
            **header,
            "reference": reference,
            "workers": args.workers,
            "seconds": round(time.monotonic() - started, 1),
            "a1_flips": flips,
            "joins": joined,
            "joins_differ": [row for row in joined if row["today"] != row["scheme"]],
            "sources": results,
        },
    )


if __name__ == "__main__":
    main()
