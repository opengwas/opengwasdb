"""Measure dbSNP's rsids, joined on the CPRA, on the published Stores (#524, ADR 0110).

From 0.4.0 a Store names each variant by the rsid dbSNP gives its CPRA, and indexes
rsids as integers with a per-Store alias index for merged rsids. This measures, on every
Store `measure_ref_alt.py` measured (`docs/benchmark-output/opengwasdb_517_ref_alt.json`),
what that changes, before the build lands.

**The reading path is `measure_ref_alt.py`'s.** Each Store's rows come from the Variant
Table's owner, `iter_variant_records`, and an indel's spelling from the manifest's
conversion deviations (a converted Store's indels are sorted, `variant_table.indel_order`;
every other Store's indel names its reference first, ADR 0079), exactly as
`measure_ref_alt.measure_store` reads them. Each row is then given the CPRA option C
gives it, through ogquery's owner rather than `measure_ref_alt`'s classification:

- an SNV or substitution: `to_cpra` with no reference declared (the ALID's alleles are
  sorted); SNVs in bulk, by `to_cpra_snvs`, which gives `to_cpra`'s verdict row for row;
- an indel in a reference-first Store: `to_cpra` with A1 declared;
- an indel in a sorted Store: the allele GRCh38 carries at the position is declared, as
  `measure_ref_alt.classify_indels` reads it, found by asking `to_cpra` with each allele
  declared; an indel both or neither of whose alleles the genome carries forms none
  (`indel_unsettled`, `indel_neither`);

The script reads no reference base and spells no CPRA itself: ogquery does both.
- a row off the 25 primary contigs forms none (`contig_not_primary`).

Each CPRA is joined to the derived dbSNP table (`opengwasdb.variants.dbsnp.DbsnpRsids`,
written by `opengwasdb derive-dbsnp-rsids`), and per Store this records:

- the variants dbSNP names, and those it does not (absent, disputed, or no CPRA);
- the names that change from the Store's own: kept, changed (and of those, how many the
  Store spelt by a merged rsid whose current rsid is dbSNP's), gained, and lost;
- #398's cases, on OGS-00011 only (`--scan-398`, the every-4th-source scan, which covered
  that Store; every other Store records ``"measured": false`` and why): each case's ALID
  found in the Store by its scan hash (Python's `hash` under `PYTHONHASHSEED=0`, as the
  scan computed it), and what dbSNP names its CPRA;
- the CPRAs dbSNP gives two current rsids;
- the integer rsid index's size at uint32 and at uint64, and the alias index's, against
  0.3's `variant_rsid_bytes.npy` + `variant_rsid_rows.npy` as they stand on disk. These
  are **projections from the 0.3 Variant Table** (`SIZE_BASIS`), not a 0.4.0 build's
  sizes: each named row is one entry, so two rows spelling one 0.4.0 variant count twice
  (``rsid_index_entries_sharing_a_cpra`` counts them, by a 64-bit hash of each CPRA),
  and a sorted Store's indel is given the allele GRCh38 carries as declared
  (``cpra.indel_reference_inferred``), where §4.0 forms none;
- the join's cost at build time: the lookup, the rsid index's sort and the alias filter,
  apart from reading the table and forming the CPRAs (which are #517's, measured there).

Processes: the parent and at most `--workers` pool workers.

Usage:

    SCAN=/data/opengwasdb/work/orchestrate/opengwasdb-367/scratch/398
    PYTHONHASHSEED=0 pixi run -e dev python benchmarks/measure_dbsnp_rsids.py \\
        --derived /data/opengwasdb/reference/dbsnp/157/derived/cpra-rsids-v2 \\
        --byte-genome /data/opengwasdb/reference/grch38/GRCh38.primary.bytes \\
        --scan-398 OGS-00011=$SCAN/reduce_4.json \\
        --store OGS-00011=/data/opengwasdb/stores/OGS-00011/store.opengwasdb ... --workers 7
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from array import array
from collections import Counter, defaultdict
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from itertools import islice
from pathlib import Path
from typing import Any, Final, Literal

import numpy as np
from ogquery.cpra import (
    DECLARED_REF_CODES,
    CpraResult,
    CpraStatus,
    to_cpra,
    to_cpra_snvs,
)
from ogquery.genome import ByteGenome
from ogquery.identity import VALID_BASES

from benchmarks._artifact import artifact_header, labelled_stores, write_artifact
from opengwasdb.variants.dbsnp import (
    RSID_DTYPE,
    RSID_MAX,
    DbsnpRsids,
    alias_index,
    rsid_index,
)
from opengwasdb.variants.legacy_table import iter_variant_records

DEFAULT_OUTPUT = Path("docs/benchmark-output/opengwasdb_524_dbsnp_rsids.json")
CHUNK = 1_000_000
EXAMPLES = 8
NPY_HEADER = 128  # bytes: numpy's header for a 1-D array of this size

#: What the index sizes are: projections from the 0.3 Variant Table, not a 0.4.0 build.
SIZE_BASIS = (
    "projection from the 0.3 Variant Table's rows, not 0.4.0 CPRAs: each named row is one "
    "entry, so two rows that spell one 0.4.0 variant are counted twice "
    "(rsid_index_entries_sharing_a_cpra), and a sorted Store's indel is given the allele "
    "GRCh38 carries as its declared reference (counts cpra.indel_reference_inferred), "
    "where spec 4.0 forms no CPRA for an indel none declared"
)

#: #398's cases on a Store its scan did not cover.
CASES_398_NOT_MEASURED = {
    "measured": False,
    "why": "#398's scan (reduce_4.json, every 4th source) covered OGS-00011 only, so its "
    "case ALIDs were measured there and nowhere else",
}
_HASH_MASK = 0xFFFFFFFFFFFFFFFF


@dataclass(frozen=True)
class Job:
    label: str
    path: Path
    derived: Path
    genome: Path
    scan_398: Path | None


@dataclass
class Tally:
    counts: Counter[str] = field(default_factory=Counter)
    examples: dict[str, list[Any]] = field(default_factory=lambda: defaultdict(list))

    def add(self, name: str, n: int = 1, example: Any = None) -> None:
        self.counts[name] += n
        if example is not None and len(self.examples[name]) < EXAMPLES:
            self.examples[name].append(example)


# --- each row's CPRA, as option C gives it -------------------------------------------


def _indel_reading(
    record: Any, genome: ByteGenome, sorted_spelling: bool
) -> tuple[str, CpraResult | None]:
    """Which allele the Store declares the reference, as `measure_ref_alt` reads it, and
    `to_cpra`'s answer with it declared. A reference-first Store's A1 is its reference
    (ADR 0079). A sorted Store's indel declares none, so this projection asks `to_cpra`
    with each allele declared and takes the one GRCh38 carries: ``"neither"`` where both
    are refused as not the genome's, ``"both"`` where both form."""
    if not sorted_spelling:
        return "a1", _to_cpra(record, genome, "a1")
    answers = {side: _to_cpra(record, genome, side) for side in ("a1", "a2")}
    fits = [side for side, result in answers.items() if result.status not in _NOT_CARRIED]
    if len(fits) == 1:
        return fits[0], answers[fits[0]]
    return ("neither" if not fits else "both"), None


#: The statuses that say a declared allele is not what GRCh38 carries at the position.
_NOT_CARRIED: Final = frozenset({CpraStatus.REF_MISMATCH, CpraStatus.OFF_SEQUENCE})


def _to_cpra(record: Any, genome: ByteGenome, declared: Literal["a1", "a2"] | None) -> CpraResult:
    return to_cpra(
        record.chromosome,
        record.position,
        record.effect_allele,
        record.other_allele,
        sequence=genome,
        declared_ref=declared,
    )


def form_cpras(
    records: list[Any], genome: ByteGenome, sorted_spelling: bool, tally: Tally
) -> list[str | None]:
    """Each record's CPRA, or None where option C forms none (counted by reason)."""
    cpras: list[str | None] = [None] * len(records)
    snvs: dict[str, list[int]] = defaultdict(list)
    held = set(genome.contigs)
    for i, record in enumerate(records):
        a1, a2 = record.effect_allele, record.other_allele
        if record.chromosome not in held:
            tally.add("no_cpra.contig_not_primary")
        elif len(a1) == 1 and len(a2) == 1 and {a1, a2} <= VALID_BASES and a1 != a2:
            snvs[record.chromosome].append(i)
        else:
            cpras[i] = _form_one(record, genome, sorted_spelling, tally)
    for chrom, which in snvs.items():
        _form_snvs(chrom, [records[i] for i in which], which, genome, cpras, tally)
    return cpras


def _form_one(record: Any, genome: ByteGenome, sorted_spelling: bool, tally: Tally) -> str | None:
    if len(record.effect_allele) == len(record.other_allele):
        result = _to_cpra(record, genome, None)
    else:
        reading, answer = _indel_reading(record, genome, sorted_spelling)
        if answer is None:
            tally.add(f"no_cpra.indel_{'neither' if reading == 'neither' else 'unsettled'}")
            return None
        if sorted_spelling:
            # §4.0 forms no CPRA for an indel none declared; this projection takes the
            # allele GRCh38 carries as declared, as measure_ref_alt does.
            tally.add("cpra.indel_reference_inferred")
        result = answer
    if result.cpra is None:
        tally.add(f"no_cpra.{result.status}")
    return result.cpra


def _form_snvs(
    chrom: str,
    rows: list[Any],
    which: list[int],
    genome: ByteGenome,
    cpras: list[str | None],
    tally: Tally,
) -> None:
    """SNVs with no reference declared, by ogquery's `to_cpra_snvs`: REF is the allele
    the genome carries, and a row neither of whose alleles it carries is
    `allele_not_reference`; each CPRA is spelt by ogquery."""
    answer = to_cpra_snvs(
        chrom,
        np.array([r.position for r in rows], dtype=np.int64),
        np.frombuffer("".join(r.effect_allele for r in rows).encode("ascii"), dtype=np.uint8),
        np.frombuffer("".join(r.other_allele for r in rows).encode("ascii"), dtype=np.uint8),
        np.full(len(rows), DECLARED_REF_CODES[None], dtype=np.uint8),
        genome=genome,
    )
    for i, cpra, status in zip(which, answer.cpra.tolist(), answer.status.tolist(), strict=True):
        if cpra is None:
            tally.add(f"no_cpra.{status}")
        cpras[i] = cpra


# --- the names, against the Store's own -----------------------------------------------


def _store_rsid(cell: str | None, tally: Tally) -> int | None:
    if cell is None:
        return None
    if not cell.startswith("rs") or not cell[2:].isdigit():
        tally.add("store_rsid_not_rs", example=cell)
        return None
    return int(cell[2:])


class Names:
    """Counts each row's dbSNP name against the Store's, and keeps dbSNP's per row."""

    def __init__(self, table: DbsnpRsids, tally: Tally) -> None:
        self.table = table
        self.tally = tally
        self.row_rsid = array("I")
        self.row_named = array("B")
        # Each named row's CPRA, hashed: two rows of one CPRA are one 0.4.0 variant.
        self.named_cpra_hash = array("q")
        self.join_seconds = 0.0

    def add(self, records: list[Any], cpras: list[str | None]) -> None:
        formed = [i for i, c in enumerate(cpras) if c is not None]
        asked = [c for c in cpras if c is not None]
        started = time.perf_counter()
        found = self.table.lookup(asked)
        self.join_seconds += time.perf_counter() - started
        rsid = np.zeros(len(records), dtype=np.uint32)
        named = np.zeros(len(records), dtype=bool)
        disputed = np.zeros(len(records), dtype=bool)
        rsid[formed], named[formed], disputed[formed] = found.rsid, found.named, found.disputed
        self.row_rsid.extend(rsid.tolist())
        self.row_named.extend(named.astype(np.uint8).tolist())
        self.named_cpra_hash.extend(hash(asked[j]) for j in np.flatnonzero(found.named).tolist())
        for i, record in enumerate(records):
            self._compare(record, cpras[i], int(rsid[i]) if named[i] else None, bool(disputed[i]))

    def _compare(self, record: Any, cpra: str | None, db: int | None, disputed: bool) -> None:
        store = _store_rsid(record.rsid, self.tally)
        self.tally.add("variants")
        if cpra is None:
            self.tally.add("names.no_cpra_store_named" if store else "names.no_cpra_unnamed")
            return
        self.tally.add("disputed" if disputed else ("dbsnp_named" if db else "dbsnp_absent"))
        if store is None:
            self.tally.add(
                "names.gained"
                if db
                else ("names.none_disputed" if disputed else "names.none_absent"),
                example=[cpra, f"rs{db}"] if db else None,
            )
        elif db is None:
            self.tally.add(
                "names.lost_disputed" if disputed else "names.lost_absent",
                example=[cpra, record.rsid],
            )
        elif db == store:
            self.tally.add("names.kept")
        else:
            merged = self._merged_into(store) == db
            self.tally.add("names.changed", example=[cpra, record.rsid, f"rs{db}"])
            self.tally.add("names.changed_store_name_merged_into_dbsnps", n=int(merged))

    def _merged_into(self, rsid: int) -> int | None:
        merged = self.table.merged_rsid
        if rsid > RSID_MAX:
            return None
        # A typed scalar: a Python int makes searchsorted cast the whole memmap per call.
        at = int(np.searchsorted(merged, RSID_DTYPE.type(rsid)))
        if at < len(merged) and int(merged[at]) == rsid:
            return int(self.table.merged_current_rsid[at])
        return None


# --- #398's cases ----------------------------------------------------------------------


def _scan_cases(path: Path) -> tuple[dict[int, list[set[int]]], dict[int, list[set[int]]]]:
    """The scan's case-1 ALIDs and case-2 ALIDs, by hash, with the names sources gave."""
    scan = json.loads(path.read_text())
    case1: dict[int, list[set[int]]] = defaultdict(list)
    for h, _order, names in scan["res1"]:
        case1[h].append(set(names))
    case2: dict[int, list[set[int]]] = defaultdict(list)
    for h, names0, names1, _named in scan["res2"]:
        case2[h].append(set(names0) | set(names1))
    return case1, case2


def _case_outcome(names: set[int], cpra: str | None, db: int | None, disputed: bool) -> str:
    if cpra is None:
        return "no_cpra"
    if disputed:
        return "dbsnp_disputed"
    if db is None:
        return "dbsnp_names_none"
    return "dbsnp_names_one_of_the_sources" if db in names else "dbsnp_names_another"


class Cases398:
    """#398's case ALIDs met in this Store, and what dbSNP names each one's CPRA."""

    def __init__(self, path: Path) -> None:
        if os.environ.get("PYTHONHASHSEED") != "0":
            raise SystemExit("--scan-398 needs PYTHONHASHSEED=0: the scan hashed ALIDs under it")
        self.case1, self.case2 = _scan_cases(path)
        self.wanted = set(self.case1) | set(self.case2)
        self.met: dict[int, tuple[str | None, int | None, bool]] = {}

    def add(self, records: list[Any], cpras: list[str | None], table: DbsnpRsids) -> None:
        hits = [i for i, r in enumerate(records) if hash(r.alid) & _HASH_MASK in self.wanted]
        found = table.lookup([c for c in (cpras[i] for i in hits) if c is not None])
        it = iter(range(len(found.rsid)))
        for i in hits:
            if cpras[i] is None:
                self.met[hash(records[i].alid) & _HASH_MASK] = (None, None, False)
                continue
            j = next(it)
            db = int(found.rsid[j]) if found.named[j] else None
            self.met[hash(records[i].alid) & _HASH_MASK] = (cpras[i], db, bool(found.disputed[j]))

    def summary(self) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for name, cases in (("case_1", self.case1), ("case_2", self.case2)):
            outcomes: Counter[str] = Counter()
            for h, name_sets in cases.items():
                names = set().union(*name_sets)
                outcome = (
                    "alid_not_in_store" if h not in self.met else _case_outcome(names, *self.met[h])
                )
                outcomes[outcome] += 1
            result[name] = {"alids": len(cases), "outcomes": dict(sorted(outcomes.items()))}
        return {"measured": True, **result}


# --- one Store -------------------------------------------------------------------------


def _chunks(records: Iterator[Any]) -> Iterator[list[Any]]:
    while chunk := list(islice(records, CHUNK)):
        yield chunk


def _sorted_spelling(manifest: dict[str, Any]) -> bool:
    """As `measure_ref_alt.measure_store` reads it."""
    converted = manifest.get("provenance", {}).get("converted_from")
    deviations = converted.get("deviations", []) if isinstance(converted, dict) else []
    return "variant_table.indel_order" in deviations


def _sizes(store: Path, names: Names, table: DbsnpRsids) -> tuple[dict[str, Any], dict[str, float]]:
    row_rsid = np.frombuffer(names.row_rsid, dtype=np.uint32)
    row_named = np.frombuffer(names.row_named, dtype=np.uint8).astype(bool)
    started = time.perf_counter()
    values, rows = rsid_index(row_rsid, row_named)
    index_seconds = time.perf_counter() - started
    started = time.perf_counter()
    merged, _current = alias_index(table.merged_rsid, table.merged_current_rsid, np.unique(values))
    alias_seconds = time.perf_counter() - started
    old = sum(
        (store / n).stat().st_size
        for n in ("variant_rsid_bytes.npy", "variant_rsid_rows.npy")
        if (store / n).exists()
    )
    n, a = len(values), len(merged)
    hashes = np.frombuffer(names.named_cpra_hash, dtype=np.int64)
    sizes = {
        "basis": SIZE_BASIS,
        "rsid_index_entries": n,
        "rsid_index_entries_sharing_a_cpra": int(len(hashes) - len(np.unique(hashes))),
        "rsid_index_bytes_uint32": 2 * NPY_HEADER + n * 4 + n * 4,
        "rsid_index_bytes_uint64": 2 * NPY_HEADER + n * 8 + n * 4,
        "alias_pairs": a,
        "alias_index_bytes_uint32": 2 * NPY_HEADER + a * 8,
        "alias_index_bytes_uint64": 2 * NPY_HEADER + a * 16,
        "rsid_index_bytes_0_3": old,
        "rows_dtype": str(rows.dtype),
    }
    return sizes, {"rsid_index_sort": index_seconds, "alias_filter": alias_seconds}


def measure_store(job: Job) -> dict[str, Any]:
    manifest = json.loads((job.path / "manifest.json").read_text())
    sorted_spelling = _sorted_spelling(manifest)
    table, tally = DbsnpRsids(job.derived), Tally()
    names = Names(table, tally)
    cases = Cases398(job.scan_398) if job.scan_398 else None
    seconds: dict[str, float] = defaultdict(float)
    started = time.perf_counter()
    with ByteGenome.open(job.genome) as genome:
        for chunk in _chunks(iter_variant_records(job.path / "variants.tsv.gz")):
            formed = time.perf_counter()
            cpras = form_cpras(chunk, genome, sorted_spelling, tally)
            seconds["form_cpra"] += time.perf_counter() - formed
            names.add(chunk, cpras)
            if cases is not None:
                cases.add(chunk, cpras, table)
    seconds["total"] = time.perf_counter() - started
    seconds["join_lookup"] = names.join_seconds
    sizes, index_seconds = _sizes(job.path, names, table)
    seconds.update(index_seconds)
    seconds["join_total"] = sum(
        seconds[k] for k in ("join_lookup", "rsid_index_sort", "alias_filter")
    )
    return {
        "label": job.label,
        "path": str(job.path),
        "format_version": manifest["format_version"],
        "indel_spelling": "sorted" if sorted_spelling else "reference_first",
        "counts": dict(sorted(tally.counts.items())),
        "examples": {k: v for k, v in sorted(tally.examples.items()) if v},
        "sizes": sizes,
        "case_398": cases.summary() if cases else CASES_398_NOT_MEASURED,
        "seconds": {k: round(v, 2) for k, v in sorted(seconds.items())},
    }


# --- the summary -----------------------------------------------------------------------


def summary(result: dict[str, Any]) -> dict[str, Any]:
    c, s = Counter(result["counts"]), result["sizes"]
    no_cpra = sum(v for k, v in c.items() if k.startswith("no_cpra."))
    return {
        "store": result["label"],
        "variants": c["variants"],
        "dbsnp_named": c["dbsnp_named"],
        "dbsnp_absent": c["dbsnp_absent"],
        "disputed": c["disputed"],
        "no_cpra": no_cpra,
        "names_kept": c["names.kept"],
        "names_changed": c["names.changed"],
        "names_changed_merged": c["names.changed_store_name_merged_into_dbsnps"],
        "names_gained": c["names.gained"],
        "names_lost": c["names.lost_absent"] + c["names.lost_disputed"],
        "rsid_index_mb_uint32": round(s["rsid_index_bytes_uint32"] / 1e6, 1),
        "rsid_index_mb_uint64": round(s["rsid_index_bytes_uint64"] / 1e6, 1),
        "rsid_index_mb_0_3": round(s["rsid_index_bytes_0_3"] / 1e6, 1),
        "alias_pairs": s["alias_pairs"],
        "alias_index_mb_uint32": round(s["alias_index_bytes_uint32"] / 1e6, 2),
        "join_seconds": result["seconds"]["join_total"],
        "read_and_form_seconds": round(result["seconds"]["total"], 1),
    }


def _arguments(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0] if __doc__ else "")
    parser.add_argument("--derived", type=Path, required=True)
    parser.add_argument("--byte-genome", type=Path, required=True)
    parser.add_argument("--store", action="append", default=[])
    parser.add_argument("--scan-398", action="append", default=[], help="LABEL=reduce_4.json")
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    if not args.store or not 1 <= args.workers <= 15:
        raise SystemExit("name at least one --store, and --workers 1 to 15")
    return args


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    args = _arguments(argv)
    header = artifact_header("benchmarks/measure_dbsnp_rsids.py", argv)
    scans = dict(labelled_stores(args.scan_398))
    started = time.monotonic()
    derived = DbsnpRsids(args.derived)
    with ByteGenome.open(args.byte_genome) as genome:
        digest = genome.digest()
    if digest != derived.provenance["byte_genome"]["sequence_digest"]:
        raise SystemExit(f"{args.byte_genome}'s digest is not the one the derived table names")
    jobs = [
        Job(label, path, args.derived, args.byte_genome, scans.get(label))
        for label, path in labelled_stores(args.store)
    ]
    jobs.sort(key=lambda j: -(j.path / "variants.tsv.gz").stat().st_size)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(measure_store, jobs))
    p = derived.provenance
    write_artifact(
        args.output,
        {
            **header,
            "inputs": {
                "derived": str(args.derived),
                "dbsnp": {
                    k: p["dbsnp"][k] for k in ("dbSNP_BUILD_ID", "reference", "vcf", "merged")
                },
                "byte_genome": {"path": str(args.byte_genome), "sequence_digest": digest},
                "derived_rows": p["rows"],
                "scan_398": {k: str(v) for k, v in scans.items()},
            },
            "workers": args.workers,
            "seconds": round(time.monotonic() - started, 1),
            "size_basis": SIZE_BASIS,
            "summary": [summary(result) for result in results],
            "stores": results,
        },
    )


if __name__ == "__main__":
    main()
