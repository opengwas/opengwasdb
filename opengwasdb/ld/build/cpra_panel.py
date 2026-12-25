"""Generate a CPRA-native completion panel from CPRA sources (#535, #539, ADR 0114; spec §13.3).

For each block, the generator reads its source's rows in the block, drops those below the panel's
MAC floor, and takes the block's eigensystem from its source (`LdSource.eigensystem`). It stores
every eigenvalue and the eigenvectors that hold `STORED_VARIANCE` of their mass
(`impute.components_for`, the one owner of that search). It checks no allele: a source is
CPRA-keyed and signed for ALT on its Byte Genome, so its rows are written as they are read.

A source is anything that meets `LdSource`. `GenotypeStoreSource` reads a one-Store Genotype
Store of format 0.3.0 or later (#538) through ogquery's public reader (`GenotypeReader.variants`,
`chromosome_samples`, `dosages`, `chromosome_iids` and `adjusted_dosages`), so a block is read on
its chromosome's own sample mask with the store's own adjustment, and a row's minor allele count
is counted from its decoded calls as the build's own filter counted it (`alleles.counts`). Its
eigensystem is the SVD of the block's standardised ALT dosages (`DosageSource`): no r is rounded
or masked. An LD Store is the other source (`ld_store_source.LdStoreSource`, #539): its stored r
within the block, every pair in the Near Band, unstored pairs past it entered as 0.

A panel may take its blocks from several sources (`generate_composite`, #539): each block from
one, every source on the panel's one Byte Genome, no block crossing a pseudoautosomal boundary
(refused by the pre-pass, `check_blocks`, with every other block refused) and no two blocks
overlapping by more than the endpoint they share. Its manifest records each
source and each block's, so the one gate covers the whole composite. `composite_parts` is the
EUR composite's split (#526): the autosomes and non-PAR X from the LD Store, PAR1, PAR2, Y and
MT from the Genotype Store.

A panel is built into a staged group (`store.open.staged_named_group`): a directory of this
invocation's own, published whole under the parent's lock, so two builds never share one.
"""

from __future__ import annotations

import atexit
import hashlib
import io
import json
import multiprocessing
import os
from collections.abc import Iterable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt
from ogquery.alid_sidecar import encode_alids
from ogquery.ld.format import InputError
from ogquery.ld.genotypes.layout import MASKED_SINCE, READABLE
from ogquery.ld.store.tables import CpraVariants

from opengwasdb.completion.impute import components_for
from opengwasdb.completion.ld_panel import open_cpra_panel_at
from opengwasdb.ld.build import alleles
from opengwasdb.ld.format import cpra_panel as fmt
from opengwasdb.ld.format.provenance import provenance_sha256
from opengwasdb.store.open import DestinationExistsError, staged_named_group
from opengwasdb.variants.ploidy import (
    HAPLOID_ZONES,
    NON_AUTOSOMES,
    PloidyError,
    Zone,
    span_zone,
)


@dataclass(frozen=True)
class BlockSpan:
    """One block to generate: a canonical chromosome and its extent, both ends inclusive."""

    chrom: str
    start: int
    end: int

    @property
    def name(self) -> str:
        return f"{self.chrom}/{self.start}-{self.end}"


@dataclass(frozen=True)
class SourceRows:
    """A source's rows in one block, in its own row handles: their CPRAs, positions, REF, ALT,
    ALT frequencies and minor allele counts over its called copies; the MAC floor the source
    itself applied there; and n, the samples the block's chromosome is read from."""

    rows: npt.NDArray[np.int64]
    cpra: npt.NDArray[np.str_]
    position: npt.NDArray[np.int64]
    ref: npt.NDArray[np.str_]
    alt: npt.NDArray[np.str_]
    alt_frequency: npt.NDArray[np.float64]
    mac: npt.NDArray[np.float64]
    source_floor: int
    n: int


@dataclass(frozen=True)
class BlockLd:
    """A block's eigensystem, from its source: every eigenvalue of its ALT-signed r, descending
    and non-negative; the eigenvectors of the nonzero ones (m x rank); the rank; and, for a
    source whose r is quantised, what the quantisation did (`fmt.QuantisationRecord`)."""

    values: npt.NDArray[np.float64]
    vectors: npt.NDArray[np.float64]
    rank: int
    quantisation: fmt.QuantisationRecord | None = None


class LdSource(Protocol):
    """What the generator reads of a source: its record, its genome, the ancestry its panel
    records, a block's rows, and the eigensystem of their r (#539: a source reads its r its own
    way, and says how, `ld_from`). `reopen` names how a worker process opens the same source
    (`Reopen`), or is None for a source made from a reader of the caller's own, which only
    generates in the calling process. `max_rows` is the most rows one block of it decomposes,
    or None for no limit."""

    ld_from: str
    reopen: Reopen | None

    @property
    def max_rows(self) -> int | None: ...
    @property
    def record(self) -> fmt.SourceRecord: ...
    @property
    def sequence_digest(self) -> str: ...
    @property
    def ancestry(self) -> str: ...
    def block_rows(self, span: BlockSpan, zone: Zone) -> SourceRows: ...
    def eigensystem(self, span: BlockSpan, rows: npt.NDArray[np.int64]) -> BlockLd: ...


@dataclass(frozen=True)
class Reopen:
    """How a worker process opens a source again (`generate_composite`'s `jobs`): the class
    whose `open(location)` opened it, and its location. The worker's source must record the
    digest the caller's does, or the block is refused."""

    opener: Any
    location: str


class DosageSource:
    """A source of standardised ALT dosages X (n x m, `XᵀX / n` their r): its eigensystem is the
    SVD of X (`eigensystem`), so no r is rounded, masked or set to zero."""

    ld_from: str = fmt.LD_FROM_DOSAGES
    reopen: Reopen | None = None
    #: An SVD of n x m dosages forms no m x m matrix: no block is too large for it.
    max_rows: int | None = None

    def adjusted(self, rows: npt.NDArray[np.int64]) -> npt.NDArray[np.float64]:
        raise NotImplementedError

    def eigensystem(self, span: BlockSpan, rows: npt.NDArray[np.int64]) -> BlockLd:
        return BlockLd(*eigensystem(self.adjusted(rows)))


class GenotypeStoreSource(DosageSource):
    """A one-Store Genotype Store (format 0.3.0 or later, #538), read through `GenotypeReader`."""

    KIND = "genotype_store"

    def __init__(self, reader: Any, location: Path) -> None:
        self._reader = reader
        self._location = location
        provenance = reader.provenance
        self._provenance = provenance
        version = provenance.get("format_version")
        if version not in READABLE or READABLE.index(version) < READABLE.index(MASKED_SINCE):
            raise InputError(
                f"{location} is a Genotype Store of format {version!r}: a CPRA-native panel is "
                f"generated from a one-Store Genotype Store of format {MASKED_SINCE} or later "
                "(#538), keyed by CPRA and signed for ALT, each chromosome read from its own "
                "sample mask; rebuild it"
            )
        form = reader.cpra_normal_form
        if form.sequence is None or form.signed_for != "alt":
            raise InputError(f"{location}: its rows are not keyed by CPRA and signed for ALT")
        self._digest = form.sequence.digest
        self._sexes: dict[str, alleles.Sexes] = {}

    @classmethod
    @contextmanager
    def open(cls, location: str | os.PathLike[str]) -> Iterator[GenotypeStoreSource]:
        from ogquery.ld.genotypes.reader import GenotypeReader

        reader = GenotypeReader.open(location)
        try:
            source = cls(reader, Path(location))
            source.reopen = Reopen(cls, str(location))
            yield source
        finally:
            reader.close()

    @property
    def record(self) -> fmt.SourceRecord:
        """The store's kind, its panel id, its provenance's canonical SHA-256 (ADR 0106 §4,
        `provenance_sha256`, which every array's and input's own SHA-256 is part of), its path."""
        return {
            "kind": self.KIND,
            "id": str(self._provenance["panel"]["id"]),
            "digest": provenance_sha256(self._provenance),
            "location": str(self._location),
        }

    @property
    def sequence_digest(self) -> str:
        return str(self._digest)

    @property
    def ancestry(self) -> str:
        return str(self._provenance["panel"]["ancestry"])

    def block_rows(self, span: BlockSpan, zone: Zone) -> SourceRows:
        """The store's rows in `span`, in its own order (a 0.4.0 Variant Table's: position, REF,
        ALT), each with its minor allele count over its decoded calls."""
        rows = self._reader.rows_in(span.chrom, span.start, span.end)
        found = self._reader.variants(rows)
        if not isinstance(found, CpraVariants):
            raise InputError(f"{self._location}: its variant table is not keyed by CPRA")
        held = self._reader.chromosome_samples(span.chrom)
        filters = self._provenance["variant_filters"]
        cpra = np.asarray(found.cpra, dtype=np.str_)
        return SourceRows(
            rows=rows,
            cpra=cpra,
            position=np.asarray(found.position, dtype=np.int64),
            ref=np.asarray(found.ref, dtype=np.str_),
            alt=np.asarray(found.alt, dtype=np.str_),
            alt_frequency=np.asarray(found.alt_frequency, dtype=np.float64),
            mac=self._mac(rows, cpra, zone, span),
            source_floor=int(filters["ploidy"]["mac_min_haploid"] if zone in HAPLOID_ZONES
                             else filters["mac_min"]),
            n=int(held.n),
        )

    def _mac(
        self, rows: npt.NDArray[np.int64], cpra: npt.NDArray[np.str_], zone: Zone, span: BlockSpan
    ) -> npt.NDArray[np.float64]:
        """Each row's minor allele count as the build's own MAC filter counted it
        (`build.variant_set`): `alleles.counts` over the row's decoded calls on its chromosome's
        samples, a one-copy sample's call counted once, with no frequency rounded to a count."""
        if not len(rows):
            return np.zeros(0, dtype=np.float64)
        calls = self._reader.dosages(rows)
        zones = np.full(len(rows), zone, dtype=np.int8)
        alt, total = alleles.counts(
            zones, calls, self._sexes_of(span.chrom, zone), cpra.tolist(),
            f"{self._location}, block {span.name}",
        )
        mac: npt.NDArray[np.float64] = np.minimum(alt, total - alt)
        return mac

    def _sexes_of(self, chrom: str, zone: Zone) -> alleles.Sexes:
        """The sexes of the samples `chrom` is read from, in its calls' order: the SEX every
        fileset's psam gives each sample, as the build reads them (`passes.plan`), selected to
        the IIDs of its chromosome's mask (`alleles.sexes`), each needed outside X's PARs, where
        a male holds one copy."""
        if chrom not in self._sexes:
            psams = [
                self._location / str(fileset["psam"]["path"])
                for fileset in self._provenance["filesets"]
            ]
            panel = str(self._provenance["panel"]["id"])
            self._sexes[chrom] = alleles.sexes(psams, self._reader.chromosome_iids(chrom), panel)
        sexes = self._sexes[chrom]
        if zone is Zone.X_HEMIZYGOUS:
            alleles.require_known(sexes, chrom, str(self._location))
        return sexes

    def adjusted(self, rows: npt.NDArray[np.int64]) -> npt.NDArray[np.float64]:
        with self._reader.request():
            values: npt.NDArray[np.float64] = self._reader.adjusted_dosages(rows)
        return values


@dataclass(frozen=True)
class Part:
    """One source of a panel and the blocks it gives, each block's LD from it alone."""

    source: LdSource
    blocks: Sequence[BlockSpan]


@dataclass(frozen=True)
class GeneratedPanel:
    """What a generation wrote: its provenance and the panel's #327 digest."""

    provenance: fmt.PanelProvenance
    digest: str


@dataclass(frozen=True)
class SourceGenome:
    """The Byte Genome a source records, by its sequence digest: the genome a panel just
    generated from it is opened through the gate on (`ld_panel.GenomeIdentity`)."""

    sequence_digest: str

    def digest(self) -> str:
        return self.sequence_digest


def read_regions(path: Path, ancestry: str) -> tuple[list[BlockSpan], fmt.RegionsRecord]:
    """The blocks a regions file defines for `ancestry` (`read_blocks`), and its record, its
    path and the SHA-256 of the one read of its bytes the blocks were parsed from."""
    data = path.read_bytes()
    record: fmt.RegionsRecord = {"path": str(path), "sha256": hashlib.sha256(data).hexdigest()}
    return parse_blocks(data, path, ancestry), record


def read_blocks(path: Path, ancestry: str) -> list[BlockSpan]:
    """The blocks a regions file defines for `ancestry` (`parse_blocks`)."""
    return parse_blocks(path.read_bytes(), path, ancestry)


def parse_blocks(data: bytes, path: Path, ancestry: str) -> list[BlockSpan]:
    """The blocks a regions file's bytes define for `ancestry`: tab-separated `chr start end`,
    with an `ancestry` column where the file covers several (rows of other ancestries are
    skipped)."""
    lines = [line.split("\t") for line in data.decode().splitlines() if line.strip()]
    header = [name.strip() for name in lines[0]]
    if header[:3] != ["chr", "start", "end"]:
        raise InputError(f"{path}: a regions file starts `chr start end`, not {header[:3]}")
    wanted = _of_ancestry(header, ancestry)
    return [_span(fields) for fields in lines[1:] if wanted(fields)]


def _of_ancestry(header: list[str], ancestry: str) -> Any:
    """Whether a regions row is `ancestry`'s: every row, where the file has no `ancestry`."""
    if "ancestry" not in header:
        return lambda fields: True
    at = header.index("ancestry")
    return lambda fields: fields[at].strip() == ancestry


def _span(fields: list[str]) -> BlockSpan:
    return BlockSpan(fields[0].strip().removeprefix("chr"), int(fields[1]), int(fields[2]))


def generate_panel(
    source: LdSource,
    blocks: Iterable[BlockSpan],
    root: Path,
    *,
    ancestry: str,
    stored_variance: float = fmt.STORED_VARIANCE,
    regions: Sequence[fmt.RegionsRecord] = (),
    jobs: Jobs | None = None,
) -> GeneratedPanel:
    """Write the panel for `ancestry` under `root` from `source`, one block per span: a
    composite of one part (`generate_composite`)."""
    return generate_composite(
        [Part(source, list(blocks))], root, ancestry=ancestry, stored_variance=stored_variance,
        regions=regions, jobs=jobs,
    )


def generate_composite(
    parts: Sequence[Part],
    root: Path,
    *,
    ancestry: str,
    stored_variance: float = fmt.STORED_VARIANCE,
    regions: Sequence[fmt.RegionsRecord] = (),
    jobs: Jobs | None = None,
) -> GeneratedPanel:
    """Write the panel for `ancestry` under `root`, each part's blocks from its source, and
    return its provenance and digest. Before any block is read, the parts are refused unless
    they are one composite (`check_composite`): every source of `ancestry`'s panel and on one
    Byte Genome, each given once, and, of several, no two blocks overlapping by more than the
    endpoint they share; then every block is checked (`check_blocks`: one ploidy zone, its
    source's rows, its row count), every block refused named in one error. `regions` names the
    regions files the blocks were read from, each with its SHA-256, in the panel's rules.
    `jobs` generates blocks in that many worker processes at once (`Jobs`); by default, one
    at a time in this one. The panel is the same either way: its records are in block order.

    `root/ancestry` must not exist: it is built in a staged group of this invocation's own,
    opened through the one gate there, as `ancestry`'s panel (`open_cpra_panel_at`), and
    published whole only once the gate passes it, or not at all (`staged_named_group`). Its
    digest is the gate's: every path in it is under the root."""
    sequence_digest = check_composite(parts, ancestry)
    final = root / ancestry
    if final.exists():
        raise InputError(f"{final} exists: a panel is written once, never over another")
    root.mkdir(parents=True, exist_ok=True)
    genome = SourceGenome(sequence_digest)
    try:
        with staged_named_group(final) as work:
            provenance = _write_panel(parts, work, ancestry, stored_variance, regions, jobs)
            gated = open_cpra_panel_at(work.resolve(), ancestry, genome)
    except DestinationExistsError as taken:
        raise InputError(f"{final} exists: a panel is written once, never over another") from taken
    return GeneratedPanel(provenance, gated.digest)


def check_composite(parts: Sequence[Part], ancestry: str) -> str:
    """The one Byte Genome's sequence digest of `parts`, once they are one composite of
    `ancestry`'s panel; refused (`InputError`) where a source records another ancestry, where a
    source records another genome than the first's, naming both, or where one source is given
    twice. Of several parts, it is also refused where two blocks, of one source or two, overlap
    by more than the endpoint they share (each block's LD from one source: none mixes two). A
    panel of one source keeps #535's blocks as its regions file gives them. A block across a
    pseudoautosomal boundary (ADR 0109 D4, `span_zone`) is refused by the pre-pass
    (`check_blocks`), named with every other block refused."""
    if not parts:
        raise InputError("a panel is generated from at least one source")
    first = parts[0].source
    seen: set[str] = set()
    for part in parts:
        record = part.source.record
        if record["digest"] in seen:
            raise InputError(
                f"{record['kind']} {record['id']} ({record['location']}) is given twice: a "
                "composite gives each source once, with all of its blocks"
            )
        seen.add(record["digest"])
        _refuse_another_panel(part.source, first, ancestry)
    if len(parts) > 1:
        _refuse_overlaps([span for part in parts for span in part.blocks])
    return first.sequence_digest


def _refuse_another_panel(source: LdSource, first: LdSource, ancestry: str) -> None:
    """Refuse `source` where it records another ancestry than `ancestry`, or another Byte
    Genome than `first`, naming both."""
    if source.ancestry != ancestry:
        raise InputError(
            f"{_named(source)} is a panel of {source.ancestry!r}: {ancestry!r}'s panel is "
            "generated from its own ancestry's sources only"
        )
    if source.sequence_digest != first.sequence_digest:
        raise InputError(
            f"{_named(source)} records Byte Genome {source.sequence_digest}, and "
            f"{_named(first)} records {first.sequence_digest}: a panel's sources share one "
            "genome (#526)"
        )


def _named(source: LdSource) -> str:
    record = source.record
    return f"{record['kind']} {record['id']} ({record['location']})"


def _refuse_overlaps(spans: list[BlockSpan]) -> None:
    """No two spans on one chromosome sharing more than an endpoint: blocks are inclusive at
    both ends, and the endpoint two share is ceded to the block that starts there (ADR 0072).
    A span across a ploidy boundary is the pre-pass's to refuse (`check_blocks`)."""
    by_chrom: dict[str, list[BlockSpan]] = {}
    for span in spans:
        if span.end < span.start:
            raise InputError(f"block {span.name} ends before it starts")
        by_chrom.setdefault(span.chrom, []).append(span)
    for chrom_spans in by_chrom.values():
        ordered = sorted(chrom_spans, key=lambda span: (span.start, span.end))
        for before, after in zip(ordered, ordered[1:], strict=False):
            if after.start < before.end or after == before:
                raise InputError(
                    f"blocks {before.name} and {after.name} overlap: each row's LD comes from "
                    "one block of one source, two blocks sharing at most an endpoint"
                )


def ld_store_holds(span: BlockSpan) -> bool:
    """Whether the EUR composite takes `span` from its LD Store (#526): the autosomes and non-PAR
    X (Pan-UKB EUR), not PAR1, PAR2, Y or MT (HGDP+1kGP EUR's Genotype Store; ADR 0109's split).
    A span across a pseudoautosomal boundary is refused (`span_zone`)."""
    zone = span_zone(span.chrom, span.start, span.end)
    return span.chrom not in NON_AUTOSOMES or zone is Zone.X_HEMIZYGOUS


def composite_parts(
    blocks: Iterable[BlockSpan], *, ld_store: LdSource, genotypes: LdSource
) -> list[Part]:
    """The EUR composite's parts (#526, #539): each of `blocks`, in its order, from `ld_store`
    where `ld_store_holds` it and from `genotypes` otherwise. A span across a pseudoautosomal
    boundary has no source of its own: it goes to `genotypes`, so the pre-pass
    (`check_blocks`) names it with every other block refused, before any is read."""
    spans = list(blocks)
    held = [_routed_to_ld_store(span) for span in spans]
    return [
        Part(ld_store, [span for span, ld in zip(spans, held, strict=True) if ld]),
        Part(genotypes, [span for span, ld in zip(spans, held, strict=True) if not ld]),
    ]


def _routed_to_ld_store(span: BlockSpan) -> bool:
    """`ld_store_holds`, and False for a span across a boundary, which `check_blocks` refuses."""
    try:
        return ld_store_holds(span)
    except PloidyError:
        return False


@dataclass(frozen=True)
class Jobs:
    """Blocks generated at once, each in a worker process of its own (`spawn`ed, so no reader
    is shared across a fork), and the BLAS threads each block's decomposition uses. A
    decomposition holds Python's lock (scipy's `eigh`), so blocks run side by side only in
    processes. Peak memory is the blocks in flight: each holds its r and its eigenvectors."""

    processes: int
    threads: int = 1

    def __post_init__(self) -> None:
        if self.processes < 1 or self.threads < 1:
            raise InputError(f"jobs of {self.processes} x {self.threads} threads: at least one")


def _write_panel(
    parts: Sequence[Part], work: Path, ancestry: str, stored_variance: float,
    regions: Sequence[fmt.RegionsRecord], jobs: Jobs | None,
) -> fmt.PanelProvenance:
    """Every block's files and the provenance that records them, under `work`, once every
    block has passed `check_blocks`."""
    records: dict[str, fmt.BlockRecord] = {}
    empty: list[str] = []
    tasks = [(index, span) for index, part in enumerate(parts) for span in part.blocks]
    check_blocks(parts, tasks)
    made = _generate_blocks(parts, tasks, work, stored_variance, jobs)
    for (_index, span), record in zip(tasks, made, strict=True):
        if record is None:
            empty.append(span.name)
        else:
            records[span.name] = record
    provenance = _provenance(parts, ancestry, records, empty, stored_variance, regions)
    (work / fmt.PROVENANCE_FILE).write_text(
        json.dumps({fmt.PROVENANCE_KEY: provenance}, indent=1, sort_keys=True) + "\n"
    )
    return provenance


def _generate_blocks(
    parts: Sequence[Part], tasks: list[tuple[int, BlockSpan]], out: Path,
    stored_variance: float, jobs: Jobs | None,
) -> list[fmt.BlockRecord | None]:
    """Each task's block record, in task order: here, one at a time, or in `jobs`' worker
    processes, each opening every source again (`Reopen`). The first block refused, in task
    order, is the error raised; the blocks not yet started are cancelled."""
    if jobs is None:
        return [
            _generate_block(parts[index].source, index, span, out, stored_variance)
            for index, span in tasks
        ]
    reopen = [_reopen_of(part.source) for part in parts]
    digests = [part.source.record["digest"] for part in parts]
    spawn = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(jobs.processes, mp_context=spawn) as pool:
        futures = [
            pool.submit(_generate_in_worker, reopen, digests, jobs.threads, index, span, out,
                        stored_variance)
            for index, span in tasks
        ]
        try:
            return [future.result() for future in futures]
        except BaseException:
            pool.shutdown(cancel_futures=True)
            raise


def check_blocks(parts: Sequence[Part], tasks: Sequence[tuple[int, BlockSpan]]) -> None:
    """The pre-pass (owner ruling, 2 Dec 2026): every task's block checked against every refusal
    its span, its source and its rows can meet before any block's LD is read: one ploidy zone
    (`span_zone`), the rows its source reads there (`block_rows`: a chromosome the source holds,
    CPRA keys, a copy count), and no more rows at its MAC floor than its source decomposes
    (`max_rows`). Every block refused is named in the one error, in task order. What only a
    block's LD shows (a pair within `near_bp` with no r, an eigenvalue past the bound) is
    refused when that block is decomposed."""
    refused: list[str] = []
    for index, span in tasks:
        try:
            _check_block(parts[index].source, span)
        except InputError as why:
            refused.append(str(why))
    if refused:
        raise InputError(
            f"{len(refused)} of {len(tasks)} blocks refused before any is decomposed:\n"
            + "\n".join(f"- {why}" for why in refused)
        )


def _check_block(source: LdSource, span: BlockSpan) -> None:
    found = source.block_rows(span, _zone(span))
    kept = int((found.mac >= _floor(_zone(span), found)).sum())
    limit = source.max_rows
    if limit is not None and kept > limit:
        raise InputError(
            f"block {span.name}: {kept:,} rows at its MAC floor, past the {limit:,} "
            f"{_named(source)} decomposes in one block (LAPACK's 32-bit indices): split the block"
        )


def _zone(span: BlockSpan) -> Zone:
    """The span's one ploidy zone; refused, naming the block, across a boundary."""
    try:
        return span_zone(span.chrom, span.start, span.end)
    except PloidyError as crossing:
        raise InputError(f"block {span.name}: {crossing}") from crossing


def _floor(zone: Zone, found: SourceRows) -> int:
    """The MAC floor of a block in `zone`: the panel's, or its source's own where higher."""
    return max(fmt.MAC_MIN_HAPLOID if zone in HAPLOID_ZONES else fmt.MAC_MIN, found.source_floor)


def _reopen_of(source: LdSource) -> Reopen:
    if source.reopen is None:
        raise InputError(
            f"{_named(source)} was made from a reader of the caller's own: a source generates "
            "in worker processes only where it was opened from its location (`open`)"
        )
    return source.reopen


#: A worker process's sources, opened at its first block (`_generate_in_worker`).
_WORKER_SOURCES: list[LdSource] = []


def _generate_in_worker(
    reopen: list[Reopen], digests: list[str], threads: int, index: int, span: BlockSpan,
    out: Path, stored_variance: float,
) -> fmt.BlockRecord | None:
    """One block, in a worker process: its sources opened once, each refused unless it records
    the digest the caller's did."""
    from threadpoolctl import threadpool_limits

    if not _WORKER_SOURCES:
        stack = ExitStack()
        atexit.register(stack.close)
        for how, digest in zip(reopen, digests, strict=True):
            source: LdSource = stack.enter_context(how.opener.open(how.location))
            if source.record["digest"] != digest:
                raise InputError(
                    f"{how.location} records provenance {source.record['digest']} in a worker, "
                    f"and {digest} where the panel was begun: it changed while it was read"
                )
            _WORKER_SOURCES.append(source)
    with threadpool_limits(limits=threads):
        return _generate_block(_WORKER_SOURCES[index], index, span, out, stored_variance)


def _generate_block(
    source: LdSource, index: int, span: BlockSpan, out: Path, stored_variance: float
) -> fmt.BlockRecord | None:
    zone = _zone(span)
    found = source.block_rows(span, zone)
    floor = _floor(zone, found)
    keep = found.mac >= floor
    order = np.flatnonzero(keep)  # the source's own order: a 0.4.0 Variant Table's
    if not len(order):
        return None
    ld = source.eigensystem(span, found.rows[order])
    values, vectors = ld.values, ld.vectors
    k = min(components_for(values, stored_variance), vectors.shape[1])
    files = write_block(
        out, span, found.cpra[order], found.position[order], found.alt_frequency[order],
        values, vectors[:, :k],
    )
    record: fmt.BlockRecord = {
        "source": index,
        "n_variants": len(order),
        "n_dropped_mac": int((~keep).sum()),
        "n": found.n,
        "source_mac_floor": found.source_floor,
        "mac_floor": floor,
        "rank": ld.rank,
        "components": int(k),
        "variance": _stored_share(values, k, ld.rank),
        "files": files,
    }
    if ld.quantisation is not None:
        record["quantisation"] = ld.quantisation
    return record


def _stored_share(values: npt.NDArray[np.float64], k: int, rank: int) -> float:
    """The share of eigenvalue mass the first k of `values` hold. Every value past the rank is
    0, so the whole is summed over the rank's: summed over the zeros too, numpy's pairwise sum
    can round it below the k's own when k is the rank, a share of 1 + 2^-52 the gate refuses."""
    return float(values[:k].sum() / (values[:rank].sum() or 1.0))


def eigensystem(
    adjusted: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], int]:
    """The eigensystem of a block's r = `XᵀX / n`, X its standardised dosages (n x m): every
    eigenvalue, descending (m of them, those past the rank exactly 0), the eigenvectors of the
    nonzero ones (m x min(n, m)), and the rank. From the SVD of X / sqrt(n), whose squared
    singular values are r's eigenvalues: no m x m matrix is formed, none of r is rounded."""
    n, m = adjusted.shape
    _, singular, vt = np.linalg.svd(adjusted / np.sqrt(n), full_matrices=False)
    tolerance = singular.max(initial=0.0) * max(n, m) * np.finfo(np.float64).eps
    rank = int((singular > tolerance).sum())
    values = np.zeros(m, dtype=np.float64)
    values[:rank] = singular[:rank] ** 2
    return values, vt[:rank].T, rank


def write_block(
    out: Path,
    span: BlockSpan,
    cpra: Sequence[str] | npt.NDArray[np.str_],
    position: npt.NDArray[np.int64],
    alt_frequency: npt.NDArray[np.float64],
    values: npt.NDArray[np.float64],
    vectors: npt.NDArray[np.float64],
) -> dict[str, fmt.FileRecord]:
    """One block's table and `.ldeig.npz` under `out/<chrom>/`, rows in the order given; and
    each file's record, its size and SHA-256, by its path under `out`."""
    keys = [str(key) for key in cpra]
    if vectors.shape[0] != len(keys) or len(values) != len(keys):
        raise ValueError(f"block {span.name}: {len(keys)} rows but LD for {vectors.shape[0]}")
    lines = ["\t".join(fmt.TABLE_COLUMNS)]
    lines += [
        f"{key}\t{int(pos)}\t{float(eaf)!r}"
        for key, pos, eaf in zip(keys, position.tolist(), alt_frequency.tolist(), strict=True)
    ]
    sidecar = encode_alids(keys)
    arrays: dict[str, Any] = {"values": values, "vectors": vectors}
    arrays.update(zip(
        fmt.SIDECAR_ARRAYS, (sidecar.utf8, sidecar.offsets, sidecar.keys, sidecar.order),
        strict=True,
    ))
    archive = io.BytesIO()
    np.savez(archive, **arrays)
    (out / span.chrom).mkdir(parents=True, exist_ok=True)
    contents = (("\n".join(lines) + "\n").encode(), archive.getvalue())
    files: dict[str, fmt.FileRecord] = {}
    for suffix, data in zip(fmt.BLOCK_FILES, contents, strict=True):
        name = f"{span.name}{suffix}"
        (out / name).write_bytes(data)
        files[name] = {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    return files


def _provenance(
    parts: Sequence[Part],
    ancestry: str,
    blocks: dict[str, fmt.BlockRecord],
    empty: list[str],
    stored_variance: float,
    regions: Sequence[fmt.RegionsRecord],
) -> fmt.PanelProvenance:
    from opengwasdb.version import __version__

    sources = [part.source.record for part in parts]
    return {
        "format": fmt.FORMAT,
        "format_version": fmt.VERSION,
        "ancestry": ancestry,
        "sequence_digest": parts[0].source.sequence_digest,
        "sources": sources,
        "rules": {
            "mac_min": fmt.MAC_MIN,
            "mac_min_haploid": fmt.MAC_MIN_HAPLOID,
            "samples": "the source's own sample set, per chromosome: each block records its n",
            "stored_variance": stored_variance,
            "block_bounds": fmt.BLOCK_BOUNDS,
            "ld": {part.source.record["kind"]: part.source.ld_from for part in parts},
            "regions": [dict(region) for region in regions],
        },
        "blocks": blocks,
        "empty_blocks": empty,
        "software": {"opengwasdb": __version__},
    }


__all__ = [
    "BlockLd",
    "BlockSpan",
    "DosageSource",
    "GeneratedPanel",
    "GenotypeStoreSource",
    "Jobs",
    "LdSource",
    "Part",
    "Reopen",
    "SourceGenome",
    "SourceRows",
    "check_blocks",
    "check_composite",
    "composite_parts",
    "generate_composite",
    "generate_panel",
    "ld_store_holds",
    "parse_blocks",
    "read_blocks",
    "read_regions",
    "write_block",
]
