"""Variant Reference extraction: a lifted union, frozen as an artifact (issue #187).

`extract_variant_reference` freezes a `LiftedUnion` as the ``*.variant-ref.tsv.gz``
artifact a single-pass build reads back as a `FromReference` authority. Version 2
uses the build's CPRA settlement and groups by the final key after normalisation,
which can shift a site outside its source window. It records source-effect
orientation for each route.

Version 1 records each ALID with its source keys and first-named rsid. On an
all-hg38 union each final window shard is
compressed into its own gzip member by a worker (issue #196); otherwise each
pre-lift window is lifted in a worker, re-bucketed by post-lift window, merged
and compressed (issue #197). The members concatenate in genomic order behind
one header member.

Each window writer compares the names a site's spellings carry as the union's
harvest does, and refuses a key its sources name two ways: an artifact a
build uses as given must not freeze the name of whichever source came first
(issue #379).

The lift here is the window's own, so its failures are counted over the whole
union before anything is written. It projects and orients by the rules
`place_sites` applies: a key's ALID is formed from its alleles as they read on
GRCh38 (`LiftedRow.alid`), and a key whose statistics that projection
re-orients (`statistics_swap`) is written to the artifact's
``reoriented_keys``, so a build reading it re-signs exactly what Pass 1 would
(issue #354).

Two source loci the lift puts on one ALID are a collision (#325): every lifted
site of that ALID is left out and returned, by the rule `place_union` applies
(`find_lift_collisions`), once the post-lift merge has brought the ALID's sites
together; a lifted site the both-assemblies rule drops is carried that far as a
partner only, since `place_union` finds a collision before that rule (#260).

Version 2 is extracted against the build's dbSNP table as well as its genome, and its
routes keep and drop what an inline 0.4.0 build's do, by the same owners: a lifted site
whose source rsid dbSNP places far from its CPRA is left out (`settle_placement`'s
`lift_rsid` check, #543), and a key only a row its harmoniser placed nowhere reached is
routed to its own CPRA where that checks out against dbSNP (`settle_unplaced`, #542).
The artifact names that table (`reference.DBSNP_LINE`), and a build with another
refuses it.
"""

from __future__ import annotations

import gzip
import logging
import shutil
import tempfile
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from contextlib import suppress
from dataclasses import dataclass, field
from enum import Enum
from functools import partial
from itertools import chain
from pathlib import Path
from stat import S_IMODE
from types import MappingProxyType
from typing import NamedTuple, TypeVar

from opengwasdb.build.cpra_build import CpraBuild, named_build
from opengwasdb.build.liftover import LiftBatch, LiftoverFailureError, lift_batch, statistics_swap
from opengwasdb.build.ordered_pool import ordered_map
from opengwasdb.readers.orientation import flipped_for_alt
from opengwasdb.readers.registry import SourceSpec, open_source, open_source_flagging_unplaced
from opengwasdb.variants.axis import alid_sort_key
from opengwasdb.variants.cpra import CpraGenome, LiftMismatchCarriesAllele
from opengwasdb.variants.dbsnp import DbsnpRsids
from opengwasdb.variants.dbsnp_build import BuildDbsnp, cpra_dbsnp_identity
from opengwasdb.variants.normalise import canonical_alid
from opengwasdb.variants.reference import ARTIFACT_HEADER, artifact_line, cpra_artifact_header
from opengwasdb.variants.routing.cpra import CpraSettlement, SiteDeclarations, settle_placement
from opengwasdb.variants.routing.keys import SourceKey, raw_site_key, routing_key
from opengwasdb.variants.routing.lift import (
    DroppedSource,
    LiftCollisions,
    collided_sites,
    cross_assembly_collisions,
    find_lift_collisions,
    log_cross_assembly_drop,
    split_lifted,
)
from opengwasdb.variants.routing.lift_rsid import LiftRsidCheck, SiteRsids
from opengwasdb.variants.routing.names import refuse_disputed_names
from opengwasdb.variants.routing.route import formed_unplaced, target_cpra
from opengwasdb.variants.routing.union import (
    UNPLACED,
    Pass1Stats,
    ReaderFactory,
    ShardSpec,
    UnionOptions,
    WindowShards,
    consume_shards,
    iter_declared_shard,
    iter_shard,
    off_sequence_sites,
)
from opengwasdb.variants.routing.unplaced import UnplacedRoute, UnplacedSightings, settle_unplaced
from opengwasdb.variants.windows import WindowKey, window_key, window_size_bp

log = logging.getLogger(__name__)

#: The empty `_bucket_lifted_records` ``away``.
NO_LIFTED_SITES: Mapping[SourceKey, str] = MappingProxyType({})


#: What extraction's refusal of a disputed name calls it.
EXTRACTION_LABEL = "Variant Reference extraction"


class EmptyReferenceError(ValueError):
    """The sources resolved no variant, so there is no Variant Reference to write.

    Raised before anything is written: an artifact with no rows would read back
    as an axis with nothing on it, an answer indistinguishable from a real one.
    A caller that knows where the sources came from names that instead.
    """


@dataclass(frozen=True)
class VariantReferenceExtraction:
    """What :func:`extract_variant_reference` wrote, for its caller's summary.

    The phase timings (issue #191) let a caller -- the scaling benchmark, or a
    build log -- see *where* an extraction spent its time instead of one total:
    ``map_seconds`` is the parallel per-source extraction, ``reduce_seconds``
    the windowed tree-merge and ``write_seconds`` the artifact assembly. The
    serial path has no windowed split, so it reports ``reduce_seconds == 0``
    and zero window counts. ``n_reduced_windows`` counts windows that held more
    than one worker shard and therefore actually ran the tree reduce.
    ``reduce_levels`` is the number of tree-reduce levels; more than one means a
    window held more shards than ``reduction_batch_size`` -- the many-spills
    case of issue #194.
    """

    output_path: Path
    n_variants: int
    n_source_keys: int
    n_rsids: int
    map_seconds: float = 0.0
    reduce_seconds: float = 0.0
    write_seconds: float = 0.0
    n_windows: int = 0
    n_window_shards: int = 0
    n_reduced_windows: int = 0
    reduce_levels: int = 0
    #: Each lifted source dropped because another source locus lifted onto its ALID
    #: (#325), with that ALID and the rsid its own source named it.
    lift_collisions: tuple[DroppedSource, ...] = ()


@dataclass(frozen=True)
class _WindowArtifact:
    """One window's compressed artifact member and the counts it contributed.

    Returned across the process boundary by :func:`_stream_window_artifact`;
    the member path and integer counts are all that leave the worker, never a
    row or an ALID (issue #196).
    """

    window: WindowKey
    path: Path
    n_alids: int
    n_source_keys: int
    n_rsids: int
    lift_collisions: tuple[DroppedSource, ...] = ()


@dataclass(frozen=True)
class _StreamedArtifact:
    """The streaming artifact writer's result (issue #196)."""

    n_variants: int
    n_source_keys: int
    n_rsids: int
    write_seconds: float
    lift_collisions: tuple[DroppedSource, ...] = ()


@dataclass(frozen=True)
class _LiftedBucket:
    """One pre-lift window's intermediate sub-shard for one post-lift window."""

    post_window: WindowKey
    path: Path


@dataclass(frozen=True)
class _StagedWindow:
    """One pre-lift window's step-A result: sub-shards plus lift and drop counts.

    ``reoriented`` counts the window's hg19 keys whose statistics the lift
    re-oriented and which survived the cross-assembly drop, which the parent
    logs (issue #354). ``away`` counts its hg19 keys the lift placed where no Store
    row can be (`split_lifted`), which a reference does not hold (#376, #410).
    """

    buckets: tuple[_LiftedBucket, ...]
    attempts: int
    failures: int
    collisions: int
    reoriented: int
    away: Counter[str] = field(default_factory=Counter)
    #: Version 2's entries of the keys only unplaced rows reached (#542), already settled,
    #: as `_cpra_buckets` lines by their CPRA's window.
    unplaced: tuple[_LiftedBucket, ...] = ()


@dataclass(frozen=True)
class _LiftStageTask:
    """Step A input: one pre-lift window's final shards and the lift settings.

    ``shards`` is ``(assembly, path, chunk, spill)`` per final shard; the chunk
    and spill are the shard's rank, which orders equal sites during step B.
    """

    index: int
    window: WindowKey
    shards: tuple[tuple[str, str, int, int], ...]
    size_bp: int
    members_dir: str
    chain_file: str | None


@dataclass(frozen=True)
class _LiftMergeTask:
    """Step B input: every intermediate sub-shard for one post-lift window."""

    window: WindowKey
    sub_shards: tuple[str, ...]
    member_path: str


@dataclass(frozen=True)
class _CpraStageTask:
    sub_shards: tuple[str, ...]
    prefix: Path
    size_bp: int


@dataclass(frozen=True)
class _SettledWindow:
    buckets: tuple[_LiftedBucket, ...]
    dropped: tuple[DroppedSource, ...]
    unformed: int


def extract_variant_reference(
    sources: Sequence[SourceSpec],
    output_path: str | Path,
    *,
    chain_file: str | Path | None = None,
    failure_threshold: float = 0.01,
    n_workers: int = 1,
    union: UnionOptions | None = None,
    readers: ReaderFactory | None = None,
    byte_genome: str | Path | None = None,
    dbsnp: str | Path | None = None,
) -> VariantReferenceExtraction:
    """Freeze the sources' lifted union as a ``*.variant-ref.tsv.gz`` artifact.

    The standalone form of Pass 1 (issue #187). With ``byte_genome`` and the build's
    derived ``dbsnp`` table (both or neither, `named_build`), group the settled union by
    CPRA for a version-2 artifact, keeping and dropping what a build with that table
    does (module docstring). Version 1 writes each window in a worker and concatenates
    the members in genomic order (issues #196/#197).

    ``union`` shapes the windowed tree-reduce and never changes the artifact
    (issues #188, #194); an unusable value fails before any source is read.
    Phase timings and shard counts ride on the result. A key whose statistics
    the lift re-oriented is written under the ALID its projected alleles name
    and listed in its row's ``reoriented_keys`` (issue #354). Raises
    ``ValueError`` when there are no sources, `EmptyReferenceError` when they
    resolve no variant, and `LiftoverFailureError` when the hg19 group fails
    the lift beyond ``failure_threshold``.
    """
    if not sources:
        raise ValueError("no sources to extract a Variant Reference from")
    with named_build(byte_genome, dbsnp) as (cpra, naming):
        run = _Extraction(
            sources,
            Path(output_path),
            n_workers,
            union if union is not None else UnionOptions(),
            Pass1Stats(),
            _readers(readers, flagging=cpra is not None),
        )
        if cpra is not None and naming is not None:
            return run.write_cpra(cpra, naming, chain_file, failure_threshold)
    if all(source.assembly == "hg38" for source in sources):
        # Already GRCh38: per-window compression, then ordered concatenation.
        return run.write(
            partial(_write_streaming_artifact, output_path=output_path, n_workers=n_workers)
        )
    # hg19 or mixed: lift per pre-lift window, re-window and concatenate.
    return run.write(
        partial(
            _write_lifted_streaming_artifact,
            output_path=output_path,
            n_workers=n_workers,
            window_size_mb=run.union.window_size_mb,
            chain_file=chain_file,
            liftover_failure_threshold=failure_threshold,
        )
    )


def _readers(readers: ReaderFactory | None, *, flagging: bool) -> ReaderFactory:
    """``readers``, or by default the build's: version 2's flag each row its harmoniser
    placed nowhere, for settlement to check against dbSNP (#542)."""
    if readers is not None:
        return readers
    return open_source_flagging_unplaced if flagging else open_source


@dataclass(frozen=True)
class _Extraction:
    """One extraction: the sources, where the artifact goes, and how to run Pass 1."""

    sources: Sequence[SourceSpec]
    output_path: Path
    n_workers: int
    union: UnionOptions
    stats: Pass1Stats
    readers: ReaderFactory

    def write_cpra(
        self, cpra: CpraBuild, naming: BuildDbsnp, chain_file: str | Path | None,
        failure_threshold: float,
    ) -> VariantReferenceExtraction:
        # A prefix ending at a member boundary is a readable but incomplete reference.
        # A private directory on the destination filesystem keeps it out of view until rename.
        out = _streaming_output_path(self.output_path.resolve())
        with tempfile.TemporaryDirectory(dir=out.parent, prefix=".variantref.") as work:
            staged = Path(work) / out.name
            result = self.write(partial(
                _write_lifted_streaming_artifact,
                output_path=staged, n_workers=self.n_workers,
                window_size_mb=self.union.window_size_mb,
                chain_file=chain_file, liftover_failure_threshold=failure_threshold,
                cpra=_Cpra(cpra.genome, naming),
                analyses=tuple(s.analysis_id for s in self.sources),
            ), require_declarations=True)
            with suppress(FileNotFoundError):
                staged.chmod(S_IMODE(out.stat().st_mode))
            staged.replace(out)
        return result

    def write(
        self, consume: Callable[[WindowShards], _StreamedArtifact],
        *, require_declarations: bool = False,
    ) -> VariantReferenceExtraction:
        """Run the union core and hand its shards to a streaming writer.

        The writer returns only counts and its own phase time, so the parent
        never materialises the union (issues #196/#197).
        """
        streamed: _StreamedArtifact = consume_shards(
            self.sources,
            consume,
            n_workers=self.n_workers,
            options=self.union,
            stats=self.stats,
            readers=self.readers,
            require_declarations=require_declarations,
        )
        if streamed.n_variants == 0:
            raise EmptyReferenceError("the sources yielded no hg38 variants to reference")
        return self.result(streamed, self.stats)

    def result(self, streamed: _StreamedArtifact, stats: Pass1Stats) -> VariantReferenceExtraction:
        return VariantReferenceExtraction(
            output_path=self.output_path,
            n_variants=streamed.n_variants,
            n_source_keys=streamed.n_source_keys,
            n_rsids=streamed.n_rsids,
            map_seconds=stats.map_seconds,
            reduce_seconds=stats.reduce_seconds,
            write_seconds=streamed.write_seconds,
            n_windows=stats.n_windows,
            n_window_shards=stats.n_window_shards,
            n_reduced_windows=stats.n_reduced_windows,
            reduce_levels=stats.reduce_levels,
            lift_collisions=streamed.lift_collisions,
        )


def _write_member(
    member_path: str | Path,
    rsid_by_alid: Mapping[str, str],
    source_keys_by_alid: Mapping[str, list[str]],
    reoriented_by_alid: Mapping[str, list[str]],
    *,
    cpras: bool = False,
) -> None:
    """Write one window's ALIDs, sorted by ``alid_sort_key``, as a gzip member."""
    with gzip.open(member_path, "wt", encoding="utf-8") as handle:
        for alid in sorted(source_keys_by_alid, key=alid_sort_key):
            source_keys = source_keys_by_alid[alid]
            source_keys.sort()
            reoriented = sorted(reoriented_by_alid.get(alid, ()))
            handle.write(
                artifact_line(
                    alid, source_keys, rsid_by_alid.get(alid, ""), reoriented, cpras=cpras,
                )
            )


def _stream_window_artifact(task: tuple[WindowKey, str, str]) -> _WindowArtifact:
    """Compress one final window shard into a standalone gzip member.

    The shard is already sorted by site and holds one record per site, with its
    first-named rsid resolved in rank order by the reduce (issue #109). Sites
    are canonicalised to ALIDs; colliding ALIDs are grouped with their source
    keys sorted, and the ALID's rsid is the first non-empty in site order --
    which is exactly what the materialising writer's ``(rank, site)`` insertion
    produces within one window. Runs in a worker process, so only the member
    path and integer counts cross back (issue #196).
    """
    window, shard_path, member_path = task
    rsid_by_alid: dict[str, str] = {}
    source_keys_by_alid: dict[str, list[str]] = {}
    named: dict[SourceKey, str] = {}
    n_source_keys = 0
    for (chrom, pos, ref, alt), rsid in iter_shard(Path(shard_path)):
        alid = canonical_alid(chrom, pos, ref, alt)
        if rsid:
            named[(chrom, pos, ref, alt)] = rsid
            rsid_by_alid.setdefault(alid, rsid)
        source_keys_by_alid.setdefault(alid, []).append(f"{chrom}:{pos}:{ref}:{alt}")
        n_source_keys += 1
    refuse_disputed_names(named, label=EXTRACTION_LABEL)
    # Nothing on GRCh38 is lifted, so nothing is re-oriented.
    _write_member(member_path, rsid_by_alid, source_keys_by_alid, {})
    return _WindowArtifact(
        window, Path(member_path), len(source_keys_by_alid), n_source_keys, len(rsid_by_alid)
    )


_T = TypeVar("_T")


_R = TypeVar("_R")


def _run_pooled(tasks: Sequence[_T], worker: Callable[[_T], _R], n_workers: int) -> list[_R]:
    """Run ``worker`` over ``tasks`` in a fork pool, preserving task order."""
    workers = min(n_workers, len(tasks))
    if workers <= 1:
        return [worker(task) for task in tasks]
    return list(ordered_map(worker, tasks, workers))


def _concatenate_window_members(
    output_path: Path, artifacts: Sequence[_WindowArtifact]
) -> None:
    """Append each window's gzip member to ``output_path`` in genomic order."""
    with open(output_path, "ab") as target:
        for artifact in sorted(artifacts, key=lambda artifact: artifact.window):
            with open(artifact.path, "rb") as member:
                shutil.copyfileobj(member, target)


def _streaming_output_path(output_path: str | Path) -> Path:
    """The artifact path, with its parent directory ensured to exist."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    return out


def _finish_members(
    out: Path, artifacts: Sequence[_WindowArtifact], write_start: float,
    *, header: str = ARTIFACT_HEADER, lift_collisions: tuple[DroppedSource, ...] = (),
) -> _StreamedArtifact:
    """Write the header member, append the window members, summarise the counts.

    An empty result writes no file at all: a header-only artifact reads back as
    an empty reference, indistinguishable from a real answer, and the caller's
    ``n_variants == 0`` guard must see no artifact on disk (issue #197 review).
    """
    dropped = list(lift_collisions)
    n_variants = n_keys = n_rsids = 0
    for artifact in artifacts:
        n_variants += artifact.n_alids
        n_keys += artifact.n_source_keys
        n_rsids += artifact.n_rsids
        dropped.extend(artifact.lift_collisions)
    if n_variants:
        with gzip.open(out, "wt", encoding="utf-8") as handle:
            handle.write(header)
        _concatenate_window_members(out, artifacts)
    return _StreamedArtifact(
        n_variants=n_variants,
        n_source_keys=n_keys,
        n_rsids=n_rsids,
        write_seconds=time.monotonic() - write_start,
        lift_collisions=tuple(dropped),
    )


def _write_streaming_artifact(
    window_shards: WindowShards,
    *,
    output_path: str | Path,
    n_workers: int,
) -> _StreamedArtifact:
    """Compress each final window in parallel, then concatenate the members.

    The all-hg38 artifact path (issue #196). Each worker reads one already
    sorted final window shard and writes a standalone gzip member; the parent
    writes the header as the first gzip member and appends each window's raw
    bytes in genomic order. The parent never reads a shard row or builds a
    global site set or lookup.
    """
    write_start = time.monotonic()
    shards = window_shards.shards
    if not shards:
        return _StreamedArtifact(0, 0, 0, time.monotonic() - write_start)
    out = _streaming_output_path(output_path)
    ordered = sorted(shards.items(), key=lambda item: item[0])
    with tempfile.TemporaryDirectory(prefix=".variantrefmembers.") as members_dir_str:
        members_dir = Path(members_dir_str)
        tasks = [
            (window, str(spec.path), str(members_dir / f"{index:06d}.window.tsv.gz"))
            for index, ((_assembly, window), spec) in enumerate(ordered)
        ]
        artifacts = _run_pooled(tasks, _stream_window_artifact, n_workers)
        return _finish_members(out, artifacts, write_start)


class _RecordKind(Enum):
    """What an intermediate record is, by the code its line carries."""

    #: A GRCh38 site, at its own coordinate.
    NATIVE = "n"
    #: An hg19 site the lift placed.
    LIFTED = "l"
    #: A lifted site the both-assemblies rule dropped: written nowhere, but still a
    #: locus the lift put on its ALID, so it collides there as `place_union` finds it
    #: (#325).
    PARTNER = "p"


def _lifted_line(
    source: _SourceRecord,
    pre_site: SourceKey,
    alid: str,
    reoriented: bool,
    kind: _RecordKind = _RecordKind.NATIVE,
) -> str:
    """One intermediate record: rank, pre-lift site, post-lift ALID, whether the
    lift re-oriented the site, its rsid, its kind, its declarations and the manifest
    index of the first source that declared it."""
    chunk, spill = source.rank
    chrom, pos, ref, alt = pre_site
    return (
        f"{chunk}\t{spill}\t{chrom}\t{pos}\t{ref}\t{alt}\t{alid}\t{int(reoriented)}"
        f"\t{source.rsid}\t{kind.value}\t{source.declarations}\t{source.declared_rank}\n"
    )


class _SourceRecord(NamedTuple):
    rank: tuple[int, int]
    rsid: str
    declarations: int
    #: The manifest index of the first source that read the site declared (-1: none did):
    #: the Analysis a refusal of the site names (#540).
    declared_rank: int


def _read_assembly_records(
    shards: Sequence[tuple[str, str, int, int]], unplaced: UnplacedSightings | None = None,
) -> tuple[dict[SourceKey, _SourceRecord], dict[SourceKey, _SourceRecord]]:
    """Read one pre-lift window's final shards into per-assembly site records. A sighting in
    a row its harmoniser placed nowhere is noted in ``unplaced`` (#542), as a build's Pass 1
    notes it, and a site only such sightings reached is no record; with no ``unplaced``,
    the extraction's readers were never asked to flag one, and a flagged sighting is
    refused."""
    hg38_records: dict[SourceKey, _SourceRecord] = {}
    hg19_records: dict[SourceKey, _SourceRecord] = {}
    for assembly, path, chunk, spill in shards:
        if assembly == "hg38":
            target = hg38_records
        elif assembly == "hg19":
            target = hg19_records
        else:
            raise ValueError(f"unhandled source_assembly value {assembly!r} in window shards")
        for site, rsid, bits, ranks, rsids in iter_declared_shard(Path(path)):
            if bits & UNPLACED:
                if unplaced is None:
                    raise ValueError(
                        f"{path}: {raw_site_key(site)} was sighted in a row its harmoniser "
                        "placed nowhere, which a version-1 extraction never reads, so its "
                        "reader flagged it unasked"
                    )
                unplaced.note(assembly, site, rsids)
                if bits == UNPLACED:
                    continue
            target[site] = _SourceRecord((chunk, spill), rsid, bits & ~UNPLACED, ranks[0])
    return hg38_records, hg19_records


class _Buckets(NamedTuple):
    """`_bucket_lifted_records`' result: the post-lift buckets, the identities both
    assemblies declared, the re-oriented sites the buckets hold, and the lifted sites
    left out because no Store row can be where they landed (#376, #410)."""

    buckets: dict[WindowKey, list[str]]
    collisions: int
    reoriented: int
    away: Counter[str]


def _bucket_lifted_records(
    hg38_records: Mapping[SourceKey, _SourceRecord],
    hg19_records: Mapping[SourceKey, _SourceRecord],
    lifted: Mapping[SourceKey, str],
    reoriented: AbstractSet[SourceKey],
    size_bp: int,
    away: Mapping[SourceKey, str] = NO_LIFTED_SITES,
) -> _Buckets:
    """Drop cross-assembly ambiguous tuples, then bucket survivors by post-lift window.

    The union's rule, `cross_assembly_collisions`, over the hg38 group and the
    hg19 sites that lifted: every spelling of an identity both declare is
    dropped from both. A routing key fixes its pre-lift window, so the union
    of these window-local rulings is exactly the global one (issue #197).
    ``lifted`` is each lifted site's ALID and ``reoriented`` the sites whose
    statistics the lift re-oriented (issue #354). ``away`` is the hg19 sites the
    lift placed where no Store row can be (`split_lifted`): no bucket holds them, but
    each is a lifted locus for the collision rule (#376, #410). A lifted site the rule
    drops is still bucketed, as a partner only: the lift put it on its ALID, so
    another locus lifted there collides with it (#325). Returns the buckets,
    the number of identities both groups declared, the number of re-oriented
    sites the buckets hold, and how many ``away`` sites were left out, by reason.
    """
    n_tuples, collisions = _colliding_sites(hg38_records.keys(), lifted.keys() | away.keys())
    buckets: dict[WindowKey, list[str]] = {}
    n_reoriented = 0
    n_away = _left_out(away, collisions)
    for site, source in hg38_records.items():
        if site in collisions:
            continue
        buckets.setdefault(window_key(site[0], site[1], size_bp), []).append(
            _lifted_line(source, site, canonical_alid(*site), False)
        )
    for site, source in hg19_records.items():
        alid = lifted.get(site)
        if alid is None:
            continue
        kind = _RecordKind.PARTNER if site in collisions else _RecordKind.LIFTED
        post_chrom, post_pos, _a1, _a2 = alid.split(":")
        n_reoriented += kind is _RecordKind.LIFTED and site in reoriented
        buckets.setdefault(window_key(post_chrom, int(post_pos), size_bp), []).append(
            _lifted_line(source, site, alid, site in reoriented, kind)
        )
    return _Buckets(buckets, n_tuples, n_reoriented, n_away)


def _left_out(
    away: Mapping[SourceKey, str], collisions: AbstractSet[SourceKey]
) -> Counter[str]:
    """How many of ``away`` are left out, by reason: those not already dropped as
    spelling an identity both assemblies declare."""
    return Counter(reason for site, reason in away.items() if site not in collisions)


def _log_lifted_away(counts: Counter[str]) -> None:
    """Say how many source keys the lift placed where no Store row can be, by reason,
    which the Variant Reference leaves out."""
    if counts:
        log.warning(
            "%d source key(s) lifted where no Store row can be, which the Variant "
            "Reference does not hold -- left out (%s)",
            sum(counts.values()),
            ", ".join(f"{reason}: {n}" for reason, n in sorted(counts.items())),
        )


def _colliding_sites(
    hg38: AbstractSet[SourceKey], hg19: AbstractSet[SourceKey]
) -> tuple[int, set[SourceKey]]:
    """`cross_assembly_collisions` over one window's two groups: the number of
    identities both declare, and every site that spells one of them."""
    dropped = cross_assembly_collisions(hg38, hg19)
    if not dropped:
        return 0, set()
    return len(dropped), {
        site for group in (hg38, hg19) for site in group if routing_key(site) in dropped
    }


def _stage_liftover_window(staging: _Staging, task: _LiftStageTask) -> _StagedWindow:
    """Lift one pre-lift window and re-bucket the survivors by post-lift window.

    Both assemblies' final shards are read once, the hg19 rows are lifted with a
    per-worker cached LiftOver, ambiguous raw tuples are dropped from both, and
    each survivor is written to the intermediate sub-shard of the post-lift
    window its hg38 locus falls in, under the ALID its projected alleles name
    and with whether the lift re-oriented it. Lift attempts and failures are
    counted; only bucket paths and counts cross back (issues #197, #354). On version 2,
    the keys only unplaced sightings reached are settled here (`_unplaced_buckets`).
    """
    genome = staging.genome
    hg38_records, hg19_records, unplaced = _read_window(staging, task)
    if genome is not None:
        for site in off_sequence_sites(hg38_records.keys()):
            del hg38_records[site]
    batch = lift_batch(
        hg19_records, chain_file=task.chain_file, from_build="hg19", to_build="hg38",
        sequence=genome,
    ) if hg19_records else LiftBatch({}, 0, 0, {})
    split = split_lifted(batch.rows)
    lifted = {key: row.alid for key, row in split.primary.items()}
    reoriented = {key for key, row in split.primary.items() if statistics_swap(key, row)}
    bucketed = _bucket_lifted_records(
        hg38_records, hg19_records, lifted, reoriented, task.size_bp,
        {**split.away, **batch.dropped},
    )
    shards = _write_bucket_shards(
        bucketed.buckets, Path(task.members_dir) / f"{task.index:06d}.lift",
    )
    for _, path, _, _ in task.shards:
        Path(path).unlink()
    return _StagedWindow(
        shards, batch.attempts, batch.failures, bucketed.collisions, bucketed.reoriented,
        bucketed.away, unplaced,
    )


@dataclass(frozen=True)
class _Staging:
    """What every step-A task shares: version 2's genome and dbSNP table (None on
    version 1)."""

    genome: CpraGenome | None = None
    dbsnp: DbsnpRsids | None = None


def _read_window(
    staging: _Staging, task: _LiftStageTask,
) -> tuple[dict[SourceKey, _SourceRecord], dict[SourceKey, _SourceRecord],
           tuple[_LiftedBucket, ...]]:
    """One pre-lift window's records by assembly (`_read_assembly_records`), and on
    version 2 the entries of the keys only unplaced sightings reached
    (`_unplaced_buckets`)."""
    sightings = None if staging.genome is None else UnplacedSightings()
    hg38_records, hg19_records = _read_assembly_records(task.shards, sightings)
    if sightings is None or not len(sightings):
        return hg38_records, hg19_records, ()
    ordinary = hg38_records.keys() | hg19_records.keys()
    return hg38_records, hg19_records, _unplaced_buckets(staging, sightings, ordinary, task)


def _unplaced_buckets(
    staging: _Staging, sightings: UnplacedSightings, ordinary: AbstractSet[SourceKey],
    task: _LiftStageTask,
) -> tuple[_LiftedBucket, ...]:
    """The entries of the keys in ``sightings`` that only unplaced rows reached, settled as a
    build settles them (`settle_unplaced`, #542), as `_cpra_buckets` lines by their CPRA's
    window. ``ordinary`` is every site an ordinary sighting in the window reached: every
    sighting of a key has its raw position, so the window holds them all.

    A key an ordinary sighting also reached gets no entry of its own: its unplaced rows
    share that sighting's entry, whose key the artifact routes already, or are dropped, so
    the artifact needs nothing more for it, and its route is not asked."""
    assert staging.genome is not None
    routes = settle_unplaced(
        sightings, partial(formed_unplaced, staging.genome), (ordinary, _route_not_asked),
        staging.dbsnp,
    )
    buckets: dict[WindowKey, list[str]] = {}
    for site, cpra in routes.lookup.items():
        chrom, pos, _ref, _alt = cpra.split(":")
        buckets.setdefault(window_key(chrom, int(pos), task.size_bp), []).append(
            f"{cpra}\t{raw_site_key(site)}\t{int(flipped_for_alt(routes.effect_is_alt[site]))}\n"
        )
    return _write_bucket_shards(buckets, Path(task.members_dir) / f"{task.index:06d}.unplaced")


def _route_not_asked(site: SourceKey) -> UnplacedRoute | None:
    """`settle_unplaced`'s ``route_of`` in extraction, which records only the entries of
    keys no ordinary sighting reached (`_unplaced_buckets`)."""
    return None


def _write_bucket_shards(
    buckets: Mapping[WindowKey, list[str]], prefix: Path,
) -> tuple[_LiftedBucket, ...]:
    specs: list[_LiftedBucket] = []
    for index, (post_window, lines) in enumerate(buckets.items()):
        sub_shard_path = Path(f"{prefix}.{index:03d}.tsv")
        with open(sub_shard_path, "w", encoding="utf-8") as handle:
            handle.writelines(lines)
        specs.append(_LiftedBucket(post_window, sub_shard_path))
    return tuple(specs)


class _LiftedRecord(NamedTuple):
    """One intermediate record, typed."""

    chunk: int
    spill: int
    #: The pre-lift source site.
    site: SourceKey
    #: The post-lift ALID.
    alid: str
    #: Whether the lift re-oriented the site.
    reoriented: bool
    rsid: str
    kind: _RecordKind
    declarations: int
    declared_rank: int

    @property
    def order(self) -> tuple[int, int, SourceKey]:
        """``(rank, site)``: the order the materialising writer inserted records in."""
        return self.chunk, self.spill, self.site


def _read_lifted_records(paths: Sequence[str]) -> list[_LiftedRecord]:
    """Read step A's intermediate sub-shards back into typed records."""
    records: list[_LiftedRecord] = []
    for path in paths:
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                chunk, spill, chrom, pos, ref, alt, alid, reoriented, rsid, kind, bits, rank = (
                    line.rstrip("\n").split("\t")
                )
                records.append(
                    _LiftedRecord(
                        int(chunk),
                        int(spill),
                        (chrom, int(pos), ref, alt),
                        alid,
                        reoriented == "1",
                        rsid,
                        _RecordKind(kind),
                        int(bits),
                        int(rank),
                    )
                )
    return records


def _compress_lifted_window(task: _LiftMergeTask) -> _WindowArtifact:
    """Merge one post-lift window's intermediate sub-shards into a gzip member.

    Records are ordered by ``(rank, pre-lift site)``, so an ALID several records
    resolve to takes the first non-empty rsid exactly as the materialising
    writer's global ``(rank, site)`` insertion did. Source keys are combined and
    sorted, the ones the lift re-oriented are listed again apart, and the
    window's ALIDs are sorted by ``alid_sort_key``.

    Every site of an ALID is in its post-lift window, so the lift-collision rule
    is applied here, held to the lifted sites (`find_lift_collisions`, #325): each
    lifted site of an ALID two source loci reach is written nowhere and returned.
    """
    records, dropped = _without_lift_collisions(_read_lifted_records(task.sub_shards))
    rsid_by_alid: dict[str, str] = {}
    source_keys_by_alid: dict[str, list[str]] = {}
    reoriented_by_alid: dict[str, list[str]] = {}
    named: dict[SourceKey, str] = {}
    for record in records:
        alid = record.alid
        if record.rsid:
            named.setdefault(record.site, record.rsid)
            rsid_by_alid.setdefault(alid, record.rsid)
        source_key = raw_site_key(record.site)
        source_keys_by_alid.setdefault(alid, []).append(source_key)
        if record.reoriented:
            reoriented_by_alid.setdefault(alid, []).append(source_key)
    refuse_disputed_names(named, label=EXTRACTION_LABEL)
    _write_member(task.member_path, rsid_by_alid, source_keys_by_alid, reoriented_by_alid)
    return _WindowArtifact(
        task.window,
        Path(task.member_path),
        len(source_keys_by_alid),
        sum(len(keys) for keys in source_keys_by_alid.values()),
        len(rsid_by_alid),
        dropped,
    )


def _without_lift_collisions(
    records: Sequence[_LiftedRecord],
) -> tuple[list[_LiftedRecord], tuple[DroppedSource, ...]]:
    """The records to write, in ``(rank, site)`` order, and each lifted source a
    collision drops (`find_lift_collisions`, held to the lifted sites, #325).

    A partner record -- a lifted site the both-assemblies rule dropped -- collides
    like any lifted site and is never written itself."""
    ordered = sorted(records, key=lambda record: record.order)
    kept, collided, _groups = _split_lift_collisions(ordered)
    return kept, tuple(DroppedSource(r.alid, raw_site_key(r.site), r.rsid) for r in collided)


def _split_lift_collisions(
    records: Sequence[_LiftedRecord],
) -> tuple[list[_LiftedRecord], list[_LiftedRecord], LiftCollisions]:
    groups = find_lift_collisions(
        {r.site: r.alid for r in records if r.kind is not _RecordKind.NATIVE}
    )
    collided = collided_sites(groups)
    kept: list[_LiftedRecord] = []
    dropped: list[_LiftedRecord] = []
    for record in records:
        if record.kind is not _RecordKind.NATIVE and record.site in collided:
            dropped.append(record)
        elif record.kind is not _RecordKind.PARTNER:
            kept.append(record)
    return kept, dropped, groups


class _Cpra(NamedTuple):
    """Version 2's references: the verified genome, and the dbSNP table named with it."""

    genome: CpraGenome
    naming: BuildDbsnp


@dataclass(frozen=True)
class _Settling:
    """What every window's settlement shares: the genome, the manifest's Analyses in
    order, which a refusal names by a record's declared rank, and #543's check. The check
    reaches each forked worker by inheritance and lives as long as it does, so the
    placements one window reads are not read again by the next: a placement depends on
    the table alone (`LiftRsidCheck`)."""

    genome: CpraGenome
    analyses: tuple[str, ...]
    lift_rsids: LiftRsidCheck


def _settle_window(shared: _Settling, task: _CpraStageTask) -> _SettledWindow:
    """Judge collisions at their lifted placements, then regroup by the normalised key. A
    lifted mismatch GRCh38 carries an allele of is refused, naming the Analysis whose
    source first declared it (#540)."""
    kept, collided, groups = _split_lift_collisions(_read_lifted_records(task.sub_shards))
    try:
        return _settled_window(shared, task, kept, collided, groups)
    except LiftMismatchCarriesAllele as exc:
        ranks: dict[object, int] = {
            record.site: record.declared_rank for record in chain(kept, collided)
        }
        rank = ranks.get(exc.sites[0]) if exc.sites else None
        raise exc.by_analysis(shared.analyses, rank) from exc


def _settled_window(
    shared: _Settling, task: _CpraStageTask, kept: Sequence[_LiftedRecord],
    collided: Sequence[_LiftedRecord], groups: LiftCollisions,
) -> _SettledWindow:
    """`_settle_window`'s work on one window's records. A kept lifted site whose source rsid
    dbSNP places far from its CPRA is dropped, as a build drops it (#543); a collided one
    is settled for its target alone, as a build settles it, and is not asked."""
    placements: dict[SourceKey, str] = {}
    lifted: set[SourceKey] = set()
    swapped: set[SourceKey] = set()
    declarations = SiteDeclarations()
    for record in chain(kept, collided):
        placements[record.site] = record.alid
        declarations.note_bits(record.site, record.declarations)
        if record.kind is not _RecordKind.NATIVE:
            lifted.add(record.site)
        if record.reoriented:
            swapped.add(record.site)
    settled = settle_placement(
        placements, swapped, lifted=lifted,
        settlement=CpraSettlement(shared.genome, declarations),
        site_rsids=_kept_lift_rsids(shared.lift_rsids, kept),
    )
    targets = {alid: target_cpra(alid, group, settled.lookup) for alid, group in groups.items()}
    dropped = tuple(
        DroppedSource(targets[r.alid], raw_site_key(r.site), r.rsid) for r in collided
    )
    buckets = _cpra_buckets(kept, settled.lookup, settled.effect_is_alt, task.size_bp)
    shards = _write_bucket_shards(buckets, task.prefix)
    for path in task.sub_shards:
        Path(path).unlink()
    return _SettledWindow(shards, dropped, len(settled.unformed))


def _kept_lift_rsids(check: LiftRsidCheck, kept: Sequence[_LiftedRecord]) -> SiteRsids:
    """What settlement checks each kept lifted site's rsid with (#543): the extraction's
    check, and the rsid its hg19 sources first named it by; any other site names none, so
    is not asked."""
    rsids = {record.site: record.rsid for record in kept if record.kind is _RecordKind.LIFTED}
    return SiteRsids(check, lambda site: rsids.get(site, ""))


def _cpra_buckets(
    records: Sequence[_LiftedRecord], lookup: Mapping[SourceKey, str],
    effect_is_alt: Mapping[SourceKey, bool], size_bp: int,
) -> dict[WindowKey, list[str]]:
    buckets: dict[WindowKey, list[str]] = {}
    for record in records:
        cpra = lookup.get(record.site)
        if cpra is None:
            continue
        chrom, pos, _ref, _alt = cpra.split(":")
        flipped = flipped_for_alt(effect_is_alt[record.site])
        buckets.setdefault(window_key(chrom, int(pos), size_bp), []).append(
            f"{cpra}\t{raw_site_key(record.site)}\t{int(flipped)}\n"
        )
    return buckets


def _compress_cpra_window(task: _LiftMergeTask) -> _WindowArtifact:
    """A CPRA's normalized window receives all its spellings, including shifted indels."""
    source_keys: dict[str, list[str]] = {}
    reoriented: dict[str, list[str]] = {}
    for path in task.sub_shards:
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                cpra, key, flip = line.rstrip("\n").split("\t")
                source_keys.setdefault(cpra, []).append(key)
                if flip == "1":
                    reoriented.setdefault(cpra, []).append(key)
    _write_member(task.member_path, {}, source_keys, reoriented, cpras=True)
    for path in task.sub_shards:
        Path(path).unlink()
    return _WindowArtifact(
        task.window, Path(task.member_path), len(source_keys),
        sum(len(keys) for keys in source_keys.values()), 0,
    )


def _stage_all_windows(
    shards: Mapping[tuple[str, WindowKey], ShardSpec],
    size_bp: int,
    n_workers: int,
    chain_file: str | None,
    work_dir: str,
    staging: _Staging,
) -> list[_StagedWindow]:
    """Step A: one lift-and-rebucket task per pre-lift window, in parallel."""
    by_window: dict[WindowKey, list[tuple[str, str, int, int]]] = {}
    for (assembly, window), spec in sorted(shards.items()):
        by_window.setdefault(window, []).append(
            (assembly, str(spec.path), spec.rank[0], spec.rank[1])
        )
    tasks = [
        _LiftStageTask(
            index=index,
            window=window,
            shards=tuple(specs),
            size_bp=size_bp,
            members_dir=work_dir,
            chain_file=chain_file,
        )
        for index, (window, specs) in enumerate(sorted(by_window.items()))
    ]
    return list(ordered_map(
        _stage_liftover_window, tasks, min(n_workers, len(tasks)), shared=staging,
    ))


def _enforce_liftover_threshold(staged: Sequence[_StagedWindow], threshold: float) -> None:
    """Aggregate per-window lift counts and fail before writing any artifact."""
    attempts = sum(stage.attempts for stage in staged)
    failures = sum(stage.failures for stage in staged)
    if not failures:
        return
    rate = failures / attempts
    log.warning(
        "Liftover hg19→hg38: %d/%d variants failed (%.1f%%) across %d window(s)",
        failures,
        attempts,
        rate * 100,
        len(staged),
    )
    if rate > threshold:
        raise LiftoverFailureError(
            f"Liftover failure rate {rate:.1%} ({failures}/{attempts}) exceeds "
            f"threshold {threshold:.1%}"
        )


def _merge_lifted_windows(
    staged: Sequence[_StagedWindow], n_workers: int, work_dir: str
) -> list[_WindowArtifact]:
    """Step B: merge each post-lift window's sub-shards and compress it."""
    tasks = _member_tasks(_bucket_paths(staged), work_dir)
    return _run_pooled(tasks, _compress_lifted_window, n_workers)


def _bucket_paths(
    staged: Sequence[_StagedWindow | _SettledWindow],
) -> dict[WindowKey, list[str]]:
    buckets_by_post: dict[WindowKey, list[str]] = {}
    for stage in staged:
        for bucket in stage.buckets:
            buckets_by_post.setdefault(bucket.post_window, []).append(str(bucket.path))
    return buckets_by_post


def _member_tasks(
    paths_by_window: Mapping[WindowKey, list[str]], work_dir: str,
) -> list[_LiftMergeTask]:
    return [
        _LiftMergeTask(
            window=window,
            sub_shards=tuple(paths),
            member_path=str(Path(work_dir) / f"member.{index:06d}.tsv.gz"),
        )
        for index, (window, paths) in enumerate(sorted(paths_by_window.items()))
    ]


def _write_cpra_members(
    staged: Sequence[_StagedWindow], shared: _Settling, n_workers: int,
    work_dir: str, size_bp: int,
) -> tuple[list[_WindowArtifact], tuple[DroppedSource, ...]]:
    tasks = [
        _CpraStageTask(tuple(paths), Path(work_dir) / f"{index:06d}.cpra", size_bp)
        for index, (_window, paths) in enumerate(sorted(_bucket_paths(staged).items()))
    ]
    settled = list(ordered_map(_settle_window, tasks, min(n_workers, len(tasks)), shared=shared))
    log.info("CPRA settlement left %d sites without a CPRA", sum(s.unformed for s in settled))
    paths = _bucket_paths(settled)
    for stage in staged:
        for bucket in stage.unplaced:
            paths.setdefault(bucket.post_window, []).append(str(bucket.path))
    members = _member_tasks(paths, work_dir)
    drops = tuple(sorted(row for stage in settled for row in stage.dropped))
    return _run_pooled(members, _compress_cpra_window, n_workers), drops


def _write_lifted_streaming_artifact(
    window_shards: WindowShards,
    *,
    output_path: str | Path,
    n_workers: int,
    window_size_mb: float,
    chain_file: str | Path | None,
    liftover_failure_threshold: float,
    cpra: _Cpra | None = None,
    analyses: Sequence[str] = (),
) -> _StreamedArtifact:
    """Lift, re-window and concatenate every pre-lift window's records.

    Step A lifts each pre-lift window; the parent aggregates attempt/failure
    counts and enforces the threshold before any post-lift member is written,
    and logs how many keys the lift re-oriented (issue #354). Step B merges the
    intermediate sub-shards per post-lift window and compresses each; step C
    writes the header and appends the post-lift members in genomic order. V2
    settles each window after lifting, then regroups by the normalised CPRA's
    window before compression so left shifts and trimming can cross windows.
    Each task holds one window's records. The coordinator holds shard paths,
    counts and the collision ledger (issue #197).
    """
    size_bp = window_size_bp(window_size_mb)
    write_start = time.monotonic()
    shards = window_shards.shards
    if not shards:
        return _StreamedArtifact(0, 0, 0, time.monotonic() - write_start)
    out = _streaming_output_path(output_path)
    with tempfile.TemporaryDirectory(prefix=".variantreflift.") as work_dir:
        chain_file_str = str(chain_file) if chain_file is not None else None
        staging = _Staging() if cpra is None else _Staging(cpra.genome, cpra.naming.table)
        staged = _stage_all_windows(shards, size_bp, n_workers, chain_file_str, work_dir, staging)
        log_cross_assembly_drop(sum(stage.collisions for stage in staged))
        _enforce_liftover_threshold(staged, liftover_failure_threshold)
        _log_lifted_away(sum((stage.away for stage in staged), Counter()))
        if cpra is None:
            log.info(
                "Liftover re-oriented %d source key(s), recorded in reoriented_keys",
                sum(stage.reoriented for stage in staged),
            )
            artifacts = _merge_lifted_windows(staged, n_workers, work_dir)
            streamed = _finish_members(out, artifacts, write_start)
        else:
            settling = _Settling(cpra.genome, tuple(analyses), LiftRsidCheck(cpra.naming.table))
            artifacts, dropped = _write_cpra_members(
                staged, settling, n_workers, work_dir, size_bp,
            )
            streamed = _finish_members(
                out, artifacts, write_start, lift_collisions=dropped,
                header=cpra_artifact_header(cpra_dbsnp_identity(cpra.naming.identity)),
            )
    _log_lift_collisions(streamed.lift_collisions)
    return streamed


def _log_lift_collisions(dropped: Sequence[DroppedSource]) -> None:
    """Say how many lifted sources a collision kept out of the artifact (#325)."""
    if dropped:
        first = min(dropped)
        log.warning(
            "%d lifted source key(s) reach an ALID another source locus also lifts onto "
            "(first: %s from %s) -- all are left out of the Variant Reference, never one "
            "routed there",
            len(dropped), first.alid, first.source_key,
        )

