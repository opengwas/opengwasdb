"""Build one Ragged Observed-Only Store from several BESD file sets (ADR 0130).

A QTL release is often one BESD file set a tissue: the same probes, mostly the same
variants, and each tissue's own samples, so its own allele frequencies and its own indels'
references. Each set is read by exactly the phases a build of it alone runs
(`build_besd`): its own axis, its own collisions dropped, its own `.esi` frequencies
checked, and its own probes judged onto it. What is new is only what joins them:

1. The sets are read side by side in forked workers, each leaving its associations on
   disk (`RaggedCSRWriter.spill`), so the parent never holds them.
2. The Store's axis is the union of the sets' axes, and each set's Variant Indexes are
   rewritten as the union's. A variant one set drops is dropped for that set alone.
3. Everything is then written once, as any Ragged build writes what it holds.

So an Analysis holds the associations, frequencies and top hits it would hold in a Store
built from its set alone.
"""

from __future__ import annotations

import hashlib
import shutil
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from itertools import groupby
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from opengwasdb.admission import AdmissionRecord, AnalysisRules, admission_record_for
from opengwasdb.build.cpra_build import named_build
from opengwasdb.build.eaf_orientation import (
    EafOrientationReport,
    EafReference,
    load_eaf_reference,
)
from opengwasdb.build.ordered_pool import ordered_map, owned_pools
from opengwasdb.encoding.memory import pool_workers, release_freed_heap
from opengwasdb.layouts.ragged import RaggedBuildResult
from opengwasdb.layouts.ragged.besd_file_sets import (
    BesdFileSet,
    BesdFileSetError,
    read_file_sets,
)
from opengwasdb.layouts.ragged.besd_reader import read_epi
from opengwasdb.layouts.ragged.build_besd import (
    BesdBuildRequest,
    ProbeScopes,
    analysis_records,
    annotation_provenance,
    axis_and_sources,
    ingest_besd,
    named_probes,
    probe_orientation,
    sequence_rules,
    stamp_probe_scopes,
    summarise,
    verify_eaf,
    write_associations,
    write_besd_outputs,
    write_manifest,
)
from opengwasdb.layouts.ragged.zarr_csr import RaggedCSRWriter, remap_spilled_variants
from opengwasdb.model.analyses import Analysis
from opengwasdb.model.enums import coverage_for_layout
from opengwasdb.readers.besd import BESD_SUFFIXES, besd_member_files, forget_besd_sources
from opengwasdb.store.open import OpenGWASDBStore, StagedRelease
from opengwasdb.store_reader.enums import AssociationCoverage, PrimaryStorageLayout
from opengwasdb.variants.axis import CPRA_AXIS, AxisRows, sorted_alids, write_variant_axis

#: What a worker holds to read one file set, a byte of its `.esi` and of its `.besd`. Its
#: axis is built from a Python object a variant: GTEx's 440 MB `.esi`s peak at 20 GB. Its
#: associations are held at 16 bytes each, as the `.besd` holds them, and copied once.
_BYTES_PER_ESI_BYTE = 48
_BYTES_PER_BESD_BYTE = 2
#: What a worker holds to join one chromosome of every set, a byte of the largest `.esi`: a
#: twelfth of fifty sets' keys at most, each a string. And to rewrite one set's indexes.
_BYTES_PER_JOINED_ESI_BYTE = 10
_BYTES_PER_REMAPPED_ESI_BYTE = 1
#: A chromosome's variants in one set's axis, and their rows on the joined axis's.
_KEYS, _ROWS = ".keys.txt", ".rows.npy"

#: A file set's three files, each one's inode, size and time of change.
_Stamps = list[tuple[int, int, int]]


def build_ragged_from_besd_sets(
    file_sets: str | Path,
    output_path: str | Path,
    *,
    store_id: str,
    release_id: str,
    association_coverage: AssociationCoverage | str,
    byte_genome: str | Path,
    dbsnp: str | Path,
    analyses_path: str | Path | None = None,
    overwrite: bool = False,
    store_esi_eaf: bool = False,
    eaf_reference: str | Path | None = None,
    eaf_reference_ancestry: str | None = None,
    allow_unverified_eaf: bool = False,
    admission_record: str | Path | None = None,
    n_workers: int = 1,
    id_separator: str = "::",
) -> RaggedBuildResult:
    """Build one Ragged Observed-Only Store from the file sets ``file_sets`` names.

    ``file_sets`` is a table (`besd_file_sets`) giving each set's tissue and indel
    references. Every set is on GRCh38, and the Store is a 0.4.0 one. The other options
    are `build_ragged_from_besd`'s, each applied to every set: ``analyses_path`` names
    every set's Analyses, and with ``store_esi_eaf`` each set's own `.esi` frequencies are
    checked against ``eaf_reference`` and stored on its own associations.
    ``n_workers`` is how many sets are read at once, and how many workers write, each
    capped by memory; the Store is the same whatever the count.
    """
    sets = read_file_sets(file_sets)
    out = Path(output_path)
    with named_build(byte_genome, dbsnp) as (cpra, dbsnp_input):
        request = BesdBuildRequest(
            cpra=cpra, dbsnp=dbsnp_input, store_id=store_id, release_id=release_id,
            coverage=coverage_for_layout(association_coverage, PrimaryStorageLayout.RAGGED),
            analyses_path=analyses_path, tissue=None, source_build="hg38", chain_file=None,
            variant_reference=None, store_esi_eaf=store_esi_eaf, eaf_reference=eaf_reference,
            eaf_reference_ancestry=eaf_reference_ancestry,
            allow_unverified_eaf=allow_unverified_eaf,
            admission_record=admission_record_for(output_path, admission_record),
            n_workers=n_workers, id_separator=id_separator,
        )
        with OpenGWASDBStore.staging(out, overwrite=overwrite) as staged:
            with _spill_beside(staged.path) as spill, owned_pools():
                csr = _build_release(staged, sets, request, spill)
                return summarise(out, csr, request.coverage)


@contextmanager
def _spill_beside(staged: Path) -> Iterator[Path]:
    """A directory beside the staged release, on its disk, gone when the build ends."""
    spill = staged.parent / f"{staged.name}.besd-spill"
    spill.mkdir()
    try:
        yield spill
    finally:
        shutil.rmtree(spill, ignore_errors=True)


@dataclass(frozen=True)
class _SetsPlan:
    """What reading every file set shares, inherited by the forked workers."""

    sets: Sequence[BesdFileSet]
    #: Each set's Analysis ids, in its `.epi`'s order.
    ids: Sequence[Sequence[str]]
    request: BesdBuildRequest
    record: AdmissionRecord
    rules: Mapping[str, AnalysisRules]
    se_divisors: Mapping[str, float]
    spill: Path
    #: Each set's files as they were before its `.epi` was read for ``ids`` and the analyses.
    stamps: Sequence[_Stamps]
    #: The Reference EAFs every set's check reads, whole: read once, before the first set.
    reference: EafReference | None

    def directory(self, i: int) -> Path:
        return self.spill / str(i)


class _ReadSet(NamedTuple):
    """What a worker returns of a set it read; its associations and axis are on disk."""

    scopes: list[ProbeScopes]
    orientation: EafOrientationReport | None
    provenance: dict[str, Any]
    #: The chromosomes of its axis, in order.
    chromosomes: list[str]


def _build_release(
    staged: StagedRelease, sets: list[BesdFileSet], request: BesdBuildRequest, spill: Path
) -> RaggedCSRWriter:
    plan, analyses = _planned(sets, request, spill)
    read = list(ordered_map(_read_set, range(len(sets)), _set_workers(plan), shared=plan))
    counts = plan.record.finish().counts
    joined = _join_axes(plan, [found.chromosomes for found in read])
    dbsnp = write_variant_axis(
        staged.path, AxisRows(joined), {}, joined, series=CPRA_AXIS, dbsnp=request.dbsnp,
        n_workers=request.n_workers,
    )
    csr = RaggedCSRWriter(len(joined))
    for i in range(len(sets)):
        csr.adopt_spill(plan.directory(i))
    encoding = write_associations(
        csr, staged.path, n_plane=False, n_workers=request.n_workers
    )
    orientation = _joined_orientation(read, plan.ids)
    analyses = stamp_probe_scopes(
        analyses, [scope for found in read for scope in found.scopes],
        stores_frequencies=request.store_esi_eaf, orientation=orientation,
    )
    write_besd_outputs(staged, csr.counted(analyses), encoding, request)
    assert request.cpra is not None  # `named_build` was given a Byte Genome
    write_manifest(
        staged, request.store_id, request.release_id,
        n_variants=csr.n_variants, n_analyses=csr.n_analyses, n_associations=csr.n_associations,
        source={"source_besd_file_sets": [found.provenance for found in read]},
        source_build=request.source_build, association_coverage=request.coverage,
        encoding=encoding,
        annotations=annotation_provenance(orientation, request, None, None),
        cpra=request.cpra.declared(counts), dbsnp=dbsnp,
    )
    return csr


def _planned(
    sets: list[BesdFileSet], request: BesdBuildRequest, spill: Path
) -> tuple[_SetsPlan, list[Analysis]]:
    """What the workers share, and every set's Analyses, in the sets' order."""
    stamps = [_stamps(file_set.prefix) for file_set in sets]  # before any `.epi` is read
    named = [
        named_probes(
            read_epi(besd_member_files(file_set.prefix)[1]), file_set.tissue, request.id_separator
        )
        for file_set in sets
    ]
    ids = [[probe.analysis_id for probe in found] for found in named]
    _refuse_shared_ids(sets, ids)
    analyses, se_divisors = analysis_records(
        [probe for found in named for probe in found], request.analyses_path
    )
    _require_own_tissues(analyses, sets, ids, request.analyses_path)
    record = AdmissionRecord.open(
        request.admission_record, [a.analysis_id for a in analyses], command="build-ragged-besd"
    )
    # `verify_eaf` refuses a set with no frequency, so all hold them or none is asked to.
    rules = sequence_rules(request, analyses, stores_frequencies=request.store_esi_eaf)
    return _SetsPlan(
        sets, ids, request, record, rules, se_divisors, spill, stamps, _whole_reference(request)
    ), analyses


def _whole_reference(request: BesdBuildRequest) -> EafReference | None:
    """``--eaf-reference`` whole. Each set samples its own sites of it, so one read for all
    keeps every row, where a build of one set keeps its sample's; the workers inherit it."""
    if not request.store_esi_eaf or request.eaf_reference is None:
        return None
    return load_eaf_reference(
        request.eaf_reference, None, ancestry=request.eaf_reference_ancestry
    )


def _refuse_shared_ids(sets: Sequence[BesdFileSet], ids: Sequence[Sequence[str]]) -> None:
    """An Analysis is one probe in one tissue: two sets that name one are never merged."""
    held: dict[str, BesdFileSet] = {}
    for file_set, named in zip(sets, ids, strict=True):
        for name in named:
            if name in held:
                raise BesdFileSetError(
                    f"Analysis {name!r} is in {held[name]} and again in {file_set}"
                )
            held[name] = file_set


def _require_own_tissues(
    analyses: Sequence[Analysis], sets: Sequence[BesdFileSet], ids: Sequence[Sequence[str]],
    analyses_path: str | Path | None,
) -> None:
    """Each Analysis's `tissue` is its file set's: an ``analyses_path`` row that says another
    would label one tissue's statistics as another's, beside an id that names the first."""
    tissues = [s.tissue for s, named in zip(sets, ids, strict=True) for _ in named]
    for analysis, tissue in zip(analyses, tissues, strict=True):
        if analysis.tissue != tissue:
            raise BesdFileSetError(
                f"{analyses_path}: Analysis {analysis.analysis_id!r} has tissue "
                f"{analysis.tissue!r}, and its BESD file set's is {tissue!r}"
            )


def _set_workers(plan: _SetsPlan) -> int:
    def unit_bytes(file_set: BesdFileSet) -> int:
        esi, _epi, besd = besd_member_files(file_set.prefix)
        return (
            _BYTES_PER_ESI_BYTE * esi.stat().st_size + _BYTES_PER_BESD_BYTE * besd.stat().st_size
        )

    return pool_workers(
        plan.request.n_workers, max(map(unit_bytes, plan.sets)), what="BESD file sets",
        unit="file set", units=len(plan.sets), result_bytes=1 << 24,
    )


def _read_set(plan: _SetsPlan, i: int) -> _ReadSet:
    """Read one file set onto its own axis, and spill both; runs in a worker. Whatever
    stops it is raised naming the set: the message of a build of one names no set."""
    try:
        return _read(plan, i)
    except (ValueError, RuntimeError, OSError) as exc:
        raise BesdFileSetError(f"{plan.sets[i]}: {exc}") from exc
    finally:
        # The worker reads another set next: what it holds of this one would be added to it.
        forget_besd_sources()
        release_freed_heap()


def _read(plan: _SetsPlan, i: int) -> _ReadSet:
    file_set = plan.sets[i]
    request = replace(
        plan.request, tissue=file_set.tissue, indel_references=file_set.indel_references
    )
    members = _Members.of(file_set.prefix, plan.stamps[i])
    axis, sources = axis_and_sources(file_set.prefix, request)
    orientation = verify_eaf(axis, request, reference=plan.reference)
    csr, scopes = ingest_besd(
        sources, axis, plan.ids[i], None, plan.record, plan.rules, plan.se_divisors
    )
    directory = plan.directory(i)
    directory.mkdir()
    csr.spill(directory)
    chromosomes = _write_keys(directory, [variant.alid for variant in axis.variants])
    members.require_unchanged()
    provenance: dict[str, Any] = {
        "prefix": str(file_set.prefix),
        "tissue": file_set.tissue,
        "sha256": members.sha256,
        "n_variants": csr.n_variants,
        "n_analyses": csr.n_analyses,
        "n_associations": csr.n_associations,
        "n_collisions": axis.collisions.n_entries,
        "n_collision_groups": axis.collisions.n_groups,
        "indel_references": axis.indel_references,
    }
    if orientation is not None:
        (shared,) = orientation.evidence
        evidence = shared.to_dict()
        provenance["eaf_orientation"] = {
            "n_sites": orientation.n_sites,
            **{name: evidence[name] for name in ("outcome", "n_overlap", "r")},
        }
    return _ReadSet(scopes, orientation, provenance, chromosomes)


class _Members(NamedTuple):
    """A file set's three files, each's checksum by its extension, and what they were before
    the build read any (``stamps``)."""

    prefix: Path
    sha256: dict[str, str]
    stamps: _Stamps

    @classmethod
    def of(cls, prefix: Path, stamps: _Stamps) -> _Members:
        digests = {}
        for suffix, member in zip(BESD_SUFFIXES, besd_member_files(prefix), strict=True):
            with member.open("rb") as handle:
                digests[suffix.removeprefix(".")] = hashlib.file_digest(
                    handle, "sha256"
                ).hexdigest()
        return cls(prefix, digests, stamps)

    def require_unchanged(self) -> None:
        if _stamps(self.prefix) != self.stamps:
            raise BesdFileSetError("its files changed while the build read them")


def _stamps(prefix: Path) -> _Stamps:
    found = [member.stat() for member in besd_member_files(prefix)]
    return [(stat.st_ino, stat.st_size, stat.st_mtime_ns) for stat in found]


def _write_keys(directory: Path, keys: Sequence[str]) -> list[str]:
    """One set's axis, a file a chromosome, each numbered by its place on it; the
    chromosomes, in that order. An axis holds each chromosome's variants together."""
    chromosomes = []
    for chromosome, run in groupby(keys, key=lambda key: key.partition(":")[0]):
        path = directory / f"{chromosome}{_KEYS}"
        if path.exists():
            raise BesdFileSetError(f"its axis holds chromosome {chromosome} in two places")
        path.write_text("".join(f"{key}\n" for key in run), encoding="utf-8")
        chromosomes.append(chromosome)
    return chromosomes


def _join_axes(plan: _SetsPlan, chromosomes: Sequence[Sequence[str]]) -> list[str]:
    """The union of the sets' axes, in spec §4.0's order, and each set's spilled Variant
    Indexes rewritten as its rows. ``chromosomes`` is each set's (`_write_keys`).

    A worker joins one chromosome of every set, since no key is on two; another then
    rewrites one set from where each of its chromosomes' variants went."""
    found = sorted({name for named in chromosomes for name in named})
    esi_bytes = max(besd_member_files(s.prefix)[0].stat().st_size for s in plan.sets)
    workers = pool_workers(
        plan.request.n_workers, _BYTES_PER_JOINED_ESI_BYTE * esi_bytes, what="joining axes",
        unit="chromosome", units=len(found), result_bytes=esi_bytes // 4,
    )
    runs = dict(zip(
        found, ordered_map(_join_chromosome, found, workers, shared=plan), strict=True
    ))
    # Each chromosome's keys are in order, and its first places it among the others.
    joined: list[str] = []
    starts: dict[str, int] = {}
    place = {run[0]: name for name, run in runs.items()}
    for key in sorted_alids(place):
        starts[place[key]] = len(joined)
        joined.extend(runs.pop(place[key]))
    print(f"Joined axis: {len(joined):,} variants of {len(plan.sets)} file sets")
    rewriters = pool_workers(
        plan.request.n_workers, _BYTES_PER_REMAPPED_ESI_BYTE * esi_bytes,
        what="rewriting Variant Indexes", unit="file set", units=len(plan.sets), result_bytes=64,
    )
    shared = (plan, chromosomes, starts, len(joined))
    for _done in ordered_map(_rewrite_indexes, range(len(plan.sets)), rewriters, shared=shared):
        pass
    return joined


def _join_chromosome(plan: _SetsPlan, chromosome: str) -> list[str]:
    """One chromosome's variants in every set, in order; where each set's went is left
    beside its keys."""
    held: dict[int, list[str]] = {}
    for i in range(len(plan.sets)):
        path = plan.directory(i) / f"{chromosome}{_KEYS}"
        if path.exists():
            held[i] = path.read_text(encoding="utf-8").splitlines()
    joined = sorted_alids(key for keys in held.values() for key in keys)
    row_of = {key: row for row, key in enumerate(joined)}
    for i, keys in held.items():
        rows = np.fromiter(map(row_of.__getitem__, keys), dtype=np.int32, count=len(keys))
        np.save(plan.directory(i) / f"{chromosome}{_ROWS}", rows)
    return joined


def _rewrite_indexes(
    shared: tuple[_SetsPlan, Sequence[Sequence[str]], Mapping[str, int], int], i: int
) -> None:
    plan, chromosomes, starts, n_variants = shared
    directory = plan.directory(i)
    rows = [starts[c] + np.load(directory / f"{c}{_ROWS}") for c in chromosomes[i]]
    variant_of = np.concatenate([np.empty(0, dtype=np.int32), *rows]).astype(np.int32)
    remap_spilled_variants(directory, variant_of, n_variants)


def _joined_orientation(
    read: Sequence[_ReadSet], ids: Sequence[Sequence[str]]
) -> EafOrientationReport | None:
    """Every probe's evidence, each its own set's outcome; None where no frequency is
    stored. Each set was compared with the one reference, over its own sites."""
    reports = [
        report for found, named in zip(read, ids, strict=True)
        if (report := probe_orientation(found.orientation, named, found.scopes)) is not None
    ]
    if not reports:
        return None
    return replace(
        reports[0],
        evidence=tuple(evidence for report in reports for evidence in report.evidence),
        n_sites=sum(report.n_sites for report in reports),
    )
