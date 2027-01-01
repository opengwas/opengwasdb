"""Build a Ragged Observed-Only Store from BESD files.

``build_ragged_from_besd`` is a thin orchestrator over five private phases,
each a cohesive stage of the build: source reading (ESI/EPI), the canonical
variant axis (with inline hg19→hg38 liftover), Analysis metadata, CSR
ingestion and encoding, and the indexes + manifest output. The split exists so
no single function carries the whole build's branching (issue #130); the
fail-loud rules each phase applies live beside the code that applies them.

Two opt-in per-association annotations ride the CSR beside `z`/`se` (issue
#302, ADR 0067): the `.esi` frequency, with `--store-esi-eaf`, and each pair's
sample size from a `--sample-size-table`. A build given neither writes exactly
the release it wrote before either existed, whatever its `.esi` reports.

A `.esi` names no reference allele, so its indels are dropped unless the build is told
their references, with `--indel-references` (ADR 0129).
"""

from __future__ import annotations

import csv
import logging
import math
import re
from collections import Counter
from collections.abc import Callable, Container, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property
from pathlib import Path
from types import MappingProxyType
from typing import Any, NamedTuple

import numpy as np

from opengwasdb.admission import (
    AdmissionRecord,
    AnalysisRules,
    Gate,
    SourceRows,
    admission_record_for,
)
from opengwasdb.admission.declared import declared_rules
from opengwasdb.build.cpra_build import CpraBuild, CpraDeclarations, named_build
from opengwasdb.build.eaf_orientation import (
    EafOrientationReport,
    EafReference,
    apply_orientation_evidence,
)
from opengwasdb.build.effect_consistency import (
    ConsistencySkip,
    apply_consistency_evidence,
    skipped_effect_consistency,
)
from opengwasdb.build.liftover import (
    LiftBatch,
    LiftedRow,
    lift_hg19_to_hg38_spans,
    require_lifted_alleles_match_reference,
)
from opengwasdb.encoding.sd_units import PhenotypeSd
from opengwasdb.layouts.build_manifest import check_ragged_sd_scale, original_sd_divisor
from opengwasdb.layouts.ragged import RAGGED_REFERENCE_ASSEMBLY, RaggedBuildResult
from opengwasdb.layouts.ragged.analyses import molecular_analysis
from opengwasdb.layouts.ragged.besd_eaf import per_probe_report, verify_esi_orientation
from opengwasdb.layouts.ragged.besd_reader import (
    ProbeRecord,
    SnpRecord,
    read_epi,
    read_esi,
)
from opengwasdb.layouts.ragged.by_variant import build_variant_index
from opengwasdb.layouts.ragged.own_plan import decide_own_plan
from opengwasdb.layouts.ragged.provenance import ragged_provenance
from opengwasdb.layouts.ragged.sample_size_table import SampleSizeTable, SampleSizeTableError
from opengwasdb.layouts.ragged.top_hits import build_ragged_top_hit_indexes
from opengwasdb.layouts.ragged.trait_positions import (
    LiftedTraitPositions,
    lift_trait_positions,
    write_unlifted,
)
from opengwasdb.layouts.ragged.zarr_csr import RaggedCSRWriter
from opengwasdb.layouts.release_manifest import observed_only_release_manifest
from opengwasdb.model.analyses import Analysis, PassthroughMetadata, write_analysis_records
from opengwasdb.model.enums import EafScope, EafSource, SampleSizeScope, coverage_for_layout
from opengwasdb.model.maf_policy import MafState
from opengwasdb.model.manifest_columns import manifest_column
from opengwasdb.readers.besd import (
    BESD_CAPABILITY,
    BesdProbeReader,
    BesdSource,
    load_besd_source,
)
from opengwasdb.readers.indel_references import (
    IndelReferenceError,
    IndelReferences,
    effect_is_reference,
)
from opengwasdb.readers.interface import SourceReader, StreamTally
from opengwasdb.readers.orientation import a1_frequencies, flipped_for_alt, swap
from opengwasdb.readers.registry import SourceSpec, open_source
from opengwasdb.readers.rows import ReaderBatch
from opengwasdb.store.observed_maf_floor import with_sequence_floors
from opengwasdb.store.open import OpenGWASDBStore, StagedRelease
from opengwasdb.store_reader.assembly import normalise_build
from opengwasdb.store_reader.encoding.plan import StoreEncoding
from opengwasdb.store_reader.enums import AssociationCoverage, PrimaryStorageLayout
from opengwasdb.store_reader.guard import ReleaseIdentity
from opengwasdb.store_reader.identity import (
    MalformedIdentity,
    VariantNormalisationError,
    normalise_chromosome,
)
from opengwasdb.top_hits import add_hit_counts
from opengwasdb.variants import (
    CanonicalVariant,
    Orientation,
    assembly_gaps,
    chromosome_sort_key,
    orient_to_canonical,
    write_variant_axis,
)
from opengwasdb.variants.axis import ALID_AXIS, CPRA_AXIS, alid_sort_key
from opengwasdb.variants.cpra import CpraDrop, CpraGenome, SourceSite, settle_sites
from opengwasdb.variants.dbsnp_build import BuildDbsnp
from opengwasdb.variants.normalise import (
    UndeclaredReference,
    allele_fault,
    chromosome_fault,
    key_columns,
    undeclared_reference,
)
from opengwasdb.variants.routing import collapse_duplicates
from opengwasdb.variants.routing.cpra import HeldSettlement, SettledRows
from opengwasdb.variants.routing.keys import SourceKey, split_raw_site_key
from opengwasdb.variants.routing.lift import (
    LiftCollisions,
    LiftDrops,
    LiftedAwayReason,
    LiftSplit,
    away_counts,
    collided_sites,
    drop_lift_collisions,
    split_lifted,
)
from opengwasdb.variants.routing.lift_rsid import LiftRsidCheck, lift_rsid_check
from opengwasdb.variants.routing.route import source_locus, target_cpra
from opengwasdb.variants.span_lift import SpanDrop

log = logging.getLogger(__name__)

# Build names whose coordinates already are (or claim) hg38 — no liftover.
_BUILDS_ALREADY_HG38 = ("hg38", "grch38", "b38", "38")
#: The fraction of a lift's rows that may fail before the build stops: the
#: default `build_liftover_lookup` applies, now applied to the richer per-row
#: lift this builder needs for its strand.
_LIFTOVER_FAILURE_THRESHOLD = 0.01


def build_ragged_from_besd(
    besd_prefix: str | Path,
    output_path: str | Path,
    *,
    store_id: str,
    release_id: str,
    association_coverage: AssociationCoverage | str,
    analyses_path: str | Path | None = None,
    tissue: str | None = None,
    source_build: str = "hg38",
    overwrite: bool = False,
    chain_file: str | Path | None = None,
    variant_reference: str | Path | None = None,
    sample_size_table: str | Path | None = None,
    store_esi_eaf: bool = False,
    eaf_reference: str | Path | None = None,
    eaf_reference_ancestry: str | None = None,
    allow_unverified_eaf: bool = False,
    admission_record: str | Path | None = None,
    byte_genome: str | Path | None = None,
    dbsnp: str | Path | None = None,
    indel_references: str | Path | None = None,
    n_workers: int = 1,
    id_separator: str = "::",
) -> RaggedBuildResult:
    """Build a Ragged Observed-Only Store from BESD files.

    besd_prefix: path without extension (.esi, .epi, .besd are appended).
    source_build: input assembly, "hg38" or "hg19" (hg19 is lifted inline).
    chain_file: the hg19→hg38 chain to lift by; the downloaded UCSC chain for
        the build pair when omitted. The resolver requires one explicitly, so a
        pilot can name the same chain its Resolution Records were made with.
    variant_reference: a Variant Reference on the target assembly -- a plain
        ALID list, a ``*.variant-ref.tsv.gz`` artifact, or a Store Variant
        Table -- that every lifted variant's alleles are checked against. A
        disagreement fails the build naming the variant (issue #284); with none
        supplied the lift is recorded as unchecked, and the build warns.
    When analyses_path is supplied, Analytical and Attribution Metadata are overlaid
    onto the EPI-derived analyses while keeping BESD coordinates authoritative (issue #173).
    BESD files do not record ``association_coverage`` (#298, ADR 0064).
    sample_size_table: per-pair N (`probe_id`, `snp_id`, `n`, in `.epi` probe order).
        Omitted pairs are missing. None omits the `n` plane (ADR 0067).
    store_esi_eaf: store the `.esi` frequency per association (ADR 0067). The
        EAF reference and verification options require this flag.
    admission_record: Association Admission's record (#357). For a 0.4.0 build,
    supply byte_genome and the dbSNP table derived against it together (ADR 0110).
    indel_references: the `.esi`'s indels' references, for a 0.4.0 build (ADR 0129).
    n_workers: the forked workers the axis, the associations' planes, their indexes and the
        floors are written across; the Store is the same whatever the count.
    id_separator: joins a probe and ``tissue`` in an Analysis id, ``<probe>::<tissue>``.
    """
    with named_build(byte_genome, dbsnp, variant_reference) as (cpra, dbsnp_input):
        request = BesdBuildRequest(
            cpra=cpra, dbsnp=dbsnp_input, store_id=store_id, release_id=release_id,
            coverage=coverage_for_layout(association_coverage, PrimaryStorageLayout.RAGGED),
            analyses_path=analyses_path, tissue=tissue, source_build=source_build,
            chain_file=chain_file, variant_reference=variant_reference,
            sample_size_table=sample_size_table, store_esi_eaf=store_esi_eaf,
            eaf_reference=eaf_reference, eaf_reference_ancestry=eaf_reference_ancestry,
            allow_unverified_eaf=allow_unverified_eaf,
            admission_record=admission_record_for(output_path, admission_record),
            indel_references=indel_references, n_workers=n_workers, id_separator=id_separator)
        with OpenGWASDBStore.staging(Path(output_path), overwrite=overwrite) as staged:
            axis, csr = _build_besd_release(staged, Path(besd_prefix), request)
            return summarise(Path(output_path), csr, request.coverage)


@dataclass(frozen=True)
class BesdBuildRequest:
    """The scalar configuration one BESD build's phases run under."""

    store_id: str
    release_id: str
    coverage: AssociationCoverage
    analyses_path: str | Path | None
    tissue: str | None
    source_build: str
    chain_file: str | Path | None
    variant_reference: str | Path | None
    admission_record: Path
    sample_size_table: str | Path | None = None
    store_esi_eaf: bool = False
    eaf_reference: str | Path | None = None
    eaf_reference_ancestry: str | None = None
    allow_unverified_eaf: bool = False
    #: A 0.4.0 build's verified Byte Genome (#517); None for a 0.3.0 build.
    cpra: CpraBuild | None = None
    dbsnp: BuildDbsnp | None = None
    indel_references: str | Path | None = None
    #: The workers each parallel phase asks for, capped by memory (`pool_workers`).
    n_workers: int = 1
    #: What joins a probe and its tissue in an Analysis id.
    id_separator: str = "::"

    def __post_init__(self) -> None:
        """An orientation option without the frequency it orients is refused, and an indel
        reference table without the genome its references are checked against (ADR 0129).

        Ignoring it would let a build that named a reference look checked while
        storing no frequency at all (ADR 0067).
        """
        if re.fullmatch(r"[A-Za-z0-9._:-]+", self.id_separator) is None:
            raise ValueError(
                f"id_separator {self.id_separator!r}: an Analysis id is joined by letters, "
                "digits, '.', '_', ':' or '-'"
            )
        named = [
            name
            for name, value in (
                ("eaf_reference", self.eaf_reference),
                ("eaf_reference_ancestry", self.eaf_reference_ancestry),
                ("allow_unverified_eaf", self.allow_unverified_eaf),
            )
            if value
        ]
        if named and not self.store_esi_eaf:
            raise ValueError(
                f"{', '.join(named)} apply only with store_esi_eaf: without it the build "
                "stores no .esi frequency, so there is nothing to check (ADR 0067)"
            )
        if self.indel_references is not None and self.cpra is None:
            raise ValueError(
                "indel_references needs byte_genome: a named reference allele is checked "
                "against GRCh38 before its indel is stored (ADR 0129)"
            )


def _write_axis(
    store_path: Path, axis: _EsiAxis, dbsnp: BuildDbsnp | None, n_workers: int,
) -> dict[str, Any] | None:
    """Keep the source placements and return the naming provenance of a CPRA axis."""
    return write_variant_axis(
        store_path,
        axis.variants,
        axis.rsid_by_alid,
        [axis.source_alid_by_alid.get(v.alid) for v in axis.variants],
        series=CPRA_AXIS if dbsnp is not None else ALID_AXIS,
        dbsnp=dbsnp,
        n_workers=n_workers,
    )


def _build_besd_release(
    staged: StagedRelease, prefix: Path, request: BesdBuildRequest
) -> tuple[_EsiAxis, RaggedCSRWriter]:
    """Phases 1-5 of a BESD build, inside one Staged Release's lifetime."""
    # Phases 1-2 — source reading and the canonical variant axis.
    axis, sources = axis_and_sources(prefix, request)
    # Checked before anything is written: a build that is going to fail on a
    # flipped `.esi` fails before it spends the ingest (issue #115).
    eaf_report = verify_eaf(axis, request)
    dbsnp_provenance = _write_axis(staged.path, axis, request.dbsnp, request.n_workers)
    # Phase 3 — Analysis metadata from the EPI records (optional manifest overlay).
    positions, trait_lift = _trait_positions(axis, request)
    analyses, se_divisors = analysis_records(
        named_probes(axis.probes, request.tissue, request.id_separator),
        request.analyses_path, positions,
    )
    # Phase 4 — CSR ingestion and the encoding plan it decides.
    sample_sizes = None if request.sample_size_table is None else SampleSizeTable(
        Path(request.sample_size_table), [p.probe_id for p in axis.probes]
    )
    record = AdmissionRecord.open(
        request.admission_record,
        [analysis.analysis_id for analysis in analyses],
        command="build-ragged-besd",
    )
    write_unlifted(trait_lift, record.directory)
    record.write_lift_collisions(axis.lift_drops.sources, cpra_keys=request.cpra is not None)
    stores_frequencies = axis.eaf_by_esi is not None
    rules = sequence_rules(request, analyses, stores_frequencies=stores_frequencies)
    csr, scopes = ingest_besd(
        sources, axis, record.analyses, sample_sizes, record, rules, se_divisors
    )
    counts = record.finish().counts
    encoding = write_associations(
        csr, staged.path, n_plane=sample_sizes is not None, n_workers=request.n_workers
    )
    orientation = probe_orientation(eaf_report, record.analyses, scopes)
    analyses = stamp_probe_scopes(
        analyses, scopes, stores_frequencies=stores_frequencies, orientation=orientation
    )
    # Phase 5 — indexes and manifest output.
    write_besd_outputs(staged, csr.counted(analyses), encoding, request)
    write_manifest(
        staged, request.store_id, request.release_id,
        n_variants=len(axis.variants), n_analyses=len(axis.probes),
        n_associations=csr.n_associations,
        source={"source_besd_prefix": str(prefix)},
        source_build=request.source_build,
        association_coverage=request.coverage,
        encoding=encoding,
        lift=axis.lift,
        collisions=axis.collisions,
        annotations=annotation_provenance(
            orientation, request, sample_sizes, axis.indel_references
        ),
        cpra=None if request.cpra is None else request.cpra.declared(counts),
        dbsnp=dbsnp_provenance,
    )
    return axis, csr


def axis_and_sources(
    prefix: Path, request: BesdBuildRequest
) -> tuple[_EsiAxis, _ProbeSources]:
    """The axis, and how each probe is read onto it. Every probe's reader shares the one
    `BesdSource`, and so does the axis's frequency check."""
    indels = None if request.indel_references is None else IndelReferences(
        Path(request.indel_references)
    )
    axis = _esi_axis(
        prefix,
        request.source_build,
        chain_file=request.chain_file,
        variant_reference=request.variant_reference,
        keep_snp_ids=request.sample_size_table is not None,
        frequencies=load_besd_source(prefix, indel_references=indels)
        if request.store_esi_eaf else None,
        settlement=_settlement(request),
        indel_references=indels,
    )
    return axis, _ProbeSources(prefix, request.source_build, indels)


def _settlement(request: BesdBuildRequest) -> HeldSettlement | None:
    """A 0.4.0 build's settlement, with its dbSNP table's check of lifted rows' rsids
    (#543); a 0.3.0 build has none."""
    if request.cpra is None:
        return None
    return HeldSettlement(request.cpra.genome, lift_rsid_check(request.dbsnp))


def summarise(
    out: Path,
    csr: RaggedCSRWriter,
    association_coverage: AssociationCoverage,
) -> RaggedBuildResult:
    """The build's totals, printed once and returned to the caller."""
    result = RaggedBuildResult(
        out, csr.n_variants, csr.n_analyses, csr.n_associations, association_coverage
    )
    print(
        f"Build complete: {result.n_variants:,} variants, "
        f"{result.n_analyses:,} analyses, "
        f"{result.n_associations:,} associations"
    )
    return result


@dataclass(frozen=True)
class _VariantCollisions:
    """ESI entries dropped because another entry claims their canonical variant.

    Two entries that lift onto one hg38 variant are ambiguous, and every entry
    in the group is dropped rather than one of them kept, so the count is of
    *entries*: a group of three drops three. `n_groups` is the number of
    canonical variants that were contested, so `n_entries - n_groups` is how
    many more entries the source has than variants the axis can carry -- the
    difference a build log's "canonical variants (from N ESI entries)" line
    shows.
    """

    n_entries: int
    n_groups: int
    example: str | None

    def __bool__(self) -> bool:
        return self.n_entries > 0

    def report(self) -> None:
        """Say on stdout what was dropped, and that it was dropped on purpose."""
        if not self:
            return
        print(
            f"Variant collisions: {self.n_entries} ESI entries in {self.n_groups} "
            f"group(s) claim a canonical variant another entry also claims "
            f"(e.g. {self.example}); every entry in each group is dropped as "
            f"ambiguous, with its associations"
        )

    def record(self, lift: dict[str, object] | None) -> dict[str, object] | None:
        """The `provenance.lift` block, with this build's collision counts in it.

        Beside `n_lifted`, because on a cross-assembly build the collision *is*
        a lift outcome. A same-assembly build has no lift block to describe, and
        inventing one would say a lift happened; `write_manifest` records the
        same two fields at the top level there instead.
        """
        if lift is None or not self:
            return lift
        lift["n_collisions"] = self.n_entries
        lift["n_collision_groups"] = self.n_groups
        return lift


@dataclass(frozen=True)
class _CanonicalAxis:
    """Phase 2 of a BESD build: the ESI rows that make the variant axis.

    ``esi_to_variant`` maps each surviving ESI row to ``(variant_index,
    flipped)``; a row absent from it reaches no Analysis, because BESD
    association rows enter the store only through this map.
    """

    variants: list[CanonicalVariant]
    rsid_by_alid: dict[str, str]
    esi_to_variant: dict[int, tuple[int, bool]]
    collisions: _VariantCollisions
    source_alid_by_alid: dict[str, str | None] = field(default_factory=dict)
    #: On a 0.4.0 build, each ESI row whose site forms no CPRA, with its reason (#517).
    unformed: dict[int, str] = field(default_factory=dict)


@dataclass(frozen=True)
class _EsiAxis:
    """Phases 1-2 of a BESD build: the source rows and the canonical axis.

    The lift runs before the axis exists, so a row that fails it never reaches
    the axis and no association can sit at a wrong coordinate.

    ``variant_by_esi`` and ``flipped_by_esi`` are ``esi_to_variant`` as arrays
    over every ESI row: its variant index, ``-1`` off the axis, and whether
    its `a1` is the axis variant's A2. ``eaf_by_esi`` is each ESI row's
    stored-allele frequency (`None` when the `.esi` reports none on the axis),
    only for a build that stores the frequency, and ``snp_ids`` each row's SNP
    ID, kept only for a build that joins a sample-size table on it (ADR 0067).
    ``malformed`` names each ESI row whose identity no ALID can spell, and why
    (#365): it is neither lifted nor placed; the probes' reader names their
    rows at it. ``away`` holds each ESI row the lift placed where no Store row can
    be, and each 0.4.0 site that formed no CPRA, with their Admission reasons
    (`split_lifted`, `_cpra_candidates`). These rows are off the axis and counted
    apart from the rows no lift reached. ``lift_collided`` holds each ESI row a lift
    collision dropped (#325, `drop_lift_collisions`): off the axis, counted as
    `lift_collision`, and named in the Admission record's ledger (``lift_drops``).
    """

    probes: list[ProbeRecord]
    variants: list[CanonicalVariant]
    rsid_by_alid: dict[str, str]
    esi_to_variant: dict[int, tuple[int, bool]]
    collisions: _VariantCollisions
    lift: dict[str, object] | None
    source_alid_by_alid: dict[str, str | None] = field(default_factory=dict)
    variant_by_esi: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    flipped_by_esi: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=bool))
    eaf_by_esi: np.ndarray | None = None
    snp_ids: list[str] | None = None
    malformed: dict[int, str] = field(default_factory=dict)
    away: dict[int, str] = field(default_factory=dict)
    lift_collided: frozenset[int] = frozenset()
    lift_drops: LiftDrops = field(default_factory=LiftDrops)
    #: The `provenance.indel_references` block of a build given a table (ADR 0129).
    indel_references: dict[str, Any] | None = None

    def place(self, esi_rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Each ESI row's ``(variant index, flipped)`` on the axis; ``-1`` off it."""
        return self.variant_by_esi[esi_rows], self.flipped_by_esi[esi_rows]


def _esi_axis(
    prefix: Path,
    source_build: str,
    *,
    chain_file: str | Path | None,
    variant_reference: str | Path | None,
    keep_snp_ids: bool = False,
    frequencies: BesdSource | None = None,
    settlement: HeldSettlement | None = None,
    indel_references: IndelReferences | None = None,
) -> _EsiAxis:
    """Read one file set's `.esi`/`.epi` and canonicalise the ESI rows.

    ``frequencies``, given, is the file set's `BesdSource`, whose `.esi`
    frequencies the axis holds on its own A1 for a build that stores them; a 0.4.0
    build's (``settlement``) axis is of CPRAs, its frequencies its ALT's.
    ``indel_references`` names the reference of the indels that reach the axis (ADR 0129).
    """
    snps, probes = _read_sources(prefix)
    malformed, declared = _malformed_esi_rows(snps, indel_references)
    usable = [snp for snp in snps if snp.row_idx not in malformed] if malformed else snps
    lift = _lifted_coordinates(
        usable, source_build, chain_file=chain_file, variant_reference=variant_reference,
        genome=None if settlement is None else settlement.genome, declared=declared,
    )
    lifted, away_rows, lift_provenance = lift.orientations, lift.away_rows, lift.provenance
    usable = _on_sequence(usable, source_build)
    canonical = _canonical_variants(usable, lifted, lift, settlement, declared)
    canonical.collisions.report()
    print(f"Canonical variants: {len(canonical.variants)} (from {len(snps)} ESI entries)")
    lift_provenance = canonical.collisions.record(lift_provenance)
    snp_ids = _unique_snp_ids(snps, canonical.esi_to_variant) if keep_snp_ids else None
    variant_by_esi, flipped_by_esi = _placements(canonical.esi_to_variant, len(snps))
    return _EsiAxis(
        probes,
        canonical.variants,
        canonical.rsid_by_alid,
        canonical.esi_to_variant,
        canonical.collisions,
        lift_provenance,
        canonical.source_alid_by_alid,
        variant_by_esi=variant_by_esi,
        flipped_by_esi=flipped_by_esi,
        eaf_by_esi=None if frequencies is None else _axis_frequencies(
            frequencies, variant_by_esi, flipped_by_esi
        ),
        snp_ids=snp_ids,
        malformed=malformed,
        away={**away_rows, **canonical.unformed},
        lift_collided=lift.collided_rows,
        lift_drops=lift.drops,
        indel_references=_declared_indels(indel_references, declared, malformed),
    )


def _placements(
    esi_to_variant: Mapping[int, tuple[int, bool]], n_rows: int
) -> tuple[np.ndarray, np.ndarray]:
    """``esi_to_variant`` as arrays over every ESI row (`_EsiAxis`)."""
    variant_by_esi = np.full(n_rows, -1, dtype=np.int64)
    flipped_by_esi = np.zeros(n_rows, dtype=bool)
    if esi_to_variant:
        rows = np.fromiter(esi_to_variant, dtype=np.int64)
        placed = np.array(list(esi_to_variant.values()), dtype=np.int64)
        variant_by_esi[rows] = placed[:, 0]
        flipped_by_esi[rows] = placed[:, 1].astype(bool)
    return variant_by_esi, flipped_by_esi


def _declared_indels(
    table: IndelReferences | None, declared: _Declared, malformed: Mapping[int, str]
) -> dict[str, Any] | None:
    """The table's provenance, said on stdout too. A table naming none of the `.esi`'s
    indels is another file set's, or another assembly's, and is refused: the release
    would otherwise look like one whose indels were asked about."""
    if table is None:
        return None
    undeclared = sum(reason == UndeclaredReference.reason for reason in malformed.values())
    print(f"Indel references: {len(declared):,} ESI indels declared, {undeclared:,} left out")
    if not declared:
        raise IndelReferenceError(
            f"{table.path} names none of the .esi's {undeclared:,} indels; its positions and "
            "alleles must be the file set's own, in its own assembly (ADR 0129)"
        )
    return table.provenance(len(declared), undeclared)


def _on_sequence(snps: list[SnpRecord], source_build: str) -> list[SnpRecord]:
    """The ESI rows of a GRCh38 file set that GRCh38 has sequence at (#410): a row in
    an assembly gap or past its contig's end is on no axis, and each probe's row there
    is dropped as `in_assembly_gap` or `past_contig_end`. A lifted file set's rows are
    kept: their positions are not yet GRCh38's."""
    sequence = assembly_gaps.sequence_of(source_build)
    if sequence is None or not snps:
        return snps
    outside = sequence.outside_at((normalise_chromosome(s.chromosome) for s in snps),
                                  (s.bp for s in snps))
    return [snp for snp, out in zip(snps, outside.tolist(), strict=True) if not out]


def _axis_frequencies(
    source: BesdSource, variant_by_esi: np.ndarray, flipped_by_esi: np.ndarray
) -> np.ndarray | None:
    """Each ESI row's `.esi` frequency of the axis variant's A1, as the Store holds it.

    float32, NaN off the axis or where the `.esi` reports no usable frequency
    (`parse_af`); `None` when no row on the axis has one, so a `.esi` without
    one builds the release it built before frequencies were stored.
    """
    if source.n_rows != len(variant_by_esi):
        raise ValueError(
            f"{source.prefix}.esi changed while it was read: {source.n_rows} rows, "
            f"then {len(variant_by_esi)}"
        )
    on_axis = variant_by_esi >= 0
    stored = np.where(
        on_axis, a1_frequencies(flipped_by_esi, source.af), np.nan
    ).astype(np.float32)
    return stored if bool(np.isfinite(stored).any()) else None


#: Each ESI indel whose reference a build was told, by its row: whether that is its `a1`,
#: the effect allele (ADR 0129).
_Declared = Mapping[int, bool]


def _malformed_esi_rows(
    snps: list[SnpRecord], indel_references: IndelReferences | None = None
) -> tuple[dict[int, str], _Declared]:
    """Each ESI row whose identity is malformed, and its reason (#365); and each indel
    ``indel_references`` names the reference of, which is not (`_Declared`).

    The rule is every Source Reader's (`identity_fault`): the chromosome
    (`chromosome_fault`), each spelling judged once, then the allele pair.
    """
    chromosomes: dict[str, MalformedIdentity | None] = {}
    malformed: dict[int, str] = {}
    declared: dict[int, bool] = {}
    for snp in snps:
        if snp.chromosome not in chromosomes:
            chromosomes[snp.chromosome] = chromosome_fault(snp.chromosome)
        fault = chromosomes[snp.chromosome] or _allele_pair_fault(snp)
        if fault is None:
            continue
        a1_is_reference = _told_reference(snp, fault, indel_references)
        if a1_is_reference is None:
            malformed[snp.row_idx] = fault.reason
        else:
            declared[snp.row_idx] = a1_is_reference
    if malformed:
        log.warning(".esi: %d rows have a malformed identity and are left out", len(malformed))
    return malformed, declared


def _told_reference(
    snp: SnpRecord, fault: MalformedIdentity, indel_references: IndelReferences | None
) -> bool | None:
    """Whether the build was told that a faulty row's `a1` is its indel's reference;
    ``None`` where the row's fault is another, or it was told nothing of it."""
    if not isinstance(fault, UndeclaredReference):
        return None
    return effect_is_reference(
        indel_references, normalise_chromosome(snp.chromosome), snp.bp,
        snp.a1 or "", snp.a2 or "",
    )


def _allele_pair_fault(snp: SnpRecord) -> MalformedIdentity | None:
    """Why an ESI row's alleles name no ALID: outside the alphabet, or an indel,
    whose reference a `.esi`'s A1 and A2 do not declare (ADR 0079)."""
    return allele_fault(snp.a1, snp.a2) or undeclared_reference(
        snp.a1 or "", snp.a2 or "", other_is_reference=False
    )


def _unique_snp_ids(
    snps: list[SnpRecord], esi_to_variant: dict[int, tuple[int, bool]]
) -> list[str]:
    """Every ESI row's SNP ID, once no two rows on the axis share one.

    A sample-size table names a pair by `(probe_id, snp_id)`, so a SNP ID two
    stored ESI rows share is a key that cannot say which association it
    describes. That fails the build rather than giving both the same N.
    """
    snp_ids = [snp.snp_id for snp in snps]
    on_axis = [snp_ids[row] for row in esi_to_variant]
    if len(set(on_axis)) != len(on_axis):
        repeated, _count = Counter(on_axis).most_common(1)[0]
        raise SampleSizeTableError(
            f"the .esi lists SNP ID {repeated!r} on more than one row that reaches the "
            "variant axis; a sample-size table keyed by (probe_id, snp_id) cannot say "
            "which association it describes (ADR 0067)"
        )
    return snp_ids


def verify_eaf(
    axis: _EsiAxis, request: BesdBuildRequest, *, reference: EafReference | None = None
) -> EafOrientationReport | None:
    """The one orientation check of the `.esi` frequencies, or `None` when not asked.

    Asked for and absent is a failure, not an empty plane: a build that requested
    the frequency and quietly stored none would look like a source without one.
    ``reference`` is ``request.eaf_reference`` where the caller has read it already.
    """
    if not request.store_esi_eaf:
        return None
    if axis.eaf_by_esi is None:
        raise ValueError(
            "store_esi_eaf was requested but the .esi reports no usable frequency on any "
            "row that reaches the variant axis (ADR 0067)"
        )
    return verify_esi_orientation(
        axis.variants,
        axis.esi_to_variant,
        axis.eaf_by_esi,
        eaf_reference=reference or request.eaf_reference,
        eaf_reference_ancestry=request.eaf_reference_ancestry,
        allow_unverified=request.allow_unverified_eaf,
        keys_are_cpras=request.cpra is not None,
    )


def write_besd_outputs(
    staged: StagedRelease, analyses: list[Analysis], encoding: StoreEncoding,
    request: BesdBuildRequest,
) -> None:
    """The top-hit indexes and `analyses.tsv` a BESD build finishes with: the release
    `request` names, before its manifest is written (ogquery#13)."""
    print("Building top-hit indexes ...")
    identity = ReleaseIdentity(request.store_id, request.release_id)
    build_ragged_top_hit_indexes(
        staged.path, encoding=encoding, identity=identity, n_workers=request.n_workers
    )
    if request.cpra is not None:  # a 0.4.0 build records each Observed MAF Floor (#568)
        analyses = with_sequence_floors(
            staged.path, analyses, encoding, identity, request.n_workers
        )
    print("Writing analyses.tsv ...")
    write_analysis_records(staged.path / "analyses.tsv", add_hit_counts(staged.path, analyses))


def _read_sources(prefix: Path) -> tuple[list[SnpRecord], list[ProbeRecord]]:
    """Read the ESI (SNP) and EPI (probe) records of one BESD source set."""
    print(f"Reading ESI: {prefix}.esi")
    snps = read_esi(f"{prefix}.esi")
    print(f"Reading EPI: {prefix}.epi")
    probes = read_epi(f"{prefix}.epi")
    print(f"Loaded {len(snps)} SNPs and {len(probes)} probes")
    return snps, probes


class _Lift(NamedTuple):
    """`_lifted_coordinates`' result: each lifted ESI row's orientation (``None``
    for a build that lifts nothing), the rows placed where no Store row can be, each
    with its Admission reason, the lift's provenance, and its collisions (#325): the
    ESI rows dropped because another source locus reached their ALID, and the drops
    the Admission record names."""

    orientations: dict[int, Orientation] | None
    away_rows: Mapping[int, str]
    provenance: dict[str, object] | None
    collided_rows: frozenset[int] = frozenset()
    drops: LiftDrops = LiftDrops()
    collisions: LiftCollisions = {}
    #: `_EsiLiftCollisions.indel_cpras`: an indel at one of these is contested (ADR 0129).
    indel_cpras: frozenset[str] = frozenset()


#: A build that lifts nothing.
_NO_LIFT = _Lift(None, {}, None)


def _lifted_coordinates(
    snps: list[SnpRecord],
    source_build: str,
    *,
    chain_file: str | Path | None = None,
    variant_reference: str | Path | None = None,
    genome: CpraGenome | None = None,
    declared: _Declared = MappingProxyType({}),
) -> _Lift:
    """Lift every ESI row and return its orientation, the rows it placed where no Store
    row can be, and the lift's record (`_Lift`).

    The orientations are for the rows the lift landed where GRCh38 has sequence, and
    ``None`` when no lift is needed. A row the lift placed on an alt, random or unplaced contig
    (#376), or in an assembly gap or past its contig's end (#410), is in neither the
    orientations nor the axis. The orientation is
    the resolver's for the same row: the alleles are projected onto the
    chain block's strand, so a reverse-strand SNP's ALID is the complemented
    variant rather than an hg38 position carrying hg19-strand alleles
    (issue #284), and the flip a probe's z-score is signed by is measured
    against the same pair.

    A row the lift failed is omitted and therefore excluded from the store --
    never stored at a wrong coordinate (its absence is loud: the
    canonical-variant count and the per-probe association counts both fall,
    and the printed liftover report says how many failed).

    ``variant_reference`` makes the lift checkable: every lifted variant the
    reference holds at its hg38 position must carry the same alleles, and a
    disagreement raises `LiftedAlleleMismatchError` naming the variant. With
    no reference the build says so loudly -- and records `reference: null` in
    provenance -- rather than letting an unchecked lift look like a checked one.
    A ``declared`` indel is lifted by its reference's span (`_dropped_indels`).
    """
    if source_build.lower().strip() in _BUILDS_ALREADY_HG38:
        return _NO_LIFT
    # Refused before any lift runs: this builder knows one cross-build direction
    # (hg19→hg38), and an unrecognised build must not be silently lifted as hg19.
    normalise_build(source_build)
    print(f"Lifting over {source_build} → hg38 ...")
    rows = _lift_rows(snps, declared)
    batch = lift_hg19_to_hg38_spans(
        [(chrom, bp, first, second) for _row_idx, chrom, bp, first, second in rows],
        chain_file=chain_file,
        failure_threshold=_LIFTOVER_FAILURE_THRESHOLD,
        sequence=genome,
    )
    split = _split_batch(batch)
    away_rows = _away_esi_rows(rows, split.away)
    collided = _EsiLiftCollisions.dropped_from(
        split.primary, rows, snps, genome=genome, declared=declared
    )
    lifted = _orient_lifted_rows(rows, collided.primary, declared)
    _report_lift(source_build, len(snps), len(rows) - len(lifted), away_rows, collided.rows)
    provenance = _lift_provenance(
        source_build, chain_file, variant_reference, split.primary, away=split.away,
        cpras=genome is not None,
    )
    away = {**_dropped_indels(rows, batch.dropped, declared), **away_rows}
    return _Lift(lifted, away, provenance, *collided[1:])


def _split_batch(batch: LiftBatch) -> LiftSplit:
    """`split_lifted`, with each indel whose projection dropped it for landing off the
    primary assembly among the rows lifted away, as `place_sites` counts it."""
    split = split_lifted(batch.rows)
    split.away.update(
        (site, LiftedAwayReason.OFF_PRIMARY) for site, reason in batch.dropped.items()
        if reason is SpanDrop.LIFT_OFF_PRIMARY
    )
    return split


def _lift_rows(
    snps: list[SnpRecord], declared: _Declared
) -> list[tuple[int, str, int, str, str]]:
    """Each ESI row that has alleles, with the key it is lifted under (`_lift_key`)."""
    return [
        (s.row_idx, *_lift_key(s, declared))
        for s in snps
        if s.a1 is not None and s.a2 is not None
    ]


def _dropped_indels(
    rows: list[tuple[int, str, int, str, str]],
    dropped: Mapping[SourceKey, SpanDrop],
    declared: _Declared,
) -> dict[int, str]:
    """Each ``declared`` indel's row whose reference span the lift could not project, with
    the reason (ADR 0108 §3): `lift_reference_mismatch` where GRCh38 does not carry the
    reference the build was told. A lost SNV's rows stay counted as `off_axis`."""
    if not declared:
        return {}
    return {
        row_idx: str(dropped[chrom, bp, ref, alt])
        for row_idx, chrom, bp, ref, alt in rows
        if row_idx in declared and (chrom, bp, ref, alt) in dropped
    }


def _report_lift(
    source_build: str, n_snps: int, n_unplaced: int, away: Mapping[int, object],
    collided: frozenset[int],
) -> None:
    """Say on stdout how many ESI rows the lift failed, placed away, or dropped as lift
    collisions: ``n_unplaced`` is all three."""
    print(
        f"Liftover {source_build}→hg38: {n_unplaced - len(away) - len(collided)}/{n_snps} "
        f"variants failed, {len(away)} left out on an alt, random or unplaced contig, or "
        f"where GRCh38 has no sequence, {len(collided)} dropped as lift collisions"
    )


class _EsiLiftCollisions(NamedTuple):
    """#325's rule held to a lifted `.esi`: the lift's rows without every row of an ALID
    two source loci reach, the ESI rows dropped, and the drops the record names."""

    primary: dict[tuple[str, int, str, str], LiftedRow]
    rows: frozenset[int]
    drops: LiftDrops
    collisions: LiftCollisions
    #: The indel CPRAs the ledger names as collided, which another spelling may reach.
    indel_cpras: frozenset[str]

    @classmethod
    def dropped_from(
        cls,
        primary: Mapping[tuple[str, int, str, str], LiftedRow],
        rows: list[tuple[int, str, int, str, str]],
        snps: list[SnpRecord],
        *,
        genome: CpraGenome | None = None,
        declared: _Declared = MappingProxyType({}),
    ) -> _EsiLiftCollisions:
        """Apply `drop_lift_collisions` to the lifted sites: one locus's two allele orders
        are not a collision. Each dropped source is named by its first ESI row's rsid."""
        placed = {key: row.alid for key, row in primary.items()}
        collisions = drop_lift_collisions(placed, set())
        collided = collided_sites(collisions)
        targets = collisions
        if genome is not None and collisions:
            targets = _esi_collision_cpras(collisions, primary, genome)
        dropped = frozenset(row for row, *site in rows if tuple(site) in collided)
        spelt = _spellings(snps, declared, dropped)
        return cls(
            {key: row for key, row in primary.items() if key in placed},
            dropped,
            LiftDrops.of(_as_spelt(targets, spelt), _esi_rsids(snps, set(spelt.values()))),
            collisions,
            _indel_cpras(targets, declared),
        )


def _spellings(
    snps: list[SnpRecord], declared: _Declared, dropped: frozenset[int]
) -> dict[SourceKey, SourceKey]:
    """Each ``dropped`` ``declared`` indel's lift key (`_lift_key`), and the same site as
    its first ESI row spells it. Nothing is read where no such row was dropped."""
    indels = {row for row in dropped if row in declared}
    if not indels:
        return {}
    return {
        _lift_key(snp, declared): _lift_key(snp, {})
        for snp in reversed(snps) if snp.row_idx in indels
    }


def _as_spelt(
    targets: LiftCollisions, spelt: Mapping[SourceKey, SourceKey]
) -> LiftCollisions:
    """``targets`` with each site named as `_spellings` has it: the ledger names a
    source's own spelling."""
    if not spelt:
        return targets
    return {to: tuple(spelt.get(key, key) for key in keys) for to, keys in targets.items()}


def _indel_cpras(targets: Iterable[str], declared: _Declared) -> frozenset[str]:
    """The indels among ``targets``, CPRAs or ``.`` where none formed: none for a build
    told of no reference."""
    alleles = {target: target.split(":")[2:] for target in targets} if declared else {}
    return frozenset(
        target for target, pair in alleles.items()
        if len(pair) == 2 and len(pair[0]) != len(pair[1])
    )


def _esi_collision_cpras(
    collisions: LiftCollisions, primary: Mapping[SourceKey, LiftedRow], genome: CpraGenome,
) -> LiftCollisions:
    """The ledger names collided placements under their settled CPRA (§21.5)."""
    sites = {}
    for group in collisions.values():
        for key in group:
            row = primary[key]
            # A lifted indel's key is its reference, then its alternate (`_lift_key`).
            indel = len(row.effect_allele) != len(row.other_allele)
            sites[key] = SourceSite(
                row.chromosome, row.position, row.effect_allele, row.other_allele,
                declared="effect" if indel else None, lifted=True,
            )
    verdicts = settle_sites(sites.values(), genome=genome)
    formed = {key: cpra for key, site in sites.items() if (cpra := verdicts[site].cpra) is not None}
    targets: dict[str, list[SourceKey]] = {}
    for alid, group in collisions.items():
        targets.setdefault(target_cpra(alid, group, formed), []).extend(group)
    return {target: tuple(keys) for target, keys in targets.items()}


def _esi_rsids(
    snps: list[SnpRecord], indels: Container[SourceKey] = ()
) -> Callable[[SourceKey], str]:
    """Each source site's rsid, by its first ESI row's SNP ID; ``""`` where that is no
    rsid or no row has the site. One of ``indels`` is also looked up in the other allele
    order, which the lift holds as the same site (`_lift_key`)."""
    by_site: dict[SourceKey, str] = {}
    for snp in snps:
        if snp.a1 is not None and snp.a2 is not None and snp.snp_id.startswith("rs"):
            by_site.setdefault((snp.chromosome, snp.bp, snp.a1, snp.a2), snp.snp_id)

    def rsid_of(site: SourceKey) -> str:
        chrom, bp, a1, a2 = site
        other = by_site.get((chrom, bp, a2, a1), "") if site in indels else ""
        return by_site.get(site, other)

    return rsid_of


def _lift_key(snp: SnpRecord, declared: _Declared) -> SourceKey:
    """The key an ESI row is lifted under: its own ``(a1, a2)``, but a ``declared`` indel's
    reference and then its alternate, whose span the lift places (`lift_batch`)."""
    a1, a2 = snp.a1 or "", snp.a2 or ""
    first, second = (a1, a2) if declared.get(snp.row_idx, True) else (a2, a1)
    return snp.chromosome, snp.bp, first, second


def _away_esi_rows(
    rows: list[tuple[int, str, int, str, str]],
    away: Mapping[tuple[str, int, str, str], LiftedAwayReason],
) -> dict[int, LiftedAwayReason]:
    """The ESI rows whose source key the lift placed where no Store row can be, each
    with its Admission reason (#376, #410)."""
    found = {
        row_idx: away[(chrom, bp, a1, a2)]
        for row_idx, chrom, bp, a1, a2 in rows
        if (chrom, bp, a1, a2) in away
    }
    if found:
        log.warning(
            ".esi: %d row(s) lifted onto an alt, random or unplaced contig, or where GRCh38 "
            "has no sequence, and are left out",
            len(found),
        )
    return found


def _orient_lifted_rows(
    rows: list[tuple[int, str, int, str, str]],
    lifted_by_source: dict[tuple[str, int, str, str], LiftedRow],
    declared: _Declared = MappingProxyType({}),
) -> dict[int, Orientation]:
    """One canonical orientation per ESI row the lift produced.

    A row whose projected alleles will not canonicalise (identical or
    unsupported alleles) is left out, as it was before #284: it can carry no
    variant, so it can carry no association either.
    """
    lifted: dict[int, Orientation] = {}
    for row_idx, chrom, bp, a1, a2 in rows:
        row = lifted_by_source.get((chrom, bp, a1, a2))
        if row is None:
            continue
        try:
            lifted[row_idx] = (
                _indel_orientation(
                    row.chromosome, row.position, row.effect_allele, row.other_allele,
                    a1_is_reference=declared[row_idx],
                )
                if row_idx in declared else _orientation_of(row)
            )
        except VariantNormalisationError:
            continue
    return lifted


def _indel_orientation(
    chromosome: str, position: int, ref: str, alt: str, *, a1_is_reference: bool
) -> Orientation:
    """The orientation of an indel whose reference is ``ref``: spelt reference first (ADR
    0079), and flipped where the ESI row's `a1` is its alternate."""
    of_alt = orient_to_canonical(chromosome, position, alt, ref, other_is_reference=True)
    return Orientation(variant=of_alt.variant, flipped=not a1_is_reference)


def _orientation_of(row: LiftedRow) -> Orientation:
    """The canonical orientation of one lifted row, its alleles in source order.

    `LiftedRow` keeps the source's `(ref, alt)` order rather than the canonical
    one precisely so `orient_to_canonical` can report the flip: a probe's beta
    is for the source's a1, and after a reverse-strand complement that allele
    may no longer be the canonical A1.
    """
    return orient_to_canonical(
        row.chromosome, row.position, row.effect_allele, row.other_allele,
        other_is_reference=False,
    )


def _lift_provenance(
    source_build: str,
    chain_file: str | Path | None,
    variant_reference: str | Path | None,
    lifted_by_source: dict[tuple[str, int, str, str], LiftedRow],
    *,
    away: Mapping[tuple[str, int, str, str], LiftedAwayReason],
    cpras: bool = False,
) -> dict[str, object]:
    """What the lift was performed with, and what its allele check found (against a
    version-2 reference on a 0.4.0 build, ``cpras``).

    `reference: null` is the record of an unchecked lift; `n_reference_absent`
    counts the lifted variants the reference says nothing about, so a reference
    that overlaps the build by nothing is visible instead of reassuring.
    """
    provenance: dict[str, object] = {
        "source_build": normalise_build(source_build),
        "chain_file": str(chain_file) if chain_file is not None else None,
        "n_lifted": len(lifted_by_source) + len(away),
        **away_counts(away),
        "reference": str(variant_reference) if variant_reference is not None else None,
        "n_alleles_verified": None,
        "n_reference_other_variant": None,
        "n_reference_absent": None,
    }
    if variant_reference is None:
        log.warning(
            "Lift %s→hg38: no --variant-reference supplied, so the lifted alleles were "
            "not checked against a reference. Pass one -- a Variant Reference on hg38 -- "
            "to make the lift verifiable (issue #284).",
            source_build,
        )
        return provenance
    check = require_lifted_alleles_match_reference(
        lifted_by_source, variant_reference, cpras=cpras
    )
    provenance["n_alleles_verified"] = check.n_verified
    provenance["n_reference_other_variant"] = check.n_other_variant
    provenance["n_reference_absent"] = check.n_absent
    print(
        f"Lift alleles checked against {variant_reference}: {check.n_verified}/"
        f"{check.n_lifted} variants confirmed at their hg38 position; "
        f"{check.n_other_variant} positions carry a different reference variant and "
        f"{check.n_absent} are absent from the reference"
    )
    return provenance


def _esi_orientation(
    snp: SnpRecord, lifted: dict[int, Orientation] | None,
    declared: _Declared = MappingProxyType({}),
) -> Orientation | None:
    """The canonical orientation one ESI row is held at.

    A lifted row's orientation was computed from its *lifted* alleles, so its
    variant and its flip are the resolver's for the same row; an unlifted row's
    comes from its own coordinate. ``None`` when the row must not enter the
    axis: no alleles, or a lift that did not land.
    """
    if snp.a1 is None or snp.a2 is None:
        return None
    if lifted is not None:
        return lifted.get(snp.row_idx)
    try:
        if snp.row_idx in declared:
            _chrom, _bp, ref, alt = _lift_key(snp, declared)
            return _indel_orientation(
                snp.chromosome, snp.bp, ref, alt, a1_is_reference=declared[snp.row_idx]
            )
        return orient_to_canonical(
            snp.chromosome, snp.bp, snp.a1, snp.a2, other_is_reference=False
        )
    except VariantNormalisationError:
        return None


#: One ESI entry that survived orientation: its position sort key, its row, its
#: canonical variant, the flip its statistics need, and its rsid when it has one.
_Candidate = tuple[tuple[tuple[int, str], int], int, CanonicalVariant, bool, str | None]


def _axis_candidates(
    snps: list[SnpRecord], lifted: dict[int, Orientation] | None,
    declared: _Declared = MappingProxyType({}),
) -> list[_Candidate]:
    """The entries that can carry a variant, in position order.

    Rows without alleles, unlifted hg19 rows, and rows whose alleles fail
    canonical orientation (``VariantNormalisationError``) are left out: they can
    carry no variant, so they can carry no association either.
    """
    candidate: list[_Candidate] = []
    for snp in snps:
        ori = _esi_orientation(snp, lifted, declared)
        if ori is None:
            continue
        sort_key = (chromosome_sort_key(ori.variant.chromosome), ori.variant.position)
        rsid = snp.snp_id if snp.snp_id.startswith("rs") else None
        candidate.append((sort_key, snp.row_idx, ori.variant, ori.flipped, rsid))
    candidate.sort(key=lambda x: x[0])
    return candidate


def _contested_variants(
    candidate: list[_Candidate], lift: _Lift
) -> tuple[set[str], _VariantCollisions]:
    """The ALIDs more than one entry claims, or an indel's that a lift collision already
    did under another spelling (`_Lift.indel_cpras`), and the collision counts, which also count
    the entries a lift collision already dropped (#325): those never reach the
    candidates, being off the lift's placement, but are entries another entry's
    variant claimed all the same."""
    claims = Counter(entry[2].alid for entry in candidate)
    contested = {
        alid for alid, n_claims in claims.items() if n_claims > 1 or alid in lift.indel_cpras
    }
    examples = contested | set(lift.collisions)
    return contested, _VariantCollisions(
        n_entries=sum(claims[alid] for alid in contested)
        + len(lift.collided_rows),
        n_groups=len(contested - lift.indel_cpras) + len(lift.collisions),
        example=min(examples) if examples else None,
    )


def _canonical_variants(
    snps: list[SnpRecord],
    lifted: dict[int, Orientation] | None,
    lift: _Lift | None = None,
    settlement: HeldSettlement | None = None,
    declared: _Declared = MappingProxyType({}),
) -> _CanonicalAxis:
    """Canonicalise ESI rows onto a position-ordered variant axis, dropping collisions.

    Returns the axis plus the collisions it refused. Entries that cannot carry a
    variant are excluded (`_axis_candidates`), and so is every entry whose
    canonical variant another entry also claims.

    Two ESI entries that lift onto one hg38 variant are one coordinate with two
    sources, and nothing in the file set says which of them a probe's
    association belongs to; a shared ``variant_index`` would instead store both
    associations at one variant of one Analysis, which no Ragged reader can
    answer correctly. All entries in such a group go, exactly as a liftover
    failure does -- never a winner picked by position, by allele order or by
    which row came first. A source that lists one variant under two entries
    without a lift is refused the same way, because it is the store's invariant
    at stake rather than the chain's.
    """
    candidate = _axis_candidates(snps, lifted, declared)
    settled = _settled_candidates(
        candidate, snps, settlement, lifted=lifted is not None, declared=declared
    )
    candidate = candidate if settled is None else settled.candidates
    # Every entry that forms a CPRA claims it, a far rsid's too (#543), so a contested
    # group drops whole (spec §4.1). Each lifted entry's rsid was already looked up when
    # its CPRA was settled (`_cpra_candidates`, `_CpraCandidates.far`), contested ones
    # included; a contested entry's verdict is ignored, and only an uncontested entry is
    # dropped as `lift_rsid_disagrees` (`_uncontested_far`).
    contested, collisions = _contested_variants(candidate, lift or _NO_LIFT)
    far = _uncontested_far(settled, candidate, contested)
    survivors = _survivors(candidate, contested, far)
    return _CanonicalAxis(
        variants=[entry[2] for entry in survivors],
        rsid_by_alid={entry[2].alid: entry[4] for entry in survivors if entry[4]},
        esi_to_variant={entry[1]: (idx, entry[3]) for idx, entry in enumerate(survivors)},
        collisions=collisions,
        source_alid_by_alid=_origins(snps, survivors, lifted is not None, settled),
        unformed={**_unformed(settled), **dict.fromkeys(far, str(CpraDrop.LIFT_RSID_DISAGREES))},
    )


def _survivors(
    candidate: list[_Candidate], contested: set[str], far: frozenset[int],
) -> list[_Candidate]:
    """The ``candidate`` entries kept on the axis: none whose CPRA is ``contested`` and
    none whose ESI row is ``far`` (#543)."""
    return [
        entry for entry in candidate if entry[2].alid not in contested and entry[1] not in far
    ]


def _uncontested_far(
    settled: _CpraCandidates | None, candidate: list[_Candidate], contested: set[str],
) -> frozenset[int]:
    """The ESI rows whose own SNP ID dbSNP places far from their CPRA (#543), but for those
    in a contested group, which drop as its other entries do (`_contested_variants`)."""
    if settled is None or not settled.far:
        return frozenset()
    return frozenset(
        entry[1] for entry in candidate
        if entry[1] in settled.far and entry[2].alid not in contested
    )


def _settled_candidates(
    candidate: list[_Candidate], snps: list[SnpRecord], settlement: HeldSettlement | None,
    *, lifted: bool, declared: _Declared,
) -> _CpraCandidates | None:
    """``candidate`` settled to CPRAs on a 0.4.0 build (`_cpra_candidates`), else None."""
    if settlement is None:
        return None
    return _cpra_candidates(candidate, snps, settlement, lifted=lifted, declared=declared)


def _unformed(settled: _CpraCandidates | None) -> dict[int, str]:
    return {} if settled is None else settled.unformed


def _origins(
    snps: list[SnpRecord], survivors: list[_Candidate], lifted: bool,
    settled: _CpraCandidates | None,
) -> dict[str, str | None]:
    """Each surviving variant's `source_alid` (`_source_alids`), or on a 0.4.0 build its
    `source_cpra` (`_cpra_candidates`)."""
    if settled is None:
        return _source_alids(snps, survivors, lifted)
    return {entry[2].alid: settled.source_cpra[entry[1]] for entry in survivors}


class _CpraCandidates(NamedTuple):
    """`_cpra_candidates`' result: the entries that form a CPRA, each keyed by it and
    with the flip that signs its statistics for ALT, in spec §4.0's order; each other
    entry's ESI row with its Admission reason; and each kept row's `source_cpra`."""

    candidates: list[_Candidate]
    unformed: dict[int, str]
    source_cpra: dict[int, str]
    #: The ESI rows among ``candidates`` whose own SNP ID dbSNP places far from their
    #: CPRA (#543), dropped as `lift_rsid_disagrees` unless their CPRA is contested.
    far: frozenset[int] = frozenset()


def _cpra_candidates(
    candidate: list[_Candidate],
    snps: list[SnpRecord],
    settlement: HeldSettlement,
    *,
    lifted: bool,
    declared: _Declared,
) -> _CpraCandidates:
    """A 0.4.0 build's axis entries: each ESI row's site, on GRCh38's strand, settled once
    through the core's owner (`HeldSettlement`, spec §4.0). A `.esi`'s A1 and A2 declare
    no reference (`BesdProbeReader.reference_declared`), so REF is the genome's, but for an
    indel, which is here only because the build was told its reference (ADR 0129). A row's
    statistics are for its `a1`, the effect allele, so its flip is `flipped_for_alt`, the
    one orientation rule; its `.esi` frequency follows it (`_axis_frequencies`). No
    source's rsid is kept (#524)."""
    settled, effects_are_alt = _settled_entries(
        candidate, settlement, lifted=lifted, declared=declared
    )
    from_site = _lifted_from(snps) if lifted else None
    out = _CpraCandidates([], {}, {})
    for entry, cpra, reason, is_alt in zip(
        candidate, settled.cpra, settled.reason, effects_are_alt, strict=True
    ):
        if cpra is None or is_alt is None:
            out.unformed[entry[1]] = str(reason)
        else:
            _keep_cpra(out, entry, cpra, is_alt, None if from_site is None else from_site[entry[1]])
    out.candidates.sort(key=lambda entry: alid_sort_key(entry[2].alid))
    if lifted and settlement.lift_rsids is not None:
        out = out._replace(far=_rows_placed_far(out.candidates, snps, settlement.lift_rsids))
    return out


def _rows_placed_far(
    candidates: list[_Candidate], snps: list[SnpRecord], check: LiftRsidCheck,
) -> frozenset[int]:
    """The ESI rows of ``candidates`` (each formed a CPRA) whose own SNP ID dbSNP places
    far from that CPRA (`LiftRsidCheck`); an ID that is no rsid names none (#543)."""
    # The SNP ID `_axis_candidates` names an entry by: its rsid, or none.
    snp_id = {snp.row_idx: snp.snp_id for snp in snps if snp.snp_id.startswith("rs")}
    far = check.disagreeing(
        [entry[2].alid for entry in candidates], [snp_id.get(entry[1], "") for entry in candidates],
    )
    return frozenset(candidates[k][1] for k in np.flatnonzero(far).tolist())


def _settled_entries(
    candidate: list[_Candidate], settlement: HeldSettlement, *, lifted: bool,
    declared: _Declared,
) -> tuple[SettledRows, list[bool | None]]:
    """Each axis entry's site on GRCh38's strand (`_projected_site`) settled, undeclared,
    and whether its `a1` is ALT; a ``declared`` indel as its reference and then its
    alternate, the reference declared."""
    indels = [entry[1] in declared for entry in candidate] if declared else None
    sites = [
        _projected_site(entry[2], entry[3] or entry[1] in declared) for entry in candidate
    ]
    settled = settlement.rows(
        sites, [entry[2].alid for entry in candidate],
        indels or [BesdProbeReader.reference_declared] * len(candidate),
        lifted=sites if lifted else (),
    )
    return settled, _effects_are_alt(candidate, settled, indels)


def _effects_are_alt(
    candidate: list[_Candidate], settled: SettledRows, indels: list[bool] | None
) -> list[bool | None]:
    """Whether each entry's `a1` is ALT. One of ``indels`` is settled as its alternate's
    row (`_settled_entries`), so its `a1` is ALT where the entry is flipped from its
    reference."""
    if indels is None:
        return settled.effect_is_alt
    return [
        entry[3] if indel and is_alt is not None else is_alt
        for entry, is_alt, indel in zip(candidate, settled.effect_is_alt, indels, strict=True)
    ]


def _lifted_from(snps: list[SnpRecord]) -> dict[int, SourceKey]:
    """Each ESI row's own site, by its row (`_esi_site`), for a lifted file set."""
    return {snp.row_idx: _esi_site(snp) for snp in snps if snp.a1 is not None}


def _keep_cpra(
    out: _CpraCandidates, entry: _Candidate, cpra: str, effect_is_alt: bool,
    lifted_from: SourceKey | None,
) -> None:
    """Keep one axis entry at ``cpra``, flipped where its effect allele is REF, and its
    `source_cpra`: its own, or the locus it was ``lifted_from``."""
    row = entry[1]
    out.candidates.append(
        (entry[0], row, CanonicalVariant(*split_raw_site_key(cpra)),
         flipped_for_alt(effect_is_alt), None)
    )
    out.source_cpra[row] = (
        cpra if lifted_from is None else source_locus(lifted_from, effect_is_alt=effect_is_alt)
    )


def _projected_site(variant: CanonicalVariant, flipped: bool) -> SourceKey:
    """An axis entry's site on GRCh38's strand, ``(chrom, pos, other, effect)``: its
    effect allele is its ALID's A2 where ``flipped``."""
    a1, a2 = variant.effect_allele, variant.other_allele
    other, effect = (a1, a2) if flipped else (a2, a1)
    return variant.chromosome, variant.position, other, effect


def _esi_site(snp: SnpRecord) -> SourceKey:
    """An ESI row's own site, ``(chrom, pos, a2, a1)``: its `a1` is the effect allele."""
    if snp.a1 is None or snp.a2 is None:
        raise ValueError(f"ESI row {snp.row_idx} reached the axis with no alleles of its own")
    return normalise_chromosome(snp.chromosome), snp.bp, snp.a2, snp.a1


def _source_alids(
    snps: list[SnpRecord], survivors: list[_Candidate], lifted: bool
) -> dict[str, str | None]:
    """Each surviving variant's `source_alid`: its ESI row's own coordinate, as an ALID.

    A collision group is dropped whole, so a survivor has one entry and one origin; no
    ambiguity can remain, and none is guessed (the routing's rule, #85). An unlifted
    build's origin is the variant itself. A survivor whose own coordinate cannot be spelt
    is refused, never written blank."""
    by_row = {snp.row_idx: snp for snp in snps}
    origin: dict[str, str | None] = {}
    for _key, row, variant, _flipped, _rsid in survivors:
        if not lifted:
            origin[variant.alid] = variant.alid
            continue
        snp = by_row[row]
        if snp.a1 is None or snp.a2 is None:
            raise ValueError(
                f"ESI row {row} reached the axis as {variant.alid} with no alleles of its own; "
                "its source_alid cannot be spelt, and a blank would hide that"
            )
        try:
            origin[variant.alid] = orient_to_canonical(
                snp.chromosome, snp.bp, snp.a1, snp.a2, other_is_reference=False
            ).variant.alid
        except VariantNormalisationError as exc:
            raise ValueError(
                f"ESI row {row} lifted to {variant.alid} but its own coordinate has no ALID "
                f"({exc}); its source_alid cannot be spelt, and a blank would hide that"
            ) from exc
    return origin


def _opt(value: str | None) -> str | None:
    if value is None or value.strip() in ("", "NA", "NaN", "null", "None", "."):
        return None
    return value.strip()


def _validate_id_overlap(
    manifest_ids: set[str],
    epi_ids: set[str],
    analyses_path: str | Path,
) -> None:
    """Validate exact ID match between manifest and BESD EPI probes."""
    missing_in_epi = manifest_ids - epi_ids
    missing_in_manifest = epi_ids - manifest_ids
    if missing_in_epi and missing_in_manifest:
        raise ValueError(
            f"analyses manifest {analyses_path} does not match BESD EPI analyses: "
            f"manifest has IDs not in BESD ({', '.join(sorted(missing_in_epi))}); "
            f"BESD has IDs not in manifest ({', '.join(sorted(missing_in_manifest))})"
        )
    if missing_in_epi:
        raise ValueError(
            f"analyses manifest {analyses_path} has IDs not present in BESD EPI: "
            f"{', '.join(sorted(missing_in_epi))}"
        )
    if missing_in_manifest:
        raise ValueError(
            f"analyses manifest {analyses_path} is missing rows for BESD EPI analyses: "
            f"{', '.join(sorted(missing_in_manifest))}"
        )


def _load_analyses_overlay(
    analyses_path: str | Path,
    expected_ids: list[str],
) -> dict[str, dict[str, str]]:
    """Read analyses.tsv manifest and validate exact ID match against BESD EPI probes."""
    rows_by_id: dict[str, dict[str, str]] = {}
    with open(analyses_path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        fieldnames = list(reader.fieldnames or [])
        id_col = manifest_column(fieldnames, "analysis_id")
        if id_col is None:
            raise ValueError(
                f"analyses manifest {analyses_path} is missing required column: 'analysis_id'"
            )
        for r in reader:
            aid = r[id_col].strip()
            if aid in rows_by_id:
                raise ValueError(
                    f"analyses manifest {analyses_path} contains duplicate analysis_id: {aid!r}"
                )
            rows_by_id[aid] = r

    _validate_id_overlap(set(rows_by_id.keys()), set(expected_ids), analyses_path)
    return rows_by_id


def _overlay_label(r: dict[str, str], probe_gene: str | None) -> str:
    """Resolve analysis_label from manifest row, falling back to probe gene."""
    for col in ("analysis_label", "trait_name"):
        val = _opt(r.get(col))
        if val is not None:
            return val
    return probe_gene or ""


def _overlay_ontology(
    r: dict[str, str], default_id: str | None, default_label: str | None
) -> tuple[str | None, str | None]:
    """Resolve ontology CURIE and label from manifest row."""
    ont_id = _opt(r.get("trait_ontology_id")) or default_id
    ont_label = (
        _opt(r.get("trait_ontology_label"))
        or _opt(r.get("trait_ontology_name"))
        or default_label
    )
    return ont_id, ont_label


def _overlay_n(
    r: dict[str, str], analysis_id: str, manifest_path: str | Path | None = None
) -> int | None:
    """Resolve sample size from manifest row, failing loudly on malformed numbers."""
    for col in ("sample_size", "n"):
        val = _opt(r.get(col))
        if val is not None:
            try:
                return int(val)
            except ValueError as exc:
                loc = f"analyses manifest {manifest_path}: " if manifest_path else ""
                raise ValueError(
                    f"{loc}analysis {analysis_id!r} has invalid sample_size {val!r}"
                ) from exc
    return None


def _overlay_sd(
    r: dict[str, str], analysis_id: str, manifest_path: str | Path | None = None
) -> tuple[str, str, float]:
    """Validate and resolve original_sd_method, original_sd, and their divisor.

    The divisor is the one every other builder standardises SEs by
    (`original_sd_divisor`, issue #18/#366). BESD used to validate the column and
    then store every SE unscaled, so a declared phenotype SD never reached the
    statistics it describes; the Analysis's SEs are divided by it before they are
    encoded, exactly as in Dense, Dense-from-VCF and Hybrid.
    """
    manifest = manifest_path if manifest_path is not None else "<analyses>"
    sd_method = _opt(r.get("original_sd_method"))
    sd_val = _opt(r.get("original_sd"))
    if sd_method is None and sd_val is None:
        check_ragged_sd_scale(r, analysis_id, manifest)
        return "", "", 1.0
    divisor = original_sd_divisor(r, analysis_id, manifest)
    check_ragged_sd_scale(r, analysis_id, manifest)
    return sd_method or "", sd_val or "", divisor


def _overlay_probe_analysis(
    named: NamedProbe,
    position: _TraitPosition,
    manifest_row: dict[str, str],
    analyses_path: str | Path | None = None,
) -> tuple[Analysis, float]:
    """Overlay manifest metadata onto a probe record while keeping coordinates authoritative.

    Returns the Analysis and the phenotype-SD divisor its SEs standardise by.
    """
    probe, tissue, analysis_id = named
    is_ensembl = probe.probe_id.startswith("ENSG")
    def_id = f"ENSEMBL:{probe.probe_id}" if is_ensembl else None
    def_label = "Ensembl" if is_ensembl else None

    r = manifest_row
    label = _overlay_label(r, probe.gene)
    ont_id, ont_label = _overlay_ontology(r, def_id, def_label)
    m_tissue = _opt(r.get("tissue"))
    tissue_val = m_tissue if m_tissue is not None else tissue
    n = _overlay_n(r, analysis_id, analyses_path)
    _sd_method, original_sd, se_divisor = _overlay_sd(r, analysis_id, analyses_path)

    analysis = molecular_analysis(
        analysis_id,
        analysis_label=label,
        trait_ontology_id=ont_id,
        trait_ontology_label=ont_label,
        tissue=tissue_val,
        context=_opt(r.get("context")),
        trait_chr=position[0],
        trait_bp=position[1],
        n=n,
        stored_effect_scale=_opt(r.get("stored_effect_scale")) or "",
        assigned_ancestry=_opt(r.get("assigned_ancestry")) or "",
        original_sd=original_sd,
        metadata=_overlay_metadata(r, analysis_id, analyses_path),
    )
    return analysis, se_divisor


def _overlay_metadata(
    r: dict[str, str], analysis_id: str, analyses_path: str | Path | None
) -> PassthroughMetadata:
    """The probe's passthrough columns; refused where it says its frequencies are the LD
    panel's (ADR 0123). A BESD file's frequencies are its `.esi`'s, one per variant for
    every probe, and checked once for the file, so no probe's can be the panel's alone."""
    metadata = PassthroughMetadata.from_manifest_row(r, analysis_id=analysis_id)
    if metadata.eaf_source == EafSource.REFERENCE_PANEL.value:
        raise ValueError(
            f"{analyses_path or 'the analyses table'}: analysis {analysis_id!r} has "
            f"eaf_source {metadata.eaf_source!r}, which a BESD build cannot keep: its "
            "frequencies are the .esi's, shared by every probe and checked once"
        )
    return metadata


def _analysis_record_for_probe(
    named: NamedProbe,
    manifest_row: dict[str, str] | None,
    analyses_path: str | Path | None = None,
    trait_position: _TraitPosition | None = None,
) -> tuple[Analysis, float]:
    """Build one Analysis record for a probe, and the divisor its SEs standardise by.

    ``trait_position`` is the Trait position in the Store's assembly; ``None``
    takes the probe's own, which is right only when the source is that assembly.
    """
    position = _source_trait_position(named.probe) if trait_position is None else trait_position
    if manifest_row is not None:
        return _overlay_probe_analysis(named, position, manifest_row, analyses_path)

    probe, tissue, analysis_id = named
    is_ensembl = probe.probe_id.startswith("ENSG")
    analysis = molecular_analysis(
        analysis_id,
        analysis_label=probe.gene,
        trait_ontology_id=f"ENSEMBL:{probe.probe_id}" if is_ensembl else None,
        trait_ontology_label="Ensembl" if is_ensembl else None,
        tissue=tissue,
        context=None,
        trait_chr=position[0],
        trait_bp=position[1],
        n=None,
    )
    return analysis, 1.0


#: An Analysis's Trait position: ``(chromosome, bp)``, both ``None`` when it has none.
_TraitPosition = tuple[str | None, int | None]


def _source_trait_position(probe: ProbeRecord) -> _TraitPosition:
    """The position the EPI declares for a probe, in the source's own assembly."""
    try:
        chromosome: str | None = normalise_chromosome(probe.chromosome)
    except VariantNormalisationError:
        chromosome = None
    return chromosome, probe.probe_bp if probe.probe_bp > 0 else None


def _trait_positions(
    axis: _EsiAxis, request: BesdBuildRequest
) -> tuple[dict[str, _TraitPosition] | None, LiftedTraitPositions | None]:
    """Each probe's Trait position in the Store's assembly (issue #433).

    ``(None, None)`` when the source already is that assembly: its EPI positions
    are used as read. Otherwise every probe position is lifted with the variants'
    build and chain; one that does not lift leaves its Analysis with no Trait
    position (never the source's) and the build says which: the printed summary
    now, `trait_positions_unlifted.tsv` once the Admission record is open.
    """
    if axis.lift is None:
        return None, None
    probes = named_probes(axis.probes, request.tissue, request.id_separator)
    declared = [
        (named.analysis_id, chromosome, bp)
        for named in probes
        for chromosome, bp in [_source_trait_position(named.probe)]
        if chromosome is not None and bp is not None
    ]
    lifted = lift_trait_positions(
        declared, chain_file=request.chain_file, failure_threshold=_LIFTOVER_FAILURE_THRESHOLD
    )
    lifted.report()
    return {
        named.analysis_id: lifted.positions.get(named.analysis_id, (None, None))
        for named in probes
    }, lifted


class NamedProbe(NamedTuple):
    """A probe, its file set's tissue, and the Analysis the two make."""

    probe: ProbeRecord
    tissue: str | None
    analysis_id: str


def named_probes(
    probes: Sequence[ProbeRecord], tissue: str | None, separator: str
) -> list[NamedProbe]:
    """Each probe as its Analysis: ``<probe><separator><tissue>``, or the probe's own id
    where the build names no tissue."""
    suffix = f"{separator}{tissue}" if tissue else ""
    return [NamedProbe(probe, tissue, f"{probe.probe_id}{suffix}") for probe in probes]


def analysis_records(
    probes: Sequence[NamedProbe],
    analyses_path: str | Path | None = None,
    trait_positions: dict[str, _TraitPosition] | None = None,
) -> tuple[list[Analysis], dict[str, float]]:
    """One Analysis per EPI probe, and each one's SE divisor (issue #173, #366).

    ``trait_positions`` maps each Analysis id to its Trait position in the
    Store's assembly; ``None`` takes the EPI's own. The divisors are 1.0 for a
    build given no manifest: nothing declared a phenotype SD, so nothing is
    standardised (and nothing is claimed in analyses.tsv either).
    """
    positions = trait_positions or {}
    overlay: Mapping[str, dict[str, str]] = {} if analyses_path is None else (
        _load_analyses_overlay(analyses_path, [named.analysis_id for named in probes])
    )
    built = [
        _analysis_record_for_probe(
            named, overlay.get(named.analysis_id), analyses_path, positions.get(named.analysis_id)
        )
        for named in probes
    ]
    return [analysis for analysis, _ in built], {
        analysis.analysis_id: divisor for analysis, divisor in built
    }


def _add_empty_analysis(csr: RaggedCSRWriter, se_divisor: float) -> None:
    """Record an Analysis with no associations at all (a source with no rows,
    or whose every row was filtered out), under its own phenotype SD like any
    other: a source builder never says `APPLIED`."""
    csr.add_analysis(
        np.empty(0, dtype=np.int32),
        np.empty(0, dtype=np.float32),
        np.empty(0, dtype=np.float32),
        phenotype_sd=PhenotypeSd.dividing_by(se_divisor),
    )


class _ProbeRows(NamedTuple):
    """One probe's rows that reach the axis: parallel arrays, in BESD order."""

    variant_index: np.ndarray
    z: np.ndarray
    se: np.ndarray
    esi_row: np.ndarray
    eaf: np.ndarray


@dataclass(frozen=True)
class _ProbeSources:
    """How each probe's Source Reader is opened: its file set, in its declared build."""

    prefix: Path
    source_build: str
    indel_references: IndelReferences | None = None

    def reader(self, probe: ProbeRecord) -> SourceReader:
        assembly = (
            "hg38" if self.source_build.lower().strip() in _BUILDS_ALREADY_HG38
            else normalise_build(self.source_build)
        )
        reader = open_source(
            SourceSpec(
                analysis_id=probe.probe_id,
                path=str(self.prefix),
                capability=BESD_CAPABILITY,
                assembly=assembly,
                stored_effect_scale=None,
                probe_id=probe.probe_id,
            )
        )
        if self.indel_references is None or not isinstance(reader, BesdProbeReader):
            return reader
        return replace(reader, indel_references=self.indel_references)

    @cached_property
    def sequence_codes(self) -> np.ndarray | None:
        """Per ESI row naming a variant, why GRCh38 has no sequence at it, else 0
        (`AssemblySequence.reason_codes`); None for a lifted file set, whose rows are at
        their source coordinates. Every probe's association takes its ESI row's: judged
        once an association, 167 million positions were parsed for GTEx liver's 9.9
        million rows, most of its ingest (#644)."""
        sequence = assembly_gaps.sequence_of(self.source_build)
        if sequence is None:
            return None
        source = load_besd_source(self.prefix, indel_references=self.indel_references)
        named = np.flatnonzero(source.has_canonical_variant)
        chromosomes, positions, _a1, _a2 = key_columns(source.alid[named].tolist())
        codes = np.zeros(source.n_rows, dtype=np.uint8)
        codes[named] = sequence.reason_codes(
            *assembly_gaps.site_arrays(chromosomes, map(int, positions))
        )
        return codes


def _besd_rules(
    analyses_path: str | Path | None, analyses: list[Analysis], *, stores_frequencies: bool
) -> dict[str, AnalysisRules]:
    """Each probe's declared filters (D2), from the analyses overlay if one is given.

    A BESD source has no imputation score, so an INFO threshold is refused
    when parsed. A MAF filter is judged on the `.esi` frequency, which the
    build holds only with `store_esi_eaf`; a filtering policy without it is
    refused rather than judged on nothing.
    """
    if analyses_path is None:
        return {a.analysis_id: AnalysisRules(a.analysis_id) for a in analyses}
    rules = declared_rules(analyses_path, {a.analysis_id: None for a in analyses})
    filtering = [i for i, r in rules.items() if r.maf.state is MafState.FILTERED]
    if filtering and not stores_frequencies:
        raise ValueError(
            f"{len(filtering)} Analysis/Analyses declare a MAF threshold (first: "
            f"{filtering[0]!r}), which a BESD build judges on the .esi frequency; "
            "pass --store-esi-eaf so the build reads it"
        )
    return rules


def sequence_rules(
    request: BesdBuildRequest, analyses: list[Analysis], *, stores_frequencies: bool
) -> dict[str, AnalysisRules]:
    """`_besd_rules`, judging each row's position where the file set is on GRCh38
    (#410); a lifted file set's rows are at their source coordinates, which only the
    axis's lift places."""
    return {
        analysis_id: declared.judging_positions_on(request.source_build)
        for analysis_id, declared in _besd_rules(
            request.analyses_path, analyses, stores_frequencies=stores_frequencies
        ).items()
    }


def _placed_rows(
    batch: ReaderBatch, axis: _EsiAxis, gate: Gate, sequence_codes: np.ndarray | None
) -> _ProbeRows:
    """One batch's rows that Association Admission keeps and the axis holds.

    The reader orients each row on its `.esi` A1, in the file set's declared
    assembly; the axis lifted the row, and where the lift made the other
    allele A1 the row is re-oriented onto it (`swap`), as Variant Routing
    re-orients a reverse-strand lift. Each row is judged before it is matched
    to the axis, on the frequency the Store would hold: a row with an unusable
    SE or a non-finite z is dropped and logged by its ESI row whether or not
    its variant made the axis. One whose variant never made the axis is then
    dropped for that Analysis, and counted and logged (`off_axis`).

    ``sequence_codes`` is what GRCh38 has at each ESI row (`_ProbeSources.sequence_codes`).
    """
    stores_frequencies = axis.eaf_by_esi is not None
    variant_index, axis_flipped = axis.place(batch.source_row)
    on_axis = variant_index >= 0
    z, eaf = swap(on_axis & (axis_flipped != batch.flipped), batch.z, batch.eaf)
    stored_eaf = (
        np.where(on_axis, eaf, np.nan).astype(np.float32)
        if stores_frequencies
        else np.full(len(batch), np.nan, dtype=np.float32)
    )
    keep = gate.source_rows(
        SourceRows(
            eaf=stored_eaf.astype(np.float64), se=batch.se, z=z, keys_at=batch.keys_at,
            sequence_codes=None if sequence_codes is None else sequence_codes[batch.source_row],
        )
    )
    _count_off_axis(batch, axis, gate, np.flatnonzero(keep & ~on_axis))
    placed = keep & on_axis
    return _ProbeRows(
        variant_index[placed], z[placed], batch.se[placed], batch.source_row[placed],
        stored_eaf[placed],
    )


def _count_off_axis(batch: ReaderBatch, axis: _EsiAxis, gate: Gate, off_axis: np.ndarray) -> None:
    """Count a batch's kept rows no axis holds: under the reason a lift placed them
    away for (#376, #410), as `lift_collision` where a lift collision dropped their
    ESI row (#325; every row of a lifted file set was lifted), else `off_axis`."""
    keys = batch.keys_at(off_axis)
    rows = batch.source_row[off_axis].tolist()
    # A row whose `.esi` site forms no CPRA (#517) is counted under its reason, as one
    # a lift placed away is.
    away, collided = axis.away, axis.lift_collided
    gate.unplaced_off_axis(
        keys,
        {key: away[row] for key, row in zip(keys, rows, strict=True) if row in away}
        if away else {},
        [key for key, row in zip(keys, rows, strict=True) if row in collided]
        if collided else (),
        lifted=axis.lift is not None,
    )


def _resolved_duplicates(rows: _ProbeRows, gate: Gate) -> _ProbeRows:
    """One probe's rows, each variant once, by Association Admission's
    duplicate rule (`collapse_duplicates`, D5).

    A BESD probe can name one SNP twice. Rows that agree on z and SE are one
    association, collapsed to the first; rows that disagree are all dropped,
    and logged by ESI row, where both used to be stored.
    """
    found = collapse_duplicates(rows.variant_index, rows.z, rows.se)
    if len(found.keep) == len(rows.variant_index):
        return rows
    gate.duplicates(
        [f"esi:{int(rows.esi_row[i])}" for i in found.dropped.tolist()], found.collapsed
    )
    return _ProbeRows(*(column[found.keep] for column in rows))


@dataclass(frozen=True)
class ProbeScopes:
    """What one probe's stored associations carry, for its `analyses.tsv` row."""

    has_eaf: bool
    has_n: bool

    @classmethod
    def of(cls, eaf: np.ndarray | None, n: np.ndarray | None) -> ProbeScopes:
        """Whether any stored association carries a frequency, and an N."""

        def carries(values: np.ndarray | None) -> bool:
            return values is not None and bool(np.isfinite(values).any())

        return cls(has_eaf=carries(eaf), has_n=carries(n))


def _ingest_probe(
    csr: RaggedCSRWriter,
    reader: SourceReader,
    probe: ProbeRecord,
    axis: _EsiAxis,
    sample_sizes: SampleSizeTable | None,
    gate: Gate,
    se_divisor: float,
    sequence_codes: np.ndarray | None,
) -> tuple[ProbeScopes, bool]:
    """Add one probe's associations, with their frequency and sample size.

    ``se_divisor`` is the Analysis's phenotype SD. The writer's `storable`
    divides the probe's SEs by it, as it does every builder's (issue #18, #366,
    ADR 0084); `z` is scale-free and is stored as given.

    Returns what the probe carries and whether every one of its BESD rows was
    filtered out. The table is asked for every probe, in `.epi` order, which is
    the order it must be grouped in (`SampleSizeTable.sizes_for`).
    """
    stores_frequencies = axis.eaf_by_esi is not None
    tally = StreamTally()
    batches = list(reader.stream_batches(tally))
    # The reader names the rows at a malformed ESI row (#365); the frequencies
    # it made absent are counted only by a build that stores them (D7).
    gate.streamed(tally if stores_frequencies else StreamTally(faults=tally.faults))
    n_raw = len(tally.faults.rows) + sum(len(batch) for batch in batches)
    sizes = None if sample_sizes is None else sample_sizes.sizes_for(probe.probe_id)
    placed = [_placed_rows(batch, axis, gate, sequence_codes) for batch in batches]
    rows = _resolved_duplicates(_concatenated(placed), gate)
    if not len(rows.variant_index):
        _add_empty_analysis(csr, se_divisor)
        return ProbeScopes(has_eaf=False, has_n=False), n_raw > 0
    # Sort by variant_index for consistent ordering within each analysis.
    order = np.argsort(rows.variant_index)
    esi = rows.esi_row[order]
    eaf = rows.eaf[order] if stores_frequencies else None
    n = None if sample_sizes is None else _pair_sample_sizes(esi, axis, sample_sizes, sizes)
    csr.add_analysis(
        rows.variant_index.astype(np.int32)[order],
        rows.z.astype(np.float32)[order],
        rows.se.astype(np.float32)[order],
        eaf=eaf,
        n=n,
        where=f"build-ragged-besd, probe {probe.probe_id}",
        phenotype_sd=PhenotypeSd.dividing_by(se_divisor),
    )
    return ProbeScopes.of(eaf, n), False


def _concatenated(parts: list[_ProbeRows]) -> _ProbeRows:
    """One probe's batches as one set of rows (a probe is read as one batch)."""
    if len(parts) == 1:
        return parts[0]
    empty = _ProbeRows(
        np.empty(0, np.int64), np.empty(0), np.empty(0), np.empty(0, np.int64),
        np.empty(0, np.float32),
    )
    return _ProbeRows(*(np.concatenate(columns) for columns in zip(empty, *parts, strict=True)))


def _pair_sample_sizes(
    esi: np.ndarray,
    axis: _EsiAxis,
    sample_sizes: SampleSizeTable,
    sizes: dict[str, int] | None,
) -> np.ndarray:
    """Each association's table N, NaN for a pair the table does not name.

    Missing, never estimated: a pair the published file omits has no N, and
    recovering one from `se` and the frequency is the formula ADR 0067 declines.
    """
    if axis.snp_ids is None or sizes is None:
        raise RuntimeError("a sample-size join needs the axis's SNP IDs and the probe's rows")
    snp_ids = axis.snp_ids
    n = np.fromiter(
        (sizes.get(snp_ids[row], math.nan) for row in esi.tolist()),
        dtype=np.float64,
        count=len(esi),
    )
    sample_sizes.record_matches(len(esi), int(np.isfinite(n).sum()))
    return n


def ingest_besd(
    sources: _ProbeSources,
    axis: _EsiAxis,
    analysis_ids: Sequence[str],
    sample_sizes: SampleSizeTable | None,
    record: AdmissionRecord,
    rules: Mapping[str, AnalysisRules],
    se_divisors: Mapping[str, float],
) -> tuple[RaggedCSRWriter, list[ProbeScopes]]:
    """Read one file set's associations onto its axis, an Analysis a probe, named by
    ``analysis_ids`` in `.epi` order.

    Returns the writer holding them and what each probe's associations carry. Associations
    are sorted by variant_index per Analysis (every builder sorts before
    writing), so readers can resolve ``(variant, analysis)`` pairs with one
    ``searchsorted`` per Analysis. ``se_divisors`` is `analysis_records`'s
    phenotype-SD divisor per Analysis (issue #366).
    """
    print(f"Reading BESD: {sources.prefix}.besd")
    csr = RaggedCSRWriter(len(axis.variants))
    scopes: list[ProbeScopes] = []
    skipped_probes = 0
    for probe, analysis_id in zip(axis.probes, analysis_ids, strict=True):
        with record.gate(rules[analysis_id]) as gate:
            scope, skipped = _ingest_probe(
                csr, sources.reader(probe), probe, axis, sample_sizes, gate,
                se_divisors[analysis_id], sources.sequence_codes,
            )
        scopes.append(scope)
        skipped_probes += skipped
        if (probe.row_idx + 1) % 1000 == 0:
            print(f"  Processed {probe.row_idx + 1} / {len(axis.probes)} probes")
    _require_a_matching_table(sample_sizes)
    if skipped_probes:
        print(f"  {skipped_probes} probes had no valid associations after filtering")
    return csr, scopes


def write_associations(
    csr: RaggedCSRWriter, staged_path: Path, *, n_plane: bool, n_workers: int
) -> StoreEncoding:
    """Write every association ``csr`` holds, under the one plan decided from them, and the
    by-variant index of them (ADR 0060).

    Every probe of a file set holds the same frequency at a variant, so a one-set build's
    residual frequencies are all zero; probes of several sets differ at it, and the plan is
    measured from what they hold, never assumed from where they came."""
    plan = decide_own_plan(csr, n_plane=n_plane, n_workers=n_workers)
    print(f"Flushing zarr CSR ({csr.n_associations:,} associations) ...")
    csr.flush_regions(
        staged_path, plan.encoding, se_coefficients=plan.se_coefficients, n_workers=n_workers
    )
    build_variant_index(staged_path, n_axis=csr.n_variants, n_workers=n_workers)
    return plan.encoding


def _require_a_matching_table(sample_sizes: SampleSizeTable | None) -> None:
    """A table that gives no stored association an N is the wrong table.

    Its plane would be all-missing, which is indistinguishable from a release
    whose source genuinely lacks N -- so it fails, rather than writing one.
    """
    if sample_sizes is None:
        return
    record = sample_sizes.provenance()
    print(
        f"Sample sizes: {record['n_rows_matched']:,} of {record['n_rows']:,} table rows "
        f"matched; {record['n_associations_missing']:,} of {record['n_associations']:,} "
        "associations have no N"
    )
    if record["n_rows_matched"] == 0:
        raise SampleSizeTableError(
            f"sample-size table {sample_sizes.path} gives none of the build's "
            f"{record['n_associations']:,} associations an N; it does not describe "
            "this file set's (probe_id, snp_id) pairs (ADR 0067)"
        )


def stamp_probe_scopes(
    analyses: list[Analysis],
    scopes: list[ProbeScopes],
    *,
    stores_frequencies: bool,
    orientation: EafOrientationReport | None,
) -> list[Analysis]:
    """Each probe's `eaf_scope`, `sample_size_scope` and orientation evidence.

    Derived from what the build stored, never copied from the manifest (ADR
    0036 §4): `eaf_scope` is `association` for a probe holding a `.esi`
    frequency and `absent` otherwise, and stays blank, as it always was, for a
    `.esi` with none. ``orientation`` is each probe's `.esi` orientation outcome
    (`probe_orientation`). A BESD file carries no p-value to check
    a stored z against, so every probe records the effect-consistency check as
    `skipped: no_source_p_value` (#510, ADR 0069), never a blank.
    """
    stamped = apply_consistency_evidence(
        [
            _stamped_analysis(analysis, scope, stores_frequencies=stores_frequencies)
            for analysis, scope in zip(analyses, scopes, strict=True)
        ],
        skipped_effect_consistency(
            (a.analysis_id for a in analyses), ConsistencySkip.NO_SOURCE_P_VALUE
        ),
    )
    return stamped if orientation is None else apply_orientation_evidence(stamped, orientation)


def probe_orientation(
    esi_report: EafOrientationReport | None,
    analysis_ids: Sequence[str],
    scopes: Sequence[ProbeScopes],
) -> EafOrientationReport | None:
    """One file set's `.esi` orientation outcome, recorded against each of its probes."""
    if esi_report is None:
        return None
    return per_probe_report(esi_report, analysis_ids, [scope.has_eaf for scope in scopes])


def _stamped_analysis(
    analysis: Analysis, scope: ProbeScopes, *, stores_frequencies: bool
) -> Analysis:
    """One probe's derived scopes, refusing a manifest that contradicts its N.

    A probe holding per-association N is `variant_level` by construction. A
    manifest that declared it `analysis_level` said one N describes every
    association, which the stored plane contradicts, so the build stops rather
    than overwrite the claim or store the contradiction (ADR 0067).
    """
    if stores_frequencies:
        analysis = replace(
            analysis,
            eaf_scope=EafScope.ASSOCIATION.value if scope.has_eaf else EafScope.ABSENT.value,
        )
    if scope.has_n:
        declared = analysis.sample_size_scope
        if declared not in ("", SampleSizeScope.VARIANT_LEVEL.value):
            raise ValueError(
                f"analysis {analysis.analysis_id!r} declares sample_size_scope="
                f"{declared!r}, but the sample-size table gives it a per-association N; "
                "per-association sample sizes are variant_level (ADR 0067)"
            )
        analysis = replace(analysis, sample_size_scope=SampleSizeScope.VARIANT_LEVEL.value)
    return analysis


def annotation_provenance(
    eaf_report: EafOrientationReport | None,
    request: BesdBuildRequest,
    sample_sizes: SampleSizeTable | None,
    indel_references: dict[str, Any] | None,
) -> dict[str, object]:
    """The provenance blocks the two per-association annotations and an indel reference
    table (ADR 0129) add, if any.

    Empty for a build given none, so its manifest is the one it wrote
    before any existed. The orientation block says its evidence is one
    file-level measurement, which a per-Analysis block from another builder
    is not (ADR 0067).
    """
    blocks: dict[str, object] = {}
    if eaf_report is not None:
        record: dict[str, Any] = eaf_report.provenance(
            allow_unverified=request.allow_unverified_eaf
        )
        record["scope"] = "source_file"
        blocks["eaf_orientation"] = record
    if sample_sizes is not None:
        blocks["sample_size_table"] = sample_sizes.provenance()
    if indel_references is not None:
        blocks["indel_references"] = indel_references
    return blocks


def write_manifest(
    staged: StagedRelease,
    store_id: str,
    release_id: str,
    *,
    n_variants: int,
    n_analyses: int,
    n_associations: int,
    source: Mapping[str, object],
    encoding: StoreEncoding,
    association_coverage: AssociationCoverage,
    source_build: str = "hg38",
    lift: dict[str, object] | None = None,
    collisions: _VariantCollisions | None = None,
    annotations: dict[str, object] | None = None,
    cpra: CpraDeclarations | None = None,
    dbsnp: dict[str, Any] | None = None,
) -> None:
    provenance: dict[str, object] = {
        "builder": "opengwasdb.v0.1_ragged_observed_besd",
        **source,
        "source_build": source_build,
        "n_variants": n_variants,
        "n_analyses": n_analyses,
        "n_associations": n_associations,
        **(annotations or {}),
        "ragged": ragged_provenance(staged.path, encoding),
    }
    if dbsnp is not None:
        provenance["dbsnp"] = dbsnp
    if lift is not None:
        # Only a build that lifted carries it: a same-assembly release has no
        # lift to describe, and inventing an empty record would say it had one.
        # The collision counts travel inside it (`_VariantCollisions.record`).
        provenance["lift"] = lift
    elif collisions:
        # Nothing lifted, so there is no lift block to hold them, but a source
        # that lists one variant twice still loses entries to the collision rule.
        provenance["n_collisions"] = collisions.n_entries
        provenance["n_collision_groups"] = collisions.n_groups
    staged.write_manifest(
        observed_only_release_manifest(
            PrimaryStorageLayout.RAGGED,
            provenance=provenance,
            reference_assembly=RAGGED_REFERENCE_ASSEMBLY,
            store_id=store_id,
            release_id=release_id,
            encoding=encoding,
            association_coverage=association_coverage,
            cpra=cpra,
        )
    )
