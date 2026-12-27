"""Build a Ragged Observed-Only Store from filtered GWAS-SSF files.

Adapter mirroring :func:`build_ragged_from_besd`, but the source is one filtered
GWAS-SSF ``.tsv.gz`` per analysis (as produced by the opengwasdb-stores
download+filter step) plus an analyses manifest carrying per-analysis metadata
(trait position, N, tissue/context, MHC flag). ``trait_id`` and other
gene-target columns are family-specific to gene-target Store Families (for
example SomaScan proteomics) and are not required here -- a manifest without
one (for example small-molecule metabolomics, no single encoding gene) builds
identically.

The ragged storage, variant axis, top-hit indexes and manifest are all reused
unchanged; the only new code is the read + group + variant-index-mapping glue.
"""

from __future__ import annotations

import csv
import math
from collections.abc import Iterable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field, replace
from itertools import islice
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import DTypeLike

from opengwasdb import admission
from opengwasdb.admission.declared import declared_rules
from opengwasdb.build.cpra_build import CpraBuild, CpraDeclarations, named_build
from opengwasdb.build.eaf_orientation import (
    EafOrientationReport,
    check_eaf_orientation,
    enforce_eaf_orientation,
    load_check_reference,
    select_sites,
)
from opengwasdb.build.effect_consistency import (
    ConsistencySource,
    EffectConsistencyReport,
    apply_build_evidence,
    declared_p_value_tests,
    verify_effect_consistency,
)
from opengwasdb.encoding.sd_units import PhenotypeSd
from opengwasdb.layouts.build_manifest import (
    SAMPLE_SIZE_EXCLUSION,
    check_ragged_sd_scale,
    original_sd_divisor,
)
from opengwasdb.layouts.ragged import RAGGED_REFERENCE_ASSEMBLY, RaggedBuildResult, trait_positions
from opengwasdb.layouts.ragged.analyses import molecular_analysis
from opengwasdb.layouts.ragged.by_variant import build_variant_index
from opengwasdb.layouts.ragged.cpra_rows import (
    CpraHarvest,
    HeldRows,
    on_cpras,
    settle_batches,
)
from opengwasdb.layouts.ragged.provenance import ragged_provenance
from opengwasdb.layouts.ragged.ssf_lift import (
    STORE_BUILD,
    CpraTargets,
    LiftOptions,
    PlacedBatch,
    SitePlacement,
    place_batch,
    place_held_sources,
    require_liftable,
    source_sites,
)
from opengwasdb.layouts.ragged.top_hits import build_ragged_top_hit_indexes
from opengwasdb.layouts.ragged.zarr_csr import RaggedCSRWriter
from opengwasdb.layouts.release_manifest import observed_only_release_manifest
from opengwasdb.model import coverage_for_layout
from opengwasdb.model.analyses import PassthroughMetadata, write_analysis_records
from opengwasdb.model.enums import EafScope, EafSource, StoredEffectScale
from opengwasdb.model.manifest_columns import (
    ManifestColumns,
    require_columns,
    resolve_manifest_columns,
)
from opengwasdb.model.regions import (
    RegionTable,
    check_region_table,
    read_region_table,
    store_regions,
)
from opengwasdb.model.sample_size import (
    SampleSizeJudgement,
    SampleSizeSource,
    StoredSampleSizes,
    judge_sample_sizes,
    refuse_unkept,
    varies,
    with_sample_size_scopes,
)
from opengwasdb.readers.assembly import declared_build
from opengwasdb.readers.gwas_ssf import GWAS_SSF_CAPABILITY
from opengwasdb.readers.interface import StreamTally, reader_declaration
from opengwasdb.readers.registry import SourceSpec, open_source
from opengwasdb.readers.rows import ReaderBatch
from opengwasdb.store.observed_maf_floor import with_sequence_floors
from opengwasdb.store.open import OpenGWASDBStore, StagedRelease
from opengwasdb.store_reader.encoding.plan import EncodingMeasurements, NEncoding, StoreEncoding
from opengwasdb.store_reader.enums import AssociationCoverage, PrimaryStorageLayout
from opengwasdb.store_reader.guard import ReleaseIdentity
from opengwasdb.store_reader.manifest import RegionsEntry
from opengwasdb.top_hits import add_hit_counts
from opengwasdb.variants.axis import ALID_AXIS, CPRA_AXIS, alid_sort_key, write_variant_axis
from opengwasdb.variants.dbsnp_build import BuildDbsnp
from opengwasdb.variants.normalise import (
    CanonicalVariant,
    chromosome_sort_key,
)
from opengwasdb.variants.routing import SourceKey, collapse_duplicates, union_names
from opengwasdb.variants.routing.cpra import HeldSettlement
from opengwasdb.variants.routing.keys import note_origin
from opengwasdb.variants.routing.lift_rsid import lift_rsid_check
from opengwasdb.variants.rsid import RsidConflictPolicy

_MISSING = {"", ".", "NA", "NaN", "nan", "None"}


@dataclass
class AnalyteInput:
    analysis_index: int
    analysis_id: str
    analysis_label: str | None
    trait_ontology_id: str | None
    trait_ontology_label: str | None
    trait_chr: str | None
    trait_bp: int | None
    n: int | None
    tissue: str | None
    context: str | None
    mhc: bool
    filtered_path: Path
    #: The build the manifest row declares (`source_genome_build`), normalised:
    #: ``hg38``, or ``hg19`` for a source the build lifts. A row declaring none is refused.
    source_build: str
    #: The phenotype SD this Analysis's SEs are divided by (issue #18, #366), and
    #: the manifest value it is recorded from. Required: the parser supplies 1.0
    #: and "" for a row declaring no rescaling SD (`original_sd_divisor`), never
    #: a default here.
    se_divisor: float
    original_sd: str
    #: The row's declared `stored_effect_scale`: a build holds no scale of its
    #: own, so none can be assumed for a row that names none (issue #366).
    stored_effect_scale: StoredEffectScale
    assigned_ancestry: str = ""  # optional manifest column (ADR 0028); "" when omitted
    # Shared-core analyses.tsv columns the manifest supplies and this builder only
    # copies (issue #83). Blank when the manifest omits them; see PassthroughMetadata.
    metadata: PassthroughMetadata = field(default_factory=PassthroughMetadata)
    #: Why the source's N column is not a sample size (`sample_size_column_exclusion_reason`,
    #: ADR 0117); "" where it is one, or there is none.
    sample_size_exclusion_reason: str = ""

    @property
    def sample_size_scope(self) -> str:
        """The `sample_size_scope` the manifest declares, "" where none."""
        return self.metadata.sample_size_scope

    @property
    def sample_size(self) -> str:
        """The `sample_size` the manifest gives (``n``), "" where none."""
        return "" if self.n is None else str(self.n)


def _opt(value: str | None) -> str | None:
    if value is None or value.strip() in _MISSING:
        return None
    return value.strip()


def _analyte_from_row(
    r: dict[str, str],
    cols: ManifestColumns,
    filtered_dir: str | Path,
    manifest_path: str | Path,
) -> AnalyteInput:
    """Parse one AnalyteInput from a manifest row."""
    bp = _opt(r.get("trait_bp"))
    label = _opt(r.get(cols.analysis_label)) if cols.analysis_label else None
    analysis_id = r[cols.analysis_id]
    scale = _declared_scale(r, analysis_id, manifest_path)
    se_divisor = original_sd_divisor(r, analysis_id, manifest_path)
    check_ragged_sd_scale(r, analysis_id, manifest_path)
    return AnalyteInput(
        analysis_index=int(r["analysis_index"]),
        analysis_id=analysis_id,
        analysis_label=label,
        trait_ontology_id=_opt(r.get("trait_ontology_id")),
        trait_ontology_label=_opt(r.get("trait_ontology_label")),
        trait_chr=_opt(r.get("trait_chr")),
        trait_bp=int(bp) if bp else None,
        n=_manifest_n(r, cols),
        tissue=_opt(r.get("tissue")),
        context=_opt(r.get("context")),
        mhc=str(r.get("mhc", "")).strip().upper() in {"TRUE", "1", "YES"},
        filtered_path=_filtered_path(r, cols, filtered_dir),
        source_build=_declared_source(r, analysis_id),
        assigned_ancestry=_opt(r.get("assigned_ancestry")) or "",
        se_divisor=se_divisor,
        original_sd=_opt(r.get("original_sd")) or "",
        stored_effect_scale=scale,
        metadata=PassthroughMetadata.from_manifest_row(r, analysis_id=analysis_id),
        sample_size_exclusion_reason=(r.get(SAMPLE_SIZE_EXCLUSION) or "").strip(),
    )


def _manifest_n(r: dict[str, str], cols: ManifestColumns) -> int | None:
    """The row's one N for its Analysis (`sample_size`), None where it gives none."""
    n_raw = _opt(r.get(cols.sample_size)) if cols.sample_size else None
    return int(n_raw) if n_raw else None


def _filtered_path(r: dict[str, str], cols: ManifestColumns, filtered_dir: str | Path) -> Path:
    """The row's source: an absolute path as given, a relative one under ``filtered_dir``."""
    raw_path = Path(r[cols.source_file])
    return raw_path if raw_path.is_absolute() else Path(filtered_dir) / raw_path


def _declared_scale(
    row: Mapping[str, str], analysis_id: str, manifest_path: str | Path
) -> StoredEffectScale:
    """The row's declared `stored_effect_scale`; refused when absent or unknown."""
    raw = (row.get("stored_effect_scale") or "").strip()
    try:
        return StoredEffectScale(raw)
    except ValueError as exc:
        allowed = ", ".join(s.value for s in StoredEffectScale)
        raise ValueError(
            f"manifest {manifest_path}: analysis {analysis_id!r} has invalid or missing "
            f"stored_effect_scale {raw!r}; expected one of {allowed}. The scale is the "
            "manifest row's to declare; a build assumes none (issue #366)"
        ) from exc


def _declared_source(row: Mapping[str, str], analysis_id: str) -> str:
    """The row's declared build, normalised; refused when it declares none.

    A Ragged SSF Store is one build, GRCh38, and every source declares its own:
    a source that declares none is not assumed to be on GRCh38. A build other
    than GRCh38 is lifted, and needs a chain (`require_liftable`).
    """
    try:
        build = declared_build(row, context=f"analysis {analysis_id!r}")
    except ValueError as exc:
        raise ValueError(f"analysis {analysis_id!r}: {exc}") from exc
    if build is None:
        raise ValueError(
            f"analysis {analysis_id!r} declares no source_genome_build; "
            f"build-ragged-ssf lifts every source to {RAGGED_REFERENCE_ASSEMBLY}, and every "
            "manifest row must declare its source's build"
        )
    return build


def _read_manifest(manifest_path: str | Path, filtered_dir: str | Path) -> list[AnalyteInput]:
    """Read the build manifest into one `AnalyteInput` per analysis.

    Beyond the molecular/context columns this builder interprets (trait
    position, N, tissue/context, MHC flag), every shared-core `analyses.tsv`
    column the manifest carries is read through `PassthroughMetadata` and
    copied into the built store verbatim -- Analytical Metadata
    (``sample_size_kind``/``sample_size_scope``/``n_cases``/``n_controls``/
    ``original_effect_scale``/``original_sd_method``/
    ``ancestry_assignment_method``/``ancestry_prop_<population>``) and
    Attribution Metadata (``license``/``publication_doi``/
    ``publication_pmid``/``consortium``/``first_author``). Ragged dropped all
    of these before issue #83, silently: the manifest had the values, the
    built store did not. They stay blank when the manifest omits them, never
    inferred -- only the manifest producer knows them.

    Accepts canonical ``analyses.tsv`` column names (``sample_size``,
    ``source_file``) as well as legacy spellings (``n``, ``filtered_file``,
    ``file_path``) with canonical names winning (issue #172). When
    ``source_file``/``filtered_file`` is an absolute path, it is used as-is;
    relative paths are joined to ``filtered_dir``.
    """
    rows: list[AnalyteInput] = []
    with open(manifest_path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        fieldnames = list(reader.fieldnames or [])
        require_columns(fieldnames, manifest_path, "analysis_index")
        cols = resolve_manifest_columns(fieldnames, manifest_path)
        for r in reader:
            rows.append(_analyte_from_row(r, cols, filtered_dir, manifest_path))
    rows.sort(key=lambda a: a.analysis_index)
    # analysis_index must be a dense 0..n-1 sequence for CSR offset alignment.
    for expected, a in enumerate(rows):
        if a.analysis_index != expected:
            raise ValueError(
                f"analysis_index must be 0..n-1 in order; got {a.analysis_index} "
                f"at position {expected}"
            )
    return rows


class _Assoc(NamedTuple):
    """One usable source row, canonicalized: `z`/`eaf` are oriented to the
    stored effect allele, so both follow the same flip (ADR 0036)."""

    alid: str
    z: float
    se: float
    eaf: float | None
    #: The row's own N, NaN where it reports none (ADR 0117).
    n: float = math.nan


def _admitted_batches(
    a: AnalyteInput, gate: admission.Gate
) -> tuple[list[ReaderBatch], bool | None, str | None]:
    """One filtered file's rows that its Analysis's Admission gate keeps, in file order.

    Read by the GWAS-SSF Source Reader, oriented to A1. The gate judges them
    by the Analysis's declared INFO and MAF filters too (D2), from the
    declared score column and the file's own frequency, after the rows the
    reader dropped for a malformed identity are named (#365). With them, the reader's
    declaration of every row (`reader_declaration`; None where each row says its own), and
    the column it read each row's N from (None: none, or one the manifest excludes).
    """
    declaration = gate.rules.info.imputation_score_declaration
    reader = open_source(
        SourceSpec(
            a.analysis_id, str(a.filtered_path), GWAS_SSF_CAPABILITY, a.source_build,
            a.stored_effect_scale, sample_size=not a.sample_size_exclusion_reason,
        ),
        imputation_score_declaration=declaration,
    )
    tally = StreamTally()
    batches = list(reader.stream_batches(tally))
    gate.streamed(tally)
    kept = [_kept(batch, gate, declared=declaration is not None) for batch in batches]
    return kept, reader_declaration(reader), reader.sample_size_column


def _kept(batch: ReaderBatch, gate: admission.Gate, *, declared: bool) -> ReaderBatch:
    """One batch's rows its gate keeps: judged by position too where the Analysis's
    rules place rows (`AnalysisRules.sequence`, #410)."""
    chromosome, position = batch.sites() if gate.rules.sequence is not None else (None, None)
    return batch.take(
        gate.source_rows(
            admission.SourceRows(
                eaf=batch.eaf,
                imputation_score=batch.imputation_score if declared else None,
                imputation_status=batch.imputation_status if declared else None,
                se=batch.se,
                z=batch.z,
                keys_at=batch.keys_at,
                chromosome=chromosome,
                position=position,
            )
        )
    )


def _dedupe_per_analysis(
    batches: list[ReaderBatch], gate: admission.Gate
) -> tuple[list[_Assoc], int, int]:
    """Resolve multiple source rows canonicalizing to the same variant within
    one analysis (issue #101): rows with identical (z, se) are a harmless
    duplicate submission and collapse to one; rows that disagree are dropped
    entirely for that (analysis, variant) cell rather than silently keeping
    an arbitrary one -- GWAS-Catalog-SSF harmonised files can carry more than
    one row per source variant (multi-allelic splits, duplicate submissions),
    and when their canonicalized z-scores conflict there is no principled way
    to pick a winner from the data alone.

    The rule is Variant Routing's (`collapse_duplicates`), so every builder
    resolves a duplicate alike. Agreement is judged on `(z, se)` alone. A
    duplicate pair that agrees on the statistics but not on `eaf` is still one
    association -- the frequency is annotation, not the finding -- so the
    first row's `eaf` is kept rather than the cell being dropped over it (ADR
    0036), and its N (ADR 0117). The gate counts the
    collapsed rows and counts and logs the dropped ones.

    Returns ``(deduped_recs, n_consistent_collapsed, n_conflicting_dropped)``,
    the last two counting variants.
    """
    alid, z, se, eaf, n = _columns(batches)
    number: dict[str, int] = {}
    codes = np.fromiter(
        (number.setdefault(key, len(number)) for key in alid.tolist()),
        dtype=np.int64, count=len(alid),
    )
    found = collapse_duplicates(codes, z, se)
    gate.duplicates([str(alid[i]) for i in found.dropped.tolist()], found.collapsed)
    repeated = int(np.count_nonzero(np.bincount(codes, minlength=len(number)) > 1))
    n_conflicting = len(found.conflicting)
    kept = found.keep
    recs = [
        _Assoc(key, value, error, None if math.isnan(frequency) else frequency, size)
        for key, value, error, frequency, size in zip(
            alid[kept].tolist(), z[kept].tolist(), se[kept].tolist(), eaf[kept].tolist(),
            n[kept].tolist(), strict=True,
        )
    ]
    return recs, repeated - n_conflicting, n_conflicting


def _columns(
    batches: list[ReaderBatch],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """One Analysis's batches as ``(alid, z, se, eaf, n)`` columns, ``n`` NaN where a row
    reports none."""

    def joined(parts: list[np.ndarray], dtype: DTypeLike) -> np.ndarray:
        return np.concatenate(parts) if parts else np.empty(0, dtype=dtype)

    return (
        joined([b.alid for b in batches], object),
        joined([b.z for b in batches], np.float64),
        joined([b.se for b in batches], np.float64),
        joined([b.eaf for b in batches], np.float64),
        joined([
            np.full(len(b.z), np.nan) if b.n is None else np.asarray(b.n, np.float64)
            for b in batches
        ], np.float64),
    )


def build_ragged_from_ssf(
    manifest_path: str | Path,
    filtered_dir: str | Path,
    output_path: str | Path,
    *,
    store_id: str,
    release_id: str,
    association_coverage: AssociationCoverage | str,
    overwrite: bool = False,
    eaf_reference: str | Path | None = None,
    eaf_reference_ancestry: str | None = None,
    allow_unverified_eaf: bool = False,
    admission_record: str | Path | None = None,
    chain_file: str | Path | None = None,
    liftover_failure_threshold: float = 0.01,
    regions: str | Path | None = None,
    n_workers: int = 1,
    byte_genome: str | Path | None = None,
    dbsnp: str | Path | None = None,
) -> RaggedBuildResult:
    """Build a Ragged Observed-Only Store from filtered GWAS-SSF inputs.

    A thin orchestrator: the Staged Release's lifetime here, the six phases in
    `_build_ssf_release`. ``association_coverage`` has no default (issue #298)
    -- the same command builds a cis-eQTL release, a signals-only metabolite
    release and a genome-wide one, so the layout cannot choose it (ADR 0064).
    ``admission_record`` is Association Admission's record (#357), beside the Store.
    Every manifest row must declare its `source_genome_build`. A Ragged SSF Store
    is one build, GRCh38: a source declaring another is lifted by ``chain_file``,
    which it then requires. The build fails when the chain cannot place more than
    ``liftover_failure_threshold`` of the lifted group's sites, and when the lift
    leaves no variant (`ssf_lift`).

    Memory: a build with any non-GRCh38 source holds every Analysis's admitted
    rows until the lift has placed them; a GRCh38-only build reads one Analysis
    at a time. ``regions``, the bundle's region table, is refused whole before
    anything is built and written into the Store as `regions.tsv` (issue #430).
    ``n_workers``: sources the effect-consistency check reads at once (#510).
    A 0.4.0 build requires both ``byte_genome`` and its derived ``dbsnp`` table (ADR 0110).
    """
    with named_build(byte_genome, dbsnp) as (cpra, dbsnp_input):
        coverage = coverage_for_layout(association_coverage, PrimaryStorageLayout.RAGGED)
        table = None if regions is None else read_region_table(regions, RAGGED_REFERENCE_ASSEMBLY)
        out = Path(output_path)
        with OpenGWASDBStore.staging(out, overwrite=overwrite) as staged:
            return _build_ssf_release(
                staged, out, (manifest_path, filtered_dir),
                _SsfBuildRequest(
                    store_id=store_id, release_id=release_id, coverage=coverage,
                    eaf_reference=eaf_reference, eaf_reference_ancestry=eaf_reference_ancestry,
                    allow_unverified_eaf=allow_unverified_eaf,
                    admission_record=admission.admission_record_for(out, admission_record),
                    lift=LiftOptions(
                        None if chain_file is None else Path(chain_file), liftover_failure_threshold
                    ),
                    regions=table, n_workers=n_workers, cpra=cpra, dbsnp=dbsnp_input,
                ),
            )


@dataclass(frozen=True)
class _SsfBuildRequest:
    """The scalar configuration one SSF build's phases run under."""

    store_id: str
    release_id: str
    coverage: AssociationCoverage
    eaf_reference: str | Path | None
    eaf_reference_ancestry: str | None
    allow_unverified_eaf: bool
    admission_record: Path
    lift: LiftOptions
    #: The Release Bundle's region table, written into the Store as `regions.tsv`.
    regions: RegionTable | None = None
    #: Sources the effect-consistency check reads at once (#510).
    n_workers: int = 1
    #: A 0.4.0 build's verified Byte Genome (#517); None for a 0.3.0 build.
    cpra: CpraBuild | None = None
    dbsnp: BuildDbsnp | None = None


def _build_ssf_release(
    staged: StagedRelease,
    out: Path,
    sources: tuple[str | Path, str | Path],
    request: _SsfBuildRequest,
) -> RaggedBuildResult:
    """Phases 1-6 of an SSF build, inside one Staged Release's lifetime.

    The EAF check (issue #115) runs before anything is written, and
    `unverified` is a normal Ragged outcome, recorded per Analysis, never
    passed over.
    """
    manifest_path, filtered_dir = sources
    analytes = _read_build_manifest(manifest_path, filtered_dir, request)
    consistency = _verify_effect_consistency(manifest_path, analytes, request.n_workers)
    analytes, ingested = _read_sources(manifest_path, analytes, request)
    eaf_report = _verify_eaf_orientation(
        analytes, ingested.per_analysis, ingested.alid_variant, ingested.panel_only,
        eaf_reference=request.eaf_reference,
        eaf_reference_ancestry=request.eaf_reference_ancestry,
        allow_unverified_eaf=request.allow_unverified_eaf,
        keys_are_cpras=request.cpra is not None,
    )
    alid_to_idx, dbsnp_provenance = _build_variant_axis(
        staged, ingested.alid_variant, ingested.rsid_by_alid, ingested.source_alid_by_alid,
        dbsnp=request.dbsnp,
    )
    n_variants = len(alid_to_idx)
    sizes = _judge_sample_sizes(analytes, ingested, alid_to_idx, grid=request.cpra is not None)
    csr, encoding, eaf_scopes = _encode_ssf_csr(
        ingested.per_analysis, alid_to_idx, len(analytes), n_variants, staged.path,
        [a.se_divisor for a in analytes], sizes,
    )
    _write_indexes_and_metadata(
        staged, analytes, eaf_scopes, encoding=encoding, eaf_report=eaf_report,
        consistency=consistency, csr=csr, floors=request.cpra is not None,
        identity=ReleaseIdentity(request.store_id, request.release_id),
        flagged=sizes.flagged if request.cpra is not None else None,
        n_workers=request.n_workers,
    )
    regions = _stored_regions(staged, request)
    _write_manifest(
        staged, request.store_id, request.release_id,
        n_variants=n_variants, n_analyses=len(analytes), n_associations=csr.n_associations,
        manifest_path=str(manifest_path),
        stored_effect_scale=",".join(sorted({a.stored_effect_scale.value for a in analytes})),
        association_coverage=request.coverage,
        mhc_analyses=[a.analysis_id for a in analytes if a.mhc],
        encoding=encoding,
        eaf_orientation=eaf_report.provenance(allow_unverified=request.allow_unverified_eaf),
        lift=ingested.lift,
        regions=regions,
        cpra=None if request.cpra is None else request.cpra.declared(ingested.admission),
        dbsnp=dbsnp_provenance,
        sample_size=sizes.provenance,
    )
    return _finalise_result(
        out, n_variants, len(analytes), csr.n_associations, request.coverage
    )


def _stored_regions(staged: StagedRelease, request: _SsfBuildRequest) -> RegionsEntry | None:
    """Write the Release Bundle's region table into the Store, where it has one."""
    if request.regions is None:
        return None
    print("Writing regions.tsv...")
    return store_regions(staged.path, request.regions)


def _read_build_manifest(
    manifest_path: str | Path, filtered_dir: str | Path, request: _SsfBuildRequest
) -> list[AnalyteInput]:
    """Phase 1: the manifest, refused if its lift cannot be done or its region table
    names another Analysis, before a source is read."""
    analytes = _read_manifest(manifest_path, filtered_dir)
    require_liftable([(a.analysis_id, a.source_build) for a in analytes], request.lift.chain_file)
    if request.regions is not None:
        check_region_table(request.regions, (a.analysis_id for a in analytes))
    print(f"Manifest: {len(analytes)} analyses")
    return analytes


def _read_sources(
    manifest_path: str | Path, analytes: list[AnalyteInput], request: _SsfBuildRequest
) -> tuple[list[AnalyteInput], _Ingested]:
    """Phase 3: every source read through Association Admission, after the check."""
    record = admission.AdmissionRecord.open(
        request.admission_record,
        [a.analysis_id for a in analytes],
        command="build-ragged-ssf",
    )
    rules = declared_rules(manifest_path, {a.analysis_id: GWAS_SSF_CAPABILITY for a in analytes})
    return _ingest_with_trait_positions(analytes, record, rules, request)


def _ingest_with_trait_positions(
    analytes: list[AnalyteInput],
    record: admission.AdmissionRecord,
    rules: Mapping[str, admission.AnalysisRules],
    request: _SsfBuildRequest,
) -> tuple[list[AnalyteInput], _Ingested]:
    """Lift the Trait positions (#433), then ingest the sources."""
    analytes, trait_lift = _lifted_trait_positions(analytes, request)
    trait_positions.write_unlifted(trait_lift, record.directory)
    return analytes, _ingest_ssf_sources(analytes, record, rules, request)


def _lifted_trait_positions(
    analytes: list[AnalyteInput], request: _SsfBuildRequest
) -> tuple[list[AnalyteInput], trait_positions.LiftedTraitPositions | None]:
    """Each lifted source's Trait position, in the Store's assembly (issue #433).

    A manifest row declares its Trait position in its source's build, as its
    variants are. For an Analysis whose source is lifted, the position goes
    through the same lift (`lift_trait_positions`); one that does not lift
    leaves the Analysis with no Trait position. A GRCh38 row is untouched.
    """
    declared = [
        (a.analysis_id, a.trait_chr or "", a.trait_bp)
        for a in analytes
        if a.source_build != STORE_BUILD and a.trait_bp is not None
    ]
    if not declared:
        return analytes, None
    lifted = trait_positions.lift_trait_positions(
        declared,
        chain_file=request.lift.chain_file,
        failure_threshold=request.lift.failure_threshold,
    )
    lifted.report()
    return [_with_trait_position(a, lifted) for a in analytes], lifted


def _with_trait_position(
    a: AnalyteInput, lifted: trait_positions.LiftedTraitPositions
) -> AnalyteInput:
    """``a`` with the Trait position the lift gave it, or none if it did not lift."""
    if a.source_build == STORE_BUILD or a.trait_bp is None:
        return a
    chromosome, bp = lifted.positions.get(a.analysis_id, (None, None))
    return replace(a, trait_chr=chromosome, trait_bp=bp)


def _finalise_result(
    out: Path,
    n_variants: int,
    n_analyses: int,
    n_associations: int,
    association_coverage: AssociationCoverage,
) -> RaggedBuildResult:
    """Build the result record and print the completion summary it carries."""
    result = RaggedBuildResult(out, n_variants, n_analyses, n_associations, association_coverage)
    print(
        f"Build complete: {result.n_variants:,} variants, "
        f"{result.n_analyses:,} analyses, {result.n_associations:,} associations"
    )
    return result


@dataclass(frozen=True)
class _Ingested:
    """What reading every source gives the build: each Analysis's associations,
    the variants they reach, those variants' rsids, and the lift's record when
    a source was lifted."""

    per_analysis: list[list[_Assoc]]
    alid_variant: dict[str, CanonicalVariant]
    rsid_by_alid: dict[str, str]
    lift: dict[str, object] | None = None
    #: Each variant's `source_alid` (`_Harvest.origin`), or a 0.4.0 one's `source_cpra`.
    source_alid_by_alid: dict[str, str | None] = field(default_factory=dict)
    #: The Admission Record's counts by Analysis, which a 0.4.0 manifest restates (#517).
    admission: Mapping[str, admission.AdmissionCounts] = field(default_factory=dict)
    #: The column each Analysis's reader read N from, in Manifest Row order (ADR 0117).
    sample_size_columns: list[str | None] = field(default_factory=list)
    #: The variants only panel Analyses' admitted rows reach (`_PanelOnly`, ADR 0123).
    panel_only: set[str] = field(default_factory=set)


def _ingest_ssf_sources(
    analytes: list[AnalyteInput],
    record: admission.AdmissionRecord,
    rules: Mapping[str, admission.AnalysisRules],
    request: _SsfBuildRequest,
) -> _Ingested:
    """Read every filtered source and resolve each analysis's associations.

    One pass per analysis: canonicalise each source row, admit it through the
    Analysis's gate, deduplicate rows that canonicalise to the same variant
    (issue #101), and collect the global canonical-variant set plus each
    variant's rsid, after comparing its spellings' names (`_Harvest`). The
    printed per-analysis count is the fail-loud record of what survived: a row
    Admission drops never reaches this point and is in ``record``, and a
    conflicting duplicate pair is dropped for that cell entirely rather than
    one of them silently kept.

    A build whose sources are all on GRCh38 streams, one Analysis at a time. A
    build with a source to lift holds every Analysis's admitted rows until the
    lift has placed their sites together (`_ingest_lifted`).
    """
    settled = None if request.cpra is None else _Settling(
        HeldSettlement(request.cpra.genome, lift_rsid_check(request.dbsnp))
    )
    if any(a.source_build != STORE_BUILD for a in analytes):
        return _ingest_lifted(analytes, record, rules, request.lift, settled)
    per_analysis: list[list[_Assoc]] = []
    columns: list[str | None] = []
    harvest = _Harvest()
    found = harvest if settled is None else settled.harvest
    panel_only = _PanelOnly(found.alid_variant)
    for rank, a in enumerate(analytes):
        with record.gate(rules[a.analysis_id].judging_positions_on(a.source_build)) as gate:
            batches, every_row, column = _admitted_batches(a, gate)
            columns.append(column)
            before = len(found.alid_variant)
            if settled is not None:
                batches = settled.placed(batches, every_row, HeldRows([]), gate, rank)
            else:
                for batch in batches:
                    harvest.add(batch)
            panel_only.harvested(a, before, batches)
            recs, n_consistent, n_conflicting = _dedupe_per_analysis(batches, gate)
        per_analysis.append(recs)
        _print_ingest_summary(a, recs, n_consistent, n_conflicting)
    counts = record.finish().counts
    return _Ingested(
        per_analysis, found.alid_variant, found.names(), source_alid_by_alid=found.origin,
        admission=counts, sample_size_columns=columns, panel_only=panel_only.keys,
    )


@dataclass
class _PanelOnly:
    """The variants only panel Analyses' admitted rows reach, noted as the harvest
    registers them (ADR 0123).

    The orientation sample is drawn from the variants the checked Analyses' admitted rows
    reach, before deduplication drops a conflicting pair's variant from an Analysis's
    records, so an Analysis is sampled alike whatever panel Analyses are beside it. A
    variant a panel Analysis registers is noted, and dropped again once an ordinary
    Analysis's row reaches it. A build with no panel Analysis notes nothing and pays
    nothing; a mixed one pays one set difference per ordinary batch read after a panel
    Analysis, in C, and no pass over records.
    """

    #: The harvest's variants, registered in the order rows first reach them.
    alid_variant: dict[str, CanonicalVariant]
    keys: set[str] = field(default_factory=set)

    def harvested(self, a: AnalyteInput, before: int, batches: Iterable[ReaderBatch]) -> None:
        """Note what Analysis ``a``'s harvested ``batches`` reach; ``before`` is how many
        variants the harvest held before them."""
        if a.metadata.eaf_source == EafSource.REFERENCE_PANEL.value:
            fresh = len(self.alid_variant) - before
            self.keys.update(islice(reversed(self.alid_variant), fresh))
        elif self.keys:
            for batch in batches:
                self.keys.difference_update(batch.alid.tolist())


@dataclass
class _Settling:
    """A 0.4.0 build's settlement of its admitted rows (`cpra_rows.on_cpras`), and the
    CPRAs they reach (`CpraHarvest`)."""

    settlement: HeldSettlement
    harvest: CpraHarvest = field(default_factory=CpraHarvest)

    def placed(
        self,
        batches: list[ReaderBatch],
        every_row: bool | None,
        how: HeldRows,
        gate: admission.Gate,
        rank: int,
        sources: list[np.ndarray] | None = None,
    ) -> list[ReaderBatch]:
        """``batches``, rows on GRCh38, settled: each row that forms no CPRA dropped by
        ``gate``, the rest keyed by CPRA and signed for ALT. ``how`` says how they reached
        GRCh38, and ``sources`` holds a lifted batch's source ALIDs, its sites' own."""
        label = f"Analysis {gate.rules.analysis_id}'s reader"
        held = [
            replace(how, sites=source_sites(
                batch if sources is None else replace(batch, alid=sources[at])
            ))
            for at, batch in enumerate(batches)
        ]
        declared = [batch.declarations(every_row, label) for batch in batches]
        settled = settle_batches(
            batches, held, declared, self.settlement, gate.rules.analysis_id
        )
        out = []
        for batch, one, rows_settled in zip(batches, held, settled, strict=True):
            rows = on_cpras(batch, one, rows_settled, gate)
            self.harvest.add(rows, one, rank)
            out.append(rows.batch)
        return out


def _ingest_lifted(
    analytes: list[AnalyteInput],
    record: admission.AdmissionRecord,
    rules: Mapping[str, admission.AnalysisRules],
    options: LiftOptions,
    settled: _Settling | None = None,
) -> _Ingested:
    """`_ingest_ssf_sources` for a build with a source on another build.

    Every Analysis's gate stays open until the lift has placed the admitted
    sites of all of them: a site's failure rate is the lifted group's, and a
    Routing Key both builds declare is dropped from the Analyses of each, so
    neither can be settled one Analysis at a time. Every Analysis's rows are
    held until then, and are harvested after, in Manifest Row order, so a
    variant's rsid is the one it would have had were every source on GRCh38. A 0.4.0
    build (``settled``) lifts an indel by its span and settles the placed rows (#517).
    """
    with ExitStack() as stack:
        gates = [
            stack.enter_context(record.gate(rules[a.analysis_id].judging_positions_on(a.source_build)))
            for a in analytes
        ]
        held, every_row, columns = _read_held(analytes, gates)
        lifted = [a.source_build != STORE_BUILD for a in analytes]
        placement = place_held_sources(
            list(zip(lifted, held, strict=True)), options,
            _targets(settled, every_row, [a.analysis_id for a in analytes]),
        )
        harvest = _Harvest()
        found: _Harvest | CpraHarvest = harvest if settled is None else settled.harvest
        panel_only = _PanelOnly(found.alid_variant)
        per_analysis: list[list[_Assoc]] = []
        for index, (a, gate) in enumerate(zip(analytes, gates, strict=True)):
            batches, held[index] = held[index], []
            into = _harvest_for(harvest, settled, every_row[index], index)
            before = len(found.alid_variant)
            batches = _place_analysis(batches, lifted[index], placement, gate, into)
            panel_only.harvested(a, before, batches)
            recs, n_consistent, n_conflicting = _dedupe_per_analysis(batches, gate)
            per_analysis.append(recs)
            _print_ingest_summary(a, recs, n_consistent, n_conflicting)
    summary = record.finish()
    record.write_lift_collisions(placement.collisions.sources, cpra_keys=settled is not None)
    if not found.alid_variant:
        raise ValueError(_nothing_placed(summary))
    return _Ingested(
        per_analysis, found.alid_variant, found.names(),
        placement.provenance(options.chain_file), found.origin, summary.counts, columns,
        panel_only.keys,
    )


def _read_held(
    analytes: list[AnalyteInput], gates: list[admission.Gate]
) -> tuple[list[list[ReaderBatch]], list[bool | None], list[str | None]]:
    """Each Analysis's admitted batches, its reader's declaration of every row, and the
    column it read N from."""
    read = [_admitted_batches(a, g) for a, g in zip(analytes, gates, strict=True)]
    return [one[0] for one in read], [one[1] for one in read], [one[2] for one in read]


def _targets(
    settled: _Settling | None, every_row: list[bool | None], analyses: list[str]
) -> CpraTargets | None:
    """What a 0.4.0 lift settles its collisions against; None for a 0.3.0 build."""
    return None if settled is None else CpraTargets(settled.settlement, every_row, analyses)


def _harvest_for(
    harvest: _Harvest, settled: _Settling | None, every_row: bool | None, rank: int
) -> _Harvest | _SettledAnalysis:
    """Where one Analysis's placed rows go: the 0.3 harvest, or a 0.4.0 build's settlement."""
    return harvest if settled is None else _SettledAnalysis(settled, every_row, rank)


@dataclass(frozen=True)
class _SettledAnalysis:
    """One Analysis of a lifted 0.4.0 build, as `_place_analysis` settles its rows: the
    build's settlement, its reader's declaration of every row, and its manifest rank."""

    settled: _Settling
    every_row: bool | None
    rank: int

    def kept(
        self, placed: list[PlacedBatch], lifted: bool, placement: SitePlacement,
        gate: admission.Gate,
    ) -> list[ReaderBatch]:
        """The Analysis's placed rows that form a CPRA, settled (`_Settling.placed`)."""
        how = HeldRows([], lifted=lifted, reoriented=placement.reoriented if lifted else ())
        return self.settled.placed(
            [one.batch for one in placed], self.every_row, how, gate, self.rank,
            [one.source_alid for one in placed],
        )


def _nothing_placed(summary: admission.AdmissionSummary) -> str:
    """The refusal of a lift that left no variant for the Store, naming each Analysis's drops."""
    reasons = (
        admission.Reason.LIFT_UNMAPPED,
        admission.Reason.LIFT_AMBIGUOUS,
        admission.Reason.LIFT_OFF_PRIMARY,
        admission.Reason.IN_ASSEMBLY_GAP,
        admission.Reason.PAST_CONTIG_END,
        admission.Reason.LIFT_COLLISION,
    )
    per_analysis = "; ".join(
        f"analysis {analysis_id!r}: "
        + ", ".join(f"{counts.dropped.get(reason, 0)} {reason}" for reason in reasons)
        for analysis_id, counts in summary.counts.items()
    )
    return (
        "build-ragged-ssf: the lift placed no variant, so the Store would hold none "
        f"({per_analysis}); the Admission record names every dropped row"
    )


def _place_analysis(
    batches: list[ReaderBatch],
    lifted: bool,
    placement: SitePlacement,
    gate: admission.Gate,
    harvest: _Harvest | _SettledAnalysis,
) -> list[ReaderBatch]:
    """One Analysis's admitted rows on GRCh38, harvested, for its caller to deduplicate:
    the lift's drops counted in its gate; on a 0.4.0 build (`_SettledAnalysis`) settled to
    CPRAs first."""
    placed = [place_batch(batch, lifted, placement) for batch in batches]
    for one in placed:
        _count_lift_drops(one, gate)
    if isinstance(harvest, _SettledAnalysis):
        return harvest.kept(placed, lifted, placement, gate)
    for one in placed:
        if lifted:
            harvest.add_lifted(one.batch, one.source_alid)
        else:
            harvest.add(one.batch)
    return [one.batch for one in placed]


def _count_lift_drops(one: PlacedBatch, gate: admission.Gate) -> None:
    """Drop, in ``gate``, each row the lift could not place, under its reason."""
    gate.unplaced(admission.Reason.LIFT_UNMAPPED, one.unmapped)
    gate.unplaced(admission.Reason.LIFT_AMBIGUOUS, one.ambiguous)
    for reason, keys in one.away.items():
        gate.unplaced(admission.Reason(reason), keys)
    gate.unplaced(admission.Reason.LIFT_COLLISION, one.collided)


#: What the harvest's refusal calls this build (ADR 0066).
HARVEST_LABEL = "Ragged SSF build"


@dataclass
class _Harvest:
    """The variants a build's admitted rows reach, and the names they carry.

    Rows are added in Manifest Row order and file order. Each row is read
    with the GWAS-SSF reader's rsid rule: `rsid`, else `variant_id`,
    whichever is an rs identifier.

    - ``alid_variant``: each variant, registered at its first admitted row.
    - ``named``: each raw site's first non-empty rsid, in the order sites are
      first named. A site is its ALID and its alleles as the source spells
      them, as Pass 1's union keeps a site, so `names` can compare a site's
      spellings.
    - ``unnamed``: the sites whose admitted rows have named nothing so far.
    - ``placed``: a lifted source's named sites, each with its variant on GRCh38.
      A lifted site is the source's own coordinate (`add_lifted`), so its name is
      compared with the names of its own spellings, as Pass 1's union does.

    The cost is kept to what the first-seen check before #379 paid
    (OGS-00006 admits 58M rows for 12M sites):
    - A row of a site already named costs one lookup.
    - The ALID holds the site's chromosome and position, so it is split once
      per variant here and once per site at naming, not once per row.
    - A site is keyed as one string, ``alid<TAB>ref<TAB>alt``. A map of
      strings holds nothing the cyclic garbage collector tracks, so it adds
      nothing to each of the build's collections. Tuple keys added 12M
      entries to every collection. A source allele holding a TAB would make
      two spellings one key, so `names` refuses it.
    """

    alid_variant: dict[str, CanonicalVariant] = field(default_factory=dict)
    named: dict[str, str] = field(default_factory=dict)
    unnamed: set[str] = field(default_factory=set)
    #: A lifted source's named sites: each one's variant on GRCh38. A GRCh38
    #: site is its own, so only a lifted one is held here.
    placed: dict[str, str] = field(default_factory=dict)
    #: Each variant's `source_alid`: the ALID its rows' source spelt, itself where the source
    #: is on GRCh38. Rows of one variant that name different origins make it `None`, never a
    #: guess (the routing's rule, #85).
    origin: dict[str, str | None] = field(default_factory=dict)

    def add_lifted(self, batch: ReaderBatch, source_alid: np.ndarray) -> None:
        """`add` for a lifted source's rows.

        ``batch`` holds the rows on GRCh38 and ``source_alid`` each one's ALID as
        its source spelt it. A site is the source's own coordinate and alleles, as
        Pass 1's union keeps it, so a lifted site's name is compared with its
        spellings and never with a GRCh38 site's of another coordinate.
        """
        alid_variant = self.alid_variant
        for source, target, ref, alt, rsid in zip(
            source_alid.tolist(), batch.alid.tolist(), batch.ref.tolist(), batch.alt.tolist(),
            batch.rsid.tolist(), strict=True,
        ):
            note_origin(self.origin, target, source)
            if target not in alid_variant:
                chromosome, position, a1, a2 = target.split(":")
                alid_variant[target] = CanonicalVariant(chromosome, int(position), a1, a2)
            self._note(f"{source}\t{ref}\t{alt}", rsid, target)

    def _note(self, site: str, rsid: str, target: str) -> None:
        """Record one lifted row's site: named by its rsid, else awaiting one."""
        if site in self.named:
            return
        if rsid:
            self.unnamed.discard(site)
            self.named[site] = rsid
            self.placed[site] = target
        else:
            self.unnamed.add(site)

    def add(self, batch: ReaderBatch) -> None:
        """Register each of ``batch``'s rows, a batch of admitted rows."""
        alid_variant, named, unnamed = self.alid_variant, self.named, self.unnamed
        for alid, ref, alt, rsid in zip(
            batch.alid.tolist(), batch.ref.tolist(), batch.alt.tolist(), batch.rsid.tolist(),
            strict=True,
        ):
            note_origin(self.origin, alid, alid)
            site = f"{alid}\t{ref}\t{alt}"
            if site in named:
                continue
            if site in unnamed:
                if rsid:
                    unnamed.discard(site)
                    named[site] = rsid
                continue
            if alid not in alid_variant:
                chromosome, position, a1, a2 = alid.split(":")
                alid_variant[alid] = CanonicalVariant(chromosome, int(position), a1, a2)
            if rsid:
                named[site] = rsid
            else:
                unnamed.add(site)

    def names(self) -> dict[str, str]:
        """Each variant's rsid, after comparing the names a site's spellings carry.

        The harvest goes through `union_names`, the test every harvest applies
        (ADR 0066, #379). `build-ragged-ssf` has no `--on-rsid-conflict`, so a
        Routing Key its sources name two ways is refused, naming both names.
        Otherwise a variant takes the first non-empty rsid among its admitted
        rows, as spec §4 says, whichever spelling carries it (#400).
        """
        alid_variant = self.alid_variant
        # The ALIDs the names are keyed by are the registered ones, not the
        # copies a key's split makes. Copies made here would outlive the
        # naming in the build's variant table and pin the memory freed around
        # them: on OGS-00006 that kept the peak 2 GB higher.
        registered = {alid: alid for alid in alid_variant}
        rsid_by_site: dict[SourceKey, str] = {}
        site_alid: dict[SourceKey, str] = {}
        for key, rsid in self.named.items():
            fields = key.split("\t")
            if len(fields) != 3:
                # Checked here, once per named site, not on every row added.
                raise ValueError(
                    f"{HARVEST_LABEL}: a source allele of {fields[0]} holds a TAB, which "
                    "the build's site key cannot tell apart from another spelling"
                )
            alid, ref, alt = fields
            target = self.placed.get(key)
            if target is None:
                variant = alid_variant[alid]
                chromosome, position = variant.chromosome, variant.position
                target = alid
            else:
                chromosome, position_text, _a1, _a2 = alid.split(":")
                position = int(position_text)
            site = (chromosome, position, ref, alt)
            rsid_by_site[site] = rsid
            site_alid[site] = registered[target]
        del registered
        return union_names(
            rsid_by_site, site_alid, policy=RsidConflictPolicy.REFUSE, label=HARVEST_LABEL
        ).rsid_by_alid


def _print_ingest_summary(
    a: AnalyteInput, recs: list[_Assoc], n_consistent: int, n_conflicting: int
) -> None:
    """Print one analysis's per-file ingest count, collapsed or dropped rows loud."""
    msg = f"  {a.analysis_label or a.analysis_id}: {len(recs):,} associations"
    if n_consistent or n_conflicting:
        msg += (
            f" ({n_consistent} duplicate variant(s) collapsed, "
            f"{n_conflicting} conflicting duplicate(s) dropped)"
        )
    print(msg)


def _verify_effect_consistency(
    manifest_path: str | Path, analytes: list[AnalyteInput], n_workers: int
) -> EffectConsistencyReport:
    """Phase 2: check each Analysis's stored z against its source's own p-value (#510,
    ADR 0069).

    Each filtered file's first rows are read by the check itself, `n_workers` at a
    time, through the resolver's projection and the Analysis's own declared INFO and
    MAF rules, before the ingest reads a source. The check compares each row with
    itself, so a source on another build is read as it is, unlifted.
    """
    rules = declared_rules(manifest_path, {a.analysis_id: GWAS_SSF_CAPABILITY for a in analytes})
    declared = declared_p_value_tests(manifest_path)
    return verify_effect_consistency(
        [
            ConsistencySource(
                SourceSpec(
                    a.analysis_id, str(a.filtered_path), GWAS_SSF_CAPABILITY, a.source_build,
                    a.stored_effect_scale,
                ),
                rules[a.analysis_id],
                declared.get(a.analysis_id),
            )
            for a in analytes
        ],
        n_workers=n_workers,
    )


def _verify_eaf_orientation(
    analytes: list[AnalyteInput],
    per_analysis: list[list[_Assoc]],
    alid_variant: dict[str, CanonicalVariant],
    panel_only: set[str],
    *,
    eaf_reference: str | Path | None,
    eaf_reference_ancestry: str | None,
    allow_unverified_eaf: bool,
    keys_are_cpras: bool = False,
) -> EafOrientationReport:
    """Check every analysis's A1-oriented EAF before anything is written; a 0.4.0
    build's (``keys_are_cpras``) ALT-oriented, by CPRA (`load_check_reference`, §9.1).

    Each Analysis's stored-frequency observations are correlated against the
    reference, or -- with no reference and three or more Analyses -- against
    the consensus of the others, and a build whose frequencies are
    anti-correlated is refused (issue #115). `select_sites` samples each
    Analysis over its own variants and the observations only ever carry the
    sampled `wanted_sites`, so the check compares what the store will read
    back, over the sites the report records. A variant only panel Analyses reach
    (``panel_only``) is left out of the sample: no checked Analysis could use its place
    (ADR 0123). A panel Analysis's records are not visited at all: it is never checked.
    """
    panel = {
        a.analysis_id for a in analytes
        if a.metadata.eaf_source == EafSource.REFERENCE_PANEL.value
    }
    eaf_sites = _sample_sites(alid_variant, panel_only)
    wanted_sites = set(eaf_sites)
    reference = (
        None
        if eaf_reference is None
        else load_check_reference(
            eaf_reference, eaf_sites, ancestry=eaf_reference_ancestry,
            keys_are_cpras=keys_are_cpras,
        )
    )
    report = check_eaf_orientation(
        _orientation_observations(analytes, per_analysis, panel, wanted_sites),
        reference=reference,
        n_sites=len(eaf_sites),
        panel_frequencies=panel,
        # The panel gives each row it admits a frequency, so one with rows stores one.
        panel_stores={
            a.analysis_id for a, recs in zip(analytes, per_analysis, strict=True)
            if a.analysis_id in panel and recs
        },
    )
    enforce_eaf_orientation(report, allow_unverified=allow_unverified_eaf)
    return report


def _orientation_observations(
    analytes: list[AnalyteInput],
    per_analysis: list[list[_Assoc]],
    panel: set[str],
    wanted_sites: set[str],
) -> dict[str, dict[str, float]]:
    """Each checked Analysis's A1-oriented EAF at the sampled sites; a panel Analysis's
    records are not visited."""
    return {
        a.analysis_id: {} if a.analysis_id in panel else {
            r.alid: r.eaf for r in recs if r.eaf is not None and r.alid in wanted_sites
        }
        for a, recs in zip(analytes, per_analysis, strict=True)
    }


def _sample_sites(alid_variant: dict[str, CanonicalVariant], panel_only: set[str]) -> list[str]:
    """`select_sites` over the variants the build's admitted rows reach, less those only
    panel Analyses reach; with none, over the harvest's keys as they stand."""
    if not panel_only:
        return select_sites(alid_variant.keys())
    return select_sites(k for k in alid_variant if k not in panel_only)


def _build_variant_axis(
    staged: StagedRelease,
    alid_variant: dict[str, CanonicalVariant],
    rsid_by_alid: dict[str, str],
    source_alid_by_alid: dict[str, str | None],
    *,
    dbsnp: BuildDbsnp | None = None,
) -> tuple[dict[str, int], dict[str, Any] | None]:
    """Sort the unique canonical variants into the axis and index the store.

    No `analyses` table (ADR 0034, issue #69): analyses.tsv is the sole
    source of truth for Analytical Metadata. No `index.sqlite` either: from
    0.3.0 only a Reference-Completed release carries one, which completion
    creates to hold `completion_quality` (ADR 0102, #471).
    """
    # A 0.4.0 axis is in spec §4.0's order, REF and ALT after the position.
    variants = sorted(
        alid_variant.values(),
        key=(lambda v: alid_sort_key(v.alid)) if dbsnp is not None
        else (lambda v: (chromosome_sort_key(v.chromosome), v.position)),
    )
    alid_to_idx = {v.alid: i for i, v in enumerate(variants)}
    print(f"Canonical variants: {len(variants):,}")
    dbsnp_provenance = write_variant_axis(
        staged.path, variants, rsid_by_alid, [source_alid_by_alid.get(v.alid) for v in variants],
        series=CPRA_AXIS if dbsnp is not None else ALID_AXIS,
        dbsnp=dbsnp,
    )
    return alid_to_idx, dbsnp_provenance


def _judge_sample_sizes(
    analytes: list[AnalyteInput],
    ingested: _Ingested,
    alid_to_idx: Mapping[str, int],
    *,
    grid: bool,
) -> SampleSizeJudgement:
    """Which Analyses keep their per-variant N, by the rules every builder applies (the
    model's `judge_sample_sizes`, ADR 0117), judged on each Analysis's stored rows by
    variant index: their whole counts, sorted by variant index as the CSR stores them,
    and the provenance block. An N below 1 stops the build, naming the row's variant.
    Only a 0.4.0 release (``grid``) keeps N: a 0.3-series build is refused where an
    Analysis's N varies, rather than dropping it, and otherwise keeps none."""
    stored = _stored_sample_sizes(ingested.per_analysis, alid_to_idx)
    if not grid:
        refuse_unkept(
            [index for index, (sizes,) in stored.items() if varies(sizes.n)],
            [a.analysis_id for a in analytes],
            "only a 0.4.0 release stores (ADR 0117); build with --byte-genome and --dbsnp",
        )
        return SampleSizeJudgement((), {}, {}, None)
    names = [""] * len(alid_to_idx)
    for key, at in alid_to_idx.items():
        names[at] = key
    sources = {
        a.analysis_id: SampleSizeSource(
            str(a.filtered_path), column, a.sample_size_exclusion_reason
        )
        for a, column in zip(analytes, ingested.sample_size_columns, strict=True)
    }
    return judge_sample_sizes(stored, analytes, sources, (names,))


def _stored_sample_sizes(
    per_analysis: list[list[_Assoc]], alid_to_idx: Mapping[str, int]
) -> dict[int, tuple[StoredSampleSizes]]:
    """Each Analysis's stored rows' N by variant index, for one whose rows report any."""
    stored: dict[int, tuple[StoredSampleSizes]] = {}
    for index, recs in enumerate(per_analysis):
        n = np.fromiter((r.n for r in recs), np.float64, len(recs))
        if bool(np.isnan(n).all()):
            continue
        rows = np.fromiter((alid_to_idx[r.alid] for r in recs), np.int64, len(recs))
        stored[index] = (StoredSampleSizes.sorted(rows, n),)
    return stored


def _encode_ssf_csr(
    per_analysis: list[list[_Assoc]],
    alid_to_idx: dict[str, int],
    n_analyses: int,
    n_variants: int,
    output: Path,
    se_divisors: list[float],
    sizes: SampleSizeJudgement,
) -> tuple[RaggedCSRWriter, StoreEncoding, list[str]]:
    """Stream every analysis's associations into the CSR and flush.

    ``sizes`` holds the whole N of each Analysis that keeps them (`_judge_sample_sizes`),
    in variant index order: the plan then declares the `n` plane, and every other
    Analysis's cells hold the missing code. Keeping N does not change how SE is coded
    (ADR 0117 lifted ADR 0067 §4), so the plane is added to the plan the SEs decided.

    ``se_divisors`` is each Analysis's phenotype SD, in Manifest Row order
    (issue #18, #366): its SEs are divided by it as they reach the writer, where
    `storable` judges them, as every other builder divides theirs.

    An analysis that ends up empty -- a source whose every row was unusable,
    or whose rows all resolved to conflicting duplicates (issue #101) --
    still occupies its CSR slot and declares `eaf_scope=absent`; skipping it
    would shift every later analysis's associations onto the wrong analysis.
    Returns the writer (for the association count), the one encoding plan the
    build flushed under, and each analysis's EAF scope for analyses.tsv.
    """
    csr = RaggedCSRWriter(n_variants)
    eaf_scopes: list[str] = []
    for index, (recs, se_divisor) in enumerate(
        zip(per_analysis, se_divisors, strict=True)
    ):
        if not recs:
            _add_empty_analysis(csr, se_divisor)
            eaf_scopes.append(EafScope.ABSENT.value)
            continue
        n = sizes.whole[index][0] if index in sizes.whole else None
        eaf_scopes.append(
            _add_ssf_associations(csr, recs, alid_to_idx, index, se_divisor, n)
        )
    eaf_measurements = csr.eaf_measurements()
    preliminary = StoreEncoding.decide(
        EncodingMeasurements(n_analyses=n_analyses, eaf=eaf_measurements)
    )
    encoding = StoreEncoding.decide(
        EncodingMeasurements(
            n_analyses=n_analyses,
            eaf=eaf_measurements,
            se=csr.se_measurements(preliminary),
        )
    )
    if sizes.flagged:
        encoding = replace(encoding, n=NEncoding())
    csr.flush(output, encoding)
    build_variant_index(output, n_axis=n_variants)
    return csr, encoding, eaf_scopes


def _add_empty_analysis(csr: RaggedCSRWriter, se_divisor: float) -> None:
    """An analysis with no associations still occupies its CSR slot, under its
    own phenotype SD like any other: a source builder never says `APPLIED`."""
    csr.add_analysis(
        np.empty(0, np.int32), np.empty(0, np.float32), np.empty(0, np.float32),
        phenotype_sd=PhenotypeSd.dividing_by(se_divisor),
    )


def _add_ssf_associations(
    csr: RaggedCSRWriter,
    recs: list[_Assoc],
    alid_to_idx: dict[str, int],
    index: int,
    se_divisor: float,
    n: np.ndarray | None = None,
) -> str:
    """Append one non-empty analysis, sorted by variant_index, with ``n``, its whole N
    already in that order, for an Analysis that keeps them.

    ``se_divisor`` is the Analysis's phenotype SD. The writer's `storable`
    divides every SE by it, as it does every builder's (issue #18, #366, ADR
    0084); `z` is scale-free and is stored as the source gave it.

    Returns the EAF scope the analysis's own rows earned: association when
    any row carries a frequency (rows without one contribute NaN, ADR 0036),
    absent when none do.
    """
    vi = np.fromiter((alid_to_idx[r.alid] for r in recs), dtype=np.int32, count=len(recs))
    z_arr = np.fromiter((r.z for r in recs), dtype=np.float32, count=len(recs))
    se_arr = np.fromiter((r.se for r in recs), dtype=np.float32, count=len(recs))
    eaf_arr = np.fromiter(
        (np.nan if r.eaf is None else r.eaf for r in recs), dtype=np.float32, count=len(recs)
    )
    where = f"build-ragged-ssf, analysis_index {index}"
    order = np.argsort(vi, kind="stable")
    has_eaf = bool(np.isfinite(eaf_arr).any())
    csr.add_analysis(
        vi[order], z_arr[order], se_arr[order], eaf=eaf_arr[order] if has_eaf else None,
        n=n, where=where, phenotype_sd=PhenotypeSd.dividing_by(se_divisor),
    )
    return EafScope.ASSOCIATION.value if has_eaf else EafScope.ABSENT.value


def _write_indexes_and_metadata(
    staged: StagedRelease,
    analytes: list[AnalyteInput],
    eaf_scopes: list[str],
    *,
    encoding: StoreEncoding,
    eaf_report: EafOrientationReport,
    consistency: EffectConsistencyReport,
    csr: RaggedCSRWriter,
    identity: ReleaseIdentity,
    floors: bool = False,
    flagged: Sequence[int] | None = None,
    n_workers: int = 1,
) -> None:
    """Build the top-hit index and write analyses.tsv from the manifest.

    The shared-core metadata columns arrive as one PassthroughMetadata per
    analysis and are copied verbatim (issue #83); the orientation evidence
    each analysis earned in Phase 2 is stamped onto its row with its
    effect-consistency evidence (#510), the hit counts
    are added from the just-built index, and `csr` counts what it left out of
    each (issue #338). A 0.4.0 build (``floors``) records each Analysis's Observed MAF
    Floor from the sequence it wrote (#568), and each Analysis's `sample_size_scope` from
    the Analyses ``flagged`` as keeping a per-variant N (ADR 0117).
    """
    build_ragged_top_hit_indexes(staged.path, encoding=encoding, identity=identity)

    print("Writing analyses.tsv...")
    analyses = [
        molecular_analysis(
            a.analysis_id,
            analysis_label=a.analysis_label,
            trait_ontology_id=a.trait_ontology_id,
            trait_ontology_label=a.trait_ontology_label,
            tissue=a.tissue,
            context=a.context,
            trait_chr=a.trait_chr,
            trait_bp=a.trait_bp,
            n=a.n,
            stored_effect_scale=a.stored_effect_scale.value,
            assigned_ancestry=a.assigned_ancestry,
            original_sd=a.original_sd,
            metadata=a.metadata,
            eaf_scope=eaf_scope,
        )
        for a, eaf_scope in zip(analytes, eaf_scopes, strict=True)
    ]
    if floors:
        analyses = with_sequence_floors(staged.path, analyses, encoding, identity, n_workers)
    if flagged is not None:
        analyses = with_sample_size_scopes(analyses, flagged)
    write_analysis_records(
        staged.path / "analyses.tsv",
        csr.counted(
            add_hit_counts(
                staged.path,
                apply_build_evidence(analyses, eaf_report, consistency),
            )
        ),
    )



def _write_manifest(
    staged: StagedRelease,
    store_id: str,
    release_id: str,
    *,
    n_variants: int,
    n_analyses: int,
    n_associations: int,
    manifest_path: str,
    stored_effect_scale: str,
    association_coverage: AssociationCoverage,
    mhc_analyses: list[str],
    encoding: StoreEncoding,
    eaf_orientation: dict[str, Any] | None = None,
    lift: dict[str, object] | None = None,
    regions: RegionsEntry | None = None,
    cpra: CpraDeclarations | None = None,
    dbsnp: dict[str, Any] | None = None,
    sample_size: dict[str, Any] | None = None,
) -> None:
    staged.write_manifest(
        observed_only_release_manifest(
            PrimaryStorageLayout.RAGGED,
            regions=regions,
            reference_assembly=RAGGED_REFERENCE_ASSEMBLY,
            store_id=store_id,
            release_id=release_id,
            encoding=encoding,
            association_coverage=association_coverage,
            provenance={
                "builder": "opengwasdb.v0.1_ragged_observed_ssf",
                "source_manifest": manifest_path,
                "stored_effect_scale": stored_effect_scale,
                "mhc_analyses": mhc_analyses,
                "n_variants": n_variants,
                "n_analyses": n_analyses,
                "n_associations": n_associations,
                **({"eaf_orientation": eaf_orientation} if eaf_orientation is not None else {}),
                **({"lift": lift} if lift is not None else {}),
                "ragged": ragged_provenance(staged.path, encoding),
                **({"dbsnp": dbsnp} if dbsnp is not None else {}),
                **({"sample_size": sample_size} if sample_size is not None else {}),
            },
            cpra=cpra,
        )
    )
