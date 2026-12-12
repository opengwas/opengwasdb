"""Dense Observed-Only writer."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from opengwasdb import admission
from opengwasdb.admission.rules import AdmissionCounts, AnalysisRules, Reason
from opengwasdb.build.cpra_build import CpraBuild, CpraDeclarations
from opengwasdb.build.eaf_orientation import (
    EafOrientationReport,
    apply_orientation_evidence,
    sample_column,
    site_hashes,
    verify_eaf_orientation,
)
from opengwasdb.build.effect_consistency import (
    ConsistencySkip,
    apply_consistency_evidence,
    skipped_effect_consistency,
)
from opengwasdb.encoding import (
    association_codec,
    eaf_baseline_from_grid,
    fit_se_grid,
    measure_eaf_grid,
)
from opengwasdb.encoding.association_codec import (
    AssociationCodec,
    CellValues,
    Placement,
    log_se_out_of_range,
)
from opengwasdb.encoding.planes import write_encoded_planes
from opengwasdb.encoding.sd_units import PhenotypeSd
from opengwasdb.layouts.dense.constants import (
    DEFAULT_CHUNK_SHAPE,
    DEFAULT_DTYPE,
    dense_layout_records,
    dense_provenance_block,
)
from opengwasdb.layouts.dense.sample_size import (
    SampleSizeGrid,
    SampleSizeSource,
    sample_size_grid,
    varying_sample_sizes,
    with_sample_size_scopes,
    write_sample_size_grid,
)
from opengwasdb.layouts.dense.top_hits import build_top_hit_indexes
from opengwasdb.layouts.release_manifest import observed_only_release_manifest
from opengwasdb.model.analyses import (
    Analysis,
    analyses_table_from_records,
    with_se_out_of_range,
    write_analyses,
)
from opengwasdb.model.enums import EafOrientationOutcome, EafScope, coverage_for_layout
from opengwasdb.readers.interface import StreamTally, undeclared_rows
from opengwasdb.readers.orientation import swap_one
from opengwasdb.readers.rows import ReaderBatch
from opengwasdb.store.arrays import compressor
from opengwasdb.store.observed_maf_floor import with_release_floors
from opengwasdb.store.open import OpenGWASDBStore, StagedRelease
from opengwasdb.store_reader.encoding.plan import (
    EncodingMeasurements,
    NGridEncoding,
    StoreEncoding,
)
from opengwasdb.store_reader.enums import AssociationCoverage, PrimaryStorageLayout
from opengwasdb.store_reader.layout import ArrayRole
from opengwasdb.store_reader.top_hits import TOP_HIT_THRESHOLDS
from opengwasdb.store_reader.variant_axis import (
    VARIANT_TABIX_FILENAME,
    VARIANT_TABLE_FILENAME,
)
from opengwasdb.top_hits import add_hit_counts
from opengwasdb.variants import (
    VARIANT_AXIS_FORMAT,
    CanonicalVariant,
    chromosome_sort_key,
    write_variant_axis,
)
from opengwasdb.variants.assembly_gaps import site_arrays
from opengwasdb.variants.axis import ALID_AXIS, CPRA_AXIS
from opengwasdb.variants.dbsnp import DbsnpError
from opengwasdb.variants.dbsnp_build import BuildDbsnp
from opengwasdb.variants.routing import SourceKey, collapse_duplicates, union_names
from opengwasdb.variants.routing.cpra import SettledRows, settle_rows
from opengwasdb.variants.routing.keys import folded_site, split_raw_site_key
from opengwasdb.variants.rsid import RsidConflictPolicy

#: What the rsid harvest's refusal calls this build (ADR 0066).
HARVEST_LABEL = "Dense build"


@dataclass(frozen=True)
class DenseBuildResult:
    """Paths and dimensions for a built Dense Observed-Only store."""

    output_path: Path
    n_variants: int
    n_analyses: int


def write_analyses_tsv(output_path: Path, analyses: list[Analysis]) -> Path:
    """Write ``analyses.tsv`` + ``overview.html`` -- the sole source of truth
    for Analytical Metadata (ADR 0030, issue #22; unified schema, ADR 0034),
    replacing the old SQLite ``analyses`` table and its own generated
    human-browsable rendering.
    """
    output_path = Path(output_path)
    table = analyses_table_from_records(analyses)
    path = write_analyses(output_path / "analyses.tsv", table)
    # Imported here rather than at module scope: `opengwasdb.overview` reads
    # Indexed Variant Subsets through `layouts.dense.indexed_subsets`, which
    # runs this package's `__init__`, which imports this module -- a
    # module-scope import of `write_overview_html` closes that cycle (#57).
    from opengwasdb.overview import write_overview_html

    write_overview_html(output_path, table)
    return path


@dataclass(frozen=True)
class NormalisedAssociation:
    """One association of one Analysis, as the build holds it between reading and
    writing: the canonical variant, and the statistics on its A1."""

    analysis_id: str
    variant: CanonicalVariant
    z: float
    se: float
    rsid: str | None = None
    eaf: float | None = None
    #: The row's own sample size as its source reports it, None where it reports none
    #: (ADR 0117).
    n: float | None = None


@dataclass(frozen=True)
class AnalysisSource:
    """One Analysis as a build reads it: what its manifest row declares, and what
    its Source Reader yielded.

    ``analysis`` is the row's Analytical and Attribution Metadata, ``rules`` its
    declared INFO and MAF filters (D2), and ``se_divisor`` the phenotype SD that
    standardises its standard errors (#18). ``tally`` names the rows the reader
    left out as malformed (#365) and the frequencies it made absent (D7).
    """

    analysis: Analysis
    rules: AnalysisRules
    se_divisor: float
    batches: Sequence[ReaderBatch]
    tally: StreamTally
    #: Whether its reader declares every row's `ref` the reference
    #: (`interface.reader_declaration`), which a 0.4.0 build settles its sites under
    #: (#517); None where the reader does not say, which a 0.4.0 build refuses.
    declared: bool | None = None
    #: Where its N comes from, which the release's provenance records (ADR 0117); None for a
    #: source the build reads no N from.
    sample_size: SampleSizeSource | None = None


def build_dense_observed_store(
    sources: Sequence[AnalysisSource],
    output_path: str | Path,
    *,
    store_id: str,
    release_id: str,
    reference_assembly: str,
    chunk_shape: tuple[int, int] = DEFAULT_CHUNK_SHAPE,
    dtype: str = DEFAULT_DTYPE,
    overwrite: bool = False,
    association_coverage: AssociationCoverage | str = AssociationCoverage.GWAS,
    admission_record: str | Path | None = None,
    cpra: CpraBuild | None = None,
    dbsnp: BuildDbsnp | None = None,
) -> DenseBuildResult:
    """Write a Dense Observed-Only Store Release from its Analyses' associations.

    The Store's columns follow ``sources`` in order, and Dense arrays support
    only ``gwas`` coverage (ADR 0064). Association Admission records omissions
    in ``admission_record`` beside the Store unless given a different path (#357, #365).

    For 0.4.0, ``cpra`` settles each reported site against the verified Byte Genome,
    signs effects for ALT, and resolves duplicate CPRAs (spec §4.0). The paired
    ``dbsnp`` table names the resulting Variant Axis.
    """
    _require_naming(cpra, dbsnp)
    coverage = coverage_for_layout(association_coverage, PrimaryStorageLayout.DENSE)

    _refuse_unbuildable(sources)

    out = Path(output_path)
    with OpenGWASDBStore.staging(out, overwrite=overwrite) as staged:
        directory = admission.admission_record_for(out, admission_record)
        admitted = _admitted_records(sources, directory, reference_assembly, cpra)
        records = admitted.records
        variants = _collect_variants(records)
        analyses = _collect_analyses(records, sources)
        z, se, eaf, left_out, n = _stored_grid(records, variants, analyses, sources)
        analyses, sizes = _sample_sizes(n, variants, analyses, sources, z, cpra is not None)
        analyses, orientation = _orient_analyses(variants, analyses, eaf, cpras=cpra is not None)

        # The encoding plan is decided once, here, and read back from the
        # manifest by everything downstream (ADR 0037, issue #119).
        encoding, coefficients = _decide_encoding(z, se, eaf, chunk_shape, sizes.encoding)
        dbsnp_provenance = _write_unlifted_axis(
            staged.path, variants, admitted.rsid_by_alid, cpras=cpra is not None, dbsnp=dbsnp,
        )
        _write_manifest(
            staged, store_id, release_id, reference_assembly, records,
            (len(variants), len(analyses)), chunk_shape, dtype, encoding, coverage,
            None if cpra is None else cpra.declared(admitted.counts),
            eaf_orientation=_eaf_provenance(records, orientation),
            dbsnp=dbsnp_provenance,
            sample_size=sizes.provenance,
        )
        _write_zarr(staged, (z, se, eaf), coefficients, chunk_shape, encoding)
        write_sample_size_grid(staged.arrays(mode="a"), sizes)
        build_top_hit_indexes(staged.path, encoding=encoding)
        _write_analyses(staged.path, analyses, left_out, floors=cpra is not None)
        return DenseBuildResult(output_path=out, n_variants=len(variants), n_analyses=len(analyses))


def _write_analyses(
    path: Path, analyses: list[Analysis], left_out: np.ndarray, *, floors: bool
) -> None:
    """Write analyses.tsv once the arrays and top-hit index are in place.

    A 0.4.0 build (``floors``) records each Analysis's Observed MAF Floor, read back
    from the frequencies it stored (#568).
    """
    if floors:
        analyses = with_release_floors(path, analyses)
    write_analyses_tsv(path, with_se_out_of_range(add_hit_counts(path, analyses), left_out))


def _require_naming(cpra: CpraBuild | None, dbsnp: BuildDbsnp | None) -> None:
    """A direct Dense write has the same reference pairing as the manifest entry point."""
    if (cpra is None) != (dbsnp is None):
        raise DbsnpError("--dbsnp and --byte-genome must be supplied together")
    if cpra is not None and dbsnp is not None:
        digest = dbsnp.identity["table"]["sequence_digest"]
        if digest != cpra.digest:
            raise DbsnpError(
                f"dbSNP table {dbsnp.table.path} names Byte Genome {digest}, "
                f"but this build's digest is {cpra.digest}"
            )


def _write_unlifted_axis(
    store: Path, variants: list[CanonicalVariant], rsid_by_alid: Mapping[str, str],
    *, cpras: bool, dbsnp: BuildDbsnp | None,
) -> dict[str, Any] | None:
    """The Variant Axis of a build that lifts nothing: each source names its rows on the
    release's own assembly, so a row's `source_alid` is its own ALID, as every build
    writes an unlifted row's (#470; `build_vcf` takes the routing's, which a lift moves).
    A 0.4.0 axis (``cpras``) records each row's own `source_cpra` and dbSNP's rsid (#524)."""
    return write_variant_axis(
        store, variants, rsid_by_alid, [variant.alid for variant in variants],
        series=CPRA_AXIS if cpras else ALID_AXIS, dbsnp=dbsnp,
    )


def _stored_grid(
    records: list[NormalisedAssociation],
    variants: list[CanonicalVariant],
    analyses: list[Analysis],
    sources: Sequence[AnalysisSource],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[int, np.ndarray]]:
    """The records' grid as the Store will hold it (`storable`), per Analysis how
    many associations it leaves out for an SE above `float16`'s range (#338), and
    the records' N as `_scatter_records` placed them.

    The records hold their sources' SEs; `storable` standardises each column by
    its Analysis's phenotype SD (#18, ADR 0084). Judged before the plan is
    measured, so the plan is fitted to the cells the Store holds and not to one
    it leaves out (ADR 0068).
    """
    z, se, eaf, n = _scatter_records(records, variants, analyses)
    n_analyses = len(analyses)
    divisor = {source.analysis.analysis_id: source.se_divisor for source in sources}
    kept = association_codec.storable(
        CellValues(z, se, eaf), np.arange(n_analyses)[None, :], n_analyses, where="build-dense",
        phenotype_sd=PhenotypeSd.of_analyses(divisor[a.analysis_id] for a in analyses),
    )
    log_se_out_of_range(
        kept.se_out_of_range, [a.analysis_id for a in analyses], where="build-dense"
    )
    cells = kept.cells
    assert cells.eaf is not None  # the grid always carries an EAF plane, NaN where absent
    return (
        np.asarray(cells.z), np.asarray(cells.se), np.asarray(cells.eaf), kept.se_out_of_range,
        n,
    )


def _sample_sizes(
    columns: dict[int, np.ndarray],
    variants: list[CanonicalVariant],
    analyses: list[Analysis],
    sources: Sequence[AnalysisSource],
    z: np.ndarray,
    cpras: bool,
) -> tuple[list[Analysis], SampleSizeGrid]:
    """The N grid of the Analyses whose stored N varies (`sample_size_grid`), from each
    Analysis's N as `_scatter_records` placed it (``columns``), over the cells the Store
    holds (``z`` is the grid as stored), and the Analyses with the scopes it gives them.

    Only a 0.4.0 release carries it (ADR 0117). A 0.3-series build writes its Analyses
    as they came and no grid, and is refused where an Analysis's N vary, rather than
    dropping them: its grid is empty."""
    stored = ~np.isnan(z)
    if not cpras:
        varying = varying_sample_sizes(columns, stored)
        if varying:
            flagged = ", ".join(analyses[i].analysis_id for i in varying)
            raise ValueError(
                f"Analyses {flagged} hold a per-variant N, which only a 0.4.0 release "
                "stores (ADR 0117); build with --byte-genome and --dbsnp"
            )
        return analyses, SampleSizeGrid((), np.empty((len(variants), 0)), None)
    by_id = {
        source.analysis.analysis_id: source.sample_size
        for source in sources
        if source.sample_size is not None
    }
    grid = sample_size_grid(
        columns, stored, analyses, by_id, [variant.alid for variant in variants]
    )
    return with_sample_size_scopes(analyses, grid), grid


def _refuse_unbuildable(sources: Sequence[AnalysisSource]) -> None:
    """Refuse an Analysis named twice, and a build with no association at all."""
    ids = [source.analysis.analysis_id for source in sources]
    if len(set(ids)) != len(ids):
        repeated = sorted({i for i in ids if ids.count(i) > 1})
        raise ValueError(f"Analyses named more than once: {', '.join(repeated)}")
    if not any(batch for source in sources for batch in source.batches):
        raise ValueError("cannot build a store with no association records")


def _records_of(source: AnalysisSource) -> list[NormalisedAssociation]:
    """One Analysis's associations, in the order its reader yielded them."""
    analysis_id = source.analysis.analysis_id
    records = []
    for batch in source.batches:
        sizes = [None] * len(batch) if batch.n is None else batch.n.tolist()
        for alid, z, se, eaf, rsid, n in zip(
            batch.alid.tolist(), batch.z.tolist(), batch.se.tolist(),
            batch.eaf.tolist(), batch.rsid.tolist(), sizes, strict=True,
        ):
            chromosome, position, a1, a2 = alid.split(":")
            records.append(
                NormalisedAssociation(
                    analysis_id=analysis_id,
                    variant=CanonicalVariant(chromosome, int(position), a1, a2),
                    z=z,
                    se=se,
                    rsid=rsid or None,
                    eaf=None if np.isnan(eaf) else eaf,
                    n=None if n is None or np.isnan(n) else n,
                )
            )
    return records


@dataclass(frozen=True)
class _Admitted:
    """The records Admission keeps, the names they give their variants, and the Admission
    Record's counts by Analysis, which a 0.4.0 manifest restates (#517)."""

    records: list[NormalisedAssociation]
    rsid_by_alid: dict[str, str]
    counts: Mapping[str, AdmissionCounts]


def _admitted_records(
    sources: Sequence[AnalysisSource],
    directory: Path,
    reference_assembly: str,
    cpra: CpraBuild | None = None,
) -> _Admitted:
    """The records each Analysis's Admission gate keeps, in source order, as
    their sources give them, and the names those records give their variants
    (`_harvested_names`). Their SEs are standardised where the grid is judged
    (`_stored_grid`).

    Analyses are judged in the order of ``sources``, which is the order the
    Store's columns take (`_collect_analyses`), each under the filters its
    manifest row declares (D2), and by position on ``reference_assembly``: this
    builder does not lift, so every record is at its release position (#410). An
    Analysis's records for one variant resolve as routing resolves an axis's
    (`collapse_duplicates`): agreeing ones collapse to the first, conflicting ones
    are all dropped and logged.

    On a 0.4.0 build (``cpra``) every record's site is settled once, and after a row's
    gate has judged it (its position first, #410), a row whose site forms no CPRA under
    its own declaration is dropped under its reason; the rest are re-keyed by CPRA and
    signed for ALT before their duplicates are resolved, so two spellings of one variant
    meet (spec §4.0). No source's rsid is read for a 0.4.0 release (#524).
    """
    records, positions = _gathered(sources)
    settled = None if cpra is None else _settled(sources, records, cpra)
    record_ = admission.AdmissionRecord.open(
        directory, [source.analysis.analysis_id for source in sources], command="build-dense"
    )
    keep = np.zeros(len(records), dtype=bool)
    for source, at in zip(sources, positions, strict=True):
        with record_.gate(source.rules.judging_positions_on(reference_assembly)) as gate:
            gate.streamed(source.tally)
            if at:
                keep[at] = _admitted(records, at, gate, settled)
    counts = record_.finish().counts
    kept_at = np.flatnonzero(keep).tolist()
    names = {} if cpra is not None else _harvested_names(sources, records, kept_at)
    return _Admitted([records[i] for i in kept_at], names, counts)


def _settled(
    sources: Sequence[AnalysisSource], records: list[NormalisedAssociation], cpra: CpraBuild
) -> SettledRows:
    """Every record's site settled to its CPRA (`settle_rows`), each under its reader's
    declaration; a reader that gives none is refused (`UndeclaredRows`, #517)."""
    sites: list[SourceKey] = []
    declared: list[bool] = []
    for source in sources:
        own = _source_sites(source)
        sites.extend(own)
        declared.extend([bool(source.declared)] * len(own))
    if len(sites) != len(records):
        raise ValueError(f"{len(sites)} source sites for {len(records)} records")
    return settle_rows(sites, [r.variant.alid for r in records], declared, cpra.genome)


def _harvested_names(
    sources: Sequence[AnalysisSource], records: list[NormalisedAssociation], kept_at: list[int]
) -> dict[str, str]:
    """Each variant's rsid from the records at ``kept_at``, after comparing the
    names a site's spellings carry (ADR 0066, #379).

    ``records`` are every Analysis's, in ``sources`` order (`_gathered`), and a
    record's site is its variant's chromosome and position with the alleles its
    row spells (`ReaderBatch.ref`, `.alt`). Each site keeps its first non-empty
    rsid, as Pass 1's union does, and `union_names` compares the sites one
    Routing Key reaches. A variant otherwise takes the first non-empty rsid
    among its records, whichever spelling carries it. `build-dense` has no
    `--on-rsid-conflict`, so like `build-dense-vcf` it refuses a Routing Key its
    sources name two ways, naming the key and both rsids: no name depends on the
    order of the manifest's rows.
    """
    spelt = [
        spelling
        for source in sources
        for batch in source.batches
        for spelling in zip(batch.ref.tolist(), batch.alt.tolist(), strict=True)
    ]
    if len(spelt) != len(records):
        raise ValueError(f"{len(spelt)} source spellings for {len(records)} records")
    rsid_by_site: dict[SourceKey, str] = {}
    site_alid: dict[SourceKey, str] = {}
    for i in kept_at:
        record = records[i]
        if record.rsid:
            variant = record.variant
            site = (variant.chromosome, variant.position, *spelt[i])
            rsid_by_site.setdefault(site, record.rsid)
            site_alid.setdefault(site, variant.alid)
    return union_names(
        rsid_by_site, site_alid, policy=RsidConflictPolicy.REFUSE, label=HARVEST_LABEL
    ).rsid_by_alid


def _gathered(
    sources: Sequence[AnalysisSource],
) -> tuple[list[NormalisedAssociation], list[list[int]]]:
    """Every Analysis's records in ``sources`` order, and where each Analysis's are."""
    records: list[NormalisedAssociation] = []
    positions: list[list[int]] = []
    for source in sources:
        own = _records_of(source)
        positions.append(list(range(len(records), len(records) + len(own))))
        records.extend(own)
    return records, positions


def _source_sites(source: AnalysisSource) -> list[SourceKey]:
    """Each of ``source``'s rows as its source site: the chromosome and position its ALID
    is at, and its alleles as its reader spells them (`folded_site`). A reader that
    declares nothing of its rows is refused (`UndeclaredRows`, #517)."""
    rows = [
        (alid, ref, alt)
        for batch in source.batches
        for alid, ref, alt in zip(
            batch.alid.tolist(), batch.ref.tolist(), batch.alt.tolist(), strict=True
        )
    ]
    if source.declared is None and rows:
        raise undeclared_rows(f"Analysis {source.analysis.analysis_id}'s reader", rows[0][0])
    return [
        folded_site((alid.split(":")[0], int(alid.split(":")[1]), ref, alt))
        for alid, ref, alt in rows
    ]


def _admitted(
    records: list[NormalisedAssociation],
    positions: list[int],
    gate: admission.Gate,
    settled: SettledRows | None = None,
) -> np.ndarray:
    """Which of one Analysis's records, at ``positions``, its gate and its
    duplicates' resolution keep; on a 0.4.0 build (``settled``), only those whose site
    forms a CPRA, each then re-keyed by it and signed for ALT in ``records``."""
    keep = gate.source_rows(_source_rows([records[i] for i in positions]))
    if settled is not None:
        keep[keep] = _formed(records, positions, keep, gate, settled)
    kept = [position for position, judged in zip(positions, keep.tolist(), strict=True) if judged]
    keep[keep] = _resolved_duplicates([records[i] for i in kept], gate)
    return keep


def _formed(
    records: list[NormalisedAssociation],
    positions: list[int],
    keep: np.ndarray,
    gate: admission.Gate,
    settled: SettledRows,
) -> np.ndarray:
    """Of the kept records at ``positions``, those whose site forms a CPRA under their own
    declaration, each replaced in ``records`` by its CPRA's, its z negated and its EAF
    complemented where `settle_rows` flips it (spec §5); each of the rest is dropped by
    ``gate`` under its reason (spec §4.0), named by its source site."""
    judged = [position for position, kept in zip(positions, keep.tolist(), strict=True) if kept]
    formed = np.array([settled.cpra[i] is not None for i in judged], dtype=bool)
    by_reason: dict[Reason, list[str]] = {}
    for i in judged:
        cpra = settled.cpra[i]
        if cpra is None:
            by_reason.setdefault(Reason(str(settled.reason[i])), []).append(settled.key(i))
        else:
            records[i] = _signed_for_alt(records[i], cpra, flip=bool(settled.flip[i]))
    for reason, keys in by_reason.items():
        gate.unplaced(reason, keys)
    return formed


def _signed_for_alt(
    record: NormalisedAssociation, cpra: str, *, flip: bool
) -> NormalisedAssociation:
    """``record`` keyed by its ``cpra``, its z negated and its EAF complemented where
    ``flip`` (spec §5: its reader signed it for its A1, and its A1 is REF)."""
    z, eaf = swap_one(flip, record.z, record.eaf)
    return replace(record, variant=CanonicalVariant(*split_raw_site_key(cpra)), z=z, eaf=eaf)


def _resolved_duplicates(records: list[NormalisedAssociation], gate: admission.Gate) -> np.ndarray:
    """Which of one Analysis's admitted records survive its duplicates' resolution."""
    number: dict[str, int] = {}
    codes = np.array(
        [number.setdefault(r.variant.alid, len(number)) for r in records], dtype=np.int64
    )
    found = collapse_duplicates(
        codes,
        np.array([r.z for r in records], dtype=np.float64),
        np.array([r.se for r in records], dtype=np.float64),
    )
    gate.duplicates([records[i].variant.alid for i in found.dropped.tolist()], found.collapsed)
    keep = np.zeros(len(records), dtype=bool)
    keep[found.keep] = True
    return keep


def _source_rows(records: list[NormalisedAssociation]) -> admission.SourceRows:
    """One Analysis's records as the batch its gate judges, each named by its ALID."""
    alids = [record.variant.alid for record in records]
    return admission.SourceRows(
        eaf=np.array([np.nan if r.eaf is None else r.eaf for r in records], dtype=np.float64),
        se=np.array([r.se for r in records], dtype=np.float64),
        z=np.array([r.z for r in records], dtype=np.float64),
        keys_at=lambda at: [alids[i] for i in at.tolist()],
        **_sites(records),
    )


def _sites(records: list[NormalisedAssociation]) -> dict[str, np.ndarray]:
    """Each record's chromosome and position, which its gate places it by (#410)."""
    chromosome, position = site_arrays(
        (r.variant.chromosome for r in records), (r.variant.position for r in records)
    )
    return {"chromosome": chromosome, "position": position}


def _scatter_records(
    records: list[NormalisedAssociation],
    variants: list[CanonicalVariant],
    analyses: list[Analysis],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[int, np.ndarray]]:
    """Lay the records out as three parallel `float32` grids, and their N.

    `z`, `se` and `eaf` are all accumulated at full precision and quantised
    once, by the codec, on the way to disk — never pre-rounded into a stored
    dtype here, which would make an "exact" exception a rounded one. The N are
    `float64` columns by `analysis_index`, NaN where a row has none, one only for
    each Analysis whose records carry any (ADR 0117): most carry none.
    """
    variant_index = {variant.alid: i for i, variant in enumerate(variants)}
    analysis_index = {analysis.analysis_id: i for i, analysis in enumerate(analyses)}
    shape = (len(variants), len(analyses))
    z, se, eaf = (np.full(shape, np.nan, dtype=np.float32) for _ in range(3))
    n: dict[int, np.ndarray] = {}
    seen_cells: set[tuple[int, int]] = set()
    for record in records:
        row = variant_index[record.variant.alid]
        col = analysis_index[record.analysis_id]
        if (row, col) in seen_cells:
            raise ValueError(
                f"duplicate association for variant {record.variant.alid} "
                f"and analysis {record.analysis_id}"
            )
        seen_cells.add((row, col))
        z[row, col] = record.z
        se[row, col] = record.se
        if record.eaf is not None:
            eaf[row, col] = record.eaf
        if record.n is not None:
            n.setdefault(col, np.full(shape[0], np.nan))[row] = record.n
    return z, se, eaf, n


def _decide_encoding(
    z: np.ndarray, se: np.ndarray, eaf: np.ndarray, chunk_shape: tuple[int, int],
    n_grid: NGridEncoding | None = None,
) -> tuple[StoreEncoding, np.ndarray]:
    """Measure both planes and settle the store's plan, in the required order. The N
    grid's declaration, ``n_grid``, is carried beside it and decides nothing in it
    (ADR 0117).

    `se` is fitted against *decoded* EAF, not the source's: the residual coding
    has to predict from the frequencies a reader will actually get back, so the
    EAF plan is decided and round-tripped first (ADR 0037 §3).
    """
    n_analyses = eaf.shape[1]
    eaf_measured = measure_eaf_grid(eaf)
    preliminary = StoreEncoding.decide(
        EncodingMeasurements(n_analyses=n_analyses, eaf=eaf_measured)
    )
    baseline = eaf_baseline_from_grid(eaf) if preliminary.eaf.is_residual else None
    decoded_eaf = (
        AssociationCodec(preliminary, eaf_baseline=baseline)
        .round_trip(CellValues(z, se, eaf), Placement.band(0, *eaf.shape), where="build-dense")
        .eaf
    )
    coefficients, se_measured = fit_se_grid(
        se,
        decoded_eaf,
        compressor=compressor(),
        chunks=(min(chunk_shape[0], se.shape[0]), min(chunk_shape[1], se.shape[1])),
    )
    decided = StoreEncoding.decide(
        EncodingMeasurements(n_analyses=n_analyses, eaf=eaf_measured, se=se_measured)
    )
    return replace(decided, n_grid=n_grid), coefficients


def _collect_variants(records: list[NormalisedAssociation]) -> list[CanonicalVariant]:
    by_alid = {record.variant.alid: record.variant for record in records}
    return sorted(
        by_alid.values(),
        key=lambda variant: (
            chromosome_sort_key(variant.chromosome),
            variant.position,
            variant.effect_allele,
            variant.other_allele,
        ),
    )


def _eaf_columns(reports_frequencies: bool) -> tuple[str, str]:
    """Frequency scope and the legacy build's orientation outcome."""
    if not reports_frequencies:
        return EafScope.ABSENT.value, ""
    return EafScope.ASSOCIATION.value, EafOrientationOutcome.UNVERIFIED.value


def _collect_analyses(
    records: list[NormalisedAssociation], sources: Sequence[AnalysisSource]
) -> list[Analysis]:
    """The Analyses with a kept record, in ``sources`` order, each with the
    frequency scope of its records. The association TSV format has no p-value
    column, so the effect-consistency check (#510, ADR 0069) records each as
    `skipped: no_source_p_value`, never a blank."""
    with_eaf = {record.analysis_id for record in records if record.eaf is not None}
    kept = {record.analysis_id for record in records}
    analyses = []
    for source in sources:
        analysis_id = source.analysis.analysis_id
        if analysis_id in kept:
            eaf_scope, eaf_orientation = _eaf_columns(analysis_id in with_eaf)
            analyses.append(
                replace(source.analysis, eaf_scope=eaf_scope, eaf_orientation=eaf_orientation)
            )
    return apply_consistency_evidence(
        analyses,
        skipped_effect_consistency(
            (a.analysis_id for a in analyses), ConsistencySkip.NO_SOURCE_P_VALUE
        ),
    )


def _write_manifest(
    staged: StagedRelease,
    store_id: str,
    release_id: str,
    reference_assembly: str,
    records: list[NormalisedAssociation],
    shape: tuple[int, int],
    chunk_shape: tuple[int, int],
    dtype: str,
    encoding: StoreEncoding,
    association_coverage: AssociationCoverage,
    cpra: CpraDeclarations | None = None,
    *,
    eaf_orientation: dict[str, Any],
    dbsnp: dict[str, Any] | None,
    sample_size: dict[str, Any] | None = None,
) -> None:
    manifest = observed_only_release_manifest(
        PrimaryStorageLayout.DENSE,
        store_id=store_id,
        release_id=release_id,
        encoding=encoding,
        association_coverage=association_coverage,
        reference_assembly=reference_assembly,
        provenance={
            "builder": "opengwasdb.v0.1_dense_observed",
            "source_record_count": len(records),
            "eaf_orientation": eaf_orientation,
            **({"dbsnp": dbsnp} if dbsnp is not None else {}),
            # Where each flagged Analysis's N came from, and which N columns the manifest
            # said are not sample sizes (ADR 0117); absent where no Analysis read any.
            **({"sample_size": sample_size} if sample_size is not None else {}),
            "dense": {
                **dense_provenance_block(shape, hint=chunk_shape, se_dtype=encoding.se.dtype),
                "top_hit_thresholds": list(TOP_HIT_THRESHOLDS),
                "variant_axis": {
                    "format": VARIANT_AXIS_FORMAT,
                    "table": VARIANT_TABLE_FILENAME,
                    "tabix_index": VARIANT_TABIX_FILENAME,
                },
            },
        },
        cpra=cpra,
    )
    staged.write_manifest(manifest)


def _orient_analyses(
    variants: Sequence[CanonicalVariant], analyses: list[Analysis], eaf: np.ndarray,
    *, cpras: bool,
) -> tuple[list[Analysis], EafOrientationReport | None]:
    """Sample and check the admitted ALT frequencies the 0.4 grid will store (§9.1)."""
    if not cpras:
        return analyses, None
    keys = [variant.alid for variant in variants]
    hashes = site_hashes(keys)
    observations = {}
    for col, analysis in enumerate(analyses):
        column = eaf[:, col]
        rows = np.flatnonzero(np.isfinite(column))
        observations[analysis.analysis_id] = sample_column(rows, column[rows], keys, hashes)
    report = verify_eaf_orientation(observations, keys_are_cpras=True)
    return apply_orientation_evidence(analyses, report), report


def _eaf_provenance(
    records: Sequence[NormalisedAssociation], report: EafOrientationReport | None,
) -> dict[str, Any]:
    if report is not None:
        return report.provenance()
    return {
        "analyses": [
            {
                "analysis_id": analysis_id,
                "outcome": EafOrientationOutcome.UNVERIFIED.value,
                "note": "general Dense source supplied no orientation reference",
            }
            for analysis_id in sorted({row.analysis_id for row in records if row.eaf is not None})
        ],
    }


def _write_zarr(
    staged: StagedRelease,
    grids: tuple[np.ndarray, np.ndarray, np.ndarray],
    se_coefficients: np.ndarray,
    chunk_shape: tuple[int, int],
    encoding: StoreEncoding,
) -> None:
    """Encode the `(z, se, eaf)` grid once and write each plane with its side
    arrays. The grid is already what the Store holds (`_stored_grid`)."""
    z, se, eaf = grids
    root = staged.arrays(mode="w")
    baseline = eaf_baseline_from_grid(eaf) if encoding.eaf.is_residual else None
    coefficients = se_coefficients if encoding.se.is_residual else None
    codec = AssociationCodec(encoding, eaf_baseline=baseline, se_coefficients=coefficients)
    encoded = codec.encode(
        CellValues(z, se, None if encoding.eaf.is_absent else eaf),
        Placement.band(0, *z.shape),
        where="build-dense",
    )
    write_encoded_planes(
        root,
        encoding,
        encoded,
        role=ArrayRole.DENSE_STATISTIC_PLANE,
        compressor=compressor(),
        chunks=chunk_shape,
        eaf_baseline=baseline,
        se_coefficients=coefficients,
    )
    root.attrs["layout"] = "dense"
    root.attrs["completion_state"] = "observed_only"
    root.attrs.update(dense_layout_records(z.shape, hint=chunk_shape))
