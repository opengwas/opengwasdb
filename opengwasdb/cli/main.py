"""OpenGWASDB command line interface."""

import csv
import json
import logging
import math
import sys
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, cast

import numpy as np
import typer

from opengwasdb.build.eaf_orientation import DEFAULT_SAMPLE_SITES
from opengwasdb.build.phenotype_sd import DEFAULT_EVIDENCE_SAMPLE, AfSource
from opengwasdb.cli.to_cpra import to_cpra_command
from opengwasdb.layouts.dense.constants import (
    DEFAULT_CHUNK_SHAPE,
    DEFAULT_RHO_MIN_NULLS,
    DEFAULT_RHO_WINDOW_BP,
    DEFAULT_RHO_Z_THRESH,
)
from opengwasdb.layouts.dense.indexed_subsets import (
    DEFAULT_BAND_CELLS,
    OverflowOnlyPolicy,
    build_indexed_subset,
)
from opengwasdb.layouts.ragged import RaggedBuildResult
from opengwasdb.layouts.ragged.top_hits import build_ragged_top_hit_indexes
from opengwasdb.ld.cli import ld_app
from opengwasdb.model.analyses import read_analysis_records
from opengwasdb.model.enums import COVERAGES_BY_LAYOUT
from opengwasdb.query import query_store
from opengwasdb.query.diagnostics import report_on
from opengwasdb.repair import repair_eaf_chunks
from opengwasdb.store import open_store
from opengwasdb.store.arrays import open_group_for_write
from opengwasdb.store_reader.analyses import UnknownAnalysisError, read_analyses
from opengwasdb.store_reader.assembly import normalise_build
from opengwasdb.store_reader.associations import statistics_of
from opengwasdb.store_reader.enums import AssociationCoverage, PrimaryStorageLayout
from opengwasdb.store_reader.facade import HybridStoreQuery, RaggedStoreQuery, StoreQuery
from opengwasdb.store_reader.format import UnsupportedFormatVersion, carries_stored_p
from opengwasdb.store_reader.indexed import IndexedSubsetError
from opengwasdb.store_reader.top_hits import UnstoredThresholdError
from opengwasdb.top_hits import write_stored_p
from opengwasdb.variants.rsid import RsidConflictPolicy
from opengwasdb.variants.windows import (
    DEFAULT_MAP_SPILL_RECORDS,
    DEFAULT_REDUCTION_BATCH_SIZE,
    DEFAULT_WINDOW_SIZE_MB,
)
from opengwasdb.version import __version__

if TYPE_CHECKING:
    from opengwasdb.completion.ld_panel import PanelSource
    from opengwasdb.completion.options import CompletionOptions
    from opengwasdb.layouts.dense.build import DenseBuildResult
    from opengwasdb.layouts.hybrid.build import HybridBuildResult
    from opengwasdb.store.fingerprint import ReleaseInventory
    from opengwasdb.store.open import OpenGWASDBStore
    from opengwasdb.store_reader.analyses import AnalysesTable
    from opengwasdb.store_reader.manifest import StoreManifest
    from opengwasdb.variants.routing import UnionOptions, VariantReferenceExtraction

#: The one logging layout a step's stderr is written in. A benchmark that parses
#: those lines imports these rather than spelling the layout again.
LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

logging.basicConfig(level=logging.INFO, format=LOG_FORMAT, datefmt=LOG_DATE_FORMAT)

# A command imports what only it needs on use. Reference Completion's modules load
# pysam (its LD panel reader), and the builders, the resolvers, ancestry, validation
# and `overview.html` load sqlite3, pandas or scipy, so a `query-*` command on a 0.3.0
# release loads none of them (#469, #450). Only what an option's declaration names is
# imported here, from modules that load none of them.
# `test_every_cli_query_on_0_3_0_reads_no_variant_table_and_no_pysam` holds every
# module imported here to that.

app = typer.Typer(no_args_is_help=True)
app.add_typer(ld_app, name="ld")
app.command("to-cpra")(to_cpra_command)


class OutputFormat(StrEnum):
    """--format for the query-* commands (issue #104)."""

    tsv = "tsv"
    json = "json"


# EAF orientation options (issue #115, ADR 0037 §6), shared by every build
# command that can store a frequency. Declared once: a build path that took a
# reference under a different flag name would be a build path whose stores
# nobody could compare.
_EAF_REFERENCE_HELP = (
    "Reference frequencies to check each Analysis's stored EAF against: an LD "
    "panel directory (with --eaf-reference-ancestry) or a table with an 'eaf' "
    "column. A source reporting frequency against the other allele fails the build."
)
_EAF_ANCESTRY_HELP = "Population to read from an --eaf-reference panel directory, e.g. EUR"
_CHECKPOINT_HELP = (
    "Keep what each build phase produces beside the destination, so a failure hours in "
    "costs a re-run of the phase it failed in rather than the whole build (#227). "
    "Retains the Pass 2 spills and the partially built release until the build "
    "succeeds, or until --overwrite discards them."
)
_RESUME_HELP = (
    "Continue the checkpointed build for OUTPUT_PATH (#227). Every other parameter "
    "is compared against the ones that build was started with, and a difference is "
    "refused; use resume_hybrid_build(checkpoint_dir) to resume without restating them."
)
_ON_RSID_CONFLICT_HELP = (
    "What to do when sources that spell one variant's alleles in different case name "
    "it with different rsids, as the rsid harvest of a --reference-panel or a "
    "--variant-reference build finds (#306, #379, #258): refuse fails the "
    "build, naming the variant, even one the reference names; drop stores it with no "
    "rsid, even where its other allele order names it, so it is found by ALID and "
    "position but by no name, unless the reference names it, which keeps that name. The "
    "counts of such keys and variants, and the first 20 keys, are always printed "
    "under rsid_conflicts."
)
_ALLOW_UNVERIFIED_HELP = (
    "Accept Analyses the supplied --eaf-reference could not verify (too little "
    "overlap or frequency spread) instead of failing. Recorded in the store's provenance."
)
#: The two chunk options every Dense-shaped build shares.  They name the
#: **inner chunk** -- the unit a query reads -- not the shard: the shard is the
#: format's decided shape, and an inner chunk that does not tile it is refused
#: (ADR 0057 addendum, ADR 0058).
_CHUNK_VARIANTS_OPTION = Annotated[
    int,
    typer.Option(
        help=(
            "Zarr variant-axis inner chunk size (the unit a query reads); must tile the "
            "format's 100,000-row shard (smaller arrays clip)"
        )
    ),
]
_CHUNK_ANALYSES_OPTION = Annotated[
    int,
    typer.Option(
        help=(
            "Zarr Analysis-axis inner chunk size (the unit a query reads); must tile the "
            "format's 1,024-Analysis shard (smaller arrays clip)"
        )
    ),
]

_SOURCE_READER_CAPABILITY_HELP = (
    "Default Source Reader Capability for manifest rows that omit source_reader_capability "
    "(default: opengwasdb.gwas-vcf)"
)
_SOURCE_ASSEMBLY_HELP = (
    "Default source genome build for manifest rows that omit source_assembly "
    "(hg19/GRCh37 or hg38/GRCh38, default: hg19)"
)
_VARIANT_REFERENCE_HELP = (
    "Precomputed variant axis. With --byte-genome, give a version-2 CPRA artifact "
    "or list. For 0.3.0, give a version-1 artifact, an ALID list, or a Store Variant "
    "Table. A Dense build drops variants outside this axis. A Hybrid build sends "
    "usable off-axis associations to Ragged Overflow."
)


_COLUMN_MAP_OPTION = Annotated[
    str | None,
    typer.Option(
        "--column-map",
        help=(
            "Column Map that Analyses declaring source_reader_capability "
            "opengwasdb.column-map are read through: a map file path, or a built-in "
            "map's name (gwas-ssf, finngen-r13). Its checksum is recorded (#281)."
        ),
    ),
]


def _validate_source_reader_capability(value: str | None) -> str | None:
    from opengwasdb.readers import known_capabilities
    if value is None:
        return None
    if value not in known_capabilities():
        known = ", ".join(known_capabilities()) or "(none registered)"
        raise typer.BadParameter(
            f"unknown source reader capability {value!r}; known: {known}"
        )
    return value


def _validate_source_assembly(value: str | None) -> str | None:
    if value is None:
        return None
    try:
        return normalise_build(value)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc


#: The options only `build-hybrid` takes, declared as types so its signature stays
#: one line each: the command carries every other build's option too, and a
#: signature that grows past the length gate hides the parameters in a wall of
#: default expressions.
_REFERENCE_PANEL_OPTION = Annotated[
    Path | None,
    typer.Option(
        help=(
            "Dense Component axis: a version-2 CPRA panel with --byte-genome, or "
            "a legacy ALID panel for 0.3.0. An off-panel variant no Analysis holds a usable "
            "association of is dropped from the axis after Pass 2 and counted in "
            "n_off_panel_without_association (#257)."
        )
    ),
]
_CHECKPOINT_OPTION = Annotated[bool, typer.Option("--checkpoint", help=_CHECKPOINT_HELP)]
_SOURCE_READER_CAPABILITY_OPTION = Annotated[
    str | None,
    typer.Option(
        "--source-reader-capability",
        callback=_validate_source_reader_capability,
        help=_SOURCE_READER_CAPABILITY_HELP,
    ),
]
_SOURCE_ASSEMBLY_OPTION = Annotated[
    str | None,
    typer.Option(
        "--source-assembly", callback=_validate_source_assembly, help=_SOURCE_ASSEMBLY_HELP
    ),
]
_ON_RSID_CONFLICT_OPTION = Annotated[
    RsidConflictPolicy, typer.Option(help=_ON_RSID_CONFLICT_HELP)
]
#: Required, with no default (#357): a default beside OUTPUT_PATH would follow a
#: staging name such as `store.opengwasdb.partial`, and a release workflow that
#: renames the Store into place would leave the record behind under that name.
#: Every build's Byte Genome (spec §2, #517): given, the build writes format 0.4.0, its
#: keys CPRAs formed against it and its statistics signed for ALT; without it, 0.3.0.
_BYTE_GENOME_OPTION: Any = typer.Option(
    None,
    "--byte-genome",
    help=(
        "The GRCh38 Byte Genome (ogquery format, e.g. GRCh38.primary.bytes) to form CPRAs "
        "against: the build writes format 0.4.0, keyed by CPRA and signed for ALT, and "
        "verifies the genome before reading a source. Without it the build writes 0.3.0."
    ),
)
_BUILD_DBSNP_OPTION = Annotated[
    Path | None,
    typer.Option("--dbsnp", help="Derived dbSNP rsid table, required with --byte-genome."),
]
_BUILD_DENSE_MANIFEST_OPTION: Any = typer.Option(
    ..., help="Build manifest: one row per Analysis, naming its association TSV"
)
_ADMISSION_RECORD_OPTION: Any = typer.Option(
    ...,
    "--admission-record",
    help=(
        "Directory for the build's Association Admission record: what each Analysis "
        "examined, admitted and dropped, by reason, and the rows it logged. Required. "
        "Name it for the Store's final path (e.g. STORE.admission), not a staging one."
    ),
)


_REFERENCE_BUILD_OPTION = Annotated[
    str,
    typer.Option(
        "--reference-build",
        callback=_validate_source_assembly,
        help="Declared genome build of the Ancestry Reference Panel",
    ),
]
_SOURCE_BUILD_OPTION = Annotated[
    str | None,
    typer.Option(
        "--source-build",
        callback=_validate_source_assembly,
        help=(
            "Fallback source genome build only for manifest rows omitting "
            "source_genome_build/source_assembly"
        ),
    ),
]
_CHAIN_FILE_OPTION = Annotated[
    Path | None,
    typer.Option(
        "--chain-file",
        exists=True,
        dir_okay=False,
        readable=True,
        help="Chain file required for supported cross-build source/reference alignment",
    ),
]
_LIFTOVER_FAILURE_THRESHOLD_OPTION = Annotated[
    float, typer.Option(help="Maximum hg19 liftover failure rate")
]
_LIFT_VARIANT_REFERENCE_HELP = (
    "A Variant Reference on the target assembly -- a plain ALID list, a "
    "*.variant-ref.tsv.gz artifact, or a Store Variant Table -- that every lifted "
    "variant's alleles are checked against. A lifted variant whose alleles disagree "
    "with the reference at its hg38 position fails the build, naming the variant "
    "(issue #284). With none supplied the lift is recorded as unchecked and the "
    "build warns; it is never silently treated as verified."
)
_LIFT_VARIANT_REFERENCE_OPTION = Annotated[
    Path | None,
    typer.Option(
        "--variant-reference",
        exists=True,
        dir_okay=False,
        readable=True,
        help=_LIFT_VARIANT_REFERENCE_HELP,
    ),
]
_SAMPLE_SIZE_TABLE_OPTION = Annotated[
    Path | None,
    typer.Option(
        "--sample-size-table",
        exists=True,
        dir_okay=False,
        readable=True,
        help=(
            "Per-pair sample sizes to store as a per-association n plane: a TSV(.gz) "
            "with probe_id, snp_id and n columns, grouped by probe in .epi order. A "
            "pair it omits is stored as missing, never estimated (ADR 0067)."
        ),
    ),
]
_INDEL_REFERENCES_OPTION = Annotated[
    Path | None,
    typer.Option(
        "--indel-references",
        exists=True,
        dir_okay=False,
        readable=True,
        help=(
            "Which allele of each .esi indel is the reference: a TSV(.gz) with chromosome, "
            "position, ref and alt columns, in --source-build's coordinates. Each is checked "
            "against --byte-genome; an indel it omits is dropped, as every indel is without "
            "it (ADR 0129)."
        ),
    ),
]
_BESD_EAF_REFERENCE_OPTION = Annotated[
    Path | None, typer.Option("--eaf-reference", help=_EAF_REFERENCE_HELP)
]
_STORE_ESI_EAF_OPTION = Annotated[
    bool,
    typer.Option(
        "--store-esi-eaf",
        help=(
            "Store the .esi allele frequency per association, oriented to the stored "
            "effect allele and checked once against --eaf-reference (ADR 0067). "
            "Without it the .esi frequency is not stored, and the --eaf-* options "
            "are refused."
        ),
    ),
]


class ReportFormat(StrEnum):
    """Output format for info and validate commands (issue #175)."""

    text = "text"
    json = "json"


_COVERAGE_HELP = (
    "What the release retains of each source Analysis's associations (issue #298): "
    "gwas (every association the source reports), cis (a cis window around each "
    "Analysis's target and nothing else), cis_and_signals (a cis window plus "
    "significant signals elsewhere) or signals_only (significant signals and their "
    "flanks, with no cis window). A Ragged release is the only layout that can hold "
    "any of the four, so its builders require it; a Dense or Hybrid release holds "
    "gwas and is refused any other value."
)
#: `--association-coverage` for the Ragged builders, which have no defensible
#: default (issue #298): the same command builds a cis-eQTL release, a
#: significant-signals metabolite release and a full sum-statistics release.
REQUIRED_COVERAGE_OPTION = Annotated[
    AssociationCoverage,
    typer.Option(help=_COVERAGE_HELP),
]
def _gwas_only_coverage(value: AssociationCoverage) -> AssociationCoverage:
    """Refuse, before the build starts, a coverage a Dense or Hybrid release
    cannot carry (issue #298).

    `COVERAGES_BY_LAYOUT` states the rule and every builder applies it too, so a
    library caller is refused just the same; this only turns that refusal into a
    CLI error naming the option instead of a traceback out of the build.
    """
    allowed = COVERAGES_BY_LAYOUT[PrimaryStorageLayout.DENSE]
    if value not in allowed:
        accepted = ", ".join(sorted(c.value for c in allowed))
        raise typer.BadParameter(
            f"--association-coverage {value.value}: a Dense or Hybrid Store Release "
            f"can carry only {accepted}, because a missing cell there already means "
            "the source did not report the association (issue #298)"
        )
    return value


#: `--association-coverage` for the Dense and Hybrid builders, whose only
#: representable value is `gwas`, so the default is the only value they take.
#: A module-level `typer.Option` used as the parameter's default, like the other
#: option singletons here rather than an `Annotated` alias: this Typer reads a
#: default carried inside `Annotated[...]` as a second declaration of the option.
GWAS_ONLY_COVERAGE_OPTION = typer.Option(
    AssociationCoverage.GWAS,
    callback=_gwas_only_coverage,
    help=_COVERAGE_HELP,
)

_REPORT_FORMAT_OPTION = typer.Option(
    ReportFormat.text,
    "--format",
    help="Output format: text (human readable) or json (machine readable)",
)

# Module-level option singletons rather than inline `typer.Option(...)` defaults:
# the call in a default value is what ruff's B008 flags, and these are shared by
# the one command that needs them.
_AF_SOURCE_OPTION = typer.Option(
    AfSource.source,
    "--af-source",
    help="Where the estimator's allele frequency comes from: source or reference",
)
_AF_REFERENCE_OPTION = typer.Option(
    None,
    "--af-reference",
    help=(
        "Reference frequency table (an 'eaf' column) or LD panel directory, "
        "required with --af-source reference"
    ),
)
_AF_REFERENCE_ANCESTRY_OPTION = typer.Option(
    None,
    help="Population to read from an --af-reference panel directory, e.g. EUR",
)
_N_WORKERS_OPTION = typer.Option(
    1, "--n-workers", "--workers", help="Fork process-pool size"
)
# Issue #209, #212: the ancestry scan bound. A module-level singleton rather than an
# inline `typer.Option(...)` default, so it does not add a new B008 finding.
_MAX_ANCESTRY_SITES_OPTION = typer.Option(
    50_000,
    "--max-ancestry-sites",
    help=(
        "Stop ancestry evidence accumulation once this many distinct usable reference "
        "sites are collected (issue #209, issue #212, ADR 0048). 0 reads the whole source "
        "for ancestry. Case-control analyses terminate physically at this bound (at the cost of "
        "the one accepted false-positive EUR GCST90859377; see ADR 0047/0048), while "
        "quantitative analyses continue reading to EOF for whole-source phenotype-SD evidence."
    ),
)
_MAX_ROWS_OPTION = typer.Option(
    None,
    "--max-rows",
    help=(
        "Stop each source scan after this many rows (issue #209). "
        "Unset reads the whole source."
    ),
)


def _echo_summary(payload: dict[str, Any]) -> None:
    typer.echo(json.dumps(payload, sort_keys=True))


def _below_floor(n_below_floor: int | None) -> dict[str, int]:
    """A completion summary's `n_below_floor` (#565): the targets skipped below the observed
    MAF floor, on a 0.4.0 completion; a 0.3 one has no floor, and its summary is as it was,
    with no such key (#565 fix round 2)."""
    return {} if n_below_floor is None else {"n_below_floor": n_below_floor}


def _echo_ragged_summary(result: RaggedBuildResult) -> None:
    """A Ragged build's stdout JSON: where it wrote, its counts, and its coverage."""
    _echo_summary(
        {
            "output_path": str(result.output_path),
            "n_variants": result.n_variants,
            "n_analyses": result.n_analyses,
            "n_associations": result.n_associations,
            "association_coverage": _written_association_coverage(result.output_path),
        }
    )


def _written_association_coverage(store_path: Path) -> str:
    """The Association Coverage the release at ``store_path`` declares (#298).

    Read back from the Store Release rather than echoed from the command's
    arguments: the stdout JSON is what `opengwasdb-stores`' `register` records
    as the release's coverage (#294), so what is printed must be what is on
    disk -- including for a completion, which has no argument to echo.
    """
    manifest = open_store(store_path).manifest
    return manifest.association_coverage.value


def _regions_summary(store_path: Path) -> dict[str, Any] | None:
    """What a Store's `regions.tsv` holds (`completion.regions.region_summary`), or None."""
    from opengwasdb.completion.regions import region_summary
    from opengwasdb.model.regions import read_store_regions

    table = read_store_regions(store_path)
    if table is None:
        return None
    return dict(region_summary(table, read_analysis_records(store_path / "analyses.tsv")))


def _regions_line(regions: dict[str, Any]) -> str:
    kinds = ", ".join(f"{kind} {n:,}" for kind, n in regions["rows_by_kind"].items())
    return (
        f"regions: {kinds}; {regions['analyses_with_region']:,} Analyses have a "
        f"completion region, {regions['analyses_without_region']:,} have none"
    )


_INFO_FINGERPRINT_OPTION = typer.Option(
    False, "--fingerprint",
    help="With --format json, also print the release's content fingerprint (ADR 0112 §9).",
)
_INFO_CONTENT_DIGEST_OPTION = typer.Option(
    False, "--content-digest",
    help=(
        "With --format json, also print a sha256 over every file's path and every byte of "
        "the release (spec, `info`). Reads the whole release; refused without --format json."
    ),
)
_INFO_ANALYSIS_MAP_OPTION = typer.Option(
    False, "--analysis-map",
    help=(
        "With --format json, also print analysis_map: each Analysis's analysis_id and "
        "analysis_index, in analysis_index order (spec, `info`). A table whose indices are not "
        "exactly 0..n-1, or whose ids are missing or repeated, is refused; refused without "
        "--format json."
    ),
)


@app.command()
def info(
    store_path: Path,
    output_format: ReportFormat = _REPORT_FORMAT_OPTION,
    fingerprint: bool = _INFO_FINGERPRINT_OPTION,
    content_digest: bool = _INFO_CONTENT_DIGEST_OPTION,
    analysis_map: bool = _INFO_ANALYSIS_MAP_OPTION,
) -> None:
    """Print basic manifest information for a local Store Release."""

    for flag, given in (("--content-digest", content_digest), ("--analysis-map", analysis_map)):
        if given and output_format is not ReportFormat.json:
            # Refused, not dropped: a caller asking for the key must never get a page
            # without it that it could mistake for an answer.
            raise typer.BadParameter(f"{flag} needs --format json")
    if output_format is ReportFormat.json:
        typer.echo(json.dumps(
            _info_json(store_path, fingerprint, content_digest, analysis_map), sort_keys=True
        ))
        return
    _echo_info_text(open_store(store_path).manifest, _regions_summary(store_path))


def _info_json(
    store_path: Path, fingerprint: bool, content_digest: bool, analysis_map: bool
) -> dict[str, Any]:
    """`info`'s JSON object. With `--content-digest`, every read behind it, the manifest's
    included, lies inside one guarded inventory of the release (`guarded_release`): the
    metadata and both digests describe one observation, or a refusal is printed instead.
    A map the table cannot state is refused the same way, digest or not (#596)."""
    if not content_digest:
        try:
            return _info_payload(store_path, fingerprint, None, analysis_map)
        except AnalysisMapError as exc:
            typer.echo(f"error: {store_path}: {type(exc).__name__}: {exc}", err=True)
            raise typer.Exit(1) from exc
    from opengwasdb.store.fingerprint import FingerprintError, guarded_release

    try:
        with guarded_release(store_path) as inventory:
            payload = _info_payload(store_path, fingerprint, inventory, analysis_map)
    except FingerprintError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc
    except Exception as exc:
        # A caller that asked for the digest reads stdout as an answer: an invalid Store
        # (an unreadable or unsupported manifest, say) is a named refusal, never a traceback
        # beside a half-written page. The release held still, or this would be that change.
        typer.echo(f"error: {store_path}: {type(exc).__name__}: {exc}", err=True)
        raise typer.Exit(1) from exc
    return payload


def _info_payload(
    store_path: Path, fingerprint: bool, inventory: "ReleaseInventory | None",
    analysis_map: bool = False,
) -> dict[str, Any]:
    from opengwasdb.store.fingerprint import digest_of

    store = open_store(store_path)
    manifest = store.manifest
    regions = _regions_summary(store_path)
    return {
        "store_id": manifest.store_id,
        "release_id": manifest.release_id,
        "format_version": manifest.format_version,
        "primary_layout": manifest.primary_layout.value,
        "association_coverage": manifest.association_coverage.value,
        "completion_state": manifest.completion_state.value,
        "reference_assembly": manifest.reference_assembly,
        "encoding": manifest.encoding.to_manifest(),
        "opengwasdb_version": __version__,
        **({} if regions is None else {"regions": regions}),
        **_info_provenance(store, fingerprint, analysis_map),
        **({} if inventory is None else {"content_digest": digest_of(inventory)}),
    }


def _echo_info_text(manifest: "StoreManifest", regions: dict[str, Any] | None) -> None:
    """`info`'s text output: one `key: value` line each, as a walkthrough quotes them."""
    typer.echo(f"store_id: {manifest.store_id}")
    typer.echo(f"release_id: {manifest.release_id}")
    typer.echo(f"format_version: {manifest.format_version}")
    typer.echo(f"primary_layout: {manifest.primary_layout.value}")
    typer.echo(f"association_coverage: {manifest.association_coverage.value}")
    typer.echo(f"completion_state: {manifest.completion_state.value}")
    typer.echo(f"reference_assembly: {manifest.reference_assembly}")
    # The encoding a release declares is what its bytes mean (ADR 0037), so it
    # belongs next to format_version rather than being something an operator
    # has to open manifest.json to see.
    encoding = manifest.encoding
    scale = "" if encoding.z.scale is None else f" (scale 1/{encoding.z.scale})"
    eaf = encoding.eaf.kind
    if encoding.eaf.residual_range is not None:
        eaf += f" (range +/-{encoding.eaf.residual_range:g})"
    if encoding.eaf.reference:
        eaf += " + reference"
    # Named only when the release has the plane, so every other release's line
    # reads as it always did (ADR 0067).
    n = "" if encoding.n is None else f", n={encoding.n.kind}"
    typer.echo(
        f"encoding: z={encoding.z.kind}{scale}, se={encoding.se.kind}, eaf={eaf}{n}"
    )
    if regions is not None:
        typer.echo(_regions_line(regions))
    # The package version, not the store's: it names the build that will read
    # this release, which is what a bug report needs and what a release
    # checkout and a nightly one differ in (issue #333). Last, so the lines a
    # walkthrough quotes above it keep their order.
    typer.echo(f"opengwasdb_version: {__version__}")


def _info_provenance(
    store: "OpenGWASDBStore", fingerprint: bool, analysis_map: bool = False
) -> dict[str, Any]:
    """The manifest and parent identity the Registry verifies before publication."""
    from opengwasdb.store.fingerprint import release_fingerprint
    from opengwasdb.store_reader.format import carries_cpra

    manifest = store.manifest
    # Resolved once: each `analyses_path` re-reads the release's scope, manifests and all.
    path = store.analyses_path
    table = _read_mapped_table(path) if analysis_map else read_analyses(path)
    payload: dict[str, Any] = {"provenance": manifest.provenance, "n_analyses": len(table.rows)}
    if analysis_map:
        # The table `n_analyses` counts, read once, and the manifest already parsed: a map
        # and a count of two reads could describe two tables.
        payload["analysis_map"] = _analysis_map(table, path, manifest.provenance)
    if carries_cpra(manifest.format_version):
        payload["cpra_normal_form"] = manifest.cpra_normal_form_entry
    if fingerprint:
        payload["fingerprint"] = release_fingerprint(store.path)
    return payload


class AnalysisMapError(ValueError):
    """`analyses.tsv` does not number its Analyses, so `info --analysis-map` states no map
    from it (#596)."""


#: The findings an `AnalysisMapError` names before it counts the rest.
_NAMED_MAP_FINDINGS = 10


def _analysis_map(
    table: "AnalysesTable", source: Path, provenance: Any
) -> list[dict[str, str | int]]:
    """Each Analysis's `analysis_id` and `analysis_index`, in `analysis_index` order: the
    physical order of the Analysis axis, whatever the table's row order (spec §7a, as
    `splice-release` reads it), for opengwas/opengwasdb-stores#626 (#596).

    Only a table that numbers its Analyses has one: `validate`'s `analyses.analysis_index`
    and `analyses.analysis_id` findings, the same parse and messages, plus an id that is
    blank or missing and a table of no Analysis, which no map can state. The table
    must also hold the count the manifest records apart from it (`_recorded_count_faults`):
    a copy cut at a row boundary still numbers its rows 0..n-1. Any of them refuses the
    whole map: a partial one would read as the release. An id is the string written;
    nothing is read but the table and the manifest `info` already holds.
    """
    findings = _analysis_map_findings(table, source)
    if not findings:
        findings = _recorded_count_faults(table, provenance)
    if findings:
        more = len(findings) - _NAMED_MAP_FINDINGS
        rest = [f"and {more} more"] if more > 0 else []
        raise AnalysisMapError(f"{source}: " + "; ".join(findings[:_NAMED_MAP_FINDINGS] + rest))
    by_index = {int(row["analysis_index"]): row["analysis_id"] for row in table.rows}
    return [{"analysis_id": by_index[i], "analysis_index": i} for i in range(len(by_index))]


def _read_mapped_table(path: Path) -> "AnalysesTable":
    """`info`'s one read of `analyses.tsv`, for a map: a table that is not UTF-8 text, as a
    copy cut inside a multi-byte id is, is refused by name rather than raised (#596)."""
    try:
        return read_analyses(path)
    except UnicodeDecodeError as exc:
        raise AnalysisMapError(
            f"{path} is not UTF-8 text (byte {exc.object[exc.start:exc.end].hex()}: "
            f"{exc.reason}), so no row of it is read as an Analysis"
        ) from None


def _recorded_count_faults(table: "AnalysesTable", provenance: Any) -> list[str]:
    """Why `table` does not hold the Analyses the manifest counted apart from it: a
    spliced release's last `provenance.lineage` entry (`manifest.lineage`, spec §2b), else
    the builder's `provenance.n_analyses`, which every 0.4.0 builder records in the Hybrid's
    manifest and its Dense Component's. A manifest with neither states no map: the rows
    alone cannot show they are all of them (#596)."""
    recorded = provenance if isinstance(provenance, dict) else {}
    if "lineage" in recorded:
        from opengwasdb.validation.rules.release import lineage_faults

        return lineage_faults(recorded["lineage"], lambda: table.rows)
    counted = recorded.get("n_analyses")
    if counted is None:
        return ["manifest.json records no Analysis count apart from analyses.tsv (neither "
                "provenance.n_analyses nor a splice's provenance.lineage), so its rows "
                "cannot be shown to be all of them"]
    if isinstance(counted, bool) or not isinstance(counted, int):
        return [f"provenance.n_analyses is {counted!r}, not an Analysis count"]
    if counted != len(table.rows):
        return [f"provenance.n_analyses is {counted}, but analyses.tsv holds {len(table.rows)}"]
    return []


def _analysis_map_findings(table: "AnalysesTable", source: Path) -> list[str]:
    """Why `table` states no map (`_analysis_map`). A header without exactly one column of
    each key, or a row that stops before its index, is refused at once: a dict reader keeps
    the last of two same-named columns, so the rows would silently hold the other one."""
    from opengwasdb.validation.rules.analyses import (
        analysis_id_findings,
        analysis_index_findings,
    )

    _refuse_ambiguous_map_keys(table, source)
    findings = [*analysis_index_findings(table), *analysis_id_findings(table)]
    findings += [
        f"analyses.tsv row with analysis_index {row.get('analysis_index')} has no analysis_id"
        for row in table.rows if not (row.get("analysis_id") or "").strip()
    ]
    if not table.rows:
        findings.append("analyses.tsv holds no Analysis")
    return findings


def _refuse_ambiguous_map_keys(table: "AnalysesTable", source: Path) -> None:
    """Refuse a key column the header names other than once, and a record cut short: one
    with fewer cells than the header, which a dict reader fills with None. A cell left
    blank is a value; a missing one says the record ended early, in its id perhaps, so no
    cell of it is taken as written. `validate`'s rules read neither as a finding."""
    for column in ("analysis_index", "analysis_id"):
        n = table.fieldnames.count(column)
        if n == 0:
            raise AnalysisMapError(f"{source} has no {column} column")
        if n > 1:
            raise AnalysisMapError(
                f"{source}: the header names {column} {n} times, so which column holds it "
                "is not stated"
            )
    _refuse_records_cut_short(table, source)


def _refuse_records_cut_short(table: "AnalysesTable", source: Path) -> None:
    """Refuse a record with fewer cells than the header (`_refuse_ambiguous_map_keys`)."""
    short = [(number, missing[0]) for number, row in enumerate(table.rows, start=1)
             if (missing := [name for name in table.fieldnames if row.get(name) is None])]
    if short:
        number, column = short[0]
        raise AnalysisMapError(
            f"{source}: analyses.tsv row {number} stops before {column} ({len(short)} row(s) "
            "cut short): a record cut short is not read as an Analysis"
        )


# Issue #315: validation's band pass. A module-level singleton, as above, so it adds
# no B008 finding.
_VALIDATE_WORKERS_OPTION = typer.Option(
    1,
    "--n-workers",
    "--workers",
    min=1,
    help=(
        "Fork process-pool size for the association scans -- each Dense grid's bands, "
        "each association sequence's windows and its variant index's -- and a 0.4.0 "
        "Store Variant Table's row blocks, one a worker at a time, capped by a quarter "
        "of available memory; the report is the same at any size. Other checks run in "
        "one process."
    ),
)


# Issue #599: a splice's passes (planning, its proof, validate) run on every usable CPU
# unless told otherwise: parallel by default (CONTRIBUTING, Performance is the product).
_SPLICE_WORKERS_OPTION = typer.Option(
    None,
    "--n-workers",
    "--workers",
    min=1,
    show_default="the CPUs this process may use",
    help=(
        "Fork process-pool size for the splice's banded passes (planning's dropped-failure "
        "count, the proof's Dense cells) and validate's association scan, capped by a "
        "quarter of available memory; the answer is the same at any size."
    ),
)


# ADR 0106 §2: the Assigned Ancestry -> LD Store mapping the Clumps are written and
# re-checked with. An input, never a default the engine holds.
_LD_STORE_HELP = (
    "ANCESTRY=PATH: the LD Store the Analyses whose assigned_ancestry is ANCESTRY are "
    "clumped against; repeat it for each ancestry (ADR 0106 §2)."
)
_VALIDATE_LD_STORE_OPTION = typer.Option(
    None,
    "--ld-store",
    help=_LD_STORE_HELP + " Given, the clumps.reclump rule re-clumps a seeded sample.",
)
_CLUMP_LD_STORE_OPTION = typer.Option(..., "--ld-store", help=_LD_STORE_HELP)
# Owner, 7 Dec 2026: Unassigned Analyses are clumped as an ancestry the Build Recipe names. An
# input, recorded in the Clumps attribute, never a default the engine holds (ADR 0106 §2).
_UNASSIGNED_ANCESTRY_OPTION = typer.Option(
    None,
    "--unassigned-ancestry",
    help="ANCESTRY: clump the Analyses whose assigned_ancestry is blank as ANCESTRY, which must "
    "also have an --ld-store. Recorded in the Clumps; analyses.tsv keeps the blank. Without "
    "it, they are not clumped.",
)
# ADR 0109: an ancestry's Y Store, the males-only LD or Genotype Store its Analyses' Y rows
# are clumped against. Without one, Y rows are absent from the ancestry's LD Store and marked
# so.
_LD_STORE_Y_HELP = (
    "ANCESTRY=PATH: the Y Store (a males-only LD Store or Genotype Store of chromosome Y, or a "
    "Genotype Store of format 0.3.0 holding Y under its own males-only mask) the Y "
    "rows of the Analyses whose assigned_ancestry is ANCESTRY are clumped against; ANCESTRY "
    "must also have an --ld-store (ADR 0109). Without one, their Y rows are marked absent. Not "
    "needed when ANCESTRY's --ld-store is a Genotype Store of format 0.3.0 holding Y: its Y rows "
    "are clumped against it, and another Y Store beside it is refused (ADR 0113)."
)
_LD_STORE_Y_OPTION = typer.Option(None, "--ld-store-y", help=_LD_STORE_Y_HELP)
# An ancestry's MT Store, the LD or Genotype Store of MT alone built from MT's own keep (the
# unrelated keep less the samples with no chrM call), routed as the Y Store is.
_LD_STORE_MT_HELP = (
    "ANCESTRY=PATH: the MT Store (an LD Store or Genotype Store of chromosome MT alone, of either "
    "sex, or a Genotype Store of format 0.3.0 holding MT under its own mask) the MT rows of "
    "the Analyses whose assigned_ancestry is ANCESTRY are clumped against; "
    "ANCESTRY must also have an --ld-store (ADR 0109). Without one, their MT rows are marked "
    "absent. Not needed when ANCESTRY's --ld-store is a Genotype Store of format 0.3.0 holding "
    "MT: its MT rows are clumped against it, and another MT Store beside it is refused "
    "(ADR 0113)."
)
_LD_STORE_MT_OPTION = typer.Option(None, "--ld-store-mt", help=_LD_STORE_MT_HELP)
_VALIDATE_SEED_OPTION = typer.Option(
    0,
    "--fidelity-seed",
    help=(
        "Seed of the sample of Analyses clumps.reclump re-clumps, given --ld-store "
        "(spec §20.0), of the rows variant_table.ref_alt and variant_table.indel_left_aligned "
        "read against --byte-genome, and of those variant_table.rsid_dbsnp reads against "
        "--dbsnp (§20.0a); 0 unless given."
    ),
)
_VALIDATE_BYTE_GENOME_OPTION = typer.Option(
    None,
    "--byte-genome",
    help=(
        "The Byte Genome a 0.4.0 release's CPRAs were formed against (spec §20.1): given, "
        "variant_table.ref_alt checks a sample of the release's REFs against it and "
        "variant_table.indel_left_aligned a sample of its indels; without it both are "
        "recorded as not run. A Byte Genome whose sequence digest is not the release's "
        "fails the rule. A release before 0.4.0 is not judged by either."
    ),
)
_VALIDATE_DBSNP_OPTION = typer.Option(
    None,
    "--dbsnp",
    help=(
        "The derived dbSNP table (`derive-dbsnp-rsids`) a 0.4.0 release's rsids were joined "
        "from (spec §20.0a): given, variant_table.rsid_dbsnp checks a sample of them "
        "against it; without it the rule is recorded as not run."
    ),
)


def _ld_store_mapping(values: list[str] | None, option: str = "--ld-store") -> dict[str, str]:
    """`--ld-store ANCESTRY=PATH` values as a mapping; a malformed or repeated one is refused."""
    mapping: dict[str, str] = {}
    for value in values or []:
        ancestry, separator, location = value.partition("=")
        if not separator or not ancestry.strip() or not location.strip():
            raise typer.BadParameter(f"{option} {value!r} is not ANCESTRY=PATH")
        if ancestry in mapping:
            raise typer.BadParameter(f"{option} names {ancestry!r} twice")
        mapping[ancestry] = location
    return mapping


def _given_mapping(values: list[str] | None, option: str) -> dict[str, str] | None:
    """`_ld_store_mapping`, or None when the option was not given."""
    return _ld_store_mapping(values, option) or None


@app.command("clump")
def clump_command(
    store_path: Path,
    ld_store: list[str] = _CLUMP_LD_STORE_OPTION,
    ld_store_y: list[str] | None = _LD_STORE_Y_OPTION,
    ld_store_mt: list[str] | None = _LD_STORE_MT_OPTION,
    unassigned_ancestry: str | None = _UNASSIGNED_ANCESTRY_OPTION,
) -> None:
    """Clump a 0.3.0, 0.3.1 or 0.4.0 Store Release's 5e-8 tier in place: the Clumps, n_loci_5e8 and
    n_unclumped_5e8 (spec §18.1, ADR 0106). Prints what it did as JSON."""
    from opengwasdb.clumps import ClumpRefusal, clump_store

    y_stores = _ld_store_mapping(ld_store_y, "--ld-store-y")
    mt_stores = _ld_store_mapping(ld_store_mt, "--ld-store-mt")
    try:
        run = clump_store(store_path, _ld_store_mapping(ld_store), y_stores, mt_stores,
                          unassigned_as=unassigned_ancestry)
    except ClumpRefusal as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc
    typer.echo(json.dumps(run.as_dict(), sort_keys=True))


@app.command("validate")
def validate_command(
    store_path: Path,
    output_format: ReportFormat = _REPORT_FORMAT_OPTION,
    n_workers: int = _VALIDATE_WORKERS_OPTION,
    ld_store: list[str] | None = _VALIDATE_LD_STORE_OPTION,
    fidelity_seed: int = _VALIDATE_SEED_OPTION,
    ld_store_y: list[str] | None = _LD_STORE_Y_OPTION,
    ld_store_mt: list[str] | None = _LD_STORE_MT_OPTION,
    byte_genome: Path | None = _VALIDATE_BYTE_GENOME_OPTION,
    dbsnp: Path | None = _VALIDATE_DBSNP_OPTION,
) -> None:
    """Validate a local Store Release."""

    from opengwasdb.validation import validate_store
    result = validate_store(
        store_path, n_workers=n_workers, ld_stores=_given_mapping(ld_store, "--ld-store"),
        fidelity_seed=fidelity_seed, ld_stores_y=_given_mapping(ld_store_y, "--ld-store-y"),
        ld_stores_mt=_given_mapping(ld_store_mt, "--ld-store-mt"),
        byte_genome=byte_genome, dbsnp=dbsnp,
    )
    if output_format is ReportFormat.json:
        # `findings` names the rule behind each record, and the skips beside the
        # failures and warnings: a rule that had nothing to judge is not a pass, and
        # the three keys that predate it cannot say so (spec §20.1, issue #378).
        typer.echo(json.dumps(result.verdict(), sort_keys=True))
        if not result.ok:
            raise typer.Exit(1)
        return

    for warning in result.warnings:
        typer.echo(f"warning: {warning}", err=True)
    if result.ok:
        typer.echo("valid")
        return
    for error in result.errors:
        typer.echo(f"error: {error}", err=True)
    raise typer.Exit(1)


@app.command("repair-eaf-chunks")
def repair_eaf_chunks_command(store_path: Path) -> None:
    """Rechunk EAF baseline/reference arrays in an existing store in place."""
    repaired = repair_eaf_chunks(store_path)
    if not repaired:
        typer.echo("already repaired")
        return
    for item in repaired:
        typer.echo(f"{item.array}: {item.old_chunk} -> {item.new_chunk}")


@app.command("audit-eaf-orientation")
def audit_eaf_orientation_command(
    store_path: Path,
    eaf_reference: Path = typer.Option(..., help=_EAF_REFERENCE_HELP),
    eaf_reference_ancestry: str | None = typer.Option(None, help=_EAF_ANCESTRY_HELP),
    n_sites: int = typer.Option(
        DEFAULT_SAMPLE_SITES, help="How many variants to correlate over"
    ),
) -> None:
    """Re-run the EAF orientation check over a built store's stored frequencies.

    `validate` checks the evidence a build recorded, because a Store Release
    must be readable without the panel it was built against. This re-derives the
    answer from the store's own arrays, which is how a store built before the
    check existed gets one -- and how a recorded `passed` gets tested against a
    second reference rather than taken on trust (issue #115).

    Exits non-zero when an Analysis correlates negatively, or when the audit
    does not reproduce what the store recorded. An Analysis whose frequencies are the
    LD panel's is not checked, and is listed under `panel_frequencies` (ADR 0123).
    """
    from opengwasdb.validation.eaf_audit import audit_eaf_orientation

    result = audit_eaf_orientation(
        store_path,
        eaf_reference,
        ancestry=eaf_reference_ancestry,
        n_sites=n_sites,
    )
    typer.echo(
        json.dumps(
            {
                "store_path": str(store_path),
                "recorded": result.recorded,
                "disagreements": list(result.disagreements),
                "panel_frequencies": [e.analysis_id for e in result.report.panel_frequencies],
                **result.report.provenance(),
            },
            indent=2,
            sort_keys=True,
        )
    )
    if result.ok:
        return
    for evidence in result.report.failures:
        typer.echo(
            f"error: analysis {evidence.analysis_id} reports EAF against the other "
            f"allele (r = {evidence.r:+.4f} over {evidence.n_overlap} variants)",
            err=True,
        )
    for analysis_id in result.disagreements:
        typer.echo(
            f"error: analysis {analysis_id} recorded "
            f"{result.recorded.get(analysis_id)!r} but this audit did not reproduce it",
            err=True,
        )
    raise typer.Exit(1)


_OBSERVED_VIEW_SEED_HELP = (
    "Seed of the sample (chunk-rows for Dense and Hybrid, Analyses for Ragged), kept in the verdict"
)
_OBSERVED_VIEW_RANDOM_HELP = (
    "Random chunk-rows to compare, besides the fixed strata; for a Hybrid, also the Overflow "
    "Analyses to compare; for a Ragged, the Analyses to compare"
)
_OBSERVED_VIEW_PANEL_HELP = (
    "Ragged only, required for a Ragged pair: the --ld-panel root complete-ragged was run "
    "with; retained regions are rebuilt from it. Refused (exit 2) for a Dense or Hybrid pair"
)
_OBSERVED_VIEW_ANCESTRY_HELP = (
    "Ragged only: the --ancestry complete-ragged was run with; defaults to the target "
    "manifest's, and is refused if it differs. Refused (exit 2) for a Dense or Hybrid pair"
)
_BUILD_RAGGED_REGIONS_HELP = (
    "The Release Bundle's region table (sidecars/sparse_regions.tsv; columns analysis_id, "
    "region_id, region_kind, chromosome, start, end, source_genome_build), checked and "
    "written into the Store as regions.tsv. Its cis and significant_trans rows are the "
    "regions complete-ragged fills; a Store whose coverage is not cis is not completed "
    "without it"
)
_BUILD_SSF_WORKERS_HELP = (
    "Sources the effect-consistency check reads at once, before the ingest (#510); "
    "the ingest reads one Analysis at a time"
)


@app.command("check-observed-view")
def check_observed_view_command(
    source_path: Path,
    target_path: Path,
    seed: Annotated[int, typer.Option(help=_OBSERVED_VIEW_SEED_HELP)],
    output: Annotated[Path, typer.Option(help="Where to write the JSON verdict")],
    n_random: Annotated[int, typer.Option(min=0, help=_OBSERVED_VIEW_RANDOM_HELP)] = 1000,
    ld_panel: Annotated[Path | None, typer.Option(help=_OBSERVED_VIEW_PANEL_HELP)] = None,
    ancestry: Annotated[str | None, typer.Option(help=_OBSERVED_VIEW_ANCESTRY_HELP)] = None,
) -> None:
    """Check that a Reference-Completed Store reproduces the Observed-Only Store it came from.

    Maps every source variant into the completed axis (exhaustive), then compares
    whole source chunk-rows across all Analyses (sampled): each observed cell must
    have identical Z, SE and EAF and not be marked imputed, no missing cell may be
    observed, and no inserted panel row may carry an observed cell (stores ADR 0037).
    A Hybrid pair is compared across its Dense Component and Overflow. There, an
    inserted row may carry an observed cell only as a crossover: a source Overflow
    association that completion moved onto a panel row it added, which must equal
    its source value through the Dense Component's codec.

    A Ragged pair is compared by ALID over a seeded sample of Analyses: each
    source-observed association must be in the target with identical Z, SE and
    EAF, the target must hold no observed association the source lacks, and each
    imputed or added missing association must lie in one of its Analysis's
    regions (a non-admitted Analysis holds none), rebuilt as complete-ragged built
    them from the source's regions.tsv: --ld-panel is required, and --ancestry, if
    given, must be the target's. Neither is accepted for a Dense or Hybrid pair:
    it is refused (exit 2), not ignored.

    Exits 0 when everything agrees and 1 when anything does not; the verdict is
    written to --output either way. Exits 2 without a verdict when the pair
    cannot be checked: a mixed-layout pair, or a layout the check does not
    support (it checks Dense, Hybrid and Ragged pairs), a source that is not
    Observed-Only, a target that is not Reference-Completed, a Store whose arrays
    cannot be opened or decoded, or, for a Ragged pair, no --ld-panel, a panel
    or ancestry the target does not record, or a source regions.tsv complete-ragged
    would refuse, or none where the source's coverage is not cis.
    """
    from opengwasdb.validation.observed_view import ObservedViewRefused, check_observed_view

    if not output.parent.is_dir():
        # Checked up front: the comparison takes minutes, and its verdict must not be lost.
        raise typer.BadParameter(f"{output.parent} is not a directory", param_hint="--output")
    try:
        verdict = check_observed_view(
            source_path, target_path, seed=seed, n_random=n_random,
            ld_panel=ld_panel, ancestry=ancestry,
        )
    except ObservedViewRefused as refusal:
        typer.echo(f"error: refused: {refusal}", err=True)
        raise typer.Exit(2) from refusal
    text = json.dumps(verdict.record, indent=2)
    output.write_text(text + "\n", encoding="utf-8")
    typer.echo(text)
    if verdict.passed:
        return
    for failure in verdict.failures:
        typer.echo(f"error: observed-view check failed: {failure}", err=True)
    raise typer.Exit(1)


@app.command("derive-byte-genome")
def derive_byte_genome_command(
    fasta: Annotated[
        Path, typer.Argument(help="The indexed FASTA (plain, or bgzipped with its .gzi)")
    ],
    output: Annotated[
        Path,
        typer.Argument(help="The byte genome's data file; its sidecar is <output>.json"),
    ],
    assembly: Annotated[
        str, typer.Option(help="The assembly the FASTA is, recorded in the sidecar")
    ] = "GRCh38",
) -> None:
    """Derive the byte genome CPRA formation reads REF from (ogquery ADR 0003; #517).

    Every primary contig of FASTA is written, upper-cased, by ogquery's
    `write_byte_genome`, with a sidecar recording the FASTA's path, SHA-256 and sequence
    digest, this command, the package version and the time. Nothing is published until
    the digest computed from the written bytes is the FASTA's, and an existing file is
    never overwritten. The output is what `--byte-genome PATH` names on a 0.4.0 build.
    """
    import shlex

    from ogquery.genome import ByteGenomeError

    from opengwasdb.variants.byte_genome import derive_byte_genome
    from opengwasdb.variants.fasta_sequence import UnindexedFasta

    # The derivation as asked, rebuilt from its arguments: the same however it was invoked.
    command = shlex.join(
        ["opengwasdb", "derive-byte-genome", str(fasta), str(output), "--assembly", assembly]
    )
    try:
        derived = derive_byte_genome(fasta, output, command=command, assembly=assembly)
    except (FileExistsError, UnindexedFasta, ByteGenomeError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    _echo_summary(
        {
            "path": str(derived.path),
            "sidecar": str(derived.sidecar),
            "sequence_digest": derived.sequence_digest,
            "data_sha256": derived.data_sha256,
            "source_sha256": derived.source_sha256,
            "contigs": derived.contigs,
            "bases": derived.bases,
        }
    )


@app.command("convert-variant-reference")
def convert_variant_reference_command(
    source: Annotated[Path, typer.Argument(help="A version-1 (reference-first) Variant Reference")],
    output: Annotated[
        Path,
        typer.Argument(
            help="The version-2 list; <output>.dispositions.tsv and <output>.json are beside it"
        ),
    ],
    byte_genome: Annotated[
        Path, typer.Option("--byte-genome", help="The GRCh38 byte genome the CPRAs are spelt on")
    ],
) -> None:
    """Convert a version-1 Variant Reference to version 2 for a 0.4.0 build (stores#577).

    Each key is spelt as a CPRA on the byte genome (ADR 0108): a sorted SNV is respelt REF
    first and an indel left-aligned. Two keys onto one CPRA merge; a key the genome refuses
    is refused. Both are listed in the dispositions sidecar, and the provenance records the
    input, the genome, the counts, the versions and the cost. The list is checked against the
    genome as a build checks an axis, and an existing output is never overwritten.
    """
    from opengwasdb.build.resolve_manifest import _get_git_hash  # private: ADR 0045's one owner
    from opengwasdb.variants.reference import UnsupportedReferenceVersion, convert_variant_reference

    try:
        report = convert_variant_reference(
            source, output, byte_genome=byte_genome, engine_commit=_get_git_hash()
        )
    except (FileExistsError, UnsupportedReferenceVersion, ValueError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    _echo_summary(
        {
            "output": str(report.output),
            "dispositions": str(report.dispositions),
            "provenance": str(report.provenance),
            "read": report.read,
            "kept": report.kept,
            "respelt": report.respelt,
            "merged": report.merged,
            "refused": report.refused,
        }
    )


@app.command("build-dense")
def build_dense_command(
    output_path: Path,
    manifest: Path = _BUILD_DENSE_MANIFEST_OPTION,
    association_coverage: AssociationCoverage = GWAS_ONLY_COVERAGE_OPTION,
    store_id: str = typer.Option(...),
    release_id: str = typer.Option(...),
    reference_assembly: str = typer.Option(
        "GRCh37",
        help="The assembly the sources are in and the Store records; build-dense does not lift",
    ),
    overwrite: bool = typer.Option(False),
    admission_record: Path = _ADMISSION_RECORD_OPTION,
    byte_genome: Path | None = _BYTE_GENOME_OPTION,
    dbsnp: _BUILD_DBSNP_OPTION = None,
) -> None:
    """Build a Dense Observed-Only store from a manifest of association TSVs.

    --manifest is the build manifest every builder takes, one row per Analysis:
    its source_file is that Analysis's association TSV (associations only, read as
    opengwasdb.association-tsv), and the manifest declares its label, Trait
    Ontology, attribution, effect scale and MAF filter. A row's source_assembly
    must be --reference-assembly, which a row that omits the column takes.

    --admission-record names where Association Admission's record goes (#357).
    """

    from opengwasdb.build.observed import build_dense_observed_from_manifest
    result = build_dense_observed_from_manifest(
        manifest,
        output_path,
        store_id=store_id,
        release_id=release_id,
        reference_assembly=reference_assembly,
        overwrite=overwrite,
        admission_record=admission_record,
        association_coverage=association_coverage,
        byte_genome=byte_genome, dbsnp=dbsnp,
    )
    typer.echo(
        json.dumps(
            {
                "output_path": str(result.output_path),
                "n_variants": result.n_variants,
                "n_analyses": result.n_analyses,
                "association_coverage": _written_association_coverage(result.output_path),
            },
            sort_keys=True,
        )
    )


def _extract_manifest_reference(
    manifest_path: Path,
    output_path: Path,
    *,
    defaults: tuple[str | None, str | None, str | None],
    chain_file: Path | None,
    failure_threshold: float,
    n_workers: int,
    union: "UnionOptions",
    byte_genome: Path | None,
    dbsnp: Path | None = None,
) -> "VariantReferenceExtraction":
    """Extract the Variant Reference of a manifest's sources, naming the manifest
    when there is none.

    ``defaults`` are the reader capability, source assembly and Column Map the
    manifest's rows default to. Routing reads sources, not manifests, so the
    manifest's path is put back into its refusal here, where it is known.
    """
    from opengwasdb.layouts.build_manifest import read_manifest
    from opengwasdb.variants.routing import EmptyReferenceError, extract_variant_reference
    capability, assembly, column_map = defaults
    rows = read_manifest(
        manifest_path, default_source_reader_capability=capability,
        default_source_assembly=assembly, column_map=column_map,
    )
    if not rows:
        raise ValueError(f"manifest {manifest_path} contains no rows to extract a reference from")
    try:
        return extract_variant_reference(
            [row.source for row in rows], output_path, chain_file=chain_file,
            failure_threshold=failure_threshold, n_workers=n_workers, union=union,
            byte_genome=byte_genome, dbsnp=dbsnp,
        )
    except EmptyReferenceError as exc:
        raise ValueError(f"manifest {manifest_path} yielded no hg38 variants to reference") from exc


_EXTRACTION_DBSNP_OPTION = Annotated[Path | None, typer.Option(
    "--dbsnp",
    help="The derived dbSNP rsid table a version-2 extraction keeps and drops by, as the "
    "build that reads it will; required with --byte-genome",
)]


@app.command("extract-variant-reference")
def extract_variant_reference_command(
    manifest_path: Path,
    output_path: Annotated[
        Path, typer.Option("--output-path", help="Where to write the artifact")
    ],
    chain_file: Annotated[
        Path | None, typer.Option(help="hg19->hg38 chain file")
    ] = None,
    n_workers: Annotated[
        int, typer.Option(help="Fork pool size for the variant union")
    ] = 1,
    liftover_failure_threshold: Annotated[
        float, typer.Option(help="Maximum hg19 liftover failure rate")
    ] = 0.01,
    source_reader_capability: Annotated[
        str | None,
        typer.Option(
            callback=_validate_source_reader_capability, help=_SOURCE_READER_CAPABILITY_HELP
        ),
    ] = None,
    source_assembly: Annotated[
        str | None,
        typer.Option(callback=_validate_source_assembly, help=_SOURCE_ASSEMBLY_HELP),
    ] = None,
    window_size_mb: Annotated[
        float, typer.Option(help="Genomic window size in megabases")
    ] = DEFAULT_WINDOW_SIZE_MB,
    reduction_batch_size: Annotated[
        int, typer.Option(help="Shards merged per reduction task")
    ] = DEFAULT_REDUCTION_BATCH_SIZE,
    map_spill_records: Annotated[
        int,
        typer.Option(
            help="Variants a map worker buffers before spilling its window shards"
        ),
    ] = DEFAULT_MAP_SPILL_RECORDS,
    column_map: _COLUMN_MAP_OPTION = None,
    byte_genome: Annotated[Path | None, typer.Option(
        help="Verify this GRCh38 Byte Genome and extract a version-2 CPRA Variant Reference."
    )] = None,
    dbsnp: _EXTRACTION_DBSNP_OPTION = None,
) -> None:
    """Extract a manifest's variant axis as *.variant-ref.tsv.gz (#187)."""
    from opengwasdb.variants.routing import UnionOptions
    result = _extract_manifest_reference(
        manifest_path, output_path,
        defaults=(source_reader_capability, source_assembly, column_map),
        chain_file=chain_file, failure_threshold=liftover_failure_threshold, n_workers=n_workers,
        union=UnionOptions(window_size_mb, reduction_batch_size, map_spill_records),
        byte_genome=byte_genome, dbsnp=dbsnp,
    )
    _echo_summary(
        {
            "output_path": str(result.output_path),
            "n_variants": result.n_variants,
            "n_source_keys": result.n_source_keys,
            "n_rsids": result.n_rsids,
        }
    )


_BUILD_WORKERS_HELP = (
    "Requested process-pool size for Pass 1, Pass 2 and residual EAF encoding; "
    "memory and band counts cap the encode pool"
)


_INCREMENT_OF_OPTION = typer.Option(
    None, "--increment-of", help="The Reference-Completed release this Increment is for.",
)
_INCREMENT_SOURCE_RECORD_OPTION = typer.Option(
    None, "--source-record", help="The Registry's JSON attestation of the completed SOURCE.",
)


@app.command("build-dense-vcf")
def build_dense_vcf_command(
    manifest_path: Path,
    output_path: Path,
    association_coverage: AssociationCoverage = GWAS_ONLY_COVERAGE_OPTION,
    store_id: str = typer.Option(...),
    release_id: str = typer.Option(...),
    increment_of: Path | None = _INCREMENT_OF_OPTION,
    source_record: Path | None = _INCREMENT_SOURCE_RECORD_OPTION,
    overwrite: bool = typer.Option(False),
    n_workers: int = typer.Option(1, help=_BUILD_WORKERS_HELP),
    chunk_variants: _CHUNK_VARIANTS_OPTION = DEFAULT_CHUNK_SHAPE[0],
    chunk_analyses: _CHUNK_ANALYSES_OPTION = DEFAULT_CHUNK_SHAPE[1],
    eaf_reference: Path | None = typer.Option(None, help=_EAF_REFERENCE_HELP),
    eaf_reference_ancestry: str | None = typer.Option(None, help=_EAF_ANCESTRY_HELP),
    allow_unverified_eaf: bool = typer.Option(False, help=_ALLOW_UNVERIFIED_HELP),
    source_reader_capability: str | None = typer.Option(
        None, callback=_validate_source_reader_capability, help=_SOURCE_READER_CAPABILITY_HELP
    ),
    source_assembly: str | None = typer.Option(
        None, callback=_validate_source_assembly, help=_SOURCE_ASSEMBLY_HELP
    ),
    variant_reference: Annotated[Path | None, typer.Option(help=_VARIANT_REFERENCE_HELP)] = None,
    column_map: _COLUMN_MAP_OPTION = None,
    admission_record: Path = _ADMISSION_RECORD_OPTION,
    byte_genome: Path | None = _BYTE_GENOME_OPTION,
    dbsnp: _BUILD_DBSNP_OPTION = None,
) -> None:
    """Build a Dense Observed-Only store from a manifest of GWAS-VCF files.

    MANIFEST_PATH is a TSV with columns: trait_id, file_path, trait_name, n,
    stored_effect_scale (issue #17), original_sd_method, and original_sd (issue #18).
    VCF files are hg19 by default; liftover to hg38 is applied inline.
    --source-reader-capability and --source-assembly supply per-release defaults (#174).
    --variant-reference supplies a precomputed axis (#185). With --byte-genome,
    Pass 1 verifies its recorded routes under each source's REF declarations.
    A 0.3.0 build still harvests rsids for rows the reference leaves unnamed (#255, #258).
    --column-map reads opengwasdb.column-map rows through a Column Map (#281).
    --association-coverage states what the release retains: a Dense release can
    carry only `gwas`, its default (issue #298). --admission-record names where
    Association Admission's record goes (#357).
    --increment-of builds an Increment on that Dense release's own Variant Axis, dropping and
    counting a row it has no place for; --source-record attests what it lacks (ADR 0125 §2).
    """
    result = _dense_vcf_build_or_refuse(
        manifest_path, output_path, store_id=store_id, release_id=release_id,
        association_coverage=association_coverage,
        overwrite=overwrite, n_workers=n_workers, chunk_shape=(chunk_variants, chunk_analyses),
        eaf_reference=eaf_reference, eaf_reference_ancestry=eaf_reference_ancestry,
        allow_unverified_eaf=allow_unverified_eaf,
        source_reader_capability=source_reader_capability, source_assembly=source_assembly,
        variant_reference=variant_reference, column_map=column_map,
        admission_record=admission_record, byte_genome=byte_genome, dbsnp=dbsnp,
        increment_of=increment_of, source_record=_read_source_record(source_record),
    )
    _echo_summary({
        "output_path": str(result.output_path),
        "n_variants": result.n_variants,
        "n_analyses": result.n_analyses,
        "association_coverage": _written_association_coverage(result.output_path),
    })


def _read_source_record(path: Path | None) -> dict[str, Any] | None:
    """The attestation ``--source-record`` names, or None."""
    return None if path is None else json.loads(path.read_text(encoding="utf-8"))


def _dense_vcf_build_or_refuse(
    manifest_path: Path, output_path: Path, **options: Any
) -> "DenseBuildResult":
    """`build_dense_from_vcf_manifest`, an Increment it cannot pin to its SOURCE reported as
    a bad parameter."""
    from opengwasdb.layouts.dense.build_vcf import build_dense_from_vcf_manifest

    with _increment_refusals():
        return build_dense_from_vcf_manifest(manifest_path, output_path, **options)


@contextmanager
def _increment_refusals() -> Iterator[None]:
    """Present a Dense Increment's refused pin as an option error."""
    from opengwasdb.layouts.increment import PinError

    try:
        yield
    except PinError as exc:
        raise typer.BadParameter(str(exc), param_hint="--increment-of") from exc


@app.command("build-hybrid")
def build_hybrid_command(
    manifest_path: Path,
    output_path: Path,
    association_coverage: AssociationCoverage = GWAS_ONLY_COVERAGE_OPTION,
    reference_panel: _REFERENCE_PANEL_OPTION = None,
    variant_reference: Annotated[Path | None, typer.Option(help=_VARIANT_REFERENCE_HELP)] = None,
    store_id: str = typer.Option(...),
    release_id: str = typer.Option(...),
    overwrite: bool = typer.Option(False),
    checkpoint: _CHECKPOINT_OPTION = False,
    resume: Annotated[bool, typer.Option("--resume", help=_RESUME_HELP)] = False,
    n_workers: int = typer.Option(1, help=_BUILD_WORKERS_HELP),
    eaf_reference: Path | None = typer.Option(None, help=_EAF_REFERENCE_HELP),
    eaf_reference_ancestry: str | None = typer.Option(None, help=_EAF_ANCESTRY_HELP),
    allow_unverified_eaf: bool = typer.Option(False, help=_ALLOW_UNVERIFIED_HELP),
    chunk_variants: _CHUNK_VARIANTS_OPTION = DEFAULT_CHUNK_SHAPE[0],
    chunk_analyses: _CHUNK_ANALYSES_OPTION = DEFAULT_CHUNK_SHAPE[1],
    capability: _SOURCE_READER_CAPABILITY_OPTION = None,
    assembly: _SOURCE_ASSEMBLY_OPTION = None,
    column_map: _COLUMN_MAP_OPTION = None,
    on_rsid_conflict: _ON_RSID_CONFLICT_OPTION = RsidConflictPolicy.REFUSE,
    admission_record: Path = _ADMISSION_RECORD_OPTION,
    byte_genome: Path | None = _BYTE_GENOME_OPTION,
    dbsnp: _BUILD_DBSNP_OPTION = None,
    increment_of: Path | None = _INCREMENT_OF_OPTION,
    source_record: Path | None = _INCREMENT_SOURCE_RECORD_OPTION,
) -> None:
    """Build a Hybrid store (Dense Component + Ragged Overflow) from a VCF manifest.

    MANIFEST_PATH is a TSV with columns: trait_id, file_path, trait_name, n,
    stored_effect_scale (#17), original_sd_method, and original_sd (#18). On-panel variants
    fill the Dense Component; off-panel variants go to Ragged Overflow, and one with no usable
    association is dropped from the axis (#257). --variant-reference supplies a precomputed
    axis and source map (#186); with --byte-genome, Pass 1 verifies its recorded routes under
    each source's REF declarations. Give --reference-panel alone for a two-pass build.
    --source-reader-capability and --source-assembly supply per-release defaults (#174).
    --checkpoint keeps a resumable record of each phase (#227); --resume continues it.
    --column-map reads opengwasdb.column-map rows (#281). --on-rsid-conflict decides a
    variant its sources name differently (#306). A Hybrid release carries only `gwas`
    coverage (#298). --admission-record names Association Admission's record (#357).
    --increment-of builds an Increment for `splice-release --add`, pinned by --source-record
    (ADR 0112 §3).
    """
    if (byte_genome is None) != (dbsnp is None):
        raise typer.BadParameter("--dbsnp and --byte-genome must be supplied together")
    res = _hybrid_build_or_refuse(
        manifest_path, output_path, reference_panel=reference_panel,
        variant_reference=variant_reference, association_coverage=association_coverage,
        store_id=store_id, release_id=release_id, overwrite=overwrite, n_workers=n_workers,
        chunk_shape=(chunk_variants, chunk_analyses), eaf_reference=eaf_reference,
        eaf_reference_ancestry=eaf_reference_ancestry, allow_unverified_eaf=allow_unverified_eaf,
        source_reader_capability=capability, source_assembly=assembly, checkpoint=checkpoint,
        resume=resume, column_map=column_map, on_rsid_conflict=on_rsid_conflict,
        admission_record=admission_record, byte_genome=byte_genome, dbsnp=dbsnp,
        increment_of=increment_of,
        source_record=_read_source_record(source_record),
    )
    _echo_hybrid_result(res)


def _hybrid_build_or_refuse(
    manifest_path: Path, output_path: Path, **options: Any
) -> "HybridBuildResult":
    """`build_hybrid_from_vcf_manifest`, an unpinned Increment or a dbSNP input it refuses
    reported as a bad parameter."""
    from opengwasdb.layouts.hybrid.build import build_hybrid_from_vcf_manifest
    from opengwasdb.layouts.hybrid.increment import PinError
    from opengwasdb.variants.dbsnp import DbsnpError

    try:
        return build_hybrid_from_vcf_manifest(manifest_path, output_path, **options)
    except (PinError, DbsnpError) as exc:
        raise typer.BadParameter(str(exc)) from exc


def _echo_hybrid_result(res: "HybridBuildResult") -> None:
    """Echo one Hybrid build's summary as the CLI's JSON contract."""
    _echo_summary(
        dict(
            output_path=str(res.output_path),
            n_variants=res.n_variants,
            n_analyses=res.n_analyses,
            n_panel=res.n_panel,
            n_off_panel=res.n_off_panel,
            n_overflow=res.n_overflow,
            n_off_panel_without_association=res.n_off_panel_without_association,
            rsid_conflicts=res.rsid_conflicts.as_dict(),
            association_coverage=_written_association_coverage(res.output_path),
        )
    )


@app.command("build-hybrid-from-catalogue")
def build_hybrid_from_catalogue_command(
    catalogue_path: Path,
    output_path: Path,
    association_coverage: AssociationCoverage = GWAS_ONLY_COVERAGE_OPTION,
    reference_panel: Path = typer.Option(..., help="Dense Component Variant Reference"),
    store_id: str = typer.Option(...),
    release_id: str = typer.Option(...),
    stored_effect_scale: str = typer.Option(
        ..., help="Effect scale for every kept Analysis (issue #17): sd, log_or, or log_hazard"
    ),
    original_sd_method: str = typer.Option(
        ...,
        help=(
            "Phenotype-SD provenance for every kept Analysis (issue #18), e.g. "
            "declared_standardised, source_provided, estimated_from_source_maf, "
            "estimated_from_reference_maf, estimated_from_beta_distribution, binary_trait"
        ),
    ),
    ancestry: str = typer.Option("EUR", help="Assigned Ancestry to subset the Catalogue to"),
    original_sd: float | None = typer.Option(
        None,
        help=(
            "Phenotype SD to rescale by (issue #18); required when --original-sd-method is "
            "source_provided or one of the estimated_from_* tiers, omitted otherwise"
        ),
    ),
    overwrite: bool = typer.Option(False),
    n_workers: int = typer.Option(1, help="Fork-based process pool size for Pass 2"),
    chunk_variants: _CHUNK_VARIANTS_OPTION = DEFAULT_CHUNK_SHAPE[0],
    chunk_analyses: _CHUNK_ANALYSES_OPTION = DEFAULT_CHUNK_SHAPE[1],
    eaf_reference: Path | None = typer.Option(None, help=_EAF_REFERENCE_HELP),
    eaf_reference_ancestry: str | None = typer.Option(None, help=_EAF_ANCESTRY_HELP),
    allow_unverified_eaf: bool = typer.Option(False, help=_ALLOW_UNVERIFIED_HELP),
    column_map: _COLUMN_MAP_OPTION = None,
    admission_record: Path = _ADMISSION_RECORD_OPTION,
    byte_genome: Path | None = _BYTE_GENOME_OPTION,
    dbsnp: _BUILD_DBSNP_OPTION = None,
) -> None:
    """Build a Hybrid release from Catalogue rows with the requested Assigned Ancestry.

    Supply --byte-genome and its derived --dbsnp table together for format 0.4.0.
    """
    from opengwasdb.ancestry.subset import build_hybrid_from_catalogue

    subset = build_hybrid_from_catalogue(
        catalogue_path, output_path,
        reference_panel=reference_panel, store_id=store_id, release_id=release_id,
        stored_effect_scale=stored_effect_scale, original_sd_method=original_sd_method,
        ancestry=ancestry, original_sd=original_sd, overwrite=overwrite,
        n_workers=n_workers, chunk_shape=(chunk_variants, chunk_analyses),
        eaf_reference=eaf_reference, eaf_reference_ancestry=eaf_reference_ancestry,
        allow_unverified_eaf=allow_unverified_eaf, column_map=column_map,
        association_coverage=association_coverage, admission_record=admission_record,
        byte_genome=byte_genome, dbsnp=dbsnp,
    )
    _echo_summary(
        {
            "output_path": str(output_path),
            "association_coverage": _written_association_coverage(output_path),
            "ancestry": subset.ancestry,
            "subset_filter": subset.subset_filter,
            "n_total": subset.n_total,
            "n_kept": subset.n_kept,
            "catalogue_version": subset.catalogue_version,
        }
    )


@app.command("assign-ancestry")
def assign_ancestry_command(
    manifest_path: Path,
    catalogue_path: Path,
    reference_build: _REFERENCE_BUILD_OPTION,
    ancestry_reference: Path = typer.Option(
        ..., help="Ancestry Reference Panel: ref_freqs.hg38.tsv.gz"
    ),
    ancestry_groups: Path = typer.Option(
        ..., help="Fine→super-population map: ancestry_groups.tsv"
    ),
    source_build: _SOURCE_BUILD_OPTION = None,
    chain_file: _CHAIN_FILE_OPTION = None,
    maf_floor: float = typer.Option(0.01, help="Drop reference variants below this MAF"),
    tau: float = typer.Option(0.50, help="Gate: min dominant super-population proportion"),
    delta: float = typer.Option(0.20, help="Gate: min margin over the runner-up"),
    n_min: int = typer.Option(5_000, help="Gate: min overlapping reference sites"),
    residual_max: float = typer.Option(0.06, help="Gate: max RMS NNLS residual"),
    orientation_flip_r: float = typer.Option(
        -0.5,
        help=(
            "Gate: at or below this correlation against the reference consensus, an "
            "Analysis's EAF is reported as mis-oriented rather than as a residual failure"
        ),
    ),
    n_workers: int = typer.Option(1, "--n-workers", "--workers", help="Fork process-pool size"),
    catalogue_version: str = typer.Option("v1", help="Recorded in the Catalogue"),
    reference_version: str = typer.Option(
        "", help="Reference version stamp (default: reference filename)"
    ),
) -> None:
    """Annotate a raw source manifest into the versioned Analysis Catalogue.

    MANIFEST_PATH is a TSV with columns trait_id, file_path, trait_name, n and
    optional reported_population and source_reader_capability columns. AF is
    extracted at the reference sites (targeted, parallel), fit to the fine
    reference by NNLS, aggregated to super-populations, and gated into an
    Assigned Ancestry or Unassigned. Non-EUR/Unassigned Analyses are retained
    (parked) in the Catalogue.

    source_reader_capability selects the Source Format reader (issue #115); it
    defaults to opengwasdb.gwas-vcf, the only format this could read before, so
    a manifest written without the column keeps its meaning. Set it to
    opengwasdb.gwas-ssf or opengwasdb.finngen-r13 to assign a tabular family --
    without it those sources cannot be checked against reference frequencies at
    all, which is how GCST003566's inverted EAF column went unexamined.

    Every Analysis must declare ``source_genome_build`` (or the normalised
    ``source_assembly`` alias), unless --source-build supplies an explicit
    fallback. --reference-build is always explicit. A mismatch is refused
    before scanning unless GWAS-VCF's supported hg19→hg38 path has a readable
    --chain-file; builds are never guessed from the VCF header or filename.

    Each Analysis's EAF orientation is recorded in the Catalogue
    (eaf_orientation, eaf_orientation_r): an Analysis whose frequencies are
    anti-correlated with the reference is left Unassigned with
    gate_reason=eaf_orientation, which is the signal to exclude the source or
    report it upstream rather than to loosen a threshold.
    """
    _run_assign_ancestry(
        manifest_path, catalogue_path, ancestry_reference, ancestry_groups,
        reference_build, source_build, chain_file, maf_floor, tau, delta, n_min,
        residual_max, orientation_flip_r, n_workers, catalogue_version, reference_version,
    )


def _run_assign_ancestry(
    manifest_path: Path, catalogue_path: Path, ancestry_reference: Path,
    ancestry_groups: Path, reference_build: str, source_build: str | None,
    chain_file: Path | None, maf_floor: float, tau: float, delta: float,
    n_min: int, residual_max: float, orientation_flip_r: float, n_workers: int,
    catalogue_version: str, reference_version: str,
) -> None:
    from opengwasdb.ancestry.mixture import Gates
    from opengwasdb.ancestry.pipeline import annotate_catalogue, read_source_manifest
    from opengwasdb.ancestry.reference import load_reference
    reference = load_reference(ancestry_reference, ancestry_groups, maf_floor=maf_floor)
    gates = Gates(tau, delta, n_min, residual_max, orientation_flip_r=orientation_flip_r)
    source_rows = read_source_manifest(
        manifest_path, default_source_genome_build=source_build
    )
    rows = annotate_catalogue(
        source_rows, reference, gates, catalogue_path,
        catalogue_version=catalogue_version,
        ancestry_reference_version=reference_version or ancestry_reference.name,
        reference_build=reference_build, chain_file=chain_file, n_workers=n_workers,
    )
    n_assigned = sum(row.assignment.assigned_ancestry is not None for row in rows)
    _echo_summary(
        {
            "catalogue_path": str(catalogue_path),
            "n_analyses": len(rows),
            "n_assigned": n_assigned,
            "n_parked": len(rows) - n_assigned,
            "superpops": reference.superpops,
        }
    )


@app.command("estimate-phenotype-sd")
def estimate_phenotype_sd_command(
    manifest_path: Path,
    out_path: Path,
    af_source: AfSource = _AF_SOURCE_OPTION,
    af_reference: Path | None = _AF_REFERENCE_OPTION,
    af_reference_ancestry: str | None = _AF_REFERENCE_ANCESTRY_OPTION,
    n_workers: int = _N_WORKERS_OPTION,
) -> None:
    """Estimate a phenotype SD per Analysis from a canonical analyses.tsv.

    MANIFEST_PATH is the registry's canonical `analyses.tsv` (ADR 0034), read
    through the same column-alias resolver `assign-ancestry` uses. Each row's
    `source_file`/`source_reader_capability` resolves a `SourceReader`, which
    is read once for the se/af/beta evidence its caller-chosen
    `original_sd_method` needs -- no arrays on the command line.

    Output is a TSV keyed by analysis_id with the shared-core `analyses.tsv`
    spellings (analysis_id, original_sd, original_sd_method,
    original_sd_dispersion, notes), so a caller merges a column rather than
    translating a table. A missing or unusable `sample_size` reports
    `unavailable` rather than a fabricated estimate. This command computes the
    number; the tier, the tolerance, and whether a disagreement blocks a
    release stay registry decisions (ADR 0029).
    """
    from opengwasdb.build.phenotype_sd_pipeline import (
        estimate_manifest_phenotype_sd,
        load_af_reference,
        read_sd_manifest,
        write_sd_estimates,
    )
    if af_source is AfSource.reference and af_reference is None:
        raise typer.BadParameter("--af-source reference requires --af-reference")
    reference = (
        load_af_reference(af_reference, ancestry=af_reference_ancestry)
        if af_source is AfSource.reference and af_reference is not None
        else None
    )
    rows = read_sd_manifest(manifest_path)
    estimates = estimate_manifest_phenotype_sd(
        rows,
        af_source=af_source,
        af_reference=reference,
        n_workers=n_workers,
    )
    write_sd_estimates(out_path, estimates)
    _echo_summary(
        {
            "out_path": str(out_path),
            "n_analyses": len(estimates),
            "n_estimated": sum(
                1 for e in estimates if e.original_sd_method != "unavailable"
            ),
        }
    )


@app.command("resolve-analyses")
def resolve_analyses_command(
    manifest_path: Annotated[
        Path,
        typer.Argument(
            help="Path to canonical analyses.tsv manifest",
            exists=True,
            dir_okay=False,
            readable=True,
        ),
    ],
    records_dir: Annotated[
        Path,
        typer.Argument(
            help="Directory to write versioned per-Analysis JSON records and index",
        ),
    ],
    ancestry_reference: Annotated[
        Path,
        typer.Option(
            "--ancestry-reference",
            help="Ancestry Reference Panel: ref_freqs.hg38.tsv.gz",
            exists=True,
            dir_okay=False,
            readable=True,
        ),
    ],
    ancestry_groups: Annotated[
        Path,
        typer.Option(
            "--ancestry-groups",
            help="Fine→super-population map: ancestry_groups.tsv",
            exists=True,
            dir_okay=False,
            readable=True,
        ),
    ],
    reference_build: _REFERENCE_BUILD_OPTION,
    source_build: _SOURCE_BUILD_OPTION = None,
    chain_file: _CHAIN_FILE_OPTION = None,
    extraction_panel: Annotated[
        Path | None,
        typer.Option(
            "--extraction-panel",
            help="Variant list or QC panel file for bounded ancestry extraction",
        ),
    ] = None,
    variant_reference: Annotated[Path | None, typer.Option(help="Hybrid axis overlap")] = None,
    af_reference: Annotated[
        list[str] | None,
        typer.Option(
            "--af-reference",
            help=(
                "Reference frequency table (or LD panel) for reference-MAF SD tier, "
                "optionally keyed by ancestry as ANCESTRY=PATH (e.g. EUR=/path/to/ukb.tsv.gz). "
                "Can be repeated."
            ),
        ),
    ] = None,
    af_reference_ancestry: Annotated[
        str | None,
        typer.Option(
            "--af-reference-ancestry",
            help="Default ancestry population for unkeyed --af-reference (default: EUR)",
        ),
    ] = None,
    default_source_reader_capability: Annotated[
        str | None,
        typer.Option(
            "--default-source-reader-capability",
            help="Default reader capability for manifest rows omitting source_reader_capability",
        ),
    ] = None,
    maf_floor: Annotated[
        float,
        typer.Option(help="Drop reference variants below this MAF"),
    ] = 0.01,
    tau: Annotated[
        float,
        typer.Option(help="Gate: min dominant super-population proportion"),
    ] = 0.50,
    delta: Annotated[
        float,
        typer.Option(help="Gate: min margin over the runner-up"),
    ] = 0.20,
    n_min: Annotated[
        int,
        typer.Option(help="Gate: min overlapping reference sites"),
    ] = 5_000,
    residual_max: Annotated[
        float,
        typer.Option(help="Gate: max RMS NNLS residual"),
    ] = 0.06,
    orientation_flip_r: Annotated[
        float,
        typer.Option(
            help="Gate: orientation correlation threshold for mis-oriented EAF reporting",
        ),
    ] = -0.5,
    evidence_sample: Annotated[
        int,
        typer.Option(
            help="Max qualifying evidence rows to retain per Analysis for SD estimation",
        ),
    ] = DEFAULT_EVIDENCE_SAMPLE,
    max_ancestry_sites: int = _MAX_ANCESTRY_SITES_OPTION,
    max_rows: int | None = _MAX_ROWS_OPTION,
    n_workers: int = _N_WORKERS_OPTION,
    resume: Annotated[
        bool,
        typer.Option("--resume/--no-resume", help="Skip unchanged successful records"),
    ] = False,
    largest_first: Annotated[
        bool,
        typer.Option(
            "--largest-first/--manifest-order",
            help="Schedule larger sources first to avoid straggler tails",
        ),
    ] = True,
    reference_version: Annotated[
        str,
        typer.Option(help="Ancestry reference version stamp (default: reference filename)"),
    ] = "",
    column_map: _COLUMN_MAP_OPTION = None,
) -> None:
    """Resolve an entire analyses.tsv manifest into versioned per-Analysis records.

    Processes each Analysis in MANIFEST_PATH once using the bounded one-pass
    resolver (issue #207), producing an Assigned Ancestry and an estimated
    phenotype SD from a single source scan.

    Outputs are written to RECORDS_DIR as atomic {analysis_id}.json records
    plus a deterministic index.json. When --resume is active, successful records
    whose fingerprints (source content/mtime, tool version, references, extraction
    panel, gates, and method tiers) match the current run are preserved without
    re-executing. Missing, failed, or stale records are rerun.

    Source and reference builds are explicit and resume-fingerprinted. A manifest
    row may use source_genome_build (or its conflict-checked source_assembly alias),
    with --source-build only as an explicit fallback. Cross-build formats without
    an implemented liftover seam become controlled per-Analysis failures.

    Rows declaring source_reader_capability opengwasdb.column-map are read
    through --column-map, whose checksum joins their fingerprints (#281).

    The Ancestry Reference Panel and optional Hybrid axis are loaded once in the
    parent and fork-shared across workers. Source/parser/statistical errors are
    isolated to the affected Analysis; setup errors fail the command.
    """
    from opengwasdb.build.resolve_manifest import resolve_analyses_manifest
    try:
        summary = resolve_analyses_manifest(
            manifest_path=manifest_path,
            records_dir=records_dir,
            ancestry_reference=ancestry_reference,
            ancestry_groups=ancestry_groups,
            reference_build=reference_build,
            default_source_build=source_build,
            chain_file=chain_file,
            extraction_panel=extraction_panel,
            variant_reference=variant_reference,
            af_references=af_reference,
            af_reference_ancestry=af_reference_ancestry,
            default_source_reader_capability=default_source_reader_capability,
            maf_floor=maf_floor,
            tau=tau,
            delta=delta,
            n_min=n_min,
            residual_max=residual_max,
            orientation_flip_r=orientation_flip_r,
            evidence_sample=evidence_sample,
            max_ancestry_sites=max_ancestry_sites or None,
            max_rows=max_rows,
            n_workers=n_workers,
            resume=resume,
            largest_first=largest_first,
            reference_version=reference_version,
            column_map=column_map,
        )
    except (ValueError, FileNotFoundError, TypeError, OSError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc

    _echo_summary(summary.as_dict())


@app.command("route-catalogue")
def route_catalogue_command(
    catalogue_path: Path,
    coverage_path: Path,
    out_path: Path,
    min_variants: int = typer.Option(
        500_000, help="Genome-wide coverage floor for store eligibility"
    ),
) -> None:
    """Add routing + coverage columns to an assignment Catalogue.

    Combines AF-recovered ancestry with a Reported-Population fallback and a
    genome-wide coverage gate (min variants, all autosomes, no single-chromosome
    concentration). Writes routing_ancestry, routing_source, and store_eligible so a
    build is the filter ``routing_ancestry == EUR and store_eligible``. Low-coverage
    Analyses keep their ancestry but are flagged store_eligible=false (not dropped).
    """
    from opengwasdb.ancestry.routing import finalize_catalogue

    tally = finalize_catalogue(
        catalogue_path, coverage_path, out_path, min_variants=min_variants
    )
    typer.echo(
        json.dumps(
            {
                "out_path": str(out_path),
                "store_eligible": tally["kept"],
                "rescued_via_reported": tally["reported_fallback"],
                "dropped_no_ancestry": tally["dropped_ancestry"],
                "dropped_low_coverage": tally["dropped_coverage"],
            },
            sort_keys=True,
        )
    )


@app.command("calibrate-ancestry")
def calibrate_ancestry_command(
    catalogue_path: Path,
    tau: float = typer.Option(None, help="If set with --out, relabel with this τ"),
    delta: float = typer.Option(None, help="If set with --out, relabel with this δ"),
    n_min: int = typer.Option(None, help="Overlap gate for relabel (default: keep)"),
    residual_max: float = typer.Option(None, help="Residual gate for relabel (default: keep)"),
    out: Path = typer.Option(None, help="Write a relabelled Catalogue with chosen gates"),
    report: Path = typer.Option(None, help="Write the disagreement report TSV"),
) -> None:
    """Cross-tabulate Assigned vs Reported Population and (optionally) relabel.

    Prints the Assigned×Reported cross-tab and operating-point counts and lists the
    Analyses where a routable Reported ancestry disagrees with the Assigned one.
    With --out and --tau/--delta it re-applies the chosen gates from the stored
    statistics (no AF re-extraction) and writes a relabelled, gate-stamped
    Catalogue. Reported Population calibrates/audits only — it never routes.
    """
    from opengwasdb.ancestry import calibrate
    from opengwasdb.ancestry.mixture import Gates

    with open(catalogue_path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)

    typer.echo(calibrate.format_crosstab(calibrate.crosstab(rows)))
    typer.echo("")
    op = calibrate.operating_point(rows)
    typer.echo(
        f"reported-EUR admitted as EUR: {op['reported_eur_admitted_eur']}/{op['reported_eur']}; "
        f"reported-Mixed → Unassigned: {op['reported_mixed_unassigned']}/{op['reported_mixed']}"
    )

    conflicts = calibrate.disagreements(rows)
    typer.echo(f"disagreements (Assigned ≠ Reported): {len(conflicts)}")
    if report is not None:
        calibrate.write_disagreements(report, conflicts)
        typer.echo(f"disagreement report → {report}")

    if out is not None:
        if tau is None or delta is None:
            raise typer.BadParameter("--tau and --delta are required with --out")
        base = Gates()
        gates = Gates(
            tau=tau,
            delta=delta,
            n_min=n_min if n_min is not None else base.n_min,
            residual_max=residual_max if residual_max is not None else base.residual_max,
        )
        relabelled = calibrate.relabel(rows, gates)
        calibrate.write_rows(out, relabelled, fieldnames)
        n_assigned = sum(1 for r in relabelled if r["assigned_ancestry"] != "Unassigned")
        typer.echo(
            f"relabelled with τ={tau} δ={delta}: {n_assigned}/{len(relabelled)} assigned → {out}"
        )


#: Completion's pools share the memory cap (#321; the LD blocks #599); Dense Top-Hit
#: scans also cap the requested count by the number of bands (#435).
_DENSE_WORKERS_HELP = (
    "Process-pool size (default: every usable CPU) for LD blocks, checkpoint merge, "
    "band write and Dense Top-Hit scan; each pool is capped by a quarter of available "
    "memory, and the scan also by the number of bands"
)
_HYBRID_WORKERS_HELP = (
    "Process-pool size (default: every usable CPU) for the Dense Component's LD blocks, "
    "checkpoint merge, band write and Top-Hit scans; each pool is capped by a quarter of "
    "available memory, and the scans also by the number of bands"
)
_RAGGED_WORKERS_HELP = (
    "Process-pool size (default: every usable CPU) for the LD blocks, then for the "
    "checkpoint merge, the Analyses' assembly and the CSR write; each runs fewer when a "
    "quarter of available memory holds fewer"
)

#: A completion command's ``--n-workers``: none given asks for every usable CPU
#: (`_default_workers`).
_DenseWorkers = Annotated[int | None, typer.Option(help=_DENSE_WORKERS_HELP)]
_HybridWorkers = Annotated[int | None, typer.Option(help=_HYBRID_WORKERS_HELP)]
_RaggedWorkers = Annotated[int | None, typer.Option(help=_RAGGED_WORKERS_HELP)]


#: The LD-panel options `complete-hybrid`, `complete-ragged` and `complete-dense` share.
#: The root is a ``str``: what the caller typed is what the completion records (``./panel/``
#: stays ``./panel/``), where a ``Path`` would have normalised it.
LdPanelRoot = Annotated[
    str, typer.Option(help="Root of LD panel (ld_dir/{ancestry}/{chr}/...)")
]
LdPanelAncestry = Annotated[str, typer.Option()]
LdPanelName = Annotated[
    str | None,
    typer.Option(
        help="A name for the LD panel, recorded beside its content digest; "
        "unset records the digest-derived id",
    ),
]


#: `--byte-genome` on `complete-dense`, `complete-ragged` and `complete-hybrid` (spec §2).
CompleteByteGenome = Annotated[
    Path | None,
    typer.Option(
        "--byte-genome",
        help=(
            "The GRCh38 Byte Genome a format 0.4.0 source's CPRAs were formed on (spec §2): "
            "required to complete a 0.4.0 source, whose panel rows are then keyed by CPRA and "
            "signed for ALT, and the completed release is 0.4.0. Refused with a source older "
            "than 0.4.0 (rebuild it at 0.4.0), and when its sequence digest is not the "
            "source's. Format 0.4.0 completion supports Dense and Hybrid sources."
        ),
    ),
]

def _panel_source(ld_panel: str, ancestry: str, ld_panel_id: str | None) -> "PanelSource":
    """The LD panel a completion command was asked for. Imported here: reading the panel's
    module loads pysam and scipy, which no query command may."""
    from opengwasdb.completion.ld_panel import PanelSource

    try:
        return PanelSource(ld_panel, ancestry, ld_panel_id)
    except ValueError as exc:
        raise typer.BadParameter(str(exc), param_hint="--ld-panel-id") from exc


def _completion_options(
    min_cor: float, release_id: str | None, n_workers: int | None, overwrite: bool,
) -> "CompletionOptions":
    """The tuning a completion command was given; ``thresh`` stays the completion's own
    unless the command has the option (see `_with_thresh`)."""
    from opengwasdb.completion.options import CompletionOptions

    return CompletionOptions(
        min_cor=min_cor, release_id=release_id or None, n_workers=_default_workers(n_workers),
        overwrite=overwrite,
    )


def _default_workers(n_workers: int | None) -> int:
    """The workers a command asks for: ``--n-workers`` where given, else every CPU this
    process may run on (`usable_cpus`, #599); each of its pools is then capped by memory.
    A completion's default, and `build-dense-rho`'s and `build-indexed-subset`'s."""
    from opengwasdb.encoding import memory

    return memory.usable_cpus() if n_workers is None else n_workers


def _timed(complete: Any, *args: Any, **kwargs: Any) -> tuple[Any, float]:
    """``complete(*args, **kwargs)`` and the seconds it took: a completion command's run."""
    import time

    started = time.time()
    return complete(*args, **kwargs), time.time() - started


def _with_thresh(
    options: "CompletionOptions", thresh: float, max_components: int | None = None
) -> "CompletionOptions":
    from dataclasses import replace

    return replace(options, thresh=thresh, max_components=max_components)


_MAX_COMPONENTS_OPTION = typer.Option(
    None, "--max-components", min=1,
    help="The most LD eigenvectors a block's fit keeps, below --thresh's count where a "
    "block needs more; recorded in the release's completion provenance.",
)


@app.command("complete-hybrid")
def complete_hybrid_command(
    source_path: Path,
    dest_path: Path,
    ld_panel: LdPanelRoot,
    ancestry: LdPanelAncestry = "EUR",
    ld_panel_id: LdPanelName = None,
    min_cor: float = typer.Option(0.7),
    thresh: float = typer.Option(0.9),
    max_components: int | None = _MAX_COMPONENTS_OPTION,
    release_id: str = typer.Option(None),
    n_workers: _HybridWorkers = None,
    overwrite: bool = typer.Option(False),
    byte_genome: CompleteByteGenome = None,
    dbsnp: Annotated[
        Path | None,
        typer.Option("--dbsnp", help="The 0.4.0 source's derived dbSNP rsid table."),
    ] = None,
    increment_of: Path | None = _INCREMENT_OF_OPTION,
    not_imputed: Annotated[
        Path | None,
        typer.Option(
            "--not-imputed",
            help="A JSON object of analysis_id to reason: Analyses the ancestry filter would "
            "complete that are left Observed-Only, recorded in completion.not_imputed (#579).",
        ),
    ] = None,
) -> None:
    """Reference-complete a Hybrid store — impute only the Dense Component.

    A format 0.4.0 completion checkpoints its Dense Component's LD blocks in
    .DEST_PATH.checkpoint beside DEST_PATH, which it keeps until the Hybrid is
    published: an interrupted run is resumed with complete-hybrid-resume, or
    discarded by running again with --overwrite."""
    from opengwasdb.completion.not_imputed import NotImputedError, read_not_imputed
    from opengwasdb.layouts.hybrid.complete import complete_hybrid_store

    try:
        named = None if not_imputed is None else read_not_imputed(not_imputed)
    except NotImputedError as exc:
        raise typer.BadParameter(str(exc), param_hint="--not-imputed") from exc
    with _hybrid_completion_errors("--increment-of", "--dbsnp"):
        result, elapsed = _timed(
            complete_hybrid_store, source_path, dest_path,
            _panel_source(ld_panel, ancestry, ld_panel_id),
            _with_thresh(
                _completion_options(min_cor, release_id, n_workers, overwrite),
                thresh, max_components,
            ),
            byte_genome=byte_genome,
            dbsnp=dbsnp,
            increment_of=increment_of,
            not_imputed=named,
        )
    _echo_hybrid_completion_result(result, elapsed)


@app.command("complete-hybrid-resume")
def complete_hybrid_resume_command(
    checkpoint_dir: Path,
    n_workers: _HybridWorkers = None,
) -> None:
    """Resume an interrupted format 0.4.0 complete-hybrid from its checkpoint directory.

    Takes only the checkpoint directory (.DEST_PATH.checkpoint); the source, destination,
    panel, options, Byte Genome, dbSNP table and --increment-of are those the interrupted run
    recorded there. It finishes the Dense Component from the LD blocks already checkpointed,
    then folds the panel crossovers and carries the Overflow through, as an uninterrupted run
    does. A changed source, panel, sample size, Observed MAF Floor or dbSNP file
    is refused by name: restore it, or rerun complete-hybrid with --overwrite."""
    from opengwasdb.layouts.hybrid.complete import resume_hybrid_completion

    with _hybrid_completion_errors("checkpoint_dir", "checkpoint_dir"):
        result, elapsed = _timed(
            resume_hybrid_completion, checkpoint_dir, n_workers=_default_workers(n_workers)
        )
    _echo_hybrid_completion_result(result, elapsed)


@contextmanager
def _hybrid_completion_errors(increment_hint: str, dbsnp_hint: str) -> Iterator[None]:
    """Present a Hybrid completion's Increment pin and dbSNP refusals as option errors."""
    from opengwasdb.completion.not_imputed import NotImputedError
    from opengwasdb.layouts.hybrid.increment import PinError
    from opengwasdb.variants.dbsnp import DbsnpError

    try:
        yield
    except PinError as exc:
        raise typer.BadParameter(str(exc), param_hint=increment_hint) from exc
    except DbsnpError as exc:
        raise typer.BadParameter(str(exc), param_hint=dbsnp_hint) from exc
    except NotImputedError as exc:
        raise typer.BadParameter(str(exc), param_hint="--not-imputed") from exc


def _echo_hybrid_completion_result(result: Any, elapsed: float) -> None:
    """Echo one Hybrid completion's summary, `complete-hybrid`'s and its resume's alike."""
    _echo_summary(
        {
            "output_path": str(result.output_path),
            "n_variants": result.n_variants,
            "n_analyses": result.n_analyses,
            "n_panel": result.n_panel,
            "n_off_panel": result.n_off_panel,
            "n_overflow": result.n_overflow,
            "n_imputed": result.n_imputed,
            **_below_floor(result.n_below_floor),
            "association_coverage": _written_association_coverage(result.output_path),
            "elapsed_s": round(elapsed, 1),
        },
    )


@contextmanager
def _ragged_dbsnp_errors() -> Iterator[None]:
    """Present a Ragged writer reference refusal as an option error."""
    from opengwasdb.variants.dbsnp import DbsnpError

    try:
        yield
    except DbsnpError as exc:
        raise typer.BadParameter(str(exc), param_hint="--dbsnp") from exc


@app.command("ld-panel-digest")
def ld_panel_digest_command(
    ld_panel: Annotated[
        Path, typer.Argument(help="Root of LD panel (ld_dir/{ancestry}/{chr}/...)")
    ],
    ancestry: LdPanelAncestry = "EUR",
    byte_genome: Annotated[Path | None, typer.Option(
        "--byte-genome",
        help=(
            "The Byte Genome the completion keys by: required for a CPRA-native panel "
            "(ADR 0114), which is refused, naming both digests, when it was generated on another. "
            "Given for a panel keyed on read, the digest is a 0.4.0 completion's, which hashes "
            "each block's provenance (its sample count); without it, a 0.3 completion's."
        ),
    )] = None,
) -> None:
    """Print the digest a completion against this panel records as
    `provenance.completion.ld_panel_digest`, by the one gate completion opens it through
    (ADR 0112 §12.6, ADR 0114 §2). The registry attests it in a splice's `--source-record`; it
    is never a build-time record. A panel with no chromosome directories is refused, and so is
    a CPRA-native panel without its `--byte-genome`, or one the gate refuses."""
    from ogquery.genome import ByteGenome

    from opengwasdb.completion.ld_panel import (
        LdPanelNotFoundError,
        check_panel_has_chromosomes,
        panel_digest,
    )

    try:
        check_panel_has_chromosomes(ld_panel, ancestry)
        if byte_genome is None:
            digest = panel_digest(ld_panel, ancestry)
        else:
            with ByteGenome.open(byte_genome) as genome:
                digest = panel_digest(ld_panel, ancestry, genome)
    except (LdPanelNotFoundError, ValueError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc
    typer.echo(digest)


_FILE_SETS_OPTION = Annotated[bool, typer.Option(
    "--file-sets",
    help="BESD_PREFIX is a table of file sets to build one Store from (ADR 0130): a TSV "
    "with besd_prefix and tissue columns and, where its indels' references are known, "
    "indel_references",
)]
_BESD_WORKERS_OPTION = Annotated[int | None, typer.Option(
    help="Forked workers (default: every usable CPU): the file sets read at once, and "
    "those the Store is written across; each pool is capped by a quarter of available "
    "memory",
)]
_ID_SEPARATOR_OPTION = Annotated[str, typer.Option(
    help="What joins a probe and its tissue in an Analysis id, <probe>::<tissue>",
)]


@app.command("build-ragged-besd")
def build_ragged_besd_command(
    besd_prefix: Path,
    output_path: Path,
    association_coverage: REQUIRED_COVERAGE_OPTION,
    store_id: str = typer.Option(...),
    release_id: str = typer.Option(...),
    analyses: Path | None = typer.Option(
        None, "--analyses", help="Optional analyses.tsv manifest with metadata"
    ),
    tissue: str | None = typer.Option(None),
    source_build: str = typer.Option("hg38"),
    chain_file: _CHAIN_FILE_OPTION = None,
    variant_reference: _LIFT_VARIANT_REFERENCE_OPTION = None,
    overwrite: bool = typer.Option(False),
    sample_size_table: _SAMPLE_SIZE_TABLE_OPTION = None,
    store_esi_eaf: _STORE_ESI_EAF_OPTION = False,
    eaf_reference: _BESD_EAF_REFERENCE_OPTION = None,
    eaf_reference_ancestry: str | None = typer.Option(None, help=_EAF_ANCESTRY_HELP),
    allow_unverified_eaf: bool = typer.Option(False, help=_ALLOW_UNVERIFIED_HELP),
    admission_record: Path = _ADMISSION_RECORD_OPTION,
    byte_genome: Path | None = _BYTE_GENOME_OPTION,
    dbsnp: _BUILD_DBSNP_OPTION = None,
    indel_references: _INDEL_REFERENCES_OPTION = None,
    file_sets: _FILE_SETS_OPTION = False,
    n_workers: _BESD_WORKERS_OPTION = None,
    id_separator: _ID_SEPARATOR_OPTION = "::",
) -> None:
    """Build a Ragged Observed-Only store from BESD files.

    BESD_PREFIX is the path without extension, or with --file-sets a table of several
    file sets, each with its own tissue, frequencies and indel references.
    --source-build hg19 lifts its coordinates to hg38. --analyses overlays Analytical
    and Attribution Metadata from a manifest.
    --association-coverage is required: the file set does not say what it retained
    (issue #298). --store-esi-eaf stores the .esi frequency per association, checked
    once against --eaf-reference (ADR 0067).
    Format 0.4.0 needs --byte-genome and its derived --dbsnp table, and drops an indel
    --indel-references does not name (ADR 0129).
    """
    shared: dict[str, Any] = {
        "store_id": store_id, "release_id": release_id,
        "association_coverage": association_coverage, "analyses_path": analyses,
        "overwrite": overwrite, "store_esi_eaf": store_esi_eaf, "eaf_reference": eaf_reference,
        "eaf_reference_ancestry": eaf_reference_ancestry,
        "allow_unverified_eaf": allow_unverified_eaf, "admission_record": admission_record,
        "byte_genome": byte_genome, "dbsnp": dbsnp, "n_workers": _default_workers(n_workers),
        "id_separator": id_separator,
    }
    one_set: dict[str, Any] = {
        "tissue": tissue or None, "chain_file": chain_file, "indel_references": indel_references,
        "variant_reference": variant_reference, "sample_size_table": sample_size_table,
    }
    if file_sets:
        _refuse_one_set_options(one_set, source_build, byte_genome, dbsnp)
    else:
        shared |= {"source_build": source_build, **one_set}
    _echo_ragged_summary(_build_besd(besd_prefix, output_path, shared, file_sets=file_sets))


def _build_besd(
    source: Path, output_path: Path, options: dict[str, Any], *, file_sets: bool
) -> RaggedBuildResult:
    from opengwasdb.layouts.ragged.build_besd import build_ragged_from_besd
    from opengwasdb.layouts.ragged.build_besd_sets import build_ragged_from_besd_sets

    with _ragged_dbsnp_errors():
        if file_sets:
            return build_ragged_from_besd_sets(source, output_path, **options)
        return build_ragged_from_besd(source, output_path, **options)


def _refuse_one_set_options(
    one_set: dict[str, Any], source_build: str, byte_genome: Path | None, dbsnp: Path | None
) -> None:
    """Refuse the options a build of several file sets has no one meaning for: each set's
    tissue and indel references are its table's, and the sets are on GRCh38, built at 0.4.0."""
    from opengwasdb.store_reader.assembly import normalise_build

    given = [f"--{name.replace('_', '-')}" for name, value in one_set.items() if value]
    if given:
        raise typer.BadParameter(f"{', '.join(given)} cannot be given with --file-sets (ADR 0130)")
    if normalise_build(source_build) != "hg38":
        raise typer.BadParameter("--file-sets are read on GRCh38, never lifted (ADR 0130)")
    if byte_genome is None or dbsnp is None:
        raise typer.BadParameter("--file-sets needs --byte-genome and --dbsnp (ADR 0130)")


@app.command("build-ragged-ssf")
def build_ragged_ssf_command(
    manifest_path: Path,
    filtered_dir: Path,
    output_path: Path,
    association_coverage: REQUIRED_COVERAGE_OPTION,
    store_id: str = typer.Option(...),
    release_id: str = typer.Option(...),
    overwrite: bool = typer.Option(False),
    eaf_reference: Path | None = typer.Option(None, help=_EAF_REFERENCE_HELP),
    eaf_reference_ancestry: str | None = typer.Option(None, help=_EAF_ANCESTRY_HELP),
    allow_unverified_eaf: bool = typer.Option(False, help=_ALLOW_UNVERIFIED_HELP),
    admission_record: Path = _ADMISSION_RECORD_OPTION,
    chain_file: _CHAIN_FILE_OPTION = None,
    liftover_failure_threshold: _LIFTOVER_FAILURE_THRESHOLD_OPTION = 0.01,
    regions: Annotated[Path | None, typer.Option(help=_BUILD_RAGGED_REGIONS_HELP)] = None,
    n_workers: int = typer.Option(1, help=_BUILD_SSF_WORKERS_HELP),
    byte_genome: Path | None = _BYTE_GENOME_OPTION,
    dbsnp: _BUILD_DBSNP_OPTION = None,
) -> None:
    """Build a Ragged Observed-Only store from filtered GWAS-SSF files.

    MANIFEST_PATH is a TSV with columns: analysis_index, analysis_id (or
    legacy trait_id), analysis_label (or legacy trait_name), trait_ontology_id,
    trait_ontology_label, trait_chr, trait_bp, sample_size (or legacy n),
    tissue, context, mhc, source_file (or legacy filtered_file),
    stored_effect_scale, original_sd_method (with original_sd for a rescaling
    method) and source_genome_build (or source_assembly). A row labelled
    ``sd`` must name a rescaling method or ``declared_standardised`` (#366).
    Every row must declare source_genome_build. The Store is GRCh38: a GRCh37
    (hg19) row is lifted to it by --chain-file, which it requires. The build fails when more than
    --liftover-failure-threshold of the lifted sites have no place on the
    chain; the Admission record counts them (`lift_unmapped`, `lift_ambiguous`).
    A build with any such row holds every Analysis's admitted rows in memory
    until the lift has placed them; a GRCh38-only build reads one at a time.

    FILTERED_DIR holds one filtered GWAS-SSF ``.tsv.gz`` per analysis (as
    produced by the opengwasdb-stores download+filter step). Relative
    source_file paths are joined to FILTERED_DIR; absolute paths are used
    directly.

    --association-coverage is required: the filter that produced FILTERED_DIR
    decided what the release retains, and the manifest cannot recover it (#298).
    --admission-record names where Association Admission's record goes (#357).
    --regions is the bundle's region table, written as regions.tsv (#430).
    For format 0.4.0, supply --byte-genome and its derived --dbsnp table together.
    """
    from opengwasdb.layouts.ragged.build_ssf import build_ragged_from_ssf

    with _ragged_dbsnp_errors():
        result = build_ragged_from_ssf(
            manifest_path, filtered_dir, output_path,
            store_id=store_id, release_id=release_id, association_coverage=association_coverage,
            overwrite=overwrite, eaf_reference=eaf_reference,
            eaf_reference_ancestry=eaf_reference_ancestry,
            allow_unverified_eaf=allow_unverified_eaf,
            admission_record=admission_record, chain_file=chain_file,
            liftover_failure_threshold=liftover_failure_threshold, regions=regions,
            n_workers=n_workers, byte_genome=byte_genome, dbsnp=dbsnp,
        )
    _echo_ragged_summary(result)


@app.command("complete-ragged")
def complete_ragged_command(
    source_path: Path,
    dest_path: Path,
    ld_panel: LdPanelRoot,
    ancestry: LdPanelAncestry = "EUR",
    ld_panel_id: LdPanelName = None,
    cis_window_bp: int = typer.Option(1_000_000),
    min_cor: float = typer.Option(0.7),
    release_id: str = typer.Option(None),
    n_workers: _RaggedWorkers = None,
    overwrite: bool = typer.Option(False),
    byte_genome: Annotated[
        Path | None, typer.Option("--byte-genome", help="The 0.4.0 source's GRCh38 Byte Genome."),
    ] = None,
    dbsnp: Annotated[
        Path | None, typer.Option("--dbsnp", help="The 0.4.0 source's derived dbSNP rsid table."),
    ] = None,
) -> None:
    """Produce a Reference-Completed ragged store from an observed-only store.

    Each Analysis is completed only inside its regions (issue #430), read from
    the source's regions.tsv: its cis region, the table's cis row or else the
    Trait position +/- --cis-window-bp, and its significant_trans rows. A source
    whose association_coverage is not cis must hold regions.tsv. An Analysis
    with no region is carried observed-only; a region no LD block overlaps is
    listed in the summary (regions_without_block).
    """
    from opengwasdb.layouts.ragged.complete import complete_ragged_store
    from opengwasdb.variants.dbsnp import DbsnpError

    try:
        result, elapsed = _timed(
            complete_ragged_store, source_path, dest_path,
            _panel_source(ld_panel, ancestry, ld_panel_id),
            _completion_options(min_cor, release_id, n_workers, overwrite),
            cis_window_bp=cis_window_bp, byte_genome=byte_genome, dbsnp=dbsnp,
        )
    except DbsnpError as exc:
        raise typer.BadParameter(str(exc), param_hint="--dbsnp") from exc
    _echo_ragged_completion_result(result, elapsed)


@app.command("complete-ragged-resume")
def complete_ragged_resume_command(
    checkpoint_dir: Path, n_workers: _RaggedWorkers = None,
) -> None:
    """Resume Ragged completion with the input identities recorded in CHECKPOINT_DIR."""
    from opengwasdb.layouts.ragged.complete import resume_ragged_completion
    from opengwasdb.variants.dbsnp import DbsnpError

    try:
        result, elapsed = _timed(
            resume_ragged_completion, checkpoint_dir, n_workers=_default_workers(n_workers)
        )
    except DbsnpError as exc:
        raise typer.BadParameter(str(exc), param_hint="checkpoint_dir") from exc
    _echo_ragged_completion_result(result, elapsed)


def _echo_ragged_completion_result(result: Any, elapsed: float) -> None:
    _echo_summary(
        {
            "output_path": str(result.output_path),
            "n_variants": result.n_variants,
            "n_analyses": result.n_analyses,
            "n_associations": result.n_associations,
            "n_imputed": result.n_imputed,
            "n_missing": result.n_missing,
            **_below_floor(result.n_below_floor),
            "n_regions_without_block": len(result.regions_without_block),
            "regions_without_block": list(result.regions_without_block),
            "association_coverage": _written_association_coverage(result.output_path),
            "elapsed_s": round(elapsed, 1),
        }
    )


def _echo_dense_completion_result(result: Any, elapsed: float) -> None:
    """Echo one Dense completion's summary as the CLI's JSON contract.

    One helper for `complete-dense` and `complete-dense-resume`: the two print
    the same contract, and a key added to one of two copied payloads is a
    consumer reading `null` (#294).
    """
    _echo_summary(
        {
            "output_path": str(result.output_path),
            "n_variants": result.n_variants,
            "n_analyses": result.n_analyses,
            "n_imputed": result.n_imputed,
            "n_missing_off_panel": result.n_missing_off_panel,
            "n_missing_imputation_failed": result.n_missing_imputation_failed,
            **_below_floor(result.n_below_floor),
            "association_coverage": _written_association_coverage(result.output_path),
            "elapsed_s": round(elapsed, 1),
        }
    )


@app.command("extract-observed")
def extract_observed_command(
    source_path: Path,
    dest_path: Path,
    byte_genome: Annotated[
        Path, typer.Option(help="The Byte Genome the release's CPRAs were formed on (spec §2)")
    ],
    dbsnp: Annotated[
        Path, typer.Option(help="The derived dbSNP rsid table the release was named from")
    ],
    release_id: Annotated[
        str | None, typer.Option(help="Default: the source's release id with -observed appended")
    ] = None,
    n_workers: Annotated[
        int | None, typer.Option(min=1, help="Forked workers; default every CPU, capped by memory")
    ] = None,
) -> None:
    """Write a completed release's observed associations as an Observed-Only release.

    For completing a published Dense or Hybrid Store again, against another LD panel or
    with other options, without building it from its study files: complete-dense or
    complete-hybrid takes the release this writes as it takes a build's (ADR 0126). Every
    observed association keeps its stored codes; the imputed ones, the variants no Analysis
    observes, the Clumps, the Rho Matrix and the Indexed Variant Subsets are left out.

    SOURCE_PATH, a Reference-Completed format 0.4.0 release, is only read. DEST_PATH must not
    exist. check-observed-view DEST_PATH SOURCE_PATH then proves the one is the observed view
    of the other. It repairs nothing: a wrong observed value is carried as it is stored."""
    from opengwasdb.completion.extract_observed import ExtractionError, extract_observed

    with _hybrid_completion_errors("source_path", "--dbsnp"):
        try:
            result, elapsed = _timed(
                extract_observed, source_path, dest_path, byte_genome=byte_genome, dbsnp=dbsnp,
                release_id=release_id, n_workers=_default_workers(n_workers),
            )
        except ExtractionError as exc:
            raise typer.BadParameter(str(exc)) from exc
    _echo_summary({
        "output_path": str(result.output_path), "release_id": result.release_id,
        "n_analyses": result.n_analyses, "n_variants": result.n_variants,
        "n_variants_dropped": result.n_variants_dropped, "n_dense_rows": result.n_dense_rows,
        "n_observed_dense": result.n_observed_dense, "n_overflow": result.n_overflow,
        "elapsed_s": round(elapsed, 1),
    })


@app.command("complete-dense")
def complete_dense_command(
    source_path: Path,
    dest_path: Path,
    ld_panel: LdPanelRoot,
    ancestry: LdPanelAncestry = "EUR",
    min_cor: float = typer.Option(0.7),
    thresh: float = typer.Option(0.9),
    max_components: int | None = _MAX_COMPONENTS_OPTION,
    release_id: str = typer.Option(None),
    ld_panel_id: LdPanelName = None,
    n_workers: _DenseWorkers = None,
    overwrite: bool = typer.Option(False),
    byte_genome: CompleteByteGenome = None,
    dbsnp: _BUILD_DBSNP_OPTION = None,
    increment_of: Path | None = _INCREMENT_OF_OPTION,
) -> None:
    """Produce a Reference-Completed Dense store from a `gwas`-coverage observed-only store.

    A format 0.4.0 source needs its --byte-genome and --dbsnp table and completes to 0.4.0
    (spec §2, §4.0, §21.4). An Increment is held to its release's references, panel and fit,
    and adds no variant; --increment-of says where that release is, if it has moved since
    the Increment was built (ADR 0125 §2)."""
    from opengwasdb.layouts.dense.complete import complete_dense_store

    with _increment_refusals():
        done = _timed(
            complete_dense_store, source_path, dest_path,
            _panel_source(ld_panel, ancestry, ld_panel_id),
            _with_thresh(
                _completion_options(min_cor, release_id, n_workers, overwrite), thresh,
                max_components,
            ),
            byte_genome=byte_genome, dbsnp=dbsnp, increment_of=increment_of,
        )
    _echo_dense_completion_result(*done)


@app.command("complete-dense-resume")
def complete_dense_resume_command(
    checkpoint_dir: Path,
    n_workers: _DenseWorkers = None,
) -> None:
    """Resume an interrupted complete-dense run from its checkpoint directory.

    Takes only the checkpoint directory path; all other build parameters are
    loaded from the build_params.json written by the original run.
    """
    from opengwasdb.layouts.dense.complete import resume_dense_completion

    with _increment_refusals():
        result, elapsed = _timed(
            resume_dense_completion, checkpoint_dir, n_workers=_default_workers(n_workers)
        )
    _echo_dense_completion_result(result, elapsed)


@app.command("build-variant-index")
def build_variant_index_command(
    store_path: Path,
    force: Annotated[
        bool, typer.Option("--force", help="Rebuild an index the release already carries")
    ] = False,
    spill_dir: Annotated[
        Path | None,
        typer.Option(
            help="Directory for the build's transient spill files (default: beside the store)"
        ),
    ] = None,
) -> None:
    """Add the variant-centric `by_variant/` index to a 0.2.0 Ragged or Hybrid release.

    The index is a `(variant, analysis)`-ordered duplicate of the component's
    cell-keyed arrays (ADR 0060), written in place with the release's manifest
    and any consolidated-metadata record refreshed with it. A release that does
    not carry one answers every query through the scan it replaces, so this is
    an acceleration, not a repair: a `0.1.0` release is converted first.
    """
    from opengwasdb.layouts.ragged.by_variant import add_variant_index
    from opengwasdb.store_reader.by_variant import VariantIndexError

    try:
        result = add_variant_index(store_path, force=force, spill_dir=spill_dir)
    except VariantIndexError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    _echo_summary(
        {
            "store_path": str(store_path),
            "n_axis": result.n_axis,
            "n_rows": result.n_rows,
            "elapsed_seconds": round(result.elapsed_seconds, 2),
            "peak_rss_gib": round(result.peak_rss_bytes / 2**30, 2),
            "disk_bytes": result.disk_bytes,
        }
    )


def _keep_stored_p(store_path: Path) -> None:
    """Give a rebuilt index the `abs_z` and `p_value` its release's format stores.

    The builders write format 0.3.0's tiers, which store neither (ADR 0102, #471). A
    0.2 release stays indexable (#313), so its rebuilt tiers get both back.
    """
    if carries_stored_p(open_store(store_path).manifest.format_version):
        write_stored_p(open_group_for_write(store_path / "data.zarr", "a"))


@app.command("build-ragged-top-hits")
def build_ragged_top_hits_command(store_path: Path) -> None:
    """Build (or rebuild) the top-hit index for a Ragged store.

    It does not recount `n_hits_*`: after tiers are rebuilt in place, run
    `opengwasdb recount-top-hits` (#509), or `analyses.top_hit_counts` fails the release.
    """
    build_ragged_top_hit_indexes(store_path)
    _keep_stored_p(store_path)
    typer.echo("done")


@app.command("build-dense-top-hits")
def build_dense_top_hits_command(
    store_path: Path, n_workers: int = _N_WORKERS_OPTION
) -> None:
    """Build (or rebuild) the top-hit index for a Dense store.

    It does not recount `n_hits_*`: after tiers are rebuilt in place, run
    `opengwasdb recount-top-hits` (#509), or `analyses.top_hit_counts` fails the release.

    A 0.2 release's rebuilt tiers keep the `abs_z` and `p_value` its format stores, and
    a 0.3.0 release's store neither (ADR 0102, #471).

    A release stored as Zarr v2 -- every `format_version` 0.1.0 release -- is
    refused before anything is written: the index is Zarr v3 arrays written into
    the release's own data group, and a v3 group beside its `.zgroup` would hide
    every array it has. Convert it with `scripts/convert_store_to_0_2_0.py`
    first for the index. Reference Completion instead requires a source rebuild
    at format_version 0.2.2. Regenerate old or unmarked indel-bearing Variant
    References with the v1 reference-first marker; conversion cannot establish
    allele orientation.
    """
    from opengwasdb.layouts.dense.top_hits import build_top_hit_indexes
    try:
        build_top_hit_indexes(store_path, n_workers=n_workers)
        _keep_stored_p(store_path)
    except UnsupportedFormatVersion as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    typer.echo("done")


@app.command("build-dense-rho")
def build_dense_rho_command(
    store_path: Path,
    window_bp: int = typer.Option(
        DEFAULT_RHO_WINDOW_BP, help="Distance-thinning window (bp) over the store's own axis"
    ),
    z_thresh: float = typer.Option(
        DEFAULT_RHO_Z_THRESH, help="|z| cutoff for a variant to count as null"
    ),
    min_nulls: int = typer.Option(
        DEFAULT_RHO_MIN_NULLS, help="Minimum shared null-variant support; NaN below this"
    ),
    n_workers: int | None = typer.Option(
        None,
        help="Process-pool size (default: every usable CPU) for the banded read of the grid "
        "and the per-pair MLE; each pool is capped by a quarter of available memory",
    ),
) -> None:
    """Build (or rebuild) the pairwise Rho Matrix for a Dense store, or for a Hybrid
    release's Dense Component: give the Hybrid release, not its `dense/` directory. It runs
    on every usable CPU unless told otherwise (`_default_workers`)."""
    from opengwasdb.layouts.dense.rho import RhoBuildPathError, build_dense_rho
    try:
        build_dense_rho(
            store_path,
            window_bp=window_bp,
            z_thresh=z_thresh,
            min_nulls=min_nulls,
            n_workers=_default_workers(n_workers),
        )
    except RhoBuildPathError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    typer.echo("done")


_INDEXED_SUBSET_VARIANT_LIST_OPTION = typer.Option(
    ...,
    "--variant-list",
    help=(
        "One variant key per nonblank line. Use canonical ALIDs through Store format 0.3 "
        "and normalized chrom:pos:REF:ALT CPRAs from 0.4. Genuine misses are counted. "
        "Malformed or duplicate keys and swapped CPRAs that would name a Store row fail."
    ),
)
_INDEXED_SUBSET_ASSEMBLY_OPTION = typer.Option(
    ...,
    "--reference-assembly",
    help=(
        "The variant list's Reference Assembly (e.g. GRCh38). It must match the Store's "
        "Reference Assembly."
    ),
)
_INDEXED_SUBSET_OVERWRITE_OPTION = typer.Option(
    False, "--overwrite", help="Atomically replace an existing subset of the same name"
)
_IndexedSubsetWorkers = Annotated[int | None, typer.Option(
    "--n-workers",
    help="Process-pool size (default: every usable CPU) for the copy of the planes and the "
    "re-key of the side tables; each pool is capped by a quarter of available memory",
)]
_INDEXED_SUBSET_BAND_CELLS_OPTION = typer.Option(
    DEFAULT_BAND_CELLS,
    "--band-cells",
    help=(
        "Bounds the largest writer source block to max(requested cells, one "
        "physical output unit by one primary inner chunk of Analyses); it is not a "
        "whole-process RSS target"
    ),
)
_INDEXED_SUBSET_OVERFLOW_ONLY_OPTION = Annotated[
    OverflowOnlyPolicy,
    typer.Option(
        "--overflow-only",
        help=(
            "How to handle requested keys that only a Hybrid release's shared/Overflow "
            "axis carries (#324). refuse fails the build and names those keys. skip leaves "
            "them out of the Dense Component's index and reports their count and the first "
            "20 skipped keys under overflow_only. Accepted with no effect on a Dense root."
        ),
    ),
]


@app.command("build-indexed-subset")
def build_indexed_subset_command(
    store_path: Path,
    subset_name: str,
    variant_list: Path = _INDEXED_SUBSET_VARIANT_LIST_OPTION,
    reference_assembly: str = _INDEXED_SUBSET_ASSEMBLY_OPTION,
    overwrite: bool = _INDEXED_SUBSET_OVERWRITE_OPTION,
    band_cells: int = _INDEXED_SUBSET_BAND_CELLS_OPTION,
    overflow_only: _INDEXED_SUBSET_OVERFLOW_ONLY_OPTION = OverflowOnlyPolicy.REFUSE,
    n_workers: _IndexedSubsetWorkers = None,
) -> None:
    """Build one full-statistic Indexed Variant Subset for a Dense store.

    A Hybrid root is accepted and targets its self-contained Dense Component:
    the index is stored under ``<root>/dense/data.zarr/indexed_subsets`` and
    indexes only that component's on-panel variants (issue #271).
    --overflow-only decides how to handle keys only the Overflow carries (#324).
    It runs on every usable CPU unless told otherwise (`_default_workers`).
    """
    try:
        result = build_indexed_subset(
            store_path,
            subset_name,
            variant_list,
            reference_assembly=reference_assembly,
            overwrite=overwrite,
            band_cells=band_cells,
            overflow_only=overflow_only,
            n_workers=_default_workers(n_workers),
        )
    except IndexedSubsetError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc
    typer.echo(f"built indexed subset {result.name!r} at {result.path}")
    typer.echo(
        f"requested {result.requested_count}, resolved {result.resolved_count}, "
        f"absent {result.absent_count}, overflow-only {result.overflow_only.count}"
    )
    if result.overflow_only.sample:
        sample = ", ".join(repr(alid) for alid in result.overflow_only.sample)
        typer.echo(f"overflow-only sample: {sample}")
    typer.echo(
        f"publication gate: {result.validation_mode}, {result.sample_cells} decoded "
        f"sample cells (seed {result.sample_seed}) in {result.validate_seconds:.1f} s; "
        "standalone validate remains exhaustive"
    )
    _echo_summary(
        {
            "name": result.name,
            "path": str(result.path),
            "n_subset_variants": result.n_subset_variants,
            "requested_count": result.requested_count,
            "resolved_count": result.resolved_count,
            "absent_count": result.absent_count,
            "overflow_only": result.overflow_only.as_dict(),
        }
    )


@app.command("derive-dbsnp-rsids")
def derive_dbsnp_rsids_command(
    vcf: Annotated[Path, typer.Argument(help="dbSNP's GRCh38 VCF (bgzipped, with its .tbi)")],
    merged_json: Annotated[Path, typer.Argument(help="dbSNP's refsnp-merged.json.bz2")],
    output: Annotated[Path, typer.Argument(help="The derived table's directory; must not exist")],
    byte_genome: Annotated[
        Path, typer.Option("--byte-genome", help="The GRCh38 byte genome CPRAs are formed on")
    ],
    workers: Annotated[int, typer.Option(help="Processes: one primary contig each")] = 8,
) -> None:
    """Derive the CPRA → rsid table and merged → current pairs a 0.4.0 build joins on (#524).

    Each dbSNP row on GRCh38's 25 primary contigs is given its CPRA by ogquery's `to_cpra`
    against BYTE_GENOME, one row per ALT; a CPRA dbSNP gives two current rsids is withheld
    and listed, and a row that forms no CPRA, or one dbSNP spelt otherwise, is counted and
    listed (ADR 0110). The table's provenance names the dbSNP files' checksums (the VCF's
    index among them), the byte genome's sequence digest, the records dropped on each
    contig that is not primary, each output file's SHA-256 and the commit that derived it.
    An existing OUTPUT is never overwritten.
    """
    import shlex

    from ogquery.genome import ByteGenomeError

    from opengwasdb.store.convert import installed_commit
    from opengwasdb.variants.dbsnp import DbsnpError, derive_dbsnp_rsids

    arguments = [str(vcf), str(merged_json), str(output), "--byte-genome", str(byte_genome)]
    command = shlex.join(
        ["opengwasdb", "derive-dbsnp-rsids", *arguments, "--workers", str(workers)]
    )
    try:
        derived = derive_dbsnp_rsids(
            vcf, merged_json, byte_genome, output, command=command, version=__version__,
            commit=installed_commit(), workers=workers,
        )
    except (FileExistsError, DbsnpError, ByteGenomeError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    provenance = derived.provenance
    _echo_summary(
        {
            "path": str(derived.path),
            "rows": provenance["rows"],
            "disputes": provenance["disputes"]["resolved"],
            "rsids_dropped": provenance["disputes"]["rsids_dropped"],
            "seconds": provenance["seconds"],
        }
    )


@app.command("validate-reference")
def validate_reference_command(
    dbsnp: Annotated[
        Path, typer.Option("--dbsnp", help="A derived dbSNP table's directory (derive-dbsnp-rsids)")
    ],
    workers: Annotated[int, typer.Option(help="Files hashed at once")] = 8,
) -> None:
    """Re-check a derived dbSNP table against its provenance, writing nothing (#536).

    A command opens the table trusting the size and mtime derivation recorded; this
    re-hashes every file, re-compares size and mtime, and re-runs the order scan, for use
    after a copy or when a reviewer asks. It finds an edit that kept a file's size and
    mtime. Exits 1, naming each problem, if there is one.
    """
    from opengwasdb.variants.dbsnp import validate_reference

    problems = validate_reference(dbsnp, workers=workers)
    for problem in problems:
        typer.echo(problem, err=True)
    if problems:
        raise typer.Exit(code=1)
    _echo_summary({"path": str(dbsnp), "problems": 0})


# ADR 0112 §1: splice-release's inputs. Module-level singletons, so they add no B008.
_SPLICE_DROP_OPTION = typer.Option(
    None, "--drop", help="analysis_id(s) to remove, comma-separated or repeated."
)
_SPLICE_ADD_OPTION = typer.Option(
    None, "--add",
    help="An Increment to add: built with build-hybrid or build-dense-vcf --increment-of.",
)
_SPLICE_SOURCE_RECORD_OPTION = typer.Option(
    None,
    "--source-record",
    help="JSON: the registry's attestation of facts SOURCE did not record (ADR 0112 §3).",
)
_SPLICE_LD_STORE_OPTION = typer.Option(
    None,
    "--ld-store",
    help=_LD_STORE_HELP + " Required for each ancestry SOURCE's Clumps name, and no other.",
)
_SPLICE_LD_STORE_Y_OPTION = typer.Option(
    None, "--ld-store-y",
    help="ANCESTRY=PATH: the Y Store for each ancestry in SOURCE's ld_stores_y, and no other.",
)
_SPLICE_LD_STORE_MT_OPTION = typer.Option(
    None, "--ld-store-mt",
    help="ANCESTRY=PATH: the MT Store for each ancestry in SOURCE's ld_stores_mt, and no other.",
)
_SPLICE_SUBSET_OPTION = typer.Option(
    None,
    "--indexed-subset",
    help=(
        "NAME=PATH,POLICY: an Indexed Variant Subset SOURCE carries, its variant list (whose "
        "sha256 must be the recorded input_sha256) and its --overflow-only policy; one each."
    ),
)
_SPLICE_REASON_OPTION = typer.Option(
    None, "--reason", help='Recorded in the lineage entry, e.g. "erratum: stores#532".'
)
_SPLICE_PLAN_OPTION = typer.Option(
    False, "--plan", help="Check every refusal, print the maps and the work; write nothing."
)
_SPLICE_PROVE_ONLY_OPTION = typer.Option(
    False,
    "--prove-only",
    help=(
        "DESTINATION is a release this request already spliced: run its cell and answer "
        "proofs and validate against SOURCE, with no surgery; write nothing."
    ),
)


_SPLICE_DEFER_PROOF_OPTION = typer.Option(
    False,
    "--defer-proof",
    help=(
        "Write the release without the splice proof and validate, each reported as "
        "deferred and recorded in the lineage entry; prove it later with --prove-only "
        "(#579: no full validation after a targeted repair)."
    ),
)
_SPLICE_BYTE_GENOME_OPTION = typer.Option(
    None, "--byte-genome", help="SOURCE's verified Byte Genome, required to splice or prove 0.4.0.",
)
_SPLICE_DBSNP_OPTION = typer.Option(
    None, "--dbsnp", help="SOURCE's derived dbSNP table, required to splice or prove 0.4.0.",
)


_SPLICE_ADMISSION_OPTION = typer.Option(
    None, "--admission-record",
    help=(
        "The Admission Record a build of SOURCE wrote, for a SOURCE that holds only totals, as "
        "every Dense release does: its own build's, then each Increment's since, oldest first. "
        "Believed where together they name SOURCE's Analyses and add up to them. A drop from "
        "such a SOURCE needs them."
    ),
)


def _splice_ids(values: list[str] | None) -> list[str]:
    return [part for value in values or [] for part in value.split(",") if part]


def _splice_subsets(values: list[str] | None) -> dict[str, Any]:
    """`--indexed-subset NAME=PATH,POLICY` values; a malformed or repeated one is refused."""
    from opengwasdb.splice.release import SubsetInput

    subsets: dict[str, Any] = {}
    for value in values or []:
        name, path, policy = _splice_subset_parts(value)
        if name in subsets:
            raise typer.BadParameter(f"--indexed-subset names {name!r} twice")
        subsets[name] = SubsetInput(Path(path), policy)
    return subsets


def _splice_subset_parts(value: str) -> tuple[str, str, str]:
    name, _separator, rest = value.partition("=")
    path, _comma, policy = rest.rpartition(",")
    if not (name and path and policy):
        raise typer.BadParameter(f"--indexed-subset {value!r} is not NAME=PATH,POLICY")
    return name, path, policy


@app.command("splice-release")
def splice_release_command(
    source: Path,
    destination: Path,
    drop: list[str] | None = _SPLICE_DROP_OPTION,
    add: Path | None = _SPLICE_ADD_OPTION,
    source_record: Path | None = _SPLICE_SOURCE_RECORD_OPTION,
    ld_store: list[str] | None = _SPLICE_LD_STORE_OPTION,
    ld_store_y: list[str] | None = _SPLICE_LD_STORE_Y_OPTION,
    ld_store_mt: list[str] | None = _SPLICE_LD_STORE_MT_OPTION,
    indexed_subset: list[str] | None = _SPLICE_SUBSET_OPTION,
    reason: str | None = _SPLICE_REASON_OPTION,
    plan: bool = _SPLICE_PLAN_OPTION,
    prove_only: bool = _SPLICE_PROVE_ONLY_OPTION,
    n_workers: int | None = _SPLICE_WORKERS_OPTION,
    byte_genome: Path | None = _SPLICE_BYTE_GENOME_OPTION,
    dbsnp: Path | None = _SPLICE_DBSNP_OPTION,
    defer_proof: bool = _SPLICE_DEFER_PROOF_OPTION,
    admission_record: list[Path] | None = _SPLICE_ADMISSION_OPTION,
) -> None:
    """Write a new Store Release of SOURCE's Store at DESTINATION less the --drop Analyses
    and with the --add Increment's, renumbered and proven (ADR 0112). SOURCE is a
    Reference-Completed Hybrid or a Dense release of format 0.4.0, whose Variant Axis stays
    as it is (ADR 0125). SOURCE is never written and DESTINATION must not exist. Prints
    one JSON object to stdout: the plan with --plan, else the splice's report, with the
    staged release's validate verdict and its post-step counts.
    With --prove-only, DESTINATION is a release this request already wrote, proven again.
    A 0.4.0 write or proof requires --byte-genome and --dbsnp for SOURCE. An add to a 0.4.0
    Hybrid also requires the --source-record used to build the Increment; an Increment for a
    Dense release carries its own.
    Progress, and each difference a proof finds, go to stderr."""
    from opengwasdb.splice.release import SpliceError, SpliceProofError

    inputs: dict[str, Any] = {
        "add": add, "drop": _splice_ids(drop), "source_record": _json_file(source_record),
        "ld_stores": _given_mapping(ld_store, "--ld-store"),
        "ld_stores_y": _given_mapping(ld_store_y, "--ld-store-y"),
        "ld_stores_mt": _given_mapping(ld_store_mt, "--ld-store-mt"),
        "indexed_subsets": _splice_subsets(indexed_subset),
        "byte_genome": byte_genome, "dbsnp": dbsnp,
        "admission_records": admission_record or (),
    }
    _refuse_splice_modes(plan, prove_only, reason, source_record, adding=add is not None)
    if defer_proof and (plan or prove_only):
        raise typer.BadParameter(
            "--defer-proof defers a splice's own proof; --plan writes nothing and "
            "--prove-only is the proof, so neither takes it"
        )
    try:
        report = _splice_report(
            source, destination, inputs, reason, plan, prove_only, n_workers,
            defer_proof=defer_proof,
        )
    except SpliceError as exc:
        for difference in exc.differences if isinstance(exc, SpliceProofError) else []:
            typer.echo(f"  differs: {difference}", err=True)
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc
    typer.echo(json.dumps(report, sort_keys=True))


def _json_file(path: Path | None) -> Any:
    return None if path is None else json.loads(path.read_text("utf-8"))


def _refuse_splice_modes(
    plan: bool, prove_only: bool, reason: str | None, source_record: Path | None,
    adding: bool = False,
) -> None:
    """Refuse an option the run would drop. Every other option takes part in --prove-only:
    the request and its pins are what the release is proven against, and --n-workers is
    validate's. An ordinary drop accepts --source-record unused (ADR 0112 §12); a drop's
    proof uses none, while an add's plans its pins with it, so it is taken there."""
    if plan and prove_only:
        raise typer.BadParameter("--plan and --prove-only are two different runs; give one")
    if prove_only and reason is not None:
        raise typer.BadParameter(
            f"--reason {reason!r}: --prove-only writes nothing, so it records no reason; a "
            "reason is the splice's, in its lineage entry"
        )
    if prove_only and source_record is not None and not adding:
        raise typer.BadParameter(
            f"--source-record {source_record}: --prove-only uses no attestation and records "
            "none, so it would be dropped"
        )


def _splice_report(
    source: Path, destination: Path, inputs: dict[str, Any], reason: str | None,
    plan: bool, prove_only: bool, workers: int | None, *, defer_proof: bool = False,
) -> dict[str, Any]:
    """The one JSON object `splice-release` prints: the plan, a prove-only run's report,
    or a splice's; on ``workers``, or every usable CPU where none are named (#599)."""
    from opengwasdb.encoding.memory import usable_cpus
    from opengwasdb.splice.release import (
        SpliceRequest,
        preflight,
        prove_staged,
        splice_release,
    )

    n_workers = usable_cpus() if workers is None else workers

    if plan:
        planned, _post_inputs = preflight(
            source, destination, SpliceRequest(**inputs), n_workers=n_workers
        )
        return planned.as_dict()
    if prove_only:
        return prove_staged(
            source, destination, SpliceRequest(**inputs), n_workers=n_workers
        ).report
    return splice_release(
        source, destination, **inputs, reason=reason, n_workers=n_workers,
        defer_proof=defer_proof,
    ).report


@app.command("regenerate-overview")
def regenerate_overview_command(store_path: Path) -> None:
    """Rewrite overview.html from a store's already-persisted data --
    analyses.tsv, manifest.json, and a directory scan (issue #23 AC3, ADR
    0032). No other store artifact is rebuilt or touched."""
    from opengwasdb.overview import write_overview_html
    table = read_analyses(store_path / "analyses.tsv")
    out_path = write_overview_html(store_path, table)
    typer.echo(f"wrote {out_path}")


@app.command("recount-top-hits")
def recount_top_hits_command(store_path: Path) -> None:
    """Set n_hits_5e8, n_hits_5e6 and n_hits_5e4 from the stored tiers, in place: a
    Hybrid's Dense Component's analyses.tsv (where it carries one) and its root's, or a
    Dense or Ragged release's own, then the overview (issue #509). Writes only a table
    whose counts change. Prints, as JSON, how many Analyses changed per table and
    column."""
    from opengwasdb.store.top_hit_counts import RecountRefusal, recount_top_hits

    try:
        run = recount_top_hits(store_path)
    except RecountRefusal as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc
    typer.echo(json.dumps(run.as_dict(), sort_keys=True))


_REPAIR_PATH = Annotated[Path, typer.Argument(help="The 0.4.0 Store Release to repair.")]
_REPAIR_MANIFEST = Annotated[
    Path, typer.Argument(help="The build manifest the release was built from.")
]
_REPAIR_BYTE_GENOME = Annotated[
    Path, typer.Option("--byte-genome", help="The Byte Genome the release was built against.")
]
_REPAIR_DBSNP = Annotated[
    Path, typer.Option("--dbsnp", help="The derived dbSNP table the release was named from.")
]
_REPAIR_VARIANT_REFERENCE = Annotated[
    Path | None,
    typer.Option("--variant-reference", help="The build's Variant Reference, where it took one."),
]
_REPAIR_INTO = Annotated[
    Path | None,
    typer.Option("--into", help="Write the repaired copy to this new path, and swap nothing."),
]
_REPAIR_ANALYSES = Annotated[
    str | None,
    typer.Option("--analyses", help="With --into only: a comma-separated subset of analysis_id."),
]
_REPAIR_PROVE_ONLY = Annotated[
    bool,
    typer.Option(
        "--prove-only",
        help="Read, route, prove and judge every Analysis; stage, write and swap nothing.",
    ),
]
_REPAIR_WORKERS = Annotated[
    int, typer.Option("--n-workers", min=1, help="How many Analyses are read at once.")
]


@app.command("repair-sample-sizes")
def repair_sample_sizes_command(
    store_path: _REPAIR_PATH,
    manifest: _REPAIR_MANIFEST,
    byte_genome: _REPAIR_BYTE_GENOME,
    dbsnp: _REPAIR_DBSNP,
    variant_reference: _REPAIR_VARIANT_REFERENCE = None,
    chain_file: _CHAIN_FILE_OPTION = None,
    source_reader_capability: _SOURCE_READER_CAPABILITY_OPTION = None,
    source_assembly: _SOURCE_ASSEMBLY_OPTION = None,
    into: _REPAIR_INTO = None,
    analyses: _REPAIR_ANALYSES = None,
    n_workers: _REPAIR_WORKERS = 1,
    prove_only: _REPAIR_PROVE_ONLY = False,
) -> None:
    """Write per-variant N into a 0.4.0 release built without it, as the N-aware builder
    would have (issue #588, spec §21.4): re-read the Analyses whose source N varies,
    prove every matched row against its stored cell, write the grid into a staged copy,
    validate it and swap it in. Prints, as JSON, what it found per Analysis."""
    from opengwasdb.store.sample_size_repair import (
        RepairInputs,
        SampleSizeRepairRefusal,
        repair_sample_sizes,
    )

    inputs = RepairInputs(
        manifest, byte_genome, dbsnp, variant_reference, chain_file,
        source_reader_capability=source_reader_capability, source_assembly=source_assembly,
    )
    subset = None if analyses is None else [a for a in analyses.split(",") if a]
    try:
        run = repair_sample_sizes(
            store_path, inputs, into=into, analyses=subset, n_workers=n_workers,
            prove_only=prove_only,
        )
    except SampleSizeRepairRefusal as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc
    typer.echo(json.dumps(run.as_dict(), sort_keys=True))


_RESCALE_PATH = Annotated[Path, typer.Argument(help="The Store Release to correct.")]
_RESCALE_TABLE = Annotated[
    Path,
    typer.Argument(
        help="The reviewed TSV: analysis_id, basis (undo_sd, linear_0_1, label_only, "
        "divide_sd, correct_sd, undo_estimate, known_sd, sample_size_only or labels_only), "
        "stored_effect_scale, n_cases, n_controls, source, reason, "
        "and, for a divide_sd row, source_unit: the unit its source measured the trait in; "
        "then, for a correct_sd row, stored_n_evidence: why the stored per-variant N, not "
        "the recorded sample_size, is the study's; then n: the one N a correct_sd row "
        "measures by where the release keeps no per-variant N for its Analysis. A known_sd row "
        "states trait_sd, its trait's SD (1 where the authors standardised it), and "
        "trait_sd_evidence, where that is stated. Spec 21.4 lists the other optional columns."
    ),
]
_RESCALE_INTO = Annotated[
    Path | None,
    typer.Option("--into", help="Write the corrected copy to this new path, and swap nothing."),
]
_RESCALE_PLAN = Annotated[
    bool,
    typer.Option("--plan", help="Print every factor and SE array; write nothing."),
]
_RESCALE_WORKERS = Annotated[
    int, typer.Option("--n-workers", min=1, help="How many SE shards are rescaled at once.")
]


@app.command("rescale-effects")
def rescale_effects_command(
    store_path: _RESCALE_PATH,
    table: _RESCALE_TABLE,
    into: _RESCALE_INTO = None,
    plan: _RESCALE_PLAN = False,
    n_workers: _RESCALE_WORKERS = 1,
) -> None:
    """Put the Analyses TABLE names on their true Stored Effect Scale without a rebuild (ADR 0122,
    spec §21.4): multiply each one's stored SE, wherever the release holds it, by the factor its
    basis gives, correct its scale columns, and swap the staged copy in. Beta follows, being z
    times SE; Z, P, EAF and stored N do not change. Any row of an `analysis_level` Analysis may
    record its `sample_size` (and `completion_reference_n`) with evidence that states it, and
    `sample_size_only` does nothing else. Any other row may state the effect labels of spec
    §7b, and `labels_only` does nothing else; `undo_sd` and `label_only` may give
    `source_units`, or a log scale whose case counts are `unknown`. A `divide_sd` row, and a
    `linear_0_1` row declared
    standardised, are measured first: the SD the Analysis's own observed cells imply. An
    `undo_estimate` row multiplies by the SD a build estimated and divided an Analysis per SD
    by, on the source's wording or a numeric argument, its undone cells implying an SD within
    15% of 1 or a stated reason. A `known_sd` row reads no cell, so it takes an interaction: it
    divides by its `trait_sd`, 1 for a trait its authors standardised, in place of the SD a
    build estimated, and states its `trait_sd_evidence`. A row of an Analysis rescaled already
    names, in `follows`, the `at` of its last line. A `correct_sd` row is measured at each
    cell's own stored N, over cells of a minor allele frequency of at least 10%, for an SD a
    build estimated at a sample_size those N contradict, and states its `stored_n_evidence`; or,
    where the release keeps no per-variant N, at the `n` it types; an SD estimated from a
    panel's frequencies only where the panel is of the study's ancestry, the evidence names it,
    and the SD is flat across frequency bands (ADR 0122 decision 28). Prints, as JSON, each
    Analysis's factor and implied SD, and the cells rescaled per array."""
    from opengwasdb.store.effect_rescale import EffectRescaleRefusal, rescale_effects

    try:
        run = rescale_effects(store_path, table, into=into, n_workers=n_workers, plan_only=plan)
    except EffectRescaleRefusal as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc
    typer.echo(json.dumps(run.as_dict(), sort_keys=True))


_CONVERT_LEGACY_OPTION = typer.Option(
    False,
    "--convert-legacy",
    help=(
        "Convert a 0.2.0, 0.2.1 or 0.2.2 Dense release (#492): mask and count every SE "
        "above 65,504, name an unlifted release's own ALIDs as source_alid, and record "
        "in provenance.converted_from what only a rebuild fixes. Needs --lifted or "
        "--not-lifted."
    ),
)
_LIFTED_OPTION = typer.Option(
    None,
    "--lifted/--not-lifted",
    help=(
        "With --convert-legacy: whether the release lifted any variant from another "
        "assembly, which a Dense manifest does not record (the build's "
        "--source-assembly says). Recorded in provenance.converted_from."
    ),
)


@app.command("rewrite-release")
def rewrite_release_command(
    source: Path,
    destination: Path,
    convert_legacy: bool = _CONVERT_LEGACY_OPTION,
    lifted: bool | None = _LIFTED_OPTION,
    n_workers: int = _VALIDATE_WORKERS_OPTION,
) -> None:
    """Derive a new 0.3.0 Store Release at DESTINATION from the 0.2.3 one at SOURCE.

    The source is never written and DESTINATION must not exist. Before it publishes,
    the rewrite asks both releases the same questions and refuses on any difference,
    then validates the result (spec §21.4, ADR 0105). With --convert-legacy the source
    is a 0.2.0-0.2.2 Dense release instead, and the questions are compared with the
    conversion's fixes applied to the source's answers.
    """
    from opengwasdb.store.legacy_conversion import LegacyConversion
    from opengwasdb.store.rewrite import RewriteError, rewrite_release

    if convert_legacy and lifted is None:
        typer.echo("error: --convert-legacy needs --lifted or --not-lifted", err=True)
        raise typer.Exit(2)
    if lifted is not None and not convert_legacy:
        typer.echo("error: --lifted/--not-lifted is for --convert-legacy only", err=True)
        raise typer.Exit(2)
    legacy = LegacyConversion(lifted=bool(lifted)) if convert_legacy else None
    try:
        rewrite_release(source, destination, legacy=legacy, n_workers=n_workers)
    except RewriteError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc


_FORMAT_OPTION = typer.Option(
    OutputFormat.tsv,
    "--format",
    help=(
        "tsv (default): resolved, human-readable rows. json: the same result keyed by "
        'index, with null for a cell that is not there and "Infinity"/"-Infinity" '
        "for an infinite value."
    ),
)
_VARIANT_INFO_OPTION = typer.Option(
    False,
    "--variant-info",
    help=(
        "Include the per-variant rsid column in tsv output. Off by default: "
        "unlike chromosome/position/alleles (derived for free from the alid) "
        "and eaf (already materialised in the query result), rsid isn't "
        "derivable from the alid and costs a read of the rsid index (format "
        "0.3.0) or of variants.tsv.gz (format 0.2) that can dominate query "
        "time on a large result."
    ),
)
_INDEXED_SUBSET_QUERY_OPTION = typer.Option(
    None,
    "--indexed-subset",
    help=(
        "Read this Analysis from a named Indexed Variant Subset instead of the "
        "primary planes. The subset must exist and belong to this release: an "
        "unknown, incomplete, stale, corrupt or unsupported subset fails loudly "
        "rather than falling back to the ordinary path. Dense-only; on a Hybrid "
        "root the selector is served from the nested Dense Component's index and "
        "never from the Ragged Overflow."
    ),
)


@app.command("query-phewas")
def query_phewas_command(
    store_path: Path,
    identifier: str,
    output_format: OutputFormat = _FORMAT_OPTION,
    include_variant_info: bool = _VARIANT_INFO_OPTION,
) -> None:
    """Extract one variant across all analyses (PheWAS)."""

    query = query_store(store_path)
    _emit(
        query, query.phewas(identifier), output_format, include_variant_info,
        requested=[identifier],
    )


@app.command("query-range-phewas")
def query_range_phewas_command(
    store_path: Path,
    chromosome: str,
    start: int,
    end: int,
    output_format: OutputFormat = _FORMAT_OPTION,
    include_variant_info: bool = _VARIANT_INFO_OPTION,
) -> None:
    """Regional PheWAS: all variants in a genomic range across all analyses."""

    query = query_store(store_path)
    _emit(query, query.range_phewas(chromosome, start, end), output_format, include_variant_info)


@app.command("query-analysis")
def query_analysis_command(
    store_path: Path,
    analysis_id: str,
    indexed_subset: str | None = _INDEXED_SUBSET_QUERY_OPTION,
    output_format: OutputFormat = _FORMAT_OPTION,
    include_variant_info: bool = _VARIANT_INFO_OPTION,
) -> None:
    """Extract all finite associations for one analysis."""

    query = query_store(store_path)
    try:
        result = query.analysis(analysis_id, indexed_subset=indexed_subset)
    except UnknownAnalysisError as refused:
        typer.echo(f"error: {refused}", err=True)
        raise typer.Exit(1) from refused
    except IndexedSubsetError as exc:
        # An explicit selector must never silently degrade to the primary
        # matrix (issue #265): name the Store and subset and stop.
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc
    _emit(query, result, output_format, include_variant_info)


@app.command("query-lookup")
def query_lookup_command(
    store_path: Path,
    identifiers: str,
    analysis_ids: str,
    output_format: OutputFormat = _FORMAT_OPTION,
    include_variant_info: bool = _VARIANT_INFO_OPTION,
) -> None:
    """Query comma-separated variants against comma-separated analyses."""

    query = query_store(store_path)
    asked = [item for item in identifiers.split(",") if item]
    try:
        result = query.lookup(asked, [item for item in analysis_ids.split(",") if item])
    except UnknownAnalysisError as refused:
        typer.echo(f"error: {refused}", err=True)
        raise typer.Exit(1) from refused
    _emit(query, result, output_format, include_variant_info, requested=asked)


@app.command("query-top-hits")
def query_top_hits_command(
    store_path: Path,
    threshold: float = typer.Option(5e-8),
    limit: int | None = typer.Option(None),
    output_format: OutputFormat = _FORMAT_OPTION,
    include_variant_info: bool = _VARIANT_INFO_OPTION,
) -> None:
    """Return top-hit associations in genomic order (analysis, then variant)."""

    query = query_store(store_path)
    try:
        result = query.top_hits(threshold=threshold, limit=limit)
    except UnstoredThresholdError as refused:
        typer.echo(str(refused), err=True)
        raise typer.Exit(code=1) from refused
    _emit(query, result, output_format, include_variant_info)


QueryFacade = StoreQuery | RaggedStoreQuery | HybridStoreQuery


def _emit(
    query: QueryFacade,
    result: dict[str, np.ndarray],
    output_format: OutputFormat,
    include_variant_info: bool,
    *,
    requested: Sequence[str] = (),
) -> None:
    """Print the answer, then what the query has to say about the identifiers it was asked.

    On a 0.4.0 release (spec §19) each miss and alias is one line on stderr (a JSON object
    under `--format json`) and every row names its CPRA and rsid; the command exits 1 only
    when every identifier asked missed. A release before 0.4.0 prints its `alid` rows and no
    diagnostic, as before."""
    report = report_on(query, result, requested)
    as_json = output_format is OutputFormat.json
    if as_json:
        _emit_json(result, names=_cpra_names(query, result) if report.cpra_keyed else None)
    else:
        _emit_tsv(query, result, include_variant_info, cpra_keyed=report.cpra_keyed)
    for line in report.lines(as_json=as_json):
        typer.echo(line, err=True)
    if report.every_identifier_missed:
        raise typer.Exit(1)


def _cpra_names(
    query: QueryFacade, result: dict[str, np.ndarray]
) -> list[tuple[object, object]]:
    """Each association's `cpra` and `rsid` (None where it has none), in the result's order."""
    return [
        (row["cpra"], None if row["rsid"] == "." else row["rsid"])
        for row in query.resolve(result, include_variant_info=True)
    ]


def _json_cell(value: float) -> object:
    """One decoded cell as a JSON value (issue #394).

    A cell that is not there is `null`, and `association_status` is what says so
    -- a Ragged sequence stores a row for every attempted pair, and its missing
    one holds the same markers as a cell that is absent. ±inf is a value (§15:
    an SE above a `float16` plane's range is stored `+inf` beside a finite Z),
    and RFC 8259 has no token for it, so it is a string: `null` would read as the
    missing cell beside it.
    """
    if math.isnan(value):
        return None
    if math.isinf(value):
        return "Infinity" if value > 0 else "-Infinity"
    return float(value)


def _emit_json(
    result: dict[str, np.ndarray], names: Sequence[tuple[object, object]] | None = None
) -> None:
    """The result as one JSON object per association, keyed by index (spec §19).

    `beta`, `pval` and `log10_p` are the record's own (`statistics_of`, ADR 0104);
    `log10_p` rides beside `pval` because `pval` is 0.0 where p is below
    float64's range, and `log10_p` is still exact there.

    A 0.4.0 Reference-Completed release's rows add `r2_pred` and `effective_n`, each
    `null` where the row is not imputed; a release before 0.4.0 has neither key.

    `allow_nan=False`: a value `_json_cell` did not turn into `null` or a string
    stops the command instead of printing a token no JSON parser reads.
    """
    derived = statistics_of(result)
    rows: list[dict[str, object]] = [
        {
            "variant_index": int(vi),
            "analysis_index": int(ai),
            "z": _json_cell(z),
            "se": _json_cell(se),
            "beta": _json_cell(beta),
            "pval": _json_cell(pval),
            "log10_p": _json_cell(log10_p),
            "eaf": _json_cell(eaf),
            "association_status": str(status),
        }
        for vi, ai, z, se, beta, pval, log10_p, eaf, status in zip(
            result["variant_index"],
            result["analysis_index"],
            result["z"],
            result["se"],
            derived.beta,
            derived.pval,
            derived.log10_p,
            result["eaf"],
            result["association_status"],
            strict=True,
        )
    ]
    _add_optional_json_keys(rows, result, names)
    typer.echo(json.dumps(rows, sort_keys=True, allow_nan=False))


def _add_optional_json_keys(
    rows: list[dict[str, object]],
    result: dict[str, np.ndarray],
    names: Sequence[tuple[object, object]] | None,
) -> None:
    """The keys only some releases' rows carry (spec §19), added to `rows` in place."""
    # A 0.4.0 release names each variant by its CPRA, with its rsid beside it.
    if names is not None:
        for row, (cpra, rsid) in zip(rows, names, strict=True):
            row["cpra"], row["rsid"] = cpra, rsid
    # `n` only from a release that keeps per-association sample sizes: a Ragged `n` plane
    # (ADR 0067), null where the build was given no N for the pair, or a Dense or Hybrid
    # release's per-variant N (ADR 0117), whose rows add `n_basis` -- `stored`,
    # `analysis_level` or `fallback` -- saying where each `n` came from (ogquery ADR 0006).
    # `r2_pred` and `effective_n` only from a 0.4.0 Reference-Completed release (§15.1):
    # the decoded score and the effective sample size the reader derives, `null` on a row
    # that is not imputed.
    cells: tuple[tuple[str, Callable[[Any], object]], ...] = (
        ("n", _json_n), ("n_basis", str), ("r2_pred", _json_float),
        ("effective_n", _json_float),
    )
    for key, cell in cells:
        if key in result:
            for row, value in zip(rows, result[key], strict=True):
                row[key] = cell(value)


def _json_n(n: Any) -> int | float | None:
    """One N as JSON: an integer where it is a whole count, `null` where the pair has none,
    and otherwise the float it is -- an Analysis's `sample_size`, which a `fallback` or
    `analysis_level` row carries, need not be whole, and is never rounded."""
    value = float(n)
    if not math.isfinite(value):
        return None
    return int(value) if value.is_integer() else value


def _json_float(value: Any) -> object:
    """One float plane's cell as JSON (`_json_cell`)."""
    return _json_cell(float(value))


_TSV_COLUMNS = (
    "analysis_id",
    "analysis_label",
    "chromosome",
    "position",
    "alid",
    "effect_allele",
    "other_allele",
    "z",
    "se",
    "beta",
    "p",
    "eaf",
    "association_status",
)
# The variant-info header is the default columns with rsid inserted after
# analysis_label, so the two can never drift apart.
_TSV_COLUMNS_WITH_VARIANT_INFO = (
    *_TSV_COLUMNS[:2],
    "rsid",
    *_TSV_COLUMNS[2:],
)


# A 0.4.0 release's columns (spec §19): rsid always, then the CPRA with its two alleles.
_TSV_COLUMNS_CPRA = (
    "analysis_id", "analysis_label", "rsid", "chromosome", "position", "cpra", "ref", "alt",
    "z", "se", "beta", "p", "eaf", "association_status",
)
_TSV_IDENTITY_ALID = ("chromosome", "position", "alid", "effect_allele", "other_allele")
_TSV_IDENTITY_CPRA = ("chromosome", "position", "cpra", "ref", "alt")


def _format_p(pval: float, log10_p: float) -> str:
    """The Store Reader's two-sided p as a compact display string (ADR 0104).

    Read from `log10_p` below 1e-300: `pval` is subnormal from |z| = 37.5 and 0.0
    from |z| = 38.5 (the FADS1/FADS2 window reaches |z| = 47.8), so an explicit
    ``<1e-300`` is printed there instead of a silent 0 (issue #104)."""
    if math.isnan(pval) or math.isnan(log10_p):
        return "NA"
    if log10_p < -300:
        return "<1e-300"
    return f"{pval:.3g}"


def _format_eaf(eaf: object) -> str:
    """Display one resolved eaf, or ``.`` when the store has none.

    `resolve_rows` already turns an absent array and a NaN cell into the same
    ``.`` (ADR 0036); this handles that string and a missing key (a caller
    that resolved without eaf) identically, and formats a real value ``.6g``
    like z/se -- so the column never prints a bare ``nan``.
    """
    if eaf is None or isinstance(eaf, str):
        return eaf if eaf is not None else "."
    if not isinstance(eaf, (int, float)):
        return "."
    value = float(eaf)
    return "." if not math.isfinite(value) else f"{value:.6g}"


#: A 0.4.0 Reference-Completed release's score columns, just before `association_status`
#: in its TSV (spec §19).
_TSV_SCORE_COLUMNS = ("r2_pred", "effective_n")


def _tsv_header(
    include_variant_info: bool,
    cpra_keyed: bool,
    *,
    with_n: bool,
    scored: bool,
    with_n_basis: bool = False,
) -> tuple[list[str], tuple[str, ...]]:
    """The TSV's header and the identity columns its rows print.

    A 0.4.0 release names each variant by its CPRA, REF and ALT, and the rsid is always a
    column: every statistic is for ALT, so there is no effect allele to name (spec §19).
    One rule places every optional column: after eaf, in the order `n`, `n_basis`,
    `r2_pred`, `effective_n`, and before association_status, which is always the last
    column (#556). `n` is a column only for a release carrying per-association sample
    sizes: a Ragged `n` plane (ADR 0067) or a Dense or Hybrid release's per-variant N (ADR
    0117), whose answer adds `n_basis` (ogquery ADR 0006); `r2_pred` and `effective_n`
    only for a release whose answer carries them (a 0.4.0 Reference-Completed one, spec
    §19); every other release's output is unchanged."""
    if cpra_keyed:
        header, identity = list(_TSV_COLUMNS_CPRA), _TSV_IDENTITY_CPRA
    else:
        header = list(_TSV_COLUMNS_WITH_VARIANT_INFO if include_variant_info else _TSV_COLUMNS)
        identity = _TSV_IDENTITY_ALID
    optional = [
        *(["n"] if with_n else []),
        *(["n_basis"] if with_n_basis else []),
        *(_TSV_SCORE_COLUMNS if scored else ()),
    ]
    header[-1:-1] = optional
    return header, identity


def _format_score(value: object) -> str:
    """One resolved `r2_pred` or `effective_n` cell: the reader's ``.`` where the row is not
    imputed, else the float's shortest exact form (`repr`), so the TSV holds the reader's
    bits as the JSON does."""
    return value if isinstance(value, str) else repr(float(cast(float, value)))


def _emit_tsv(
    query: QueryFacade,
    result: dict[str, np.ndarray],
    include_variant_info: bool,
    *,
    cpra_keyed: bool = False,
) -> None:
    # query.resolve() writes each output row lazily as this loop consumes it
    # rather than building a Python list/string of the whole formatted table
    # up front. rsid is the one identity field not derivable from the alid
    # (VariantAxis.identity_by_indices()), so it's the only part of this
    # join with a cost of its own -- the rsID index inverted on 0.3.0, a
    # variants.tsv.gz lookup on 0.2.x (#469) -- and resolve() only pays
    # for it when include_variant_info is set (issue #104 follow-up). eaf,
    # by contrast, came back in the query result itself, so it is always a
    # column now (issue #136) and never costs a new read.
    writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    scored = all(name in result for name in _TSV_SCORE_COLUMNS)
    with_n, with_n_basis = "n" in result, "n_basis" in result
    header, identity = _tsv_header(
        include_variant_info, cpra_keyed, with_n=with_n, scored=scored,
        with_n_basis=with_n_basis,
    )
    include_variant_info = include_variant_info or cpra_keyed
    writer.writerow(header)
    for row in query.resolve(result, include_variant_info=include_variant_info):
        writer.writerow(_tsv_fields(
            row, identity, include_variant_info=include_variant_info, with_n=with_n,
            scored=scored, with_n_basis=with_n_basis,
        ))


def _tsv_fields(
    row: dict[str, object],
    identity: tuple[str, ...],
    *,
    include_variant_info: bool,
    with_n: bool,
    scored: bool,
    with_n_basis: bool = False,
) -> list[object]:
    """One resolved row's TSV fields, in `_tsv_header`'s order."""
    fields: list[object] = [
        row["analysis_id"],
        row["analysis_label"],
        *(row[name] for name in identity),
        f"{row['z']:.6g}",
        f"{row['se']:.6g}",
        f"{row['beta']:.6g}",
        _format_p(cast(float, row["pval"]), cast(float, row["log10_p"])),
    ]
    if include_variant_info:
        fields.insert(2, row["rsid"])
    # eaf, then the optional columns, then association_status, always last (`_tsv_header`).
    fields.append(_format_eaf(row.get("eaf")))
    if with_n:
        fields.append(row["n"])
    if with_n_basis:
        fields.append(row["n_basis"])
    if scored:
        fields.extend(_format_score(row[name]) for name in _TSV_SCORE_COLUMNS)
    fields.append(row["association_status"])
    return fields
