"""Analytical Metadata contract for `analyses.tsv` (store-format spec §7a).

`analyses.tsv` spans three column classes (opengwasdb-stores
docs/release-metadata-schema.md, "Column classes"): a *shared core* owned by
`opengwasdb` that carries interpretation-bearing Analysis metadata and appears
in both a registry release manifest and a built store; *registry-only*
build-input columns (source file location, checksum, licence, inclusion
reason, ...) that a manifest carries but a built store does not; and
*store-only* columns (Reference Completion quality rollups, ...) that cannot
exist before a build has run. A manifest and a built store's `analyses.tsv`
are therefore superset-related, not identical: this module's reader accepts
any column beyond the ones it knows about and carries it through unchanged in
`AnalysesTable.rows`, so a caller reading a manifest never has to strip
registry-only columns first, and a caller reading a built store never has to
strip store-only ones.

This is the schema `opengwasdb-stores#51` needs to validate its emitted
manifests against, replacing that repository's hand-rolled, per-generator
column-name checks (issue #16). Controlled-vocabulary literals here match the
registry's already-shipped vocabulary (`opengwasdb-stores`
docs/release-metadata-schema.md) rather than this package's earlier, unshipped
draft spelling -- see `opengwasdb.model.enums`.
"""

from __future__ import annotations

import csv
import io
import re
from collections.abc import Iterator, Mapping
from dataclasses import asdict, dataclass, field, replace
from enum import StrEnum
from pathlib import Path
from typing import Any

import numpy as np

from opengwasdb.model.effect_labels import (
    EFFECT_LABEL_COLUMNS,
    EFFECT_LABEL_VOCABULARIES,
    LOG_SCALES,
    counts_marked_missing,
    effect_label_faults,
    read_effect_labels,
)
from opengwasdb.model.enums import (
    EAF_SOURCE,
    AncestryAssignmentMethod,
    EafOrientationOutcome,
    EafScope,
    EafSource,
    EffectConsistencyOutcome,
    OriginalSdMethod,
    SampleSizeKind,
    SampleSizeScope,
    StoredEffectScale,
    parse_eaf_source,
)
from opengwasdb.model.files import replace_durably
from opengwasdb.model.info_score_policy import INFO_SCORE_COLUMNS, parse_info_score_policy
from opengwasdb.model.maf_policy import MAF_COLUMNS, parse_maf_policy

# Reading the table is the Store Reader's (#464). Re-exported: opengwasdb-stores
# imports both from here.
from opengwasdb.store_reader.analyses import AnalysesTable as AnalysesTable
from opengwasdb.store_reader.analyses import read_analyses as read_analyses

ANCESTRY_PROP_PREFIX = "ancestry_prop_"

# Columns interpretation-bearing enough that opengwasdb owns their meaning and
# vocabulary, present in both a registry manifest and a built store's
# analyses.tsv (store-format spec §7a). `ancestry_prop_<population>` columns
# are dynamic (one per reference population) and matched via
# ANCESTRY_PROP_PREFIX rather than listed here.
#: The run of columns every `analyses.tsv` holds in this order: what beta is, then whom it was
#: measured in.
_SCALE_TO_COUNTS_COLUMNS: tuple[str, ...] = (
    "stored_effect_scale",
    # What beta means beyond its scale (ADR 0128): a manifest supplies them, a build copies.
    *EFFECT_LABEL_COLUMNS,
    "assigned_ancestry",
    "ancestry_assignment_method",
    "sample_size_kind",
    "sample_size_scope",
    "sample_size",
    "n_cases",
    "n_controls",
)

SHARED_CORE_COLUMNS: tuple[str, ...] = (
    "analysis_index",
    "analysis_id",
    "phenotype_id",
    "phenotype_label",
    "analysis_label",
    *_SCALE_TO_COUNTS_COLUMNS,
    "original_effect_scale",
    "original_sd",
    "original_sd_method",
    "original_sd_dispersion",
    # Whose frequencies the Analysis's `eaf` cells are (ADR 0123): a manifest supplies
    # it and a build copies it, so it is in both.
    EAF_SOURCE,
    "info_score_threshold",
    "imputation_score_column",
    "imputation_score_kind",
    "imputation_score_provenance",
    "maf_threshold",
)

# Top-Hit Count columns (ADR 0032, store-format spec §7a): one persisted
# per-Analysis count per threshold tier in
# opengwasdb.top_hits.TOP_HIT_THRESHOLDS (5e-8/5e-6/5e-4, in
# that order). Not imported from there to keep this module layout-independent
# -- it is also the schema opengwasdb-stores validates manifests against.
TOP_HIT_COUNT_COLUMNS: tuple[str, ...] = ("n_hits_5e8", "n_hits_5e6", "n_hits_5e4")

# The counts the Clumps of the 5e-8 tier give each Analysis (store-format spec §7a,
# §18.1, ADR 0106 §8): its Clump Leads, and its observed rows its LD Store could not
# clump. Present exactly when the release declares `clumps`; blank, never 0, for an
# Analysis that was not clumped. Written by `opengwasdb clump` alone, in place, so they
# are not fields of `Analysis`: a record written back from `Analysis` (a completion's)
# drops them, as it drops the Clumps they count.
N_LOCI_5E8 = "n_loci_5e8"
N_UNCLUMPED_5E8 = "n_unclumped_5e8"
CLUMP_COUNT_COLUMNS: tuple[str, ...] = (N_LOCI_5E8, N_UNCLUMPED_5E8)

# EAF orientation evidence (issue #115, ADR 0037 §6): the outcome of
# correlating this Analysis's A1-oriented EAF against a reference, the observed
# r, and how many variants it was computed over. Persisted per Analysis because
# standalone validation cannot depend on the reference panel still being
# available -- it checks the recorded evidence, and a separate audit re-runs the
# correlation when a panel is supplied.
EAF_ORIENTATION_COLUMNS: tuple[str, ...] = (
    "eaf_orientation",
    "eaf_orientation_r",
    "eaf_orientation_n",
)

# The build's check of each stored z against its source's own p-value (ADR 0069,
# #510): the outcome (`EffectConsistencyOutcome`: `passed` / `skipped`, or
# `refused`, which no build writes and validation fails), why (the skip's reason,
# or the rule that refused; blank on a pass), both medians of Delta = log10 p
# implied - log10 p reported, and how many rows they were taken over. Persisted
# per Analysis because a Store keeps no source p-value, so nothing can repeat the
# check once it is built. Every build writes the original five outcome columns on every row;
# ADR 0124 adds seven scan columns, independently absent on releases built before them.
EFFECT_CONSISTENCY = "effect_consistency"

# A 0.4.0 Reference Completion's observed MAF floor (#565, spec §7a and §12.2): the
# Analysis's floor, below which a target got no fill (blank where it was not completed or
# had no usable frequency), and the targets its blocks skipped below it. Present exactly
# on a release a 0.4.0 completion wrote; a table of Analyses read without them is written
# without them, so a 0.3.x release's `analyses.tsv` is unchanged.
COMPLETION_OBSERVED_MAF_FLOOR = "completion_observed_maf_floor"
COMPLETION_N_BELOW_FLOOR_TOTAL = "completion_n_below_floor_total"
COMPLETION_FLOOR_COLUMNS: tuple[str, ...] = (
    COMPLETION_OBSERVED_MAF_FLOOR,
    COMPLETION_N_BELOW_FLOOR_TOTAL,
)
# A 0.4.0 Reference Completion's reference N (#587, spec §7a and §12.2): the N each
# completed Analysis's fills were scaled to, from which a reader states an imputed cell's
# `effective_n` (reference N x r2_pred). The largest N an Analysis that keeps per-variant N
# stores, else its `sample_size`; blank where it was not completed. Present exactly on a
# release a 0.4.0 completion wrote since #587; absent from an Observed-Only release and from
# one completed before, whose reference N was its `sample_size`.
COMPLETION_REFERENCE_N = "completion_reference_n"


def spell_reference_n(n: float) -> str:
    """A reference N as `completion_reference_n` spells it: a whole count without a decimal
    point, any other number as its shortest round-tripping decimal."""
    return str(int(n)) if float(n).is_integer() else repr(float(n))

# Each Analysis's Observed MAF Floor (#568, spec §7a and §12.2): the smallest minor allele
# frequency among its stored observed associations with a usable frequency, recorded when a
# 0.4.0 build writes the release, so a Reference Completion reads it rather than passing over
# every frequency first; blank for an Analysis with no usable frequency, never a default.
# Present on every row of a 0.4.0 Observed-Only release built since #568; absent from one
# built before, from every completed release (whose completion records the floor it applied
# as `completion_observed_maf_floor` and drops this one), and from every 0.3.x release,
# whose `analyses.tsv` is unchanged.
OBSERVED_MAF_FLOOR = "observed_maf_floor"
EFFECT_CONSISTENCY_OUTCOME_COLUMNS: tuple[str, ...] = (
    EFFECT_CONSISTENCY,
    "effect_consistency_reason",
    "effect_consistency_median_abs_delta",
    "effect_consistency_median_delta",
    "effect_consistency_n",
)
# Exact tail counts, the scan's extent and the SE derivation fraction (stores #643).
# These are independently optional: a release built before them keeps them absent.
EFFECT_CONSISTENCY_SCAN_COLUMNS: tuple[str, ...] = (
    "effect_consistency_n_hits_z",
    "effect_consistency_n_hits_p",
    "effect_consistency_n_z_only_far",
    "effect_consistency_n_p_only_far",
    "effect_consistency_n_rows_scanned",
    "effect_consistency_hits_disagree",
    "se_from_p_value",
)
EFFECT_CONSISTENCY_COLUMNS: tuple[str, ...] = (
    *EFFECT_CONSISTENCY_OUTCOME_COLUMNS,
    *EFFECT_CONSISTENCY_SCAN_COLUMNS,
)
# Optional metadata a splice takes from whichever side records it. Absence means
# unmeasured and becomes blank cells, never a zero-valued measurement (ADRs 0123/0124); for
# the effect labels, not known (ADR 0128).
SPLICE_OPTIONAL_COLUMNS: tuple[str, ...] = (
    *EFFECT_LABEL_COLUMNS,
    EAF_SOURCE,
    *EFFECT_CONSISTENCY_SCAN_COLUMNS,
)

# How many of an Analysis's associations the Store does not hold because their
# SE is above 65,504, the largest a `float16` plane holds (issue #338, ADR 0068,
# store-format spec §7a). A non-negative integer, required on every row of a
# release at `format_version` 0.2.3 or later; below it the column may be absent
# or blank, which means unknown and never 0. Carried forward by Reference
# Completion, so a counted cell may hold an imputed value after completion.
N_MISSING_SE_OUT_OF_RANGE = "n_missing_se_out_of_range"
#: The values that column may hold: a non-negative integer, spelt without a sign
#: or a leading zero, or blank (unknown, below format 0.2.3).
NON_NEGATIVE_INTEGER_OR_BLANK = r"^(0|[1-9][0-9]*)?$"

# Produced during or after the build; must not be required of a release
# manifest, which is generated before a build runs.
STORE_ONLY_COLUMNS: tuple[str, ...] = (
    "completed_against",
    "completion_median_pearson_r",
    "completion_n_imputed_total",
    "completion_n_missing_total",
    *COMPLETION_FLOOR_COLUMNS,
    COMPLETION_REFERENCE_N,
    N_MISSING_SE_OUT_OF_RANGE,
    *EAF_ORIENTATION_COLUMNS,
    OBSERVED_MAF_FLOOR,
    *EFFECT_CONSISTENCY_COLUMNS,
    *TOP_HIT_COUNT_COLUMNS,
    *CLUMP_COUNT_COLUMNS,
)

# A reference listing of known registry build-input columns (issue #9's
# worked examples), for callers that want to distinguish "a column the
# registry is known to use" from "a column nobody has documented yet."
# classify_column() itself does NOT consult this tuple: every column outside
# SHARED_CORE_COLUMNS and STORE_ONLY_COLUMNS classifies as registry-only
# regardless of whether it appears here, so an undocumented registry
# build-input column still passes through correctly (the superset property).
REGISTRY_ONLY_COLUMNS: tuple[str, ...] = (
    "source_analysis_id",
    "source_label",
    "trait_ontology_name",
    "trait_ontology_id",
    "source_file",
    "source_bundle_id",
    "checksum",
    "checksum_algorithm",
    "size_bytes",
    "source_genome_build",
    "license",
    "publication_doi",
    "publication_pmid",
    "consortium",
    "source_ancestry_label",
    "analysis_group_id",
    "inclusion_reason",
    "exclude_from_build",
    # The test a source's p-value comes from (issue #371, ADR 0085): a resolver
    # input, required there and never stored.
    "p_value_test",
)

# The subset of SHARED_CORE_COLUMNS that must be present -- as columns, not
# necessarily non-blank per-row values -- in any analyses.tsv, manifest or
# store. Excludes columns opengwasdb only knows how to populate once a build
# has assigned ancestry/phenotype identity (phenotype_id, phenotype_label,
# analysis_label, assigned_ancestry, ancestry_prop_*, analysis_index) and
# columns that are legitimately blank pending resolution (original_sd,
# original_sd_dispersion, n_cases, n_controls -- the latter two required only
# conditionally, see _validate_case_control_counts below).
REQUIRED_COLUMNS: tuple[str, ...] = (
    "analysis_id",
    "stored_effect_scale",
    "sample_size_kind",
    "sample_size_scope",
    "sample_size",
    "original_effect_scale",
    "original_sd_method",
    "ancestry_assignment_method",
)

_VOCABULARIES: dict[str, type[StrEnum]] = {
    "stored_effect_scale": StoredEffectScale,
    "sample_size_kind": SampleSizeKind,
    "sample_size_scope": SampleSizeScope,
    "original_sd_method": OriginalSdMethod,
    "ancestry_assignment_method": AncestryAssignmentMethod,
    "eaf_scope": EafScope,
    EAF_SOURCE: EafSource,
    "eaf_orientation": EafOrientationOutcome,
    EFFECT_CONSISTENCY: EffectConsistencyOutcome,
    **EFFECT_LABEL_VOCABULARIES,
}


class ColumnClass(StrEnum):
    """Which of the three column classes a column belongs to."""

    SHARED_CORE = "shared_core"
    REGISTRY_ONLY = "registry_only"
    STORE_ONLY = "store_only"


def classify_column(name: str) -> ColumnClass:
    """Classify `name` as shared-core, registry-only, or store-only.

    A column absent from every list above still classifies as registry-only:
    the superset property means a manifest may legitimately carry a
    build-input column this module has never been told about.
    """
    if name in SHARED_CORE_COLUMNS or name.startswith(ANCESTRY_PROP_PREFIX):
        return ColumnClass.SHARED_CORE
    if name in STORE_ONLY_COLUMNS:
        return ColumnClass.STORE_ONLY
    return ColumnClass.REGISTRY_ONLY


def sample_size_scope_of(stored: np.ndarray | None) -> SampleSizeScope:
    """The `sample_size_scope` an Analysis's stored per-row N (NaN missing) says it has.

    `variant_level` when its N varies at all (ADR 0117, spec §8): two different
    sizes, or a missing N among present ones, since then one N does not describe every
    row. `analysis_level` when every row holds the same N, or none holds any: the
    Analysis's `sample_size` then says all there is. ``stored`` is the rows a build
    stores, after normalisation and admission, never the raw file's.
    """
    if stored is None:
        return SampleSizeScope.ANALYSIS_LEVEL
    values = np.asarray(stored, dtype=np.float64)
    present = values[~np.isnan(values)]
    if not len(present):
        return SampleSizeScope.ANALYSIS_LEVEL
    varies = len(present) < len(values) or bool(np.any(present != present[0]))
    return SampleSizeScope.VARIANT_LEVEL if varies else SampleSizeScope.ANALYSIS_LEVEL


def owes_orientation_record(row: Mapping[str, str]) -> bool:
    """Whether an `analyses.tsv` row must be matched by its record in the manifest's
    `provenance.eaf_orientation.analyses` (spec §9.1, issue #115): a row storing
    per-association EAF (`eaf_scope=association`) that records an `eaf_orientation`
    outcome, which only the evidence stamps (`build.eaf_orientation
    .apply_orientation_evidence`). A row whose frequencies are absent or the panel's owes
    none; a blank outcome is a fault of its own (`validation.rules.analyses`)."""
    return (row.get("eaf_scope", "") == EafScope.ASSOCIATION.value
            and bool(row.get("eaf_orientation", "")))


#: What an Analysis whose frequencies are the LD panel's must not record, and why: each
#: would treat those frequencies as evidence about the study (ADR 0123).
_PANEL_FREQUENCY_CONTRADICTIONS: tuple[tuple[str, str, str], ...] = (
    ("eaf_orientation", EafOrientationOutcome.PASSED.value,
     "the panel's frequencies agree with any panel of its ancestry, so they cannot show "
     "its effect direction"),
    ("ancestry_assignment_method", AncestryAssignmentMethod.AF_ASSIGNED.value,
     "a fit to the panel's frequencies returns the panel's ancestry, whatever the study's"),
    ("original_sd_method", OriginalSdMethod.ESTIMATED_FROM_SOURCE_MAF.value,
     "an SD estimated from the panel's frequencies is estimated_from_reference_maf"),
)


def panel_frequency_contradictions(row: Mapping[str, str | None]) -> Iterator[str]:
    """Why a manifest or `analyses.tsv` row whose frequencies are the LD panel's
    (`eaf_source = reference_panel`) contradicts itself, one reason per column; none for
    any other row. A manifest refuses the first, and `validate` reports each."""
    if (row.get(EAF_SOURCE) or "") != EafSource.REFERENCE_PANEL.value:
        return
    for column, refused, why in _PANEL_FREQUENCY_CONTRADICTIONS:
        if (row.get(column) or "") == refused:
            yield (
                f"analysis {row.get('analysis_id', '')!r} has {EAF_SOURCE}="
                f"{EafSource.REFERENCE_PANEL.value} but {column}={refused}: {why}"
            )


def write_analyses(path: str | Path, table: AnalysesTable) -> Path:
    """Write `table` back to a TSV file, in its own column order."""
    out_path = Path(path)
    with out_path.open("w", newline="", encoding="utf-8") as handle:
        handle.write(_analyses_text(table))
    return out_path


def _analyses_text(table: AnalysesTable) -> str:
    """`table` as `analyses.tsv` spells it, in its own column order."""
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(table.fieldnames), delimiter="\t")
    writer.writeheader()
    for row in table.rows:
        writer.writerow(row)
    return buffer.getvalue()


def validate_analyses(table: AnalysesTable) -> list[str]:
    """Validate `table` against the analyses.tsv contract.

    Returns a list of error strings (empty means valid), following this
    package's existing convention (`opengwasdb.validation.validate`) of
    accumulating actionable errors rather than raising on the first problem.
    """
    errors: list[str] = []
    fieldnames = set(table.fieldnames)

    missing = [column for column in REQUIRED_COLUMNS if column not in fieldnames]
    if missing:
        errors.append(f"analyses.tsv is missing required column(s): {', '.join(missing)}")
    errors.extend(_info_policy_header_errors(table.fieldnames))
    errors.extend(_maf_header_errors(table.fieldnames))

    for row in table.rows:
        analysis_id = row.get("analysis_id") or "<unknown analysis_id>"
        # A required column present in the header but blank on this row is
        # equally a missing-required-column failure from the row's point of
        # view -- it just cannot be caught by the header-level check above.
        _validate_required_values(row, analysis_id, fieldnames, errors)
        errors.extend(_vocabulary_errors(row, analysis_id))
        _validate_counts(row, analysis_id, fieldnames, errors)
        errors.extend(effect_label_faults(row))
        _validate_info_policy(row, analysis_id, errors)
        _validate_maf_policy(row, analysis_id, errors)

    return errors


def _vocabulary_errors(row: dict[str, str], analysis_id: str) -> Iterator[str]:
    """Each controlled cell of `row` that is outside its vocabulary; a blank is not judged."""
    for column, vocabulary in _VOCABULARIES.items():
        value = row.get(column, "")
        allowed = [member.value for member in vocabulary]
        if value and value not in allowed:
            yield (
                f"analysis {analysis_id!r} has invalid {column} {value!r}; "
                f"expected one of {allowed}"
            )


def _validate_required_values(
    row: dict[str, str], analysis_id: str, fieldnames: set[str], errors: list[str]
) -> None:
    for column in REQUIRED_COLUMNS:
        if column in fieldnames and not row.get(column, ""):
            errors.append(f"analysis {analysis_id!r} has no value for required column {column!r}")


def _info_policy_header_errors(fieldnames: tuple[str, ...]) -> list[str]:
    duplicates = [name for name in INFO_SCORE_COLUMNS if fieldnames.count(name) > 1]
    if duplicates:
        return [f"analyses.tsv has ambiguous INFO policy column(s): {', '.join(duplicates)}"]
    return []


def _maf_header_errors(fieldnames: tuple[str, ...]) -> list[str]:
    duplicates = [name for name in MAF_COLUMNS if fieldnames.count(name) > 1]
    if duplicates:
        return [f"analyses.tsv has ambiguous MAF policy column(s): {', '.join(duplicates)}"]
    return []


def _validate_info_policy(row: dict[str, str], analysis_id: str, errors: list[str]) -> None:
    try:
        parse_info_score_policy(row)
    except ValueError as exc:
        errors.append(f"analysis {analysis_id!r} has invalid INFO policy: {exc}")


def _validate_maf_policy(row: dict[str, str], analysis_id: str, errors: list[str]) -> None:
    try:
        parse_maf_policy(row)
    except ValueError as exc:
        errors.append(f"analysis {analysis_id!r} has invalid MAF policy: {exc}")


def _validate_counts(
    row: dict[str, str], analysis_id: str, fieldnames: set[str], errors: list[str]
) -> None:
    """The per-Analysis counts a row carries: case/control counts and
    `n_missing_se_out_of_range`."""
    _validate_case_control_counts(row, analysis_id, fieldnames, errors)
    _validate_se_out_of_range_count(row, analysis_id, errors)


def _validate_se_out_of_range_count(
    row: dict[str, str], analysis_id: str, errors: list[str]
) -> None:
    """A recorded `n_missing_se_out_of_range` is a non-negative integer; blank is
    unknown (issue #338). Whether blank is allowed is the release's format's
    question, which `validate` asks."""
    value = row.get(N_MISSING_SE_OUT_OF_RANGE, "")
    if not re.fullmatch(NON_NEGATIVE_INTEGER_OR_BLANK, value):
        errors.append(
            f"analysis {analysis_id!r} has {N_MISSING_SE_OUT_OF_RANGE} {value!r}; "
            "expected a non-negative integer"
        )


def _validate_case_control_counts(
    row: dict[str, str],
    analysis_id: str,
    fieldnames: set[str],
    errors: list[str],
) -> None:
    """A log odds or log hazard row has both counts, or says they are not known
    (`counts_marked_missing`, ADR 0128): one without the other is a fault."""
    if row.get("stored_effect_scale", "") not in LOG_SCALES or counts_marked_missing(row):
        return
    scale = row["stored_effect_scale"]
    for column in ("n_cases", "n_controls"):
        if column in fieldnames and row.get(column, ""):
            continue
        errors.append(f"analysis {analysis_id!r} has stored_effect_scale={scale!r} but no {column}")


def to_json_schema() -> dict[str, Any]:
    """A JSON Schema description of the analyses.tsv contract.

    The machine-readable artifact issue #16 asks for, so a consumer outside
    this package (`opengwasdb-stores`) can validate emitted manifests without
    vendoring or hand-copying the vocabulary. `additionalProperties: true`
    encodes the superset property directly: registry-only, store-only, and
    genuinely unrecognised columns are all schema-valid.
    """
    properties: dict[str, Any] = {}
    for column in (*SHARED_CORE_COLUMNS, *STORE_ONLY_COLUMNS):
        prop: dict[str, Any] = {"type": "string"}
        vocabulary = _VOCABULARIES.get(column)
        if vocabulary is not None:
            prop["enum"] = [member.value for member in vocabulary]
        if column == N_MISSING_SE_OUT_OF_RANGE:
            # A TSV cell, so a string: a non-negative integer, or blank -- unknown,
            # in a release before format 0.2.3 (issue #338). Whether blank is
            # allowed depends on the release's format_version, which a row cannot
            # see, so `validate` holds a 0.2.3 release to a value on every row.
            prop["pattern"] = NON_NEGATIVE_INTEGER_OR_BLANK
            prop["description"] = (
                "Associations not stored for an SE above 65,504: a non-negative "
                "integer; blank (unknown) only below format_version 0.2.3."
            )
        properties[column] = prop
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "OpenGWASDB analyses.tsv",
        "description": "Analytical Metadata contract, store-format spec §7a.",
        "type": "object",
        "properties": properties,
        "required": list(REQUIRED_COLUMNS),
        "additionalProperties": True,
    }


# --- Shared Analysis Metadata model (ADR 0034/0035, issue #67) ------------
#
# `Analysis` is the single in-repo representation of one analyses.tsv row
# under the unified schema every Primary Storage Layout shares (ADR 0034,
# store-format spec §7a): no `phenotype_id`/`phenotype_label`/`trait_id`,
# Trait identity carried instead by `analysis_label`/`trait_ontology_id`/
# `trait_ontology_label` -- polymorphic-by-Trait-kind enough to also carry
# gene identity for gene-centric Analyses, so there is no separate
# `gene_id`/`gene_name` pair either (ADR 0035). Dense and Hybrid build/
# completion (issue #68) write
# against this model directly. SHARED_CORE_COLUMNS/STORE_ONLY_COLUMNS/
# REGISTRY_ONLY_COLUMNS above still describe the pre-ADR-0034 schema and are
# retained for `opengwasdb-stores` manifest validation
# (`classify_column`/`to_json_schema`) until that registry-side migration
# (out of scope here) lands -- Ragged's SQLite `analyses` table migration onto
# this model is issue #69 onward.

ANALYSIS_COLUMNS: tuple[str, ...] = (
    "analysis_index",
    "analysis_id",
    "analysis_label",
    "trait_ontology_id",
    "trait_ontology_label",
    "tissue",
    "context",
    "trait_chr",
    "trait_bp",
    *_SCALE_TO_COUNTS_COLUMNS,
    "eaf_scope",
    EAF_SOURCE,
    "original_effect_scale",
    "original_sd",
    "original_sd_method",
    "original_sd_dispersion",
    "license",
    "publication_doi",
    "publication_pmid",
    "consortium",
    "first_author",
    # The Clumps' counts are store-only too, but no `Analysis` field: only the step
    # that writes the Clumps writes them (`write_analysis_columns`, ADR 0106 §10).
    *(name for name in STORE_ONLY_COLUMNS if name not in CLUMP_COUNT_COLUMNS),
)

# Columns a prior `analyses.tsv` schema carried that this one deliberately
# drops -- `phenotype_id`/`phenotype_label`/`trait_id` (ADR 0034) and
# `gene_id`/`gene_name` (ADR 0035, both superseded by `analysis_label`/
# `trait_ontology_id`/`trait_ontology_label`). A built store's analyses.tsv
# carrying any of these is a validation failure (store-format spec §7a: "a
# Store Release built against a prior column list is not a valid Store
# Release against this one"), checked by
# `opengwasdb.validation.validate._validate_analyses_tsv`.
RETIRED_ANALYSIS_COLUMNS: tuple[str, ...] = (
    "phenotype_id",
    "phenotype_label",
    "trait_id",
    "gene_id",
    "gene_name",
)

_ANALYSIS_SAMPLE_SIZE_KIND_INDEX = ANALYSIS_COLUMNS.index("sample_size_kind")


@dataclass(frozen=True)
class Analysis:
    """One Analysis's Analytical + Attribution Metadata (store-format spec
    §7a, ADR 0034/0035) -- the schema every layout's `analyses.tsv` shares.

    Every field beyond `analysis_id` is optional and blank by default: most
    build paths genuinely have no source for ontology mapping, sample size,
    ancestry, or attribution -- writing "" for an unresolved column is
    honest, not a fabrication, matching this module's existing tolerance for
    blank shared-core columns.

    `analysis_index` is captured on read so a caller inspecting an existing
    table can see it, but `analyses_table_from_records` always reassigns it
    from each record's position when writing -- never from this field. An
    Analysis's position in the list *is* its `analysis_index`, which is also
    the column index a Dense/Hybrid store's z/se arrays are keyed by
    (`opengwasdb.layouts.dense.build`); honouring a caller-supplied value
    that had drifted from list order would silently desynchronise
    `analyses.tsv` from those arrays, which is worse than the writer being
    authoritative here the way it already is for `analysis_index` on every
    fresh build.
    """

    analysis_id: str
    analysis_index: str = ""
    analysis_label: str = ""
    trait_ontology_id: str = ""
    trait_ontology_label: str = ""
    tissue: str = ""
    context: str = ""
    trait_chr: str = ""
    trait_bp: str = ""
    stored_effect_scale: str = ""
    # What beta means beyond its scale (ADR 0128, `model.effect_labels`), as the manifest
    # said; blank is not known. None is an Analysis whose manifest or `analyses.tsv` has no
    # such column; a table of only such Analyses is written without them.
    effect_unit: str | None = None
    effect_type: str | None = None
    effect_exposure: str | None = None
    effect_exposure_unit: str | None = None
    effect_derivation: str | None = None
    assigned_ancestry: str = ""
    ancestry_assignment_method: str = ""
    ancestry_prop: dict[str, str] = field(default_factory=dict)  # {population: proportion}
    sample_size_kind: str = ""
    sample_size_scope: str = ""
    sample_size: str = ""
    n_cases: str = ""
    n_controls: str = ""
    # How to read this Analysis's `eaf` cells (ADR 0036, spec §9): "absent" or
    # "" when the build stored none, "association" when it stored a per-cell
    # value. Derived by the builder from what it actually wrote -- never copied
    # from a manifest, which cannot know what the source file turned out to
    # contain.
    eaf_scope: str = ""
    # Whose frequencies those cells are (ADR 0123): `study` or `reference_panel`, as
    # the manifest row said (a blank cell there is `study`). None is an Analysis whose
    # manifest or `analyses.tsv` has no such column; a table of only such Analyses is
    # written without it, so a Store built or rewritten without it stays without it.
    eaf_source: str | None = None
    original_effect_scale: str = ""
    original_sd: str = ""
    original_sd_method: str = ""
    original_sd_dispersion: str = ""
    license: str = ""
    publication_doi: str = ""
    publication_pmid: str = ""
    consortium: str = ""
    first_author: str = ""
    completed_against: str = ""
    completion_median_pearson_r: str = ""
    completion_n_imputed_total: str = ""
    completion_n_missing_total: str = ""
    # A 0.4.0 completion's observed MAF floor and the targets it skipped below it (#565);
    # None is an Analysis read from, or completed into, a release without the columns.
    completion_observed_maf_floor: str | None = None
    completion_n_below_floor_total: str | None = None
    # A 0.4.0 completion's reference N (#587); None is an Analysis read from, or completed
    # into, a release without the column.
    completion_reference_n: str | None = None
    # Associations not stored for an SE above 65,504 (issue #338, spec §7a).
    # Blank means unknown -- a release written before format 0.2.3 -- and is
    # never read as 0. After Reference Completion a counted cell may hold an
    # imputed value: the count says what the source could not hold.
    n_missing_se_out_of_range: str = ""
    # EAF orientation evidence (issue #115). Blank on an Analysis no build-time
    # check ever ran over -- which validation treats as a store that predates
    # the check, not as one that passed it.
    eaf_orientation: str = ""
    eaf_orientation_r: str = ""
    eaf_orientation_n: str = ""
    # The Analysis's Observed MAF Floor as `observed_maf_floor.floor_text` writes it (#568);
    # None is an Analysis read from, or built into, a release without the column.
    observed_maf_floor: str | None = None
    # The build's effect-consistency check (ADR 0069, #510). A builder stamps it
    # (`apply_consistency_evidence`); blank is a build that did not, which
    # validation fails. None is an Analysis read from an `analyses.tsv` with no
    # such column, a release built before #510: a table of only such Analyses is
    # written without the columns, so a rewrite keeps the release pre-#510.
    effect_consistency: str | None = ""
    effect_consistency_reason: str = ""
    effect_consistency_median_abs_delta: str = ""
    effect_consistency_median_delta: str = ""
    effect_consistency_n: str = ""
    effect_consistency_n_hits_z: str | None = None
    effect_consistency_n_hits_p: str | None = None
    effect_consistency_n_z_only_far: str | None = None
    effect_consistency_n_p_only_far: str | None = None
    effect_consistency_n_rows_scanned: str | None = None
    effect_consistency_hits_disagree: str | None = None
    se_from_p_value: str | None = None
    n_hits_5e8: str = ""
    n_hits_5e6: str = ""
    n_hits_5e4: str = ""

    def __post_init__(self) -> None:
        if not self.analysis_id:
            raise ValueError("Analysis.analysis_id must not be blank")

# Shared-core `analyses.tsv` columns every layout's build manifest may supply
# and no builder may interpret: the manifest producer owns the fact, the
# builder copies it through verbatim (issue #86 for Dense/Hybrid, #83 for
# Ragged). Kept as one list so a column added here reaches every layout at
# once, rather than each builder growing its own drifting copy -- the
# divergence issue #83 exists to close.
PASSTHROUGH_MANIFEST_COLUMNS: tuple[str, ...] = (
    "ancestry_assignment_method",
    "sample_size_kind",
    "sample_size_scope",
    "n_cases",
    "n_controls",
    "original_effect_scale",
    "original_sd_method",
    "license",
    "publication_doi",
    "publication_pmid",
    "consortium",
    "first_author",
)


def _manifest_eaf_source(row: Mapping[str, str | None], analysis_id: str) -> str | None:
    """A manifest row's `eaf_source`, None where the manifest has no such column; refused
    where unknown, or where the row records what panel frequencies cannot mean."""
    if EAF_SOURCE not in row:
        return None
    source = parse_eaf_source(row[EAF_SOURCE], analysis_id).value
    for reason in panel_frequency_contradictions({**row, "analysis_id": analysis_id}):
        raise ValueError(reason)
    return source


@dataclass(frozen=True)
class PassthroughMetadata:
    """The `PASSTHROUGH_MANIFEST_COLUMNS` values one manifest row carries.

    One type rather than a dozen loose parameters threaded through each
    builder: these columns always travel together, are always strings, and
    are always copied rather than computed. `ancestry_prop` rides along
    because it is shared-core too (`ANCESTRY_PROP_PREFIX`) and equally
    uninterpreted -- it is just dict-shaped rather than scalar, one column
    per reference population.

    Every field defaults to blank. A manifest that omits a column produces a
    blank value in the built store's `analyses.tsv`, which is honest: only
    the manifest producer knows how ancestry was assigned or what licence
    the source carries, so a builder that guessed would be fabricating.
    """

    ancestry_assignment_method: str = ""
    sample_size_kind: str = ""
    sample_size_scope: str = ""
    n_cases: str = ""
    n_controls: str = ""
    original_effect_scale: str = ""
    original_sd_method: str = ""
    license: str = ""
    publication_doi: str = ""
    publication_pmid: str = ""
    consortium: str = ""
    first_author: str = ""
    ancestry_prop: dict[str, str] = field(default_factory=dict)
    #: Whose frequencies the Analysis's `eaf` cells are (ADR 0123), parsed rather than
    #: copied: `study` for a blank cell, and refused, naming the Analysis, for a value
    #: that is neither. None where the manifest has no such column, so a Store built
    #: from it has none either. A builder also reads it, to keep panel frequencies out
    #: of the EAF orientation check (`build.eaf_orientation`).
    eaf_source: str | None = None
    #: The effect labels (ADR 0128), checked against each other and the row's scale, then
    #: copied. None where the manifest has no such column.
    effect_unit: str | None = None
    effect_type: str | None = None
    effect_exposure: str | None = None
    effect_exposure_unit: str | None = None
    effect_derivation: str | None = None

    @classmethod
    def from_manifest_row(
        cls, row: Mapping[str, str | None], *, analysis_id: str
    ) -> PassthroughMetadata:
        """Read the passthrough columns out of one raw manifest row, `analysis_id`'s."""
        return cls(
            **{column: row.get(column) or "" for column in PASSTHROUGH_MANIFEST_COLUMNS},
            ancestry_prop={
                key[len(ANCESTRY_PROP_PREFIX):]: value
                for key, value in row.items()
                if key.startswith(ANCESTRY_PROP_PREFIX) and value
            },
            eaf_source=_manifest_eaf_source(row, analysis_id),
            **read_effect_labels(row, analysis_id),
        )

    def applied_to(self, analysis: Analysis) -> Analysis:
        """`analysis` with these columns filled in."""
        return replace(analysis, **asdict(self))


def _written_columns(analyses: list[Analysis]) -> tuple[str, ...]:
    """`ANALYSIS_COLUMNS`, without optional columns a release predates: effect labels
    (ADR 0128), EAF source (ADR 0123), effect consistency (#510 and ADR 0124), the observed
    MAF floor, and the reference N (#587), unless a build or completion recorded them."""
    consistency = not analyses or any(a.effect_consistency is not None for a in analyses)
    scanned = _consistency_scanned(analyses)
    optional = (
        (_effect_labels_recorded(analyses), EFFECT_LABEL_COLUMNS),
        (_eaf_source_recorded(analyses), (EAF_SOURCE,)),
        (consistency, EFFECT_CONSISTENCY_OUTCOME_COLUMNS),
        (scanned, EFFECT_CONSISTENCY_SCAN_COLUMNS),
        (_floored(analyses), COMPLETION_FLOOR_COLUMNS),
        (_observed_floored(analyses), (OBSERVED_MAF_FLOOR,)),
        (_reference_n_recorded(analyses), (COMPLETION_REFERENCE_N,)),
    )
    dropped = {column for kept, columns in optional if not kept for column in columns}
    return tuple(c for c in ANALYSIS_COLUMNS if c not in dropped)


def _consistency_scanned(analyses: list[Analysis]) -> bool:
    return not analyses or any(
        a.effect_consistency_hits_disagree is not None for a in analyses
    )


def _effect_labels_recorded(analyses: list[Analysis]) -> bool:
    """Whether some Analysis carries an effect label column (ADR 0128): all five are
    written then, blank where an Analysis has none."""
    return any(getattr(a, name) is not None for a in analyses for name in EFFECT_LABEL_COLUMNS)


def _eaf_source_recorded(analyses: list[Analysis]) -> bool:
    """Whether some Analysis says whose allele frequencies it holds (ADR 0123)."""
    return any(a.eaf_source is not None for a in analyses)


def _reference_n_recorded(analyses: list[Analysis]) -> bool:
    """Whether a 0.4.0 completion recorded each Analysis's reference N (#587): for every
    Analysis or none."""
    return _recorded_by_all(
        {a.completion_reference_n is not None for a in analyses},
        f"{COMPLETION_REFERENCE_N} is recorded for some Analyses and not others: a 0.4.0 "
        "completion records it for every Analysis",
    )


def _recorded_by_all(recorded: set[bool], mixed: str) -> bool:
    """Whether every Analysis records a column (a value, blank included), from the set of
    whether each does; refused, with ``mixed``, where some do and others do not, as each
    writer records its columns for every Analysis or none (#565, #568)."""
    if len(recorded) > 1:
        raise ValueError(mixed)
    return recorded == {True}


def _observed_floored(analyses: list[Analysis]) -> bool:
    """Whether a 0.4.0 build recorded each Analysis's Observed MAF Floor (#568): for every
    Analysis or none."""
    return _recorded_by_all(
        {a.observed_maf_floor is not None for a in analyses},
        f"{OBSERVED_MAF_FLOOR} is recorded for some Analyses and not others: a build "
        "records it for every Analysis",
    )


def _floored(analyses: list[Analysis]) -> bool:
    """Whether a 0.4.0 completion recorded the floor's columns: for every Analysis or none."""
    return _recorded_by_all(
        {a.completion_observed_maf_floor is not None for a in analyses}
        | {a.completion_n_below_floor_total is not None for a in analyses},
        f"{COMPLETION_OBSERVED_MAF_FLOOR} and {COMPLETION_N_BELOW_FLOOR_TOTAL} are recorded "
        "for some Analyses and not others: a 0.4.0 completion records both for every Analysis",
    )


def _analysis_fieldnames(analyses: list[Analysis]) -> tuple[str, ...]:
    prop_populations = sorted({pop for a in analyses for pop in a.ancestry_prop})
    columns = _written_columns(analyses)
    return (
        *columns[:_ANALYSIS_SAMPLE_SIZE_KIND_INDEX],
        *(f"{ANCESTRY_PROP_PREFIX}{pop}" for pop in prop_populations),
        *columns[_ANALYSIS_SAMPLE_SIZE_KIND_INDEX:],
    )


def _analysis_row(index: int, a: Analysis, fieldnames: tuple[str, ...]) -> dict[str, str]:
    # `index`, not `a.analysis_index`: the writer is authoritative on
    # position (see Analysis's docstring for why honouring a caller-supplied
    # value would be unsafe).
    row = {
        "analysis_index": str(index),
        "analysis_id": a.analysis_id,
        "analysis_label": a.analysis_label,
        "trait_ontology_id": a.trait_ontology_id,
        "trait_ontology_label": a.trait_ontology_label,
        "tissue": a.tissue,
        "context": a.context,
        "trait_chr": a.trait_chr,
        "trait_bp": a.trait_bp,
        "stored_effect_scale": a.stored_effect_scale,
        **_effect_label_cells(a),
        "assigned_ancestry": a.assigned_ancestry,
        "ancestry_assignment_method": a.ancestry_assignment_method,
        "sample_size_kind": a.sample_size_kind,
        "sample_size_scope": a.sample_size_scope,
        "sample_size": a.sample_size,
        "n_cases": a.n_cases,
        "n_controls": a.n_controls,
        "eaf_scope": a.eaf_scope,
        EAF_SOURCE: a.eaf_source or "",
        "original_effect_scale": a.original_effect_scale,
        "original_sd": a.original_sd,
        "original_sd_method": a.original_sd_method,
        "original_sd_dispersion": a.original_sd_dispersion,
        "license": a.license,
        "publication_doi": a.publication_doi,
        "publication_pmid": a.publication_pmid,
        "consortium": a.consortium,
        "first_author": a.first_author,
        "completed_against": a.completed_against,
        "completion_median_pearson_r": a.completion_median_pearson_r,
        "completion_n_imputed_total": a.completion_n_imputed_total,
        "completion_n_missing_total": a.completion_n_missing_total,
        COMPLETION_OBSERVED_MAF_FLOOR: a.completion_observed_maf_floor or "",
        COMPLETION_N_BELOW_FLOOR_TOTAL: a.completion_n_below_floor_total or "",
        COMPLETION_REFERENCE_N: a.completion_reference_n or "",
        N_MISSING_SE_OUT_OF_RANGE: a.n_missing_se_out_of_range,
        "eaf_orientation": a.eaf_orientation,
        "eaf_orientation_r": a.eaf_orientation_r,
        "eaf_orientation_n": a.eaf_orientation_n,
        OBSERVED_MAF_FLOOR: a.observed_maf_floor or "",
        "effect_consistency": a.effect_consistency or "",
        "effect_consistency_reason": a.effect_consistency_reason,
        "effect_consistency_median_abs_delta": a.effect_consistency_median_abs_delta,
        "effect_consistency_median_delta": a.effect_consistency_median_delta,
        "effect_consistency_n": a.effect_consistency_n,
        **_analysis_scan_row(a),
        "n_hits_5e8": a.n_hits_5e8,
        "n_hits_5e6": a.n_hits_5e6,
        "n_hits_5e4": a.n_hits_5e4,
    }
    return _fitted_row(row, a, fieldnames)


def _effect_label_cells(a: Analysis) -> dict[str, str]:
    return {name: getattr(a, name) or "" for name in EFFECT_LABEL_COLUMNS}


def _analysis_scan_row(a: Analysis) -> dict[str, str]:
    return {
        column: getattr(a, column) or "" for column in EFFECT_CONSISTENCY_SCAN_COLUMNS
    }


def _fitted_row(row: dict[str, str], a: Analysis, fieldnames: tuple[str, ...]) -> dict[str, str]:
    """`row` with `a`'s ancestry proportions added and the optional columns
    `fieldnames` does not write taken out."""
    for column in fieldnames:
        if column.startswith(ANCESTRY_PROP_PREFIX):
            row[column] = a.ancestry_prop.get(column[len(ANCESTRY_PROP_PREFIX):], "")
    optional = (
        *EFFECT_LABEL_COLUMNS, EAF_SOURCE, *EFFECT_CONSISTENCY_COLUMNS, *COMPLETION_FLOOR_COLUMNS,
        COMPLETION_REFERENCE_N, OBSERVED_MAF_FLOOR,
    )
    for column in optional:
        # no Analysis has effect labels (ADR 0128), or says whose its frequencies are
        # (ADR 0123), a release built before #510, not floored (#565), without a recorded
        # reference N (#587), or built before #568
        if column not in fieldnames:
            del row[column]
    return row


def _analysis_from_row(row: dict[str, str], fieldnames: tuple[str, ...]) -> Analysis:
    return Analysis(
        analysis_id=row["analysis_id"],
        analysis_index=row.get("analysis_index", ""),
        analysis_label=row.get("analysis_label", ""),
        trait_ontology_id=row.get("trait_ontology_id", ""),
        trait_ontology_label=row.get("trait_ontology_label", ""),
        tissue=row.get("tissue", ""),
        context=row.get("context", ""),
        trait_chr=row.get("trait_chr", ""),
        trait_bp=row.get("trait_bp", ""),
        stored_effect_scale=row.get("stored_effect_scale", ""),
        **{name: row.get(name) for name in EFFECT_LABEL_COLUMNS},
        assigned_ancestry=row.get("assigned_ancestry", ""),
        ancestry_assignment_method=row.get("ancestry_assignment_method", ""),
        ancestry_prop={
            key[len(ANCESTRY_PROP_PREFIX):]: row.get(key, "")
            for key in fieldnames
            if key.startswith(ANCESTRY_PROP_PREFIX)
        },
        sample_size_kind=row.get("sample_size_kind", ""),
        sample_size_scope=row.get("sample_size_scope", ""),
        sample_size=row.get("sample_size", ""),
        n_cases=row.get("n_cases", ""),
        n_controls=row.get("n_controls", ""),
        eaf_scope=row.get("eaf_scope", ""),
        eaf_source=row.get(EAF_SOURCE),
        original_effect_scale=row.get("original_effect_scale", ""),
        original_sd=row.get("original_sd", ""),
        original_sd_method=row.get("original_sd_method", ""),
        original_sd_dispersion=row.get("original_sd_dispersion", ""),
        license=row.get("license", ""),
        publication_doi=row.get("publication_doi", ""),
        publication_pmid=row.get("publication_pmid", ""),
        consortium=row.get("consortium", ""),
        first_author=row.get("first_author", ""),
        completed_against=row.get("completed_against", ""),
        completion_median_pearson_r=row.get("completion_median_pearson_r", ""),
        completion_n_imputed_total=row.get("completion_n_imputed_total", ""),
        completion_n_missing_total=row.get("completion_n_missing_total", ""),
        completion_observed_maf_floor=row.get(COMPLETION_OBSERVED_MAF_FLOOR),
        completion_n_below_floor_total=row.get(COMPLETION_N_BELOW_FLOOR_TOTAL),
        completion_reference_n=row.get(COMPLETION_REFERENCE_N),
        n_missing_se_out_of_range=row.get(N_MISSING_SE_OUT_OF_RANGE, ""),
        eaf_orientation=row.get("eaf_orientation", ""),
        eaf_orientation_r=row.get("eaf_orientation_r", ""),
        eaf_orientation_n=row.get("eaf_orientation_n", ""),
        observed_maf_floor=row.get(OBSERVED_MAF_FLOOR),
        effect_consistency=row.get(EFFECT_CONSISTENCY, "") if EFFECT_CONSISTENCY in fieldnames
        else None,
        effect_consistency_reason=row.get("effect_consistency_reason", ""),
        effect_consistency_median_abs_delta=row.get("effect_consistency_median_abs_delta", ""),
        effect_consistency_median_delta=row.get("effect_consistency_median_delta", ""),
        effect_consistency_n=row.get("effect_consistency_n", ""),
        **_analysis_scan_from_row(row),
        n_hits_5e8=row.get("n_hits_5e8", ""),
        n_hits_5e6=row.get("n_hits_5e6", ""),
        n_hits_5e4=row.get("n_hits_5e4", ""),
    )


def _analysis_scan_from_row(row: dict[str, str]) -> dict[str, str | None]:
    return {column: row.get(column) for column in EFFECT_CONSISTENCY_SCAN_COLUMNS}


def analyses_table_from_records(analyses: list[Analysis]) -> AnalysesTable:
    """Build an `AnalysesTable` from `Analysis` records, assigning
    `analysis_index` by each record's position in `analyses`.

    Rejects a duplicate `analysis_id` here rather than leaving every caller
    to enforce store-format spec §7a's "`analysis_id` MUST be unique within
    a Store Release" independently.
    """
    seen: set[str] = set()
    for a in analyses:
        if a.analysis_id in seen:
            raise ValueError(f"duplicate analysis_id: {a.analysis_id!r}")
        seen.add(a.analysis_id)

    fieldnames = _analysis_fieldnames(analyses)
    return AnalysesTable(
        fieldnames=fieldnames,
        rows=tuple(_analysis_row(i, a, fieldnames) for i, a in enumerate(analyses)),
    )


def write_analysis_records(path: str | Path, analyses: list[Analysis]) -> Path:
    """Write `analyses` to `path` as an `analyses.tsv` file."""
    return write_analyses(path, analyses_table_from_records(analyses))


def write_analysis_columns(path: str | Path, columns: Mapping[str, list[str]]) -> Path:
    """Set whole columns of the `analyses.tsv` at `path` in place, one value per row.

    The one in-place write of `analyses.tsv`: the Clumps' counts, which `opengwasdb
    clump` adds to an existing release (spec §21.4, ADR 0106 §10). A column the table
    holds keeps its place; a new one is added at the end. Every other column and value
    is written back as read. The write is `model.files.replace_durably`: a reader sees
    the old table or the new one, and the file keeps its mode and group.
    """
    table_path = Path(path)
    table = read_analyses(table_path)
    for name, values in columns.items():
        if len(values) != len(table.rows):
            raise ValueError(
                f"{table_path}: {len(values)} values for column {name!r}, "
                f"{len(table.rows)} Analyses"
            )
    fieldnames = (*table.fieldnames, *(name for name in columns if name not in table.fieldnames))
    rows = tuple(
        {**row, **{name: values[i] for name, values in columns.items()}}
        for i, row in enumerate(table.rows)
    )
    replace_durably(table_path, _analyses_text(AnalysesTable(fieldnames=fieldnames, rows=rows)))
    return table_path


def read_analysis_records(path: str | Path) -> list[Analysis]:
    """Read `analyses.tsv` at `path` back into `Analysis` records, in file order."""
    table = read_analyses(path)
    return [_analysis_from_row(row, table.fieldnames) for row in table.rows]


def with_se_out_of_range(
    analyses: list[Analysis], counts: np.ndarray, *, carried_forward: bool = False
) -> list[Analysis]:
    """`analyses` with `n_missing_se_out_of_range` set from `counts`, one per Analysis.

    `carried_forward` adds each count onto the one the Analysis already
    records -- Reference Completion carrying its source's count (issue #338) --
    and refuses an Analysis whose count is unknown (blank) rather than read it
    as 0: what a release before format 0.2.3 left out is the caller's to state.
    """
    counts = np.asarray(counts, dtype=np.int64)
    if len(counts) != len(analyses):
        raise ValueError(f"{len(counts)} counts for {len(analyses)} Analyses")
    if (counts < 0).any():
        raise ValueError(f"a negative {N_MISSING_SE_OUT_OF_RANGE}: {counts.tolist()}")
    out = []
    for a, count in zip(analyses, counts.tolist(), strict=True):
        if carried_forward:
            recorded = a.n_missing_se_out_of_range
            if not recorded:
                raise ValueError(
                    f"analysis {a.analysis_id!r}: {N_MISSING_SE_OUT_OF_RANGE} is unknown "
                    "(blank), so a count cannot be added onto it"
                )
            count += int(recorded)
        out.append(replace(a, n_missing_se_out_of_range=str(count)))
    return out


def reset_top_hit_counts(analyses: list[Analysis]) -> list[Analysis]:
    """Blank each Analysis's carried-forward Top-Hit Counts (ADR 0032).

    Reference Completion changes z/se via imputation, so a source release's
    pre-completion Top-Hit Counts describe a different association list from
    the completed one and must not be carried forward or added onto. A blank
    `n_hits_*` field reads as zero to `add_hit_counts()`, so clearing the
    three fields here makes that recomputation *set* fresh post-completion
    counts instead of accumulating stale ones. Shared by the Dense and Ragged
    completion drivers, which differ only in the layout-specific Analysis
    updates they apply around this reset.
    """
    return [replace(a, n_hits_5e8="", n_hits_5e6="", n_hits_5e4="") for a in analyses]


def ancestry_impute_mask(
    analyses: list[Analysis], impute_analysis_ids: set[str] | None
) -> np.ndarray | None:
    """The per-Analysis ancestry-match impute filter (ADR 0028), as a boolean
    mask over `analyses` in list order, or ``None`` when no filter applies.

    ``None`` (impute every Analysis) is what a source with no ancestry
    information gets; a set keeps exactly the Analyses whose ``analysis_id``
    it holds imputed and carries the rest through observed-only. Mask position
    mirrors list order -- an Analysis's position in the list is its
    ``analysis_index`` -- so callers index it by list position. Shared by the
    Dense and Ragged completion drivers, whose ``_read_source_*`` phases
    differ only in the progress line each prints around this derivation.
    """
    if impute_analysis_ids is None:
        return None
    return np.array([a.analysis_id in impute_analysis_ids for a in analyses], dtype=bool)
