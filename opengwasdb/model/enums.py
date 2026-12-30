"""Controlled vocabularies for the store contract."""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from types import MappingProxyType

from opengwasdb.store_reader.enums import (
    AssociationCoverage,
    PrimaryStorageLayout,
)

#: The Association Coverages a Store Release of each Primary Storage Layout can
#: carry (issue #298).
#:
#: A Dense or Hybrid release holds one cell per (reference-panel variant,
#: Analysis). An association a narrower coverage excludes is therefore not
#: absent from the matrix -- it is a cell, and a cell left missing is what
#: Reference Completion fills in, and what a query reports as an imputed or
#: unobserved association. Only `gwas` makes every missing cell mean "the
#: source did not report this", which is why a Dense or Hybrid build refuses
#: the other three. A Ragged sequence is a list of the associations kept, so
#: absence states itself there and all four are representable.
COVERAGES_BY_LAYOUT: Mapping[PrimaryStorageLayout, frozenset[AssociationCoverage]] = (
    MappingProxyType(
        {
            PrimaryStorageLayout.DENSE: frozenset({AssociationCoverage.GWAS}),
            PrimaryStorageLayout.HYBRID: frozenset({AssociationCoverage.GWAS}),
            PrimaryStorageLayout.RAGGED: frozenset(AssociationCoverage),
        }
    )
)


def coverage_for_layout(
    coverage: AssociationCoverage | str, layout: PrimaryStorageLayout
) -> AssociationCoverage:
    """The Association Coverage ``layout`` will write, or a refusal naming why.

    One function rather than a check in each builder and a second in validation:
    the set of values a layout can carry is `COVERAGES_BY_LAYOUT`, and every
    caller that has to honour it -- every builder, and `validate` -- reads it
    from there (issue #298).
    """
    value = AssociationCoverage(coverage)
    accepted = COVERAGES_BY_LAYOUT[layout]
    if value not in accepted:
        raise ValueError(
            f"a {layout.value} Store Release cannot carry "
            f"association_coverage={value.value}: it accepts "
            f"{', '.join(sorted(c.value for c in accepted))}. A {layout.value} "
            "release has a cell for every (variant, Analysis), so an "
            "association outside the coverage would be indistinguishable from "
            "one the source did not report (issue #298)"
        )
    return value


class StoredEffectScale(StrEnum):
    SD = "sd"
    LOG_OR = "log_or"
    LOG_HAZARD = "log_hazard"
    #: The source's own unit, which `effect_unit` spells (ADR 0128): only for a trait whose
    #: SD is not known, so that its effects could not be put in SD Units.
    SOURCE_UNITS = "source_units"


class EffectType(StrEnum):
    """What an Analysis's beta describes (ADR 0128); blank is not known, never additive."""

    ADDITIVE = "additive"
    INTERACTION = "interaction"
    MAIN_EFFECT_IN_INTERACTION_MODEL = "main_effect_in_interaction_model"


class EffectDerivation(StrEnum):
    """How an Analysis's effects were produced (ADR 0128); blank is not known, never direct."""

    DIRECT = "direct"
    MTAG = "mtag"
    GENOMIC_SEM = "genomic_sem"


class SampleSizeKind(StrEnum):
    TOTAL = "total"
    CASE_CONTROL = "case_control"
    EFFECTIVE = "effective"
    VARIANT_LEVEL = "variant_level"


class SampleSizeScope(StrEnum):
    ANALYSIS_LEVEL = "analysis_level"
    VARIANT_LEVEL = "variant_level"


# Analytical Metadata vocabularies (store-format spec §7a). Literal values match
# the registry's already-shipped analyses.tsv vocabulary (opengwasdb-stores
# docs/release-metadata-schema.md), adopted as canonical here rather than
# reworked registry-side, since opengwasdb had not yet implemented analyses.tsv
# I/O when the two vocabularies diverged.
class AncestryAssignmentMethod(StrEnum):
    AF_ASSIGNED = "af_assigned"
    SOURCE_FALLBACK = "source_fallback"
    SOURCE_TRUSTED_NO_AF = "source_trusted_no_af"
    UNASSIGNED = "unassigned"


# Priority order documented in ADR-0029.
class OriginalSdMethod(StrEnum):
    DECLARED_STANDARDISED = "declared_standardised"
    SOURCE_PROVIDED = "source_provided"
    ESTIMATED_FROM_SOURCE_MAF = "estimated_from_source_maf"
    ESTIMATED_FROM_REFERENCE_MAF = "estimated_from_reference_maf"
    ESTIMATED_FROM_BETA_DISTRIBUTION = "estimated_from_beta_distribution"
    BINARY_TRAIT = "binary_trait"
    UNAVAILABLE = "unavailable"


#: The `original_sd_method` tiers that carry a phenotype-SD magnitude, which an
#: Analysis's SEs are divided by (ADR 0029 methods 2-5). `declared_standardised`
#: implies sd=1 and records none; `binary_trait` is not SD-scale at all. A
#: Store records the magnitude for exactly these (ADR 0084).
SD_RESCALING_METHODS = frozenset(
    {
        OriginalSdMethod.SOURCE_PROVIDED,
        OriginalSdMethod.ESTIMATED_FROM_SOURCE_MAF,
        OriginalSdMethod.ESTIMATED_FROM_REFERENCE_MAF,
        OriginalSdMethod.ESTIMATED_FROM_BETA_DISTRIBUTION,
    }
)


class EafScope(StrEnum):
    ABSENT = "absent"
    VARIANT = "variant"
    ASSOCIATION = "association"


# Whose allele frequencies an Analysis's `eaf` cells are (opengwasdb#609, ADR 0123):
# the study's own, or the LD panel's, given by the registry to a study that reported
# none. Panel frequencies agree with any panel of their ancestry by construction, so
# they are evidence neither of the study's effect direction nor of its ancestry.
class EafSource(StrEnum):
    STUDY = "study"
    REFERENCE_PANEL = "reference_panel"


#: The column that carries it, in a build or resolve manifest and in `analyses.tsv`.
EAF_SOURCE = "eaf_source"


def parse_eaf_source(raw: str | None, analysis_id: str) -> EafSource:
    """A manifest's or a Store's `eaf_source` cell: blank, or a column that is not there
    (``None``), is the study's own frequencies; any other value but the two is refused,
    naming the Analysis."""
    if raw is None or not raw.strip():
        return EafSource.STUDY
    try:
        return EafSource(raw)
    except ValueError as exc:
        allowed = ", ".join(source.value for source in EafSource)
        raise ValueError(
            f"analysis {analysis_id!r} has invalid {EAF_SOURCE} {raw!r}; expected one of "
            f"{allowed}, or blank for the study's own frequencies"
        ) from exc


# EAF orientation verification (issue #115, ADR 0037 §6). A source that reports
# `effect_allele_frequency` against the *other* allele produces a store whose
# frequency column is systematically wrong with nothing in the row to show it,
# so the outcome of the build-time check is persisted per Analysis rather than
# left implicit in the build having succeeded.
class EafOrientationOutcome(StrEnum):
    PASSED = "passed"
    FAILED = "failed"
    UNVERIFIED = "unverified"


# The build's check of each stored z against its source's own p-value (ADR 0069,
# #510). Persisted per Analysis, as EAF orientation is, so a Store says whether
# its effects were checked: `skipped` names why not, and a blank cell is a Store
# built before builds ran the check, never a pass.
class EffectConsistencyOutcome(StrEnum):
    PASSED = "passed"
    SKIPPED = "skipped"
    #: Never written into a Store: the build refuses the Analysis. Named so that a
    #: record carrying it is read, and refused by validation, rather than unknown.
    REFUSED = "refused"


class EafOrientationMethod(StrEnum):
    """What the check correlated each Analysis's EAF against."""

    REFERENCE_PANEL = "reference_panel"
    CONSENSUS = "consensus"
    NONE = "none"


class InfoScope(StrEnum):
    ABSENT = "absent"
    VARIANT = "variant"
    ASSOCIATION = "association"


class AssociationStatus(StrEnum):
    MISSING = "missing"
    OBSERVED = "observed"
    IMPUTED = "imputed"

