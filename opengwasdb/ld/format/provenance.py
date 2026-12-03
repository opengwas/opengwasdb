"""The provenance an LD Store carries, and the names of its validation rules (ld-store §7, §12).

The types mirror the JSON object in the root group's `ld_store` attribute key for key, so
mypy holds the builder (ogld#5), the writer (ogld#4) and validation to one shape.
`REQUIRED_KEYS` and `VALIDATION_RULES` are the spec's two tables as data; a test holds
each to its table, so neither can drift from the spec silently.

The provenance types a reader reads are ogquery's (`ogquery.ld.format.provenance`;
opengwas/ogquery#2), re-exported here by name. This module keeps what only a producer and
validation need: `Sourced`, `REQUIRED_KEYS` and `VALIDATION_RULES`, and `Conversion`, a Y or MT
fileset's conversion record (ADR 0109; #519), which `Ploidy.conversions` holds by pgen name.
`Ploidy` (`variant_filters.ploidy`) is ogquery's, re-exported: its `conversions` is NotRequired
there, a mapping of records whose keys `Conversion` names. `Conversion` lives here, not in
`opengwasdb.ld.build.record`, because validation (`opengwasdb.ld.store`, a lower layer) reads it
too.
"""

# No `from __future__ import annotations`: `Sourced`'s NotRequired keys must be seen at runtime,
# where the writer reads `Sourced.__optional_keys__`.
import hashlib
import json
from collections.abc import Mapping
from typing import Any, Final, NotRequired, TypedDict

from ogquery.ld.format.provenance import (
    FORMAT_VERSION as FORMAT_VERSION,
)
from ogquery.ld.format.provenance import (
    PARTNER_ROWS_SINCE as PARTNER_ROWS_SINCE,
)
from ogquery.ld.format.provenance import (
    READABLE_FORMATS as READABLE_FORMATS,
)

# The read side of this module is ogquery's (opengwas/ogquery#2): re-exported by name.
from ogquery.ld.format.provenance import (
    Adjustment as Adjustment,
)
from ogquery.ld.format.provenance import (
    Build as Build,
)
from ogquery.ld.format.provenance import (
    Counts as Counts,
)
from ogquery.ld.format.provenance import (
    CpraNormalFormEntry as CpraNormalFormEntry,
)
from ogquery.ld.format.provenance import (
    Encoding as Encoding,
)
from ogquery.ld.format.provenance import (
    Panel as Panel,
)
from ogquery.ld.format.provenance import (
    PcCheck as PcCheck,
)
from ogquery.ld.format.provenance import (
    PcDiagnostic as PcDiagnostic,
)
from ogquery.ld.format.provenance import (
    PcDiagnosticPairs as PcDiagnosticPairs,
)
from ogquery.ld.format.provenance import (
    PcFile as PcFile,
)
from ogquery.ld.format.provenance import (
    PcNull as PcNull,
)
from ogquery.ld.format.provenance import (
    PcScan as PcScan,
)
from ogquery.ld.format.provenance import (
    Ploidy as Ploidy,
)
from ogquery.ld.format.provenance import (
    Provenance as Provenance,
)
from ogquery.ld.format.provenance import (
    Source as Source,
)
from ogquery.ld.format.provenance import (
    SourceKind as SourceKind,
)
from ogquery.ld.format.provenance import (
    VariantFilters as VariantFilters,
)
from ogquery.ld.format.provenance import (
    claims_partner_rows as claims_partner_rows,
)
from ogquery.ld.format.provenance import (
    release_of as release_of,
)

from opengwasdb.model.record_values import is_count, is_sha256


class Conversion(TypedDict):
    """What a Y or MT fileset's conversion did (`opengwasdb.ld.build.haploid`; ld-store §7):
    counts and hashes only, never a sample identifier. In the rule's order, `records` read,
    those `not_passing` FILTER, those `below_mac_across_all_samples`, the `universe` left, the
    sites cut (`site_cut`, Y), the males cut (`male_cut`, Y), the samples with no chrM call left
    out of the keep (`uncovered`, MT; None for Y), the `incomplete` variants (`--geno 0`) and
    those `below_mac` over the samples kept; then the fileset's `variants` and `samples`, its
    effective keep's `keep_sha256` and its `samples_sha256` (as `panel.samples_sha256`)."""

    chromosome: str
    rule: str
    mac_min: int
    site_missing_max: str | None
    male_missing_max: str | None
    records: int
    not_passing: int
    below_mac_across_all_samples: int
    universe: int
    site_cut: int
    male_cut: int
    uncovered: int | None
    incomplete: int
    below_mac: int
    variants: int
    samples: int
    keep_sha256: str
    samples_sha256: str


class XDrops(TypedDict):
    """What an X fileset's conversion dropped (`ld.build.conversion.convert_x`; ld-store §7),
    held in `Ploidy.conversions` beside the Y and MT `Conversion`s: the non-PAR X variants at
    which a kept male is heterozygous are dropped, each recorded (ADR 0109, owner ruling of 1
    December 2026). Counts and hashes only, never a sample identifier: the `dropped` count, the
    SHA-256 of the dropped variants' IDs (`sites_sha256`, one per line in the record's order,
    with a final newline) and the SHA-256 of the kept samples they were found among
    (`samples_sha256`, as `panel.samples_sha256`)."""

    chromosome: str
    rule: str
    dropped: int
    sites_sha256: str
    samples_sha256: str


#: The bases on which an imported matrix's producer computes a variant's frequency, as an
#: `ld_matrix` Store's `source.description` names its own in `frequency.basis` (ld-store §7;
#: #539; owner, 2 December 2026). `dosage_mean_over_2n` is mean dosage / 2 over the n samples,
#: a male's non-PAR X coded 0/2, so it counts twice: Pan-UKB's.
FREQUENCY_BASES: Final = ("dosage_mean_over_2n",)
#: The format version from which an `ld_matrix` Store must record its frequency basis.
FREQUENCY_BASIS_SINCE: Final = "0.3.0"


def xdrops_typed(value: object) -> bool:
    """`value` is an `XDrops` with exactly its keys and their types: chromosome `"X"`, a rule, a
    non-negative `dropped` count, and the two SHA-256 digests."""
    return (
        isinstance(value, dict)
        and set(value) == XDrops.__required_keys__
        and value["chromosome"] == "X"
        and isinstance(value["rule"], str)
        and is_count(value["dropped"])
        and is_sha256(value["sites_sha256"])
        and is_sha256(value["samples_sha256"])
    )


def conversion_typed(value: object) -> bool:
    """`value` is one fileset's conversion record with exactly its keys: an X fileset's `XDrops`
    (`xdrops_typed`), any other's `Conversion`. The one shape check: an LD Store's
    `provenance.ploidy` rule and a Genotype Store's `genotypes.masks` both call it (#538)."""
    if isinstance(value, dict) and value.get("chromosome") == "X":
        return xdrops_typed(value)
    return isinstance(value, dict) and set(value) == Conversion.__required_keys__


class PcCheckFrom(TypedDict):
    """`adjustment.pc_check_from`: the Store whose passed PC Check a build of Y or MT alone
    records in place of running one (ADR 0109, D5; owner ruling of 29 November 2026). Written only
    by such a build: absent, the Store ran its own check or none. The Store is named by its
    `kind` (`ld_store` or `genotype_store`), `panel_id`, `ancestry`, `samples_sha256` and
    `format_version`, and identified by `provenance_sha256`, its record's canonical SHA-256
    (`provenance_sha256`)."""

    kind: str
    panel_id: str
    ancestry: str
    samples_sha256: str
    format_version: str
    provenance_sha256: str


class Sourced(TypedDict):
    """The provenance only a store's producer knows (ld-store §7; owner, 10 November 2026): what r
    was computed from and how, by what software, and at what cost.

    A producer hands this to `StoreWriter.finish`, which adds what the store derives from itself:
    `format_version`, `encoding`, `n_variants`, `near_bp`, `far_bp`, `t_far`, `t_far_q`,
    `far_code_floor`, `t_partner`, `partner_code_floor` and `counts`. Together they are
    `Provenance`, key for key. `software` is the producer's list of versions, to which the store
    adds `zstd`, the library that compressed its Partner Rows' frames.
    """

    source: Source
    panel: Panel
    reference_assembly: str
    variant_filters: VariantFilters
    variants_dropped: dict[str, int]
    adjustment: Adjustment
    pc_diagnostic: PcDiagnostic | None
    software: dict[str, str]
    build: Build
    #: A CPRA store's form, exactly a 0.4.0 Store Release's entry, given by a producer that
    #: formed its keys against a Byte Genome (`ogquery.ld.format.identity.cpra_entry`); absent
    #: for a sorted table (ld-store §7, format 0.3.0; ADR 0111).
    cpra_normal_form: NotRequired[CpraNormalFormEntry]


#: Every key ld-store §7 requires, dotted where it is nested. `provenance.complete` checks them.
REQUIRED_KEYS: Final = (
    "format_version",
    "encoding.r_dtype",
    "encoding.r_scale",
    "encoding.r_reserved_code",
    "encoding.rounding",
    "source.kind",
    "source.description",
    "source.sha256",
    "panel.id",
    "panel.ancestry",
    "panel.n",
    "panel.samples_sha256",
    "reference_assembly",
    "variant_filters",
    "variants_dropped",
    "n_variants",
    "near_bp",
    "far_bp",
    "adjustment.covariates",
    "adjustment.k",
    "adjustment.k_target",
    "adjustment.k_min",
    "adjustment.pc_file",
    "adjustment.pc_check",
    "t_far",
    "t_far_q",
    "far_code_floor",
    "t_partner",
    "partner_code_floor",
    "pc_diagnostic",
    "counts.near_pairs",
    "counts.far_candidates",
    "counts.far_pairs",
    "counts.partner_entries",
    "counts.alids_left_out",
    "counts.cpras_left_out",
    "software",
    "software.zstd",
    "build.created_at",
    "build.wall_seconds",
    "build.peak_memory_bytes",
    "build.threads",
    "cpra_normal_form",
)


#: The validation rules, by name, in the order ld-store §12 lists them. Each runs on write
#: and on demand; ogld#4 implements them, each with a store that breaks it.
VALIDATION_RULES: Final = (
    "envelope.arrays",
    "envelope.fill",
    "provenance.complete",
    "provenance.encoding",
    "provenance.distances",
    "provenance.threshold",
    "provenance.ploidy",
    "variants.chromosomes",
    "variants.order",
    "variants.identity",
    "variants.frequency",
    "provenance.cpra_normal_form",
    "alid_index.rows",
    "alid_index.order",
    "alid_index.keys",
    "alid_index.count",
    "near.rows",
    "near.codes",
    "far.rows",
    "far.codes",
    "far.distance",
    "far.threshold",
    "partners.files",
    "partners.frames",
    "partners.rows",
    "partners.codes",
    "partners.distance",
    "partners.threshold",
    "partners.symmetric",
    "partners.near",
    "partners.far",
    "provenance.partner_threshold",
)


def provenance_sha256(record: Mapping[str, Any]) -> str:
    """The SHA-256 of a Store's root provenance record as canonical JSON (ADR 0106 §4): how a
    Store that names another, a clumping's `ld_stores` entry or a borrowed PC Check's
    `adjustment.pc_check_from` (ADR 0109, D5), says which one it names."""
    text = json.dumps(
        record, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class _Missing:
    """The one value `lookup` gives for a key a record does not hold: never None, which a record
    may hold, and shown as "missing" in a refusal."""

    def __repr__(self) -> str:
        return "missing"


MISSING: Final = _Missing()


def lookup(record: object, key: str) -> Any:
    """The value at dotted `key` of a provenance record (`"adjustment.pc_file.sha256"`), or
    `MISSING`: the one walker validation, the borrowed PC Check and the join read records by."""
    node: Any = record
    for part in key.split("."):
        if not isinstance(node, Mapping) or part not in node:
            return MISSING
        node = node[part]
    return node
