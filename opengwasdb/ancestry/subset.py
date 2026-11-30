"""Subset the Analysis Catalogue to one ancestry and build its Hybrid store.

A build manifest is a pure **row filter** over the Catalogue (ADR 0027): because
the Catalogue is a superset of the build manifest's ``trait_id``/``file_path``/
``trait_name``/``n`` columns, filtering to ``assigned_ancestry == EUR`` yields
those columns already in the shape ``build-hybrid`` reads. Two columns the
Catalogue does not carry are ``stored_effect_scale`` (issue #17) and
``original_sd_method``/``original_sd`` (issue #18): ancestry assignment runs on
allele frequencies alone and may run before a study's effect scale or
phenotype SD is even resolved, so they stay genuinely separate build inputs --
supplied by the caller here and stamped onto the filtered rows before writing
the manifest, not something ancestry assignment should ever need to know
about.

The Catalogue's own ``assigned_ancestry`` column rides through the filtered
manifest verbatim (a kept row already carries it), so the build itself writes
per-Analysis Assigned Ancestry straight into the store's ``analyses.tsv`` --
there is no separate post-build sidecar write anymore (issue #22). Only the
release-level Catalogue provenance (which Catalogue version, which subset
filter, which reference version) has nowhere else to live, so
``record_catalogue_provenance`` folds it into the store's ``manifest.json``.
"""

from __future__ import annotations

import csv
import logging
from dataclasses import dataclass
from pathlib import Path

from opengwasdb.ancestry.catalogue import UNASSIGNED
from opengwasdb.model.enums import AncestryAssignmentMethod
from opengwasdb.readers.column_map import ColumnMap
from opengwasdb.store.open import open_store
from opengwasdb.store_reader.enums import AssociationCoverage

log = logging.getLogger(__name__)

DEFAULT_ANCESTRY = "EUR"


@dataclass(frozen=True)
class SubsetResult:
    manifest_path: Path
    ancestry: str
    subset_filter: str
    n_total: int
    n_kept: int
    catalogue_version: str
    ancestry_reference_version: str
    analyses: list[tuple[str, str]]  # (trait_id, assigned_ancestry)


def subset_catalogue(
    catalogue_path: str | Path,
    manifest_path: str | Path,
    *,
    stored_effect_scale: str,
    original_sd_method: str,
    ancestry: str = DEFAULT_ANCESTRY,
    original_sd: str | float | None = None,
) -> SubsetResult:
    """Row-filter the Catalogue to ``assigned_ancestry == ancestry``.

    Writes the filtered rows verbatim (all Catalogue columns), plus
    ``stored_effect_scale`` and ``original_sd_method``/``original_sd`` stamped
    onto every row -- the columns `opengwasdb.layouts.build_manifest.read_manifest`
    now requires that the Catalogue itself never carries (issues #17, #18).
    ``original_sd`` applies uniformly to every kept Analysis, like
    ``stored_effect_scale``; leave it ``None`` for ``original_sd_method``
    values that carry no SD magnitude (``declared_standardised``,
    ``binary_trait``). Returns the subset provenance.
    """
    catalogue_path = Path(catalogue_path)
    manifest_path = Path(manifest_path)
    with open(catalogue_path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        fieldnames = list(reader.fieldnames or [])
        if "assigned_ancestry" not in fieldnames:
            raise ValueError(f"catalogue lacks assigned_ancestry column: {catalogue_path}")
        rows = list(reader)

    kept = [r for r in rows if r.get("assigned_ancestry") == ancestry]
    for row in kept:
        # Catalogue assignments are produced by the AF-mixture pipeline. Stamp
        # the method when deriving a build manifest so legacy Catalogues written
        # before issue #86 retain that known provenance too.
        row["ancestry_assignment_method"] = (
            row.get("ancestry_assignment_method")
            or (
                AncestryAssignmentMethod.UNASSIGNED.value
                if row.get("assigned_ancestry") == UNASSIGNED
                else AncestryAssignmentMethod.AF_ASSIGNED.value
            )
        )
        row["stored_effect_scale"] = stored_effect_scale
        row["original_sd_method"] = original_sd_method
        row["original_sd"] = "" if original_sd is None else str(original_sd)
    added_fieldnames = [
        "ancestry_assignment_method", "stored_effect_scale", "original_sd_method", "original_sd"
    ]
    out_fieldnames = [*fieldnames, *(name for name in added_fieldnames if name not in fieldnames)]
    with open(manifest_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=out_fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(kept)

    catalogue_version = _single_value(kept or rows, "catalogue_version")
    reference_version = _single_value(kept or rows, "ancestry_reference_version")
    subset_filter = f"assigned_ancestry == {ancestry}"
    log.info(
        "Catalogue subset %s: %d/%d analyses → %s",
        subset_filter, len(kept), len(rows), manifest_path,
    )
    return SubsetResult(
        manifest_path=manifest_path,
        ancestry=ancestry,
        subset_filter=subset_filter,
        n_total=len(rows),
        n_kept=len(kept),
        catalogue_version=catalogue_version,
        ancestry_reference_version=reference_version,
        analyses=[(r["trait_id"], r["assigned_ancestry"]) for r in kept],
    )


def record_catalogue_provenance(store_path: str | Path, subset: SubsetResult) -> None:
    """Fold release-level Catalogue provenance into the store's ``manifest.json``
    (issue #22) -- per-Analysis Assigned Ancestry itself already rode through
    into ``analyses.tsv`` as part of the build (``subset_catalogue``'s kept
    rows carry ``assigned_ancestry`` verbatim), so only the Catalogue-level
    facts (which version, which filter) have nowhere else to live.
    """
    open_store(store_path).amend_provenance({
        "ancestry": {
            "catalogue_version": subset.catalogue_version,
            "subset_filter": subset.subset_filter,
            "ancestry_reference_version": subset.ancestry_reference_version,
            "n_analyses": subset.n_kept,
        }
    })


def _require_catalogue_reference_pair(
    byte_genome: str | Path | None, dbsnp: str | Path | None,
) -> None:
    """Refuse an unpaired input before the Catalogue filter writes a manifest."""
    if (byte_genome is None) != (dbsnp is None):
        from opengwasdb.variants.dbsnp import DbsnpError

        raise DbsnpError("--dbsnp and --byte-genome must be supplied together")


def build_hybrid_from_catalogue(
    catalogue_path: str | Path,
    output_path: str | Path,
    *,
    reference_panel: str | Path,
    store_id: str,
    release_id: str,
    stored_effect_scale: str,
    original_sd_method: str,
    ancestry: str = DEFAULT_ANCESTRY,
    original_sd: str | float | None = None,
    overwrite: bool = False,
    n_workers: int = 1,
    chunk_shape: tuple[int, int] | None = None,
    manifest_path: str | Path | None = None,
    eaf_reference: str | Path | None = None,
    eaf_reference_ancestry: str | None = None,
    allow_unverified_eaf: bool = False,
    column_map: ColumnMap | str | Path | None = None,
    association_coverage: AssociationCoverage | str = AssociationCoverage.GWAS,
    admission_record: str | Path | None = None,
    byte_genome: str | Path | None = None,
    dbsnp: str | Path | None = None,
) -> SubsetResult:
    """Build a Hybrid release from Catalogue rows with the requested Assigned Ancestry.

    A single effect scale and SD method apply to every kept Analysis (#17, #18).
    Assigned Ancestry travels through the filtered manifest into analyses.tsv.
    The build uses the supplied Column Map and EAF check options (#281, #115).
    Format 0.4.0 requires the Byte Genome and its derived dbSNP table (ADR 0110).
    """
    # Keep the ancestry package importable without the Hybrid build stack.
    from opengwasdb.layouts.dense.constants import DEFAULT_CHUNK_SHAPE
    from opengwasdb.layouts.hybrid.build import build_hybrid_from_vcf_manifest

    _require_catalogue_reference_pair(byte_genome, dbsnp)
    output_path = Path(output_path)
    # The filtered manifest sits beside the store unless the caller names one.
    manifest_path = Path(manifest_path or output_path.with_suffix(".manifest.tsv"))

    subset = subset_catalogue(
        catalogue_path,
        manifest_path,
        ancestry=ancestry,
        stored_effect_scale=stored_effect_scale,
        original_sd_method=original_sd_method,
        original_sd=original_sd,
    )
    build_hybrid_from_vcf_manifest(
        subset.manifest_path,
        output_path,
        reference_panel=reference_panel,
        store_id=store_id, release_id=release_id,
        overwrite=overwrite, n_workers=n_workers,
        chunk_shape=chunk_shape or DEFAULT_CHUNK_SHAPE,
        eaf_reference=eaf_reference,
        eaf_reference_ancestry=eaf_reference_ancestry,
        allow_unverified_eaf=allow_unverified_eaf,
        column_map=column_map,
        association_coverage=association_coverage,
        admission_record=admission_record,  # beside the Store unless named (#357)
        byte_genome=byte_genome, dbsnp=dbsnp,
    )
    record_catalogue_provenance(output_path, subset)
    return subset


def _single_value(rows: list[dict[str, str]], column: str) -> str:
    """The common value of ``column`` across rows (empty when absent/mixed)."""
    values = {r.get(column, "") for r in rows}
    return next(iter(values)) if len(values) == 1 else ""
