"""Shared pieces of Reference-Completed manifest construction, used by the
Dense and Ragged builders.

``build_completion_provenance`` records the parameters every Reference
Completion run reports, regardless of layout; each layout passes its own
completion counters as ``extra``. ``completed_release_manifest`` builds the
completed ``StoreManifest`` itself -- the fields a completion preserves or
re-stamps from its source are identical across the two layouts, as is the
provenance merge recording which release was completed and with what
parameters.

Hybrid's ``provenance["completion"]`` key is structurally different -- it
records *which component* was completed, not imputation parameters -- so it
is not built from these helpers.
"""
from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any

from opengwasdb.completion.block import COMPLETION_METHOD
from opengwasdb.completion.ld_panel import PanelIdentity
from opengwasdb.ld.format.cpra_panel import LINEAGE_FIELDS
from opengwasdb.store.arrays import R2_PRED, completed_mask_plane
from opengwasdb.store.open import completed_manifest_version
from opengwasdb.store_reader.encoding.plan import StoreEncoding
from opengwasdb.store_reader.enums import CompletionState
from opengwasdb.store_reader.manifest import StoreManifest

#: The `provenance.completion` fields that say which LD panel a completion read
#: (spec §12.1).
PANEL_FIELDS = (
    "ld_panel_id", "ld_panel_id_source", "ld_panel_path", "ld_panel_digest",
    "ld_panel_ancestry_dir",
)

#: The panel fields #327 added: `ld_panel_id` alone was recorded before, as a constant.
PANEL_FIELDS_SINCE_327 = PANEL_FIELDS[1:]

#: `provenance.completion.r2_pred_basis`: the eigensystem a 0.4.0 completion scored its fills'
#: r2_pred on. `fit_components`: the components each block's Z fit kept (#579). A 0.4.0
#: release that records no key was scored on the block's 95% eigensystem, which overstates
#: the fit's accuracy; a 0.3 completion scores nothing and records none.
R2_PRED_BASIS_KEY = "r2_pred_basis"
R2_PRED_BASIS = "fit_components"


def panel_provenance(panel: PanelIdentity) -> dict[str, Any]:
    """The five panel fields, and for a CPRA-native panel its genome and lineage (ADR 0114)."""
    return {
        "ld_panel_id": panel.panel_id,
        "ld_panel_id_source": "caller" if panel.given_id else "digest",
        "ld_panel_path": panel.path,
        "ld_panel_digest": panel.digest,
        "ld_panel_ancestry_dir": panel.ancestry_dir,
        **panel.lineage,
    }


def panel_fields(completion: Mapping[str, Any]) -> dict[str, Any]:
    """The panel fields of a completion record, as `build_completion_provenance`
    wrote them, with a CPRA-native panel's genome and lineage where it records them (ADR 0114);
    a Hybrid copies them up from its Dense Component."""
    lineage = {key: completion[key] for key in LINEAGE_FIELDS if key in completion}
    return {**{key: completion[key] for key in PANEL_FIELDS}, **lineage}


def build_completion_provenance(
    *,
    ld_panel: PanelIdentity,
    ancestry: str,
    min_cor: float,
    thresh: float,
    n_variants_total: int,
    n_variants_new: int,
    **extra: Any,
) -> dict[str, Any]:
    return {
        "method": COMPLETION_METHOD,
        **panel_provenance(ld_panel),
        "ancestry": ancestry,
        "min_cor": min_cor,
        "pca_thresh": thresh,
        "n_variants_total": n_variants_total,
        "n_variants_new": n_variants_new,
        **extra,
    }


def completed_release_manifest(
    source_manifest: StoreManifest,
    *,
    encoding: StoreEncoding,
    release_id: str | None,
    source_format_version: str,
    completion_provenance: dict[str, Any],
    by_variant: dict[str, Any] | None = None,
) -> StoreManifest:
    """The Reference-Completed release's manifest, shared by the Dense and
    Ragged builders. A completion writes into its source's arrays, so the
    completed release keeps its source's ``store_id``, ``primary_layout``,
    ``association_coverage``, ``reference_assembly``, ``encoding`` and ``regions``
    entry (the table it carries unchanged, spec §17), and preserves -- not
    re-stamps -- its ``format_version``, which must be the stamp its features
    give (ADR 0038 §4, spec §21.3); the one encoding addition, ``eaf_reference``,
    is recorded in the encoding itself rather than here (ADR 0037 §4).
    ``release_id`` defaults to the source's with ``-completed`` appended when none
    is supplied, exactly as each builder used to compute it. ``completion_provenance`` is the
    caller's own ``build_completion_provenance`` result: the completion
    counters a layout reports differ, so each layout builds its own.

    A 0.4.0 source's completion keeps its `cpra_normal_form`, and in its provenance its
    `reference_sequence` and `admission` (spec §2).

    ``by_variant`` is the completed release's variant-index provenance, or
    `None` when no index was built. The source's block is **not** carried
    forward: a rebuilt component has different row counts, so a copied block
    would describe an index the completed release does not hold.
    """
    scored = completed_mask_plane(source_format_version) == R2_PRED
    completion_provenance = {
        **completion_provenance, **({R2_PRED_BASIS_KEY: R2_PRED_BASIS} if scored else {}),
    }
    provenance = _completed_provenance(source_manifest, completion_provenance, by_variant)
    return StoreManifest(
        encoding=encoding,
        store_id=source_manifest.store_id,
        release_id=release_id or f"{source_manifest.release_id}-completed",
        # The source's features and the count every completion records: a 0.2.2
        # source completes to 0.2.3 (issue #338, ADR 0068).
        format_version=completed_manifest_version(source_format_version, source_manifest),
        primary_layout=source_manifest.primary_layout,
        association_coverage=source_manifest.association_coverage,
        completion_state=CompletionState.REFERENCE_COMPLETED,
        reference_assembly=source_manifest.reference_assembly,
        created_at=datetime.now(UTC).isoformat(),
        provenance=provenance,
        regions=source_manifest.regions,
        cpra_normal_form_entry=source_manifest.cpra_normal_form_entry,
    )


def _completed_provenance(
    source_manifest: StoreManifest,
    completion_provenance: dict[str, Any],
    by_variant: dict[str, Any] | None,
) -> dict[str, Any]:
    """The source's provenance, the release it was completed from, the completion's record
    merged over any the source carries, and the completed variant index's, not the source's."""
    provenance = {
        **source_manifest.provenance,
        "source_release_id": source_manifest.release_id,
        "completion": {**source_manifest.provenance.get("completion", {}), **completion_provenance},
    }
    ragged = {
        key: value
        for key, value in source_manifest.provenance.get("ragged", {}).items()
        if key != "by_variant"
    }
    if by_variant is not None:
        ragged["by_variant"] = by_variant
    if ragged:
        provenance["ragged"] = ragged
    elif "ragged" in provenance:
        del provenance["ragged"]
    return provenance
