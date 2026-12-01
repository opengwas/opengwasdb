"""One construction of an Observed-Only Store Release's manifest, per layout.

Each layout's ``manifest.json`` is the same contract whichever builder writes
it: same layout, same completion state, and -- for the Dense and Ragged cases
here -- the same cast of fields. The Hybrid release's own manifest differs
enough to stay with the builder that writes it.

Three copies of one literal is three places for a field to be added to two of
them, which has already happened in this repository (the `eaf_orientation`
provenance block, issue #115). Each layout's coverage is a parameter, not a
constant: it is a build input since issue #298 (ADR 0064).
"""
from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from opengwasdb.store_reader.encoding.plan import StoreEncoding
from opengwasdb.store_reader.enums import AssociationCoverage, CompletionState, PrimaryStorageLayout
from opengwasdb.store_reader.format import format_version_for
from opengwasdb.store_reader.manifest import RegionsEntry, StoreManifest

if TYPE_CHECKING:
    from opengwasdb.build.cpra_build import CpraDeclarations


def observed_only_release_manifest(
    layout: PrimaryStorageLayout,
    *,
    store_id: str,
    release_id: str,
    encoding: StoreEncoding,
    association_coverage: AssociationCoverage,
    reference_assembly: str,
    provenance: dict[str, Any],
    regions: RegionsEntry | None = None,
    cpra: CpraDeclarations | None = None,
) -> StoreManifest:
    """The manifest of an Observed-Only Store Release in ``layout`` (spec §2), declaring
    ``regions``, the region table it carries, where it carries one (spec §17), and
    stamped the lowest ``format_version`` its features use (spec §21.3).

    ``cpra``, given, is a 0.4.0 build's three declarations (#517): the release's keys are
    CPRAs and its statistics signed for ALT, so it is stamped 0.4.0 and declares
    `cpra_normal_form`, `provenance.reference_sequence` and `provenance.admission`.
    Without it the release is 0.3's and declares none of them: one stamp, one form."""
    return StoreManifest(
        encoding=encoding,
        store_id=store_id,
        release_id=release_id,
        # Every build spells an indel's ALID reference first (ADR 0079).
        format_version=format_version_for(
            carries_regions=regions is not None, reference_first_indels=True,
            cpra_keys=cpra is not None, signed_for_alt=cpra is not None,
        ),
        primary_layout=layout,
        association_coverage=association_coverage,
        completion_state=CompletionState.OBSERVED_ONLY,
        reference_assembly=reference_assembly,
        created_at=datetime.now(UTC).isoformat(),
        provenance=provenance if cpra is None else {**provenance, **cpra.provenance()},
        regions=regions,
        **({} if cpra is None else {"cpra_normal_form_entry": cpra.normal_form}),
    )


__all__ = ["observed_only_release_manifest"]
