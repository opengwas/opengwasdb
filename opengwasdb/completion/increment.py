"""An Increment's completion held to its SOURCE's (ADR 0112 §3, ADR 0125 §5): the genome and
dbSNP files its build was pinned to, and the LD panel, ancestry and fit SOURCE was completed
with. A Hybrid's Dense Component and a Dense release are held alike."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from opengwasdb.completion.genome import CompletionGenome
from opengwasdb.completion.ld_panel import BoundPanel, PanelSource, bound_cpra_panel
from opengwasdb.completion.naming import dbsnp_checkpoint_inputs
from opengwasdb.completion.options import CompletionOptions
from opengwasdb.layouts.increment import INCREMENT_OF, IncrementSource, PinError
from opengwasdb.model.digests import compute_file_sha256
from opengwasdb.store_reader.manifest import StoreManifest
from opengwasdb.variants.dbsnp_build import BuildDbsnp

__all__ = ["check_increment_inputs"]


def check_increment_inputs(
    manifest: StoreManifest, panel: PanelSource, options: CompletionOptions,
    genome: CompletionGenome, naming: BuildDbsnp | None, target: IncrementSource,
    completion: Mapping[str, Any],
) -> BoundPanel:
    """The Increment's completion reads SOURCE's references, panel and settings;
    ``completion`` is what SOURCE's own recorded of its grid."""
    if manifest.provenance[INCREMENT_OF] != target.as_record():
        raise PinError("the Increment's provenance.increment_of differs from the completed SOURCE")
    if manifest.cpra_normal_form_entry != target.pins.values["cpra_normal_form"]:
        raise PinError("the Increment's CPRA normal form differs from SOURCE")
    if compute_file_sha256(genome.path) != target.pins.values["byte_genome_sha256"]:
        raise PinError("the Byte Genome SHA-256 differs from the Increment's SOURCE")
    if dbsnp_checkpoint_inputs(naming).get("dbsnp_inputs") != target.pins.values["dbsnp_inputs"]:
        raise PinError("the consumed dbSNP files differ from the Increment's source record")
    return _check_increment_panel(panel, options, genome, target, completion)


def _check_increment_panel(
    panel: PanelSource, options: CompletionOptions, genome: CompletionGenome,
    target: IncrementSource, completion: Mapping[str, Any],
) -> BoundPanel:
    """The Increment completes against SOURCE's LD panel, ancestry, min-cor and thresh. The
    panel's inputs are bound and it is opened through the one gate on the Increment's genome
    (`bound_cpra_panel`), so a CPRA-native panel made on another is refused, naming both, before
    any of its files is hashed. The panel it gated is the one its Dense Component reads, under
    the same bound inputs: one check, and no path read again that may name another panel."""
    if panel.ancestry != target.pins.values["ld_ancestry"]:
        raise PinError("the Completion LD panel or ancestry differs from the Increment's SOURCE")
    gated = bound_cpra_panel(panel.path, panel.ancestry, genome.handle)
    if gated.opened.digest != target.pins.values["ld_panel_digest"]:
        raise PinError("the Completion LD panel or ancestry differs from the Increment's SOURCE")
    if options.min_cor != completion.get("min_cor") or (
        options.thresh != completion.get("pca_thresh")
    ):
        raise PinError("the Completion min-cor or thresh differs from the Increment's SOURCE")
    if options.max_components != completion.get("max_components"):
        raise PinError("the Completion max-components differs from the Increment's SOURCE")
    return gated
