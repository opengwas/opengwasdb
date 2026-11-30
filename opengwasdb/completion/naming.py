"""The dbSNP resource a Reference Completion uses to name its Variant Axis (#524)."""

from __future__ import annotations

from pathlib import Path

from opengwasdb.completion.genome import CompletionGenome
from opengwasdb.store_reader.manifest import StoreManifest
from opengwasdb.variants.dbsnp import DbsnpError
from opengwasdb.variants.dbsnp_build import BuildDbsnp


def completion_dbsnp(
    source: StoreManifest, genome: CompletionGenome | None, path: str | Path | None,
    *, layout: str,
) -> BuildDbsnp | None:
    """Bind the completed axis to the source release's dbSNP table (spec §4.0)."""
    if genome is None:
        if path is not None:
            raise DbsnpError(
                f"--dbsnp applies to format 0.4.0, but the source is {source.format_version}"
            )
        return None
    if path is None:
        raise DbsnpError(f"completing a format 0.4.0 {layout} requires --dbsnp PATH (spec §4.0)")
    return BuildDbsnp.open(path, sequence_digest=genome.digest, source_provenance=source.provenance)
