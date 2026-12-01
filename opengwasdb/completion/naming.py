"""The dbSNP resource a Reference Completion uses to name its Variant Axis (#524)."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from opengwasdb.completion.genome import CompletionGenome
from opengwasdb.model.digests import compute_file_sha256
from opengwasdb.store_reader.manifest import StoreManifest
from opengwasdb.variants.dbsnp import DbsnpError
from opengwasdb.variants.dbsnp_build import BuildDbsnp, dbsnp_input_paths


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
    return BuildDbsnp.open(
        Path(path).resolve(), sequence_digest=genome.digest, source_provenance=source.provenance,
    )


def dbsnp_checkpoint_inputs(naming: BuildDbsnp | None) -> dict[str, Any]:
    """Pin the bytes the writer joins, in addition to the table's declared identity."""
    if naming is None:
        return {}
    path = naming.table.path
    return {
        "dbsnp": str(path),
        "dbsnp_inputs": {
            name: compute_file_sha256(file) for name, file in dbsnp_input_paths(path).items()
        },
    }


def resume_completion_dbsnp(
    source: StoreManifest, genome: CompletionGenome | None, params: Mapping[str, Any],
    *, layout: str,
) -> BuildDbsnp | None:
    """Reopen the recorded naming resource before adopting a completion checkpoint."""
    naming = completion_dbsnp(source, genome, params.get("dbsnp"), layout=layout)
    if naming is None:
        return None
    recorded = params.get("dbsnp_inputs")
    if not isinstance(recorded, dict):
        raise DbsnpError("This checkpoint does not pin its dbSNP files. Restart with --overwrite")
    current = dbsnp_checkpoint_inputs(naming)["dbsnp_inputs"]
    if current != recorded:
        changed = sorted(name for name in current.keys() | recorded.keys()
                         if current.get(name) != recorded.get(name))
        raise DbsnpError(
            f"This checkpoint's dbSNP files changed: {', '.join(changed)}. "
            "Restore the inputs, or restart with --overwrite"
        )
    return naming
