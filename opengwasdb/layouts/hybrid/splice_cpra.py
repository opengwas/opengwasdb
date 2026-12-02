"""The reference inputs and shared 0.4.0 axis for a Hybrid splice (ADR 0112 §11)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from ogquery.genome import sidecar_path

from opengwasdb.build.cpra_build import open_cpra_build
from opengwasdb.model.digests import compute_file_sha256
from opengwasdb.store.open import open_store
from opengwasdb.store_reader.format import carries_cpra, cpra_normal_form
from opengwasdb.store_reader.manifest import StoreManifest
from opengwasdb.variants import dbsnp
from opengwasdb.variants.dbsnp_build import BuildDbsnp, dbsnp_input_digests, dbsnp_input_paths


@dataclass(frozen=True)
class CpraUnionRows:
    keys: list[str]
    origins: list[str | None]
    changes: list[dict[str, str | None]]


def cpra_union_rows(
    source: Path, source_map: npt.NDArray[np.int64], increment: Path,
    increment_map: npt.NDArray[np.int64], size: int,
) -> CpraUnionRows:
    """Collect normalized keys and their source loci in their planned Variant Index order."""
    merged = CpraUnionRows([""] * size, [None] * size, [])
    _merge_cpra_rows(merged, source, source_map)
    _merge_cpra_rows(merged, increment, increment_map)
    if not all(merged.keys):
        raise dbsnp.DbsnpError("the splice maps leave an unnamed row on the CPRA union axis")
    return merged


def _merge_cpra_rows(
    merged: CpraUnionRows, path: Path, image: npt.NDArray[np.int64],
) -> None:
    with closing(open_store(path).variant_axis(aliases=False)) as axis:
        for record in axis.records():
            row = int(image[record.variant_index])
            if row < 0:
                continue
            key = str(record["cpra"])
            origin = record["source_cpra"]
            if merged.keys[row]:
                _merge_cpra_origin(merged, row, key, origin)
            else:
                merged.keys[row] = key
                merged.origins[row] = origin


def _merge_cpra_origin(
    merged: CpraUnionRows, row: int, key: str, origin: str | None,
) -> None:
    if key != merged.keys[row]:
        raise dbsnp.DbsnpError(f"union row {row} maps both {merged.keys[row]} and {key}")
    held = merged.origins[row]
    if origin is None or origin == held:
        return
    if held is not None:
        raise dbsnp.DbsnpError(
            f"{key}: SOURCE and Increment hold conflicting source_cpra values {held!r} "
            f"and {origin!r}"
        )
    merged.origins[row] = origin
    merged.changes.append({"alid": key, "field": "source_cpra", "before": None, "after": origin})


@dataclass(frozen=True)
class CpraSpliceReferences:
    """The writer's naming resource and exact input bytes used by the final proof."""

    byte_genome: Path
    naming: BuildDbsnp
    files: dict[str, Path]
    digests: dict[str, str]

    def require_unchanged(self) -> None:
        """Refuse a reference that changed while the release was staged or proven."""
        for name, path in self.files.items():
            if not name.startswith("dbsnp/") and compute_file_sha256(path) != self.digests[name]:
                raise dbsnp.DbsnpError(f"{path}: {name} changed during the splice")
        # The table's files: the receipt is checked again, not the bytes (#536).
        now = dbsnp_input_digests(self.naming.table)
        for name, digest in now.items():
            if digest != self.digests[name]:
                raise dbsnp.DbsnpError(f"{self.files[name]}: {name} changed during the splice")


def open_splice_references(
    manifest: StoreManifest, byte_genome: str | Path | None, derived: str | Path | None,
) -> CpraSpliceReferences | None:
    """Check its assembly, sequence and dbSNP resource against SOURCE (spec §4.0)."""
    if byte_genome is None and derived is None:
        return None
    if not carries_cpra(manifest.format_version):
        raise dbsnp.DbsnpError(
            f"--byte-genome and --dbsnp apply to 0.4.0, but SOURCE is {manifest.format_version}"
        )
    if byte_genome is None or derived is None:
        raise dbsnp.DbsnpError("format 0.4.0 splice requires --byte-genome and --dbsnp together")
    genome_path = Path(byte_genome).resolve()
    digest, genome_sha256 = _verified_genome(manifest, genome_path)
    table = BuildDbsnp.open(
        Path(derived).resolve(), sequence_digest=digest,
        source_provenance=manifest.provenance,
    )
    files = {"byte_genome": genome_path, "byte_genome_sidecar": sidecar_path(genome_path),
             **dbsnp_input_paths(table.table.path)}
    digests = _splice_digests(files, table)
    if digests["byte_genome"] != genome_sha256:
        raise dbsnp.DbsnpError(f"{genome_path}: Byte Genome changed after verification")
    _require_declared_outputs(table.table.provenance.get("outputs"), files, digests)
    return CpraSpliceReferences(genome_path, table, files, digests)


def _splice_digests(files: Mapping[str, Path], table: BuildDbsnp) -> dict[str, str]:
    """The Byte Genome and its sidecar are hashed; the table's files are not (#536): their
    digests are the ones derivation recorded, trusted while every size and mtime stands,
    so `_require_declared_outputs` confirms the declared file set and nothing more. An edit
    that kept size and mtime is `validate-reference`'s to find (spec, residual risk)."""
    return {
        **{name: compute_file_sha256(path) for name, path in files.items()
           if not name.startswith("dbsnp/")},
        **dbsnp_input_digests(table.table),
    }


def _verified_genome(manifest: StoreManifest, path: Path) -> tuple[str, str]:
    build = open_cpra_build(path)
    with build.genome:
        expected = cpra_normal_form(manifest).sequence
        recorded = manifest.provenance.get("reference_sequence", {})
        if (expected is None or build.digest != expected.digest
                or build.data_sha256 != recorded.get("sha256")):
            raise dbsnp.DbsnpError(
                f"{path}: Byte Genome sequence {build.digest} or physical SHA-256 "
                "differs from SOURCE's recorded reference sequence"
            )
    return build.digest, build.data_sha256


def _require_declared_outputs(
    outputs: Any, files: Mapping[str, Path], digests: Mapping[str, str],
) -> None:
    if not isinstance(outputs, dict):
        raise dbsnp.DbsnpError("the dbSNP resource names no derived file checksums")
    for name, path in files.items():
        if name.startswith("dbsnp/") and path.name != dbsnp.PROVENANCE:
            declared = outputs.get(path.name)
            if not isinstance(declared, dict) or digests[name] != declared.get("sha256"):
                raise dbsnp.DbsnpError(f"{path}: SHA-256 differs from the dbSNP resource receipt")


def write_cpra_axis(
    staged: Path, cpras: list[str], sources: Sequence[str | None], naming: BuildDbsnp,
) -> dict[str, Any]:
    """Name the resulting rows with the same dbSNP resource and rebuild root indexes."""
    from opengwasdb.layouts.hybrid.build import write_variant_table

    provenance = write_variant_table(
        staged, cpras, dict(zip(cpras, sources, strict=True)), {}, cpras=True, dbsnp=naming,
    )
    if provenance is None:
        raise dbsnp.DbsnpError("the spliced CPRA axis did not record dbSNP provenance")
    return provenance
