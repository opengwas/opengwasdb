"""The reference inputs and shared 0.4.0 axis for a Hybrid splice (ADR 0112 §11)."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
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
    """Each union row's CPRA and `source_cpra` (None where it has none), in planned
    Variant Index order, and the `source_cpra` the merge gave a row SOURCE left without."""

    keys: list[str]
    origins: list[str | None]
    changes: list[dict[str, str | None]]


#: None as a 0-d object array, for `np.equal` against an object array (`is_none`).
_NONE = np.array(None, dtype=object)


def is_none(values: np.ndarray) -> np.ndarray:
    """Which cells of an object array hold None, in numpy, never a Python list (#599)."""
    return np.asarray(np.equal(values, _NONE), dtype=bool)


#: Rows of an input axis named at a time (`_merge_cpra_rows`).
UNION_WINDOW_ROWS = 1 << 20


def cpra_union_rows(
    source: Path, source_map: npt.NDArray[np.int64], increment: Path,
    increment_map: npt.NDArray[np.int64], size: int,
) -> CpraUnionRows:
    """Collect normalized keys and their source loci in their planned Variant Index order:
    SOURCE's rows, then the Increment's, each named from its sidecars a window of rows at a
    time, never a record at a time (#599: two hours on OGS-00011, three times a splice)."""
    keys = np.full(size, None, dtype=object)
    origins = np.full(size, None, dtype=object)
    changes: list[dict[str, str | None]] = []
    _merge_cpra_rows(keys, origins, changes, source, source_map)
    _merge_cpra_rows(keys, origins, changes, increment, increment_map)
    unnamed = is_none(keys)
    if unnamed.any():
        raise dbsnp.DbsnpError("the splice maps leave an unnamed row on the CPRA union axis")
    return CpraUnionRows(keys.tolist(), origins.tolist(), changes)


def cpra_origins(path: Path) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Each window of a release's rows: the rows, their CPRAs and their `source_cpra`s."""
    with closing(open_store(path).variant_axis(aliases=False)) as axis:
        space = axis.index_space
        for start in range(0, axis.n_variants, UNION_WINDOW_ROWS):
            rows = np.arange(start, min(start + UNION_WINDOW_ROWS, axis.n_variants))
            named = axis.alid_index.alids(rows, expect_space=space)
            if is_none(named).any():
                named = axis.identity_by_indices(rows, expect_space=space)["cpra"]
            yield rows, named, axis.source_alids_by_indices(rows, expect_space=space)


def _merge_cpra_rows(
    keys: np.ndarray, origins: np.ndarray, changes: list[dict[str, str | None]], path: Path,
    image: npt.NDArray[np.int64],
) -> None:
    mapped = image[image >= 0]
    if np.unique(mapped).size != mapped.size:
        raise dbsnp.DbsnpError(f"{path}: the splice maps two rows onto one union row")
    with closing(open_store(path).variant_axis(aliases=False)) as axis:
        space = axis.index_space
        for start in range(0, axis.n_variants, UNION_WINDOW_ROWS):
            rows = np.arange(start, min(start + UNION_WINDOW_ROWS, axis.n_variants))
            to = np.asarray(image[rows], dtype=np.int64)
            rows, to = rows[to >= 0], to[to >= 0]
            named = axis.alid_index.alids(rows, expect_space=space)
            if is_none(named).any():
                named = axis.identity_by_indices(rows, expect_space=space)["cpra"]
            sourced = axis.source_alids_by_indices(rows, expect_space=space)
            _merge_window(keys, origins, changes, to, named.astype(object), sourced)


def _merge_window(
    keys: np.ndarray, origins: np.ndarray, changes: list[dict[str, str | None]],
    to: np.ndarray, named: np.ndarray, sourced: np.ndarray,
) -> None:
    """One window of an input's rows merged onto the union rows ``to``: a row not yet named
    takes its CPRA and `source_cpra`; a named one must hold the same CPRA, and takes the
    input's `source_cpra` where it holds none, a change, refused where it holds another."""
    held = ~is_none(keys[to])
    fresh = ~held
    keys[to[fresh]] = named[fresh]
    origins[to[fresh]] = sourced[fresh]
    if not held.any():
        return
    at, key, origin = to[held], named[held], sourced[held]
    clash = np.flatnonzero(keys[at] != key)
    if clash.size:
        row = int(at[clash[0]])
        raise dbsnp.DbsnpError(f"union row {row} maps both {keys[row]} and {key[clash[0]]}")
    before = origins[at]
    given = ~is_none(origin) & (before != origin)
    conflict = np.flatnonzero(given & ~is_none(before))
    if conflict.size:
        k = int(conflict[0])
        raise dbsnp.DbsnpError(
            f"{key[k]}: SOURCE and Increment hold conflicting source_cpra values "
            f"{before[k]!r} and {origin[k]!r}"
        )
    taken = np.flatnonzero(given)
    origins[at[taken]] = origin[taken]
    changes.extend({"alid": key[k], "field": "source_cpra", "before": None, "after": origin[k]}
                   for k in taken.tolist())


#: Each reference file's SHA-256, by the `(path, size, mtime_ns)` stamp it was read under:
#: a file is hashed once a run, and while its stamp stands the hash does (#599: the 3.1 GB
#: Byte Genome was hashed three times a splice, ~11 min on OGS-00011). The dbSNP table's
#: files stand on their receipt the same way (#536).
_HASHED: dict[tuple[str, int, int], str] = {}


def file_stamp(path: Path) -> tuple[str, int, int]:
    """A file's `(path, size, mtime_ns)`: what `stamped_sha256` keys a hash by."""
    stat = path.stat()
    return str(path), stat.st_size, stat.st_mtime_ns


def stamped_sha256(path: Path) -> str:
    """The file's SHA-256: hashed once for each stamp it is read under, the same stamp's
    hash after."""
    stamp = file_stamp(Path(path))
    if stamp not in _HASHED:
        _HASHED[stamp] = compute_file_sha256(path)
    return _HASHED[stamp]


@dataclass(frozen=True)
class CpraSpliceReferences:
    """The writer's naming resource and exact input bytes used by the final proof."""

    byte_genome: Path
    naming: BuildDbsnp
    files: dict[str, Path]
    digests: dict[str, str]

    def require_unchanged(self) -> None:
        """Refuse a reference that changed while the release was staged or proven: its
        stamp moved and its bytes now hash otherwise (`stamped_sha256`)."""
        for name, path in self.files.items():
            if not name.startswith("dbsnp/") and stamped_sha256(path) != self.digests[name]:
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
    stamp = file_stamp(genome_path)
    digest, genome_sha256 = _verified_genome(manifest, genome_path)
    # Verification hashed the bytes; the stamp they were read under stands for that hash.
    _HASHED[stamp] = genome_sha256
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
        **{name: stamped_sha256(path) for name, path in files.items()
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
    n_workers: int = 1,
) -> dict[str, Any]:
    """Name the resulting rows with the same dbSNP resource, looked up on ``n_workers``
    forked workers, and rebuild root indexes."""
    from opengwasdb.layouts.hybrid.build import write_variant_table

    provenance = write_variant_table(
        staged, cpras, dict(zip(cpras, sources, strict=True)), {}, cpras=True, dbsnp=naming,
        n_workers=n_workers,
    )
    if provenance is None:
        raise dbsnp.DbsnpError("the spliced CPRA axis did not record dbSNP provenance")
    return provenance
