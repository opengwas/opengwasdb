"""Bind a 0.4.0 writer to one derived dbSNP resource and name its Variant Axis."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from opengwasdb.variants import dbsnp
from opengwasdb.variants.rsid_files import RSID_ALIAS_FILES, RSID_INDEX_FILES

_LOOKUP_ROWS = 50_000


def dbsnp_input_paths(path: str | Path) -> dict[str, Path]:
    """The files the writer's lookup consumes, for checkpoint input identity."""
    root = Path(path)
    names = (dbsnp.PROVENANCE, *dbsnp.TABLE_DTYPES, dbsnp.DISPUTES)
    return {f"dbsnp/{name}": root / name for name in names}


def _object(value: Any, label: str, path: Path) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise dbsnp.DbsnpError(f"{path}: {label} must be a JSON object")
    return value


def _file_identity(value: Any, role: str, path: Path) -> dict[str, Any]:
    label = f"dbSNP {role}"
    record = _object(value, label, path)
    name = record.get("path")
    size = record.get("bytes")
    if not isinstance(name, str) or not Path(name).name or type(size) is not int or size < 0:
        raise dbsnp.DbsnpError(f"{path}: {label} must record its source path and byte count")
    for key, width in (("md5", 32), ("sha256", 64)):
        digest = record.get(key)
        if not isinstance(digest, str) or re.fullmatch(f"[0-9a-f]{{{width}}}", digest) is None:
            raise dbsnp.DbsnpError(f"{path}: {label} has an invalid {key} checksum")
    return {
        "name": Path(name).name, "bytes": size, "md5": record["md5"], "sha256": record["sha256"],
    }


def _identity(table: dbsnp.DbsnpRsids, sequence_digest: str) -> dict[str, Any]:
    provenance, path = table.provenance, table.path
    recorded = _object(provenance.get("dbsnp"), "dbSNP provenance", path)
    sequence = _object(provenance.get("byte_genome"), "Byte Genome provenance", path)
    held = sequence.get("sequence_digest")
    if held != sequence_digest:
        raise dbsnp.DbsnpError(
            f"{path}: the dbSNP table names Byte Genome sequence digest {held!r}, "
            f"but this run's Byte Genome sequence digest is {sequence_digest!r}"
        )
    build, reference = recorded.get("dbSNP_BUILD_ID"), recorded.get("reference")
    if not all(isinstance(value, str) and value for value in (build, reference)):
        raise dbsnp.DbsnpError(f"{path}: dbSNP provenance must name its build and reference")
    return {
        "build": build,
        "reference": reference,
        "vcf": _file_identity(recorded.get("vcf"), "vcf", path),
        "merged": _file_identity(recorded.get("merged"), "merged", path),
        "table": {
            "format": dbsnp.FORMAT_NAME,
            "format_version": dbsnp.FORMAT_VERSION,
            "sequence_digest": sequence_digest,
        },
    }


def _require_source_identity(
    source_provenance: Mapping[str, Any], identity: Mapping[str, Any], path: Path
) -> None:
    source = _object(source_provenance.get("dbsnp"), "source provenance.dbsnp", path)
    for role in ("vcf", "merged"):
        recorded = _object(source.get(role), f"source provenance.dbsnp.{role}", path).get("sha256")
        supplied = identity[role]["sha256"]
        if recorded != supplied:
            raise dbsnp.DbsnpError(
                f"{path}: the dbSNP table's {role} SHA-256 is {supplied!r}, "
                f"but source provenance.dbsnp names {recorded!r}"
            )

    for field in ("build", "reference", "table"):
        if source.get(field) != identity[field]:
            raise dbsnp.DbsnpError(
                f"{path}: the dbSNP table's {field} is {identity[field]!r}, "
                f"but source provenance.dbsnp names {source.get(field)!r}"
            )


@dataclass(frozen=True)
class BuildDbsnp:
    """A derived dbSNP table already checked against the writer's Byte Genome."""

    table: dbsnp.DbsnpRsids
    identity: dict[str, Any]

    @classmethod
    def open(
        cls, path: str | Path, *, sequence_digest: str,
        source_provenance: Mapping[str, Any] | None = None,
    ) -> BuildDbsnp:
        """For completion, pass the source manifest's entire provenance mapping."""
        resource = Path(path)
        try:
            table = dbsnp.DbsnpRsids(resource)
        except (AttributeError, EOFError, OSError, TypeError) as error:
            raise dbsnp.DbsnpError(
                f"{resource}: cannot read the derived dbSNP table: {error}"
            ) from error
        identity = _identity(table, sequence_digest)
        if source_provenance is not None:
            _require_source_identity(source_provenance, identity, resource)
        return cls(table, identity)

    def lookup(self, cpras: Sequence[str]) -> tuple[npt.NDArray[np.uint32], int]:
        """Row-ordered rs numbers (zero for unnamed rows) and the dispute count."""
        rsids = np.empty(len(cpras), dtype=dbsnp.RSID_DTYPE)
        disputed = 0
        for start in range(0, len(cpras), _LOOKUP_ROWS):
            stop = min(start + _LOOKUP_ROWS, len(cpras))
            window = cpras[start:stop]
            found = self.table.lookup(window)
            conflicts = np.flatnonzero(found.named & found.disputed)
            if len(conflicts):
                raise dbsnp.DbsnpError(
                    f"{self.table.path}: {window[int(conflicts[0])]} is both named and disputed"
                )
            rsids[start:stop] = found.rsid
            disputed += int(found.disputed.sum())
        return rsids, disputed

    def write_indexes(
        self, store: Path, rsids: npt.NDArray[np.uint32], disputed: int
    ) -> dict[str, Any]:
        """Write the canonical and alias indexes and return manifest provenance."""
        numbers, rows = dbsnp.rsid_index(rsids, rsids != 0)
        merged, current = dbsnp.alias_index(
            self.table.merged_rsid, self.table.merged_current_rsid, numbers
        )
        for name, values in zip(
            (*RSID_INDEX_FILES, *RSID_ALIAS_FILES),
            (numbers, rows.astype("<i4", copy=False), merged, current),
            strict=True,
        ):
            np.save(store / name, values)
        return {
            **self.identity,
            "variants": {
                "named": len(numbers), "absent": len(rsids) - len(numbers) - disputed,
                "disputed": disputed,
            },
            "aliases": len(merged),
        }
