"""Bind a 0.4.0 writer to one derived dbSNP resource and name its Variant Axis."""

from __future__ import annotations

import hashlib
import json
import re
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from opengwasdb.build.ordered_pool import ordered_map
from opengwasdb.model.digests import compute_file_sha256
from opengwasdb.variants import dbsnp
from opengwasdb.variants.rsid_files import RSID_ALIAS_FILES, RSID_INDEX_FILES

_LOOKUP_ROWS = 50_000


def dbsnp_input_paths(path: str | Path) -> dict[str, Path]:
    """The files the writer's lookup consumes, for checkpoint input identity."""
    root = Path(path)
    names = (dbsnp.PROVENANCE, *dbsnp.TABLE_DTYPES, dbsnp.DISPUTES)
    return {f"dbsnp/{name}": root / name for name in names}


def dbsnp_input_identities(path: str | Path) -> dict[str, dict[str, Any]]:
    """Each consumed file's identity (path, size, mtime in ns, SHA-256), the shape a
    checkpoint records an input in. The one place that reads the table's receipt or
    hashes a consumed file (#536); completion, Hybrid and Increment checkpoints, their
    resume and a splice all come here.

    The provenance is read once. A table with ``order_verified`` has every file's size and
    mtime compared with that same receipt, refusing and naming the file and what differs on
    the first difference, and only then are the receipt's SHA-256s returned: the 19 GB are
    not read. ``provenance.json`` itself is hashed from the bytes read. A table without
    ``order_verified`` is hashed in full, with a warning."""
    root = Path(path)
    raw = (root / dbsnp.PROVENANCE).read_bytes()
    provenance_stat = (root / dbsnp.PROVENANCE).stat()
    try:
        provenance = json.loads(raw)
    except ValueError as exc:
        raise dbsnp.UnreadableDbsnpRsids(f"{root}: no readable {dbsnp.PROVENANCE}: {exc}") from exc
    verified = isinstance(provenance, dict) and dbsnp.ORDER_VERIFIED in provenance
    if verified:
        # Each file is statted once, by the comparison, and the receipt's own values are
        # what is returned: a file that changes after it matched is not seen again.
        problems = dbsnp.receipt_problems(root, provenance, strict=True)
        if problems:
            raise dbsnp.receipt_refusal(root, problems)
    else:
        warnings.warn(
            f"{root}: this dbSNP table records no order_verified, so every consumed file is "
            "hashed in full. Derive it again with this engine (derive-dbsnp-rsids)",
            stacklevel=2,
        )
    identities: dict[str, dict[str, Any]] = {}
    for name, file in dbsnp_input_paths(root).items():
        if file.name == dbsnp.PROVENANCE:
            size, mtime_ns, sha256 = (provenance_stat.st_size, provenance_stat.st_mtime_ns,
                                      hashlib.sha256(raw).hexdigest())
        elif verified:
            recorded = provenance["outputs"][file.name]
            size, mtime_ns, sha256 = recorded["bytes"], recorded["mtime_ns"], recorded["sha256"]
        else:
            stat = file.stat()
            size, mtime_ns, sha256 = stat.st_size, stat.st_mtime_ns, compute_file_sha256(file)
        identities[name] = {"path": str(file), "size": size, "mtime_ns": mtime_ns,
                            "sha256": sha256}
    return identities


def dbsnp_input_digests(table: dbsnp.DbsnpRsids) -> dict[str, str]:
    """The SHA-256 of each file the writer joins, by `dbsnp_input_identities`."""
    return {name: str(identity["sha256"])
            for name, identity in dbsnp_input_identities(table.path).items()}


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
            "format_version": provenance["format_version"],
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

    for field in ("build", "reference"):
        if source.get(field) != identity[field]:
            raise dbsnp.DbsnpError(
                f"{path}: the dbSNP table's {field} is {identity[field]!r}, "
                f"but source provenance.dbsnp names {source.get(field)!r}"
            )
    table = source.get("table")
    if not _same_table(table, identity["table"]):
        found = "none"
        if isinstance(table, Mapping) and "format_version" in table:
            found = repr(table["format_version"])
        raise dbsnp.DbsnpError(
            f"{path}: the dbSNP table is format_version {identity['table']['format_version']}, "
            f"but the source Store was named from format_version {found} "
            f"(provenance.dbsnp.table {table!r}; this table {identity['table']!r}). Version 1 "
            "withheld a disputed CPRA and version 2 names it (ADR 0110 §1): rebuild the "
            "source against this table, or name it with a table of its own"
        )


def _same_table(recorded: Any, supplied: Mapping[str, Any]) -> bool:
    """Whether the source recorded exactly this table: its format, its sequence digest and
    its format version, which must be a JSON integer (``true`` and ``2.0`` compare equal to
    1 and 2 in Python, and are not versions)."""
    return (
        isinstance(recorded, Mapping)
        and type(recorded.get("format_version")) is int
        and dict(recorded) == dict(supplied)
    )


def cpra_dbsnp_identity(entry: Mapping[str, Any]) -> dict[str, Any]:
    """The naming inputs, independent of release axis counts or paths (spec §4.0)."""
    return {
        "build": entry["build"],
        "reference": entry["reference"],
        "table": entry["table"],
        "vcf_sha256": entry["vcf"]["sha256"],
        "merged_sha256": entry["merged"]["sha256"],
    }


class AxisNames(NamedTuple):
    """dbSNP's rs number for each row of an axis (0 where the table names none), and how
    many rows were named by the lowest of several rsids dbSNP gives their CPRA (ADR 0110
    §1), which a version-2 Store records as ``variants.disputed``."""

    rsids: npt.NDArray[np.uint32]
    named_by_lowest: int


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

    def lookup(self, cpras: Sequence[str], n_workers: int = 1) -> AxisNames:
        """Row-ordered rs numbers (zero for unnamed rows) and how many rows the lowest of
        several rsids named; the table refuses a disputed CPRA it does not name. The keys
        are looked up `_LOOKUP_ROWS` at a time on ``n_workers`` forked workers, which
        inherit the table and the keys (#599: 458 s of OGS-00011's 50M-row splice axis in
        one process); never on more workers than there are spans to look up."""
        rsids = np.empty(len(cpras), dtype=dbsnp.RSID_DTYPE)
        named_by_lowest = 0
        spans = [(start, min(start + _LOOKUP_ROWS, len(cpras)))
                 for start in range(0, len(cpras), _LOOKUP_ROWS)]
        found = ordered_map(_looked_up, spans, max(1, min(n_workers, len(spans))),
                            shared=(self.table, cpras))
        for (start, stop), (rsid, disputed) in zip(spans, found, strict=True):
            rsids[start:stop] = rsid
            named_by_lowest += disputed
        return AxisNames(rsids, named_by_lowest)

    def write_indexes(self, store: Path, names: AxisNames) -> dict[str, Any]:
        """Write the canonical and alias indexes and return manifest provenance.

        Under table format version 2 ``variants.disputed`` counts the rows named by the
        lowest of several rsids, a subset of ``named``, so ``named + absent`` is every
        row (spec §4.0)."""
        rsids = names.rsids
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
                "named": len(numbers), "absent": len(rsids) - len(numbers),
                "disputed": names.named_by_lowest,
            },
            "aliases": len(merged),
        }


def _looked_up(
    shared: tuple[dbsnp.DbsnpRsids, Sequence[str]], span: tuple[int, int]
) -> tuple[np.ndarray, int]:
    """One span of `BuildDbsnp.lookup`: its keys' rs numbers and how many the lowest of
    several rsids named."""
    table, cpras = shared
    found = table.lookup(cpras[span[0]:span[1]])
    return found.rsid, int(found.disputed.sum())
