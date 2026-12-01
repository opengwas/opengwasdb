"""The CPRA-native completion panel: its files, its names and its provenance (ADR 0114; spec §13.3).

A panel generated once from CPRA sources, keyed by CPRA and signed for ALT on the sources' Byte
Genome, so a completion reads each row as it is written: no `EA`, no sorted id, no
indel-reference table and no flip. The writer (`opengwasdb.ld.build.cpra_panel`) and the reader
(`opengwasdb.completion.ld_panel`) take every name below from here, so neither spells one twice.

    <root>/<ancestry>/cpra_panel.json                   the provenance, `PanelProvenance`
    <root>/<ancestry>/<chrom>/<start>-<end>.tsv         the block's table, `TABLE_COLUMNS`
    <root>/<ancestry>/<chrom>/<start>-<end>.ldeig.npz   `values`, `vectors` and the key sidecar

A block's rows are its CPRAs in a 0.4.0 Variant Table's order (position, REF, ALT), each once.
`values` is every eigenvalue of the block's ALT-signed LD, descending; `vectors` the retained
eigenvectors, one row per table row. The key sidecar is a 0.4.0 Store's CPRA sidecar
(`ogquery.cpra_sidecar`), its four arrays under `SIDECAR_ARRAYS`, so a key finds its row by one
vectorised `searchsorted`. The provenance is an input of the panel's #327 digest
(`opengwasdb.model.ld_panel_files`), so the genome it names cannot change without the digest.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Final, TypedDict, cast

from ogquery.ld.format.identity import CPRA_COLUMNS

from opengwasdb.model.ld_panel_files import CPRA_PANEL_PROVENANCE

#: The provenance's file, beside the chromosome directories: one of the panel's inputs.
PROVENANCE_FILE: Final = CPRA_PANEL_PROVENANCE
#: The one key of that file, whose value is the `PanelProvenance`.
PROVENANCE_KEY: Final = "cpra_panel"
FORMAT: Final = "cpra_native"
VERSION: Final = "1.0.0"

#: A block table's columns: the CPRA, its position, and ALT's frequency, named as a CPRA store's
#: variant table names its key and frequency (`ogquery.ld.format.identity.key_columns`).
POSITION_COLUMN: Final = "position"
TABLE_COLUMNS: Final = (CPRA_COLUMNS.key, POSITION_COLUMN, CPRA_COLUMNS.frequency)
#: The key sidecar's arrays in the block's `.ldeig.npz`, in `CpraSidecar`'s constructor order.
SIDECAR_ARRAYS: Final = ("cpra_utf8", "cpra_offsets", "cpra_keys", "cpra_order")

#: The share of a block's eigenvalue mass its stored eigenvectors hold at least: the HGDP+1kGP
#: panels' `cumulative_variance_target`, above completion's default truncation (0.9), which a
#: completion takes from the stored eigenvalues at read (spec §13.1).
STORED_VARIANCE: Final = 0.99
#: The panel's minor-allele-count floors (#428, #519): the autosomes and X take 50, Y and MT 10.
MAC_MIN: Final = 50
MAC_MIN_HAPLOID: Final = 10

#: A block's extent: both ends are its, as the regions files and every earlier panel cut them.
BLOCK_BOUNDS: Final = "inclusive"
#: What a pair of rows the source stores no r for contributes to a block's LD.
UNSTORED_R: Final = "zero: the source stores no r below its far floor or beyond far_bp"


class SourceRecord(TypedDict):
    """One source Store: its kind (`genotype_store`; #539 adds `ld_store`), its id, the sha256
    of its root `zarr.json` (which records every array's and input's sha256), and its path."""

    kind: str
    id: str
    digest: str
    location: str


class BlockRecord(TypedDict):
    """One block: the source its LD came from (an index into `sources`), its rows, the rows the
    MAC floor dropped, the eigenvectors it stores, and the share of eigenvalue mass they hold."""

    source: int
    n_variants: int
    n_dropped_mac: int
    components: int
    variance: float


class PanelProvenance(TypedDict):
    """The panel's provenance (`PROVENANCE_KEY`). `sequence_digest` is the Byte Genome's, which
    every source shares; `blocks` is keyed `<chrom>/<start>-<end>`, as a block's id is."""

    format: str
    format_version: str
    ancestry: str
    sequence_digest: str
    sources: list[SourceRecord]
    rules: dict[str, Any]
    blocks: dict[str, BlockRecord]
    #: The blocks asked for that hold no row once the floors are applied, so have no files.
    empty_blocks: list[str]
    software: dict[str, str]


class CpraPanelError(ValueError):
    """A CPRA-native panel a completion cannot read as one: a provenance of another shape or
    version, or a block whose table and key sidecar disagree."""


_REQUIRED: Final = tuple(PanelProvenance.__required_keys__)
_SOURCE_KEYS: Final = tuple(SourceRecord.__required_keys__)


def parse_provenance(document: object, where: str) -> PanelProvenance:
    """The provenance a `PROVENANCE_FILE` holds, refused (`CpraPanelError`, naming `where`) unless
    it is this format and version with every field, and every block names a source it lists."""
    record = _this_format(document, where)
    sources = record["sources"]
    if not isinstance(sources, list) or not sources or not all(map(_is_source, sources)):
        raise CpraPanelError(f"{where}: sources must list each source's {list(_SOURCE_KEYS)}")
    orphans = [
        block for block, entry in record["blocks"].items()
        if not (isinstance(entry, Mapping) and entry.get("source") in range(len(sources)))
    ]
    if orphans:
        raise CpraPanelError(f"{where}: block {orphans[0]} names no source the panel lists")
    return cast(PanelProvenance, dict(record))


def _this_format(document: object, where: str) -> Mapping[str, Any]:
    """The provenance object, once it has every field and is this format and version."""
    record = document.get(PROVENANCE_KEY) if isinstance(document, Mapping) else None
    if not isinstance(record, Mapping):
        raise CpraPanelError(f"{where} holds no {PROVENANCE_KEY!r} object")
    missing = [key for key in _REQUIRED if key not in record]
    if missing:
        raise CpraPanelError(f"{where} records no {', '.join(sorted(missing))}")
    if (record["format"], record["format_version"]) != (FORMAT, VERSION):
        raise CpraPanelError(
            f"{where} is {record['format']} {record['format_version']}; this package reads "
            f"{FORMAT} {VERSION}"
        )
    return record


def _is_source(source: object) -> bool:
    return isinstance(source, Mapping) and all(isinstance(source.get(k), str) for k in _SOURCE_KEYS)


def lineage(provenance: PanelProvenance) -> dict[str, Any]:
    """What a completion record repeats of the panel it read (spec §12.1): its genome's sequence
    digest and its sources, each with the blocks whose LD it gave."""
    blocks: dict[int, int] = {}
    for entry in provenance["blocks"].values():
        blocks[entry["source"]] = blocks.get(entry["source"], 0) + 1
    return {
        "ld_panel_format": f"{provenance['format']} {provenance['format_version']}",
        "ld_panel_sequence_digest": provenance["sequence_digest"],
        "ld_panel_sources": [
            {**source, "n_blocks": blocks.get(i, 0)}
            for i, source in enumerate(provenance["sources"])
        ],
    }
