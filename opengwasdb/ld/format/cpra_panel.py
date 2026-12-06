"""The CPRA-native completion panel: its files, its names and its provenance (ADR 0114; spec §13.3).

A panel generated once from CPRA sources, keyed by CPRA and signed for ALT on the sources' Byte
Genome, so a completion reads each row as it is written: no `EA`, no sorted id, no
indel-reference table and no flip. The writer (`opengwasdb.ld.build.cpra_panel`) and the reader
(`opengwasdb.completion.ld_panel`) take every name below from here, so neither spells one twice.

    <root>/<ancestry>/cpra_panel.json                   the provenance, `PanelProvenance`: the
                                                        manifest of every block and its files
    <root>/<ancestry>/<chrom>/<start>-<end>.tsv         the block's table, `TABLE_COLUMNS`
    <root>/<ancestry>/<chrom>/<start>-<end>.ldeig.npz   `values`, `vectors` and the key sidecar

A block's rows are its CPRAs in a 0.4.0 Variant Table's order (position, REF, ALT), each once.
`values` is every eigenvalue of the block's ALT-signed LD, descending; `vectors` the retained
eigenvectors, one row per table row. The key sidecar is a 0.4.0 Store's CPRA sidecar
(`ogquery.cpra_sidecar`), its four arrays under `SIDECAR_ARRAYS`, so a key finds its row by one
vectorised `searchsorted`. The provenance is the panel's manifest: each block records its two
files' sizes and SHA-256s, the lines of the panel's #327 digest, so a completion verifies every
file before it reads any block (`opengwasdb.completion.ld_panel.open_cpra_panel`). It is itself an
input of that digest (`opengwasdb.model.ld_panel_files`), so the genome it names cannot change
without the digest.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, Final, TypedDict, cast

import numpy as np
import numpy.typing as npt
from ogquery.ld.format.identity import CPRA_COLUMNS

from opengwasdb.ld.format.encoding import REncoding
from opengwasdb.ld.format.provenance import FREQUENCY_BASES
from opengwasdb.model.ld_panel_files import CPRA_PANEL_PROVENANCE
from opengwasdb.model.record_values import is_count, is_sha256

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
#: Where a block's LD comes from, as a source of each kind says (`rules.ld`, by
#: `SourceRecord.kind`): from dosages (`ld.build.cpra_panel.DosageSource`), never a Genotype
#: Store's stored r; or from an LD Store's stored r (`ld.build.ld_store_source`, #539), as
#: what it does to that r says: the near refusal, both zero fills (owner rulings, 2 Dec 2026;
#: Pan-UKB EUR's far code floor at its scale gives 0.0315, ADR 0115) and the clipping, each
#: block's counts in its `quantisation`.
LD_FROM_DOSAGES: Final = (
    "the SVD of the block's standardised, PC-adjusted ALT dosages on its chromosome's samples; "
    "no r rounded or masked"
)
LD_FROM_STORED_R: Final = (
    "the eigendecomposition of the block's stored r, at the store's scale: a pair within "
    "near_bp with no stored r is refused; a pair between near_bp and far_bp the store holds no "
    "r for enters as 0, its |code| below the store's far_code_floor (Pan-UKB EUR: |r| < "
    "0.0315); a pair past far_bp, never measured, enters as 0, with no measured bound; "
    "negative eigenvalues within the bound that rounding and both fills allow are set to 0 and "
    "recorded per block, with both fills' counts (quantisation)"
)
#: `provenance.completion.panel_indels.reference_from` of a completion against a CPRA-native
#: panel: every row is its CPRA, as generated (spec §13).
REFERENCE_FROM: Final = "cpra"
#: The fields a completion record repeats of a CPRA-native panel (`lineage`, spec §12.1).
LINEAGE_FIELDS: Final = ("ld_panel_format", "ld_panel_sequence_digest", "ld_panel_sources")


class SourceRecord(TypedDict):
    """One source Store: its kind (`genotype_store` or `ld_store`), its id, the SHA-256
    of its root provenance as canonical JSON (ADR 0106 §4, `ld.format.provenance_sha256`), which
    records every array's and input's own SHA-256, and its path."""

    kind: str
    id: str
    digest: str
    location: str


class LdStoreSourceRecord(SourceRecord, total=False):
    """An LD Store source's record, and, where the store records its producer's frequency basis
    (#532), that basis, which its non-PAR X `EAF` is on (`non_par_x_eaf_basis`; owner ruling, 3
    Dec 2026, ADR 0115): Pan-UKB's `dosage_mean_over_2n` is an allele-copy frequency wherever
    male and female frequencies agree, and is written as stored."""

    non_par_x_eaf_basis: str


class FileRecord(TypedDict):
    """One file of a block, as the panel's #327 digest takes it: its size and its SHA-256."""

    size: int
    sha256: str


class QuantisationRecord(TypedDict):
    """What an LD Store block's r is, beside the r it was computed as (#539, ADR 0115): the
    store's `scale` s, each stored r within 1/(2s) of it (ld-store §3); the pairs past
    `near_bp` and within `far_bp` the store holds no r for, each |r| below the far code floor,
    entered as 0 (`unstored_far_pairs`); the pairs past `far_bp`, which it never measured,
    entered as 0 with no measured bound (`unmeasured_beyond_far_bp`; owner rulings 2 Dec
    2026); and the count and summed magnitude of the negative eigenvalues set to 0, each within
    the bound that rounding and that fill allow, and that magnitude's share of r̂'s trace
    (`negative_mass_share`; owner ruling, 3 Dec 2026)."""

    scale: int
    unstored_far_pairs: int
    unmeasured_beyond_far_bp: int
    negative_eigenvalues: int
    negative_mass: float
    negative_mass_share: float


class RegionsRecord(TypedDict):
    """A regions file a panel's blocks were read from: its path and SHA-256."""

    path: str
    sha256: str


class _BlockCounts(TypedDict):
    """One block: the source its LD came from (an index into `sources`), its rows, the rows the
    MAC floor dropped, the samples n its chromosome is read from, the source's own MAC floor
    there and the floor the panel applied, the rank of its LD, the eigenvectors it stores, the
    share of eigenvalue mass they hold, and its files (`<chrom>/<start>-<end>.tsv` and
    `.ldeig.npz`, under the ancestry directory), each its size and SHA-256."""

    source: int
    n_variants: int
    n_dropped_mac: int
    n: int
    source_mac_floor: int
    mac_floor: int
    rank: int
    components: int
    variance: float
    files: dict[str, FileRecord]


class BlockRecord(_BlockCounts, total=False):
    """A block's record (`_BlockCounts`), and, for a block from an LD Store only, what its
    quantisation did (`QuantisationRecord`)."""

    quantisation: QuantisationRecord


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
    version, or a block that is not the block its provenance declares."""


_REQUIRED: Final = tuple(PanelProvenance.__required_keys__)
_SOURCE_KEYS: Final = tuple(SourceRecord.__required_keys__)
_QUANTISATION_KEYS: Final = tuple(QuantisationRecord.__required_keys__)
_BLOCK_COUNTS: Final = tuple(
    key for key in BlockRecord.__required_keys__ if key not in ("variance", "files")
)
#: The files a block holds, by suffix: its table and its `.ldeig.npz`.
BLOCK_FILES: Final = (".tsv", ".ldeig.npz")


def parse_provenance(document: object, where: str) -> PanelProvenance:
    """The provenance a `PROVENANCE_FILE` holds, refused (`CpraPanelError`, naming `where`) unless
    it is this format and version with every field, and every block names a source it lists."""
    record = _this_format(document, where)
    sources = record["sources"]
    if not isinstance(sources, list) or not sources or not all(map(is_source_record, sources)):
        raise CpraPanelError(
            f"{where}: sources must list each source's {list(_SOURCE_KEYS)}, none empty, its "
            "digest a SHA-256, and any non_par_x_eaf_basis one of "
            f"{list(FREQUENCY_BASES)}"
        )
    if not is_sha256(record["sequence_digest"]):
        raise CpraPanelError(f"{where}: sequence_digest is not a SHA-256")
    if not _is_share(record["rules"].get("stored_variance") if isinstance(
            record["rules"], Mapping) else None):
        raise CpraPanelError(f"{where}: rules records no stored_variance in (0, 1]")
    _refuse_orphans(record["blocks"], [str(source["kind"]) for source in sources], where)
    return cast(PanelProvenance, dict(record))


def _refuse_orphans(blocks: object, kinds: list[str], where: str) -> None:
    """Every block names one of the panel's sources, records each count and its two files, and
    the lineage its source's kind owes (`_quantisation_problem`)."""
    if not isinstance(blocks, Mapping):
        raise CpraPanelError(f"{where}: blocks is not an object")
    for name, entry in blocks.items():
        problem = _block_problem(name, entry, kinds)
        if problem is not None:
            raise CpraPanelError(f"{where}: block {name} {problem}")


def _block_problem(name: str, entry: object, kinds: list[str]) -> str | None:
    """Why a block's record is not one, or None: a count that is not a whole number, a source
    the panel does not list, or files other than its table and `.ldeig.npz`, each sized and
    hashed."""
    if not isinstance(entry, Mapping):
        return "is not an object"
    bad = [key for key in _BLOCK_COUNTS if not is_count(entry.get(key))]
    if bad:
        return f"records no whole-number {', '.join(bad)}"
    if not _is_share(entry.get("variance")):
        return "records no variance in (0, 1], the share of eigenvalue mass it stores"
    if entry["source"] not in range(len(kinds)):
        return "names no source the panel lists"
    kind = kinds[entry["source"]]
    return _quantisation_problem(entry, kind) or _files_problem(name, entry.get("files"))


#: The kind of source whose blocks record a `QuantisationRecord`, and only they.
QUANTISED_KIND: Final = "ld_store"


def _quantisation_problem(entry: Mapping[str, Any], kind: str) -> str | None:
    """Why a block's `quantisation` is not the one its source's kind owes: required, and whole,
    of a block from an LD Store; absent from any other."""
    held = "quantisation" in entry
    if kind != QUANTISED_KIND:
        return f"records a quantisation, though its source is a {kind}" if held else None
    if not held or not _is_quantisation(entry["quantisation"]):
        return (
            "is from an LD Store and records no quantisation of its scale, whole-number "
            "unstored_far_pairs, unmeasured_beyond_far_bp and negative_eigenvalues, and finite "
            "non-negative negative_mass and negative_mass_share"
        )
    return None


def _is_quantisation(record: object) -> bool:
    """An LD Store block's `QuantisationRecord`: a scale the encoding admits (ld-store §3,
    `REncoding.admits`), three counts, and a finite non-negative mass and share of the trace."""
    if not isinstance(record, Mapping) or set(record) != set(_QUANTISATION_KEYS):
        return False
    return (
        REncoding.admits(record["scale"]) and is_count(record["negative_eigenvalues"])
        and is_count(record["unstored_far_pairs"]) and _is_mass(record["negative_mass"])
        and is_count(record["unmeasured_beyond_far_bp"])
        and _is_mass(record["negative_mass_share"])
    )


def _is_mass(value: object) -> bool:
    """A finite, non-negative number: never a bool, an infinity or NaN."""
    return (
        isinstance(value, int | float) and not isinstance(value, bool)
        and math.isfinite(value) and value >= 0.0
    )


def _files_problem(name: str, files: object) -> str | None:
    """Why a block's `files` are not its table and `.ldeig.npz`, each sized and hashed."""
    expected = {f"{name}{suffix}" for suffix in BLOCK_FILES}
    if not isinstance(files, Mapping) or set(files) != expected:
        found = sorted(files) if isinstance(files, Mapping) else files
        return f"records files {found!r}, not {sorted(expected)}"
    if not all(_is_file(record) for record in files.values()):
        return "records a file without its size and SHA-256"
    return None


def _is_file(record: object) -> bool:
    return (
        isinstance(record, Mapping) and is_count(record.get("size"))
        and is_sha256(record.get("sha256"))
    )


def _is_share(value: object) -> bool:
    return (
        isinstance(value, int | float) and not isinstance(value, bool) and 0.0 < value <= 1.0
    )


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


def is_source_record(source: object) -> bool:
    """A source names every field, none empty, its digest a SHA-256, and any non-PAR X EAF
    basis it records one #532 names (`FREQUENCY_BASES`)."""
    return (
        isinstance(source, Mapping)
        and all(isinstance(source.get(k), str) and source[k] for k in _SOURCE_KEYS)
        and is_sha256(source["digest"])
        and ("non_par_x_eaf_basis" not in source
             or source["non_par_x_eaf_basis"] in FREQUENCY_BASES)
    )


def declared_files(provenance: PanelProvenance) -> dict[str, FileRecord]:
    """Every file the panel's blocks record, by its path under the ancestry directory."""
    return {
        path: record
        for block in provenance["blocks"].values()
        for path, record in block["files"].items()
    }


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


#: How far a block's recorded share of eigenvalue mass may differ from the one its eigenvalues
#: give, and fall below the panel's `stored_variance`: a sum's rounding, never a dropped vector.
_SHARE_TOLERANCE: Final = 1e-9


def block_contract_problem(
    block: BlockRecord,
    stored_variance: float,
    *,
    rows: int,
    sidecar_names_rows: bool,
    values: npt.NDArray[np.float64],
    vectors_shape: tuple[int, ...],
) -> str | None:
    """Why a block's files are not the block its manifest declares, or None (spec §13.3): its
    table holds `n_variants` rows, its key sidecar names them row for row, its archive holds
    `components` eigenvectors of those rows and an eigenvalue for each row, and the components
    hold the share of eigenvalue mass it records, at least the panel's `stored_variance`. A
    completion checks it at the gate and again when it loads the block, so a manifest rewritten
    to hash a broken archive is refused all the same."""
    n = block["n_variants"]
    if rows != n:
        return f"holds {rows} rows, where {PROVENANCE_FILE} declares {n}"
    if not sidecar_names_rows:
        return "has a key sidecar that does not name its table's rows, row for row"
    return _eigensystem_problem(block, stored_variance, values, vectors_shape)


def _eigensystem_problem(
    block: BlockRecord, stored_variance: float, values: npt.NDArray[np.float64],
    vectors_shape: tuple[int, ...],
) -> str | None:
    """Why a block's eigensystem is not the one declared: `components` eigenvectors of its rows,
    an eigenvalue for each row, holding the share recorded and at least `stored_variance`."""
    n, k = block["n_variants"], block["components"]
    if tuple(vectors_shape) != (n, k):
        held = vectors_shape[1] if len(vectors_shape) == 2 else "no"
        return (
            f"holds {held} eigenvector(s) of shape {tuple(vectors_shape)}, where "
            f"{PROVENANCE_FILE} declares {k} components of its {n} rows"
        )
    if values.shape != (n,) or not bool(np.isfinite(values).all() and (values >= 0).all()):
        return f"holds eigenvalues of shape {values.shape}, not {n} finite non-negative ones"
    return _mass_problem(block, stored_variance, values)


def _mass_problem(
    block: BlockRecord, stored_variance: float, values: npt.NDArray[np.float64]
) -> str | None:
    """Why a block's components do not hold the share of eigenvalue mass it records, or less
    than the panel's `stored_variance`, or None."""
    k = block["components"]
    mass = float(values[:k].sum() / (values.sum() or 1.0))
    if mass < stored_variance - _SHARE_TOLERANCE:
        return (
            f"stores {k} components holding {mass:.6f} of its eigenvalue mass, below the "
            f"panel's stored_variance {stored_variance}"
        )
    if abs(mass - block["variance"]) > _SHARE_TOLERANCE:
        return f"records variance {block['variance']}, where its eigenvalues give {mass}"
    return None
