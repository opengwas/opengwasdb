"""Block-sized CPRA snapshots shared by Dense planning, workers and reference EAF.

The snapshot files are private to one checkpoint and reused only after the
source, genome and panel identities have been checked on resume. Keeping row
data on disk lets the planner retain only one chromosome's blocks at a time
and workers receive only paths. The large LD matrices stay in the panel.
"""
from __future__ import annotations

import json
import logging
import os
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path

import numpy as np
from numpy.lib.npyio import NpzFile
from ogquery.cpra import ReferenceSequence

from opengwasdb.completion.ld_panel import (
    LDBlock,
    OpenedPanel,
    PanelIndelReference,
    load_block,
    panel_tables,
)

log = logging.getLogger(__name__)


def prepared_block_path(directory: Path, table: Path) -> Path:
    return directory / table.parent.name / (table.stem + ".npz")


def cpra_blocks(
    directory: Path | None, ld_dir: Path, ancestry: str, chrom: str, genome: ReferenceSequence,
    *, indel_reference: PanelIndelReference | None = None, panel: OpenedPanel | None = None,
) -> Iterator[LDBlock]:
    """Key each block once and save it when the caller supplies a checkpoint directory. A
    CPRA-native block loads from ``panel``, the inventory the gate verified, and the blocks are
    those its manifest declares (`panel_tables`)."""
    for table in panel_tables(ld_dir, ancestry, chrom, panel):
        path = prepared_block_path(directory, table) if directory is not None else None
        if path is not None and path.exists():
            yield read_prepared_block(path)
        elif (block := load_block(
            table, genome=genome, indel_reference=indel_reference, panel=panel,
        )) is not None:
            if path is not None:
                _save_block(path, block)
            yield block


def _save_block(path: Path, block: LDBlock) -> None:
    metadata = vars(block).copy()
    keys = metadata.pop("alids")
    arrays = {key: metadata.pop(key) for key in ("eaf", "flipped", "oriented_eaf")}
    for key in ("tsv_path", "ld_path", "ldeig_npz_path"):
        if metadata[key] is not None:
            metadata[key] = str(metadata[key])
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as handle:
        np.savez(
            handle, metadata=json.dumps(metadata).encode(), keys=json.dumps(keys).encode(), **arrays
        )
    os.replace(temporary, path)


def read_prepared_block(path: Path) -> LDBlock:
    with np.load(path, allow_pickle=False) as saved:
        metadata = json.loads(saved["metadata"].item())
        for key in ("tsv_path", "ld_path", "ldeig_npz_path"):
            if metadata[key] is not None:
                metadata[key] = Path(metadata[key])
        return LDBlock(
            **metadata, eaf=saved["eaf"], flipped=saved["flipped"],
            alids=_read_keys(saved), oriented_eaf=saved["oriented_eaf"],
        )


def _read_keys(saved: NpzFile) -> list[str | None]:
    keys: list[str | None] = json.loads(saved["keys"].item())
    return keys


def cpra_reference_eaf(
    outputs: Mapping[str, int], snapshots: Iterable[Path]
) -> np.ndarray:
    """Reconcile repeated ALT frequencies at the precision of the output plane."""
    reference = np.full(len(outputs), np.nan, dtype=np.float32)
    for path in snapshots:
        with np.load(path, allow_pickle=False) as saved:
            _add_frequencies(reference, outputs, _read_keys(saved), saved["oriented_eaf"])
    conflicting = reference < 0
    n_conflicting = int(conflicting.sum())
    if n_conflicting:
        log.warning("LD panel: %d CPRAs have conflicting ALT frequencies and carry none",
                    n_conflicting)
        reference[conflicting] = np.nan
    return reference


def _add_frequencies(
    reference: np.ndarray, outputs: Mapping[str, int], keys: list[str | None], eafs: np.ndarray
) -> None:
    # A negative scratch value remembers a conflict even if a later row
    # agrees with one of the earlier entries.
    for key, eaf in zip(keys, eafs, strict=True):
        if key is None or not 0 <= eaf <= 1:
            continue
        row = outputs.get(key)
        if row is None:
            continue  # A Ragged region may admit only part of this block.
        previous = reference[row]
        value = np.float32(eaf)
        if np.isnan(previous):
            reference[row] = value
        elif previous != value:
            reference[row] = -1
