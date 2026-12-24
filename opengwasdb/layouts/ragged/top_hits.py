"""Ragged top-hit harvest: scan the CSR for candidate cells and hand them to the
Top-Hit Index module (`opengwasdb.top_hits`), which owns the format."""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from opengwasdb import top_hits
from opengwasdb.encoding.timing import log_phase
from opengwasdb.store.arrays import (
    R2_PRED,
    open_group_for_write,
)
from opengwasdb.store.banded_pass import OpensOnce, banded_pass
from opengwasdb.store_reader import stats as reader_stats
from opengwasdb.store_reader.csr import RaggedCSRReader
from opengwasdb.store_reader.encoding.codec import (
    EAF_REFERENCE,
    EafExceptionTable,
    StoreDecoder,
    positions_at,
)
from opengwasdb.store_reader.encoding.plan import StoreEncoding
from opengwasdb.store_reader.guard import ReleaseIdentity
from opengwasdb.store_reader.manifest import StoreManifest
from opengwasdb.store_reader.stored import eaf_baseline, optional_array, sequence_arrays
from opengwasdb.store_reader.top_hits import TOP_HIT_THRESHOLDS

log = logging.getLogger(__name__)

#: Cells one top-hit scan slice covers. A slice holds its decoded ``z``
#: (float32), a boolean keep mask and the Analysis indices the offsets assign
#: its cells (int32) -- about 11 bytes a cell -- so 2**21 is roughly a 25 MiB
#: working set whatever the component's cell count (issue #233).
DEFAULT_TOP_HIT_SCAN_CELLS = 1 << 21

#: The slices one band of the scan reads in a worker (#599 review): 32 slices, 67 million
#: cells, a band of each of a sequence's 200-million-cell shards' worth of bands.
_SLICES_A_BAND = 32
#: What a band's candidates take of the parent, at most, a slice: a real component's
#: candidates are a tiny fraction of its cells (`_collect_ragged_candidates`).
_CANDIDATE_BYTES_A_SLICE = 4 * 1024**2

#: The dtype each candidate array is gathered as. One table, so an optional
#: array (`imputed` or a 0.4.0 completion's `r2_pred`, `eaf`) cannot acquire a
#: different dtype from the required ones by being gathered at a separate site.
_CANDIDATE_DTYPES = {
    "variant_index": "int32",
    "analysis_index": "int32",
    "z": "float32",
    "se": "float32",
    "imputed": "uint8",
    R2_PRED: "uint8",
    "eaf": "float32",
}


def _slice_analysis_indices(offsets: np.ndarray, lo: int, hi: int) -> np.ndarray:
    """The Analysis each cell of flat CSR range ``[lo, hi)`` belongs to.

    Derived from the offsets' spans rather than by searching a materialised
    position range: a slice is bounded, so repeating the Analysis index over
    the spans it crosses costs O(analyses touched), not O(cells) (issue #233).
    """
    first = int(np.searchsorted(offsets, lo, side="right")) - 1
    parts: list[np.ndarray] = []
    for analysis in range(max(first, 0), len(offsets) - 1):
        start, stop = int(offsets[analysis]), int(offsets[analysis + 1])
        if start >= hi:
            break
        head, tail = max(lo, start), min(hi, stop)
        if tail > head:
            parts.append(np.full(tail - head, analysis, dtype=np.int32))
    return np.concatenate(parts) if parts else np.empty(0, dtype=np.int32)


@dataclass(frozen=True)
class _BoundSequence:
    """A sequence's reader, with what a slice's candidate frequencies are decoded against
    held in this process: the per-variant ``eaf_baseline`` and ``eaf_reference``, read whole
    once, and the EAF decoder. The reader's own gathers read the baseline again for every
    slice, once for the SE and once for the output: six workers read 97 GB of OGS-00011's
    162 MB baseline (#599 review round 4)."""

    csr: RaggedCSRReader
    eaf: Any
    mask: Any
    baseline: np.ndarray | None
    reference: np.ndarray | None
    decoder: StoreDecoder

    @classmethod
    def of(cls, csr: RaggedCSRReader, store_path: Path, encoding: StoreEncoding
           ) -> _BoundSequence:
        group = sequence_arrays(store_path)
        reference = optional_array(group, EAF_REFERENCE)
        return cls(
            csr, optional_array(group, "eaf"),
            None if csr.mask_name is None else group[csr.mask_name],
            eaf_baseline(group),
            None if reference is None else np.asarray(reference[:], dtype=np.float32),
            StoreDecoder(encoding, eaf_exceptions=EafExceptionTable.open(group)),
        )

    def frequencies(self, positions: np.ndarray, rows: np.ndarray,
                    imputed: np.ndarray | None) -> np.ndarray:
        """The EAF at flat ``positions`` as `RaggedEafPlane.read_at` decodes it, from the
        Variant Indexes (``rows``) and mask the slice already holds and the per-variant
        arrays held here, so neither is gathered again."""
        reference = None if self.reference is None else self.reference[rows]
        carries_reference = bool(self.decoder.encoding.eaf.reference)
        imputed = imputed if carries_reference else None
        if self.eaf is None:
            blank = np.full(len(positions), np.nan, dtype=np.float32)
            if not carries_reference:
                return blank
            return self.decoder.decode_eaf(
                blank, imputed=imputed, reference=reference, scored=self.csr.scored)
        return self.decoder.decode_eaf(
            np.asarray(self.eaf.oindex[positions]),
            baseline=None if self.baseline is None else self.baseline[rows],
            positions=positions_at(positions), imputed=imputed, reference=reference,
            scored=self.csr.scored,
        )


def _gather_slice_candidates(
    bound: _BoundSequence,
    offsets: np.ndarray,
    lo: int,
    hi: int,
    loosest: float,
    has_eaf: bool,
) -> dict[str, np.ndarray] | None:
    """The candidate cells of one flat CSR slice, or None when none pass.

    Only the slice's decoded ``z`` is held, and only the passing cells' companion
    arrays are gathered -- the bounded working set issue #233 asks for. Each is read once:
    the slice's Variant Indexes and mask go to the EAF decode, and its EAF to the SE decode
    and the index alike (#599 review round 4).
    """
    csr = bound.csr
    z = csr.z_slice(lo, hi)
    keep = np.abs(z) >= loosest
    if not keep.any():
        return None
    positions = np.flatnonzero(keep).astype(np.int64) + lo
    variants = csr.variant_index(lo, hi)[keep]
    mask = None if bound.mask is None else np.asarray(bound.mask.oindex[positions], np.uint8)
    eaf = (bound.frequencies(positions, variants, mask) if has_eaf
           else np.full(len(positions), np.nan, dtype=np.float32))
    columns: dict[str, np.ndarray] = {
        "variant_index": variants,
        "analysis_index": _slice_analysis_indices(offsets, lo, hi)[keep],
        "z": z[keep],
        "se": csr.se_at(positions, eaf=eaf),
    }
    if mask is not None:
        columns[str(csr.mask_name)] = mask
    if has_eaf:
        columns["eaf"] = eaf
    return columns


def _concat_candidate_parts(
    parts: dict[str, list[np.ndarray]],
) -> dict[str, np.ndarray]:
    """The gathered per-slice arrays, one candidate array per column."""
    columns: dict[str, np.ndarray] = {}
    for name, values in parts.items():
        columns[name] = (
            np.concatenate(values) if values else np.empty(0, dtype=_CANDIDATE_DTYPES[name])
        )
    return columns


def _collect_ragged_candidates(
    csr: RaggedCSRReader,
    thresholds: tuple[float, ...],
    slice_cells: int,
    *,
    store_path: Path,
    encoding: StoreEncoding,
    n_workers: int = 1,
    reopen: Callable[[], RaggedCSRReader] | None = None,
) -> tuple[dict[str, np.ndarray], int]:
    """Every cell clearing the loosest tier, gathered slice by slice.

    The component is never decoded whole. Each slice contributes only the cells
    whose decoded ``|z|`` clears ``top_hits.z_critical(max(thresholds))`` -- a tiny
    fraction of a real component -- and the downstream tier write sorts that
    candidate set, not a plane (issue #233). The slices run in bands of
    `_SLICES_A_BAND` across ``n_workers`` forked workers (`banded_pass`, #599 review),
    each opening its own reader (``reopen``); the parent takes the bands' candidates in
    band order, so the set, and its order, is the serial scan's.

    Analysis indices come from the CSR offsets (``_slice_analysis_indices``),
    and the optional ``imputed``/``eaf`` columns are gathered only for the cells
    that pass, so a no-frequency component and a Reference-Completed component
    with an ``imputed`` column keep exactly the columns the materialising loader
    produced.

    A slice of at least a chunk is cut down to whole chunks of the sequence
    (`_aligned_step`), so no chunk is read by two slices.
    """
    total = csr.sequence_length
    offsets = csr.offsets
    n_analyses = len(offsets) - 1
    scan = _CandidateScan(csr, thresholds, _aligned_step(slice_cells, csr.association_chunk),
                          reopen, store_path, encoding)
    parts: dict[str, list[np.ndarray]] = {name: [] for name in scan.columns}
    band = scan.step * max(1, int(_SLICES_A_BAND))
    bands = [(lo, min(lo + band, total)) for lo in range(0, total, band)]
    for found in banded_pass(
        scan, bands, n_workers, what="the Ragged Top-Hit scan",
        band_bytes=_SCAN_BYTES_A_CELL * scan.step + scan.bound_bytes,
        result_bytes=_CANDIDATE_BYTES_A_SLICE * max(1, int(_SLICES_A_BAND)),
    ):
        for name, values in found.items():
            parts[name].extend(values)
    columns = _concat_candidate_parts(parts)
    return columns, n_analyses


#: A slice's working set a cell: its decoded ``z``, the keep mask and the Analysis indices
#: (about 11 bytes, `DEFAULT_TOP_HIT_SCAN_CELLS`), and the decode's own copies.
_SCAN_BYTES_A_CELL = 32


def _aligned_step(slice_cells: int, chunk: int) -> int:
    """``slice_cells`` cut down to whole chunks of ``chunk`` cells, when it holds one: the
    default 2**21 cells is 10.5 of a real sequence's 200,000-cell chunks, so every tenth
    chunk was read by two slices (#599 review round 4). A smaller slice is kept."""
    cells = max(1, int(slice_cells))
    return cells if cells < chunk else cells // chunk * chunk


class _CandidateScan(OpensOnce):
    """A band of the Top-Hit scan: its slices' candidates, the reader opened once in each
    process that runs it (the parent's, in the parent; a forked worker's own)."""

    def __init__(self, csr: RaggedCSRReader, thresholds: tuple[float, ...], step: int,
                 reopen: Callable[[], RaggedCSRReader] | None, store_path: Path,
                 encoding: StoreEncoding) -> None:
        self.held = (os.getpid(), csr)
        self.reopen = reopen
        self.store_path = store_path
        self.encoding = encoding
        group = sequence_arrays(store_path)
        #: The per-variant arrays a process holds whole (`_BoundSequence`).
        self.bound_bytes = sum(
            4 * int(np.prod(array.shape)) for name in ("eaf_baseline", EAF_REFERENCE)
            if (array := optional_array(group, name)) is not None)
        self.offsets = csr.offsets
        self.loosest = reader_stats.z_critical(max(thresholds))
        # The tier copies the component's mask under its own name (the reader's): `r2_pred`,
        # the codes as stored, for a 0.4.0 completion (spec §15.1); `imputed` for a 0.3.x one.
        self.mask = csr.mask_name
        self.has_eaf = csr.can_report_frequencies
        self.step = step
        self.columns = ["variant_index", "analysis_index", "z", "se",
                        *([self.mask] if self.mask is not None else []),
                        *(["eaf"] if self.has_eaf else [])]

    def reader(self) -> RaggedCSRReader:
        """The parent's reader in the parent; a forked worker's own."""
        pid, held = self.held
        if pid == os.getpid():
            return held
        reopen = self.reopen
        if reopen is None:
            raise RuntimeError("a Top-Hit scan band in a worker needs a reader of its own")
        return reopen()

    def bound(self) -> _BoundSequence:
        """This process's reader and per-variant arrays, opened and read once."""
        found = self.opened(
            lambda: _BoundSequence.of(self.reader(), self.store_path, self.encoding))
        assert isinstance(found, _BoundSequence)
        return found

    def band(self, lo: int, hi: int) -> dict[str, list[np.ndarray]]:
        bound = self.bound()
        parts: dict[str, list[np.ndarray]] = {name: [] for name in self.columns}
        for start in range(lo, hi, self.step):
            found = _gather_slice_candidates(
                bound, self.offsets, start, min(start + self.step, hi), self.loosest,
                self.has_eaf)
            if found is not None:
                for name, values in found.items():
                    parts[name].append(values)
        return parts


def build_ragged_top_hit_indexes(
    store_path: str | Path,
    thresholds: tuple[float, ...] = TOP_HIT_THRESHOLDS,
    encoding: StoreEncoding | None = None,
    n_workers: int = 1,
    slice_cells: int = DEFAULT_TOP_HIT_SCAN_CELLS,
    identity: ReleaseIdentity | None = None,
) -> None:
    """Build ranked top-hit arrays for each configured p-value threshold.

    Writes to data.zarr/top_hits/<key>/ through `opengwasdb.top_hits`, the one
    owner of the format every layout shares.

    Thresholding is on the **stored** z, decoded through the store's own codec:
    an index built from unrounded values would name hits the store itself
    contradicts (issue 046). ``encoding`` is supplied by a builder that has not
    written its manifest yet; otherwise it is read from the release. So is ``identity``,
    the release the builder will write: the reader's indices are scoped to it (ogquery#13).

    The CSR is scanned in slices of ``slice_cells``, never decoded whole
    (issue #233): each slice contributes only the cells clearing the loosest
    tier, and the tier write below sorts that candidate set. Analysis indices
    are derived from the CSR offsets rather than by searching a materialised
    position range. Each step logs its start and elapsed time (issue #221).
    The slices run in bands across ``n_workers`` forked workers (#599 review): a real
    Hybrid's Overflow, 881 million cells, took 6 min 39 s scanned in one process.
    """
    store_path = Path(store_path)
    log.info(
        "Ragged top-hit index: scanning CSR in slices (n_workers=%d, slice_cells=%d)",
        n_workers,
        slice_cells,
    )
    csr = RaggedCSRReader(store_path, encoding, identity=identity)
    # The reader's own: the builder's ``encoding`` before its manifest, else the release's.
    decoding = encoding or StoreManifest.load(store_path).encoding
    with log_phase(log, "Ragged top-hit scan"):
        columns, n_analyses = _collect_ragged_candidates(
            csr, thresholds, slice_cells, store_path=store_path, encoding=decoding,
            n_workers=n_workers,
            reopen=lambda: RaggedCSRReader(store_path, encoding, identity=identity))

    root = open_group_for_write(store_path / "data.zarr", "a")
    top_hits.write_index(root, columns, thresholds, n_analyses)
