"""Zarr-backed Compressed Sparse Row storage for Ragged Layout associations."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np

from opengwasdb.build.ordered_pool import ordered_map
from opengwasdb.encoding import (
    EafExceptionBuilder,
    OverflowCellBatches,
    OverflowCells,
    SeExceptionBuilder,
    StoreCodec,
    ZOverflowBuilder,
    eaf_baseline_from_sorted_runs,
    encode_sample_sizes,
    fit_se,
    measure_eaf,
    write_eaf_baseline,
    write_eaf_reference,
)
from opengwasdb.encoding.association_codec import (
    AssociationCodec,
    CellValues,
    Placement,
    Storable,
    log_se_out_of_range,
    storable,
)
from opengwasdb.encoding.codec import (
    DEFAULT_BASELINE_CELL_BUDGET,
    SideTables,
    require_parallel,
    table_end_to_end,
    write_exact_table,
)
from opengwasdb.encoding.memory import EXCEPTION_CELLS_PER_RESULT_BYTE, pool_workers
from opengwasdb.encoding.planes import write_se_coefficients
from opengwasdb.encoding.r2_pred import R2_DROPPED, R2_NONE, dropped_codes, imputed_from_codes
from opengwasdb.encoding.sd_units import PhenotypeSd
from opengwasdb.encoding.se_counts import SeExceptionCounts
from opengwasdb.model.analyses import Analysis, with_se_out_of_range
from opengwasdb.store import arrays as store_arrays
from opengwasdb.store.arrays import R2_PRED, SE_EXACT
from opengwasdb.store_reader import layout as store_layout
from opengwasdb.store_reader.csr import RAGGED_ZARR_PATH
from opengwasdb.store_reader.encoding.codec import (
    EafExceptionTable,
    SeExceptionTable,
    ZOverflowTable,
    positions_flat,
)
from opengwasdb.store_reader.encoding.plan import (
    N_MISSING,
    EafMeasurements,
    SeEncoding,
    SeMeasurements,
    StoreEncoding,
)
from opengwasdb.store_reader.encoding.planes import RaggedEafPlane
from opengwasdb.store_reader.enums import CompletionState
from opengwasdb.store_reader.layout import ArrayRole

_COMPRESSOR = store_arrays.compressor()
# Chunk size for the flat association arrays (~400 KB per chunk at float16).
# Read from the seam so the SE measurement charges the bytes the seam writes.
_ASSOC_CHUNK = store_layout.ASSOCIATION_SEQUENCE_CHUNK
#: Cells one `se_fit_batches` batch aims to carry. The batch holds the variant
#: indices, the source and round-tripped frequencies, the gathered baseline and
#: the Analysis indices -- about 30 bytes a cell -- so 2**24 is roughly a
#: 500 MiB working set, whatever the plane's total cell count (issue #228).
DEFAULT_SE_FIT_CELL_BUDGET = 1 << 24
#: Cells one `flush` region writes at a time, as a *floor*.  The region holds
#: the four source planes, the codes it encodes them to and the frequencies it
#: decodes back -- measured by the #249 artifact at 89.5 bytes a cell, so 2**22
#: is roughly a 0.37 GB working set whatever the component's cell count (issue
#: #228).  The Ragged sequence planes are written one **shard** at a time even
#: when that is larger (issue #249), because a write covering part of a shard is
#: a read-modify-write of the whole shard; see `RaggedCSRWriter._flat_regions`.
DEFAULT_FLUSH_REGION_CELLS = 1 << 22


def sequence_region_step(total: int, region_cells: int) -> int:
    """The write step for a Ragged sequence plane: whole shards, at least one (#249).

    A write covering part of a shard is a read-modify-write of the whole shard,
    so writing a 50,000,000-element shard once per 4,194,304-cell region would
    decode and re-encode it about twelve times.  The step is therefore a whole
    number of shards: `region_cells` is rounded **up** to the next whole shard
    (never lowered below one), so a caller asking for a larger working set keeps
    it and no region can end inside a shard.  A module-level function so
    `benchmarks/measure_write_amplification.py` can reproduce the pre-#249 step
    on the same code path; production never calls it with a different one.
    """
    shard = int(
        store_layout.shard_layout(
            ArrayRole.ASSOCIATION_SEQUENCE,
            (total,),
            inner_chunk=(store_layout.ASSOCIATION_SEQUENCE_CHUNK,),
        )[0]
    )
    shards_per_region = max(1, -(-max(1, int(region_cells)) // shard))
    return shards_per_region * shard


def analyses_spanning(
    offsets: np.ndarray, lo: int, hi: int, n_analyses: int
) -> Iterator[int]:
    """Each segment of the CSR `offsets` (of `n_analyses` segments) holding a cell of the
    flat range `[lo, hi)`, in order. The writer's regions read by it, and splice gathers
    the kept segments of an output shard by it (#521)."""
    first = int(np.searchsorted(offsets, lo, side="right")) - 1
    for analysis in range(max(first, 0), n_analyses):
        start, stop = int(offsets[analysis]), int(offsets[analysis + 1])
        if start >= hi:
            return
        if min(hi, stop) > max(lo, start):
            yield analysis



def write_sample_size_plane(
    root: Any,
    offsets: np.ndarray,
    codes: Mapping[int, np.ndarray],
    *,
    region_cells: int = DEFAULT_FLUSH_REGION_CELLS,
) -> None:
    """Write a sequence's `n` plane (ADR 0067, ADR 0117) into the Ragged group ``root``:
    one `uint32` code per association, by CSR position.

    ``offsets`` are the sequence's CSR offsets, one segment per Analysis. ``codes`` holds,
    by `analysis_index`, a segment's codes (`encode_sample_sizes` of its whole N), in its
    segment's order; every other Analysis's cells hold the missing code, which compresses
    to almost nothing. The one writer of the plane: a build's or a completion's flush
    (`RaggedCSRWriter.write_n_plane`), and a repair writing a built release's N in place,
    call it alike. A segment of another length, of anything but `uint32` codes, or
    holding the code 0, which is no sample size (ADR 0067), or an Analysis the offsets do
    not hold, is refused before the plane is created. The plane is written whole
    sequence shards at a time (`sequence_region_step`), so no shard is written twice. A
    by-variant copy (ADR 0060) is the caller's to rebuild after it, from the plane.
    """
    bounds = np.asarray(offsets, dtype=np.int64)
    n_analyses = len(bounds) - 1
    for analysis, segment in codes.items():
        _require_segment_codes(bounds, analysis, segment)
    total = int(bounds[-1])
    plane = create_sample_size_plane(root, total)
    step = sequence_region_step(total, region_cells)
    for lo in range(0, total, step):
        hi = min(lo + step, total)
        plane[lo:hi] = _segment_codes(bounds, codes, lo, hi, n_analyses)


def create_sample_size_plane(root: Any, total: int) -> Any:
    """The empty `n` plane of a sequence of ``total`` associations in the Ragged group
    ``root``, as `write_sample_size_plane` makes it: a splice carrying N in windows across
    workers (`splice.sample_size.splice_plane`) creates it so, and writes the same codes into it."""
    return store_arrays.create_array(
        root, "n", ArrayRole.ASSOCIATION_SEQUENCE, shape=(int(total),), dtype=np.uint32,
        compressor=_COMPRESSOR, overwrite=True,
    )


def refuse_unsized_codes(analysis: int, codes: np.ndarray) -> None:
    """Refuse a run of an Analysis's stored `n` codes holding 0, which is no sample size
    (ADR 0067), as `write_sample_size_plane` refuses its segment."""
    if bool(np.any(codes == 0)):
        raise ValueError(
            f"analysis_index {analysis}'s n codes hold 0, which is no sample size (ADR 0067)"
        )


def _require_segment_codes(bounds: np.ndarray, analysis: int, segment: np.ndarray) -> None:
    """Refuse one Analysis's `n` codes unless the offsets hold the Analysis and the codes
    are its segment's, one valid `uint32` code a cell."""
    n_analyses = len(bounds) - 1
    if not 0 <= analysis < n_analyses:
        raise ValueError(
            f"n codes for analysis_index {analysis}, which a sequence of {n_analyses} "
            "Analyses does not hold"
        )
    held = int(bounds[analysis + 1] - bounds[analysis])
    if len(segment) != held:
        raise ValueError(
            f"analysis_index {analysis}'s segment holds {held} association(s) but "
            f"{len(segment)} n code(s); an N out of step would sit under another variant"
        )
    if segment.dtype != np.uint32:
        raise ValueError(
            f"analysis_index {analysis}'s n codes are {segment.dtype}, not the uint32 codes "
            "encode_sample_sizes makes of whole counts; a float N would be cast, not coded"
        )
    refuse_unsized_codes(analysis, segment)


def _segment_codes(
    bounds: np.ndarray, codes: Mapping[int, np.ndarray], lo: int, hi: int, n_analyses: int
) -> np.ndarray:
    """The `n` codes of flat cells `[lo, hi)`: each segment's given codes, missing for one
    given none."""
    out = np.full(hi - lo, N_MISSING, dtype=np.uint32)
    for analysis in analyses_spanning(bounds, lo, hi, n_analyses):
        segment = codes.get(analysis)
        if segment is None:
            continue
        start, stop = int(bounds[analysis]), int(bounds[analysis + 1])
        head, tail = max(lo, start), min(hi, stop)
        out[head - lo:tail - lo] = segment[head - start:tail - start]
    return out

@dataclass(frozen=True, eq=False)
class ReferenceCompletion:
    """What makes a writer's sequence a Reference-Completed one (issue #424).

    Given once, when the writer is made, so no part of it can be set without
    the rest: every cell not flagged imputed was decoded from the source Store,
    so its SE is carried exactly (#301); `eaf_reference` is the panel's
    frequency per variant, which an imputed cell reads (ADR 0037 §4), or None
    when the panel declares none; the SEs above `float16`'s range are logged in
    one line naming every Analysis (`analysis_ids`, under `where`) as the write
    begins, rather than an Analysis at a time as a build logs them; and the
    component is written `REFERENCE_COMPLETED`.
    """

    analysis_ids: tuple[str, ...]
    eaf_reference: np.ndarray | None
    where: str

    @property
    def state(self) -> CompletionState:
        return CompletionState.REFERENCE_COMPLETED


def _float32_cells(
    z: np.ndarray, se: np.ndarray, eaf: np.ndarray | None, n_rows: int
) -> CellValues:
    """One Analysis's statistics as float32, with an all-NaN frequency for none."""
    frequencies = (
        np.full(n_rows, np.nan, dtype=np.float32)
        if eaf is None
        else np.asarray(eaf, dtype=np.float32)
    )
    return CellValues(
        np.asarray(z, dtype=np.float32), np.asarray(se, dtype=np.float32), frequencies
    )


def _judged_codes(codes: np.ndarray, where: str) -> np.ndarray:
    """`r2_pred` codes as a writer holds them: `uint8`, and no code 0 (spec §15.1)."""
    if codes.dtype != np.uint8:
        raise TypeError(f"{where}: r2_pred codes are uint8, not {codes.dtype}")
    dropped = dropped_codes(codes)
    if dropped.any():
        raise ValueError(
            f"{where}: {int(dropped.sum()):,} cell(s) carry r2_pred code {R2_DROPPED}; a fill "
            "whose score codes to it is dropped, never stored (spec §15.1)"
        )
    return codes


def _sorted_variant_indices(variant_index: np.ndarray) -> np.ndarray:
    """One Analysis's variant indices, refused unless ascending.

    Every builder sorts an Analysis's associations by variant_index before
    adding them (build_besd, build_ssf, Hybrid's `overflow_spills._assemble_overflow_column`
    and completion's `_remapped_analysis_arrays` all argsort). The variant-
    side queries rely on it: `lookup` and the Hybrid overflow lookup
    binary-search each Analysis's segment instead of scanning the store
    (#252). An unsorted segment would make those searches return a
    plausible, wrong row, so it is refused here rather than assumed.
    """
    vi = np.asarray(variant_index, dtype=np.int32)
    if vi.size > 1 and bool(np.any(vi[1:] < vi[:-1])):
        offset = int(np.argmax(vi[1:] < vi[:-1])) + 1
        raise ValueError(
            "an Analysis's associations must be sorted ascending by variant_index "
            f"(decrease at offset {offset}); the variant-side queries binary-search "
            "each Analysis's CSR segment and cannot be correct on unsorted rows (#252)"
        )
    return vi


_SPILLED_OFFSETS = "offsets.npy"
_SPILLED_AXIS = "n_variants.npy"
_SPILLED_OUT_OF_RANGE = "se_out_of_range.npy"
#: Cells of a spilled plane read at a time.
_SPILL_BAND_CELLS = 1 << 24


def _spilled_dtype(name: str) -> np.dtype:
    """What the plane ``name`` is held and spilled as: each plane's cells are 4 bytes."""
    return np.dtype(np.int32 if name == "variant_index" else np.float32)


def mapped_plane(directory: Path, name: str, total: int, *, writable: bool = False) -> np.ndarray:
    """The plane ``name`` `RaggedCSRWriter.spill` wrote to ``directory``, mapped; refused
    unless it holds ``total`` cells."""
    dtype = _spilled_dtype(name)
    path = directory / f"{name}.bin"
    if path.stat().st_size != total * dtype.itemsize:
        raise ValueError(f"{path}: {path.stat().st_size} bytes, not {total} cells of {dtype}")
    if total == 0:  # an empty file cannot be mapped
        return np.empty(0, dtype=dtype)
    # A plain array over the map: slicing a memmap makes another, which costs more.
    return np.asarray(np.memmap(path, dtype=dtype, mode="r+" if writable else "r"))


def remap_spilled_variants(directory: Path, variant_of: np.ndarray, n_variants: int) -> None:
    """Rewrite a spill's variant indices, in place, as the rows of an axis of ``n_variants``:
    ``variant_of[i]`` is where the spill's variant ``i`` is on it. It must ascend, so each
    Analysis's cells stay sorted by variant (#252)."""
    if len(variant_of) > 1 and not bool(np.all(np.diff(variant_of) > 0)):
        raise ValueError(f"{directory}: its variants do not keep their order on the new axis")
    if len(variant_of) and not (0 <= int(variant_of[0]) and int(variant_of[-1]) < n_variants):
        raise ValueError(f"{directory}: a variant is at no row of an axis of {n_variants}")
    total = int(np.load(directory / _SPILLED_OFFSETS)[-1])
    if int(np.load(directory / _SPILLED_AXIS)) != len(variant_of):
        raise ValueError(f"{directory}: its cells are on another axis than {len(variant_of)} rows")
    plane = mapped_plane(directory, "variant_index", total, writable=True)
    for lo in range(0, total, _SPILL_BAND_CELLS):
        plane[lo : lo + _SPILL_BAND_CELLS] = variant_of[plane[lo : lo + _SPILL_BAND_CELLS]]
    np.save(directory / _SPILLED_AXIS, np.int64(n_variants))


class RaggedCSRWriter:
    """Accumulate per-analysis associations and flush to zarr CSR arrays.

    The store's plan (ADR 0037) is passed to `flush`, not to the constructor,
    because deciding it needs the frequencies this writer is still being fed:
    a build calls `eaf_measurements()` once everything is in, runs
    `StoreEncoding.decide()` once, and flushes with the answer.

    The writer also holds the one per-variant EAF baseline derived from the
    cells it has been fed (issue #230), because every phase that codes or fits
    a cell needs it: a Hybrid build asks for it first in the joint SE fit's
    Analysis-aligned batches, again in that fit's chunk-aligned measurement
    batches, and again in the CSR flush.
    """

    def __init__(
        self,
        n_variants: int,
        completion: ReferenceCompletion | None = None,
        *,
        carried: bool = False,
    ) -> None:
        self._n_variants = int(n_variants)
        #: A Reference Completion's sequence, or `None` for a build's.
        self._completion = completion
        #: Whether every cell not flagged imputed was decoded from a source Store, so
        #: must decode to exactly its value (#301, #390): a Reference Completion's, and
        #: a Hybrid completion's Overflow rebuild (``carried``), which is no completion
        #: of its own but re-encodes only observed cells.
        self._carried = completion is not None or carried
        self._variant_indices: list[np.ndarray] = []
        self._zscores: list[np.ndarray] = []
        self._ses: list[np.ndarray] = []
        self._eafs: list[np.ndarray] = []
        #: Each Analysis's `n` codes, or `None` for one given no sample size.
        #: Held lazily: a build that supplies none -- every SSF build, every
        #: Hybrid Overflow -- must not pay four bytes a cell for a plane it
        #: will never write (ADR 0067).
        self._ns: list[np.ndarray | None] = []
        #: Each Analysis's imputed flags, or `None` for one given none: held
        #: lazily, like `n`, so a build -- whose every cell is observed -- pays
        #: nothing for the plane only a Reference Completion writes (issue #424).
        self._imputed: list[np.ndarray | None] = []
        #: Each Analysis's `r2_pred` codes, or `None` for one given none: a 0.4.0
        #: completion's score plane in the imputed mask's place (epic #556, spec §15.1),
        #: held lazily as `imputed` is. A writer holds one kind of mask, never both.
        self._r2_codes: list[np.ndarray | None] = []
        #: The mask the sequence carries, `r2_pred` or `imputed`, recorded when the first
        #: Analysis given one is held (`_hold`); None while none has been.
        self._mask_kind: str | None = None
        #: Per Analysis, how many of its associations `storable` left out for
        #: an SE above `float16`'s range (issue #338), and how many of those
        #: were a completion's imputed cells.
        self._se_out_of_range: list[int] = []
        self._imputed_out_of_range: list[int] = []
        self._offsets: list[int] = [0]
        #: The baseline this writer has already derived, or `None` before the
        #: first ask. `None` can only mean "not derived": a derivation under a
        #: residual plan always returns an array, so it is never the answer.
        self._derived_baseline: np.ndarray | None = None
        #: The group `write_eaf_plane` created and the plan it wrote it under,
        #: or `None` before it has. The joint SE fit and its byte measurement
        #: open a decoded view of the `eaf` plane from these, so neither
        #: re-encodes a cell the write already encoded (issue #232).
        self._eaf_root: Any = None
        self._eaf_encoding: StoreEncoding | None = None
        self._eaf_view: RaggedEafPlane | None = None

    def add_analysis(
        self,
        variant_index: np.ndarray,
        z: np.ndarray,
        se: np.ndarray,
        eaf: np.ndarray | None = None,
        n: np.ndarray | None = None,
        *,
        phenotype_sd: PhenotypeSd,
        imputed: np.ndarray | None = None,
        r2_code: np.ndarray | None = None,
        where: str | None = None,
    ) -> None:
        """Append one analysis. Arrays must be parallel and the same length.

        Its associations are judged whole first (`storable`), each SE divided by
        `phenotype_sd`, which has no default (ADR 0084): one Association
        Admission would not admit refuses the build, named by `where` (the
        builder and the Analysis; this writer's Analysis index by default),
        and an SE above `float16`'s range is logged. The writer then holds
        what `storable` returns: the rows it stores, with their values, and
        so a row it does not store leaves its frequency and its N behind.

        `eaf` is optional (ADR 0036): an Analysis whose source reports no
        frequency passes None and contributes all-NaN, so the flat array stays
        aligned with `z`/`se` whatever mix of Analyses a build spans. If *no*
        Analysis supplies one, `flush` writes no `eaf` array at all and the
        store looks exactly as it did before EAF existed.

        `n` is the per-association sample size, NaN where it is unknown (ADR
        0067). It is encoded as it arrives, so a malformed N fails at the
        Analysis that carries it; the plane is written only when the plan
        declares one.

        `imputed`, a completion's 0/1 mask, or `r2_code`, a 0.4.0 one's `r2_pred` codes
        (`_held_codes`), is judged with the cells and written as its plane. A
        completion's out-of-range SEs are logged once, at the write (`ReferenceCompletion`).

        Every array must be as long as every other one, checked here before
        anything is cast, judged or stored: an array of another length would
        otherwise be broadcast to `z`'s cells -- one value stored under three
        variants -- or indexed with a mask of the wrong length (issue #364).
        """
        where = where or f"the Ragged writer, analysis_index {self.n_analyses}"
        arrays = (("variant_index", variant_index), ("z", z), ("se", se), ("eaf", eaf), ("n", n))
        require_parallel((*arrays, ("imputed", imputed), ("r2_code", r2_code)), where=where)
        imputed, codes = self._held_codes(imputed, r2_code, where)
        vi = _sorted_variant_indices(variant_index)
        # Judged as handed over, so a missing marker is judged before a cast
        # could make it canonical; then held as float32 and quantised once, by
        # the codec, at flush -- never pre-rounded into a stored dtype here.
        kept = storable(
            CellValues(np.asarray(z), np.asarray(se), eaf, imputed=imputed), 0, 1, where=where,
            phenotype_sd=phenotype_sd,
        )
        self._se_out_of_range.append(int(np.sum(kept.se_out_of_range)))
        self._imputed_out_of_range.append(int(np.sum(kept.imputed_out_of_range)))
        if self._completion is None:
            log_se_out_of_range(kept.se_out_of_range, where=where)
        self._hold(vi, kept, n, flagged=imputed is not None, codes=codes)

    def _held_codes(
        self, imputed: np.ndarray | None, r2_code: np.ndarray | None, where: str
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """One Analysis's imputed flags and its `r2_pred` codes (spec §15.1), judged.

        A cell is imputed where its code is not `R2_NONE`. A code of 0 is refused, since
        completion drops such a fill, and so is a writer given both kinds of mask: its
        sequence carries one."""
        offered = ((R2_PRED, r2_code), ("imputed", imputed))
        given = [kind for kind, mask in offered if mask is not None]
        if len(given) == 2 or (given and self._mask_kind not in (None, given[0])):
            raise ValueError(
                f"{where}: a sequence carries one imputed mask, `imputed` or `r2_pred`; "
                "this writer was given both"
            )
        if r2_code is None:
            return imputed, None
        codes = _judged_codes(np.asarray(r2_code), where)
        return imputed_from_codes(codes), codes

    @property
    def se_out_of_range(self) -> np.ndarray:
        """Per Analysis added, the associations left out for an SE above `float16`'s
        range: what `analyses.tsv` records as `n_missing_se_out_of_range` (issue #338)."""
        return np.asarray(self._se_out_of_range, dtype=np.int64)

    def counted(self, analyses: list[Analysis]) -> list[Analysis]:
        """`analyses`, one per Analysis added, with the count this writer left out."""
        return with_se_out_of_range(analyses, self.se_out_of_range)

    @property
    def imputed_out_of_range(self) -> np.ndarray:
        """Per Analysis added, how many of `se_out_of_range` were flagged imputed."""
        return np.asarray(self._imputed_out_of_range, dtype=np.int64)

    def _hold(
        self, vi: np.ndarray, kept: Storable, n: np.ndarray | None, *, flagged: bool,
        codes: np.ndarray | None = None,
    ) -> None:
        """Hold one Analysis as `storable` returned it: the rows it stores, with
        their values, so a row it does not store leaves its frequency, its N and
        its imputed flag behind."""
        rows = kept.stored
        cells = _float32_cells(kept.cells.z, kept.cells.se, kept.cells.eaf, len(vi))
        self._variant_indices.append(vi[rows])
        self._zscores.append(np.asarray(cells.z)[rows])
        self._ses.append(np.asarray(cells.se)[rows])
        self._eafs.append(np.asarray(cells.eaf)[rows])
        self._ns.append(None if n is None else encode_sample_sizes(np.asarray(n)[rows]))
        self._imputed.append(
            np.asarray(kept.cells.imputed, dtype=np.uint8)[rows]
            if flagged and codes is None else None
        )
        self._r2_codes.append(None if codes is None else codes[rows])
        if codes is not None or flagged:
            # Recorded here, once the Analysis is held, so a refused append records none.
            self._mask_kind = R2_PRED if codes is not None else "imputed"
        self._offsets.append(self._offsets[-1] + int(np.count_nonzero(rows)))
        # A baseline is a median over every cell at its variant, so a new cell
        # can move one: a held baseline must never outlive the cells it came
        # from. Only `add_analysis` changes those cells.
        self._derived_baseline = None

    @property
    def n_analyses(self) -> int:
        return len(self._offsets) - 1

    @property
    def n_associations(self) -> int:
        return self._offsets[-1]


    def _flat(self) -> tuple[np.ndarray, np.ndarray]:
        """The concatenated `(variant_index, eaf)` this writer holds."""
        if self.n_associations == 0:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)
        return (
            np.concatenate(self._variant_indices).astype(np.int32),
            np.concatenate(self._eafs).astype(np.float32),
        )

    def eaf_measurements(self) -> EafMeasurements:
        """What the encoding tree needs to know about this component's EAF.

        Measured, not inferred from the layout: a Ragged manifest can span one
        cohort or twenty, and a store built on the assumption that it spanned
        one would clip silently against a range chosen for the wrong data
        (ADR 0037 §2).
        """
        variant_index, eaf = self._flat()
        return measure_eaf(variant_index, eaf, n_variants=self._n_variants)

    def se_measurements(self, encoding: StoreEncoding) -> SeMeasurements:
        """Fit SE against the EAF values this plan will actually decode."""
        cells = self.se_fit_inputs(encoding)
        return fit_se(
            cells.se_values,
            cells.eaf_values,
            cells.analysis_indices,
            n_analyses=self.n_analyses,
            compressor=_COMPRESSOR,
            chunks=_ASSOC_CHUNK,
        )[1]

    def se_fit_batches(
        self, *, cell_budget: int = DEFAULT_SE_FIT_CELL_BUDGET
    ) -> Iterator[OverflowCells]:
        """The plane's cells, in Analysis-aligned batches.

        The frequencies are read back from the written `eaf` plane -- exactly
        what a query decodes -- rather than re-encoded from the source values,
        so this pass derives no round trip the byte measurement derives again
        (issue #232). Concatenated, the batches are the plane's cells in flat
        order.

        Batches never split an Analysis. The fit these feed accumulates
        `numpy.bincount` sufficient statistics per Analysis, so an Analysis
        confined to one batch has its sums added in the order the whole-array
        pass would have added them -- which is what keeps the coefficients
        bit-for-bit identical rather than merely close (issue #228). An
        Analysis larger than the budget is its own batch: the budget bounds the
        working set, and the plane's largest Analysis is the floor it cannot go
        below.
        """
        for first, last in self._analysis_batches(max(1, int(cell_budget))):
            lo, hi = self._offsets[first], self._offsets[last]
            if hi == lo:
                continue
            se = np.concatenate(self._ses[first:last]).astype(np.float32)
            yield OverflowCells(
                se_values=se,
                eaf_values=self._decoded_eaf(lo, hi),
                analysis_indices=np.repeat(
                    np.arange(first, last, dtype=np.int64),
                    np.diff(np.asarray(self._offsets[first : last + 1], dtype=np.int64)),
                ),
                n_analyses=self.n_analyses,
            )

    def se_fit_chunk_batches(
        self,
        multiple: int,
        *,
        cell_budget: int = DEFAULT_SE_FIT_CELL_BUDGET,
    ) -> Iterator[OverflowCells]:
        """The same cells, in batches whose lengths are multiples of `multiple`.

        What the byte measurement needs rather than what the fit needs: it
        charges each candidate chunk by chunk and pads only the plane's final
        edge chunk (#158), so a batch that ended anywhere but a chunk boundary
        would have its own edge padded and change the selected range. Batches
        here therefore cut on flat position, crossing Analyses freely -- the
        measurement groups by the Analysis index carried per cell, not by the
        batch it arrived in. The frequencies are read back from the `eaf`
        plane, as in `se_fit_batches` (issue #232).
        """
        total = self.n_associations
        if total == 0:
            return
        offsets = np.asarray(self._offsets, dtype=np.int64)
        step = max(1, cell_budget // max(1, multiple)) * max(1, multiple)
        for lo in range(0, total, step):
            hi = min(lo + step, total)
            batch = self._gather_flat(offsets, lo, hi)
            if batch is not None:
                yield batch

    def _gather_flat(self, offsets: np.ndarray, lo: int, hi: int) -> OverflowCells | None:
        """One flat cell range `[lo, hi)`, gathered across the Analyses it spans."""
        errors: list[np.ndarray] = []
        analyses: list[np.ndarray] = []
        for analysis in self._analyses_spanning(offsets, lo, hi):
            start = int(offsets[analysis])
            head, tail = max(lo, start) - start, min(hi, int(offsets[analysis + 1])) - start
            errors.append(self._ses[analysis][head:tail])
            analyses.append(np.full(tail - head, analysis, dtype=np.int64))
        if not errors:
            return None
        return OverflowCells(
            se_values=np.concatenate(errors).astype(np.float32),
            eaf_values=self._decoded_eaf(lo, hi),
            analysis_indices=np.concatenate(analyses),
            n_analyses=self.n_analyses,
        )

    def _decoded_eaf(self, lo: int, hi: int) -> np.ndarray:
        """The frequencies a reader decodes for flat cells `[lo, hi)`.

        Read from the plane `write_eaf_plane` wrote -- the same array, exception
        table and per-variant baseline a query reads -- so the joint SE fit and
        its byte measurement derive each cell's round trip once, at the write,
        rather than each re-encoding the source values (issue #232). Reading a
        region at a time keeps the footprint the batch's, not the plane's. The
        view is opened on the first ask, so a caller that only writes (a
        standalone Ragged `flush`) never pays to open one.
        """
        if self._eaf_view is None:
            if self._eaf_root is None or self._eaf_encoding is None:
                raise RuntimeError(
                    "the SE fit reads frequencies back from the written eaf plane; call "
                    "write_eaf_plane before se_fit_batches or se_fit_chunk_batches"
                )
            self._eaf_view = RaggedEafPlane.open(self._eaf_root, self._eaf_encoding)
        return self._eaf_view.slice(lo, hi)

    def se_fit_source(
        self, *, cell_budget: int = DEFAULT_SE_FIT_CELL_BUDGET
    ) -> OverflowCellBatches:
        """This component's cells as a source the joint SE optimiser can stream.

        Both batchings the optimiser needs, from one writer: Analysis-aligned
        for the fit's per-Analysis sums, chunk-aligned for the byte measurement
        (issue #228). Both read their frequencies back from the `eaf` plane
        `write_eaf_plane` wrote (issue #232).
        """
        return OverflowCellBatches(
            n_analyses=self.n_analyses,
            analysis_batches=lambda: self.se_fit_batches(cell_budget=cell_budget),
            chunk_batches=lambda multiple: self.se_fit_chunk_batches(
                multiple, cell_budget=cell_budget
            ),
        )

    def _analysis_batches(self, cell_budget: int) -> Iterator[tuple[int, int]]:
        """Half-open Analysis ranges whose cells stay within `cell_budget`."""
        first = 0
        for analysis in range(self.n_analyses):
            spans = self._offsets[analysis + 1] - self._offsets[first]
            if spans > cell_budget and analysis > first:
                yield first, analysis
                first = analysis
        if first < self.n_analyses:
            yield first, self.n_analyses

    def _derive_eaf_baseline(self, n_workers: int = 1) -> np.ndarray:
        """One pass over the per-Analysis runs, bounded in cells (issue #226)."""
        return eaf_baseline_from_sorted_runs(
            self._variant_indices, self._eafs, self._n_variants, n_workers=n_workers
        )

    def derive_eaf_baseline(self, n_workers: int) -> np.ndarray:
        """The one held baseline (`_eaf_baseline`), derived across ``n_workers``, as many as
        a quarter of `MemAvailable` holds a block for."""
        if self._derived_baseline is None:
            self._derived_baseline = self._derive_eaf_baseline(pool_workers(
                n_workers, _BASELINE_BYTES_PER_CELL * DEFAULT_BASELINE_CELL_BUDGET,
                what="EAF baselines", unit="block of variants",
                units=-(-self.n_associations // DEFAULT_BASELINE_CELL_BUDGET),
                result_bytes=8 * self._n_variants,
            ))
        return self._derived_baseline

    @property
    def n_variants(self) -> int:
        """The length of the axis the cells are on."""
        return self._n_variants

    @property
    def offsets(self) -> np.ndarray:
        """The sequence's CSR offsets so far."""
        return np.asarray(self._offsets, dtype=np.int64)

    def held(
        self, offsets: np.ndarray, lo: int, hi: int, *planes: str
    ) -> tuple[np.ndarray, ...]:
        """Flat cells ``[lo, hi)`` of each of ``planes`` (`variant_index`, `z`, `se`, `eaf`) as
        held, before any is coded, and no other plane read; ``offsets`` is `offsets`, which
        a caller reading many ranges asks for once."""
        runs, spans = self._spilled_planes(), list(self._analyses_spanning(offsets, lo, hi))
        cut = [slice(max(lo - int(offsets[a]), 0), hi - int(offsets[a])) for a in spans]
        if not spans:  # Analyses with no association: nothing to join, each plane still typed
            return tuple(np.empty(0, _spilled_dtype(name)) for name in planes)
        return tuple(
            np.concatenate([runs[name][a][within] for a, within in zip(spans, cut, strict=True)])
            for name in planes
        )

    def analyses_of(self, offsets: np.ndarray, lo: int, hi: int) -> np.ndarray:
        """The Analysis each of flat cells ``[lo, hi)`` belongs to."""
        return self._region_analysis_indices(offsets, lo, hi)

    def spill(self, directory: Path) -> None:
        """Write every Analysis held to ``directory``, a plane a file, for `adopt_spill` to read in
        another process."""
        self._require_spillable()
        np.save(directory / _SPILLED_OFFSETS, self.offsets)
        np.save(directory / _SPILLED_OUT_OF_RANGE, self.se_out_of_range)
        np.save(directory / _SPILLED_AXIS, np.int64(self._n_variants))
        for name, runs in self._spilled_planes().items():
            with (directory / f"{name}.bin").open("wb") as handle:
                for run in runs:
                    run.tofile(handle)

    def _require_spillable(self) -> None:
        """A writer given an N or a mask has more than `spill` writes: refused, as is a cell
        off the axis."""
        if self._mask_kind is not None or any(n is not None for n in self._ns):
            raise ValueError("a spill holds no sample sizes and no imputed mask")
        # Each run ascends (`_sorted_variant_indices`), so its ends bound it.
        for run in self._variant_indices:
            if len(run) and not (0 <= int(run[0]) and int(run[-1]) < self._n_variants):
                raise ValueError(f"a cell is at no variant of this axis of {self._n_variants}")

    def adopt_spill(self, directory: Path) -> None:
        """Append every Analysis `spill` wrote to ``directory``, in its order. Their cells
        were judged as `add_analysis` held them; they stay on disk, mapped, so what a writer
        of many spills holds in memory is a view an Analysis, not its cells (#644)."""
        # `add_analysis` and `spill` held each index to its order and its axis, and a remap keeps
        # both, so which axis they are on is all there is to ask: not another pass of the plane.
        if int(np.load(directory / _SPILLED_AXIS)) != self._n_variants:
            raise ValueError(f"{directory}: its cells are not on this axis of {self._n_variants}")
        offsets = np.load(directory / _SPILLED_OFFSETS)
        n_analyses, total = len(offsets) - 1, int(offsets[-1])
        for name, runs in self._spilled_planes().items():
            plane = mapped_plane(directory, name, total)
            runs.extend(plane[a:b] for a, b in pairwise(offsets.tolist()))
        nothing: list[np.ndarray | None] = [None] * n_analyses
        for lazily_held in (self._ns, self._imputed, self._r2_codes):
            lazily_held.extend(nothing)
        self._se_out_of_range.extend(np.load(directory / _SPILLED_OUT_OF_RANGE).tolist())
        self._imputed_out_of_range.extend([0] * n_analyses)
        self._offsets.extend((offsets[1:] + self._offsets[-1]).tolist())
        self._derived_baseline = None

    def _spilled_planes(self) -> dict[str, list[np.ndarray]]:
        return {
            "variant_index": self._variant_indices, "z": self._zscores,
            "se": self._ses, "eaf": self._eafs,
        }

    def _eaf_baseline(self, encoding: StoreEncoding) -> np.ndarray | None:
        """The per-variant Effect Allele Frequency Baseline, or None.

        From the per-Analysis runs rather than the concatenation: every column
        was sorted by variant index before it was added, and the bounded path
        keeps a billion-cell Overflow inside memory (issue #226).

        Derived once and held for the writer's remaining life (issue #230).
        The baseline is a function of the cells alone, and a Hybrid build asks
        for it over the same cells three times -- the fit's Analysis-aligned
        batches, the measurement's chunk-aligned batches and the flush -- so
        deriving it per ask walks a 15-billion-cell Overflow twice more than it
        needs to. What is held is one `float32` per variant, not per cell, and
        each pass already held its own copy for that pass's duration, so the
        reuse removes the passes and not a byte of peak.
        """
        if not encoding.eaf.is_residual:
            return None
        if self._derived_baseline is None:
            self._derived_baseline = self._derive_eaf_baseline()
        return self._derived_baseline

    def se_fit_inputs(self, encoding: StoreEncoding) -> OverflowCells:
        """Named `(se, decoded_eaf, analysis_index)` for a shared plan.

        The frequencies are what a reader decodes, not the source's: the SE
        model has to predict from what is stored (ADR 0037). SE is round-tripped
        as `float16`, since its model is what these cells are about to fit.
        """
        vi, eaf = self._flat()
        z, se = (
            (np.concatenate(values).astype(np.float32) for values in (self._zscores, self._ses))
            if self.n_associations
            else (np.empty(0, dtype=np.float32) for _ in range(2))
        )
        offsets = np.asarray(self._offsets, dtype=np.int64)
        ai = np.searchsorted(offsets[1:], np.arange(len(se)), side="right")
        codec = AssociationCodec(
            encoding.with_se(SeEncoding("float16")), eaf_baseline=self._eaf_baseline(encoding)
        )
        back = codec.round_trip(
            CellValues(z, se, eaf),
            Placement.sequence(0, vi, ai, self.n_analyses),
            where="the Ragged writer's SE fit",
        )
        return OverflowCells(
            se_values=se,
            eaf_values=back.eaf,
            analysis_indices=ai,
            n_analyses=self.n_analyses,
        )

    def _plane(self, root: Any, name: str, total: int, dtype: Any) -> Any:
        """An empty plane at full length, to be filled region by region; `r2_pred`'s
        fill value is `R2_NONE`, so a cell never written reads as holding no score."""
        fill: dict[str, Any] = {"fill_value": R2_NONE} if name == R2_PRED else {}
        return store_arrays.create_array(
            root,
            name,
            ArrayRole.ASSOCIATION_SEQUENCE,
            shape=(total,),
            dtype=dtype,
            compressor=_COMPRESSOR,
            overwrite=True,
            **fill,
        )

    def _flat_regions(self, total: int, region_cells: int) -> Iterator[tuple[int, int]]:
        """Half-open flat cell ranges covering the component, in plane order.

        Ascending, because the z overflow and both exception tables are keyed on
        global flat position and appended as they are encountered: visiting the
        regions in order is what keeps their rows in the order a single pass
        over the whole plane would have produced.

        The step is a whole number of Ragged sequence **shards**, at least one.  A
        write that covers part of a shard is a read-modify-write of the whole
        shard, so writing a 50,000,000-element shard once per 4,194,304-cell region
        would decode and re-encode it about twelve times -- silent write
        amplification that the tiny pilots cannot show (#249).  `region_cells` is
        therefore rounded up to a whole shard, never lowered, so a caller asking
        for a larger working set keeps it and no region ends inside a shard; a
        sequence shorter than one shard is still written in one region, exactly as
        before.
        """
        step = sequence_region_step(total, region_cells)
        for lo in range(0, total, step):
            yield lo, min(lo + step, total)

    def _gather_region(
        self, offsets: np.ndarray, lo: int, hi: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """The four source planes for flat cells `[lo, hi)`, across the
        Analyses that range spans."""
        indices: list[np.ndarray] = []
        scores: list[np.ndarray] = []
        errors: list[np.ndarray] = []
        frequencies: list[np.ndarray] = []
        for analysis in self._analyses_spanning(offsets, lo, hi):
            start = int(offsets[analysis])
            head, tail = max(lo, start) - start, min(hi, int(offsets[analysis + 1])) - start
            indices.append(self._variant_indices[analysis][head:tail])
            scores.append(self._zscores[analysis][head:tail])
            errors.append(self._ses[analysis][head:tail])
            frequencies.append(self._eafs[analysis][head:tail])
        if not indices:
            empty = np.empty(0, dtype=np.float32)
            return np.empty(0, dtype=np.int32), empty, empty, empty
        return (
            np.concatenate(indices).astype(np.int32),
            np.concatenate(scores).astype(np.float32),
            np.concatenate(errors).astype(np.float32),
            np.concatenate(frequencies).astype(np.float32),
        )

    def _analyses_spanning(self, offsets: np.ndarray, lo: int, hi: int) -> Iterator[int]:
        """Each Analysis contributing a cell to flat range `[lo, hi)`."""
        return analyses_spanning(offsets, lo, hi, self.n_analyses)

    def _region_analysis_indices(self, offsets: np.ndarray, lo: int, hi: int) -> np.ndarray:
        """The Analysis each cell of flat range `[lo, hi)` belongs to."""
        parts = [
            np.full(
                min(hi, int(offsets[analysis + 1])) - max(lo, int(offsets[analysis])),
                analysis,
                dtype=np.int64,
            )
            for analysis in self._analyses_spanning(offsets, lo, hi)
        ]
        return np.concatenate(parts) if parts else np.empty(0, dtype=np.int64)

    def _write_se_streamed(
        self,
        root: Any,
        codec: StoreCodec,
        encoding: StoreEncoding,
        offsets: np.ndarray,
        se_coefficients: np.ndarray | None,
        total: int,
        region_cells: int,
        exact_se: bool = False,
    ) -> SeExceptionCounts | None:
        """Encode `se` against the EAF plane just written, region by region.

        The residual has to predict from the frequencies a reader will get back,
        so this runs after the `eaf` plane is written and decodes what it wrote --
        a region at a time, read back from the plane rather than kept from the
        encode (issue #228). A Hybrid build supplies `se_coefficients` because
        both components share one fit; a Ragged build has only itself to fit
        against; a Reference Completion supplies its source's (issue #301).
        Returns each Analysis's exception counts under a residual plan.

        ``exact_se`` writes the held `float32` SEs beside a `float16` plane as
        `se_exact`: an Increment of a release whose `se` is `int8_residual` carries
        them for splice to code (ADR 0112 §3, #522).
        """
        plane = self._plane(root, "se", total, encoding.se.dtype)
        if not encoding.se.is_residual:
            exact = self._plane(root, SE_EXACT, total, "float32") if exact_se else None
            for lo, hi in self._flat_regions(total, region_cells):
                held = self._gather_region(offsets, lo, hi)[2]
                plane[lo:hi] = codec.float16_se(held)
                if exact is not None:
                    exact[lo:hi] = np.asarray(held, dtype=np.float32)
            return None
        coefficients = (
            se_coefficients
            if se_coefficients is not None
            else self._fit_own_coefficients(root, encoding, offsets, total)
        )
        exceptions = SeExceptionBuilder()
        counts = self._encode_residual_regions(
            root, plane, codec, encoding, offsets, coefficients, exceptions, region_cells
        )
        write_se_coefficients(root, coefficients, compressor=_COMPRESSOR)
        write_exact_table(
            exceptions.table(), root, compressor=_COMPRESSOR, role=ArrayRole.RAGGED_EXCEPTION_TABLE
        )
        return counts

    def _encode_residual_regions(
        self,
        root: Any,
        plane: Any,
        codec: StoreCodec,
        encoding: StoreEncoding,
        offsets: np.ndarray,
        coefficients: np.ndarray,
        exceptions: SeExceptionBuilder,
        region_cells: int,
    ) -> SeExceptionCounts:
        """Residual-code each region's SEs into `plane`, counting as they go.

        The frequency each cell is coded against is the one a reader decodes
        for it: the panel's on an imputed cell, read through the `imputed` plane
        and `eaf_reference` (ADR 0037 §4). In a completion every cell not flagged
        imputed was decoded from the source Store, so its SE is coded to decode
        to exactly its value, as an exact exception where no code does (#301).
        """
        mask = self._mask_plane
        decoded = RaggedEafPlane.open(
            root, encoding, imputed=root[mask] if mask is not None else None,
            scored=mask == R2_PRED,
        )
        counts = SeExceptionCounts.zeros(self.n_analyses)
        carried = self._carries_observed
        for lo, hi in self._flat_regions(self.n_associations, region_cells):
            analyses = self._region_analysis_indices(offsets, lo, hi)
            imputed = self._gather_imputed(offsets, lo, hi)
            codes = codec.encode_se(
                self._gather_region(offsets, lo, hi)[2],
                eaf=decoded.slice(lo, hi),
                analysis_index=analyses,
                coefficients=coefficients,
                positions=positions_flat(lo),
                exceptions=exceptions,
                exact=imputed == 0 if carried else None,
            )
            plane[lo:hi] = codes
            counts.add(codes, analyses, imputed)
        return counts

    def _fit_own_coefficients(
        self, root: Any, encoding: StoreEncoding, offsets: np.ndarray, total: int
    ) -> np.ndarray:
        """Fit this component alone, for a Ragged build with no shared plan.

        Still whole-plane: a standalone Ragged store is the size of one cohort,
        not of a Hybrid's Overflow, and the Hybrid builder never reaches here
        because its joint fit supplies the coefficients (issue #228).
        """
        errors = (
            np.concatenate(self._ses).astype(np.float32) if total else np.empty(0, dtype=np.float32)
        )
        return fit_se(
            errors,
            RaggedEafPlane.open(root, encoding).slice(0, total),
            np.searchsorted(offsets[1:], np.arange(total), side="right"),
            n_analyses=self.n_analyses,
            compressor=_COMPRESSOR,
            chunks=_ASSOC_CHUNK,
        )[0]

    def _flush_baseline(
        self, encoding: StoreEncoding, eaf_baseline: np.ndarray | None
    ) -> np.ndarray | None:
        """The per-variant baseline the written `eaf` plane is coded against.

        None when the plan has no residual to code. A supplied `eaf_baseline`
        wins: Reference Completion carries its source's baselines across a
        variant remap, because recomputing them from the decoded frequencies
        would move every baseline by up to half a step and re-quantise every
        cell against it (ADR 0037 §2). Otherwise this is the writer's one held
        derivation (issue #230).
        """
        if not encoding.eaf.is_residual:
            return None
        if eaf_baseline is not None:
            return np.asarray(eaf_baseline, dtype=np.float32)
        return self._eaf_baseline(encoding)

    def _write_frequency_regions(
        self,
        root: Any,
        codec: StoreCodec,
        encoding: StoreEncoding,
        offsets_arr: np.ndarray,
        baseline: np.ndarray | None,
        region_cells: int,
    ) -> None:
        """Write `variant_index`, `z` and `eaf` region by region, in flat order.

        A CSR cell's flat position is its ordinal in the concatenated arrays,
        which is what its overflow and exception entries are keyed on, so
        `positions_flat(lo)` supplies it per region and both tables come out in
        the order a single pass over the whole plane would have appended them.
        """
        total = self.n_associations
        variant_index = self._plane(root, "variant_index", total, np.int32)
        z_plane = self._plane(root, "z", total, codec.z_dtype)
        eaf_plane = (
            None if encoding.eaf.is_absent else self._plane(root, "eaf", total, codec.eaf_dtype)
        )
        z_overflow = ZOverflowBuilder()
        eaf_exceptions = EafExceptionBuilder()
        carried = self._carries_observed
        for lo, hi in self._flat_regions(total, region_cells):
            indices, scores, _errors, frequencies = self._gather_region(offsets_arr, lo, hi)
            variant_index[lo:hi] = indices
            z_plane[lo:hi] = codec.encode_z(
                scores, positions=positions_flat(lo), overflow=z_overflow
            )
            if eaf_plane is not None:
                eaf_plane[lo:hi] = codec.encode_eaf(
                    frequencies,
                    baseline=None if baseline is None else baseline[indices],
                    positions=positions_flat(lo),
                    exceptions=eaf_exceptions,
                    exact=self._gather_imputed(offsets_arr, lo, hi) == 0 if carried else None,
                )
        write_exact_table(z_overflow.table(), root, role=ArrayRole.RAGGED_EXCEPTION_TABLE)
        if encoding.eaf.is_residual:
            assert baseline is not None
            write_eaf_baseline(
                root, baseline, compressor=_COMPRESSOR, role=ArrayRole.RAGGED_PER_VARIANT
            )
            write_exact_table(eaf_exceptions.table(), root, role=ArrayRole.RAGGED_EXCEPTION_TABLE)

    def write_eaf_plane(
        self,
        store_path: str | Path,
        encoding: StoreEncoding,
        *,
        eaf_baseline: np.ndarray | None = None,
        region_cells: int = DEFAULT_FLUSH_REGION_CELLS,
    ) -> None:
        """Create the component's zarr group and write its frequency half.

        The `eaf` plane's encoding is decided before the joint SE fit runs, so
        the plane is written here, ahead of the fit, and both the fit and its
        byte measurement read the frequencies back from it instead of each
        re-encoding every cell (issue #232). This creates the group, exactly
        once; `flush_se` adds the SE half to the group this leaves rather than
        replacing it, and a group with only this half carries no
        `completion_state` for a later phase to mistake for a finished
        component.

        Written a region of cells at a time rather than from concatenated
        planes, so the footprint is bounded by the region and not the
        component's cell count: on OGS-00011's 15,078,327,210 Overflow cells the
        concatenating write cost a measured 72.9 bytes a cell, or 1.10 TB (issue
        #228).  Each region is a whole Ragged sequence shard (issue #249), so
        each shard is written exactly once; on the 50,000,000-element shard that
        is roughly 3.68 GiB (79.0 bytes a cell, the #249 re-run artifact),
        against 0.37 GB (89.5 bytes a cell) for the pre-#249 4,194,304-cell
        region.  What is stored is unchanged -- each plane's codes are a per-cell
        function of its value, keyed on global flat position (`positions_flat(lo)`
        per region).
        `eaf_baseline` lets Reference Completion carry its source's baselines
        across a variant remap; see `_flush_baseline`. A completion's
        `eaf_reference` and `imputed` plane are written here, before the SE half
        decodes through them, and its out-of-range SEs are logged first.
        """
        self._log_completion_out_of_range()
        out = Path(store_path) / RAGGED_ZARR_PATH
        root = store_arrays.open_group_for_write(out, "w")
        offsets_arr = np.asarray(self._offsets, dtype=np.int64)
        codec = StoreCodec(encoding)
        baseline = self._flush_baseline(encoding, eaf_baseline)
        store_arrays.create_array(
            root,
            "offsets",
            ArrayRole.ASSOCIATION_OFFSETS,
            data=offsets_arr,
            dtype=np.int64,
            compressor=_COMPRESSOR,
        )
        self._write_completion_planes(root, offsets_arr, region_cells)
        self._write_frequency_regions(root, codec, encoding, offsets_arr, baseline, region_cells)
        # Held so the joint SE fit and its byte measurement read these cells
        # back rather than re-encoding them (issue #232). The decoded view is
        # opened lazily, on the first ask, so a write-only caller never opens
        # one.
        self._eaf_root = root
        self._eaf_encoding = encoding
        self._eaf_view = None

    def flush_se(
        self,
        store_path: str | Path,
        encoding: StoreEncoding,
        *,
        se_coefficients: np.ndarray | None = None,
        region_cells: int = DEFAULT_FLUSH_REGION_CELLS,
        exact_se: bool = False,
    ) -> SeExceptionCounts | None:
        """Add the SE half to the group `write_eaf_plane` created; with ``exact_se``,
        its exact SEs too (`_write_se_streamed`).

        The residual has to predict from the frequencies a reader will get
        back, so this encodes against the `eaf` plane already written rather
        than re-encoding the source values (ADR 0037, issue #228). The
        completion marker is written last, and `write_eaf_plane` deliberately
        does not write it: a group carrying only the frequency half is one a
        failed build left, not a finished component (issue #232).

        A Reference Completion's writer carries its observed SEs (see
        `_encode_residual_regions`) and is marked completed; it reads the
        returned exception counts, and a build ignores them.
        """
        if exact_se and encoding.se.is_residual:
            raise ValueError(
                "exact_se keeps an Increment's exact SEs beside a float16 se plane; this plan "
                "is int8_residual, whose exceptions are exact already")
        out = Path(store_path) / RAGGED_ZARR_PATH
        root = store_arrays.open_group_for_write(out, "a")
        offsets_arr = np.asarray(self._offsets, dtype=np.int64)
        codec = StoreCodec(encoding)
        counts = self._write_se_streamed(
            root, codec, encoding, offsets_arr, se_coefficients, self.n_associations,
            region_cells, exact_se,
        )
        self._mark_written(root)
        return counts

    def _mark_written(self, root: Any) -> None:
        """The attributes that say the component is whole, written last: a group
        without them is one a failed write left (issue #232)."""
        root.attrs["layout"] = "ragged"
        state = (
            CompletionState.OBSERVED_ONLY if self._completion is None else self._completion.state
        )
        root.attrs["completion_state"] = state.value
        root.attrs["n_analyses"] = self.n_analyses
        root.attrs["n_associations"] = self.n_associations

    def flush(
        self,
        store_path: str | Path,
        encoding: StoreEncoding,
        *,
        eaf_baseline: np.ndarray | None = None,
        se_coefficients: np.ndarray | None = None,
        region_cells: int = DEFAULT_FLUSH_REGION_CELLS,
        exact_se: bool = False,
    ) -> SeExceptionCounts | None:
        """Write the whole CSR: the frequency half, the `n` plane, then the SE half
        (with ``exact_se``, `se_exact` too: `_write_se_streamed`).

        One call for callers that hold every cell already -- the standalone
        Ragged builders and Reference Completion's overflow rebuild -- for whom
        splitting the write in two buys nothing. A Hybrid build calls the two
        halves itself, because its joint SE fit sits between them (issue #232),
        and never carries `n` (ADR 0067). `n` sits before the SE half because
        that half writes the completion marker, which must come last.

        A Ragged Reference Completion writes its completed sequence through
        `flush_regions` instead, a region at a time across workers (#321); the
        overflow rebuild here is a Hybrid completion's remap of the Overflow's
        observed cells, with no `ReferenceCompletion`.
        """
        self.write_eaf_plane(
            store_path, encoding, eaf_baseline=eaf_baseline, region_cells=region_cells
        )
        self.write_n_plane(store_path, encoding, region_cells=region_cells)
        return self.flush_se(
            store_path, encoding, se_coefficients=se_coefficients, region_cells=region_cells,
            exact_se=exact_se,
        )

    def flush_regions(
        self,
        store_path: str | Path,
        encoding: StoreEncoding,
        *,
        eaf_baseline: np.ndarray | None = None,
        se_coefficients: np.ndarray | None = None,
        n_workers: int = 1,
        region_cells: int = DEFAULT_FLUSH_REGION_CELLS,
        exact_se: bool = False,
    ) -> SeExceptionCounts | None:
        """Write the whole CSR a region at a time, each region whole, across
        ``n_workers`` (#321): what `flush` writes, for a writer whose SE model is
        given (a Reference Completion's, issue #301, or a Hybrid completion's Overflow
        rebuild, #599) or whose plan is `float16`; with ``exact_se``, `se_exact` as
        `flush` writes it.

        A region is whole sequence shards (`_flat_regions`), so a forked worker
        writes every plane of its own region and no other worker touches those
        shards. It codes its cells once, through `AssociationCodec`: z, then
        EAF, then SE against the EAF a reader decodes, the panel's on an
        imputed cell -- the frequency `flush_se` reads back from the written
        plane. The parent takes the regions' side-table entries and exception
        counts in region order and writes each table once. A plan whose SE
        model this writer must fit itself needs the whole frequency plane
        first, so it is refused here and written by `flush`.
        """
        if encoding.se.is_residual and se_coefficients is None:
            raise ValueError(
                "flush_regions codes SE against a given model; a writer that fits its own "
                "is written by flush"
            )
        if exact_se and encoding.se.is_residual:
            raise ValueError(
                "exact_se keeps an Increment's exact SEs beside a float16 se plane; this plan "
                "is int8_residual, whose exceptions are exact already")
        self._log_completion_out_of_range()
        root = store_arrays.open_group_for_write(Path(store_path) / RAGGED_ZARR_PATH, "w")
        offsets = np.asarray(self._offsets, dtype=np.int64)
        store_arrays.create_array(
            root, "offsets", ArrayRole.ASSOCIATION_OFFSETS, data=offsets, dtype=np.int64,
            compressor=_COMPRESSOR,
        )
        plan = self._region_plan(
            root, encoding, offsets, eaf_baseline, se_coefficients, exact_se=exact_se
        )
        tables = _RegionTables(SeExceptionCounts.zeros(self.n_analyses))
        regions = list(self._flat_regions(self.n_associations, region_cells))
        workers = _region_workers(n_workers, regions, self.n_analyses)
        for (lo, _hi), outcome in zip(
            regions,
            ordered_map(_write_region, regions, workers, shared=plan),
            strict=True,
        ):
            if outcome.lo != lo:
                raise RuntimeError(f"region {outcome.lo} arrived where region {lo} belongs")
            tables.add(outcome)
        self.write_n_plane(store_path, encoding, region_cells=region_cells)
        return self._finish_regions(root, encoding, plan, tables, se_coefficients)

    def _region_plan(
        self,
        root: Any,
        encoding: StoreEncoding,
        offsets: np.ndarray,
        eaf_baseline: np.ndarray | None,
        se_coefficients: np.ndarray | None,
        *,
        exact_se: bool = False,
    ) -> _RegionPlan:
        """Every plane, created empty at full length, and what each region reads."""
        total = self.n_associations
        codec = StoreCodec(encoding)
        reference = None if self._completion is None else self._completion.eaf_reference
        if reference is not None:
            write_eaf_reference(
                root, reference, compressor=_COMPRESSOR, role=ArrayRole.RAGGED_PER_VARIANT
            )
        planes = self._region_planes(encoding, codec)
        if exact_se:
            planes[SE_EXACT] = np.float32
        for name, dtype in planes.items():
            self._plane(root, name, total, dtype)
        baseline = self._flush_baseline(encoding, eaf_baseline)
        return _RegionPlan(
            writer=self,
            root=root,
            offsets=offsets,
            planes=tuple(planes),
            codec=AssociationCodec(
                encoding,
                eaf_baseline=baseline,
                eaf_reference=reference,
                se_coefficients=se_coefficients,
            ),
            baseline=baseline,
            carried=self._carries_observed,
        )

    def _region_planes(self, encoding: StoreEncoding, codec: StoreCodec) -> dict[str, Any]:
        """The planes a region writes, by name, with dtypes: as `flush` writes them,
        `imputed` only when an Analysis was given flags. The `n` plane is not one: the
        one plane writer writes it after the regions (`write_n_plane`)."""
        planes: dict[str, Any] = {"variant_index": np.int32, "z": codec.z_dtype}
        if not encoding.eaf.is_absent:
            planes["eaf"] = codec.eaf_dtype
        if self._mask_plane is not None:
            planes[self._mask_plane] = np.uint8
        planes["se"] = encoding.se.dtype
        return planes

    def _finish_regions(
        self,
        root: Any,
        encoding: StoreEncoding,
        plan: _RegionPlan,
        tables: _RegionTables,
        se_coefficients: np.ndarray | None,
    ) -> SeExceptionCounts | None:
        """The side tables and per-variant arrays, then the attributes that mark
        the component written, last."""
        write_exact_table(
            table_end_to_end(ZOverflowTable, tables.z_overflow),
            root,
            role=ArrayRole.RAGGED_EXCEPTION_TABLE,
        )
        if encoding.eaf.is_residual:
            assert plan.baseline is not None
            write_eaf_baseline(
                root, plan.baseline, compressor=_COMPRESSOR, role=ArrayRole.RAGGED_PER_VARIANT
            )
            write_exact_table(
                table_end_to_end(EafExceptionTable, tables.eaf_exceptions),
                root,
                role=ArrayRole.RAGGED_EXCEPTION_TABLE,
            )
        counts = None
        if encoding.se.is_residual:
            assert se_coefficients is not None
            write_se_coefficients(root, se_coefficients, compressor=_COMPRESSOR)
            write_exact_table(
                table_end_to_end(SeExceptionTable, tables.se_exceptions),
                root,
                compressor=_COMPRESSOR,
                role=ArrayRole.RAGGED_EXCEPTION_TABLE,
            )
            counts = tables.counts
        self._mark_written(root)
        return counts

    def write_n_plane(
        self, store_path: str | Path, encoding: StoreEncoding, *,
        region_cells: int = DEFAULT_FLUSH_REGION_CELLS,
    ) -> None:
        """The per-association sample-size plane, when the plan declares one, through the
        one plane writer (`write_sample_size_plane`): what `flush` and `flush_regions`
        write, and what a Hybrid build calls between the CSR's frequency half and its SE
        half.

        A writer holding sample sizes for a plan that declares none would drop
        them silently, so that is refused; a plan declaring a plane for a writer
        given none writes it all-missing, which is what such a build holds.
        """
        holds_n = any(codes is not None for codes in self._ns)
        if encoding.n is None:
            if holds_n:
                raise ValueError(
                    "this writer holds per-association sample sizes but the plan declares "
                    "no n plane; flushing would drop them (ADR 0067)"
                )
            return
        root = store_arrays.open_group_for_write(Path(store_path) / RAGGED_ZARR_PATH, "a")
        write_sample_size_plane(
            root,
            np.asarray(self._offsets, dtype=np.int64),
            {index: codes for index, codes in enumerate(self._ns) if codes is not None},
            region_cells=region_cells,
        )

    def _log_completion_out_of_range(self) -> None:
        """A completion's SEs above `float16`'s range, in one line naming each
        Analysis (spec §15); a build logged its own as each Analysis arrived."""
        if self._completion is None:
            return
        names = self._completion.analysis_ids
        if len(names) != self.n_analyses:
            raise ValueError(
                f"{self._completion.where}: {len(names):,} Analysis ids name a sequence of "
                f"{self.n_analyses:,} Analyses"
            )
        log_se_out_of_range(
            np.asarray(self._se_out_of_range, dtype=np.int64), names, where=self._completion.where
        )

    @property
    def _carries_observed(self) -> bool:
        """A completion's observed cells keep the value their source decodes to, as an
        exact exception where no code reaches it (#301, #390)."""
        return self._carried

    @property
    def _mask_plane(self) -> str | None:
        """The imputed mask this writer's sequence carries: `r2_pred` when an Analysis
        was given codes, `imputed` when one was given flags, else none."""
        return self._mask_kind

    def _gather_imputed(self, offsets: np.ndarray, lo: int, hi: int) -> np.ndarray:
        """The imputed flags for flat cells `[lo, hi)`; 0 for an Analysis given none.
        A scored sequence's flags are the one imputed predicate's (`imputed_from_codes`)."""
        if self._mask_plane == R2_PRED:
            return imputed_from_codes(self._gather_r2(offsets, lo, hi))
        return self._gather_held(self._imputed, offsets, lo, hi, 0, np.uint8)

    def _gather_r2(self, offsets: np.ndarray, lo: int, hi: int) -> np.ndarray:
        """The `r2_pred` codes for flat cells `[lo, hi)`; `R2_NONE` for an Analysis
        given none."""
        return self._gather_held(self._r2_codes, offsets, lo, hi, R2_NONE, np.uint8)

    def _gather_mask(self, offsets: np.ndarray, lo: int, hi: int) -> np.ndarray:
        """The stored mask plane's values for flat cells `[lo, hi)`: codes or flags."""
        if self._mask_plane == R2_PRED:
            return self._gather_r2(offsets, lo, hi)
        return self._gather_imputed(offsets, lo, hi)

    def _gather_held(
        self,
        held: list[np.ndarray | None],
        offsets: np.ndarray,
        lo: int,
        hi: int,
        absent: int,
        dtype: Any,
    ) -> np.ndarray:
        """A lazily held per-Analysis plane for flat cells `[lo, hi)`, `absent`
        for each Analysis that was given none."""
        parts: list[np.ndarray] = []
        for analysis in self._analyses_spanning(offsets, lo, hi):
            start = int(offsets[analysis])
            head, tail = max(lo, start) - start, min(hi, int(offsets[analysis + 1])) - start
            values = held[analysis]
            parts.append(
                np.full(tail - head, absent, dtype=dtype) if values is None else values[head:tail]
            )
        return np.concatenate(parts) if parts else np.empty(0, dtype=dtype)

    def _write_completion_planes(self, root: Any, offsets: np.ndarray, region_cells: int) -> None:
        """What only a Reference Completion writes (issue #424): the imputed
        mask, when any Analysis was given one, and the panel's frequency per
        variant, which an imputed cell reads (ADR 0037 §4). A build's component
        has neither, as before."""
        reference = None if self._completion is None else self._completion.eaf_reference
        if reference is not None:
            write_eaf_reference(
                root, reference, compressor=_COMPRESSOR, role=ArrayRole.RAGGED_PER_VARIANT
            )
        mask = self._mask_plane
        if mask is None:
            return
        total = self.n_associations
        plane = self._plane(root, mask, total, np.uint8)
        for lo, hi in self._flat_regions(total, region_cells):
            plane[lo:hi] = self._gather_mask(offsets, lo, hi)


#: What one region's worker holds a cell, beside the fork's floor
#: (`FORK_FLOOR_BYTES`, which `pool_workers` adds). Measured on the OGS-00006
#: 100-Analysis subset, a region worker held 5.15 GB private for a 50 M-cell
#: region and 0.55 GB for a 5.3 M-cell one: 103 bytes a cell, with next to
#: nothing fixed (#321). Rounded up by a sixth.
_REGION_BYTES_PER_CELL = 120
#: What one baseline block's worker holds a cell, at its peak (`_fill_median_logits`): its
#: index and logit, gathered, filtered and sorted, and the sort's order.
_BASELINE_BYTES_PER_CELL = 64
#: What the parent holds of one region's result until it takes it: the
#: region's four per-Analysis counts, and its table entries
#: (`EXCEPTION_CELLS_PER_RESULT_BYTE`).
_REGION_RESULT_BYTES_PER_ANALYSIS = 32


def _region_workers(n_workers: int, regions: list[tuple[int, int]], n_analyses: int) -> int:
    """The flush's worker count: no more than it has regions, and as many as a
    quarter of `MemAvailable` holds beside the parent, one region a worker
    (`pool_workers`, as every completion write pool is sized)."""
    if len(regions) <= 1:
        return 1
    largest = max(hi - lo for lo, hi in regions)
    return pool_workers(
        n_workers,
        _REGION_BYTES_PER_CELL * largest,
        what="CSR flush",
        unit=f"region of up to {largest:,} cells",
        units=len(regions),
        result_bytes=_REGION_RESULT_BYTES_PER_ANALYSIS * n_analyses
        + largest // EXCEPTION_CELLS_PER_RESULT_BYTE,
    )


@dataclass(frozen=True)
class _RegionPlan:
    """What every region of `RaggedCSRWriter.flush_regions` reads -- the writer
    and its held Analyses among it -- inherited by the forked workers, never
    pickled."""

    writer: RaggedCSRWriter
    root: Any
    offsets: np.ndarray
    planes: tuple[str, ...]
    codec: AssociationCodec
    baseline: np.ndarray | None
    #: Whether a cell not flagged imputed is carried from another Store, and
    #: so must decode to exactly its value (issue #301).
    carried: bool


@dataclass(frozen=True)
class _RegionOutcome:
    """One region's side-table entries and its SE codes' counts, per Analysis."""

    lo: int
    tables: SideTables
    se_counts: SeExceptionCounts


@dataclass
class _RegionTables:
    """The regions' side-table entries and counts, gathered in region order: each
    region's entries are a run, laid end to end they are the tables
    (`table_end_to_end`), never sorted into place."""

    counts: SeExceptionCounts
    z_overflow: list[ZOverflowTable] = field(default_factory=list)
    eaf_exceptions: list[EafExceptionTable] = field(default_factory=list)
    se_exceptions: list[SeExceptionTable] = field(default_factory=list)

    def add(self, outcome: _RegionOutcome) -> None:
        self.z_overflow.append(outcome.tables.z_overflow)
        self.eaf_exceptions.append(outcome.tables.eaf_exceptions)
        self.se_exceptions.append(outcome.tables.se_exceptions)
        self.counts.merge(outcome.se_counts)


def _write_region(plan: _RegionPlan, region: tuple[int, int]) -> _RegionOutcome:
    """Code and write every plane of flat cells ``[lo, hi)``; runs in a worker."""
    lo, hi = region
    writer, offsets = plan.writer, plan.offsets
    indices, scores, errors, frequencies = writer._gather_region(offsets, lo, hi)
    analyses = writer._region_analysis_indices(offsets, lo, hi)
    imputed = writer._gather_imputed(offsets, lo, hi)
    encoded = plan.codec.encode(
        CellValues(
            scores, errors, frequencies if "eaf" in plan.planes else None, imputed=imputed
        ),
        Placement.sequence(lo, indices, analyses, writer.n_analyses),
        where=f"the Ragged writer, cells {lo:,} to {hi:,}",
        carried=imputed == 0 if plan.carried else None,
    )
    written = {
        "variant_index": indices,
        "z": encoded.z,
        "eaf": encoded.eaf,
        "imputed": imputed,
        R2_PRED: writer._gather_r2(offsets, lo, hi) if R2_PRED in plan.planes else None,
        "se": encoded.se,
        SE_EXACT: np.asarray(errors, dtype=np.float32),
    }
    for name in plan.planes:
        plan.root[name][lo:hi] = written[name]
    counts = SeExceptionCounts.zeros(writer.n_analyses)
    if plan.codec.plan.se.is_residual:
        counts.add(encoded.se, analyses, imputed)
    return _RegionOutcome(lo, encoded.tables, counts)


