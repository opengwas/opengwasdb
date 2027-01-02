"""How a component stores associations: what it may hold, and how it encodes them.

`storable` is the one judgement a writer makes before any plane is written:
every cell must be one Association Admission would admit (ADR 0072), judged by
Admission's own check, every missing marker must be the canonical NaN (spec
§15), and an association whose SE is above the largest a `float16` plane holds
is not stored, in z and SE together, and is counted per Analysis (issue #338,
ADR 0068). Admission guarantees the first for every source row, so a cell that
breaks it here was produced after admission -- a completion fill, a merged
pass, a re-encode -- and the write is refused. A writer writes what `storable`
returns, never the cells it was handed.

`AssociationCodec` encodes a batch under one component's plan, in the one
order the planes allow: `storable`, then z, then EAF against each cell's
variant baseline, then SE against the EAF a reader will decode for the cell
(the panel's on an imputed one). `Placement` says where the batch sits, so the
baseline, the SE model and the side tables are each looked up by the right
index; `round_trip` is what a reader would read back, without a write.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any, NamedTuple

import numpy as np

from opengwasdb.encoding.codec import (
    SE_FLOAT16_MAX,
    EafExceptionBuilder,
    SeExceptionBuilder,
    SideTables,
    StoreCodec,
    ZOverflowBuilder,
    require_parallel,
    se_above_bound,
)
from opengwasdb.encoding.sd_units import PhenotypeSd
from opengwasdb.store.arrays import SE_COEFFICIENTS
from opengwasdb.store_reader.encoding.codec import (
    EAF_BASELINE,
    EAF_REFERENCE,
    PositionSource,
    positions_flat,
    positions_pairs,
    positions_row_band,
)
from opengwasdb.store_reader.encoding.plan import StoreEncoding

log = logging.getLogger(__name__)

__all__ = [
    "SE_FLOAT16_MAX",
    "AssociationCodec",
    "CellValues",
    "Decoded",
    "Encoded",
    "Placement",
    "PhenotypeSd",
    "Storable",
    "log_se_out_of_range",
    "require_parallel",
    "storable",
]

#: Cells `storable` checks at a time, so a Dense band costs window-sized masks.
_WINDOW = 1 << 22


@dataclass(frozen=True)
class CellValues:
    """A batch of association cells' statistics, before they are encoded.

    Parallel arrays of one shape, a column, a cell list or a row band. NaN is
    missing in `z` and `se`, and absent in `eaf`; an SE of `+inf` is a value.
    `eaf` is None when the batch carries no frequency plane, and `imputed`
    (the 0/1 mask) when every present cell is observed.
    """

    z: np.ndarray
    se: np.ndarray
    eaf: np.ndarray | None = None
    imputed: np.ndarray | None = None


class Decoded(NamedTuple):
    """What a reader decodes for a batch: NaN where a statistic is missing and
    where no frequency is held, and the panel's frequency on an imputed cell."""

    z: np.ndarray
    se: np.ndarray
    eaf: np.ndarray


@dataclass(frozen=True)
class Storable:
    """What a Store holds of a batch, and what the batch counted.

    A writer writes this, never the batch it was handed. A grid writes
    `cells`, where an association the Store does not keep is missing, with no
    frequency and no imputed flag. A writer of association rows (a CSR, a
    spill) keeps the rows `stored` names, with `cells`' values, and a writer
    that holds frequencies apart from z and SE drops them where `stored` is
    False. An association is not stored when its SE exceeds `SE_FLOAT16_MAX`
    (issue #338); every other cell is stored, unchanged.
    """

    cells: CellValues
    stored: np.ndarray
    #: Per Analysis, how many associations were not stored because their SE
    #: exceeds `SE_FLOAT16_MAX`, `+inf` included: the cells `stored` leaves out.
    se_out_of_range: np.ndarray
    #: Per Analysis, how many of those were flagged imputed: a completion's
    #: fills, where the rest are cells it carried from its source.
    imputed_out_of_range: np.ndarray


def storable(
    cells: CellValues, analyses: np.ndarray | int, n_analyses: int, *, where: str,
    phenotype_sd: PhenotypeSd,
) -> Storable:
    """What a Store holds of `cells`, whose Analysis indices are `analyses`.

    `analyses` broadcasts against the cells' shape: one Analysis's index for a
    column, one per cell for a cell list, one per column for a row band.
    `where` names the writer, for the refusal. Pure: the plan plays no part, so
    a writer calls it before the SE plan exists.

    The cells returned hold each SE divided by its Analysis's `phenotype_sd`,
    the one place a Store's SEs are standardised (ADR 0084): idempotent only
    under `PhenotypeSd.APPLIED`. Everything below judges the divided SE.

    An association whose SE exceeds `SE_FLOAT16_MAX` (65,504), `+inf` included,
    is not stored: its z, SE and frequency become NaN, its imputed flag 0, and
    `stored` is False there (issue #338, ADR 0068). Such an SE is almost
    certainly an error in its source, and no plane holds it as itself: a
    `float16` one would round it to 65,504 or `+inf` beside a finite z. The
    batch handed over is not edited; the cells returned are copies when any
    association is left out.

    Raises `opengwasdb.admission.NotAdmitted` when a cell is one Admission
    would not admit, by Admission's own check (`require_admitted`): one of z and
    SE missing, an infinite z, an SE not positive, an imputed flag that is not
    0/1 or sits on a missing cell. An SE of `+inf` is not refused: it is what a
    `float16` plane written before format 0.2.3 holds for an SE of 65,520 or
    more, so it is left out like any SE above the bound. It raises `NotAdmitted`
    too for a missing z or SE whose NaN is not the canonical marker (spec §15,
    ADR 0070), judged in the dtype the writer hands it: a `float16` plane would
    store that NaN as itself.
    """
    # Imported here: Admission's package imports the association readers, whose Ragged
    # adapter imports the writer that imports this module (an import cycle).
    from opengwasdb.admission.cells import require_admitted

    z, handed_se, imputed = _parallel(cells, where)
    owner = np.broadcast_to(np.asarray(analyses, dtype=np.int64), z.shape)
    se = phenotype_sd.standardised(handed_se, owner, n_analyses)
    if se is not handed_se:
        cells = replace(cells, se=se)
    over = np.zeros(n_analyses, dtype=np.int64)
    over_imputed = np.zeros(n_analyses, dtype=np.int64)
    stored = np.ones(z.shape, dtype=bool)
    for window in _windows(z.shape):
        at = _where(where, window, z.shape)
        imputed_w = None if imputed is None else imputed[window]
        require_admitted(z[window], se[window], imputed=imputed_w, where=at, narrowed_se=True)
        # The marker is judged as handed over: a divide could change its dtype.
        _refuse_odd_markers(z[window], handed_se[window], where=at)
        out = _out_of_range(se[window])
        if out.any():
            stored[window][out] = False
            over += _per_analysis(owner[window][out], n_analyses)
            over_imputed += _flagged_out(out, imputed_w, owner[window], n_analyses)
    kept = cells if stored.all() else _left_out(cells, ~stored)
    return Storable(
        cells=kept, stored=stored, se_out_of_range=over, imputed_out_of_range=over_imputed
    )


def _flagged_out(
    out: np.ndarray, imputed: np.ndarray | None, owner: np.ndarray, n_analyses: int
) -> np.ndarray:
    """Per Analysis, how many of the cells left out at `out` are flagged imputed."""
    if imputed is None:
        return np.zeros(n_analyses, dtype=np.int64)
    return _per_analysis(owner[out & (np.asarray(imputed) == 1)], n_analyses)


def _left_out(cells: CellValues, out: np.ndarray) -> CellValues:
    """`cells`, copied, with the associations at `out` missing: z, SE and
    frequency NaN (the canonical marker, spec §15), the imputed flag 0."""

    def blanked(values: Any, fill: float) -> np.ndarray:
        copy = np.array(values, copy=True)
        copy[out] = fill
        return copy

    return CellValues(
        blanked(cells.z, np.nan),
        blanked(cells.se, np.nan),
        None if cells.eaf is None else blanked(cells.eaf, np.nan),
        None if cells.imputed is None else blanked(cells.imputed, 0),
    )


def _refuse_odd_markers(z: np.ndarray, se: np.ndarray, *, where: str) -> None:
    """Refuse a missing z or SE whose NaN is not the canonical marker (spec §15).

    The presence rule's own test (`non_canonical`), so a writer refuses exactly
    the markers a reader and `validate` refuse.
    """
    from opengwasdb.admission.cells import NotAdmitted
    from opengwasdb.store_reader.associations.record import non_canonical

    odd = non_canonical(z) | non_canonical(se)
    if not odd.any():
        return
    first = tuple(int(axis[0]) for axis in np.nonzero(odd))
    raise NotAdmitted(
        f"{where}: cells no plane may hold (a missing marker other than the canonical "
        f"NaN: {int(odd.sum()):,}); first a missing marker other than the canonical NaN "
        f"at {first}"
    )


@dataclass(frozen=True)
class Placement:
    """Where a batch of cells sits in one component's planes.

    `rows` and `analyses` broadcast against the batch's shape; `positions` is
    each cell's flat position, which keys every side table (spec §6a).
    `per_cell` is what the batch must match one for one (issue #392): the
    indices that address a single cell each, named as the caller that built the
    placement names them. A grid's are not among them -- `band`'s rows and
    Analyses broadcast by design, so an array of theirs is not an accident.
    """

    #: Each cell's variant row: what gathers its EAF baseline and panel EAF.
    rows: np.ndarray
    #: Each cell's Analysis index: what gathers its SE model.
    analyses: np.ndarray
    positions: PositionSource
    n_analyses: int
    #: What the placement's own indices are called: `per_cell` pairs these names
    #: with `rows` and `analyses`, so only the naming is held here. Empty for
    #: `band`, whose rows and Analyses are a grid by design.
    names: tuple[str, ...] = ()

    @property
    def per_cell(self) -> tuple[tuple[str, np.ndarray], ...]:
        """The indices this placement addresses one cell per cell, named.

        Read from `rows` and `analyses` themselves rather than kept beside them:
        a placement rebuilt with `dataclasses.replace` must be judged against
        the arrays it now holds, not the ones it was built with (issue #392).
        """
        if not self.names:
            return ()
        return tuple(zip(self.names, (self.rows, self.analyses), strict=False))

    @classmethod
    def band(cls, r0: int, r1: int, n_analyses: int) -> Placement:
        """Rows `[r0:r1)` of a Dense grid, every Analysis: a `(r1 - r0, n_analyses)` batch."""
        return cls(
            rows=np.arange(r0, r1, dtype=np.int64)[:, None],
            analyses=np.arange(n_analyses, dtype=np.int64)[None, :],
            positions=positions_row_band(r0, n_analyses),
            n_analyses=n_analyses,
        )

    @classmethod
    def pairs(cls, rows: np.ndarray, cols: np.ndarray, n_analyses: int) -> Placement:
        """The Dense cells `(rows[i], cols[i])`, as `Cells.pairs` names them.

        Each row needs its column, so the two lists must be one length: refused
        here, before `positions_pairs` reaches numpy's unnamed broadcast error
        (issue #392).
        """
        rows, cols = np.asarray(rows, dtype=np.int64), np.asarray(cols, dtype=np.int64)
        require_parallel((("rows", rows), ("cols", cols)), where="Placement.pairs")
        return cls(
            rows,
            cols,
            positions_pairs(rows, cols, n_analyses),
            n_analyses,
            ("rows", "cols"),
        )

    @classmethod
    def sequence(
        cls,
        start: int,
        variant_index: np.ndarray,
        analysis_index: np.ndarray | int,
        n_analyses: int,
    ) -> Placement:
        """A run of an association sequence from flat position `start`.

        `analysis_index` is each cell's Analysis: one per cell, or the one
        Analysis the whole run belongs to, which broadcasts by design. An array
        that is not parallel to `variant_index` is refused, because the two
        describe the same cells (issue #392).
        """
        variants = np.asarray(variant_index, dtype=np.int64)
        analyses = np.asarray(analysis_index, dtype=np.int64)
        names: tuple[str, ...] = ("variant_index",)
        if analyses.ndim:
            require_parallel(
                (("variant_index", variants), ("analysis_index", analyses)),
                where="Placement.sequence",
            )
            names += ("analysis_index",)
        return cls(variants, analyses, positions_flat(start), n_analyses, names)


@dataclass(frozen=True)
class Encoded:
    """A batch's codes in the plan's dtypes, and the side-table entries it owes."""

    z: np.ndarray
    se: np.ndarray
    #: None when the batch carries no frequency plane.
    eaf: np.ndarray | None
    #: The imputed mask as stored, or None when the batch carries none.
    imputed: np.ndarray | None
    #: Exactly the batch's exceptional cells, keyed by `Placement.positions`.
    tables: SideTables
    storable: Storable


class AssociationCodec:
    """How one component stores associations under one plan (ADR 0037, spec §6a, §15).

    `eaf_baseline` and `eaf_reference` are per variant row of the component;
    `se_coefficients` is `(n_analyses, 2)`, needed by a residual SE plan only.
    A preliminary plan whose SE is still `float16` round-trips EAF before the
    SE model exists.
    """

    def __init__(
        self,
        plan: StoreEncoding,
        *,
        eaf_baseline: np.ndarray | None = None,
        eaf_reference: np.ndarray | None = None,
        se_coefficients: np.ndarray | None = None,
    ) -> None:
        self.plan = plan
        self._codec = StoreCodec(plan)
        self._baseline = _float32_or_none(eaf_baseline)
        self._reference = _float32_or_none(eaf_reference)
        self._coefficients = _float32_or_none(se_coefficients)

    @classmethod
    def of_component(cls, group: Any, plan: StoreEncoding) -> AssociationCodec:
        """The codec for a written component: its baseline, panel EAF and SE model."""

        def held(name: str) -> np.ndarray | None:
            return np.asarray(group[name][:], dtype=np.float32) if name in group else None

        return cls(
            plan,
            eaf_baseline=held(EAF_BASELINE),
            eaf_reference=held(EAF_REFERENCE),
            se_coefficients=held(SE_COEFFICIENTS) if plan.se.is_residual else None,
        )

    def encode(
        self,
        cells: CellValues,
        at: Placement,
        *,
        where: str,
        carried: np.ndarray | None = None,
    ) -> Encoded:
        """`storable`, then each plane's codes, in the order the planes allow.

        `cells` are what a Store holds -- a builder's grid `storable` has
        already standardised, or a completion's cells read from its source
        Store and its fills -- so their SEs are in SD Units already and are
        judged with `PhenotypeSd.APPLIED`: encoding never standardises (ADR 0084).

        `carried` marks cells decoded from another Store, whose SE and EAF must
        decode to exactly the value given: a completion's observed cells (issues
        #301, #390). Under a residual plan a carried cell whose code would decode
        to anything else is an exact exception.

        No I/O and deterministic. Raises `NotAdmitted` (`storable`),
        `EafBaselineError` (a residual EAF plan with no baseline), and
        `ValueError` for what the plan cannot hold: a frequency outside
        [0, 1], a frequency where the plan declares no EAF plane, or a
        residual SE with no model or no decoded frequency (issue #159). It
        raises `ValueError` too for a placement that does not address one cell
        per cell of the batch (issue #392).
        """
        require_parallel((*_cell_arrays(cells), *at.per_cell, ("carried", carried)), where=where)
        kept = storable(
            cells, at.analyses, at.n_analyses, where=where, phenotype_sd=PhenotypeSd.APPLIED
        )
        values = kept.cells
        z_overflow = ZOverflowBuilder()
        z = self._codec.encode_z(values.z, positions=at.positions, overflow=z_overflow)
        eaf_exceptions = EafExceptionBuilder()
        eaf = self._encode_eaf(values.eaf, at, eaf_exceptions, where, carried)
        se_exceptions = SeExceptionBuilder()
        se = self._encode_se(values, at, eaf, eaf_exceptions, se_exceptions, carried)
        imputed = None if values.imputed is None else np.asarray(values.imputed, dtype=np.uint8)
        tables = SideTables(z_overflow.table(), eaf_exceptions.table(), se_exceptions.table())
        return Encoded(z, se, eaf, imputed, tables, kept)

    def round_trip(self, cells: CellValues, at: Placement, *, where: str) -> Decoded:
        """What a reader decodes for `cells` once stored at `at`; nothing is written."""
        encoded = self.encode(cells, at, where=where)
        decoder = encoded.tables.decoder(self.plan)
        shape = np.shape(encoded.z)
        eaf = self._decoded_eaf(decoder, encoded.eaf, encoded.imputed, at, shape)
        if self.plan.se.is_residual:
            se = decoder.decode_se(
                encoded.se,
                eaf=eaf,
                analysis_index=np.broadcast_to(at.analyses, shape),
                coefficients=self._model(),
                positions=at.positions,
            )
        else:
            se = decoder.decode_se(
                encoded.se,
                eaf=eaf,
                analysis_index=np.zeros(shape, np.int64),
                coefficients=np.zeros((0, 2), np.float32),
            )
        return Decoded(decoder.decode_z(encoded.z, positions=at.positions), se, eaf)

    def round_trip_eaf(self, eaf: np.ndarray, at: Placement, *, where: str) -> np.ndarray:
        """`round_trip`'s frequencies alone, for a caller whose cells were judged already
        (`storable`) and that asks nothing of their `z`."""
        require_parallel((("eaf", eaf), *at.per_cell), where=where)
        exceptions = EafExceptionBuilder()
        codes = self._encode_eaf(eaf, at, exceptions, where)
        decoder = SideTables(
            ZOverflowBuilder().table(), exceptions.table(), SeExceptionBuilder().table()
        ).decoder(self.plan)
        return self._decoded_eaf(decoder, codes, None, at, np.shape(eaf))

    # ── the planes, in order ────────────────────────────────────────────────

    def _encode_eaf(
        self,
        eaf: np.ndarray | None,
        at: Placement,
        exceptions: EafExceptionBuilder,
        where: str,
        carried: np.ndarray | None = None,
    ) -> np.ndarray | None:
        if eaf is None:
            return None
        if self.plan.eaf.is_absent:
            held = int(np.count_nonzero(~np.isnan(np.asarray(eaf))))
            if held:
                raise ValueError(
                    f"{where}: {held:,} cell(s) carry a frequency, but the plan declares "
                    "no EAF plane to hold one"
                )
            return None
        return self._codec.encode_eaf(
            eaf,
            baseline=self._per_cell(self._baseline, at, np.shape(eaf)),
            positions=at.positions,
            exceptions=exceptions,
            exact=carried,
        )

    def _encode_se(
        self,
        values: CellValues,
        at: Placement,
        eaf_codes: np.ndarray | None,
        eaf_exceptions: EafExceptionBuilder,
        exceptions: SeExceptionBuilder,
        carried: np.ndarray | None = None,
    ) -> np.ndarray:
        shape = np.shape(values.se)
        if not self.plan.se.is_residual:
            return self._codec.encode_se(
                values.se,
                eaf=np.empty(shape, np.float32),
                analysis_index=np.zeros(shape, np.int64),
                coefficients=np.zeros((0, 2), np.float32),
            )
        decoder = StoreCodec(self.plan, eaf_exceptions=eaf_exceptions.table())
        imputed = None if values.imputed is None else np.asarray(values.imputed, dtype=np.uint8)
        eaf = self._decoded_eaf(decoder, eaf_codes, imputed, at, shape)
        return self._codec.encode_se(
            values.se,
            eaf=eaf,
            analysis_index=np.broadcast_to(at.analyses, shape),
            coefficients=self._model(),
            positions=at.positions,
            exceptions=exceptions,
            exact=carried,
        )

    def _decoded_eaf(
        self,
        decoder: StoreCodec,
        codes: np.ndarray | None,
        imputed: np.ndarray | None,
        at: Placement,
        shape: tuple[int, ...],
    ) -> np.ndarray:
        """The EAF a reader decodes at these cells: the panel's on an imputed one."""
        reference = self._per_cell(self._reference, at, shape) if self.plan.eaf.reference else None
        flags = np.zeros(shape, np.uint8) if imputed is None else imputed
        if codes is None:
            # No frequency plane: NaN, unless the panel's stands in on an imputed cell.
            no_plane = StoreEncoding(z=self.plan.z, se=self.plan.se).with_eaf_reference(
                self.plan.eaf.reference
            )
            blank = np.full(shape, np.nan, np.float32)
            return StoreCodec(no_plane).decode_eaf(blank, imputed=flags, reference=reference)
        return decoder.decode_eaf(
            codes,
            baseline=self._per_cell(self._baseline, at, shape),
            positions=at.positions,
            imputed=flags,
            reference=reference,
        )

    def _model(self) -> np.ndarray:
        if self._coefficients is None:
            raise ValueError("residual SE needs se_coefficients, and this codec was given none")
        return self._coefficients

    @staticmethod
    def _per_cell(
        per_variant: np.ndarray | None, at: Placement, shape: tuple[int, ...]
    ) -> np.ndarray | None:
        if per_variant is None:
            return None
        return np.broadcast_to(per_variant[at.rows], shape)


def _float32_or_none(values: np.ndarray | None) -> np.ndarray | None:
    return None if values is None else np.asarray(values, dtype=np.float32)


def log_se_out_of_range(
    counts: np.ndarray, analysis_ids: Sequence[str] | None = None, *, where: str
) -> None:
    """Log, as one warning, the associations left out for an SE above
    `SE_FLOAT16_MAX`, by Analysis when `analysis_ids` names them (`where` names
    the one Analysis otherwise).

    The count is the one each Store records as `n_missing_se_out_of_range`
    (issue #338, spec §7a); the warning says, while the build runs, which
    Analyses lost associations to it. Nothing is logged for none.
    """
    counts = np.asarray(counts, dtype=np.int64)
    found = np.flatnonzero(counts)
    if not len(found):
        return
    named = (
        ""
        if analysis_ids is None
        else ": " + ", ".join(f"{analysis_ids[i]}: {int(counts[i]):,}" for i in found.tolist())
    )
    log.warning(
        "%s: %s association(s) not stored: an SE above %s, more than a float16 plane "
        "holds (spec §15, issue #338)%s",
        where,
        f"{int(counts.sum()):,}",
        f"{SE_FLOAT16_MAX:,.0f}",
        named,
    )


def _cell_arrays(cells: CellValues) -> tuple[tuple[str, Any], ...]:
    """A batch's own arrays, as `require_parallel` names them."""
    return (
        ("z", cells.z),
        ("se", cells.se),
        ("eaf", cells.eaf),
        ("imputed", cells.imputed),
    )


def _parallel(cells: CellValues, where: str) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    require_parallel(_cell_arrays(cells), where=where)
    z, se = np.asarray(cells.z), np.asarray(cells.se)
    imputed = None if cells.imputed is None else np.asarray(cells.imputed)
    return z, se, imputed


def _out_of_range(se: np.ndarray) -> np.ndarray:
    """Which of these cells hold an SE above `SE_FLOAT16_MAX`; a missing one does not."""
    return se_above_bound(se)


def _per_analysis(owners: np.ndarray, n_analyses: int) -> np.ndarray:
    return np.bincount(owners, minlength=n_analyses).astype(np.int64)


def _windows(shape: tuple[int, ...]) -> list[tuple[slice, ...]]:
    """Leading-axis slices of at most `_WINDOW` cells (one row at least)."""
    if not shape:
        return [()]
    width = int(np.prod(shape[1:], dtype=np.int64)) or 1
    step = max(1, _WINDOW // width)
    return [(slice(i, min(i + step, shape[0])),) for i in range(0, max(shape[0], 1), step)]


def _where(where: str, window: tuple[slice, ...], shape: tuple[int, ...]) -> str:
    """`where`, naming the window when the batch spans more than one."""
    if not window or (window[0].start == 0 and window[0].stop == shape[0]):
        return where
    return f"{where} (from index {window[0].start:,} of the batch's first axis)"
