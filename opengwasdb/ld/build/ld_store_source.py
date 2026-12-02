"""A CPRA LD Store as a source of completion-panel blocks (#539, ADR 0115; spec §13.3).

An LD Store holds r, not genotypes (ld-store §3-§5): within `near_bp` every pair, quantised to
the store's scale s; between `near_bp` and `far_bp` only the Far Pairs, those whose code reaches
`far_code_floor`; beyond `far_bp` nothing was measured. So a block's r is read whole within
`near_bp`, and a pair there the read returns no r for is refused. A pair between `near_bp` and
`far_bp` the store holds no r for has |code| below `far_code_floor`, so |r| below
(floor - 1/2)/s, and enters the block as 0 (owner ruling, 2 Dec 2026), counted in the block's
`quantisation.unstored_far_pairs`. A block whose rows lie more than `far_bp` apart is refused:
nothing was measured there.

The block's eigensystem is the eigendecomposition of that r̂ = r + E. Each stored element of E
is at most 1/(2s), each filled one below (floor - 1/2)/s, so ‖E‖₂ ≤ ‖E‖_F, which those give
(`error_bound`). By Weyl each eigenvalue of r̂ lies within ‖E‖₂ of r's, and r's are
non-negative, so an eigenvalue below -‖E‖_F is refused: that r̂ is no rounding of a
correlation matrix. The bound is necessary, not sufficient: codes inside it need not be the
rounding of any correlation matrix. A negative eigenvalue within it is set to 0, r̂'s nearest
positive semi-definite matrix, and counted (`negative_eigenvalues`, `negative_mass`); that is
accepted because the store's r was computed from genotypes (Pan-UKB's from its samples'
dosages), so it was a correlation matrix before it was rounded and filled.

A row's minor allele count is its stored ALT frequency's share of the copies the store's
frequencies are over, which its provenance records (`_copies`): 2n on the autosomes and PAR,
n on Y and MT, and on non-PAR X, for a store built from genotypes, 2·females + males (a male's
one copy counted once, ADR 0109 D1). A store that records no sex split (Pan-UKB's import) gives
no X basis, and its non-PAR X is refused. A count within the stored frequency's float32
precision of a whole number is that number, so an exact count rounded on storage keeps its
floor.
"""

from __future__ import annotations

import importlib
import math
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Protocol, cast

import numpy as np
import numpy.typing as npt
from ogquery.ld.format import InputError
from ogquery.ld.store.tables import CpraVariants

from opengwasdb.ld.build.cpra_panel import BlockLd, BlockSpan, Reopen, SourceRows
from opengwasdb.ld.format import cpra_panel as fmt
from opengwasdb.ld.format.provenance import provenance_sha256
from opengwasdb.variants.ploidy import HAPLOID_ZONES, Zone


class _Linalg(Protocol):
    """`scipy.linalg`, as far as a block's decomposition uses it: scipy publishes no type stubs,
    so the call is declared here and checked (as `overview.py` binds scipy)."""

    def eigh(
        self, a: npt.NDArray[np.float64], *, overwrite_a: bool, check_finite: bool, driver: str
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Every eigenvalue of a symmetric matrix, ascending, and its eigenvectors."""


_linalg = cast(_Linalg, importlib.import_module("scipy.linalg"))

#: The most rows whose m x m r LAPACK (32-bit integers, as scipy's `has_ilp64: false` builds
#: it) indexes: m^2 <= 2^31 - 1.
LAPACK_ROWS: int = math.isqrt(2**31 - 1)
#: The precision of a stored ALT frequency (ld-store §2: `alt_frequency` is float32).
_FREQUENCY_EPS: float = float(np.finfo(np.float32).eps)


class LdStoreSource:
    """A CPRA LD Store (format 0.3.0 or later: keyed by CPRA, r signed for ALT), read through
    ogquery's `StoreReader`: `chromosome_range`, `rows_in`, `variants`, `loci_of` and
    `region_r`."""

    KIND = fmt.QUANTISED_KIND
    ld_from = fmt.LD_FROM_STORED_R
    reopen: Reopen | None = None

    def __init__(self, reader: Any, location: Path) -> None:
        self._reader = reader
        self._location = location
        provenance = reader.provenance
        self._provenance = provenance
        form = reader.cpra_normal_form
        if form.sequence is None or form.signed_for != "alt":
            raise InputError(
                f"{location} is an LD Store of format {provenance.get('format_version')!r}, not "
                "keyed by CPRA and signed for ALT: a CPRA-native panel is generated from a "
                "0.3.0 store (ADR 0111); convert it"
            )
        self._digest = str(form.sequence.digest)
        self._near_bp = int(provenance["near_bp"])
        self._far_bp = int(provenance["far_bp"])
        self._far_code_floor = int(provenance["far_code_floor"])
        self._scale = int(reader.encoding.scale)
        self._n = int(provenance["panel"]["n"])

    @classmethod
    @contextmanager
    def open(cls, location: str | os.PathLike[str]) -> Iterator[LdStoreSource]:
        from ogquery.ld.store.reader import StoreReader

        reader = StoreReader.open(location)
        try:
            source = cls(reader, Path(location))
            source.reopen = Reopen(cls, str(location))
            yield source
        finally:
            reader.close()

    @property
    def record(self) -> fmt.SourceRecord:
        """The store's kind, its panel id, its provenance's canonical SHA-256 (ADR 0106 §4,
        `provenance_sha256`), and its path."""
        return {
            "kind": self.KIND,
            "id": str(self._provenance["panel"]["id"]),
            "digest": provenance_sha256(self._provenance),
            "location": str(self._location),
        }

    @property
    def sequence_digest(self) -> str:
        return self._digest

    @property
    def ancestry(self) -> str:
        return str(self._provenance["panel"]["ancestry"])

    def block_rows(self, span: BlockSpan, zone: Zone) -> SourceRows:
        """The store's rows in `span`, in its order (a 0.4.0 Variant Table's), each with its
        minor allele count over the store's copies (module docstring). A chromosome the store
        does not hold is refused, never read as a block with no rows."""
        copies = self._copies(zone, span)
        try:
            self._reader.chromosome_range(span.chrom)
        except ValueError as absent:
            raise InputError(f"block {span.name}: {self._location}: {absent}") from absent
        rows = self._reader.rows_in(span.chrom, span.start, span.end)
        found = self._reader.variants(rows)
        if not isinstance(found, CpraVariants):
            raise InputError(f"{self._location}: its variant table is not keyed by CPRA")
        frequency = np.asarray(found.alt_frequency, dtype=np.float64)
        filters = self._provenance["variant_filters"]
        return SourceRows(
            rows=np.asarray(rows, dtype=np.int64),
            cpra=np.asarray(found.cpra, dtype=np.str_),
            position=np.asarray(found.position, dtype=np.int64),
            ref=np.asarray(found.ref, dtype=np.str_),
            alt=np.asarray(found.alt, dtype=np.str_),
            alt_frequency=frequency,
            mac=minor_allele_counts(frequency, copies),
            source_floor=int(filters["ploidy"]["mac_min_haploid"] if zone in HAPLOID_ZONES
                             else filters["mac_min"]),
            n=self._n,
        )

    def _copies(self, zone: Zone, span: BlockSpan) -> int:
        """The copies the store's frequencies are a share of in `zone`, as its provenance
        records them (module docstring); refused where it records none."""
        if zone in HAPLOID_ZONES:
            return self._n
        if zone is not Zone.X_HEMIZYGOUS:
            return 2 * self._n
        return self._x_copies(span)

    def _x_copies(self, span: BlockSpan) -> int:
        """2·females + males, as a store built from genotypes records them; refused where it
        records no sex split, or one that is not its n."""
        ploidy = self._provenance["variant_filters"].get("ploidy") or {}
        males, females = ploidy.get("males"), ploidy.get("females")
        kind = (self._provenance.get("source") or {}).get("kind")
        if kind != "genotypes" or not isinstance(males, int) or not isinstance(females, int):
            raise InputError(
                f"block {span.name}: {self._location} records no copy count for non-PAR X "
                f"(source {kind!r}, males {males!r}, females {females!r}): a male's one X copy "
                "is counted once (ADR 0109 D1), so a frequency's copies need the sex split a "
                "build from genotypes records"
            )
        if males + females != self._n:
            raise InputError(
                f"{self._location} records {males} males and {females} females of n {self._n}"
            )
        return 2 * females + males

    def eigensystem(self, span: BlockSpan, rows: npt.NDArray[np.int64]) -> BlockLd:
        """The eigensystem of the block's r among `rows` (module docstring): refused where the
        rows lie more than `far_bp` apart, or where a pair within `near_bp` has no stored r; an
        unstored pair between the two enters as 0, and is counted."""
        position = self._positions(span, rows)
        first = int(rows[0])
        r = self._reader.region_r(first, int(rows[-1]) + 1)
        r = compacted(r, np.asarray(rows, dtype=np.int64) - first)
        filled = self._fill_unstored(span, rows, position, r)
        return correlation_eigensystem(
            r, self._scale, span, unstored_far_pairs=filled, far_code_floor=self._far_code_floor
        )

    def _positions(self, span: BlockSpan, rows: npt.NDArray[np.int64]) -> npt.NDArray[np.int64]:
        _chrom, position = self._reader.loci_of(rows)
        position = np.asarray(position, dtype=np.int64)
        width = int(position[-1] - position[0]) if len(position) else 0
        if width > self._far_bp:
            raise InputError(
                f"block {span.name}: its rows in {self._location} lie {width:,} bp apart, past "
                f"the store's far_bp {self._far_bp:,}, beyond which it measured no pair (Not "
                "Measured): an LD Store's block lies within far_bp"
            )
        return position

    def _fill_unstored(
        self, span: BlockSpan, rows: npt.NDArray[np.int64], position: npt.NDArray[np.int64],
        r: npt.NDArray[np.float64],
    ) -> int:
        """Refuse a pair within `near_bp` with no stored r; set each pair beyond it with none
        to 0, in place; return how many pairs were set."""
        near_from = np.searchsorted(position, position - self._near_bp, side="left")
        near_to = np.searchsorted(position, position + self._near_bp, side="right")
        filled = 0
        for i in range(len(r)):
            row = r[i]
            unstored = np.flatnonzero(np.isnan(row))
            if not len(unstored):
                continue
            near = unstored[(unstored >= near_from[i]) & (unstored < near_to[i])]
            if len(near):
                keys = self._reader.variants(rows[[i, int(near[0])]]).cpra
                raise InputError(
                    f"block {span.name}: {self._location} holds no r for {keys[0]} with "
                    f"{keys[1]}, within near_bp {self._near_bp:,}, where it holds every pair; "
                    "a panel's r there is never set to 0"
                )
            row[unstored] = 0.0
            filled += len(unstored)
        return filled // 2


def minor_allele_counts(
    frequency: npt.NDArray[np.float64], copies: int
) -> npt.NDArray[np.float64]:
    """Each row's minor allele count over `copies`, a count within the stored frequency's
    float32 precision of a whole number taken as that number (module docstring)."""
    mac = np.minimum(frequency, 1 - frequency) * copies
    whole = np.rint(mac)
    snapped: npt.NDArray[np.float64] = np.where(
        np.abs(mac - whole) <= copies * _FREQUENCY_EPS, whole, mac
    )
    return snapped


def compacted(r: npt.NDArray[np.float64], at: npt.NDArray[np.int64]) -> npt.NDArray[np.float64]:
    """r's rows and columns `at` (ascending), written over r's own buffer as a contiguous
    k x k matrix: the selection with no second m x m array. Row i is written at flat offset
    i·k from source row at[i] ≥ i, which no earlier write reaches ((i + 1)·k ≤ at[i + 1]·m)."""
    m, k = len(r), len(at)
    if k == m:
        return r
    flat = r.reshape(-1)
    for i, source in enumerate(at.tolist()):
        flat[i * k:(i + 1) * k] = flat[source * m + at]
    return flat[: k * k].reshape(k, k)


def error_bound(m: int, scale: int, unstored_far_pairs: int, far_code_floor: int) -> float:
    """‖E‖_F's largest value, E the difference of a block's r̂ from its r (module docstring):
    each stored off-diagonal pair within 1/(2s), each filled one below (floor - 1/2)/s, the
    diagonal exact."""
    pairs = m * (m - 1) // 2
    stored, filled = pairs - unstored_far_pairs, unstored_far_pairs
    squared = stored * (0.5 / scale) ** 2 + filled * ((far_code_floor - 0.5) / scale) ** 2
    return math.sqrt(2 * squared)


def correlation_eigensystem(
    r: npt.NDArray[np.float64], scale: int, span: BlockSpan, *,
    unstored_far_pairs: int = 0, far_code_floor: int = 1,
) -> BlockLd:
    """The eigensystem of a block's r̂ (module docstring), which it consumes: every eigenvalue,
    descending, its negative ones set to 0 and counted; the eigenvectors of the nonzero ones;
    their count, the rank. Refused (`InputError`) where an eigenvalue is below -`error_bound`.
    LAPACK's `syevr` overwrites r, so a block holds r and its eigenvectors, no third copy.
    A block of more than `LAPACK_ROWS` rows is refused: LAPACK's 32-bit indices address at most
    2^31 - 1 elements of one matrix."""
    m = len(r)
    if m > LAPACK_ROWS:
        raise InputError(
            f"block {span.name}: {m:,} rows, past the {LAPACK_ROWS:,} whose r LAPACK's 32-bit "
            "indices address: split the block"
        )
    values, vectors = _linalg.eigh(r, overwrite_a=True, check_finite=False, driver="evr")
    del r
    values, vectors = values[::-1], vectors[:, ::-1]
    bound = error_bound(m, scale, unstored_far_pairs, far_code_floor)
    if m and -values[-1] > bound:
        raise InputError(
            f"block {span.name}: its r is no rounding of a correlation matrix: an eigenvalue "
            f"of {values[-1]:.6g}, below the -{bound:.6g} that rounding {m} rows to 1/{scale} "
            f"and setting {unstored_far_pairs} unstored far pair(s) to 0 can give"
        )
    # An eigenvalue within float error of 0 is 0, as the rank counts it; past it, a negative
    # one is set to 0 and counted.
    tolerance = max(values.max(initial=0.0), 0.0) * m * np.finfo(np.float64).eps
    negative = values < -tolerance
    quantisation: fmt.QuantisationRecord = {
        "scale": scale,
        "unstored_far_pairs": unstored_far_pairs,
        "negative_eigenvalues": int(negative.sum()),
        "negative_mass": float(-values[negative].sum()),
    }
    rank = int((values > tolerance).sum())
    values = np.where(np.arange(m) < rank, values, 0.0)
    return BlockLd(values, vectors[:, :rank], rank, quantisation)


__all__ = [
    "LAPACK_ROWS", "LdStoreSource", "compacted", "correlation_eigensystem", "error_bound",
    "minor_allele_counts",
]
