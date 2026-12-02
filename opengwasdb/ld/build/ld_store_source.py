"""A CPRA LD Store as a source of completion-panel blocks (#539, ADR 0114 §4; spec §13.3).

An LD Store holds r, not genotypes: within `near_bp` every pair, quantised to the store's scale
s (ld-store §3, §4), and beyond it only the Far Pairs, the rest the Bound. So a block's r is
whole only when its rows lie within `near_bp` of each other: a block wider than that is refused
before any r is read, and a pair the read returns no r for (`region_r`'s NaN) is refused, never
set to 0 (CONTEXT.md: zero is not missing).

The block's eigensystem is the eigendecomposition of that stored r̂ = r + E, each element of E
at most 1/(2s) (4,094ths at Pan-UKB's 2047). Each eigenvalue of r̂ is within ‖E‖₂ ≤ m/(2s) of
r's (Weyl), and r's are non-negative, so a negative eigenvalue of r̂ is quantisation: it is set
to 0, which is r̂'s nearest positive semi-definite matrix, and the count and mass set are
recorded (`fmt.QuantisationRecord`). A negative eigenvalue past m/(2s) is no quantisation: that
r̂ is no correlation of any samples, and is refused.

A row's minor allele count is its stored ALT frequency's share of the store's copies: 2n, n
being `panel.n` (an LD Store holds no calls, so no other count exists); one copy each on Y and
MT. On non-PAR X a male's copy is coded 0/2 (`ploidy.male_x_coding`, ADR 0109), so the
frequency is over 2n copies there too; a store coding it otherwise is refused.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from ogquery.ld.format import InputError
from ogquery.ld.store.tables import CpraVariants

from opengwasdb.ld.build.cpra_panel import BlockLd, BlockSpan, SourceRows
from opengwasdb.ld.format import cpra_panel as fmt
from opengwasdb.ld.format.provenance import provenance_sha256
from opengwasdb.variants.ploidy import HAPLOID_ZONES, MALE_X_CODING, Zone


class LdStoreSource:
    """A CPRA LD Store (format 0.3.0 or later: keyed by CPRA, r signed for ALT), read through
    ogquery's `StoreReader`: `rows_in`, `variants`, `loci_of` and `region_r`."""

    KIND = "ld_store"
    ld_from = fmt.LD_FROM_STORED_R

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
        self._scale = int(reader.encoding.scale)
        self._n = int(provenance["panel"]["n"])

    @classmethod
    @contextmanager
    def open(cls, location: str | os.PathLike[str]) -> Iterator[LdStoreSource]:
        from ogquery.ld.store.reader import StoreReader

        reader = StoreReader.open(location)
        try:
            yield cls(reader, Path(location))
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

    def block_rows(self, span: BlockSpan, zone: Zone) -> SourceRows:
        """The store's rows in `span`, in its order (a 0.4.0 Variant Table's), each with its
        minor allele count over the store's copies (module docstring)."""
        rows = self._reader.rows_in(span.chrom, span.start, span.end)
        found = self._reader.variants(rows)
        if not isinstance(found, CpraVariants):
            raise InputError(f"{self._location}: its variant table is not keyed by CPRA")
        frequency = np.asarray(found.alt_frequency, dtype=np.float64)
        mac: npt.NDArray[np.float64] = np.minimum(frequency, 1 - frequency) * self._copies(zone)
        filters = self._provenance["variant_filters"]
        return SourceRows(
            rows=np.asarray(rows, dtype=np.int64),
            cpra=np.asarray(found.cpra, dtype=np.str_),
            position=np.asarray(found.position, dtype=np.int64),
            ref=np.asarray(found.ref, dtype=np.str_),
            alt=np.asarray(found.alt, dtype=np.str_),
            alt_frequency=frequency,
            mac=mac,
            source_floor=int(filters["ploidy"]["mac_min_haploid"] if zone in HAPLOID_ZONES
                             else filters["mac_min"]),
            n=self._n,
        )

    def _copies(self, zone: Zone) -> int:
        """The copies a stored ALT frequency is a share of in `zone` (module docstring)."""
        if zone in HAPLOID_ZONES:
            return self._n
        if zone is Zone.X_HEMIZYGOUS:
            coding = self._provenance["variant_filters"].get("ploidy", {}).get("male_x_coding")
            if coding != MALE_X_CODING:
                raise InputError(
                    f"{self._location} codes a male's non-PAR X copy {coding!r}, not "
                    f"{MALE_X_CODING!r} (ADR 0109): its frequencies are not over 2n copies"
                )
        return 2 * self._n

    def eigensystem(self, span: BlockSpan, rows: npt.NDArray[np.int64]) -> BlockLd:
        """The eigensystem of the stored r among `rows` (module docstring): refused where the
        rows lie more than `near_bp` apart, or where any pair among them has no stored r."""
        _chrom, position = self._reader.loci_of(rows)
        width = int(np.max(position) - np.min(position)) if len(rows) else 0
        if width > self._near_bp:
            raise InputError(
                f"block {span.name}: its rows in {self._location} lie {width:,} bp apart, past "
                f"the Near Band's {self._near_bp:,}, where the store holds no r for a pair below "
                "t_far (the Bound): an LD Store's block lies within the Near Band"
            )
        first = int(np.min(rows))
        r = self._reader.region_r(first, int(np.max(rows)) + 1)
        at = np.asarray(rows, dtype=np.int64) - first
        r = r[np.ix_(at, at)]
        self._refuse_unstored(span, rows, r)
        return correlation_eigensystem(r, self._scale, span)

    def _refuse_unstored(
        self, span: BlockSpan, rows: npt.NDArray[np.int64], r: npt.NDArray[np.float64]
    ) -> None:
        missing = np.argwhere(np.triu(~np.isfinite(r)))
        if len(missing):
            i, j = (int(x) for x in missing[0])
            keys = self._reader.variants(rows[[i, j]]).cpra
            raise InputError(
                f"block {span.name}: {self._location} holds no r for {len(missing)} pair(s), "
                f"the first {keys[0]} with {keys[1]}; a panel's r is whole, never set to 0"
            )


def correlation_eigensystem(
    r: npt.NDArray[np.float64], scale: int, span: BlockSpan
) -> BlockLd:
    """The eigensystem of a stored r quantised at `scale` (module docstring): every eigenvalue,
    descending, its negative ones set to 0 and recorded; the eigenvectors of the nonzero ones;
    their count, the rank. Refused (`InputError`) where an eigenvalue is more negative than the
    quantisation can make it, m/(2s)."""
    m = len(r)
    values, vectors = np.linalg.eigh(r)
    values, vectors = values[::-1], vectors[:, ::-1]
    bound = m / (2 * scale)
    if m and -values[-1] > bound:
        raise InputError(
            f"block {span.name}: its stored r is not a correlation of any samples: an "
            f"eigenvalue of {values[-1]:.6g}, past the -{bound:.6g} that rounding {m} rows to "
            f"1/{scale} can give"
        )
    # An eigenvalue within float error of 0 is 0, as the rank counts it; past it, a negative
    # one is the quantisation's, set to 0 and recorded.
    tolerance = max(values.max(initial=0.0), 0.0) * m * np.finfo(np.float64).eps
    negative = values < -tolerance
    quantisation: fmt.QuantisationRecord = {
        "r_scale": scale,
        "negative_eigenvalues": int(negative.sum()),
        "negative_mass": float(-values[negative].sum()),
    }
    rank = int((values > tolerance).sum())
    values = np.where(np.arange(m) < rank, values, 0.0)
    return BlockLd(values, np.ascontiguousarray(vectors[:, :rank]), rank, quantisation)


__all__ = ["LdStoreSource", "correlation_eigensystem"]
