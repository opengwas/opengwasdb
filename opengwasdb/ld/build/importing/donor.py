"""A legacy A1-signed Pan-UKB LD Store read as a conversion's donor (#532).

The donor is a format 0.2.0 Store, read only. Its rows are bound to the source matrix by a
Binding: each donor row's source row, its historical sign (+1 where its A1 is the source's ALT,
−1 where it is the REF) and its GRCh38 position, which the historical import's own record or a
replay of it supplies. A binding is held to the donor's positions and, for every row the target
shares, to its stored A1 frequency (and, for an SNV at an unmoved position, its alleles) before
any code is reused.

`Donor.codes` answers a batch of donor pairs from the Store as written: the Near Band's code, a
Far Pair's code, a Bound (within far_bp, below the far code floor: no code), or unmeasured
(beyond far_bp). It never turns an absent pair into a number."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
import numpy.typing as npt
import zarr

from opengwasdb.ld.build.importing.lift import Lifted
from opengwasdb.ld.build.importing.matrix import IntArray
from opengwasdb.ld.store.layout import chromosomes_listed

#: What `Donor.codes` says of each pair.
NEAR: Final = 0
FAR: Final = 1
BOUND: Final = 2
OUTSIDE: Final = 3


@dataclass(frozen=True)
class Binding:
    """One donor chromosome's rows, in donor order, bound to the source matrix."""

    source_row: IntArray
    sign: IntArray
    position: IntArray

    @classmethod
    def load(cls, path: Path) -> Binding:
        with np.load(path, allow_pickle=False) as arrays:
            return cls(
                arrays["source_row"].astype(np.int64),
                arrays["sign"].astype(np.int64),
                arrays["position"].astype(np.int64),
            )


@dataclass(frozen=True)
class Codes:
    """Donor pairs answered: each pair's kind (NEAR, FAR, BOUND, OUTSIDE) and its stored code,
    meaningful only where the kind is NEAR or FAR."""

    kind: npt.NDArray[np.int8]
    code: npt.NDArray[np.int64]


class DonorChromosome:
    """One chromosome of the donor: its span, positions and LD arrays, read on demand."""

    def __init__(self, root: zarr.Group, name: str, span: tuple[int, int], record: Any) -> None:
        self.name = name
        self.first, self.last = span
        self.near_bp, self.far_bp = int(record["near_bp"]), int(record["far_bp"])
        self.position = np.asarray(root["variants/position"][self.first : self.last], np.int64)
        self._near_indptr = np.asarray(root[f"near/{name}/indptr"][:], np.int64)
        self._near = root[f"near/{name}/r"]
        self._far_indptr = np.asarray(root[f"far/{name}/indptr"][:], np.int64)
        self._far_partner = root[f"far/{name}/partner"]
        self._far = root[f"far/{name}/r"]
        self._root = root

    def __len__(self) -> int:
        return self.last - self.first

    def column(self, key: str) -> npt.NDArray[Any]:
        """A variant column over this chromosome's rows."""
        return np.asarray(self._root[f"variants/{key}"][self.first : self.last])

    def codes(self, lo: IntArray, hi: IntArray) -> Codes:
        """The donor's answer for each pair of local rows lo < hi (any order of pairs)."""
        if np.any(lo >= hi):
            raise ValueError("a donor pair is (lo, hi) with lo < hi")
        distance = self.position[hi] - self.position[lo]
        kind = np.full(len(lo), OUTSIDE, dtype=np.int8)
        code = np.zeros(len(lo), dtype=np.int64)
        near = distance <= self.near_bp
        far = ~near & (distance <= self.far_bp)
        kind[near] = NEAR
        code[near] = self._near_codes(lo[near], hi[near])
        found, far_code = self._far_codes(lo[far], hi[far])
        kind[np.flatnonzero(far)[found]] = FAR
        kind[np.flatnonzero(far)[~found]] = BOUND
        code[np.flatnonzero(far)[found]] = far_code[found]
        return Codes(kind, code)

    def _near_codes(self, lo: IntArray, hi: IntArray) -> IntArray:
        """Near Band codes, from one contiguous read of the rows they lie in (ld-store §4)."""
        if not len(lo):
            return np.empty(0, dtype=np.int64)
        lengths = self._near_indptr[lo + 1] - self._near_indptr[lo]
        if np.any(hi - lo - 1 >= lengths):
            raise ValueError(f"chromosome {self.name}: a pair within near_bp is past its row")
        start, stop = self._near_indptr[lo.min()], self._near_indptr[lo.max() + 1]
        held = np.asarray(self._near[start:stop], dtype=np.int64)
        codes: IntArray = held[self._near_indptr[lo] - start + hi - lo - 1]
        return codes

    def _far_codes(self, lo: IntArray, hi: IntArray) -> tuple[npt.NDArray[np.bool_], IntArray]:
        """Which pairs are Far Pairs, and their codes, from one read of their rows (§5)."""
        if not len(lo):
            return np.empty(0, dtype=bool), np.empty(0, dtype=np.int64)
        first, last = int(lo.min()), int(lo.max()) + 1
        start, stop = self._far_indptr[first], self._far_indptr[last]
        partner = np.asarray(self._far_partner[start:stop], dtype=np.int64)
        held = np.asarray(self._far[start:stop], dtype=np.int64)
        rows = np.repeat(
            np.arange(first, last, dtype=np.int64), np.diff(self._far_indptr[first : last + 1])
        )
        if not len(partner):
            return np.zeros(len(lo), dtype=bool), np.zeros(len(lo), dtype=np.int64)
        # Rows ascend and partners ascend within a row, so the keys ascend (ld-store §5).
        width = len(self.position) + 1
        keys = rows * width + partner
        wanted = lo * width + hi
        at = np.minimum(np.searchsorted(keys, wanted), len(keys) - 1)
        found = keys[at] == wanted
        return found, np.where(found, held[at], 0)


class Donor:
    """A legacy LD Store, opened read only, and its provenance record."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.root = zarr.open_group(str(path), mode="r")
        record = self.root.attrs.get("ld_store")
        if not isinstance(record, dict):
            raise ValueError(f"{path}: not an LD Store (no provenance)")
        self.record: dict[str, Any] = dict(record)
        table = self.root["variants"]
        assert isinstance(table, zarr.Group)
        self.spans = {
            name: (int(first), int(last))
            for name, first, last in chromosomes_listed(table.attrs["chromosomes"])
        }

    def chromosome(self, name: str) -> DonorChromosome:
        if name not in self.spans:
            raise ValueError(f"{self.path} holds no chromosome {name}")
        return DonorChromosome(self.root, name, self.spans[name], self.record)


def bind(donor: DonorChromosome, binding: Binding, table: Lifted) -> tuple[IntArray, IntArray]:
    """Each target row's donor row (−1 where the donor lacks its source row) and historical
    sign (0 there), once the binding is held to the donor: one row each, the donor's positions,
    signs of ±1, and, on every shared row, the donor's A1 frequency and an SNV's alleles."""
    rows = len(donor)
    if len(binding.source_row) != rows:
        raise ValueError(
            f"chromosome {donor.name}: binding has {len(binding.source_row)} rows, the donor {rows}"
        )
    _same(donor.name, "position", binding.position, donor.position, np.arange(rows))
    if not np.all(np.isin(binding.sign, (-1, 1))):
        raise ValueError(f"chromosome {donor.name}: a binding sign is not ±1")
    order = np.argsort(binding.source_row, kind="stable")
    ordered = binding.source_row[order]
    if np.any(np.diff(ordered) == 0):
        raise ValueError(f"chromosome {donor.name}: a source row is bound twice")
    at = np.minimum(np.searchsorted(ordered, table.index), rows - 1)
    shared = ordered[at] == table.index
    donor_row = np.where(shared, order[at], -1)
    sign = np.where(shared, binding.sign[donor_row], 0)
    _held_to_donor(donor, table, donor_row, sign)
    return donor_row, sign


def _held_to_donor(
    donor: DonorChromosome, table: Lifted, donor_row: IntArray, sign: IntArray
) -> None:
    """A shared row's donor A1 frequency is its source ALT frequency, complemented where the
    sign says A1 was REF; an SNV at an unmoved position has A1 the ALT (or REF) itself."""
    target = np.flatnonzero(donor_row >= 0)
    rows, signs = donor_row[target], sign[target]
    v = table.variants
    alt_frequency = v.alt_frequency[target]
    expected = np.where(signs > 0, alt_frequency, 1.0 - alt_frequency).astype(np.float32)
    observed = donor.column("a1_frequency")[rows].astype(np.float32)
    _same(donor.name, "A1 frequency", expected, observed, rows)
    ref, alt = v.ref[target], v.alt[target]
    snv = (np.char.str_len(ref) == 1) & (np.char.str_len(alt) == 1)
    snv &= donor.position[rows] == v.position[target]
    a1 = np.where(signs > 0, alt, ref)
    _same(donor.name, "SNV A1", a1[snv], donor.column("a1")[rows][snv], rows[snv])


def _same(name: str, what: str, expected: Any, observed: Any, rows: IntArray) -> None:
    differ = np.flatnonzero(np.asarray(expected) != np.asarray(observed))
    if len(differ):
        at = int(differ[0])
        raise ValueError(
            f"chromosome {name}: the binding's {what} differs from the donor's at donor row "
            f"{int(rows[at])} ({expected[at]!r} against {observed[at]!r}), and "
            f"{len(differ) - 1} more: it is not this donor's binding"
        )
