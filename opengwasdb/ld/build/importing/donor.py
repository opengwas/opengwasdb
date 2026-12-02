"""A legacy A1-signed Pan-UKB LD Store read as a conversion's donor (#532).

The donor is a format 0.2.0 Store, read only. Its rows are bound to the source matrix by a
Binding: each donor row's source row, its historical sign (+1 where its A1 is the source's ALT,
−1 where it is the REF) and its GRCh38 position, which a replay of the historical import
supplies. No sign is taken on trust (ADR 0111 decisions 1 and 5): every shared row's is
established again from the donor's own alleles (`orientation`). A1 and A2 as the historical
import stored them, at the position it stored, are normalised against the Byte Genome as the
CPRA lift normalises its rows (`ogquery.cpra.to_cpra`), once with A2 as the reference and once
with A1; exactly one of the two must be the target row's CPRA. So an indel, a substitution and a
moved row are judged as an SNV is. A row neither orientation forms is refused, never signed by
its frequency, and a binding whose sign differs from the alleles' is not this donor's.

`Donor.codes` answers a batch of donor pairs through the reader (`StoreReader.r_of_pairs`): the
Near Band's code, a Far Pair's code, a Bound (within far_bp, below the far code floor: no code),
or unmeasured (beyond far_bp). It never turns an absent pair into a number."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
import numpy.typing as npt
import zarr
from ogquery.cpra import DECLARED_REF_CODES, CpraStatus, to_cpra, to_cpra_snvs
from ogquery.genome import ByteGenome
from ogquery.ld.store import StoreReader

from opengwasdb.ld.build.importing.lift import Lifted
from opengwasdb.ld.build.importing.matrix import IntArray
from opengwasdb.ld.format import REncoding
from opengwasdb.ld.store.layout import chromosomes_listed

#: What `Donor.codes` says of each pair.
NEAR: Final = 0
FAR: Final = 1
BOUND: Final = 2
OUTSIDE: Final = 3

#: The two orientations a donor row's alleles are tried in: the allele declared as the
#: reference, and the sign the row takes when that one forms the target's CPRA.
_ORIENTATIONS: Final = (("a2", 1), ("a1", -1))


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
    """One chromosome of the donor: its span, positions and variant columns, and its pairs
    through the reader."""

    def __init__(
        self, reader: StoreReader, root: zarr.Group, name: str, span: tuple[int, int]
    ) -> None:
        record = reader.provenance
        self.name = name
        self.first, self.last = span
        self.near_bp, self.far_bp = int(record["near_bp"]), int(record["far_bp"])
        self.position = np.asarray(root["variants/position"][self.first : self.last], np.int64)
        self._reader = reader
        self._encoding = REncoding.of(record["encoding"])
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
        asked = np.flatnonzero(distance <= self.far_bp)
        r = self._reader.r_of_pairs(self.first + lo[asked], self.first + hi[asked])
        held = ~np.isnan(r)
        near = distance[asked] <= self.near_bp
        if np.any(near & ~held):
            at = int(asked[np.flatnonzero(near & ~held)[0]])
            raise ValueError(
                f"chromosome {self.name}: rows {int(lo[at])} and {int(hi[at])} are within the "
                "Near Band and the donor holds no code for them: not an LD Store's Near Band"
            )
        kind[asked] = np.where(near, NEAR, np.where(held, FAR, BOUND))
        code[asked[held]] = self._encoding.quantise(r[held])
        return Codes(kind, code)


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
        return DonorChromosome(StoreReader.open(self.path), self.root, name, self.spans[name])


def bind(
    donor: DonorChromosome, binding: Binding, table: Lifted, genome: ByteGenome
) -> tuple[IntArray, IntArray]:
    """Each target row's donor row (−1 where the donor lacks its source row) and its sign, from
    the donor's alleles (`orientation`; 0 where unshared), once the binding is held to the
    donor: one row each, the donor's positions, signs of ±1 that the alleles give, and, on every
    shared row, the donor's A1 frequency."""
    rows = len(donor)
    if len(binding.source_row) != rows:
        raise ValueError(
            f"chromosome {donor.name}: binding has {len(binding.source_row)} rows, the donor {rows}"
        )
    _same(donor.name, "position", binding.position, donor.position, np.arange(rows))
    if not np.all(np.isin(binding.sign, (-1, 1))):
        raise ValueError(f"chromosome {donor.name}: a binding sign is not ±1")
    if np.any(np.diff(np.sort(binding.source_row)) == 0):
        raise ValueError(f"chromosome {donor.name}: a source row is bound twice")
    donor_row = donor_rows(binding.source_row, table.index)
    sign = orientation(donor, table, donor_row, genome)
    shared = np.flatnonzero(donor_row >= 0)
    held = donor_row[shared]
    _same(donor.name, "sign", binding.sign[held], sign[shared], held)
    _held_to_donor(donor, table, donor_row, sign)
    return donor_row, sign


def donor_rows(source_row: IntArray, index: IntArray) -> IntArray:
    """Each target row's donor row, by its source row `index` (−1 where the donor lacks it),
    from the donor's rows' source rows `source_row`, each bound once."""
    order = np.argsort(source_row, kind="stable")
    at = np.minimum(np.searchsorted(source_row[order], index), len(order) - 1)
    rows: IntArray = np.where(source_row[order][at] == index, order[at], -1)
    return rows


def orientation(
    donor: DonorChromosome, table: Lifted, donor_row: IntArray, genome: ByteGenome
) -> IntArray:
    """Each target row's sign from the donor's alleles (module docstring): +1 where the donor's
    A1 is the CPRA's ALT, −1 where it is the REF, 0 where the donor lacks the row. A shared row
    that neither orientation, or both, forms into its CPRA is refused, naming it."""
    target = np.flatnonzero(donor_row >= 0)
    rows = donor_row[target]
    a1, a2 = _text(donor.column("a1")[rows]), _text(donor.column("a2")[rows])
    position, wanted = donor.position[rows], _text(table.variants.cpra[target])
    snv = (np.char.str_len(a1) == 1) & (np.char.str_len(a2) == 1)
    found = np.zeros(len(target), dtype=np.int64)
    if snv.any():
        found[snv] = _snv_signs(donor.name, position[snv], a1[snv], a2[snv], wanted[snv], genome)
    for at in np.flatnonzero(~snv):
        found[at] = _sign(donor.name, int(position[at]), a1[at], a2[at], wanted[at], genome)
    unknown = np.flatnonzero(found == 0)
    if len(unknown):
        k = int(unknown[0])
        raise ValueError(
            f"chromosome {donor.name}: the donor's alleles at donor row {int(rows[k])} "
            f"({int(position[k])} {a1[k]}/{a2[k]}) form the CPRA {wanted[k]} in neither "
            f"orientation, or in both, and {len(unknown) - 1} more: their signs cannot be "
            "established, so their codes are never reused"
        )
    sign = np.zeros(len(table), dtype=np.int64)
    sign[target] = found
    return sign


def _text(values: npt.NDArray[Any]) -> npt.NDArray[np.str_]:
    """Strings as fixed-width text, whichever string dtype the column holds."""
    return np.asarray(values.astype(object), dtype=str)


def _bytes(alleles: npt.NDArray[np.str_]) -> npt.NDArray[np.uint8]:
    """One-base alleles as the ASCII bytes `to_cpra_snvs` reads."""
    return alleles.astype("S1").view(np.uint8)


def _snv_signs(
    chrom: str,
    position: IntArray,
    a1: npt.NDArray[np.str_],
    a2: npt.NDArray[np.str_],
    wanted: npt.NDArray[np.str_],
    genome: ByteGenome,
) -> IntArray:
    """`_sign` for many SNVs at once, through `to_cpra_snvs`."""
    formed = {}
    for declared, sign in _ORIENTATIONS:
        codes = np.full(len(position), DECLARED_REF_CODES[declared])  # type: ignore[index]
        made = to_cpra_snvs(chrom, position, _bytes(a1), _bytes(a2), codes, genome=genome)
        formed[sign] = (made.status == CpraStatus.OK) & (made.cpra.astype(str) == wanted)
    one = formed[1] ^ formed[-1]
    signs: IntArray = np.where(one, np.where(formed[1], 1, -1), 0)
    return signs


def _sign(chrom: str, position: int, a1: str, a2: str, wanted: str, genome: ByteGenome) -> int:
    """+1 where the alleles form `wanted` with A2 as the reference, −1 with A1, 0 otherwise."""
    signs = []
    for declared, sign in _ORIENTATIONS:
        made = to_cpra(chrom, position, a1, a2, sequence=genome, declared_ref=declared)  # type: ignore[arg-type]
        if made.status is CpraStatus.OK and made.cpra == wanted:
            signs.append(sign)
    return signs[0] if len(signs) == 1 else 0


def _held_to_donor(
    donor: DonorChromosome, table: Lifted, donor_row: IntArray, sign: IntArray
) -> None:
    """A shared row's donor A1 frequency is its source ALT frequency, complemented where its
    A1 is the REF."""
    target = np.flatnonzero(donor_row >= 0)
    rows, signs = donor_row[target], sign[target]
    alt_frequency = table.variants.alt_frequency[target]
    expected = np.where(signs > 0, alt_frequency, 1.0 - alt_frequency).astype(np.float32)
    observed = donor.column("a1_frequency")[rows].astype(np.float32)
    _same(donor.name, "A1 frequency", expected, observed, rows)


def _same(name: str, what: str, expected: Any, observed: Any, rows: IntArray) -> None:
    differ = np.flatnonzero(np.asarray(expected) != np.asarray(observed))
    if len(differ):
        at = int(differ[0])
        raise ValueError(
            f"chromosome {name}: the binding's {what} differs from the donor's at donor row "
            f"{int(rows[at])} ({expected[at]!r} against {observed[at]!r}), and "
            f"{len(differ) - 1} more: it is not this donor's binding"
        )
