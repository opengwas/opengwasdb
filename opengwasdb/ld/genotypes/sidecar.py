"""Local Genotype Store storage: relative input pins and shareable adjustment arrays (ADR 0100)."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import zarr
from ogquery.ld.format import InputError, Provenance
from ogquery.ld.genotypes.adjust import Block
from ogquery.ld.genotypes.layout import ARRAYS, KEY, VERSION
from ogquery.ld.store.tables import CpraVariants, VariantRows

from opengwasdb.ld.format import REncoding, Sourced, t_far
from opengwasdb.ld.format.geometry import chromosome_ranges
from opengwasdb.ld.genotypes.adjust import Covariates
from opengwasdb.ld.genotypes.mask import MaskedSamples
from opengwasdb.ld.genotypes.validation import validate_sidecar
from opengwasdb.ld.store import layout
from opengwasdb.ld.store.assembly import (
    Cutter,
    Tally,
    derive_key_index,
    derive_variant_companion,
    provenance,
)
from opengwasdb.ld.store.validation import ValidationFailed
from opengwasdb.ld.store.writer import write_variant_table

#: numpy's `open_memmap` ships untyped: the signature it has, written once. The call is unchanged.
_create_npy: Callable[..., np.memmap[Any, Any]] = np.lib.format.open_memmap


class SidecarWriter:
    """The shared variant writer plus adjustment data; never writes LD components
    (opengwas/ogld#91).

    `cov` is the covariates over the whole sample axis, which set the Store's own n and t_far;
    `masks` are the masks of the axis its chromosomes are read from, and `chromosome_masks` each
    chromosome's, an index of `masks` (#538, ADR 0113). `basis.npy` stacks each mask's basis, in
    `masks`' order, and provenance records each chromosome's n, sexes, t_far and floors."""

    def __init__(
        self,
        root: Path,
        variants: VariantRows,
        cov: Covariates,
        encoding: REncoding,
        *,
        near_bp: int,
        far_bp: int,
        t_partner: float,
        masks: Sequence[MaskedSamples],
        chromosome_masks: Mapping[str, int],
    ) -> None:
        self.path = root
        ranges = chromosome_ranges(variants.chrom)
        if set(chromosome_masks) != set(ranges):
            raise InputError(
                f"{root}: masks are given for chromosomes {sorted(chromosome_masks)}, and the "
                f"Variant Set holds {sorted(ranges)}"
            )
        self.masks = list(masks)
        self.chromosome_masks = {name: chromosome_masks[name] for name in ranges}
        self.t_partner = t_partner
        self.cutter = Cutter(
            variants.position,
            ranges,
            (near_bp, far_bp),
            encoding,
            n=len(cov.basis),
            k=cov.k,
            t_partner=t_partner,
        )
        self.root = write_variant_table(root, variants, ranges)
        self.index = layout.index_names(isinstance(variants, CpraVariants))
        self.root.create_group("genotypes")
        self.count = len(variants.position)
        shapes = {
            "pgen_row": (self.count,),
            "fileset": (self.count,),
            "projection": (self.count, cov.k + 1),
            "norm": (self.count,),
            "sign": (self.count,),
            "basis": (sum(m.mask.n for m in self.masks), cov.k + 1),
        }
        self.arrays = {
            name: _create_npy(
                root / "genotypes" / f"{name}.npy", mode="w+", dtype=dtype, shape=shapes[name]
            )
            for name, dtype in ARRAYS.items()
        }
        self.basis_rows = []
        at = 0
        for masked in self.masks:
            if masked.covariates.k != cov.k:
                raise InputError(f"{root}: a mask's covariates are not the Store's {cov.k} PCs")
            self.arrays["basis"][at : at + masked.mask.n] = masked.covariates.basis
            self.basis_rows.append((at, at + masked.mask.n))
            at += masked.mask.n
        self.next = 0

    def write(self, rows: npt.NDArray[np.int64], fileset: int, block: Block) -> None:
        stop = self.next + len(rows)
        self.arrays["pgen_row"][self.next : stop] = rows
        self.arrays["fileset"][self.next : stop] = fileset
        for name in ("projection", "norm", "sign"):
            self.arrays[name][self.next : stop] = getattr(block, name)
        self.next = stop

    def finish(
        self, sourced: Sourced, filesets: list[dict[str, Any]], inputs: list[dict[str, Any]]
    ) -> Provenance:
        if self.next != self.count:
            raise InputError(f"{self.path}: unwritten adjustment rows from {self.next}")
        descriptors = {}
        for name, array in self.arrays.items():
            array.flush()
            descriptors[name] = {
                "shape": list(array.shape),
                "sha256": layout.file_sha256(self.path / "genotypes" / f"{name}.npy"),
            }
        group = self.root["variants"]
        assert isinstance(group, zarr.Group)
        names = self.index
        left = derive_key_index(group, group.create_group(names.index.split("/")[-1]), names)
        made: dict[str, Any] = dict(
            provenance(sourced, self.cutter, self.count, Tally(), names=names, left_out=left)
        )
        if "cpra_normal_form" not in made:
            raise InputError(f"{self.path}: a Genotype Store build keys its variants by CPRA")
        made.update(
            {
                # 0.3.0: CPRA keys, and each chromosome read from its own sample mask (#538).
                "format_version": VERSION,
                "filesets": filesets,
                "inputs": inputs,
                "arrays": descriptors,
                "sample_masks": [
                    m.record(rows) for m, rows in zip(self.masks, self.basis_rows, strict=True)
                ],
                "chromosomes": self._chromosomes(),
            }
        )
        # Counts describe materialised data only; no fictitious zero count of measured pairs.
        made["counts"] = {names.left_out: left}
        findings = validate_sidecar(self.path, self.root, made)
        if any(findings.values()):
            raise ValidationFailed(findings)
        self.root.attrs[KEY] = made
        derive_variant_companion(self.path, provenance_key=KEY)
        return cast(Provenance, made)

    def _chromosomes(self) -> dict[str, dict[str, Any]]:
        """Each chromosome's mask, n, sexes, and its t_far = t_far(n, k) with both floors: what
        every r on it is kept by (ld-store §3; partner-rows §3)."""
        encoding, k = self.cutter.encoding, self.cutter.k
        out = {}
        for name, index in self.chromosome_masks.items():
            masked = self.masks[index]
            threshold = t_far(masked.mask.n, k)
            out[name] = {
                "mask": index,
                "n": masked.mask.n,
                "males": masked.males,
                "females": masked.females,
                "t_far": threshold,
                "far_code_floor": encoding.far_code_floor(threshold),
                "partner_code_floor": encoding.partner_code_floor(self.t_partner, threshold),
            }
        return out
