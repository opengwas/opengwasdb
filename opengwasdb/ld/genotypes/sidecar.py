"""Local Genotype Store storage: relative input pins and shareable adjustment arrays (ADR 0100)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import zarr
from ogquery.ld.format import InputError, Provenance
from ogquery.ld.genotypes.adjust import Block
from ogquery.ld.genotypes.layout import ARRAYS, KEY, VERSION
from ogquery.ld.store.tables import CpraVariants, VariantRows

from opengwasdb.ld.format import REncoding, Sourced
from opengwasdb.ld.format.geometry import chromosome_ranges
from opengwasdb.ld.genotypes.adjust import Covariates
from opengwasdb.ld.genotypes.validation import validate_sidecar
from opengwasdb.ld.store import layout
from opengwasdb.ld.store.assembly import (
    Cutter,
    Tally,
    derive_alid_index,
    derive_variant_companion,
    provenance,
)
from opengwasdb.ld.store.validation import ValidationFailed
from opengwasdb.ld.store.writer import write_variant_table

#: numpy's `open_memmap` ships untyped: the signature it has, written once. The call is unchanged.
_create_npy: Callable[..., np.memmap[Any, Any]] = np.lib.format.open_memmap


class SidecarWriter:
    """The shared variant writer plus adjustment data; never writes LD components
    (opengwas/ogld#91)."""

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
    ) -> None:
        self.path = root
        ranges = chromosome_ranges(variants.chrom)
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
            "basis": cov.basis.shape,
        }
        self.arrays = {
            name: _create_npy(
                root / "genotypes" / f"{name}.npy", mode="w+", dtype=dtype, shape=shapes[name]
            )
            for name, dtype in ARRAYS.items()
        }
        self.arrays["basis"][:] = cov.basis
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
        left = derive_alid_index(group, group.create_group(names.index.split("/")[-1]), names)
        made: dict[str, Any] = dict(
            provenance(sourced, self.cutter, self.count, Tally(), left_out=left)
        )
        made.update(
            {
                # 0.2.0 holds CPRA keys and records their form; a sorted table is 0.1.0's.
                "format_version": VERSION if "cpra_normal_form" in made else "0.1.0",
                "filesets": filesets,
                "inputs": inputs,
                "arrays": descriptors,
            }
        )
        # Counts describe materialised data only; no fictitious zero count of measured pairs.
        made["counts"] = {names.left_out: left}
        findings = validate_sidecar(self.path, self.root, made)
        if any(findings.values()):
            raise ValidationFailed(findings)
        self.root.attrs[KEY] = made
        derive_variant_companion(self.path, provenance_key=KEY, names=names)
        return cast(Provenance, made)
