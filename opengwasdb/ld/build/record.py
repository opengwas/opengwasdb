"""What a build records about itself: its inputs, settings, diagnostic and cost (ld-store §7).

What only the build knows is assembled in one place and handed to `StoreWriter.finish`, which
adds what the store derives from itself and writes it beside the arrays it describes
(CONTRIBUTING.md, "When a coupled operation can be half-done, make it one function"). It holds
counts, hashes and settings, never a sample identifier or a per-sample value.
"""

from __future__ import annotations

import datetime
import hashlib
import importlib.metadata
import resource
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final, cast

import numpy as np
import zarr
from ogquery.ld.format import (
    Adjustment,
    Build,
    Panel,
    PcCheck,
    PcDiagnostic,
    Source,
    VariantFilters,
)

from opengwasdb.ld.build.alleles import Sexes
from opengwasdb.ld.build.variant_set import PASSING_FILTERS
from opengwasdb.ld.format import Sourced
from opengwasdb.variants.ploidy import MALE_X_CODING, NON_AUTOSOMES, X_PARS
from opengwasdb.version import __version__

_STATUS: Final = Path("/proc/self/status")
_CLEAR_REFS: Final = Path("/proc/self/clear_refs")


@dataclass
class Cost:
    """The build's wall time and peak memory.

    On Linux the process's peak resident set ("high water mark") is reset when the build
    starts, so the peak is this build's, not that of whatever ran in the process before it;
    elsewhere it is the process's peak so far, an upper bound.
    """

    started: float = field(default_factory=time.perf_counter)
    reset: bool = False

    @classmethod
    def start(cls) -> Cost:
        try:
            _CLEAR_REFS.write_text("5")
        except OSError:
            return cls()
        return cls(reset=True)

    def peak_bytes(self) -> int:
        if self.reset:
            for line in _STATUS.read_text().splitlines():
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) * 1024
        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024

    def record(self, threads: int) -> Build:
        return {
            "created_at": datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "wall_seconds": time.perf_counter() - self.started,
            "peak_memory_bytes": self.peak_bytes(),
            "threads": threads,
        }


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 24), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source(description: str, files: list[Path]) -> Source:
    """`source`: the genotype files by name, each with its SHA-256."""
    return {
        "kind": "genotypes",
        "description": description,
        "sha256": {path.name: sha256(path) for path in files},
    }


def variant_filters(mac_min: int, info_min: float | None) -> VariantFilters:
    return {
        "filter": list(PASSING_FILTERS),
        "mac_min": mac_min,
        "info_min": info_min,
        "autosomes_only": True,
    }


def with_ploidy(filters: VariantFilters, ploidy: dict[str, object] | None) -> VariantFilters:
    """`filters` for a build holding X, Y or MT (`ploidy` from `ploidy_record`): not
    `autosomes_only`, and how it counted their copies under `ploidy` (ld-store §7, ADR 0109).
    Unchanged for an autosome build (`ploidy` None)."""
    if ploidy is None:
        return filters
    return cast(VariantFilters, {**filters, "autosomes_only": False, "ploidy": ploidy})


def ploidy_record(
    chromosomes: list[str], sexes: Sexes, mac_min_haploid: int
) -> dict[str, object] | None:
    """`variant_filters.ploidy` for a build whose Variant Set holds X, Y or MT, else None: the
    non-autosomes built, the sexes counted, the male X coding, the PARs and the haploid floor."""
    others = [c for c in chromosomes if c in NON_AUTOSOMES]
    if not others:
        return None
    return {
        "chromosomes": others,
        "sex_source": "psam SEX (1 male, 2 female)",
        "males": sexes.males,
        "females": sexes.females,
        "male_x_coding": MALE_X_CODING,
        "x_pars_grch38": [list(par) for par in X_PARS],
        "mac_min_haploid": mac_min_haploid,
    }


def adjustment(
    covariates: list[str],
    k_target: int,
    k_min: int,
    pc_file: tuple[str, str] | None,
    pc_check: PcCheck | None,
) -> Adjustment:
    """`adjustment`. With no PC File read (k = 0), `k_min`, `pc_file` and `pc_check` are null:
    the minimum applies only when PCs are used (ld-store §7)."""
    if pc_file is None:
        return {
            "covariates": [],
            "k": 0,
            "k_target": k_target,
            "k_min": None,
            "pc_file": None,
            "pc_check": None,
        }
    digest, declared = pc_file
    return {
        "covariates": list(covariates),
        "k": len(covariates),
        "k_target": k_target,
        "k_min": k_min,
        "pc_file": {"sha256": digest, "source": declared},
        "pc_check": pc_check,
    }


@dataclass(frozen=True)
class Head:
    """What the LD was computed from: the genotypes, the panel and the filters' settings."""

    source: Source
    panel: Panel
    variant_filters: VariantFilters


@dataclass(frozen=True)
class Made:
    """What the build made that only it knows: the Variant Set's drops and the PC Diagnostic."""

    dropped: dict[str, int]
    diagnostic: PcDiagnostic | None


def software() -> dict[str, str]:
    return {
        "ogld": __version__,
        "numpy": np.__version__,
        "zarr": zarr.__version__,
        "pgenlib": importlib.metadata.version("pgenlib"),
    }


def sourced(head: Head, adjusted: Adjustment, made: Made, build: Build) -> Sourced:
    """What only the build knows of the store's provenance (ld-store §7). `StoreWriter.finish` adds
    what the store derives from itself: the encoding, the distances, t_far and its floor, the
    counts and the Variant Set's size (ogld#17)."""
    return {
        "source": head.source,
        "panel": head.panel,
        "reference_assembly": "GRCh38",
        "variant_filters": head.variant_filters,
        "variants_dropped": dict(made.dropped),
        "adjustment": adjusted,
        "pc_diagnostic": made.diagnostic,
        "software": software(),
        "build": build,
    }
