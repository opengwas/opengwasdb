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
import json
import resource
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final, cast

import numpy as np
import zarr
from ogquery.ld.format import (
    Adjustment,
    Build,
    InputError,
    Panel,
    PcCheck,
    PcDiagnostic,
    Source,
    VariantFilters,
)

from opengwasdb.ld.build.alleles import Sexes
from opengwasdb.ld.build.variant_set import PASSING_FILTERS
from opengwasdb.ld.format import Conversion, CpraNormalFormEntry, PcCheckFrom, Ploidy, Sourced
from opengwasdb.variants.ploidy import MALE_X_CODING, NON_AUTOSOMES, X_PARS
from opengwasdb.version import __version__

#: A Y or MT conversion's record beside its fileset (`haploid.convert`), and its key holding
#: what the build's provenance records of it.
CONVERSION_SUFFIX: Final = ".conversion.json"
#: The chromosomes a fileset holds only as `haploid.convert` made it, by the owner's rule.
CONVERTED: Final = ("Y", "MT")
CONVERSION_KEY: Final = "provenance"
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


def variant_filters(mac_min: int, info_min: float | None, ploidy: Ploidy | None) -> VariantFilters:
    """The filters a build applied; for a build holding X, Y or MT (`ploidy` from
    `ploidy_record`), not `autosomes_only`, and how it counted their copies (ld-store §7)."""
    filters: VariantFilters = {
        "filter": list(PASSING_FILTERS),
        "mac_min": mac_min,
        "info_min": info_min,
        "autosomes_only": ploidy is None,
    }
    if ploidy is None:
        return filters
    filters["ploidy"] = ploidy
    return filters


def ploidy_record(
    chromosomes: list[str],
    sexes: Sexes,
    mac_min_haploid: int,
    conversions: dict[str, Conversion],
) -> Ploidy | None:
    """`variant_filters.ploidy` for a build whose Variant Set holds X, Y or MT, else None: the
    non-autosomes built, the sexes counted, the male X coding, the PARs, the haploid floor and
    each converted fileset's `Conversion`. The sexes are None, not 0, when any kept sample's is
    unknown: a build of MT needs none, and 0 would say there are no males."""
    others = [c for c in chromosomes if c in NON_AUTOSOMES]
    if not others:
        return None
    known = bool(sexes.known.all())
    record: Ploidy = {
        "chromosomes": others,
        "sex_source": "psam SEX (1 male, 2 female)",
        "males": sexes.males if known else None,
        "females": sexes.females if known else None,
        "male_x_coding": MALE_X_CODING,
        "x_pars_grch38": [list(par) for par in X_PARS],
        "mac_min_haploid": mac_min_haploid,
    }
    if conversions:
        record["conversions"] = conversions
    return record


def conversion_record(pgen: Path) -> Path:
    """Where a Y or MT conversion records itself beside its fileset (`haploid.convert`)."""
    return pgen.with_suffix(CONVERSION_SUFFIX)


def conversions(
    pgens: list[Path], converted: set[Path], samples_sha256: Mapping[Path, str], panel: str
) -> dict[str, Conversion]:
    """Each fileset's conversion record (its `provenance` key), by the pgen's name, for those
    that have one. A fileset in `converted` (it holds Y or MT) without one is refused: it was
    made some other way than by the owner's rule, and its drops would reach no record. A
    fileset converted for other samples than the build reads it for (`samples_sha256`, by pgen:
    the build's keep, or the fileset's sample mask in a one-Store build, #538) is refused: its
    drops were counted over them."""
    found: dict[str, Conversion] = {}
    for pgen in pgens:
        made = conversion_of(pgen, panel)
        if made is None:
            _refuse_unconverted(pgen, conversion_record(pgen), converted, panel)
            continue
        if made["samples_sha256"] != samples_sha256[pgen]:
            raise InputError(
                f"panel {panel}: {pgen.name} was converted for {made['samples']} samples that are "
                f"not the build's; build it with its effective keep, {pgen.stem}.keep (ADR 0109)"
            )
        found[pgen.name] = made
    return found


def conversion_of(pgen: Path, panel: str) -> Conversion | None:
    """The conversion record beside `pgen` (its `provenance` key), or None where there is none;
    one that is there but not a whole record is refused, naming it. The one reader of it: a
    build's plan takes a Y or MT fileset's sample mask from it, and provenance its counts."""
    path = conversion_record(pgen)
    if not path.is_file():
        return None
    made = json.loads(path.read_text()).get(CONVERSION_KEY)
    if not isinstance(made, dict) or set(made) != Conversion.__required_keys__:
        raise InputError(f"panel {panel}: {path.name} holds no conversion record")
    return cast(Conversion, made)


def _refuse_unconverted(pgen: Path, path: Path, converted: set[Path], panel: str) -> None:
    if pgen in converted:
        raise InputError(
            f"panel {panel}: {pgen.name} holds {' or '.join(CONVERTED)} but has no {path.name}: "
            f"make it with `opengwasdb ld convert`, which applies the owner's rule and records "
            f"its drops (ADR 0109)"
        )


def adjustment(
    covariates: list[str],
    k_target: int,
    k_min: int,
    pc_file: tuple[str, str] | None,
    pc_check: PcCheck | None,
    pc_check_from: PcCheckFrom | None = None,
) -> Adjustment:
    """`adjustment`. With no PC File read (k = 0), `k_min`, `pc_file` and `pc_check` are null:
    the minimum applies only when PCs are used (ld-store §7). A build that borrowed its check adds
    `pc_check_from`, the Store that ran it (ADR 0109, D5)."""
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
    made: Adjustment = {
        "covariates": list(covariates),
        "k": len(covariates),
        "k_target": k_target,
        "k_min": k_min,
        "pc_file": {"sha256": digest, "source": declared},
        "pc_check": pc_check,
    }
    if pc_check_from is None:
        return made
    # ogquery's Adjustment has no `pc_check_from`: readers ignore a key they do not read.
    return cast(Adjustment, {**made, "pc_check_from": dict(pc_check_from)})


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
    #: The `cpra_normal_form` the store records: the Byte Genome's sequence digest (#462).
    form: CpraNormalFormEntry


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
        "cpra_normal_form": made.form,
    }
