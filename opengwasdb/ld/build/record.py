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
from typing import Any, Final, cast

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
from opengwasdb.ld.format import (
    Conversion,
    CpraNormalFormEntry,
    PcCheckFrom,
    Ploidy,
    Sourced,
    XDrops,
)
from opengwasdb.ld.format.provenance import is_count, is_digest
from opengwasdb.variants.ploidy import MALE_X_CODING, NON_AUTOSOMES, X_PARS
from opengwasdb.version import __version__

#: A Y or MT conversion's record beside its fileset (`haploid.convert`), and its key holding
#: what the build's provenance records of it.
CONVERSION_SUFFIX: Final = ".conversion.json"
#: An X conversion's record of the non-PAR sites it dropped, beside its fileset
#: (`conversion.convert_x`).
X_DROPS_SUFFIX: Final = ".x-male-het.json"
X_DUPLICATES_SUFFIX: Final = ".x-duplicates.json"
#: The chromosomes a fileset holds only as `haploid.convert` made it, by the owner's rule.
CONVERTED: Final = ("Y", "MT")
#: Those, and X, whose fileset must have its `convert_x` drop record: each is refused without
#: its record.
RECORDED: Final = ("X", *CONVERTED)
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
    conversions: dict[str, Conversion | XDrops],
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
        # ogquery types `Ploidy.conversions` as `dict[str, Conversion]`; X's `XDrops` is in it too.
        record["conversions"] = cast("dict[str, Any]", conversions)
    return record


def require_recorded(held: Mapping[Path, frozenset[str]], kept: list[str], panel: str) -> None:
    """Refuse a Genotype Store build that reads an X, Y or MT fileset but keeps no X, Y or MT row
    (an LD Store build does not call it): such a Store records no ploidy (ld-store §7), so the
    fileset's conversion would reach no record while the Store pinned the fileset, and validation
    could not tell it from one never converted (review 538c). `held` is each fileset's chromosomes,
    filtered out or not; `kept` those built."""
    if any(c in NON_AUTOSOMES for c in kept):
        return
    for pgen, names in held.items():
        mine = [c for c in NON_AUTOSOMES if c in names]
        if mine:
            raise InputError(
                f"panel {panel}: {pgen.name} holds {', '.join(mine)}, and no variant of it "
                "survived the filters, nor any other X, Y or MT: the Store would record no "
                "ploidy, and so not the fileset's conversion; build without it"
            )


def conversion_record(pgen: Path) -> Path:
    """Where a Y or MT conversion records itself beside its fileset (`haploid.convert`)."""
    return pgen.with_suffix(CONVERSION_SUFFIX)


def x_drops_record(pgen: Path) -> Path:
    """Where an X conversion records the sites it dropped beside its fileset (`convert_x`)."""
    return pgen.with_suffix(X_DROPS_SUFFIX)


def x_duplicates_record(pgen: Path) -> Path:
    """Where an X conversion records the duplicated records it kept once or dropped beside its
    fileset (`convert_x`): a sidecar, since `XDrops` is a Store format type (ADR 0109)."""
    return pgen.with_suffix(X_DUPLICATES_SUFFIX)


def conversions(
    pgens: list[Path],
    held: dict[Path, frozenset[str]],
    samples_sha256: Mapping[Path, str],
    panel: str,
) -> dict[str, Conversion | XDrops]:
    """Each fileset's conversion record, by the pgen's name, for those that have one: a Y or MT
    fileset's `Conversion` (its `provenance` key) or an X fileset's `XDrops`. `held` is the
    chromosomes each supplied fileset holds, filtered out or not. One holding X, Y or MT without
    its record is refused: it was made some other way than by the owner's rule (for X, before its
    drops were recorded), and its drops would reach no record, not even as zero. One holding X
    with Y or MT is refused, since one name could not carry both records. A fileset converted for
    other samples than the build reads it for (`samples_sha256`, by pgen: the build's keep, or
    the fileset's sample mask in a one-Store build, #538) is refused: its drops were counted over
    them."""
    found: dict[str, Conversion | XDrops] = {}
    for pgen in pgens:
        mine = held.get(pgen, frozenset())
        if "X" in mine and mine & set(CONVERTED):
            raise InputError(
                f"panel {panel}: {pgen.name} holds X with Y or MT; convert each to a fileset of "
                "its own, so that each has its record (ADR 0109)"
            )
        if "X" in mine:
            found[pgen.name] = _x_drops(pgen, samples_sha256[pgen], panel)
            continue
        made = conversion_of(pgen, panel)
        if made is None:
            _refuse_unconverted(pgen, conversion_record(pgen), bool(mine & set(RECORDED)), panel)
            continue
        _refuse_other_samples(pgen, cast(dict[str, object], made), samples_sha256[pgen], panel)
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


def _refuse_other_samples(
    pgen: Path, made: dict[str, object], samples_sha256: str, panel: str
) -> None:
    if made["samples_sha256"] != samples_sha256:
        counted = f"{made['samples']} " if "samples" in made else ""
        raise InputError(
            f"panel {panel}: {pgen.name} was converted for {counted}samples that are not the "
            f"build's; build it with its effective keep, {pgen.stem}.keep (ADR 0109)"
        )


def x_drops_whole(made: object) -> bool:
    """An X drop record is whole: the X chromosome and a rule; `dropped` a count equal to the
    sites', each naming its ID and at least one causing male; the kept samples' digest."""
    if not isinstance(made, dict) or not isinstance(made.get("sites"), list):
        return False
    return (
        _x_head(made)
        and made["dropped"] == len(made["sites"])
        and all(_whole_site(site) for site in made["sites"])
    )


def _x_head(made: dict[str, object]) -> bool:
    return (
        made.get("chromosome") == "X"
        and isinstance(made.get("rule"), str)
        and is_count(made.get("dropped"))
        and is_digest(made.get("samples_sha256"))
    )


def _whole_site(site: object) -> bool:
    if not isinstance(site, dict) or not isinstance(site.get("id"), str) or not site["id"]:
        return False
    iids = site.get("iids")
    return isinstance(iids, list) and bool(iids) and all(isinstance(i, str) and i for i in iids)


def x_drops_current(pgen: Path) -> bool:
    """`pgen`'s X drop record is there and whole: what a cached X conversion needs beside its
    stamp (`haploid.convert` likewise reads its record before reusing a fileset)."""
    path = x_drops_record(pgen)
    if not path.is_file():
        return False
    try:
        return x_drops_whole(json.loads(path.read_text()))
    except json.JSONDecodeError:
        return False


def _x_drops(pgen: Path, samples_sha256: str, panel: str) -> XDrops:
    """`pgen`'s `XDrops` from its drop record; the record is refused unless it is whole."""
    path = x_drops_record(pgen)
    if not path.is_file():
        _refuse_unconverted(pgen, path, True, panel)
    made = json.loads(path.read_text())
    if not x_drops_whole(made):
        raise InputError(f"panel {panel}: {path.name} holds no X drop record")
    _refuse_other_samples(pgen, made, samples_sha256, panel)
    ids = "".join(f"{site['id']}\n" for site in made["sites"]) or "\n"
    return {
        "chromosome": "X",
        "rule": made["rule"],
        "dropped": len(made["sites"]),
        "sites_sha256": hashlib.sha256(ids.encode()).hexdigest(),
        "samples_sha256": made["samples_sha256"],
    }


def _refuse_unconverted(pgen: Path, path: Path, converted: bool, panel: str) -> None:
    if converted:
        raise InputError(
            f"panel {panel}: {pgen.name} holds {' or '.join(RECORDED)} but has no {path.name}: "
            f"make it with the owner's conversion, which applies the rule and records its drops "
            f"(`opengwasdb ld convert` for Y and MT, `convert_x` for X; ADR 0109)"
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
