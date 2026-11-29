"""A borrowed PC Check: how a build of Y or MT alone is PC-adjusted (ADR 0109, D5).

Y and MT regress out the same autosomal PCs as the ancestry's main Store (owner ruling of 29
November 2026), but a Store of either alone has no autosomal window, so the PC Check cannot run
on it: it found "no 4 Mb window" on real EUR Y. In place of running it, such a build records the
main Store's passed check, read here from that Store's provenance, and the Store it came from
(`adjustment.pc_check_from`). It never records a fresh result.

The main Store lends its check only when it is the same check this build would have judged: one
PC File (by SHA-256), one target k, one k_min and one ancestry; each mismatch is refused by the
field that differs. A Store that ran no check (k = 0, or an import), one whose recorded check did
not pass, and one whose check is itself borrowed lend none.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, cast

from ogquery.ld.format import InputError, PcCheck, PcScan
from ogquery.ld.query.kind import open_kind

from opengwasdb.ld.build import pc_check
from opengwasdb.ld.format import PcCheckFrom, provenance_sha256

_MISSING: Final = object()


@dataclass(frozen=True)
class Borrowed:
    """The main Store's passed check, the covariates it chose, and the Store it is from."""

    check: PcCheck
    covariates: list[str]
    kept: int
    origin: PcCheckFrom


@dataclass(frozen=True)
class Asked:
    """What this build would have judged: its PC File's SHA-256, k, k_min and ancestry."""

    pc_sha256: str
    k_target: int
    k_min: int
    ancestry: str


def _at(record: Mapping[str, Any], key: str) -> Any:
    node: Any = record
    for part in key.split("."):
        if not isinstance(node, Mapping) or part not in node:
            return _MISSING
        node = node[part]
    return node


def borrow(location: Path, asked: Asked, panel: str) -> Borrowed:
    """The PC Check the Store at `location` ran and passed, judged against `asked`; refused, by
    the field, when it is not the check this build would have run."""
    kinded = open_kind(location)
    record = kinded.record()
    where = f"panel {panel}: the PC Check borrowed from {location}"
    if not isinstance(record, dict):
        raise InputError(f"{where}: it records no provenance, so it lends no PC Check")
    origin = _at(record, "adjustment.pc_check_from")
    if origin is not _MISSING:
        lender = origin.get("panel_id") if isinstance(origin, dict) else origin
        raise InputError(
            f"{where}: its check is itself borrowed, from {lender}; borrow it from the Store that "
            "ran it (ADR 0109, D5)"
        )
    check = _at(record, "adjustment.pc_check")
    if not isinstance(check, dict) or not isinstance(_at(record, "adjustment.pc_file"), dict):
        raise InputError(
            f"{where}: that Store ran no PC Check (k = 0, or an import), so it lends none"
        )
    _require_same(record, asked, where)
    covariates, kept = _passed(record, check, where)
    # The record's own shape is `provenance.complete`'s to judge; here it is the check's record.
    return Borrowed(cast(PcCheck, check), covariates, kept, _origin(kinded.kind, record))


def _require_same(record: Mapping[str, Any], asked: Asked, where: str) -> None:
    """The check is this build's only when it judged the same PCs by the same settings."""
    wanted = {
        "adjustment.pc_file.sha256": asked.pc_sha256,
        "adjustment.k_target": asked.k_target,
        "adjustment.k_min": asked.k_min,
        "panel.ancestry": asked.ancestry,
    }
    for key, value in wanted.items():
        recorded = _at(record, key)
        if recorded != value:
            shown = "nothing" if recorded is _MISSING else repr(recorded)
            raise InputError(
                f"{where}: its {key} is {shown}, and this build's is {value!r}; a check is "
                "borrowed only by a build that would have judged the same PCs (ADR 0109, D5)"
            )


def _passed(
    record: Mapping[str, Any], check: Mapping[str, Any], where: str
) -> tuple[list[str], int]:
    """The covariates the check chose, when its record shows it passed by the PC Check's own rule
    (`pc_check.choose`): at least k_min PCs kept, and the covariates the first up to k_target of
    them, in order (build-inputs §8)."""
    scan = check.get("scan")
    entries = [s for s in scan if isinstance(s, dict)] if isinstance(scan, list) else []
    k_min, k_target = _at(record, "adjustment.k_min"), _at(record, "adjustment.k_target")
    covariates = _at(record, "adjustment.covariates")
    try:
        chosen, kept = pc_check.choose(
            cast(list[PcScan], entries), k_target=k_target, k_min=k_min
        )
    except InputError as refused:
        raise InputError(f"{where}: its check did not pass: {refused}") from refused
    if covariates != chosen:
        raise InputError(
            f"{where}: its check did not pass: it records the covariates {covariates}, and the "
            f"first up to k_target {k_target} PCs it kept are {chosen} (build-inputs §8)"
        )
    return list(chosen), kept


def _origin(kind: str, record: Mapping[str, Any]) -> PcCheckFrom:
    return {
        "kind": kind,
        "panel_id": str(_at(record, "panel.id")),
        "ancestry": str(_at(record, "panel.ancestry")),
        "samples_sha256": str(_at(record, "panel.samples_sha256")),
        "format_version": str(_at(record, "format_version")),
        "provenance_sha256": provenance_sha256(record),
    }


__all__ = ["Asked", "Borrowed", "borrow"]
