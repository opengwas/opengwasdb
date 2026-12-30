"""The `known_sd` basis of `rescale-effects`: an Analysis put on the SD Units of a trait whose
SD is known, not measured from its cells (ADR 0122, amendment of 30 December 2026).

An interaction's SE depends on how common its exposure is, so the SD its cells imply, which a
build divided it by, is not its trait's, and no basis that reads cells can correct it. Its
trait's SD is published, or its authors standardised the trait, which is an SD of 1. The row
states that SD and the evidence for it.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from typing import Any

from opengwasdb.model.enums import OriginalSdMethod, StoredEffectScale

TRAIT_SD = "trait_sd"
TRAIT_SD_EVIDENCE = "trait_sd_evidence"
#: What a row states for a trait its authors standardised before their model.
STANDARDISED = "1"
_DECIMAL = re.compile(r"(?:0|[1-9][0-9]*)(?:\.[0-9]*[1-9])?")


def stated_sd(row: Mapping[str, str], *, wanted: bool) -> tuple[str, str]:
    """A row's `trait_sd` and its evidence, or two blanks where its basis is another and it
    states neither. Refused: either on another basis, or one that `faults` finds wrong."""
    sd, evidence = row.get(TRAIT_SD, ""), row.get(TRAIT_SD_EVIDENCE, "")
    if not wanted:
        if sd or evidence:
            raise ValueError(f"{TRAIT_SD} and {TRAIT_SD_EVIDENCE} are stated for known_sd only")
        return "", ""
    for fault in faults(sd, evidence):
        raise ValueError(f"known_sd: {fault}")
    return sd, evidence


def _is_sd(value: Any) -> bool:
    return isinstance(value, str) and bool(_DECIMAL.fullmatch(value)) and float(value) > 0


def _is_line(value: Any) -> bool:
    """Words on one line: no control character, and not blank."""
    return isinstance(value, str) and bool(value.strip()) and not any(ord(c) < 32 for c in value)


def faults(sd: Any, evidence: Any) -> list[str]:
    """Why ``sd`` is not a trait's SD as a row writes it, or ``evidence`` does not state it: the
    number itself, and for `STANDARDISED` any words."""
    if not _is_sd(sd):
        return [f"its {TRAIT_SD} {sd!r} is no SD: a plain positive decimal, 1 for a trait its "
                "authors standardised"]
    if not _is_line(evidence):
        return [f"its {TRAIT_SD_EVIDENCE} is {evidence!r}, not where that SD is stated"]
    if sd != STANDARDISED and not re.search(rf"(?<![\d.]){re.escape(sd)}(?!\.?\d)", evidence):
        return [f"its {TRAIT_SD_EVIDENCE} does not state its {TRAIT_SD} {sd}"]
    return []


def known_sd_factor(target: str, held: Mapping[str, str], divided_by: float | None,
                    sd: str) -> float:
    """What the SE is multiplied by: the SD a build divided it by, if any, over the trait's."""
    scale = held.get("stored_effect_scale", "")
    if not target == scale == StoredEffectScale.SD.value:
        raise ValueError(
            f"known_sd corrects the SD of an 'sd' Analysis, not {scale!r} to {target!r}")
    if held.get("original_sd_method", "") == OriginalSdMethod.SOURCE_PROVIDED.value:
        raise ValueError("known_sd: it was divided by an SD its source provided already")
    return (divided_by or 1.0) / float(sd)


def known_sd_columns(sd: str) -> dict[str, str]:
    """The SD columns a build writes that is given ``sd``: a source's, or, for a trait
    standardised before its model, none, declared standardised."""
    if sd == STANDARDISED:
        return {"original_effect_scale": StoredEffectScale.SD.value, "original_sd": "",
                "original_sd_method": OriginalSdMethod.DECLARED_STANDARDISED.value,
                "original_sd_dispersion": ""}
    return {"original_sd": sd, "original_sd_method": OriginalSdMethod.SOURCE_PROVIDED.value,
            "original_sd_dispersion": ""}


def known_sd_line_agrees(line: Mapping[str, Any]) -> bool:
    """Whether a `known_sd` line's factor and columns are the ones its `trait_sd` gives."""
    was, now, sd = line["from"], line["to"], line[TRAIT_SD]
    if faults(sd, line[TRAIT_SD_EVIDENCE]):
        return False
    try:
        divided_by = float(was["original_sd"]) if was["original_sd"] else None
        factor = known_sd_factor(now["stored_effect_scale"], was, divided_by, sd)
    except ValueError:
        return False
    return math.isclose(line["factor"], factor, rel_tol=1e-12) and all(
        now[key] == value for key, value in known_sd_columns(sd).items())


__all__ = [
    "STANDARDISED", "TRAIT_SD", "TRAIT_SD_EVIDENCE", "faults", "known_sd_columns",
    "known_sd_factor", "known_sd_line_agrees", "stated_sd",
]  # fmt: skip
