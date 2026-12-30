"""What an Analysis's beta means beyond its scale: the effect labels (ADR 0128, spec §7b).

Three questions, answered apart. `stored_effect_scale` says what unit beta is in, and where
that is `source_units`, `effect_unit` spells the unit. `effect_type` says what beta
describes, and an interaction names its exposure. `effect_derivation` says how it was made.

The manifest's producer owns every one: a builder copies them and infers none. A blank is
"not known", never `additive` or `direct`. The columns are optional: a manifest without them
builds a Store without them, byte for byte as before.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from enum import StrEnum
from typing import Any

from opengwasdb.model.enums import (
    EffectDerivation,
    EffectType,
    OriginalSdMethod,
    SampleSizeKind,
    StoredEffectScale,
)

EFFECT_UNIT = "effect_unit"
EFFECT_TYPE = "effect_type"
EFFECT_EXPOSURE = "effect_exposure"
EFFECT_EXPOSURE_UNIT = "effect_exposure_unit"
EFFECT_DERIVATION = "effect_derivation"

#: In the order `analyses.tsv` holds them, after `stored_effect_scale`.
EFFECT_LABEL_COLUMNS: tuple[str, ...] = (
    EFFECT_UNIT, EFFECT_TYPE, EFFECT_EXPOSURE, EFFECT_EXPOSURE_UNIT, EFFECT_DERIVATION,
)

EFFECT_LABEL_VOCABULARIES: dict[str, type[StrEnum]] = {
    EFFECT_TYPE: EffectType,
    EFFECT_DERIVATION: EffectDerivation,
}

#: The types whose beta comes from a model with an exposure in it, so may name one.
_WITH_EXPOSURE = frozenset(
    {EffectType.INTERACTION.value, EffectType.MAIN_EFFECT_IN_INTERACTION_MODEL.value})

LOG_SCALES = frozenset({StoredEffectScale.LOG_OR.value, StoredEffectScale.LOG_HAZARD.value})


def _cell(row: Mapping[str, str | None], name: str) -> str:
    return row.get(name) or ""


def effect_label_faults(row: Mapping[str, str | None]) -> Iterator[str]:
    """Why a manifest or `analyses.tsv` row's effect labels contradict each other or its
    scale, one reason each; none for a row that has none and is not in source units. A value
    outside a vocabulary is not judged here (`unknown_labels`)."""
    named = f"analysis {row.get('analysis_id') or ''!r}"
    for name in EFFECT_LABEL_COLUMNS:
        value = _cell(row, name)
        if value != value.strip():
            yield f"{named} has a padded {name} {value!r}"
    yield from _unit_faults(row, named)
    yield from _exposure_faults(row, named)


def _unit_faults(row: Mapping[str, str | None], named: str) -> Iterator[str]:
    """Source units say which and claim no SD; any other scale is its own unit."""
    scale, unit = _cell(row, "stored_effect_scale"), _cell(row, EFFECT_UNIT)
    method = _cell(row, "original_sd_method")
    if scale != StoredEffectScale.SOURCE_UNITS.value:
        if unit:
            yield (
                f"{named} has {EFFECT_UNIT}={unit!r} but stored_effect_scale={scale!r}, "
                "which is its unit"
            )
        return
    if not unit.strip():
        yield (
            f"{named} has stored_effect_scale={scale!r} but no {EFFECT_UNIT}: an effect in "
            "its source's units says which"
        )
    if method != OriginalSdMethod.UNAVAILABLE.value:
        yield (
            f"{named} has stored_effect_scale={scale!r} but original_sd_method={method!r}: "
            "source units are for a trait whose SD is not known, so its method is "
            f"{OriginalSdMethod.UNAVAILABLE.value!r}"
        )


def _exposure_faults(row: Mapping[str, str | None], named: str) -> Iterator[str]:
    """An interaction names its exposure, and only a model with one does."""
    kind, exposure = _cell(row, EFFECT_TYPE), _cell(row, EFFECT_EXPOSURE)
    if kind == EffectType.INTERACTION.value and not exposure.strip():
        yield f"{named} has {EFFECT_TYPE}={kind!r} but no {EFFECT_EXPOSURE}"
    if exposure and kind not in _WITH_EXPOSURE:
        yield (
            f"{named} names {EFFECT_EXPOSURE} {exposure!r} but its {EFFECT_TYPE} is "
            f"{kind!r}, which has none"
        )
    if _cell(row, EFFECT_EXPOSURE_UNIT) and not exposure:
        yield f"{named} has {EFFECT_EXPOSURE_UNIT} but no {EFFECT_EXPOSURE}"


def unknown_labels(row: Mapping[str, str | None]) -> Iterator[str]:
    """Each controlled label of ``row`` that is outside its vocabulary."""
    for name, vocabulary in EFFECT_LABEL_VOCABULARIES.items():
        value = row.get(name) or ""
        if value and value not in {member.value for member in vocabulary}:
            yield (
                f"analysis {row.get('analysis_id') or ''!r} has invalid {name} {value!r}; "
                f"expected one of {', '.join(member.value for member in vocabulary)}, or blank "
                "where it is not known"
            )


def read_effect_labels(row: Mapping[str, str | None], analysis_id: str) -> dict[str, Any]:
    """A manifest row's effect labels as an `Analysis` holds them: None where the manifest
    has no such column. Refused, naming the Analysis, where they are unknown or contradict."""
    named = {**row, "analysis_id": analysis_id}
    for reason in (*unknown_labels(named), *effect_label_faults(named)):
        raise ValueError(reason)
    return {name: (row[name] or "") if name in row else None for name in EFFECT_LABEL_COLUMNS}


def counts_marked_missing(row: Mapping[str, str | None]) -> bool:
    """Whether a log odds or log hazard row says its case counts are not known: it has
    neither, and its `sample_size_kind` is stated and does not claim them (`case_control`)."""
    return (
        row.get("stored_effect_scale") in LOG_SCALES
        and not row.get("n_cases") and not row.get("n_controls")
        and (row.get("sample_size_kind") or "") not in ("", SampleSizeKind.CASE_CONTROL.value)
    )
