"""What an add to a Dense release is held to, and what it leaves on record (ADR 0125 §§2, 5).

The Increment was built on SOURCE's own Variant Axis (`build-dense-vcf --increment-of`), so
SOURCE is reopened by the owner its build and completion used (`DenseIncrementTarget`), with
every pin they checked, and must be the same release, byte for byte. What the splice needs
besides is that the two were completed alike, and that the Increment says how many rows it
lost for having no place on the axis: the lineage entry publishes that for good.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from typing import Any

from opengwasdb.layouts.dense.increment import (
    DENSE_BUILD_PINS,
    INCREMENT_ROWS,
    DenseIncrementTarget,
)
from opengwasdb.layouts.increment import BUILD_INPUTS, PinError, SourcePins
from opengwasdb.splice.add import (
    AddRefused,
    HeldRelease,
    cpra_build_faults,
    equal_faults,
    setting_faults,
)
from opengwasdb.store_reader.format import require_joinable

__all__ = [
    "INCREMENT_BUILD_INPUTS",
    "INCREMENT_ROWS",
    "dense_faults",
    "dense_lineage",
    "dense_pins",
    "spliced_build_inputs",
    "without_build_inputs",
]

#: The completion's settings an Increment's must equal, its panel's digest among them.
_COMPLETION = ("ancestry", "method", "min_cor", "pca_thresh", "r2_pred_basis",
               "ld_panel_digest")
#: The orientation check's.
_ORIENTATION = ("min_overlap", "min_variance", "allow_unverified")
#: The lineage entry's record of what the Increment's build read, whole.
INCREMENT_BUILD_INPUTS = "increment_build_inputs"
#: The `build_inputs` keys that name facts SOURCE itself never recorded and an attestation
#: gave (`spliced_build_inputs`).
ATTESTED = "attested"


def dense_pins(
    source: HeldRelease, increment: HeldRelease, record: Mapping[str, Any] | None,
    fingerprint: Mapping[str, Any],
) -> SourcePins:
    """SOURCE's pins as the Increment's build and completion held to them, taken again from
    SOURCE as it is now: refused where it is not the release the Increment was built for, by
    its content, or a ``record`` given is not the attestation it was built with."""
    try:
        require_joinable(source, increment)
        target = DenseIncrementTarget.reopened(increment.manifest.provenance, source.path)
        if target.fingerprint != fingerprint:
            raise PinError(f"{source.path} changed while the splice was planned")
        if record is not None:
            given = DenseIncrementTarget.open(source.path, record).pins.attested
            if given != target.pins.attested:
                raise PinError("the --source-record is not the attestation the Increment was "
                               "built with")
    except (KeyError, ValueError) as exc:
        raise AddRefused(str(exc)) from exc
    return target.pins


def dense_faults(
    source: HeldRelease, increment: HeldRelease, pins: SourcePins, ids: Sequence[str],
) -> Iterator[str]:
    """Each way the Increment's own records are not those of one built and completed for
    SOURCE."""
    mine, theirs = increment.manifest, source.manifest
    if mine.store_id != theirs.store_id:
        yield f"store_id: the Increment's {mine.store_id!r}, SOURCE's {theirs.store_id!r}"
    inputs = mine.provenance.get(BUILD_INPUTS)
    if not isinstance(inputs, Mapping):
        yield "the Increment records no build_inputs: it was not built for a splice"
        return
    yield from equal_faults("build_inputs.", {
        key: (inputs.get(key), pins.values[key]) for key in DENSE_BUILD_PINS})
    yield from cpra_build_faults(mine.provenance, inputs, pins, ids)
    yield from equal_faults("", {
        "reference_assembly": (mine.reference_assembly, theirs.reference_assembly),
        "association_coverage": (mine.association_coverage, theirs.association_coverage),
    })
    yield from setting_faults("completion", mine.provenance, theirs.provenance, _COMPLETION)
    # Recorded only where a completion capped its fit: neither recording it is agreement.
    yield from equal_faults("completion.", {"max_components": tuple(
        p.get("completion", {}).get("max_components")
        for p in (mine.provenance, theirs.provenance))})
    yield from setting_faults("eaf_orientation", mine.provenance, theirs.provenance,
                              _ORIENTATION)
    yield from _row_faults(mine.provenance, ids)


def _row_faults(provenance: Mapping[str, Any], ids: Sequence[str]) -> Iterator[str]:
    """`increment_rows` counts every Analysis's rows, read and off the axis."""
    held = provenance.get(INCREMENT_ROWS)
    rows = held.get("analyses") if isinstance(held, Mapping) else None
    counted = [row.get("analysis_id") for row in rows if _counts_its_rows(row)
               ] if isinstance(rows, list) else []
    if counted != list(ids):
        yield (f"{INCREMENT_ROWS}: does not say, for each of its Analyses in order, how many "
               "rows its source gave and how many had no row on SOURCE's axis")


def _counts_its_rows(row: Any) -> bool:
    return isinstance(row, Mapping) and all(
        type(row.get(key)) is int and row[key] >= 0 for key in ("rows_read", "off_axis"))


def dense_lineage(increment: HeldRelease) -> dict[str, Any]:
    """What the lineage entry keeps of the Increment: the rows each added Analysis lost for
    having no place on SOURCE's axis, and what its build read."""
    provenance = increment.manifest.provenance
    return {INCREMENT_ROWS: [dict(row) for row in provenance[INCREMENT_ROWS]["analyses"]],
            INCREMENT_BUILD_INPUTS: dict(provenance[BUILD_INPUTS])}


def without_build_inputs(provenance: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in provenance.items() if key != BUILD_INPUTS}


def spliced_build_inputs(
    source: Mapping[str, Any], increment: Mapping[str, Any], pins: SourcePins,
    kept: Sequence[str],
) -> dict[str, Any]:
    """The spliced release's `build_inputs`: what is true of all of it (spec §2c), so that the
    next Increment is pinned by it.

    - The pins (`DENSE_BUILD_PINS`), which SOURCE and the Increment share. One SOURCE never
      recorded, and an attestation gave, is named in `attested`.
    - `variant_reference_sha256`, where SOURCE recorded it: the axis is still SOURCE's.
    - `build_rules`, only where both were built under the same.
    - `source_assembly`, only where SOURCE recorded each of its own Analyses'.

    What this leaves out of the Increment's is in the lineage entry (`dense_lineage`)."""
    theirs, mine = dict(source.get(BUILD_INPUTS) or {}), increment[BUILD_INPUTS]
    out = {**theirs, **{key: pins.values[key] for key in DENSE_BUILD_PINS}}
    if "dbsnp_inputs" not in theirs:
        out[ATTESTED] = ["dbsnp_inputs"]
    if theirs.get("build_rules") != mine.get("build_rules"):
        out.pop("build_rules", None)
    if "source_assembly" in theirs:
        held = set(kept)
        out["source_assembly"] = [
            *(row for row in theirs["source_assembly"] if row["analysis_id"] in held),
            *mine["source_assembly"]]
    return out
