"""How a Reference Completion names a variant: by its source's key, ALID or CPRA (#517).

A completion unions its source's variants with its panel's by key (ADR 0022): a 0.3 source's
ALIDs with panel rows keyed by ALID, a 0.4.0 source's CPRAs with panel rows keyed by CPRA
(`ld_panel.load_block`'s `genome`), so one indel the panel and the source spell two ways is one
variant (ADR 0108 §10). Past that join a key is a string, `chrom:pos:A:B`. The
alleles are kept in key order, which is REF then ALT for CPRA, and the
axis writer names the columns according to the source series.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import NamedTuple

import numpy as np

from opengwasdb.store_reader.panel_axis import AnyVariantAxis
from opengwasdb.variants.axis import ALID_AXIS, CPRA_AXIS, AxisSeries, alid_record

#: Rows read from a 0.4.0 source's sidecars at a time.
_WINDOW = 1_000_000


class SourceVariant(NamedTuple):
    """A source row with its two alleles in key order."""

    variant_index: int
    key: str
    chromosome: str
    position: int
    first_allele: str
    second_allele: str
    rsid: str | None
    source_key: str | None


def source_records(axis: AnyVariantAxis, *, cpra: bool) -> Iterator[SourceVariant]:
    """Read source rows through the reader's sidecars. At 0.4.0 the reader
    does not name rsids yet (#524), so only the CPRA and source CPRA are asked."""
    if not cpra:
        for v in map(alid_record, axis.records()):
            yield SourceVariant(
                v.variant_index, v.alid, v.chromosome, v.position,
                v.effect_allele, v.other_allele, v.rsid, v.source_alid,
            )
        return
    _require_cpra_keyed(axis)
    for start in range(0, axis.n_variants, _WINDOW):
        rows = np.arange(start, min(start + _WINDOW, axis.n_variants), dtype=np.int64)
        identity = axis.identity_by_indices(rows, expect_space=axis.index_space)
        sources = axis.source_alids_by_indices(rows, expect_space=axis.index_space)
        positions = identity["position"].tolist()
        for k, row in enumerate(rows.tolist()):
            yield SourceVariant(
                row, identity["cpra"][k], identity["chromosome"][k], positions[k],
                identity["ref"][k], identity["alt"][k], None, sources[k],
            )


def source_keys(axis: AnyVariantAxis, *, cpra: bool) -> list[str]:
    """Each row's key, in row order: `source_records`' ``key`` alone. At 0.4.0 the axis's
    own key index names each row's CPRA, a window at a time, without the coordinates,
    alleles and source CPRA a record parses and reads beside it (#593); a row it leaves
    without a key is refused, never skipped. A 0.3 axis's keys are its records'."""
    if not cpra:
        return [row.key for row in source_records(axis, cpra=False)]
    _require_cpra_keyed(axis)
    keys: list[str] = []
    for start in range(0, axis.n_variants, _WINDOW):
        rows = np.arange(start, min(start + _WINDOW, axis.n_variants), dtype=np.int64)
        window = axis.alid_index.alids(rows, expect_space=axis.index_space).tolist()
        if None in window:
            raise ValueError(
                f"row {start + window.index(None)} of {axis.store_path} has no key in its "
                "key index")
        keys.extend(window)
    return keys


def _require_cpra_keyed(axis: AnyVariantAxis) -> None:
    if not axis.keys_are_cpra:
        raise WrongSeriesAxis(
            f"{axis.store_path} is keyed by ALID, where a 0.4.0 source is keyed by CPRA"
        )


class WrongSeriesAxis(TypeError):
    """A source axis of the other series than the completion was started for."""


def axis_series(*, cpra: bool) -> AxisSeries:
    """The series a completed axis is written under: its source's (spec §21.4, §21.5)."""
    return CPRA_AXIS if cpra else ALID_AXIS
