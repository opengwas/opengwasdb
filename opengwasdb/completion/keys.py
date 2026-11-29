"""How a Reference Completion names a variant: by its source's key, ALID or CPRA (#517).

A completion unions its source's variants with its panel's by key (ADR 0022): a 0.3 source's
ALIDs with panel rows keyed by ALID, a 0.4.0 source's CPRAs with panel rows keyed by CPRA
(`ld_panel.load_block`'s `genome`), so one indel the panel and the source spell two ways is one
variant (ADR 0108 §10). Past that join a key is a string, `chrom:pos:A:B`, and the completion
reads it the same way in both series: `source_records` gives a source row as the 0.3 series'
record whose key fields hold its CPRA, REF, ALT and `source_cpra`, as a 0.4.0 build holds its
axis in `CanonicalVariant`s whose alleles are REF and ALT (`layouts/dense/build_vcf.py`), and
`axis_series` says under which series' names the completed axis is written.
"""

from __future__ import annotations

import numpy as np

from opengwasdb.store_reader.panel_axis import AnyVariantAxis
from opengwasdb.store_reader.variant_axis import VariantRecord
from opengwasdb.variants.axis import ALID_AXIS, CPRA_AXIS, AxisSeries, alid_record

#: Rows read from a 0.4.0 source's sidecars at a time.
_WINDOW = 1_000_000


def source_records(axis: AnyVariantAxis, *, cpra: bool) -> list[VariantRecord]:
    """Every row of a source's axis, in `variant_index` order, as the record a completion
    reads its source by: a 0.3 row as it is (`alid_record`, which refuses a 0.4.0 one); a
    0.4.0 row (``cpra``) with its CPRA as the key, REF and ALT as the key's alleles, in that
    order, and its `source_cpra` as the source key, read from the CPRA and `source_cpra`
    sidecars. A 0.4.0 row has no rsid of the source's own (spec §4.0): dbSNP's is #524's, and
    the 0.4.0 reader does not name it yet, so it is not asked."""
    if not cpra:
        return [alid_record(record) for record in axis.all()]
    if not axis.keys_are_cpra:
        raise WrongSeriesAxis(
            f"{axis.store_path} is keyed by ALID, where a 0.4.0 source is keyed by CPRA"
        )
    records: list[VariantRecord] = []
    for start in range(0, axis.n_variants, _WINDOW):
        rows = np.arange(start, min(start + _WINDOW, axis.n_variants), dtype=np.int64)
        identity = axis.identity_by_indices(rows, expect_space=axis.index_space)
        sources = axis.source_alids_by_indices(rows, expect_space=axis.index_space)
        positions = identity["position"].tolist()
        records.extend(
            VariantRecord(
                variant_index=row,
                alid=identity["cpra"][k],
                chromosome=identity["chromosome"][k],
                position=positions[k],
                effect_allele=identity["ref"][k],
                other_allele=identity["alt"][k],
                rsid=None,
                source_alid=sources[k],
            )
            for k, row in enumerate(rows.tolist())
        )
    return records


class WrongSeriesAxis(TypeError):
    """A source axis of the other series than the completion was started for."""


def axis_series(*, cpra: bool) -> AxisSeries:
    """The series a completed axis is written under: its source's (spec §21.4, §21.5)."""
    return CPRA_AXIS if cpra else ALID_AXIS
