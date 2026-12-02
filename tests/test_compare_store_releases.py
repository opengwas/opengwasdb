"""`benchmarks/compare_store_releases.py` refuses to align two releases it cannot (#322).

Two releases on different Reference Assemblies can spell the same coordinate string;
aligned by it, they would compare different loci as one variant.
"""

from __future__ import annotations

import pytest


def _release(directory, rows, *, reference_assembly="GRCh38"):

    from dense_sources import build_dense_from_records

    from opengwasdb.layouts.dense.build import NormalisedAssociation
    from opengwasdb.variants import CanonicalVariant

    records = [
        NormalisedAssociation(
            analysis_id=f"a{column}",
            variant=CanonicalVariant("1", position, effect, other),
            z=zs[column],
            se=0.125 * (column + 1),
            eaf=eaf,
        )
        for position, effect, other, zs, eaf in rows
        for column in range(2)
    ]
    store = directory / "store.opengwasdb"
    build_dense_from_records(
        records, store, store_id="aligned", release_id="aligned-v1",
        reference_assembly=reference_assembly,
    )
    return store


def _alids(store):
    from opengwasdb.variants.axis import VariantAxis

    axis = VariantAxis(store)
    try:
        return [
            axis.by_index(row, expect_space=axis.index_space).alid for row in range(axis.n_variants)
        ]
    finally:
        axis.close()


def test_cross_assembly_alignment_refuses_equal_coordinate_strings(tmp_path):
    from benchmarks.compare_store_releases import compare_aligned
    from opengwasdb.store_reader.manifest import StoreManifest

    rows = [(1, "A", "G", (0.5, -0.5), 0.25)]
    left = _release(tmp_path / "left", rows)
    right = _release(tmp_path / "right", rows, reference_assembly="GRCh37")
    assert _alids(left) == _alids(right) == ["1:1:A:G"]
    assert StoreManifest.load(left).reference_assembly == "GRCh38"
    assert StoreManifest.load(right).reference_assembly == "GRCh37"

    with pytest.raises(SystemExit, match="Reference Assembly.*GRCh38.*GRCh37"):
        compare_aligned(left, right)


