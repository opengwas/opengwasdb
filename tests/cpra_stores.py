"""Reading a 0.4.0 test Store back, and writing the GWAS-SSF sources its studies use (#517).

Every builder's 0.4.0 test reads its Store through ogquery's 0.4.0 reader, never through
what the builder computed: `values` gives each (CPRA, Analysis) cell, `source_cpras` each
row's `source_cpra`, and `dropped` the Admission Record's counts by Analysis.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from ogquery.indexed import IndexedSubset, open_indexed_subset
from ogquery.release import open_release, release_arrays

from opengwasdb.admission import admission_record_for
from opengwasdb.layouts.dense.indexed_subsets import validate_indexed_subsets

#: A GWAS-SSF row: (chromosome, position, other allele, effect allele, beta, SE, EAF).
SsfRow = tuple[str, int, str, str, float, float, float]
_SSF_HEADER = (
    "chromosome\tbase_pair_location\teffect_allele\tother_allele\tbeta"
    "\tstandard_error\teffect_allele_frequency\tp_value"
)


def values(store: Path) -> dict[str, tuple[str, float, float]]:
    """Every (CPRA, Analysis) cell the release holds, read through ogquery's 0.4.0 reader,
    as ``{cpra: (analysis, z, eaf)}``: each CPRA has one cell in these studies."""
    release = open_release(store)
    axis = release.variant_axis(aliases=False)
    assert axis.keys_are_cpra
    rows = np.arange(axis.n_variants, dtype=np.int64)
    cpras = list(axis.identity_by_indices(rows, expect_space=axis.index_space)["cpra"])
    out: dict[str, tuple[str, float, float]] = {}
    with release.query() as q:
        ids = [row["analysis_id"] for row in q.analyses_table().values()]
        found = q.lookup(cpras, ids)
        for k in range(found.count):
            cpra = cpras[int(found["variant_index"][k])]
            analysis = ids[int(found["analysis_index"][k])]
            assert cpra not in out, f"{cpra} has one cell in this study"
            out[cpra] = (analysis, float(found["z"][k]), float(found["eaf"][k]))
    return out


def assert_values(got: dict[str, tuple[str, float, float]], want: dict[str, Any]) -> None:
    """``got`` (`values`) is ``want``, each z and EAF to the encoding's precision."""
    assert sorted(got) == sorted(want)
    for cpra, (analysis, z, eaf) in want.items():
        assert got[cpra][0] == analysis, cpra
        assert got[cpra][1] == pytest.approx(z, abs=1e-3), cpra
        assert got[cpra][2] == pytest.approx(eaf, abs=1e-3), cpra


def assert_subset(
    store: Path, name: str, members: list[str], analysis: int,
    statistics: tuple[list[float], list[float], list[float]],
) -> IndexedSubset:
    """Check panel-local member identities and decoded Z/SE/EAF, then audit every cell."""
    subset = open_indexed_subset(store, name)
    dense = open_release(subset.store_path)
    with closing(dense.variant_axis(aliases=False)) as axis:
        identity = axis.identity_by_indices(subset.variant_index, expect_space=axis.index_space)
        assert identity["cpra"].tolist() == members
        n_variants = axis.n_variants
    decoded = subset.decode_analysis(analysis, expect_space=subset.index_space)
    np.testing.assert_allclose(
        [decoded.z, decoded.se, decoded.eaf], statistics, atol=1e-3, rtol=0,
    )
    errors: list[str] = []
    arrays = release_arrays(dense.path)
    validate_indexed_subsets(
        dense.path, arrays, dense.manifest, n_variants, arrays["z"].shape[1], errors,
        exhaustive=True,
    )
    assert errors == []
    return subset


def source_cpras(store: Path) -> dict[str, str | None]:
    """Each row's CPRA and its `source_cpra`, read through ogquery."""
    axis = open_release(store).variant_axis(aliases=False)
    rows = np.arange(axis.n_variants, dtype=np.int64)
    identity = axis.identity_by_indices(rows, expect_space=axis.index_space)
    sources = axis.source_alids_by_indices(rows, expect_space=axis.index_space)
    return dict(zip(identity["cpra"], sources.tolist(), strict=True))


def dropped(store: Path) -> dict[str, dict[str, int]]:
    """Each Analysis's non-zero drops, from the Admission Record beside the Store."""
    record = admission_record_for(store) / "admission.json"
    summary = json.loads(record.read_text(encoding="utf-8"))
    return {
        row["analysis_id"]: {k: v for k, v in row["dropped"].items() if v}
        for row in summary["analyses"]
    }


def manifest_drops(store: Path) -> dict[str, int]:
    """The non-zero reasons of the manifest's `provenance.admission`."""
    manifest = json.loads((store / "manifest.json").read_text(encoding="utf-8"))
    return {k: v for k, v in manifest["provenance"]["admission"]["dropped"].items() if v}


def unharmonised_ssf(path: Path, rows: list[SsfRow]) -> Path:
    """A GWAS-SSF file with no harmoniser column: it declares no reference allele."""
    lines = [_SSF_HEADER]
    lines += [f"{c}\t{p}\t{a}\t{r}\t{b}\t{s}\t{f}\t0.5" for c, p, r, a, b, s, f in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def harmonised_ssf(path: Path, rows: Sequence[tuple[Sequence[object], str]]) -> Path:
    """A GWAS-SSF file in the main-columns harmonised layout: each row with its `hm_code`,
    which declares its other allele the reference where it is 10 or 11 (spec §4.0)."""
    lines = [_SSF_HEADER + "\thm_code"]
    lines += [
        f"{c}\t{p}\t{a}\t{r}\t{b}\t{s}\t{f}\t0.5\t{hm}"
        for (c, p, r, a, b, s, f), hm in rows
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
