"""Reading a 0.4.0 test Store back, and writing the GWAS-SSF sources its studies use (#517).

Every builder's 0.4.0 test reads its Store through ogquery's 0.4.0 reader, never through
what the builder computed: `values` gives each (CPRA, Analysis) cell, `source_cpras` each
row's `source_cpra`, and `dropped` the Admission Record's counts by Analysis.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from contextlib import closing
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from ogquery.indexed import IndexedSubset, open_indexed_subset
from ogquery.release import open_release, release_arrays

from opengwasdb.admission import admission_record_for
from opengwasdb.build.observed import build_dense_observed_from_manifest
from opengwasdb.layouts.dense.indexed_subsets import validate_indexed_subsets
from tests.dbsnp_writer_fixtures import study_dbsnp

#: `build-dense --byte-genome`'s study (`test_cpra_build_dense`, whose values are worked
#: by hand from these): (chromosome, position, effect allele, other allele, beta, SE,
#: EAF) by Analysis.
DENSE_STUDY_ROWS = {
    "a": [
        # 1:100011 is C: REF C, the effect allele T is ALT. z = -0.2 / 0.1 = -2.
        ("1", 100_011, "T", "C", -0.2, 0.1, 0.7),
        # 1:100003 is T: REF T, the effect allele C is ALT. z = 5.
        ("1", 100_003, "C", "T", 0.5, 0.1, 0.2),
        # 1:100009 is G: the effect allele G is REF, so the row is flipped to ALT A:
        # z = -(0.3 / 0.1) = -3, EAF 1 - 0.4 = 0.6.
        ("1", 100_009, "G", "A", 0.3, 0.1, 0.4),
        # The same site spelt the other way, agreeing once both are signed for ALT A:
        # z = -0.3 / 0.1 = -3, EAF 0.6. The two meet at one CPRA and collapse.
        ("1", 100_009, "A", "G", -0.3, 0.1, 0.6),
        # A substitution sharing its trailing base, at genome CA: trimmed to the SNV
        # 1:100013:C:T, effect allele T ALT: z = 0.4 / 0.2 = 2.
        ("1", 100_013, "TA", "CA", 0.4, 0.2, 0.1),
        # A/C at a genome T: neither allele is REF (allele_not_reference).
        ("1", 100_003, "A", "C", 0.2, 0.1, 0.5),
    ],
    "b": [
        # 1:100015 is C: REF C, the effect allele A ALT. z = 0.4 / 0.2 = 2.
        ("1", 100_015, "A", "C", 0.4, 0.2, 0.2),
        # A deletion in the AAAA run: the format declares no REF, and an undeclared indel
        # forms no CPRA (spec §4.0); the reader leaves it out, as at 0.3.0.
        ("1", 100_007, "A", "AA", 0.1, 0.05, 0.3),
    ],
}

def dense_study_manifest(
    tmp: Path, rows_by_analysis: Mapping[str, Sequence[tuple[Any, ...]]] = DENSE_STUDY_ROWS,
) -> Path:
    """A manifest of association TSVs, one an Analysis of ``rows_by_analysis``."""
    lines = [
        "trait_id\tfile_path\ttrait_name\tn\tstored_effect_scale\toriginal_sd_method"
        "\tsource_assembly"
    ]
    for analysis, rows in rows_by_analysis.items():
        source = tmp / f"{analysis}.tsv"
        source.write_text(
            "chromosome\tposition\teffect_allele\tother_allele\tbeta\tse\teaf\n"
            + "".join("\t".join(map(str, row)) + "\n" for row in rows),
            encoding="utf-8",
        )
        lines.append(f"{analysis}\t{source}\t{analysis}\t10000\tsd\tdeclared_standardised\thg38")
    manifest = tmp / "manifest.tsv"
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return manifest


def dense_study(
    tmp: Path, genome: Path | None, assembly: str = "GRCh38",
    rows_by_analysis: Mapping[str, Sequence[tuple[Any, ...]]] = DENSE_STUDY_ROWS,
) -> Path:
    """`DENSE_STUDY_ROWS` (or ``rows_by_analysis``) built as a Dense Store: format 0.4.0 with
    ``genome`` (and its `study_dbsnp` table), else 0.3.0."""
    store = tmp / "dense.opengwasdb"
    build_dense_observed_from_manifest(
        dense_study_manifest(tmp, rows_by_analysis), store, store_id="cpra", release_id="r1",
        reference_assembly=assembly, byte_genome=genome,
        dbsnp=None if genome is None else study_dbsnp(genome),
    )
    return store


#: A GWAS-SSF row: (chromosome, position, other allele, effect allele, beta, SE, EAF).
SsfRow = tuple[str, int, str, str, float, float, float]
_SSF_HEADER = (
    "chromosome\tbase_pair_location\teffect_allele\tother_allele\tbeta"
    "\tstandard_error\teffect_allele_frequency\tp_value"
)


def zarr_values(store: Path) -> dict[str, tuple[str, bytes]]:
    """Every array under the release's `data.zarr`, by path: its dtype and its values' bytes.
    Two releases with equal digests hold the same array values (a straight-through and a
    resumed completion, say), whatever their chunk files' compressed bytes."""
    import zarr

    from tests.ld.store_copies import arrays

    return {
        path: (str(array.dtype), np.asarray(array[...]).tobytes())
        for path, array in arrays(zarr.open_group(store / "data.zarr", mode="r"))
    }


def axis_cpras(store: Path) -> list[str]:
    """The release's Variant Index, each row's CPRA, read through ogquery's 0.4.0 reader."""
    axis = open_release(store).variant_axis(aliases=False)
    assert axis.keys_are_cpra
    rows = np.arange(axis.n_variants, dtype=np.int64)
    return list(axis.identity_by_indices(rows, expect_space=axis.index_space)["cpra"])


def values(store: Path) -> dict[str, tuple[str, float, float]]:
    """Every (CPRA, Analysis) cell the release holds, read through ogquery's 0.4.0 reader,
    as ``{cpra: (analysis, z, eaf)}``: each CPRA has one cell in these studies."""
    release = open_release(store)
    cpras = axis_cpras(store)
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


def analyses_column(store: Path, column: str) -> dict[str, str]:
    """Each Analysis's ``column`` in the release's `analyses.tsv`, by `analysis_id`; the
    column must be there."""
    from opengwasdb.store_reader.analyses import read_analyses

    table = read_analyses(store / "analyses.tsv")
    assert column in table.fieldnames, f"{store.name}'s analyses.tsv records no {column}"
    return {row["analysis_id"]: row[column] for row in table.rows}


def assert_records_its_observed_floors(store: Path, worked: Mapping[str, float]) -> None:
    """A 0.4.0 build records each Analysis's Observed MAF Floor in `analyses.tsv` (#568):
    the floor ``worked`` by hand from its source rows, to the stored frequency's precision
    (so the fixture holds a floor, not a blank), and, exactly, the owner's derivation from
    the frequencies the release stores (`observed_maf_floor.release_floors`)."""
    from opengwasdb.model.analyses import OBSERVED_MAF_FLOOR
    from opengwasdb.store.observed_maf_floor import release_floors

    recorded = analyses_column(store, OBSERVED_MAF_FLOOR)
    assert {k: float(recorded[k]) for k in worked} == pytest.approx(worked, abs=1e-3), recorded
    assert recorded == dict(release_floors(store).texts())


def without_observed_floors(store: Path) -> None:
    """``store`` as a 0.4.0 build before #568 wrote it: no `observed_maf_floor` column."""
    from opengwasdb.model.analyses import OBSERVED_MAF_FLOOR

    set_analyses_cells(store, OBSERVED_MAF_FLOOR, None)


def set_analyses_cells(
    store: Path, column: str, value: str | None, only: str | None = None
) -> None:
    """Rewrite ``store``'s `analyses.tsv` with ``column`` set to ``value`` for Analysis
    ``only`` (every Analysis when None), or, with ``value`` None, without ``column``: a
    tampered record, read and written back by the package's own reader and writer."""
    from opengwasdb.model.analyses import write_analyses
    from opengwasdb.store_reader.analyses import AnalysesTable, read_analyses

    path = store / "analyses.tsv"
    table = read_analyses(path)
    assert column in table.fieldnames, f"fixture: {path} has no {column}"
    held = {row["analysis_id"] for row in table.rows}
    assert only is None or only in held, f"fixture: {path} holds no Analysis {only!r}"
    if value is None:
        fieldnames = tuple(name for name in table.fieldnames if name != column)
        rows = tuple({k: v for k, v in row.items() if k != column} for row in table.rows)
    else:
        fieldnames = table.fieldnames
        rows = tuple(
            {**row, column: value} if only in (None, row["analysis_id"]) else row
            for row in table.rows
        )
    write_analyses(path, AnalysesTable(fieldnames=fieldnames, rows=rows))


#: The pins `matches_cpra_pin` compares 0.4.0 fixture builds with (#537).
CPRA_GOLDEN = Path(__file__).parent / "golden" / "cpra_stores.json"


def matches_cpra_pin(name: str, store: Path) -> None:
    """Assert a 0.4.0 fixture build wrote what pin ``name`` of `CPRA_GOLDEN` holds.

    What is compared is `store_digest`'s reading, not the raw bytes: each Zarr array's
    metadata and a hash of its decoded values (so not the compressor's bytes); every
    other file of the Store Release by its bytes, but `variants.tsv.gz` decompressed, an
    SQLite file as its dump, and the manifest without `created_at` and with each
    absolute path reduced to its file name; each file of the Admission Record by the same
    rules (`files_digest`); and each Analysis's non-zero drops by reason (`dropped`).

    The pins were written by the code at 7e7c2f8, before #537 settled sites as columns
    and wrote the CPRA axis from them; when its review moved them onto builds the tests
    already make, they were re-derived by the recipe below, unchanged. ``hybrid_study``'s
    was re-derived once its Variant Reference named its dbSNP table, and its
    ``written_by`` says what moved. To re-derive them,
    check out the code to compare against, bring the tests in from the commit that pins
    (``git checkout <pinning commit> -- tests/``), and run the pinning tests from that
    tree with `OPENGWASDB_WRITE_PINS` naming an empty directory::

        OPENGWASDB_WRITE_PINS=/tmp/pins pixi run -e dev python -m pytest \\
            tests/test_cpra_builds.py tests/test_cpra_hybrid.py tests/test_hm_unplaced.py

    Each test then writes ``<name>.json`` there instead of comparing (`matches_pin`),
    recording the package it ran in as ``written_by``; check that names the code meant.
    The pins are those files merged into one object by name, each ``written_by`` set to
    the commit::

        pixi run -e dev python -c "import json, pathlib, sys; print(json.dumps({p.stem:
            {**json.loads(p.read_text()), 'written_by': sys.argv[1]} for p in
            sorted(pathlib.Path('/tmp/pins').glob('*.json'))}, indent=1, sort_keys=True))" \\
            "7e7c2f8 (#537's base)" > tests/golden/cpra_stores.json
    """
    from tests.store_digest import files_digest, matches_pin

    totals = {"admission": files_digest(admission_record_for(store)), "dropped": dropped(store)}
    matches_pin(name, store, totals, CPRA_GOLDEN)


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
