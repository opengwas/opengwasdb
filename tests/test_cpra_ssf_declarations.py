"""A harmonised GWAS-SSF file declares its reference row by row, by `hm_code` (#517).

Spec §4.0: harmonised GWAS-SSF's `hm_code` 10/11 layout declares a row's `other_allele`
the reference; any other code declares none. Each Pass 2 row carries its own declaration,
on both reading paths (the columns, and the per-row reader they fall back to), so a 0.4.0
build admits or drops each row under its own, never the file's nor another source's.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

import opengwasdb.readers.gwas_ssf as gwas_ssf
from opengwasdb.layouts.dense.build_vcf import build_dense_from_vcf_manifest
from opengwasdb.model.enums import StoredEffectScale
from opengwasdb.readers.gwas_ssf import GwasSsfReader
from opengwasdb.readers.interface import batched
from tests.cpra_stores import assert_values, dropped, harmonised_ssf, manifest_drops, values
from tests.dbsnp_writer_fixtures import primary_genome, study_dbsnp

pytestmark = pytest.mark.filterwarnings("ignore::ogquery.format.MixedCpraNormalForms")

#: One harmonised file on GRCh38 (`tests/cpra_genome.py`), each row with its `hm_code`.
_ROWS = [
    # Code 10 declares other allele AA: the deletion is kept, left-aligned to 1:100004:CA:C,
    # its effect allele A ALT: z = 0.1 / 0.05 = 2, EAF 0.3.
    (("1", 100_007, "AA", "A", 0.1, 0.05, 0.3), "10"),
    # Code 10 declares C at a genome T: ref_mismatch. Undeclared, T/C would be admitted.
    (("1", 100_003, "C", "T", 0.2, 0.1, 0.5), "10"),
    # Code 12 declares nothing: T/C at a genome C is 1:100011:C:T, and its effect allele C
    # is REF, so the row is flipped: z = -(0.3 / 0.1) = -3, EAF 1 - 0.4 = 0.6. Declared,
    # it would be ref_mismatch.
    (("1", 100_011, "T", "C", 0.3, 0.1, 0.4), "12"),
    # Code 11 declares C at a genome C: 1:100015:C:A, effect allele ALT: z = 2, EAF 0.2.
    (("1", 100_015, "C", "A", 0.4, 0.2, 0.2), "11"),
]
_DECLARED = [True, True, False, True]


@pytest.fixture(scope="module")
def genome(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return primary_genome(tmp_path_factory.mktemp("genome") / "grch38.bytes")


@pytest.mark.parametrize("undecided", [False, True], ids=["columns", "undecided"])
def test_each_batch_row_carries_its_own_hm_code_declaration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, undecided: bool
) -> None:
    """The columns and the per-row reader each give every row its own declaration; so do
    the rows a column-parsed block leaves to the per-row rules (`Columns.place`)."""
    rows: list[tuple[tuple[object, ...], str]] = list(_ROWS)
    if undecided:
        # An EAF pandas cannot read as a number leaves the whole block to the per-row rules.
        rows[0] = ((*rows[0][0][:6], "0.3x"), rows[0][1])
    placed: list[int] = []
    real = gwas_ssf._undecided

    def counted(lines: bytes, plan: Any, at: np.ndarray, *args: Any) -> Any:
        placed.append(len(at))
        return real(lines, plan, at, *args)

    monkeypatch.setattr(gwas_ssf, "_undecided", counted)
    reader = GwasSsfReader(harmonised_ssf(tmp_path / "h.tsv", rows), StoredEffectScale.SD)
    assert reader.reference_declared is None  # the file says it row by row
    batches = list(reader.stream_association_batches())
    assert sum(placed) == (len(_ROWS) if undecided else 0)
    said = [bool(v) for batch in batches for v in np.asarray(batch.declared)]
    assert said == _DECLARED
    per_row = list(batched(reader.stream_associations(), rows=10))
    assert [bool(v) for batch in per_row for v in np.asarray(batch.declared)] == _DECLARED


def test_a_harmonised_ssf_build_admits_each_row_under_its_own_hm_code(
    genome: Path, tmp_path: Path
) -> None:
    source = harmonised_ssf(tmp_path / "h.tsv", _ROWS)
    manifest = tmp_path / "manifest.tsv"
    manifest.write_text(
        "trait_id\tfile_path\ttrait_name\tn\tstored_effect_scale\toriginal_sd_method"
        "\tsource_reader_capability\tsource_assembly\n"
        f"h\t{source}\tH\t10000\tsd\tdeclared_standardised\topengwasdb.gwas-ssf\thg38\n",
        encoding="utf-8",
    )
    store = tmp_path / "dense.opengwasdb"
    build_dense_from_vcf_manifest(
        manifest, store, store_id="cpra", release_id="r1",
        byte_genome=genome, dbsnp=study_dbsnp(genome),
    )
    assert_values(
        values(store),
        {
            "1:100004:CA:C": ("h", 2.0, 0.3),
            "1:100011:C:T": ("h", -3.0, 0.6),
            "1:100015:C:A": ("h", 2.0, 0.2),
        },
    )
    assert dropped(store) == {"h": {"ref_mismatch": 1}}
    assert manifest_drops(store) == {"ref_mismatch": 1}
