"""The value rules judge an association sequence over one windowed read (issue #55, ADR 0074).

A Ragged release's sequence and a Hybrid's Overflow are read a window of
consecutive cells at a time: `z`, `se`, `eaf` and `variant_index` once, SE
decoded from the window's own frequency read. Before, the Ragged checks decoded
the frequencies twice -- once to predict SE and once to range-check them -- and
an SE that could not be decoded stopped every check after it, the side table that
explains why included.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import residual_stores
import zarr
from test_ragged_residual_completion import RaggedResidualScenario, build_residual_ssf_source

from opengwasdb.model.analyses import write_analyses
from opengwasdb.store.open import open_store
from opengwasdb.store_reader.analyses import read_analyses
from opengwasdb.store_reader.encoding.codec import SeExceptionTable
from opengwasdb.store_reader.encoding.plan import SE_EXCEPTION, Z_MISSING
from opengwasdb.validation import validate_store
from opengwasdb.validation.scans import analyses_of


@pytest.fixture(scope="module")
def residual_ragged(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """An observed Ragged release with residual `se` and `eaf` planes."""
    store, _se = build_residual_ssf_source(tmp_path_factory.mktemp("residual_ragged"))
    return store


@pytest.fixture
def fresh_ragged(residual_ragged: Path, tmp_path: Path) -> Path:
    """A private copy of `residual_ragged`, for a test that damages it."""
    return residual_stores.copied(residual_ragged, tmp_path)


@pytest.fixture(scope="module")
def completed_scenario(tmp_path_factory: pytest.TempPathFactory) -> RaggedResidualScenario:
    """A Reference-Completed Ragged release with residual planes and imputed cells."""
    scenario = RaggedResidualScenario(tmp_path_factory)
    assert scenario.result.n_imputed > 0, "the fixture must hold imputed cells"
    return scenario


@pytest.fixture
def completed_ragged(completed_scenario: RaggedResidualScenario, tmp_path: Path) -> Path:
    """A private copy of the completed release, for a test that damages it."""
    return residual_stores.copied(completed_scenario.completed, tmp_path)


@pytest.fixture(scope="module")
def completed_hybrid(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A Reference-Completed Hybrid with residual SE in both components."""
    return residual_stores.hybrid_completed(tmp_path_factory.mktemp("completed_hybrid"))


def test_a_sequence_mask_flagging_a_missing_cell_fails_the_completion_rule(
    completed_ragged: Path,
) -> None:
    """A mask that flags a missing association is the completion rule's, on a sequence
    as on a grid, in the words a sequence has always used."""
    store = completed_ragged
    group = zarr.open_group(str(store / "data.zarr" / "ragged"), mode="r+")
    z_missing = np.asarray(group["z"][:]) == Z_MISSING
    imputed = np.asarray(group["imputed"][:])
    candidates = np.flatnonzero(z_missing & (imputed == 0))
    assert len(candidates), "the fixture must hold a missing association"
    cell = int(candidates[0])
    group["imputed"][cell] = 1
    _flag_in_the_variant_index(group, cell)

    # The corruption also violates quality-count equality; this test owns the
    # mask/presence contract, whose exact findings must remain stable (#307).
    result = validate_store(store, rules={"completion.imputed_present"})

    assert result.failed() == {"completion.imputed_present"}, result.errors
    assert result.errors == [
        "imputed=1 rows have missing z-scores",
        "imputed=1 rows have NaN se values",
        "missing z rows have imputed=1 (inconsistent)",
    ]


def test_a_sequence_whose_metadata_denies_its_imputed_cells_fails(
    completed_ragged: Path,
) -> None:
    """Each Analysis holds imputed cells exactly when it says it does, on a sequence too.

    That disagreement is the shape the ancestry-match filter's defect took on a grid
    (ADR 0028); nothing held a Ragged release to it.
    """
    store = completed_ragged
    imputed = np.asarray(zarr.open_group(str(store / "data.zarr" / "ragged"))["imputed"][:])
    table = read_analyses(store / "analyses.tsv")
    row = next(r for r in table.rows if int(r["completion_n_imputed_total"] or 0))
    assert imputed.any(), "the fixture must hold imputed cells"
    row["completion_n_imputed_total"] = "0"
    write_analyses(store / "analyses.tsv", table)

    result = validate_store(store)

    # The exact rule fails the same Analysis too: a total of 0 is not the mask's count (#362).
    assert result.failed() == {"completion.declaration", "completion.imputed_total"}, result.errors
    (finding,) = result.of("completion.declaration")
    assert finding.message.startswith(
        f"analysis {row['analysis_id']!r} has "
    ) and finding.message.endswith(
        " imputed=1 cell(s) in data.zarr/ragged/imputed but declares "
        "completion_n_imputed_total='0'; the release holds imputed cells its metadata "
        "does not account for"
    )


def test_a_completed_analysis_whose_count_is_not_an_integer_fails(
    completed_ragged: Path,
) -> None:
    """A count the declaration rule cannot read is reported, not passed over.

    An Analysis completed against an ancestry is the one the declaration is held to
    the mask for, so its count is the one that must be legible.
    """
    store = completed_ragged
    table = read_analyses(store / "analyses.tsv")
    row = next(r for r in table.rows if r["completed_against"])
    assert int(row["completion_n_imputed_total"] or 0), "the row must declare imputed cells"
    row["completion_n_imputed_total"] = "not-an-integer"
    write_analyses(store / "analyses.tsv", table)

    result = validate_store(store)

    # The exact rule reads no total it cannot parse either (#362).
    assert result.failed() == {"analyses.completion_declared", "completion.imputed_total"}, (
        result.errors
    )
    assert result.errors == [
        f"analyses.tsv row {row['analysis_id']!r} has a non-integer "
        "completion_n_imputed_total 'not-an-integer'",
        f"analysis {row['analysis_id']!r} has completion_n_imputed_total='not-an-integer' "
        "in comp.opengwasdb/analyses.tsv, which is not a non-negative integer",
    ]


def _flag_in_the_variant_index(group: zarr.Group, cell: int) -> None:
    """Flag the same association imputed in the variant index, so the two copies agree."""
    offsets = np.asarray(group["offsets"][:])
    analysis = int(np.searchsorted(offsets, cell, side="right")) - 1
    variant = int(group["variant_index"][cell])
    index = group["by_variant"]
    lo, hi = (int(x) for x in index["offsets"][variant : variant + 2])
    rows = np.flatnonzero(np.asarray(index["analysis_index"][lo:hi]) == analysis)
    assert len(rows) == 1, "the association must have one row in the variant index"
    index["imputed"][lo + int(rows[0])] = 1


def test_an_undecodable_se_does_not_hide_the_table_that_explains_it(fresh_ragged: Path) -> None:
    """An exception code with no table entry: the decode fails, and the table says why.

    The rules that read decoded SE are skipped behind the decode; the rules that
    read only codes, or other planes, still see every window.
    """
    store = fresh_ragged
    assert validate_store(store).ok, "the planted code must be the only defect"
    group = zarr.open_group(str(store / "data.zarr" / "ragged"), mode="r+")
    held = set(SeExceptionTable.read(group).index.tolist())
    orphan = next(p for p in range(int(group["offsets"][-1])) if p not in held)
    assert int(group["se"][orphan]) != SE_EXCEPTION, "the cell must not already be marked"
    group["se"][orphan] = SE_EXCEPTION

    result = validate_store(store)

    assert result.failed() == {"associations.decodable", "side_tables.se_exceptions"}
    (decode,) = result.of("associations.decodable")
    assert decode.message.startswith(
        "data.zarr/ragged/se cannot be decoded under the declared plan: "
    )
    (table,) = result.of("side_tables.se_exceptions")
    assert table.message == (
        "data.zarr/ragged/se: 1 se exception cell(s) have no entry in the se exception "
        f"table (first at flat position {orphan})"
    )
    assert result.skipped["associations.se_negative"] == ("associations.decodable",)
    assert "side_tables.z_overflow" not in result.skipped
    assert "csr.segment_order" not in result.skipped


def _decrease_the_first_segment(group: zarr.Group) -> str:
    """Swap the first segment's first two variants; the ordering rule's message for it."""
    offsets = np.asarray(group["offsets"][:])
    assert offsets[1] - offsets[0] >= 2, "the first segment must hold two cells"
    first, second = (int(v) for v in group["variant_index"][0:2])
    group["variant_index"][0:2] = np.array([second, first], dtype=group["variant_index"].dtype)
    return (
        "data.zarr/ragged/variant_index is not non-decreasing within Analysis 0's "
        f"segment: offset 1 holds {first} after {second}"
    )


def test_a_plan_the_value_rules_wait_on_does_not_stop_the_windows_ordering_reads(
    fresh_ragged: Path,
) -> None:
    """A residual `se` without its coefficients fails its plan rule; the windows still
    read, so ordering judges them rather than failing on the decoder's setup."""
    store = fresh_ragged
    group = zarr.open_group(str(store / "data.zarr" / "ragged"), mode="r+")
    assert open_store(store).manifest.encoding.se.is_residual
    del group["se_coefficients"]
    order = _decrease_the_first_segment(group)

    result = validate_store(store)

    assert "encoding.se" in result.failed(), result.errors
    assert [f.message for f in result.of("csr.segment_order")] == [order]


def test_a_tier_missing_an_association_above_its_cutoff_is_incomplete(fresh_ragged: Path) -> None:
    """A tier holds every association that clears its cutoff, as a grid's does.

    Raising the tier's threshold lowers its cutoff below cells it does not list.
    A sampled check of the cells a tier does list cannot see that.
    """
    store = fresh_ragged
    tier = open_store(store).arrays(mode="a")["top_hits"]["p_5e_08"]
    assert tier.attrs["threshold"] == 5e-08, "the fixture's tier must record its threshold"
    tier.attrs["threshold"] = 0.5

    result = validate_store(store)

    assert result.failed() == {"top_hits.complete"}
    assert result.errors == ["top-hit index p_5e_08 does not match stored z values"]


def test_a_tier_cell_the_sequence_does_not_hold_is_reported(fresh_ragged: Path) -> None:
    """Every tier cell is an association the sequence holds; one it lacks is named."""
    store = fresh_ragged
    data = open_store(store).arrays(mode="a")
    tier = data["top_hits"]["p_5e_08"]
    rows = np.asarray(tier["variant_index"][:])
    cols = np.asarray(tier["analysis_index"][:])
    i, absent = _an_absent_variant_between_neighbours(data["ragged"], rows, cols)
    rows[i] = absent
    tier["variant_index"][:] = rows

    result = validate_store(store)

    assert result.failed() == {"top_hits.held"}
    assert result.errors == ["top-hit index p_5e_08 references missing association"]


def _an_absent_variant_between_neighbours(
    sequence: zarr.Group, rows: np.ndarray, cols: np.ndarray
) -> tuple[int, int]:
    """A tier cell, and a variant its Analysis does not hold that keeps the tier ordered."""
    offsets = np.asarray(sequence["offsets"][:])
    for i in range(1, len(rows) - 1):
        if cols[i - 1] != cols[i] or cols[i + 1] != cols[i]:
            continue
        a = int(cols[i])
        held = set(np.asarray(sequence["variant_index"][offsets[a] : offsets[a + 1]]).tolist())
        for v in range(int(rows[i - 1]) + 1, int(rows[i + 1])):
            if v not in held:
                return i, v
    raise AssertionError("the fixture's tier must leave a gap its Analysis does not hold")


@pytest.mark.parametrize(
    ("lo", "hi", "expected"),
    [
        (0, 7, [0, 0, 0, 2, 2, 2, 2]),
        (3, 3, []),
    ],
)
def test_each_window_cell_knows_its_analysis(lo: int, hi: int, expected: list[int]) -> None:
    """Analysis 1's segment is empty, so no cell is ever said to be its."""
    offsets = np.array([0, 3, 3, 7], dtype=np.int64)
    assert analyses_of(offsets, lo, hi).tolist() == expected
