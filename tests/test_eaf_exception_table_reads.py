"""No rule of `validate` reads the Dense EAF exception table whole (#387).

The table is one physical file on a full-size Store Release: a Zarr v3 shard of
237,027,522 entries on OGS-00016 and 1,136,991,041 on OGS-00011, 2.7 GiB and
12.7 GiB of `int64` and `float32`.  Three rules read it — the plan rule
`encoding.eaf`, the Indexed Variant Subset check and `side_tables.eaf_exceptions`
— and each used to read it whole, or once per band. Each now reads it in pages
or windows, and must still judge every one: a table held from the first band
must not answer for a later one.

The fixture is `small_copy` (`tests/conftest.py`): 4,000 variants with 400
exception cells and a subset of every variant, enough for the release-level
rules to cross pages and be read in many bands. Every corruption is planted on
that copy: nothing here opens a shared store for writing.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import zarr
from eaf_tables import ANALYSES, SUBSET, rewrite_primary_table
from pytest import MonkeyPatch, mark, param
from store_reads import largest_read

from opengwasdb.encoding import banding
from opengwasdb.layouts.dense import indexed_subsets
from opengwasdb.layouts.dense.indexed_subsets import validate_indexed_subsets
from opengwasdb.store_reader.encoding.codec import EAF_EXCEPTION_INDEX, EAF_EXCEPTION_VALUE
from opengwasdb.store_reader.indexed import INDEXED_SUBSETS_GROUP
from opengwasdb.store_reader.manifest import StoreManifest
from opengwasdb.validation import scans, validate_store

#: Variants one comparison band holds: the small release's 4,000-variant subset
#: is four of them, so the comparison has later bands to get wrong.
BAND_VARIANTS = 1_000


def _root(store: Path) -> zarr.Group:
    return zarr.open_group(str(store / "data.zarr"), mode="r")


def _index_group(store: Path) -> zarr.Group:
    return zarr.open_group(str(store / "data.zarr" / INDEXED_SUBSETS_GROUP / SUBSET), mode="r+")


# ── The subset check reads the table once, in windows ───────────────────────


def test_a_corrupted_eaf_cell_in_a_later_band_is_still_found(
    small_copy: Path, monkeypatch: MonkeyPatch
) -> None:
    """A table held from the first band must not answer for a later one."""
    monkeypatch.setattr(indexed_subsets, "EXCEPTION_TABLE_WINDOW", 64)
    monkeypatch.setattr(indexed_subsets, "_physical_write_unit", lambda _array: BAND_VARIANTS)
    group = _index_group(small_copy)
    bands = indexed_subsets._output_write_bands(int(group["z"].shape[1]), BAND_VARIANTS)
    last_band = bands[-1][0]
    assert len(bands) > 1 and last_band > 0, "the fixture must have more than one band"
    codes = np.asarray(group["eaf"][:])
    codes[ANALYSES - 1, last_band + 1] = codes[ANALYSES - 1, last_band + 1] + 1
    group["eaf"][:] = codes

    result = validate_store(small_copy, rules={"subsets.indexed"})

    assert result.errors == [
        f"indexed subset {SUBSET!r} eaf values differ from the primary plane; the index "
        "is stale or corrupt"
    ], result.errors


def test_a_table_whose_values_are_not_parallel_with_its_positions_is_a_finding(
    small_copy: Path,
) -> None:
    """A value array that is longer than the positions is one read away from nothing."""
    root = _root(small_copy)
    positions = np.asarray(root[EAF_EXCEPTION_INDEX][:])
    values = np.asarray(root[EAF_EXCEPTION_VALUE][:])
    rewrite_primary_table(small_copy, positions, np.concatenate((values, np.float32([0.5]))))

    root = _root(small_copy)
    n_variants, n_analyses = (int(size) for size in root["z"].shape)
    errors: list[str] = []
    validate_indexed_subsets(
        small_copy, root, StoreManifest.load(small_copy), n_variants, n_analyses, errors
    )

    assert errors == [
        f"indexed subset {SUBSET!r} eaf exception table is not the primary release's "
        "remapped table; the index is stale or corrupt"
    ]


# ── The release's side table is judged block by block ───────────────────────


def _no_bands(*_args: object, **_kwargs: object) -> Iterator[tuple[int, int]]:
    """A grid the scan reads in no band at all."""
    return iter(())


def test_a_pass_that_reads_no_cell_reports_every_entry_stray(
    small_copy: Path, monkeypatch: MonkeyPatch
) -> None:
    """A pass over no block at all takes nothing, and every entry is then stray.

    The rule's own count of what it took is zero there, because the scan reached no
    cell, so the judgement has to come from the table's length instead.
    """
    table = _root(small_copy)[EAF_EXCEPTION_INDEX]
    entries, first = int(table.shape[0]), int(table[0])
    assert entries > 1
    monkeypatch.setattr(banding, "DECODED_BAND_BYTES", 48_000)
    monkeypatch.setattr(scans, "SPAN_PAGE", 64)
    monkeypatch.setattr(scans, "band_limits", _no_bands)

    assert validate_store(small_copy, rules={"side_tables.eaf_exceptions"}).errors == [
        f"data.zarr/eaf: eaf exception table describes {entries} cell(s) that are not "
        f"marked eaf exception (first at flat position {first})"
    ]


# ── The plan rule pages through the table too ───────────────────────────────


@mark.parametrize(
    ("change", "message"),
    [
        param("disorder", "is not sorted by position, or repeats one", id="a-disorder"),
        param("frequency", "holds a value that is not a frequency in [0, 1]", id="out-of-range"),
    ],
)
def test_the_plan_rule_judges_across_a_page_boundary(
    small_copy: Path, monkeypatch: MonkeyPatch, change: str, message: str
) -> None:
    """A defect across the seam between two pages is named, as reading whole did.

    Every one of these sits at the first page boundary, so a rule that judged one
    page at a time would miss it; each is also read with no single read larger
    than a page. The wording is the plan rule's own: before this change such a
    table aborted the rule inside `EafExceptionTable.__post_init__`
    (`validation failed: eaf exception table index must be sorted and unique`),
    and now it is the finding below.
    """
    root = zarr.open_group(str(small_copy / "data.zarr"), mode="r+")
    positions = np.asarray(root[EAF_EXCEPTION_INDEX][:], dtype=np.int64)
    values = np.asarray(root[EAF_EXCEPTION_VALUE][:], dtype=np.float32)
    assert len(positions) > 130, "the table must span several pages of 64"
    if change == "disorder":
        positions[64], positions[63] = positions[63], positions[64]
    else:
        values[64] = np.float32(1.5)
    rewrite_primary_table(small_copy, positions, values)
    monkeypatch.setattr(scans, "SPAN_PAGE", 64)

    with largest_read(monkeypatch) as largest:
        errors = validate_store(small_copy, rules={"encoding.eaf"}).errors

    assert errors == [f"data.zarr eaf exception table {message}"], errors
    assert largest[str(root[EAF_EXCEPTION_INDEX].store_path)] <= 64
