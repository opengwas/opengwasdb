"""ogld#42: the ALID search index, held to the engine's own writer (ADR 0096).

`tests/ld/data/alid_index/index.tsv` holds the engine's answers (opengwasdb at the commit named on
the file's first line) for five Variant Sets, made by `make_fixture.py` from the engine's
`write_variant_axis` and its two sidecars. These tests read it; no expected value here comes
from ogld. The layout's rule — the slot's width, the NUL padding, the bytewise order with a
stable sort, and which ALIDs are left out — is `opengwasdb.ld.store.layout`'s; the store writes it
from
its own variant table (`opengwasdb.ld.store.assembly`, behind `StoreWriter`).

Expected bytes come from the fixture's ALIDs through numpy's own `|S32` cast, which is how the
engine's writer pads each key, never from `opengwasdb.ld.store.layout`.
"""

from __future__ import annotations

import atexit
import csv
import json
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import pytest
import zarr
from ld_script_modules import load_script
from ogquery.ld.store import StoreReader, Variants
from store_copies import DERIVED

from opengwasdb.ld.format import FAR_BP, NEAR_BP, REncoding, Sourced
from opengwasdb.ld.store import StoreWriter, layout
from opengwasdb.ld.store.validation import validate
from opengwasdb.variants.sorted_spelling import sorted_identity

DATA = Path(__file__).resolve().parent / "data" / "alid_index"
TEST_STORE = Path(__file__).resolve().parent / "data" / "test-panel" / "store"


@dataclass(frozen=True)
class Case:
    """One Variant Set the engine indexed: its ALIDs, its keys in order, and their rows."""

    name: str
    alids: list[str]
    keys: list[str]
    rows: list[int]
    left_out: int


def _cases() -> list[Case]:
    with (DATA / "index.tsv").open(newline="") as handle:
        header = handle.readline()
        assert header.startswith("# opengwasdb "), "the fixture must name its engine commit"
        return [
            Case(
                row["case"],
                row["alids"].split("|"),
                row["keys"].split("|") if row["keys"] else [],
                [int(at) for at in row["rows"].split(",")] if row["rows"] else [],
                int(row["left_out"]),
            )
            for row in csv.DictReader(handle, delimiter="\t")
        ]


CASES = _cases()


def test_the_fixture_is_meaningful() -> None:
    # Asserted before anything is asserted about it: the width's two sides, both orders, a
    # stable sort, and an ALID left out.
    assert len(CASES) >= 5
    assert {case.left_out > 0 for case in CASES} == {True, False}
    every = {alid for case in CASES for alid in case.alids}
    lengths = {len(alid.encode("utf-8")) for alid in every}
    assert 32 in lengths, "an ALID at the slot's width"
    assert 33 in lengths, "an ALID a byte wider"
    wide = {alid[:32] for alid in every if len(alid) > 32}
    assert wide & every, "an ALID at the slot's width that a wider one agrees with over it"
    assert any(len(case.keys) > 20 for case in CASES), "a sort worth taking"
    tied = [(case, key) for case in CASES for key in set(case.keys) if case.keys.count(key) > 1]
    assert tied, "a key two rows share, which only a stable sort orders"
    for case, key in tied:
        rows = [case.rows[at] for at, seen in enumerate(case.keys) if seen == key]
        assert rows == sorted(rows), "a tie's rows must ascend: the engine sorts stably"
    admitted = all(len(case.keys) == len(case.alids) - case.left_out for case in CASES)
    assert admitted, "the keys are the ALIDs the width admits"


def test_the_index_is_the_engine_s() -> None:
    for case in CASES:
        keys, rows = layout.alid_index(case.alids)
        # The engine's writer casts its keys with numpy's own `|S32`; this is that cast, not ogld's.
        expected = np.array(case.keys, dtype=f"S{layout.ALID_INDEX_WIDTH}")
        assert keys.shape == (len(case.keys), layout.ALID_INDEX_WIDTH), case.name
        np.testing.assert_array_equal(keys.view(f"S{layout.ALID_INDEX_WIDTH}").ravel(), expected)
        assert rows.tolist() == case.rows, case.name
        assert len(case.alids) - len(rows) == case.left_out, case.name


# ------------------------------------------------------------------ what a store writes


def table(rows: list[tuple[str, int, str, str]]) -> Variants:
    """A Variant Set from (chromosome, position, ref, alt) records, by the identity function."""
    oriented = [sorted_identity(chrom, position, ref, alt) for chrom, position, ref, alt in rows]
    columns: dict[str, npt.NDArray[np.generic]] = {
        name: np.array([getattr(o, name) for o in oriented])
        for name in ("chrom", "alid", "a1", "a2")
    }
    columns["position"] = np.array([o.position for o in oriented], dtype=np.int64)
    columns["a1_frequency"] = np.full(len(oriented), 0.25)
    return Variants(**cast(Any, columns))


LONG = "ACGT" * 6
#: The Test Store's producer keys, for a store this file writes (tests/ld/test_assembly.py does the
#: same): what only a producer knows, with nothing the store derives.
SOURCED: dict[str, Any] = {
    key: value
    for key, value in json.loads((TEST_STORE / "zarr.json").read_text())["attributes"][
        "ld_store"
    ].items()
    if key not in DERIVED
}
SOURCED["panel"]["n"] = 771
SOURCED["adjustment"]["k"] = 10
SOURCED["adjustment"]["covariates"] = [f"PC{i}" for i in range(1, 11)]

#: One row's ALID is `22:100:ACGT:<20 bytes>` — the slot exactly; the next is a byte longer and
#: agrees with it over all 32, which is the engine's issue #127 at one position.
WIDTH_ROWS = [
    ("22", 100, LONG[:20], "ACGT"),
    ("22", 100, LONG[:21], "ACGT"),
    ("22", 200, "A", "C"),
    ("22", 200, LONG[:21], "ACGT"),
    ("22", 300, "A", "G"),
]

#: The ALID of `WIDTH_ROWS[3]` cut at the slot: no row of the store has it, so a build that
#: truncated that row's key into the slot would answer it with another variant's row.
ABSENT_AT_THE_SLOT = f"22:200:ACGT:{LONG[:20]}"


_TEMPLATE: Path | None = None


def built(out: Path, rows: list[tuple[str, int, str, str]]) -> Path:
    """A store this file writes: `rows`, at r = 1 on the diagonal and 0 elsewhere."""
    given = table(rows)
    writer = StoreWriter.create(
        out,
        variants=given,
        encoding=REncoding(511),
        near_bp=NEAR_BP,
        far_bp=FAR_BP,
        n=771,
        k=10,
        t_partner=0.01,
    )
    writer.write(writer.cut(0, np.eye(len(given))))
    writer.finish(cast(Sourced, SOURCED))
    return out


def _template() -> Path:
    """`WIDTH_ROWS`' store, built once per test process and copied by every test that reads it.

    A build publishes an ALID companion (ADR 0098), which end to end — the canonical index's
    arrays, their pins, the payloads and the exact correspondence check before the pointer —
    costs several times what copying the finished tree does. Only a test whose subject is that
    publication calls `built` for itself; `test_a_written_store_publishes_its_companion`
    holds it.
    """
    global _TEMPLATE
    if _TEMPLATE is None:
        directory = Path(tempfile.mkdtemp(prefix="ogld-alid-store-"))
        atexit.register(shutil.rmtree, directory, True)
        _TEMPLATE = built(directory / "store", WIDTH_ROWS)
    return _TEMPLATE


def written(out: Path, rows: list[tuple[str, int, str, str]] | None = None) -> Path:
    """A store like the one this file writes, at `out`: a copy of the shared one for
    `WIDTH_ROWS`, and a real build for any other `rows`."""
    if rows is None:
        shutil.copytree(_template(), out)
        return out
    return built(out, rows)


def test_a_store_writes_its_index_and_counts_what_it_leaves_out(tmp_path: Path) -> None:
    store = written(tmp_path / "store")
    root = zarr.open_group(store, mode="r")
    alid = root[f"{layout.ALID_INDEX}/alid"]
    assert alid.dtype == np.dtype("uint8")
    assert alid.shape == ((len(WIDTH_ROWS) - 2) * layout.ALID_INDEX_WIDTH,)
    assert root[f"{layout.ALID_INDEX}/row"].dtype == np.dtype("int32")
    keys, rows = layout.alid_index([sorted_identity(*r).alid for r in WIDTH_ROWS])
    np.testing.assert_array_equal(np.asarray(alid[:]), keys.ravel())
    np.testing.assert_array_equal(np.asarray(root[f"{layout.ALID_INDEX}/row"][:]), rows)
    provenance = StoreReader.open(store).provenance
    assert provenance["counts"]["alids_left_out"] == 2, "both ALIDs wider than the slot"


def without_companion(store: Path) -> None:
    """Exercise ADR 0096's canonical fallback independently of ADR 0098's companion."""
    root = zarr.open_group(store, mode="r+")
    if layout.ALID_MMAP_ATTR in root.attrs:
        del root.attrs[layout.ALID_MMAP_ATTR]
    shutil.rmtree(store / layout.ALID_MMAP, ignore_errors=True)


def underived_store(tmp_path: Path, left_out: int | None) -> tuple[Any, Path]:
    """The derive script and a written store with its ALID index removed, its provenance recording
    `left_out` ALIDs left out, or no such count when it is None."""
    script = load_script("derive_alid_index")
    store = written(tmp_path / "store")
    without_companion(store)
    shutil.rmtree(store / layout.ALID_INDEX)
    meta = store / "zarr.json"
    document = json.loads(meta.read_text())
    counts = document["attributes"]["ld_store"]["counts"]
    if left_out is None:
        del counts["alids_left_out"]
    else:
        counts["alids_left_out"] = left_out
    meta.write_text(json.dumps(document))
    return script, store


# ------------------------------------------------------------------ reads on a crafted store


def rebuild(store: Path, alids: list[str]) -> None:
    """Write `store`'s index over again from `alids`, its entries in no order: validation fails it
    (`alid_index.order`) and its misses a reader still scans. The truncated index is not here: it
    is `alid_index.keys`' breaker in `tests/ld/contract/test_store.py`."""
    kept = [row for row, alid in enumerate(alids) if len(alid.encode()) <= 32]
    keys = np.array([alids[row] for row in kept], dtype=f"|S{layout.ALID_INDEX_WIDTH}")
    rows = np.array(kept, dtype=np.int32)
    order = np.random.default_rng(0).permutation(len(rows))
    keys, rows = keys[order], rows[order]
    root = zarr.open_group(store, mode="r+")
    for name, values in (("alid", keys.view(np.uint8).ravel()), ("row", rows)):
        array = root[f"{layout.ALID_INDEX}/{name}"]
        array.resize(values.shape)
        array[:] = values


def answer(store: Path, alids: list[str]) -> list[int]:
    """Each ALID's row in `store`, read from its variant table alone: the oracle."""
    root = zarr.open_group(store, mode="r")
    rows = {
        str(alid): row for row, alid in enumerate(np.asarray(root["variants/alid"][:]).tolist())
    }
    return [rows.get(alid, -1) for alid in alids]


@dataclass(frozen=True)
class Crafted:
    """A store with one ALID at the slot's width and one a byte wider that shares it."""

    path: Path
    alids: list[str]


def crafted(tmp_path: Path) -> Crafted:
    store = written(tmp_path / "store")
    without_companion(store)
    root = zarr.open_group(store, mode="r")
    alids = [str(alid) for alid in np.asarray(root["variants/alid"][:]).tolist()]
    assert len(alids[0].encode()) == layout.ALID_INDEX_WIDTH, alids[0]
    assert len(alids[1].encode()) == layout.ALID_INDEX_WIDTH + 1, alids[1]
    assert alids[1][:32] == alids[0], "the two indels must agree over the whole slot"
    return Crafted(store, alids)


def test_rows_of_is_right_on_an_unsorted_index(tmp_path: Path) -> None:
    # A miss is scanned, so an index whose entries are in no order still answers as the table
    # does; validation is what fails it (`alid_index.order`).
    built = crafted(tmp_path)
    rebuild(built.path, built.alids)
    asked = [*built.alids, ABSENT_AT_THE_SLOT]
    assert answer(built.path, asked) == [*range(len(built.alids)), -1]
    assert StoreReader.open(built.path).rows_of(asked).tolist() == [*range(len(built.alids)), -1]


def test_a_derivation_that_fails_after_its_rename_is_finished_by_another_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The index is in place before the provenance counts it, so a failure in between leaves a
    # store validation refuses and a second run finishes it (ogld#42's fix round 1).
    script, store = underived_store(tmp_path, left_out=None)

    def fail(*args: object, **kwargs: object) -> None:
        raise OSError("no space left on device")

    # The failure is the provenance write, which comes after the index is renamed into place.
    monkeypatch.setattr(script, "record_count", fail)
    with pytest.raises(OSError, match="no space"):
        script.derive(store)
    monkeypatch.undo()
    assert (store / layout.ALID_INDEX / "row").exists(), "the index is in place"
    assert "alids_left_out" not in StoreReader.open(store).provenance["counts"]
    failing = {name for name, found in validate(store).items() if found}
    assert failing, "a half-derived store is one validation refuses"
    assert script.derive(store) == 3
    assert StoreReader.open(store).provenance["counts"]["alids_left_out"] == 2
    assert not any(validate(store).values()), "and a second run leaves a store that passes"
