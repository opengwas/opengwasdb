"""`validate` reads each statistic plane once, Indexed Variant Subsets and all (#314).

The subset check compared every cell of an Indexed Variant Subset against the
primary planes by reading them again, one comparison unit at a time, after the
association scan had read them once already: on OGS-00009 that second read was
11,030 s of a 16,974 s validation. It now rides the scan's pass. And the release's
EAF exception table, which four rules each streamed, is read once per pass and
handed to all of them. These tests hold that the findings are worded and skipped
as they were before: a subset cell the index cannot decode, on a Reference-Completed
residual release of 200 variants read in five bands, and a disordered exception
table, on #387's small observed release of 4,000 variants whose 400-entry table is
read in pages of 64. Every corruption is planted on a copy.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from shutil import copytree as copy_release

import numpy as np
import pytest
import zarr
from eaf_tables import rewrite_primary_table
from store_reads import Read
from test_indexed_subsets import _index_group, _root
from validation_bands import band_rows

from opengwasdb.layouts.dense import indexed_subsets
from opengwasdb.store_reader.encoding.codec import EAF_EXCEPTION_INDEX, EAF_EXCEPTION_VALUE
from opengwasdb.store_reader.encoding.plan import Z_OVERFLOW
from opengwasdb.validation import scans, validate_store
from opengwasdb.validation.rule import Severity
from tests.dbsnp_writer_fixtures import genome as genome

NAME = "hm3"
#: Forty-row bands of the two-Analysis grid: five over its 200 variants.
BAND_ROWS = 40
#: Index slots per comparison band, and cells per comparison unit: one Analysis a tile.
WRITE_UNIT = 20
UNIT_CELLS = 20


def _message(words: str) -> str:
    return f"indexed subset {NAME!r} {words}"


@pytest.fixture
def completed(tmp_path: Path, completed_seed: Path) -> Path:
    """A copy of the completed release, so a test cannot change the module's."""
    return copy_release(completed_seed, tmp_path / "store.opengwasdb")


@pytest.fixture
def narrow(monkeypatch: pytest.MonkeyPatch) -> None:
    """Bands and comparison units small enough for the fixture to hold several."""
    band_rows(monkeypatch, BAND_ROWS, 2)
    monkeypatch.setattr(indexed_subsets, "_physical_write_unit", lambda _array: WRITE_UNIT)
    monkeypatch.setattr(indexed_subsets, "EXHAUSTIVE_VALIDATION_BAND_CELLS", UNIT_CELLS)


def _subset(store: Path) -> np.ndarray:
    return np.asarray(_index_group(store, NAME)["variant_index"][:], dtype=np.int64)


def _ordinary_cell(store: Path, after_slot: int, analysis: int) -> int:
    """The first slot past `after_slot` whose cell is observed, with ordinary codes."""
    group = _index_group(store, NAME)
    imputed = np.asarray(group["imputed"][analysis])
    z, se, eaf = (np.asarray(group[name][analysis]) for name in ("z", "se", "eaf"))
    for slot in range(after_slot, len(imputed)):
        if imputed[slot] == 0 and abs(int(se[slot])) < 100 and abs(int(eaf[slot])) < 100:
            if abs(int(z[slot])) < 30_000:
                return slot
    raise AssertionError("the fixture has no ordinary cell to corrupt")


def test_a_cell_the_index_cannot_decode_is_named_as_before(
    completed: Path, narrow: None
) -> None:
    """A finding worded from the decoder's own error keeps its words and position."""
    slot = _ordinary_cell(completed, 2 * WRITE_UNIT + 1, 1)
    n_subset = len(_subset(completed))
    group = _index_group(completed, NAME)
    codes = np.asarray(group["z"][:])
    codes[1, slot] = Z_OVERFLOW
    group["z"][:] = codes
    position = n_subset + slot

    assert validate_store(completed).errors == [
        _message(
            f"z cannot be decoded: z overflow table has no entry for cell(s) at flat "
            f"position(s) [{position}]; the store's plane and its table disagree"
        )
    ]


# ── The exception table, once per pass ───────────────────────────────────────


def _pages(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sixteen bands of the small release, and its table in pages of 64."""
    band_rows(monkeypatch, 250, 2)
    monkeypatch.setattr(scans, "SPAN_PAGE", 64)


def test_the_table_is_streamed_a_chunk_once_whatever_the_page(
    small_copy: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A page of the streamed table is whole inner chunks of it: a page boundary inside a
    chunk read that chunk again with the next page (#599 fix round 1: 262,144-entry pages
    over OGS-00011's 200,000-entry chunks read the table ~1.8 times)."""
    from read_counts import counted_reads, rechunked

    from opengwasdb.store_reader.encoding.codec import EafExceptionTable

    tables = (EAF_EXCEPTION_INDEX, EAF_EXCEPTION_VALUE)
    rechunked(small_copy, (96,), (48,), planes=tables, group_path="data.zarr")
    total = int(_root(small_copy)[EAF_EXCEPTION_INDEX].shape[0])
    assert total >= 4 * 48, "the table spans several chunks and pages"
    last = int(np.asarray(_root(small_copy)[EAF_EXCEPTION_INDEX][-1]))
    monkeypatch.setattr(scans, "SPAN_PAGE", 64)
    with counted_reads(monkeypatch, tmp_path / "reads") as reads:
        pages = scans.TablePages(_root(small_copy), EafExceptionTable)
        taken = 0
        for until in range(0, last + 1, 97):
            taken += len(pages.take(until)[0])
        pages.finish()
    assert taken <= pages.read == total
    for table in tables:
        assert reads.chunk_reads(small_copy, f"data.zarr/{table}") == {
            (c,): 1 for c in range(-(-total // 48))}, table


def test_a_disordered_table_stops_the_value_rules_as_it_did(
    small_copy: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The plan rule is decided by the pass now, and the rules standing on it are
    skipped behind it with the reasons they gave when it was decided first: behind it
    and a second plan rule in the order they run after them, and with nothing the read
    met in the disordered table reported by any of them. The value rules are stopped
    before the read, and their skips wait for it."""
    root = _root(small_copy)
    positions = np.asarray(root[EAF_EXCEPTION_INDEX][:], dtype=np.int64)
    values = np.asarray(root[EAF_EXCEPTION_VALUE][:], dtype=np.float32)
    positions[64], positions[63] = positions[63], positions[64]
    rewrite_primary_table(small_copy, positions, values)
    writable = zarr.open_group(str(small_copy / "data.zarr"), mode="r+")
    writable.create_array("n", shape=root["z"].shape, dtype="uint16")
    _pages(monkeypatch)

    result = validate_store(small_copy)

    plan = ("encoding.eaf", "encoding.n")
    assert set(plan) <= result.failed()
    decodable = result.of("associations.decodable")
    assert [(f.severity, f.reasons) for f in decodable] == [(Severity.SKIP, plan)]
    reported = {f.rule for f in result.findings if f.severity is not Severity.SKIP}
    assert not reported & {
        "associations.decodable",
        "side_tables.eaf_exceptions",
        "associations.eaf_range",
        "top_hits.eaf",
    }


# ── An association sequence and its variant-centric index, each plane read once ──


@pytest.fixture(scope="module")
def per_association_n(genome: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A Ragged release with an `n` plane and its variant-centric index (#585)."""
    from test_ragged_ssf_sample_size import build_study, write_study

    tmp = tmp_path_factory.mktemp("n-ragged-reads")
    return build_study(tmp, genome, *write_study(tmp))


#: The rules that read the sequence's `n` and the index's rows, and none that samples them.
_INDEX_RULES = (
    "by_variant.analyses", "by_variant.order", "by_variant.planes", "sample_size.codes",
)

#: The window the test cuts, in cells of the sequence and rows of its index.
_TEST_WINDOW = 3


@pytest.mark.parametrize("n_workers", [1, 4], ids=["one-process", "four-workers"])
@pytest.mark.parametrize("rules", [_INDEX_RULES, ("by_variant.planes",)],
                         ids=["index-folds", "planes-digest-alone"])
def test_a_sequence_and_its_index_are_read_once_a_window(
    per_association_n: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
    rules: tuple[str, ...], n_workers: int,
) -> None:
    """The index's `analysis_index` is read once by its pass, and `by_variant.planes` takes
    its digest of the index's copied planes in that pass's windows; the sequence's `n` is
    read once a window, the planes digest sharing `sample_size`'s read of it. Before
    #599 round 11 the digest read `analysis_index` again, the index's planes in the
    driver, and every window of `n` twice.

    Every read is recorded in the process that made it, by the rows it returned: each
    plane's reads tile it once, a window a read, and on four workers none after the first
    is the driver's. With the digest selected alone no fold reads the index, and before #599
    round 12 its rider-only fallback read every window in the driver."""
    from store_reads import reads_in_every_process

    from opengwasdb.validation.rules import by_variant

    monkeypatch.setattr(by_variant, "_WINDOW", _TEST_WINDOW)
    monkeypatch.setattr(scans, "window_cells", lambda _chunk, _working=None: _TEST_WINDOW)
    ragged = zarr.open_group(str(per_association_n / "data.zarr" / "ragged"), mode="r")
    index = ragged["by_variant"]
    planes = [name for name in ("n", "imputed", "r2_pred") if name in ragged and name in index]
    assert "n" in planes and int(ragged["offsets"][-1]) > 2 * _TEST_WINDOW, "three windows"

    with reads_in_every_process(monkeypatch, tmp_path / "reads") as reads:
        result = validate_store(per_association_n, rules=list(rules), n_workers=n_workers)

    assert result.failed() == frozenset() and not result.skipped, result.findings
    arrays = [index[name] for name in ("analysis_index", *planes)] + [ragged[n] for n in planes]
    for array in arrays:
        _assert_read_once_a_window(reads.get(str(array.store_path), []), array, n_workers)


@pytest.mark.parametrize("n_workers", [1, 4], ids=["one-process", "four-workers"])
def test_a_riding_check_read_alone_is_read_on_the_workers_and_charged(
    small_copy: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
    caplog: pytest.LogCaptureFixture, n_workers: int,
) -> None:
    """`encoding.eaf` selected alone: it rides the association scan, watching its read of
    the EAF exception table, and no fold reads the scan, so the table is read for it
    alone. Before #599 round 13 that read was the driver's, page after page, and the
    phase table charged none of it: on OGS-00011's Dense component, 24 GB in 110 s.
    Each page is now read once, on the workers when the run has them, and the read is
    a phase of its own."""
    from store_reads import reads_in_every_process

    from opengwasdb.store_reader.arrays import inner_chunk_of

    page = 64
    monkeypatch.setattr(scans, "SPAN_PAGE", page)
    root = _root(small_copy)
    chunk = int(inner_chunk_of(root[EAF_EXCEPTION_INDEX])[0])
    page = page // chunk * chunk if page >= chunk else page
    tables = [root[EAF_EXCEPTION_INDEX], root[EAF_EXCEPTION_VALUE]]
    assert tables[0].shape[0] > 3 * page, "the table spans several pages"

    with caplog.at_level(logging.INFO, logger="opengwasdb.validation.run"), \
            reads_in_every_process(monkeypatch, tmp_path / "reads") as reads:
        result = validate_store(small_copy, rules=["encoding.eaf"], n_workers=n_workers)

    assert result.failed() == frozenset() and not result.skipped, result.findings
    for array in tables:
        _assert_read_once_a_window(reads.get(str(array.store_path), []), array, n_workers,
                                   window=page, driver_first=False)
    timings = [r.getMessage() for r in caplog.records
               if r.getMessage().startswith("Validation phase timings")]
    charged = [line for line in timings[-1].splitlines() if "for its riders alone" in line]
    assert [line.split()[:3] for line in charged] == [["scan", "associations", "on"]], timings


def _assert_read_once_a_window(
    reads: list[Read], array: zarr.Array, n_workers: int, *,
    window: int = _TEST_WINDOW, driver_first: bool = True,
) -> None:
    """``array``'s reads, in every process, tile it once, one window a read: none read
    twice, by any two processes, nor read whole, nor by the driver when it forked --
    but for the first window, where ``driver_first``: a pass reads its first block where
    it is driven."""
    name = str(array.store_path)
    assert reads and all(read.rows is not None for read in reads), (name, reads)
    spans = sorted(read.rows for read in reads if read.rows is not None)
    assert spans[0][0] == 0 and spans[-1][1] == array.shape[0], (name, spans)
    assert all(hi == lo for (_, hi), (lo, _) in zip(spans, spans[1:], strict=False)), (
        name, spans)
    assert all(0 < hi - lo <= window for lo, hi in spans), (name, spans)
    assert len(spans) >= 3, (name, spans)
    if n_workers > 1:  # a pass reads its first block where it is driven, then forks
        later = [read for read in reads
                 if read.rows is not None and (read.rows[0] > 0 or not driver_first)]
        assert all(read.pid != os.getpid() for read in later), (name, reads)
