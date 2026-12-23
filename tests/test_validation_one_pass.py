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

from pathlib import Path
from shutil import copytree as copy_release

import numpy as np
import pytest
import zarr
from eaf_tables import rewrite_primary_table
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


def test_a_sequence_and_its_index_are_read_once_a_window(
    per_association_n: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The index's `analysis_index` is read once by its pass, and `by_variant.planes` takes
    its digest of the index's copied planes in that pass's windows; the sequence's `n` is
    read once a window, the planes digest sharing `sample_size`'s read of it. Before
    #599 round 11 the digest read `analysis_index` again, the index's planes in the
    driver, and every window of `n` twice."""
    from store_reads import element_reads, times_read

    from opengwasdb.validation.rules import by_variant

    monkeypatch.setattr(by_variant, "_WINDOW", 3)
    monkeypatch.setattr(scans, "window_cells", lambda _chunk, _working=None: 3)
    ragged = zarr.open_group(str(per_association_n / "data.zarr" / "ragged"), mode="r")
    index = ragged["by_variant"]
    planes = [name for name in ("n", "imputed", "r2_pred") if name in ragged and name in index]
    assert "n" in planes and int(ragged["offsets"][-1]) >= 7, "three windows of n, at least"

    with element_reads(monkeypatch) as counts:
        result = validate_store(per_association_n, rules=_INDEX_RULES)

    assert result.failed() == frozenset() and not result.skipped, result.findings
    reads = {f"by_variant/{name}": times_read(counts, index[name])
             for name in ("analysis_index", *planes)}
    reads |= {name: times_read(counts, ragged[name]) for name in planes}
    assert reads == dict.fromkeys(reads, 1.0), reads
