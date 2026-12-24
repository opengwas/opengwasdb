"""GWAS-SSF's association batches are exactly its per-row associations (#319).

The per-row reader is the reference. Over the `ssf_cases` that each read a path
of their own, and through a Dense build's Pass 2, the batches must yield the
same associations in the same order,
every float bit for bit, drop the same rows, name the same faults, count the
same frequencies made absent and the same indels an `hm_code` placed; a source
the per-row reader refuses, they refuse. The Column Map reader reads through
the same batches.
"""

from __future__ import annotations

import gzip
import io
import math
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import batch_fixtures as shared
import pandas as pd
import pandas_categories
import pytest
import ssf_cases
from batch_fixtures import Built
from liftover_fixtures import ALT_LIFTED_ROW, PRIMARY_LIFTED_ROW
from pandas_categories import infer_categories
from ssf_cases import CASES, MAIN, Case, row, text
from test_finngen_batches import Read, _columns, _rows, _tally

import opengwasdb.readers.columnar as columnar
import opengwasdb.readers.gwas_ssf as gwas_ssf
from opengwasdb.model.enums import StoredEffectScale
from opengwasdb.readers.column_map import load_column_map
from opengwasdb.readers.column_map_reader import ColumnMapReader
from opengwasdb.readers.gwas_ssf import GWAS_SSF_CAPABILITY, GwasSsfReader
from opengwasdb.readers.interface import (
    StreamTally,
)
from opengwasdb.readers.tabular import DeclaredReference
from opengwasdb.stats import MISSING_STATISTICS

Make = Callable[[Path, StoredEffectScale], Any]


def _ssf(path: Path, scale: StoredEffectScale = StoredEffectScale.SD) -> GwasSsfReader:
    return GwasSsfReader(path, scale)


def _mapped(path: Path, scale: StoredEffectScale = StoredEffectScale.SD) -> ColumnMapReader:
    return ColumnMapReader(path, load_column_map("gwas-ssf"), scale)


def _per_row(make: Make, path: Path, scale: StoredEffectScale) -> Read:
    tally = StreamTally()
    try:
        associations = list(make(path, scale).stream_associations(tally))
    except Exception as refused:
        return Read(None, None, type(refused).__name__)
    return Read(_rows(associations), _tally(tally))


def _batched(make: Make, path: Path, scale: StoredEffectScale) -> Read:
    tally = StreamTally()
    try:
        batches = list(make(path, scale).stream_association_batches(tally))
    except Exception as refused:
        return Read(None, None, type(refused).__name__)
    return Read(_columns(batches), _tally(tally))


def _summary(path: Path) -> ssf_cases.Read:
    tally = StreamTally()
    try:
        associations = list(_ssf(path).stream_associations(tally))
    except Exception as refused:
        return ssf_cases.Read(0, 0, 0, 0, type(refused).__name__)
    return ssf_cases.Read(len(associations), *ssf_cases_tally(tally), None)


def ssf_cases_tally(tally: StreamTally) -> tuple[int, int, int]:
    return len(tally.faults.rows), tally.frequencies.made_absent, tally.indel_rows_kept_by_hm_code


# ── the cases hold ───────────────────────────────────────────────────────────


#: The cases the tests below read, each asserted to hold what it is named for
#: before anything is asserted about it.
_READ_CASES = (
    "signed z", "stray carriage return",
    "neither harmonised layout", "beta", "hm_ allele columns", "hm_ unplaced rows",
    "no harmoniser column", "chromosomes and codes spelt as numbers",
)


def test_each_case_holds_what_it_is_named_for(tmp_path: Path) -> None:
    read = [case for case in CASES if case.name in _READ_CASES]
    assert sorted(case.name for case in read) == sorted(_READ_CASES), "a case was renamed"
    for case in read:
        (tmp_path / case.name).mkdir()
        assert case.holds(_summary(case.write(tmp_path / case.name))), case.name


# ── every source: the batches are the associations ───────────────────────────

#: The reads the identity is held at: a signed z through the Column Map and a stray
#: carriage return through the reader, each one byte a block so a line is split
#: across blocks; and every case through the reader with pandas inferring each
#: category's type, as pandas 3.1 does (`pandas_categories`).
CASE_READS = [
    pytest.param(case, block, make, False, id=f"{label}-{case.name}-{block}B")
    for case in CASES
    for name, block, make, label in (
        ("signed z", 1, _mapped, "column-map"),
        ("stray carriage return", 1, _ssf, "reader"),
    )
    if case.name == name
] + [
    pytest.param(case, None, _ssf, True, id=f"reader-{case.name}-pandas-3.1-categories")
    for case in CASES
]


@pytest.mark.parametrize(("case", "block", "make", "infer"), CASE_READS)
def test_the_batches_are_the_per_row_associations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, make: Make, case: Case, block: int | None,
    infer: bool,
) -> None:
    if block is not None:
        monkeypatch.setattr(columnar, "BLOCK_BYTES", block)
    asked = infer_categories(monkeypatch) if infer else []
    path = case.write(tmp_path)
    scale = StoredEffectScale.SD
    assert _per_row(make, path, scale) == _batched(make, path, scale)
    assert asked == [], "a block read a column as pandas' category, whose type pandas infers"


# ── the block bound, and what the columns decide ─────────────────────────────


@pytest.mark.parametrize(
    "cell",
    ["NAN", "NA ", "null"],
)
def test_pandas_reads_a_nan_only_from_the_tokens_a_statistic_is_missing_for(cell: str) -> None:
    """A frequency the columns read as NaN is one `parse_af` reads as absent
    without counting it, so the batch path needs no cell text to tell: any
    other spelling of NaN makes pandas read the whole column as text."""
    data = f"0.1\n{cell}\n0.2\n".encode()
    frame = pd.read_csv(
        io.BytesIO(data), names=[0], na_values={0: columnar.MISSING_TOKENS},
        float_precision="round_trip", **columnar.PANDAS,
    )
    assert frame[0].dtype.kind != "f"
    assert cell not in MISSING_STATISTICS


#: Cells pandas 3.1 would read a category of as numbers or bools (GH#56044), each
#: column one a block could hold; ``inferred`` is how pandas 3.1 types them.
_NUMERIC_COLUMNS = [
    (["10", "11", "5"], [10, 11, 5]),
    (["01", "1", " 1", "+1", "1.0"], [1.0] * 5),
    (["1", "23", "1"], [1, 23, 1]),
    (["1.5", "inf"], [1.5, math.inf]),
    (["True", "false"], [True, False]),
    (["1", "X"], None),
    (["", "1"], None),
    (["1", "nan"], None),
    (["A", "T"], None),
]


@pytest.mark.parametrize(("cells", "inferred"), _NUMERIC_COLUMNS)
def test_a_category_is_the_text_the_source_spells_whatever_pandas_infers(
    cells: list[str], inferred: list[object] | None
) -> None:
    """`columnar.TEXT` then `columnar.categorical` keeps every cell as its text,
    where pandas 3.1 reading the column as ``"category"`` types and merges them;
    and `pandas_categories.inferred` is pandas 3.1's own answer, wherever it runs."""
    data = "".join(f"{cell}\n" for cell in cells).encode()
    frame = columnar.categorical(
        pd.read_csv(io.BytesIO(data), names=[0], dtype={0: columnar.TEXT}, **columnar.PANDAS),
        [0],
    )
    assert columnar.spellings(frame[0]).tolist() == sorted(set(cells))
    assert frame[0].astype(object).tolist() == cells
    as_31 = pandas_categories.inferred(frame[0]).astype(object).tolist()
    assert as_31 == (cells if inferred is None else inferred)
    if pandas_categories.INFERS:
        read = pd.read_csv(io.BytesIO(data), names=[0], dtype={0: "category"}, **columnar.PANDAS)
        assert read[0].astype(object).tolist() == as_31


def test_a_category_pandas_typed_is_refused() -> None:
    """A category column pandas read as numbers is not the source's cells: each
    seam that judges distinct cells raises rather than judge a cell never spelt."""
    numbers = pd.Series(pd.Categorical([10, 11, 10]), name="hm_code")
    with pytest.raises(TypeError, match="not text"):
        columnar.spellings(numbers)
    with pytest.raises(TypeError, match="not text"):
        columnar.Cells.of(numbers, str)
    declaration = DeclaredReference(column=b"hm_code", codes=frozenset({b"10"}))
    with pytest.raises(TypeError, match="not text"):
        gwas_ssf._declared(pd.DataFrame({0: numbers}), 0, declaration)


# ── through a Dense build's Pass 2 ───────────────────────────────────────────


def _written(name: str) -> Callable[[Path], Path]:
    (case,) = (c for c in CASES if c.name == name)
    return case.write


def _agreeing(write: Callable[[Path], Path]) -> Callable[[Path], Path]:
    """``write``, with each row's `p_value` the one its beta and SE imply.

    The cases write `p_value` 0.01 on every row, which no build checks for what a
    reader does; a build checks beta/se against it (#510, ADR 0069) and refuses a
    source whose rows contradict it. A row whose beta or SE makes no z keeps its own.
    """

    def agreeing(directory: Path) -> Path:
        path = write(directory)
        gz = path.suffix == ".gz"
        raw = gzip.decompress(path.read_bytes()) if gz else path.read_bytes()
        lines = raw.decode("utf-8").split("\n")
        header = lines[0].split("\t")
        if "p_value" in header:
            at = {name: header.index(name) for name in ("beta", "standard_error", "p_value")}
            for i, line in enumerate(lines[1:], start=1):
                cells = line.split("\t")
                if len(cells) == len(header):
                    cells[at["p_value"]] = ssf_cases.implied_p(
                        cells[at["beta"]], cells[at["standard_error"]], cells[at["p_value"]]
                    )
                    lines[i] = "\t".join(cells)
        data = "\n".join(lines).encode("utf-8")
        path.write_bytes(gzip.compress(data) if gz else data)
        return path

    return agreeing


def _off_primary(directory: Path) -> Path:
    """A source declared hg19 whose first row the alt-target chain lifts onto an
    alt contig, which the Store does not hold (#376), and its second onto a
    primary one."""
    rows = [row(chrom=c, pos=str(p), effect=a, other=r) for c, p, r, a, _alid in
            (ALT_LIFTED_ROW, PRIMARY_LIFTED_ROW)]
    path = directory / "off-primary.tsv"
    path.write_text(text(MAIN, rows), encoding="utf-8")
    return path


#: What a Dense build reads: sources that between them meet every reason a
#: GWAS-SSF row is dropped for, and one declared hg19 whose lift puts a row off
#: the primary assembly.
_BUILDS: dict[str, tuple[Callable[[Path], Path], str]] = {
    "beta": (_agreeing(_written("beta")), "hg38"),
    "layout hm_": (_agreeing(_written("hm_ allele columns")), "hg38"),
    "hm_ unplaced": (_agreeing(_written("hm_ unplaced rows")), "hg38"),
    "unharmonised": (_agreeing(_written("no harmoniser column")), "hg38"),
    "off-primary": (_off_primary, "hg19"),
}


@pytest.fixture(scope="module")
def builds(tmp_path_factory: pytest.TempPathFactory) -> dict[str, tuple[Built, Built]]:
    return shared.paired_builds(
        tmp_path_factory.mktemp("builds"), _BUILDS, reader=GwasSsfReader, module=gwas_ssf,
        capability=GWAS_SSF_CAPABILITY,
    )


@pytest.mark.parametrize("name", list(_BUILDS))
def test_pass2_reads_gwas_ssf_batches_as_it_reads_its_associations(
    builds: dict[str, tuple[Built, Built]], name: str
) -> None:
    shared.assert_identical(*builds[name])


def test_the_builds_meet_every_drop_reason(builds: dict[str, tuple[Built, Built]]) -> None:
    """What the builds compare includes a row dropped for each reason a
    GWAS-SSF row can be: the one-row rule's two (ADR 0054), an indel each
    layout places no reference for (ADR 0079), a lift onto an alt contig, and a row
    its harmoniser placed nowhere (#410)."""
    assert shared.drop_reasons(builds) >= {
        "allele_invalid", "chromosome_missing", "se_unusable", "effect_missing", "z_nonfinite",
        "duplicate_collapsed", "duplicate_conflicting", "lift_off_primary",
        "indel_ssf_hm_code", "indel_ssf_hm_columns", "indel_ssf_unharmonised", "hm_unplaced",
    }


def test_the_shadow_refuses_batches_that_differ_from_the_associations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`conftest` shadows every GWAS-SSF read of the modules it names with
    `batch_fixtures.shadow_gwas_ssf`, re-reading it as batches; it must be able
    to fail."""
    (case,) = (c for c in CASES if c.name == "beta")
    path = case.write(tmp_path)
    batches = GwasSsfReader.stream_association_batches

    def negated(self: GwasSsfReader, tally: StreamTally | None = None) -> Any:
        return (replace(batch, z=-batch.z) for batch in batches(self, tally))

    shared.shadow_gwas_ssf(monkeypatch)
    assert list(GwasSsfReader(path).stream_associations())
    monkeypatch.setattr(GwasSsfReader, "stream_association_batches", negated)
    with pytest.raises(AssertionError, match="batches differ"):
        list(GwasSsfReader(path).stream_associations())
