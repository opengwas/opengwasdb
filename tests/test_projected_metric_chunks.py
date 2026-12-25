"""Parity between the row-wise and blocked metrics projections (issue #209).

`stream_projected_metric_chunks` exists only to be faster than
`stream_projected_metrics`; the moment it also answers differently it is worse
than the slow thing it replaces, because nothing downstream would notice. Every
test here asserts the two produce the same rows, in the same order, with the
row-wise projection as the reference.

The fixtures deliberately reuse the shapes issue #179 and #209 already found
worth covering -- reordered columns, the legacy `hm_*` layout, ragged and quoted
rows, invalid alleles, orientation and duplicates -- plus the cases the blocked
path can get wrong on its own: a chromosome spelled like a missing-value token,
a position that is a float literal, and a block boundary falling mid-file.
"""

from __future__ import annotations

import gzip
import math
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import pytest
from pandas_categories import infer_categories

from opengwasdb.readers.gwas_ssf import _METRICS_COLUMNS as _SSF_COLUMNS
from opengwasdb.readers.gwas_ssf import MAIN_COLUMNS_REFERENCE
from opengwasdb.readers.orientation import is_palindromic
from opengwasdb.readers.tabular import (
    MetricsChunk,
    stream_projected_metric_chunks,
    stream_projected_metrics,
)

#: GWAS-SSF's columns as a file whose main columns are harmonised reads them: a
#: row whose `hm_code` is 10 or 11 declares its `other_allele` the reference.
#: Both paths must apply it alike (ADR 0079).
_METRICS_COLUMNS = replace(_SSF_COLUMNS, reference=MAIN_COLUMNS_REFERENCE)

_HEADER = (
    "chromosome base_pair_location effect_allele other_allele beta standard_error"
    " effect_allele_frequency"
).split()


def _write(path: Path, header: Sequence[str], rows: Sequence[Sequence[str]]) -> Path:
    with gzip.open(path, "wt", encoding="utf-8", newline="") as fh:
        fh.write("\t".join(header) + "\n")
        for row in rows:
            fh.write("\t".join(row) + "\n")
    return path


def _number(value: float | None) -> float | None:
    """One statistic as a comparable value; `NaN` and `None` are both absent."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    return float(value)


def _row_wise(path: Path) -> list[tuple[object, ...]]:
    return [
        (
            row.alid,
            row.flipped,
            is_palindromic(row.ref, row.alt),
            _number(row.af_alt),
            _number(row.beta),
            _number(row.se),
        )
        for row in stream_projected_metrics(path, _METRICS_COLUMNS)
    ]


def _blocked(path: Path, chunk_rows: int = 1_000_000) -> list[tuple[object, ...]]:
    signatures: list[tuple[object, ...]] = []
    for chunk in stream_projected_metric_chunks(path, _METRICS_COLUMNS, chunk_rows=chunk_rows):
        assert isinstance(chunk, MetricsChunk)
        for index in range(len(chunk)):
            signatures.append(
                (
                    chunk.alid[index],
                    bool(chunk.flipped[index]),
                    bool(chunk.palindromic[index]),
                    _number(chunk.af_alt[index]),
                    _number(chunk.beta[index]),
                    _number(chunk.se[index]),
                )
            )
    return signatures


def test_duplicate_projected_column_raises(tmp_path: Path) -> None:
    """Two columns with one non-effect projected name would silently read the wrong one."""
    header = [*_HEADER, "standard_error"]
    rows = [["1", "100", "A", "G", "0.1", "0.05", "0.2", "0.9"]]
    path = _write(tmp_path / "duplicate.tsv.gz", header, rows)

    with pytest.raises(ValueError, match="appears 2 times"):
        list(stream_projected_metric_chunks(path, _METRICS_COLUMNS))


# --- a column pandas 3.1 would type (GH#56044) ---

#: Every chromosome and harmoniser code a number, spelt several ways only the text
#: tells apart: `01` names no chromosome, ` 1` is chromosome 1 and `1.0` a contig
#: of its own, and an indel is placed only where its code is 10 or 11.
_NUMERIC_ROWS = [
    [chromosome, str(100 * i), alt, ref, "0.1", "0.05", "0.2", code]
    for i, (chromosome, alt, ref, code) in enumerate([
        ("1", "G", "A", "10"), ("01", "G", "A", "10"), ("1.0", "G", "A", "11"),
        (" 1", "G", "A", "5"), ("23", "G", "A", "10"), ("2", "AT", "A", "10"),
        ("2", "AT", "A", "5"), ("1", "C", "T", "11"),
    ], start=1)
]


@pytest.mark.parametrize("chunk_rows", [1, 3, 1_000_000])
def test_numbers_spelt_as_text_parity_whatever_pandas_infers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, chunk_rows: int
) -> None:
    """With pandas reading a category as pandas 3.1 does, the blocked projection
    still judges each cell as the source spells it, as the row-wise one does."""
    path = _write(tmp_path / "numeric.tsv.gz", [*_HEADER, "hm_code"], _NUMERIC_ROWS)
    reference = _row_wise(path)
    alids = [row[0] for row in reference]
    assert alids == ["1:100:A:G", "1.0:300:A:G", "1:400:A:G", "X:500:A:G", "2:600:A:AT",
                     "1:800:C:T"], "the fixture no longer holds what it is named for"
    asked = infer_categories(monkeypatch)
    assert _blocked(path, chunk_rows) == reference
    assert asked == [], "a chunk read a column as pandas' category, whose type pandas infers"


# --- z-score derivation parity (issue #215) ---

_Z_HEADER = (
    "chromosome base_pair_location effect_allele other_allele z"
    " effect_allele_frequency n"
).split()


def test_z_score_parity_without_a_sample_size_column(tmp_path: Path) -> None:
    """Without `n`/`N` the derivation is unusable in both paths, identically."""
    header = [column for column in _Z_HEADER if column != "n"]
    rows = [["1", "100", "A", "G", "-2.0", "0.25"]]
    path = _write(tmp_path / "z_no_n.tsv.gz", header, rows)

    reference = _row_wise(path)
    assert [row[4] for row in reference] == [None], "no N means no derived beta"
    assert _blocked(path) == reference


# ── shared fixture rows: imported by `test_column_map_reader` ──────────────


