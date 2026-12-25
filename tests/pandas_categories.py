"""pandas 3.1's category inference, for a test to read through under any pandas.

From pandas 3.1 (GH#56044), `read_csv` gives a column read as ``"category"`` the
type its distinct cells would have as an ordinary column: a block of harmoniser
codes arrives as the ints ``10`` and ``11``, and ``01``, `` 1`` and ``1.0``
merge into one float ``1.0``. The lock installs pandas 3.0.6, which keeps every
category the text the source spells, so a reader that asks for ``"category"``
passes every test there and reads wrongly (or crashes) for a user whose
``pip install`` resolved pandas 3.1.

`infer_categories` makes the running pandas behave as 3.1 does for every column
a `read_csv` call asks to read as a category; under pandas 3.1 or later it
changes nothing, and the real inference runs. `test_columnar_categories` holds
`inferred` to pandas 3.1's own answer wherever pandas 3.1 is installed.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterator, Mapping
from types import TracebackType
from typing import Any

import numpy as np
import pandas as pd
import pytest
from packaging.version import Version

#: Whether the running pandas infers a category's type itself.
INFERS = Version(pd.__version__).release >= (3, 1)

#: The spellings pandas 3.1 reads a category of as a bool, case aside.
_BOOLS = {"true": True, "false": False}


def _converted(cells: list[str]) -> np.ndarray | None:
    """``cells`` as pandas 3.1 types them, or ``None`` where it keeps them text."""
    if not cells:
        return None
    if all(cell.lower() in _BOOLS for cell in cells):
        return np.array([_BOOLS[cell.lower()] for cell in cells])
    if any(not cell.strip() for cell in cells):
        return None
    try:
        numbers = pd.to_numeric(pd.Series(cells, dtype=object), errors="raise")
    except (ValueError, TypeError):
        return None
    if numbers.isna().any():
        return None
    converted: np.ndarray = numbers.to_numpy()
    return converted


def inferred(column: pd.Series) -> pd.Series:
    """A categorical ``column`` of text as pandas 3.1's `read_csv` would have read
    it: its categories typed, and categories that type alike merged."""
    cells = column.cat.categories.to_numpy(dtype=object).tolist()
    converted = _converted(cells)
    if converted is None:
        return column
    codes = column.cat.codes.to_numpy()
    assert codes.min(initial=0) >= 0, "a category column read a missing cell"
    return pd.Series(pd.Categorical(converted[codes]), index=column.index, name=column.name)


def _category_columns(dtype: object) -> list[Hashable]:
    if not isinstance(dtype, Mapping):
        return []
    return [
        column for column, kind in dtype.items()
        if (isinstance(kind, str) and kind == "category") or isinstance(kind, pd.CategoricalDtype)
    ]


def _infer(frame: pd.DataFrame, columns: list[Hashable]) -> pd.DataFrame:
    for column in columns:
        if column in frame.columns:
            frame[column] = inferred(frame[column])
    return frame


class _Chunks:
    """A chunked `read_csv`'s reader, each chunk inferred as pandas 3.1 infers it."""

    def __init__(self, reader: Any, columns: list[Hashable]) -> None:
        self.reader, self.columns = reader, columns

    def __enter__(self) -> _Chunks:
        self.reader.__enter__()
        return self

    def __exit__(
        self, kind: type[BaseException] | None, error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        self.reader.__exit__(kind, error, trace)

    def __iter__(self) -> Iterator[pd.DataFrame]:
        for frame in self.reader:
            yield _infer(frame, self.columns)


def infer_categories(monkeypatch: pytest.MonkeyPatch) -> list[Hashable]:
    """Make every `pd.read_csv` infer its category columns as pandas 3.1 does.

    Returns the list each category column a call asked for is appended to, so a
    test can tell a reader that asked for none from one this never reached.
    """
    asked: list[Hashable] = []
    if INFERS:
        return asked
    read_csv = pd.read_csv

    def inferring(*args: Any, **kwargs: Any) -> Any:
        columns = _category_columns(kwargs.get("dtype"))
        asked.extend(columns)
        read = read_csv(*args, **kwargs)
        if kwargs.get("chunksize") is not None or kwargs.get("iterator"):
            return _Chunks(read, columns)
        return _infer(read, columns)

    monkeypatch.setattr(pd, "read_csv", inferring)
    return asked
