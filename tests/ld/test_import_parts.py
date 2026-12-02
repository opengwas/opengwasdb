"""Hail 0.2.64's worked literal, independent of the production decoder (opengwas/ogld#93)."""

import sys
from pathlib import Path

import numpy as np
import pytest
from ogquery.ld.format import InputError

from opengwasdb.ld.build.importing.matrix import correlation
from opengwasdb.ld.build.importing.parts import read_part

FIXTURE = Path(__file__).parent / "data" / "panukb"


@pytest.mark.parametrize("payload", [b"", b"\x01", b"\xff" * 16])
def test_corrupt_part_is_refused_by_name(tmp_path: Path, payload: bytes) -> None:
    part = tmp_path / "broken-part"
    part.write_bytes(payload)
    with pytest.raises(ValueError, match="broken-part"):
        read_part(part)


def test_missing_import_dependency_is_a_named_extra_refusal(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "lz4.block", None)
    with pytest.raises(InputError, match=r"lz4.block.*opengwasdb\[ld-import\]"):
        read_part(FIXTURE / "part-0")


def test_truncated_part_is_refused_by_name(tmp_path: Path) -> None:
    part = tmp_path / "short-part"
    part.write_bytes((FIXTURE / "part-0").read_bytes()[:-1])
    with pytest.raises(ValueError, match="short-part"):
        read_part(part)


# ------------------------------------------------------------------

# Literal covariance oracle, including invalid-diagonal loss classes (opengwas/ogld#93).


def test_covariance_becomes_a1_signed_correlation() -> None:
    # sqrt(4*1)=2, sqrt(4*9)=6, sqrt(1*9)=3; the middle A1 flips ALT.
    raw = np.array([[4, 1, -3], [1, 1, 0.75], [-3, 0.75, 9]])
    diagonal = np.array([4.0, 1, 9])
    signs = np.array([1, -1, 1])
    np.testing.assert_array_equal(
        correlation(raw, diagonal, diagonal, signs, signs),
        [[1, -0.5, -0.5], [-0.5, 1, -0.25], [-0.5, -0.25, 1]],
    )
