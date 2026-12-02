"""ogld#16: each LD Store records its encoding, and the writer and validation use it.

Stores of the Test Panel's reference r at k = 10 are the committed one at × 511 (the HGDP+1kGP
stores') and one at × 2047 (UK Biobank EUR's) written by the Test Store's own script, once per
worker.
Expected values are the reference r and each scale's literals: a code is computed here as ld-store
§3 writes it (`support.codes`), and each floor is ld-store §3's, never ogld's arithmetic.
"""

from __future__ import annotations

import importlib
import re
import shutil
import sys
from functools import cache
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
import zarr
from ld_script_modules import load_script
from store_copies import R_SCALE, TEST_STORE

import opengwasdb.ld

CONTRACT = Path(__file__).resolve().parent / "contract"
REPOSITORY = Path(__file__).resolve().parents[2]
SLACK = 1e-9


@cache
def contract(name: str) -> ModuleType:
    """A module of the contract tests: `support`, or `test_store` and its breakers."""
    if str(CONTRACT) not in sys.path:
        sys.path.insert(0, str(CONTRACT))
    return importlib.import_module(name)


_STORES: dict[int, Path] = {}


def store_at(scale: int, factory: pytest.TempPathFactory) -> Path:
    """The Test Panel's reference r at k = 10 at × `scale`: the committed Test Store at its own
    scale, and otherwise written once per worker by the script that wrote it."""
    if scale == R_SCALE:
        return TEST_STORE
    if scale not in _STORES:
        out = factory.mktemp(f"x{scale}") / "store"
        _STORES[scale] = load_script("make_test_store").write_test_store(10, out, scale, 0.01)
    return _STORES[scale]


@cache
def every_pair(location: Path) -> tuple[opengwasdb.ld.LDMatrix, np.ndarray]:
    """The matrix of every variant of a store at `location`, and the reference r it holds."""
    support = contract("support")
    rows = tuple(int(row) for row in support.passing_rows())
    return opengwasdb.ld.open(location).matrix(support.alids(rows)), support.reference_matrix(
        10, rows
    )


# ------------------------------------------------------------------ the round trip


def test_a_store_reads_back_every_pair_within_half_its_own_step(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    # At × 2047, UK Biobank EUR's scale, not the committed Test Store's × 511: the store is written
    # at a scale of its own, and read back at it.
    scale = 2047
    m, ref = every_pair(store_at(scale, tmp_path_factory))
    stored = m.kinds() == "stored"
    np.fill_diagonal(stored, False)
    assert stored.sum() > 1000, "the store must hold many pairs for this to mean anything"
    assert np.all(np.abs(m.r[stored] - ref[stored]) <= 1 / (2 * scale) + SLACK)
    # Exactly the code ld-store §3 gives the reference r, read back at this store's scale.
    np.testing.assert_array_equal(m.r[stored], contract("support").stored_at(ref[stored], scale))


# ------------------------------------------------------------------ validation at each scale


def test_validation_judges_codes_at_the_store_s_scale(
    tmp_path: Path, tmp_path_factory: pytest.TempPathFactory
) -> None:
    # 600 is a code of a × 2047 store, and past the scale of a × 511 one: there r̂ would be 1.17.
    for scale, passes in ((2047, True), (511, False)):
        copy = shutil.copytree(store_at(scale, tmp_path_factory), tmp_path / f"x{scale}")
        band = zarr.open_array(copy / "near" / "22" / "r", mode="r+")
        band[7] = 600
        found = opengwasdb.ld.validate(copy)
        assert (not found["near.codes"]) is passes, found["near.codes"]
        if not passes:
            assert "a code past the scale, |code| > 511 at 7" in found["near.codes"][0].message
            with pytest.raises(ValueError, match="600"):
                opengwasdb.ld.open(copy).matrix(contract("support").alids(_chr22_rows()[:20]))


def _chr22_rows() -> np.ndarray:
    support = contract("support")
    rows = support.passing_rows()
    return rows[support.panel_data().variants().chrom[rows] == "22"]


# ------------------------------------------------------------------ one owner


#: What names r's encoding: the scales and the reserved code as numbers, the container's dtype,
#: the constants that held them before ogld#16, and the record's keys read past its owner. A
#: build's `r_scale` input names no scale; it carries the one it is given.
OWNED = re.compile(
    r"\b(?:511|2047|3276[78]|65534)\b"
    r"|\bint16\b|['\"][<>=|]?i2['\"]"
    r"|\b(?:R_SCALE|RESERVED_CODE|R_DTYPE|QUANTISATION_ERROR|ENCODING)\b"
    r"|['\"](?:r_scale|r_dtype|r_reserved_code|rounding)['\"]"
)
#: The encoding's owner (ld-store §3; docs/architecture/ownership.md).
OWNER = "opengwasdb/ld/format/encoding.py"
#: The phrases that name a scale on purpose, per file: the scale the Test Panel's selection judged
#: Stored r at, and the Test Store script's documentation of the scale it is run at. A literal is
#: let through only inside one of these phrases on its line; any other, such as a code written as
#: `r * 511`, fails.
NAMED_ON_PURPOSE = {
    "scripts/ld/test_panel/params.py": (
        "× 32767, the one encoding there was",
        "The Test Store is × 511 (ogld#16, ADR 0090)",
        "r_scale: int = 32767",
    ),
    "scripts/ld/bench/build_layouts.py": ("PANEL_SCALE: Final = 511",),
    "opengwasdb/ld/build/importing/run.py": ("PANUKB_SCALE: Final = 2047",),
    "scripts/ld/bench/partner_carry.py": ("T_PARTNER, SCALE = 0.01, 511",),
    "scripts/ld/make_test_store.py": (
        "quantised at × 511, HGDP+1kGP EUR's encoding",
        "the committed Test Store is × 511, and tests write",
        "× 32767 stores beside it.",
        "511 for the committed Test Store, HGDP+1kGP EUR's",
        # The k = 0 Test Store's recipe, which ogquery's copy records (opengwas/ogquery#2).
        "--r-scale=511 --t-partner=0.01 --k 0",
    ),
}
SCALE_LITERAL = re.compile(r"\b(?:511|2047|32767)\b")


def on_purpose(name: str, line: str, match: re.Match[str]) -> bool:
    """Whether `match` is a scale literal inside one of `name`'s phrases on `line`."""
    if not SCALE_LITERAL.fullmatch(match.group()):
        return False
    for phrase in NAMED_ON_PURPOSE.get(name, ()):
        at = line.find(phrase)
        if at >= 0 and at <= match.start() and match.end() <= at + len(phrase):
            return True
    return False


def test_no_module_outside_the_encoding_names_a_scale_a_dtype_or_a_reserved_code() -> None:
    # Every Python file of the package and of scripts/, docstrings and comments included.
    found = []
    for path in sorted(
        [*REPOSITORY.glob("opengwasdb/ld/**/*.py"), *REPOSITORY.glob("scripts/ld/**/*.py")]
    ):
        name = str(path.relative_to(REPOSITORY))
        if name == OWNER:
            continue
        for number, line in enumerate(path.read_text().splitlines(), start=1):
            found += [
                f"{name}:{number}: {match.group()}"
                for match in OWNED.finditer(line)
                if not on_purpose(name, line, match)
            ]
    assert found == []
