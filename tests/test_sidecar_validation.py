"""The rules that judge a 0.3.0 release's variant sidecars (#467, #468).

`variant_table.alid_sidecar` fails an ALID sidecar whose four files are present and
loadable but name a row by another ALID: only the rule can see it, and a clean
release passes it. `variant_table.position_sidecar` fails a position sidecar whose
rows are out of order, in a layout other than Dense.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np

from opengwasdb.store_reader.alid_sidecar import AlidSidecar, write_alid_sidecar
from opengwasdb.store_reader.position_sidecar import POSITION_FILENAME
from opengwasdb.validation import validate_store

RULE = "variant_table.alid_sidecar"


def _alids(store: Path) -> list[str]:
    sidecar = AlidSidecar.open(store)
    assert sidecar is not None
    return sidecar.alids(np.arange(sidecar.n_rows)).tolist()


def _two_rows_of_one_length(alids: list[str]) -> tuple[int, int]:
    seen: dict[int, int] = {}
    for row, alid in enumerate(alids):
        if len(alid) in seen:
            return seen[len(alid)], row
        seen[len(alid)] = row
    raise AssertionError("fixture: no two ALIDs of one length")


def swap_two_rows(store: Path) -> None:
    """Rows `i` and `j` named by each other's ALID, every structure intact."""
    alids = _alids(store)
    i, j = _two_rows_of_one_length(alids)
    alids[i], alids[j] = alids[j], alids[i]
    write_alid_sidecar(store, alids)


def test_the_fixture_is_clean_and_judged(dense_store_path):
    # Three rows, two of one ALID length: enough for every corruption below.
    alids = _alids(dense_store_path)
    assert len(alids) >= 3 and _two_rows_of_one_length(alids)
    result = validate_store(dense_store_path, rules={RULE})
    assert result.ok, result.errors
    assert result.of(RULE) == [], "a clean 0.3.0 release passes without a finding"
    assert RULE not in {f.rule for f in result.skips}


def test_a_row_named_by_another_alid_fails_the_alid_rule(dense_store_path):
    swap_two_rows(dense_store_path)

    result = validate_store(dense_store_path, rules={RULE})

    assert result.failed() == {RULE}, result.errors
    assert any("by another ALID than variants.tsv.gz" in error for error in result.errors)


def test_the_position_rule_judges_a_ragged_release(
    range_releases: dict[str, Path], tmp_path: Path
) -> None:
    """Chromosome 1's first and last rows trade positions."""
    store = Path(shutil.copytree(range_releases["ragged"], tmp_path / "ragged"))
    assert validate_store(store).ok
    positions = np.load(store / POSITION_FILENAME)
    np.save(store / POSITION_FILENAME, positions[[4, 1, 2, 3, 0, 5, 6, 7]])
    assert validate_store(store).failed() == {"variant_table.position_sidecar"}
