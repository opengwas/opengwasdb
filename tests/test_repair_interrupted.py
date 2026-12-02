"""`repair_eaf_chunks` survives a process that dies mid-swap (#244 review, finding 3).

The repair swaps a rechunked copy in with two renames: `name -> .name.old`, then
`.name.rechunking -> name`, then deletes the backup. Each rename is atomic; the
pair is not. An exception between them rolls back, but a process that dies there
(a kill, an out-of-memory, a power cut) leaves the published release without
`name` at all. Before this fix the next run skipped the array as absent,
reported nothing repaired and left the release broken.

The next run now recovers deterministically from whichever state a death left,
and refuses a state no single death can leave.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest
from swap_interruption import ProcessDeath, die_on_second_move
from test_eaf_encoding_layouts import make_store_needing_eaf_repair

from opengwasdb.repair import repair_eaf_chunks
from opengwasdb.store import open_store
from opengwasdb.store_reader.encoding.codec import EAF_BASELINE
from opengwasdb.validation import validate_store

TEMPORARY = f".{EAF_BASELINE}.rechunking"
BACKUP = f".{EAF_BASELINE}.old"


def _baseline(store: Path) -> np.ndarray:
    return np.asarray(open_store(store).arrays()[EAF_BASELINE][:])


def _entries(store: Path) -> set[str]:
    return {p.name for p in (store / "data.zarr").iterdir()}


def test_a_death_between_the_renames_is_recovered_on_the_next_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = make_store_needing_eaf_repair(tmp_path)
    original = _baseline(store)
    assert np.isfinite(original).any()

    with monkeypatch.context() as patch:
        die_on_second_move(patch)
        with pytest.raises(ProcessDeath):
            repair_eaf_chunks(store)
    # The state a death leaves: no canonical array, the original under its backup name.
    entries = _entries(store)
    assert EAF_BASELINE not in entries and BACKUP in entries and TEMPORARY in entries

    repaired = repair_eaf_chunks(store)

    assert [(item.old_chunk, item.new_chunk) for item in repaired] == [(8, 3)]
    assert not _entries(store) & {BACKUP, TEMPORARY}
    np.testing.assert_array_equal(_baseline(store), original)
    assert validate_store(store).ok


def test_a_death_after_the_swap_leaves_a_backup_the_next_run_removes(tmp_path: Path) -> None:
    store = make_store_needing_eaf_repair(tmp_path)
    data = store / "data.zarr"
    shutil.copytree(data / EAF_BASELINE, tmp_path / "original-baseline")
    repair_eaf_chunks(store)
    repaired = _baseline(store)
    # The state a death after the second rename leaves: the new array in place,
    # the original still under its backup name.
    shutil.copytree(tmp_path / "original-baseline", data / BACKUP)

    assert repair_eaf_chunks(store) == []

    assert BACKUP not in _entries(store)
    np.testing.assert_array_equal(_baseline(store), repaired)
    assert validate_store(store).ok


#: The leftover states a single death cannot leave, as the names present. Each
#: is built from the canonical array, and the repair must refuse it untouched.
#: The copy alone is the review's case (round 2): the old recovery deleted it,
#: the only remaining baseline, and returned [].
