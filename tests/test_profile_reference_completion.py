"""The Reference Completion profiler's artifact says what it measured (#309).

What would mislead is a split that does not account for the call it came from, a
cleanup that deletes what it did not make or leaves what it did, or an artifact
that names code it did not run. Each is checked against something measured
separately from the stages themselves.
"""

from __future__ import annotations

import pytest

from benchmarks.profile_reference_completion import (
    check_accounts_for_wall,
)


def test_accounted_time_must_match_the_calls_wall_time() -> None:
    check_accounts_for_wall(98.0, 100.0)
    with pytest.raises(RuntimeError, match="missing from the table"):
        check_accounts_for_wall(60.0, 100.0)
    with pytest.raises(RuntimeError, match="counted twice"):
        check_accounts_for_wall(140.0, 100.0)




def test_the_fill_count_reads_a_checkpoint_of_either_format(tmp_path) -> None:
    """#599 review: a checkpoint the current writer emits keys each fill by its block row
    (``f_local``); a baseline written before #599 keyed it by ALID (``f_alid``). The
    profiler counts either's fills, and refuses one with neither."""
    import numpy as np

    from benchmarks.profile_reference_completion import _checkpoint_fills
    from opengwasdb.completion.checkpoint import (
        BLOCK_FILL_DTYPE,
        BlockCompletionResult,
        QualityRow,
        write_block_checkpoint,
    )

    alids = ["1:100:A:C", "1:200:C:T", "1:300:A:G"]
    fills = np.array([(0, 0, 1.0, 0.5, 9), (2, 0, 2.0, 0.5, 7), (2, 1, 3.0, 0.25, 4)],
                     dtype=BLOCK_FILL_DTYPE)
    new = tmp_path / "new.npz"
    write_block_checkpoint(new, BlockCompletionResult("1/100-300", [QualityRow(0, 0.9, 2, 0)],
                                                      fills, alids))
    assert _checkpoint_fills(new) == 3
    old = tmp_path / "old.npz"
    np.savez(old, f_alid=np.array(["1:100:A:C", "1:300:A:G"]))
    assert _checkpoint_fills(old) == 2
    neither = tmp_path / "neither.npz"
    np.savez(neither, format=np.array([10]))
    with pytest.raises(KeyError, match="f_local"):
        _checkpoint_fills(neither)
