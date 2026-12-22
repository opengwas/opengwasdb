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


def test_the_bands_subcommand_profiles_a_slice_of_a_real_completion(tmp_path) -> None:
    """#599 review round 2: the profiler's `bands` subcommand drives the completion's own
    band functions, so a change to their signatures broke it and no test saw. It runs here
    on a small Dense completion: the slice's band rows are the ones the completion sizes
    for its Analyses (`completion_band_rows(shard_rows, n_analyses)`), and its artifact
    accounts for its wall time."""
    import json

    from benchmarks.profile_reference_completion import main
    from opengwasdb.layouts.dense import complete as dense
    from opengwasdb.layouts.dense.constants import dense_layout_records
    from tests.test_dense_completion import (
        SOURCE_HEADER,
        SOURCE_ROWS,
        _make_ld_panel,
        build_dense_fixture,
    )

    tsv = tmp_path / "associations.tsv"
    tsv.write_text(SOURCE_HEADER + "\n" + "\n".join(SOURCE_ROWS) + "\n", encoding="utf-8")
    source = tmp_path / "obs.opengwasdb"
    build_dense_fixture([tsv], source, store_id="test", release_id="obs-v1",
                        reference_assembly="GRCh38")
    panel = _make_ld_panel(tmp_path / "panel")
    output = tmp_path / "bands.json"
    assert main(["bands", str(source), str(panel), "--work", str(tmp_path / "work"),
                 "--output", str(output), "--allow-dirty", "--bands", "1",
                 "--n-workers", "1", "--load-period", "60"]) == 0
    artifact = json.loads(output.read_text(encoding="utf-8"))
    assert artifact["n_analyses"] >= 2, "fixture: a band across Analyses"
    shard_rows = int(dense_layout_records(
        (artifact["union_variants"], artifact["n_analyses"]), hint=dense.DEFAULT_CHUNK_SHAPE,
    )["shard_shape"][0])
    assert artifact["band_rows"] == dense.completion_band_rows(shard_rows, artifact["n_analyses"])
    assert artifact["slice_rows"] > 0 and artifact["bands_run"] == 1
    assert not (tmp_path / "work").exists(), "the profile removes what it made"
