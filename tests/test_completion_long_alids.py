"""Completion carries an ALID over 64 bytes whole (#361).

Two insertions at one site whose ALIDs share their first 64 bytes are two
variants. Completion once cut each fill's ALID to 64 bytes, so both fills
resolved to one axis row, where the duplicate rule dropped the pair as two
disagreeing fills and both cells ended empty. Each fixture is
completed twice from one panel: its long ALIDs, and short ALIDs at the same
positions, which give each variant's right cell.

Below the completions, the fill-shard pass both layouts share
(`opengwasdb.completion.fill_shards`, #424): it shards checkpoint fills by whatever key
the layout writes by, carries each ALID whole, and applies one duplicate rule (D5), under
which fills that agree are one fill and fills that disagree are all dropped.
"""

from __future__ import annotations

import re
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest
import test_indel_pairs as pair

from opengwasdb.completion import fill_shards
from opengwasdb.completion.checkpoint import (
    BLOCK_FILL_DTYPE,
    BlockCompletionResult,
    QualityRow,
    write_block_checkpoint,
)
from opengwasdb.completion.ld_panel import PanelSource
from opengwasdb.completion.options import CompletionOptions
from opengwasdb.completion.schema import create_completion_quality_table
from opengwasdb.query import query_store
from opengwasdb.store.open import OpenGWASDBStore

PREFIX_ALLELE = "ACGT" * 15
#: Two insertions at 1:950000 that share their first 64 bytes, and one alone.
LONG = {
    "a": f"1:950000:G:G{PREFIX_ALLELE}TT",
    "b": f"1:950000:G:G{PREFIX_ALLELE}CC",
    "c": f"1:1050000:C:C{'GATTACA' * 12}",
    # 64 bytes, and the first 64 bytes of "a" and "b": cut, all three are one key.
    "d": f"1:950000:G:G{PREFIX_ALLELE[:52]}",
}
#: A seed whose LD matrix completion can impute every variant of the site from.
SEED = 1
OBSERVED = [
    ("1", "900000", "A", "G", "0.2", "0.1", "0.3"),
    ("1", "1000000", "A", "G", "-0.25", "0.1", "0.4"),
    ("1", "1100000", "A", "C", "0.15", "0.1", "0.45"),
    ("1", "1200000", "C", "T", "0.35", "0.1", "0.3"),
]


def _panel(root: Path, alids: dict[str, str]) -> Path:
    from ld_blocks import compress_indel_reference, write_ld_block

    panel = root / "ld_panel"
    write_ld_block(
        panel / "EUR" / "1", "900000-1300000",
        [
            ("1:900000:A:G", 0.35, 900_000),
            (alids["a"], 0.2, 950_000),
            (alids["b"], 0.25, 950_000),
            (alids["d"], 0.3, 950_000),
            ("1:1000000:A:G", 0.30, 1_000_000),
            (alids["c"], 0.4, 1_050_000),
            ("1:1100000:A:C", 0.45, 1_100_000),
            ("1:1200000:C:T", 0.3, 1_200_000),
        ],
        seed=SEED,
    )
    table = panel / "EUR" / "indel_reference.tsv"
    lines = ["#chromosome\tposition\tallele1\tallele2\treference\toutcome"]
    for alid in sorted(alids.values(), key=lambda a: int(a.split(":")[1])):
        _chrom, pos, a1, a2 = alid.split(":")
        lines.append(f"1\t{pos}\t{a1}\t{a2}\t{a1}\tsettled_agree")
    table.write_text("\n".join(lines) + "\n", encoding="utf-8")
    compress_indel_reference(table)
    return panel


def _dense(root: Path, alids: dict[str, str]) -> Path:
    from opengwasdb.layouts.dense.build_vcf import build_dense_from_vcf_manifest
    from opengwasdb.layouts.dense.complete import complete_dense_store

    source = pair._finngen(root / "bmi_irn.tsv", OBSERVED)
    observed = root / "observed.opengwasdb"
    build_dense_from_vcf_manifest(
        pair._manifest(root, source, "opengwasdb.finngen-r13"), observed,
        store_id="s", release_id="r",
    )
    completed = root / "completed.opengwasdb"
    complete_dense_store(
        observed, completed, PanelSource(_panel(root, alids)),
        CompletionOptions(min_cor=0.0, release_id="c"),
    )
    return completed


def _ragged(root: Path, alids: dict[str, str]) -> Path:
    from admission_helpers import ragged_ssf_store
    from region_tables import every_analysis, with_regions

    from opengwasdb.layouts.ragged.complete import complete_ragged_store

    observed, _ = ragged_ssf_store(root, pair._ssf_rows(OBSERVED))
    with_regions(observed, every_analysis(observed, "significant_trans", "1", 900_000, 1_300_000))
    completed = root / "completed.opengwasdb"
    complete_ragged_store(
        observed, completed, PanelSource(_panel(root, alids)),
        CompletionOptions(min_cor=0.0, release_id="c"),
    )
    return completed


def _z_of(store: Path, alids: list[str]) -> list[float]:
    with query_store(store) as q:
        analysis = "bmi_irn" if (store.parent / "bmi_irn.tsv").exists() else "trait_a"
        return q.lookup(alids, [analysis])["z"].tolist()


def _release(layout, root: Path, alids: dict[str, str], *, interrupt: bool) -> Path:
    """``layout``'s completion of ``alids``; with ``interrupt``, one that fails
    after its block checkpoints are written and is then resumed from them."""
    if not interrupt:
        return layout(root, alids)
    def crash(*_args, **_kwargs):
        raise RuntimeError("simulated crash")

    mp = pytest.MonkeyPatch()
    target = (
        "opengwasdb.layouts.dense.complete.shard_checkpoint_fills" if layout is _dense
        else "opengwasdb.completion.fill_shards.shard_checkpoint_fills"
    )
    mp.setattr(target, crash)
    try:
        with pytest.raises(RuntimeError, match="simulated crash"):
            layout(root, alids)
    finally:
        mp.undo()
    return _resume(layout, root)


def _resume(layout, root: Path) -> Path:
    from opengwasdb.completion.checkpoint import checkpoint_dir_for

    dst = root / "completed.opengwasdb"
    checkpoint_dir = checkpoint_dir_for(dst)
    blocks = list((checkpoint_dir / "blocks").glob("*.npz"))
    assert len(blocks) == 1
    with np.load(blocks[0], allow_pickle=False) as c:
        held = {a.decode() for a in c["b_long_alid"]}
    assert held & set(LONG.values()), "the checkpoint must hold long ALIDs, whole"
    if layout is _dense:
        from opengwasdb.layouts.dense.complete import resume_dense_completion as resume
    else:
        from opengwasdb.layouts.ragged.complete import resume_ragged_completion as resume
    resume(checkpoint_dir)
    return dst


def test_a_resume_from_long_alid_checkpoints_gives_the_uninterrupted_release(tmp_path) -> None:
    a, b, c, d = (LONG[k].encode() for k in "abcd")  # the fixture first
    assert min(len(a), len(b), len(c)) > 64 and len(d) == 64
    assert a[:64] == b[:64] == d and a != b
    layout = _ragged
    whole_root, resumed_root = tmp_path / "whole", tmp_path / "resumed"
    whole_root.mkdir()
    resumed_root.mkdir()
    whole = _release(layout, whole_root, LONG, interrupt=False)
    resumed = _release(layout, resumed_root, LONG, interrupt=True)

    keys = list(LONG.values())
    expected = _z_of(whole, keys)
    assert all(np.isfinite(expected)), "fixture: every long ALID is completed"
    assert _z_of(resumed, keys) == expected
    assert _z_of(resumed, ["1:1000000:A:G"]) == _z_of(whole, ["1:1000000:A:G"])


# ── the fill-shard pass (#424) ──────────────────────────────────────────────

#: The union axis the fills resolve against: ALID -> variant row.
AXIS = {"1:100:A:G": 0, "1:200:C:T": 1, "1:300:A:C": 2, "1:400:G:T": 3, "1:500:A:T": 4}

#: Two LD blocks' fills over three Analyses, each with its r2_pred code. Both
#: blocks fill Analysis 0 at 1:200 alike and at 1:300 differently; `1:999:A:G`
#: is on no axis.
BLOCKS = {
    "1/100-300": (
        [QualityRow(0, 0.9, 3, 0), QualityRow(1, None, 0, 2), QualityRow(2, 0.5, 1, 1)],
        [
            ("1:100:A:G", 0, 1.5, 0.25, 254),
            ("1:200:C:T", 0, 2.0, 0.5, 203),
            ("1:300:A:C", 0, 3.0, 0.5, 1),
            ("1:999:A:G", 0, 9.0, 0.5, 100),
            ("1:300:A:C", 2, -1.0, 0.125, 0),
        ],
    ),
    "1/200-500": (
        [QualityRow(0, 0.8, 3, 0), QualityRow(2, 0.7, 1, 0)],
        [
            ("1:200:C:T", 0, 2.0, 0.5, 203),
            ("1:300:A:C", 0, 3.5, 0.5, 128),
            ("1:500:A:T", 0, 5.0, 0.75, 255),
            ("1:400:G:T", 2, 4.0, 0.25, 77),
        ],
    ),
}


def _block_result(
    block_id: str, quality: list[QualityRow], rows: list[tuple[str, int, float, float, int]],
) -> BlockCompletionResult:
    alids = [row[0] for row in rows]
    fills = np.array([(i, *row[1:]) for i, row in enumerate(rows)], dtype=BLOCK_FILL_DTYPE)
    return BlockCompletionResult(block_id, quality, fills, alids)


def _blocks_dir(tmp_path: Path) -> Path:
    blocks = tmp_path / "blocks"
    blocks.mkdir()
    for block_id, (quality, fills) in BLOCKS.items():
        write_block_checkpoint(
            blocks / f"{block_id.replace('/', '__')}.npz",
            _block_result(block_id, quality, fills),
        )
    return blocks


def _shard(tmp_path: Path, key: fill_shards.ShardKey, impute_mask=None, **workers):
    """Run the shared pass into a staged release; return its shards and quality rows."""
    blocks = _blocks_dir(tmp_path)
    union = fill_shards.sorted_union_map(AXIS)
    dst = tmp_path / "out.opengwasdb"
    with OpenGWASDBStore.staging(dst, overwrite=True) as staged:
        with closing(staged.index_connection()) as db:
            create_completion_quality_table(db)
            db.commit()
        shard_dir, n_quality, _ = fill_shards.shard_checkpoint_fills(
            blocks, staged, union, len(AXIS), key, impute_mask=impute_mask, **workers
        )
        shards = {
            int(path.stem.split("-")[1]): np.concatenate(
                list(fill_shards.iter_fill_records(path))
            )
            for path in sorted(shard_dir.glob("*.bin"))
        }
    with closing(sqlite3.connect(dst / "index.sqlite")) as db:
        quality = db.execute(
            "SELECT analysis_index, block_id, pearson_r, n_imputed, n_missing "
            "FROM completion_quality ORDER BY rowid"
        ).fetchall()
    assert n_quality == len(quality)
    return shards, quality


def _records(shards: dict[int, np.ndarray]) -> list[tuple]:
    return sorted(
        (int(r["row"]), int(r["ai"]), float(r["z"]), float(r["se"]), int(r["r2_code"]))
        for records in shards.values()
        for r in records
    )


@pytest.mark.parametrize("workers", [1, 2])
def test_a_fill_s_r2_code_survives_its_checkpoint_and_the_fill_shards(tmp_path, workers):
    """Each fill's r2_pred code (#557) is written to its block checkpoint, read
    back with its fill and carried into the shard record of that fill, unchanged:
    0, 254 and 255 included. A fill on no axis row goes with its code."""
    codes = {code for _, fills in BLOCKS.values() for *_, code in fills}
    assert {0, 1, 254, 255} <= codes and len(codes) > 5  # the fixture first
    (tmp_path / "written").mkdir()
    blocks = _blocks_dir(tmp_path / "written")
    with np.load(blocks / "1__100-300.npz", allow_pickle=False) as saved:
        assert saved["f_r2"].dtype == np.uint8
        assert saved["f_r2"].tolist() == [254, 203, 1, 100, 0]

    shards, _ = _shard(tmp_path, fill_shards.by_row_band(2), n_workers=workers)
    expected = sorted(
        (AXIS[alid], ai, z, se, code)
        for _, fills in BLOCKS.values()
        for alid, ai, z, se, code in fills
        if alid in AXIS
    )
    assert _records(shards) == expected


def test_a_block_s_owned_fills_keep_their_r2_codes_into_the_shards(tmp_path):
    """From the kernel's prepared fills on: a block's owned fills keep each fill's
    r2_pred code (`completion.block._owned_rows`), leaving a ceded position out with
    its code, and the codes reach the shard records through the checkpoint (#557)."""
    from opengwasdb.completion.block import (
        PREPARED_FILL_DTYPE,
        BlockAnalysisResult,
        _owned_rows,
    )

    alids = list(AXIS)  # five block positions, each an axis row
    prepared = np.array(
        [(0, 1.5, 0.25, 254), (1, 2.0, 0.5, 7), (3, -4.0, 0.125, 128), (4, 3.0, 0.5, 42)],
        dtype=PREPARED_FILL_DTYPE,
    )
    assert len(set(prepared["r2_code"].tolist())) == len(prepared)  # fixture first
    ceded = np.array([False, False, False, False, True])  # the block's end goes to the next
    missing = np.array([True, True, False, True, True])
    fills, quality, _skipped = _owned_rows(
        2, BlockAnalysisResult(0.9, prepared, 0), np.ones(5, dtype=bool), ceded, missing
    )
    assert fills["r2_code"].tolist() == [254, 7, 128]
    assert quality.n_imputed == 3

    blocks = tmp_path / "blocks"
    blocks.mkdir()
    write_block_checkpoint(
        blocks / "1__100-500.npz", BlockCompletionResult("1/100-500", [quality], fills, alids)
    )
    union = fill_shards.sorted_union_map(AXIS)
    with OpenGWASDBStore.staging(tmp_path / "out.opengwasdb", overwrite=True) as staged:
        with closing(staged.index_connection()) as db:
            create_completion_quality_table(db)
            db.commit()
        shard_dir, _, _ = fill_shards.shard_checkpoint_fills(
            blocks, staged, union, len(AXIS), fill_shards.by_row_band(100)
        )
        band = fill_shards.fill_shard_path(shard_dir, 0)
        shards = {0: np.concatenate(list(fill_shards.iter_fill_records(band)))}
    assert _records(shards) == [
        (0, 2, 1.5, 0.25, 254), (1, 2, 2.0, 0.5, 7), (3, 2, -4.0, 0.125, 128)
    ]


def _without_r2(arrays: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {name: values for name, values in arrays.items() if name != "f_r2"}


def _wider_r2(arrays: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    # 257 would read as 1 if cast to uint8.
    return {**arrays, "f_r2": np.full(len(arrays["f_r2"]), 257, dtype=np.int16)}


def _short_r2(arrays: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {**arrays, "f_r2": arrays["f_r2"][:-1]}


def _scalar_r2(arrays: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {**arrays, "f_r2": np.uint8(203)}


@pytest.mark.parametrize(
    ("block_id", "damage", "message"),
    [
        ("1/100-300", _without_r2, "holds no f_r2"),
        ("1/100-300", _wider_r2, "f_r2 is int16, not uint8"),
        ("1/100-300", _short_r2, "f_r2 has shape \\(4,\\); its 5 fill\\(s\\) need \\(5,\\)"),
        ("1/100-300", _scalar_r2, "f_r2 has shape \\(\\); its 5 fill\\(s\\) need \\(5,\\)"),
        ("1/900-950", _without_r2, "holds no f_r2"),
    ],
)
def test_a_checkpoint_whose_r2_codes_are_not_its_fills_is_refused_by_name(
    tmp_path, block_id, damage, message
):
    """A current-format checkpoint carries one uint8 r2_pred code per fill (#557,
    ADR 0116 decision 9). One without them, with codes of another dtype, or with
    too few, is refused, naming the checkpoint, and an empty one is held to it as
    well, rather than read with codes it never held."""
    blocks = _blocks_dir(tmp_path)
    write_block_checkpoint(
        blocks / "1__900-950.npz", BlockCompletionResult("1/900-950", [QualityRow(0, None, 0, 1)])
    )
    path = blocks / f"{block_id.replace('/', '__')}.npz"
    with np.load(path, allow_pickle=False) as saved:
        arrays = {name: saved[name] for name in saved.files}
    assert "f_r2" in arrays and len(arrays["f_r2"]) == len(arrays["f_local"])  # fixture first
    with open(path, "wb") as fh:
        np.savez(fh, **damage(arrays))

    union = fill_shards.sorted_union_map(AXIS)
    with OpenGWASDBStore.staging(tmp_path / "out.opengwasdb", overwrite=True) as staged:
        with closing(staged.index_connection()) as db:
            create_completion_quality_table(db)
            db.commit()
        with pytest.raises(ValueError, match=rf"{re.escape(path.name)}.*{message}"):
            fill_shards.shard_checkpoint_fills(
                blocks, staged, union, len(AXIS), fill_shards.by_row_band(2)
            )


def test_agreeing_fills_are_one_and_disagreeing_fills_are_all_dropped(tmp_path):
    """D5 over one shard's records, as each layout applies them to the cells
    its source left missing: the two blocks' equal fills of Analysis 0 at
    1:200 are one imputed cell, their unequal fills at 1:300 leave it missing
    and unflagged, and a fill at an observed cell never lands. Read one record
    at a time, the comparison crosses batches and must give the same answer."""
    batch = 1
    shards, _ = _shard(tmp_path, fill_shards.by_analysis_batch(np.zeros(3, dtype=np.int64)))
    z = np.full((len(AXIS), 3), np.nan, dtype=np.float32)
    se = np.full_like(z, np.nan)
    imputed = np.zeros(z.shape, dtype=np.uint8)
    z[4, 0], se[4, 0] = 7.0, 0.5  # observed: the fill at 1:500 must not land
    filled = 0
    for start in range(0, len(shards[0]), batch):
        records = shards[0][start : start + batch]
        filled += fill_shards.apply_fill_batch(
            z, se, imputed, records["row"], records["ai"], records["z"], records["se"]
        )
    conflicted = imputed == fill_shards.CONFLICTED
    assert conflicted[2, 0] and conflicted.sum() == 1
    fill_shards.clear_conflicted(z, se, imputed, conflicted)

    assert (z[1, 0], se[1, 0], imputed[1, 0]) == (2.0, 0.5, 1)
    assert np.isnan(z[2, 0]) and np.isnan(se[2, 0]) and imputed[2, 0] == 0
    assert (z[4, 0], imputed[4, 0]) == (7.0, 0)
    assert filled == int((imputed == 1).sum()) == 4  # 1:100 and 1:200 of 0; 1:300, 1:400 of 2


# --- ALIDs over 64 bytes are carried whole (#361) -----------------------------

#: Two indel ALIDs that share their first 64 bytes and differ after, as repeat
#: insertions at one position do, and a third long one alone at its prefix.
LONG_PREFIX = "2:5000:A:" + "ACGT" * 15
LONG_A = LONG_PREFIX + "TT"
LONG_B = LONG_PREFIX + "GG"
LONG_C = "2:6000:A:" + "ACGT" * 40
LONG_AXIS = {"2:4000:A:G": 0, LONG_A: 1, LONG_B: 2, "2:5500:C:T": 3, LONG_C: 4}


def _long_fills() -> list[tuple[str, int, float, float, int]]:
    return [
        (LONG_A, 0, 1.0, 0.5, 254),
        (LONG_B, 0, 2.0, 0.5, 203),
        (LONG_C, 1, 3.0, 0.25, 128),
        ("2:5500:C:T", 1, 4.0, 0.25, 64),
        (LONG_PREFIX + "CC", 0, 9.0, 0.5, 1),  # shares the prefix; on no axis row
    ]


def test_each_long_alid_fill_reaches_its_own_row(tmp_path) -> None:
    """A fill of an ALID over 64 bytes names the row of that ALID, not the row
    of whichever ALID shares its first 64 bytes; a fill of an ALID no row has
    is dropped, though it shares that prefix."""
    assert all(len(a.encode()) > 64 for a in (LONG_A, LONG_B, LONG_C))  # fixture first
    assert LONG_A.encode()[:64] == LONG_B.encode()[:64] and LONG_A != LONG_B
    blocks = tmp_path / "blocks"
    blocks.mkdir()
    write_block_checkpoint(
        blocks / "2__1-9.npz",
        _block_result("2/1-9", [QualityRow(0, 0.5, 3, 0)], _long_fills()),
    )
    union = fill_shards.sorted_union_map(LONG_AXIS)
    dst = tmp_path / "out.opengwasdb"
    with OpenGWASDBStore.staging(dst, overwrite=True) as staged:
        with closing(staged.index_connection()) as db:
            create_completion_quality_table(db)
            db.commit()
        shard_dir, _, _ = fill_shards.shard_checkpoint_fills(
            blocks, staged, union, len(LONG_AXIS), fill_shards.by_row_band(100)
        )
        shards = {
            int(path.stem.split("-")[1]): np.concatenate(list(fill_shards.iter_fill_records(path)))
            for path in sorted(shard_dir.glob("*.bin"))
        }

    assert _records(shards) == [
        (1, 0, 1.0, 0.5, 254), (2, 0, 2.0, 0.5, 203), (3, 1, 4.0, 0.25, 64),
        (4, 1, 3.0, 0.25, 128),
    ]


