"""The Partner Rows' frames and their group (partner-rows §5.1, §5.2; ogld#67).

The frame's payload is written out here as a literal, byte by byte, so the encoder and the decoder
are held to the spec's layout rather than to each other. Two rows of 16 are a frame: row 5 holds
partners 3 and 7 at codes 52 and −90, row 6 holds partner 8 at code 120. Its deltas are m₀ − l for
each row's first partner (−2 and 2) and mᵢ − mᵢ₋₁ after that (4), and both planes are byte-shuffled.

The group's tests read the chunk file back at the path the array's own chunk key encoding gives,
never a name written here, as the spec says a reader must (partner-rows §5.1).
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence
from pathlib import Path

import numcodecs
import numpy as np
import pytest
import zarr
from partner_oracle import Pairs, far_pairs, near_pairs
from store_copies import TEST_STORE

from opengwasdb.ld.format import REncoding
from opengwasdb.ld.store import frames

#: The frame's decompressed payload, field by field (partner-rows §5.2), little-endian:
#: k = 2, lengths (2, 1), then the partner deltas (−2, 4, 2) and the codes (52, −90, 120),
#: each array stored as planes: every element's byte 0, then every element's byte 1, and so on.
K = bytes.fromhex("02000000")
LENGTHS = bytes.fromhex("0200000001000000")
DELTAS = bytes.fromhex("fe0402ff0000ff0000ff0000")
CODES = bytes.fromhex("34a67800ff00")
PAYLOAD = K + LENGTHS + DELTAS + CODES

#: What those bytes stand for: (partners, codes) per row, the frame's first row being 5.
ROWS = [
    (np.array([3, 7], dtype=np.int32), np.array([52, -90], dtype=np.int16)),
    (np.array([8], dtype=np.int32), np.array([120], dtype=np.int16)),
]
FIRST, NUMBER, ROWS_DUE = 5, 3, 2
ZSTD = numcodecs.Zstd(level=3, checksum=True)


def compressed(payload: bytes = PAYLOAD) -> bytes:
    """`payload` as a frame's bytes: one zstd frame, level 3, with its checksum."""
    return ZSTD.encode(payload)


def encoded(first: int, rows: list[tuple[np.ndarray, np.ndarray]], number: int = NUMBER) -> bytes:
    return frames.encode_frame(first, rows, chrom="22", number=number)


def test_the_encoder_writes_the_spec_s_payload_bytes() -> None:
    assert ZSTD.decode(encoded(FIRST, ROWS)) == PAYLOAD


# ------------------------------------------------------------------ the group


def frame_rows(rows: int, pairs: Sequence[tuple[int, int]]) -> list[tuple[np.ndarray, np.ndarray]]:
    """`rows` rows of the Partner Rows' shape holding `pairs` both ways, each at its own code: a
    fixture of the component's own shape: the group's tests hold a store's rows, not a
    codec's."""
    held: list[dict[int, int]] = [{} for _ in range(rows)]
    for code, (lo, hi) in enumerate(pairs, start=1):
        held[lo][hi] = code
        held[hi][lo] = code
    return [
        (
            np.array(sorted(row), dtype=np.int32),
            np.array([row[m] for m in sorted(row)], dtype=np.int16),
        )
        for row in held
    ]


#: Two frames' worth of rows: 20 rows, so frame 0 holds rows 0–15 and frame 1 rows 16–19.
PAIRS = [(0, 1), (0, 2), (1, 2), (1, 3), (2, 3), (4, 7), (16, 19)]
TWO_FRAMES = frame_rows(20, PAIRS)


def written(path: Path, rows: int) -> frames.FramesGroup:
    """A chromosome's Partner Rows group with `TWO_FRAMES` appended, as the emitter does."""
    group = frames.FramesGroup(open_store(path), "22", rows)
    for first in range(0, rows, frames.ROWS_PER_FRAME):
        group.add(TWO_FRAMES[first : first + frames.ROWS_PER_FRAME])
    return group


def open_store(path: Path) -> zarr.Group:
    return zarr.open_group(str(path), mode="w-", zarr_format=3)


def test_a_frame_of_more_rows_than_a_frame_holds_is_refused(tmp_path: Path) -> None:
    group = frames.FramesGroup(open_store(tmp_path / "store"), "22", rows=40)
    with pytest.raises(ValueError, match=str(frames.ROWS_PER_FRAME)):
        group.add(TWO_FRAMES[:17])


#: Forty rows, frames of 16, 16 and 8.
FORTY = frame_rows(40, PAIRS)


def encoder_stub(error_for: Callable[[int], Exception | None]) -> Callable[..., bytes]:
    """A stand-in for `frames.encode_frame`, with its exact signature: the call that is the
    n-th (from 1) raises `error_for(n)` when that is one, and otherwise encodes for real."""
    real = frames.encode_frame
    calls = 0

    def stub(
        first: int,
        rows: list[tuple[np.ndarray, np.ndarray]],
        *,
        chrom: str,
        number: int,
    ) -> bytes:
        nonlocal calls
        calls += 1
        error = error_for(calls)
        if error is not None:
            raise error
        return real(first, rows, chrom=chrom, number=number)

    return stub


def test_a_failed_compression_poisons_the_group_and_leaves_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A frame that never compressed is not a frame the chromosome holds: the group is poisoned, so
    # a second close cannot publish a component short of one, and no file is left behind.
    failing = encoder_stub(
        lambda number: RuntimeError("the compressor died") if number == 1 else None
    )

    monkeypatch.setattr(frames, "encode_frame", failing)
    group = frames.FramesGroup(open_store(tmp_path / "store"), "22", rows=32, workers=4)
    # Two frames, the first of them never compressed: before this was refused, the second close
    # published rows=32 with frames=1, a component short of a frame that looked whole.
    group.add(FORTY[:16])
    group.add(FORTY[16:32])
    with pytest.raises(RuntimeError, match="the compressor died"):
        group.close()
    with pytest.raises(ValueError, match="compressor died") as refused:
        group.close()
    assert "chromosome 22" in str(refused.value), refused.value
    partners = tmp_path / "store" / "partners"
    assert sorted(path.name for path in partners.iterdir()) == ["zarr.json"], "no group, no temp"


def test_the_group_is_published_whole_and_a_second_one_is_refused(tmp_path: Path) -> None:
    raw = encoded(0, TWO_FRAMES[:16], 0) + encoded(16, TWO_FRAMES[16:], 1)
    written(tmp_path / "store", rows=20).close()
    partners = tmp_path / "store" / "partners"
    published = zarr.open_group(str(partners / "22"), mode="r")
    assert published.attrs["frames"] == 2
    assert published.attrs["frames_bytes"] == len(raw)
    assert published["frames"].shape == (len(raw),)
    assert (partners / "22" / "zarr.json").is_file(), "the group's own metadata moved with it"
    assert not [path for path in partners.iterdir() if path.name.startswith(".")], (
        "a dot-prefixed leftover would make zarr's members() warn"
    )
    again = zarr.open_group(str(tmp_path / "store"), mode="r+")
    with pytest.raises(FileExistsError, match="partners/22 exists"):
        frames.FramesGroup(again, "22", rows=20)


def test_a_target_that_appeared_before_the_rename_is_refused_not_replaced(tmp_path: Path) -> None:
    # One writer per store, and a chromosome's group is written once: a target that is there when
    # the group is published, empty or not, is refused rather than replaced (issue
    # opengwas/ogld#67).
    group = frames.FramesGroup(open_store(tmp_path / "store"), "22", rows=16)
    group.add(FORTY[:16])
    target = tmp_path / "store" / "partners" / "22"
    target.mkdir()
    with pytest.raises(FileExistsError, match="partners/22 exists"):
        group.close()
    assert target.is_dir(), "the target is still the caller's"
    assert not list(target.iterdir()), "and nothing replaced it"
    assert not [path for path in target.parent.iterdir() if path.name.startswith(".")], (
        "nor left a temporary group behind"
    )


def test_a_refusal_from_a_pending_frame_names_its_own_number(tmp_path: Path) -> None:
    # With eight compressors three frames are pending at once; a row of the second must be named
    # frame 1, not the frame the appended offsets have reached (issue opengwas/ogld#67's review,
    # round 2).
    rows = frame_rows(48, [*PAIRS, (21, 24), (21, 30)])
    partners, codes = rows[21]
    rows[21] = (partners, codes[:-1])
    group = frames.FramesGroup(open_store(tmp_path / "store"), "22", rows=48, workers=8)
    for first in range(0, 48, 16):
        group.add(rows[first : first + 16])
    with pytest.raises(ValueError, match="frame 1 of chromosome 22, row 21") as refused:
        group.close()
    assert "2 partner(s) and 1 code(s)" in str(refused.value), refused.value


@pytest.mark.parametrize(
    ("partners", "what"),
    [([9, 7], "partners that do not ascend")],
)
def test_partners_that_do_not_ascend_are_refused_naming_the_row(
    partners: list[int], what: str
) -> None:
    # Strictly ascending, never the row: refused with the chromosome, the frame and the row, so a
    # malformed emitter names where it went wrong rather than raising a bare TypeError.
    rows = frame_rows(48, [*PAIRS, (5, 7), (5, 9)])
    rows[5] = (np.array(partners, np.int32), np.array([1, 2], dtype=REncoding.dtype))
    with pytest.raises(ValueError, match=what) as refused:
        encoded(0, rows[:16], 0)
    assert "frame 0 of chromosome 22" in str(refused.value), refused.value
    assert f"row 5 holds {what}" in str(refused.value), refused.value


def test_a_group_closed_with_rows_missing_is_refused(tmp_path: Path) -> None:
    group = frames.FramesGroup(open_store(tmp_path / "store"), "22", rows=20)
    group.add(TWO_FRAMES[:16])
    with pytest.raises(ValueError, match="16 of 20 rows"):
        group.close()


# ------------------------------------------------------------------

# The Partner Rows a store holds, on the committed Test Store (partner-rows §3, §5, §6; ogld#67).
#
# Every expected entry is reconstructed here from the store's own Near Band and Far Pairs with plain
# zarr and numpy, by ld-store §4's and §5's rules written out in this file: the Near Band's
# addresses, the Far Pairs' later rows, the Partner Floor at t_partner 0.01, and every kept pair in
# both variants' rows. The emitter's selection is never called, so a second layout of the same codes
# is held to the codes, not to itself.
#
# The store is the committed one, which the writer wrote (`scripts/ld/make_test_store.py --t-partner
# 0.01`); nothing here writes into `tests/ld/data/`.


#: The Test Store's distances (ld-store §7).
NEAR_BP, FAR_BP = 3_000_000, 10_000_000
PARTNER_FLOOR = 52
CHROMOSOMES = ("21", "22")


def kept(group: zarr.Group, chrom: str) -> Pairs:
    """The pairs the Partner Rows must hold of one chromosome, each once and both ways: every
    Near Band pair at the Partner Floor, and every Far Pair (which is at t_far, never above it)."""
    near_lo, near_hi, near_codes = near_pairs(group, chrom)
    far_lo, far_hi, far_codes = far_pairs(group, chrom)
    reaches = np.abs(near_codes) >= PARTNER_FLOOR
    near_lo, near_hi = near_lo[reaches], near_hi[reaches]
    near_codes = near_codes[reaches]
    lo = np.concatenate([near_lo, near_hi, far_lo, far_hi])
    hi = np.concatenate([near_hi, near_lo, far_hi, far_lo])
    codes = np.concatenate([near_codes, near_codes, far_codes, far_codes])
    order = np.lexsort((hi, lo))
    return lo[order], hi[order], codes[order]


def test_zarr_lists_the_test_stores_partner_rows_as_a_node_with_no_warning() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        members = zarr.open_group(str(TEST_STORE), mode="r").members(max_depth=None)
    warned = [str(w.message) for w in caught]
    assert not warned, f"a node in the hierarchy is listed, never warned of: {warned}"
    listed = {str(path) for path, _ in members}
    for chrom in CHROMOSOMES:
        assert f"partners/{chrom}/frames" in listed, listed
        assert f"partners/{chrom}/frames_idx" in listed, listed
