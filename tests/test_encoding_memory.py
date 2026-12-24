"""The host-memory reading and the pool it sizes (#320).

Two rules live here because more than one pass needs them: what the host says it
has available, and how many workers fit in a quarter of that. The reading is
strict on purpose -- a malformed `/proc/meminfo` is `None`, not arithmetic on a
number nobody meant -- because the value it carries decides how much of a shared
host a phase may take.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from opengwasdb.encoding.memory import (
    available_memory_bytes,
    resident_bytes,
    workers_within_memory,
)


def _meminfo(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "meminfo"
    path.write_text(body, encoding="ascii")
    return path


@pytest.mark.parametrize(
    "body",
    ["MemAvailable: 900000000 kB extra\n", ""],
    ids=["extra-field", "empty"],
)
def test_anything_but_a_whole_number_of_kilobytes_is_unreadable(
    tmp_path: Path, body: str
) -> None:
    assert available_memory_bytes(_meminfo(tmp_path, body)) is None


def test_a_missing_file_is_unreadable(tmp_path: Path) -> None:
    assert available_memory_bytes(tmp_path / "absent") is None


def test_workers_are_capped_by_the_budget_and_never_zero() -> None:
    per_band = 100
    # The build's own count is the ceiling.
    assert workers_within_memory(8, per_band, 10 * per_band) == 8
    # The budget is the ceiling when it is smaller.
    assert workers_within_memory(8, per_band, 3 * per_band) == 3
    # A budget too small for one band is one worker, not zero: the band is the
    # unit of the pass, and refusing to run it at all is not a memory policy.
    assert workers_within_memory(8, per_band, per_band - 1) == 1
    assert workers_within_memory(8, per_band, 0) == 1
    # An unknown budget cannot be planned against.
    assert workers_within_memory(8, per_band, None) == 1


# ── the completion write pools' count (#321) ─────────────────────────────────


def test_a_parent_holds_its_anonymous_pages_not_the_files_it_maps(tmp_path: Path) -> None:
    """#599 round 3: at OGS-00011's band write the parent's 37.8 GB resident set held
    15.5 GB of the dbSNP table it maps, clean file pages the kernel reclaims and
    `MemAvailable` already counts as available. Counted again as held, they took two of
    the pool's workers. The parent holds its anonymous and shared-memory pages."""
    status = tmp_path / "status"
    status.write_text(
        "VmHWM:\t56239460 kB\nVmRSS:\t37783064 kB\nRssAnon:\t22258112 kB\n"
        "RssFile:\t15524952 kB\nRssShmem:\t     1000 kB\n"
    )
    assert resident_bytes(status) == (22258112 + 1000) * 1024


@pytest.mark.parametrize(
    ("body", "why"),
    [
        ("RssAnon:\t   lots\nRssShmem:\t 0 kB\n", "RssAnon is 'lots', not a whole number of kB"),
        ("VmRSS:\t 9999 kB\nRssShmem:\t 0 kB\n", "it has no RssAnon"),
        ("RssAnon:\t 9999 kB\n", "it has no RssShmem"),
        (None, "No such file"),
    ],
    ids=["malformed", "no-anon", "no-shmem", "missing"],
)
def test_an_unreadable_resident_set_is_refused_not_counted_as_nothing(
    tmp_path: Path, body: str | None, why: str
) -> None:
    """A parent counted as holding nothing sizes its pool for memory it is using.

    Linux publishes `RssAnon` and `RssShmem` (since 4.5), so a status file without them
    is not a host to plan against: the reading fails and names the file and what it
    found.
    """
    status = tmp_path / "status"
    if body is not None:
        status.write_text(body)
    with pytest.raises(RuntimeError, match="cannot read this process's resident set") as raised:
        resident_bytes(status)
    assert str(status) in str(raised.value)
    assert why in str(raised.value)


