"""A filesystem entry's stamp: what a reader that must notice a rewrite holds a file to.

One owner for the LD panel inventory (`model.ld_panel_files`, which stamps a panel's files)
and the Store Release content digest (`store.fingerprint`, which stamps every file and
directory of a release). It sits in `model` so both can import it.
"""

from __future__ import annotations

import os
from typing import NamedTuple


class FileStamp(NamedTuple):
    """Device and inode name the entry; size and the two times change when it is
    rewritten, and `ctime_ns` changes even when a writer puts `mtime_ns` back."""

    device: int
    inode: int
    size: int
    mtime_ns: int
    ctime_ns: int


def file_stamp(status: os.stat_result) -> FileStamp:
    return FileStamp(
        status.st_dev, status.st_ino, status.st_size, status.st_mtime_ns, status.st_ctime_ns
    )


__all__ = ["FileStamp", "file_stamp"]
