"""Decompress an ordinary gzip stream from stdin to stdout, every member checked (#585).

The GWAS-VCF reader runs this file as a script, ``python -I -S <path>``, to stream an
ordinary (not BGZF) gzip source into ``bcftools reheader``, which cannot read one. It
imports the standard library alone, so it needs no other tool, and the interpreter's
flags keep the working directory, ``PYTHONPATH`` and site-packages off its module path.

zlib's own gzip wrapper reads each member: its header with any FEXTRA, FNAME, FCOMMENT
and FHCRC field, refusing a header checksum that does not match, reserved flags and any
method but deflate, then its deflate data and its trailer's CRC-32 and length. A member
may follow another until the input ends. Anything else stops the stream with exit 1 and
zlib's reason: a damaged or cut member, padding, trailing bytes, as htslib refuses them
when it reads such a file itself. Input is read, and output written, a bounded block at
a time, however far a block inflates. SIGPIPE is left at its default, as a C tool has
it, so a reader that stops ends this by that signal, never by the exit a corrupt source
gives.
"""

from __future__ import annotations

import os
import signal
import sys
import zlib
from collections.abc import Callable

#: The most compressed bytes read at once.
READ_SIZE = 1 << 16
#: The most inflated bytes held, and written, at once.
WRITE_SIZE = 1 << 18
#: zlib's window bits for one gzip member, header and trailer checked.
_GZIP_MEMBER = 16 + zlib.MAX_WBITS


class GzipError(ValueError):
    """The input is not a whole sequence of gzip members."""


def inflate(
    read: Callable[[], bytes], write: Callable[[bytes], None], write_size: int = WRITE_SIZE
) -> int:
    """Write every member's data as it inflates, and return how many members there were.

    ``read`` returns the next compressed block, empty at the end of the input; ``write``
    takes at most ``write_size`` bytes at a time. A member that fails a check raises
    `zlib.error`, and an input that ends inside a member, or holds none, `GzipError`;
    everything before the failing member has been written by then.
    """
    members = 0
    inflater: zlib._Decompress | None = None
    pending = b""
    while pending or (pending := read()):
        inflater, pending, ended = _inflate_some(inflater, pending, write, write_size)
        members += ended
    if inflater is not None:
        _end_member(inflater, write, write_size)
        members += 1
    if members == 0:
        raise GzipError("the input holds no gzip member")
    return members


def _inflate_some(
    inflater: zlib._Decompress | None, pending: bytes, write: Callable[[bytes], None],
    write_size: int,
) -> tuple[zlib._Decompress | None, bytes, bool]:
    """Inflate what ``pending`` holds of the current member, starting one if none is
    open: the member still open, the bytes not yet inflated, and whether it ended."""
    if inflater is None:
        inflater = zlib.decompressobj(_GZIP_MEMBER)
    _write(write, inflater.decompress(pending, write_size))
    if inflater.eof:
        return None, inflater.unused_data, True
    return inflater, inflater.unconsumed_tail, False


def _end_member(
    inflater: zlib._Decompress, write: Callable[[bytes], None], write_size: int
) -> None:
    """Write what ``inflater`` still holds once the input has ended; it must then have
    reached its member's end."""
    while not inflater.eof:
        data = inflater.decompress(b"", write_size)
        if not data:
            raise GzipError("the input ends inside a gzip member")
        _write(write, data)


def _write(write: Callable[[bytes], None], data: bytes) -> None:
    if data:
        write(data)


def _read_stdin() -> bytes:
    return os.read(0, READ_SIZE)


def _write_stdout(data: bytes) -> None:
    view = memoryview(data)
    while view:
        view = view[os.write(1, view):]


def main() -> int:
    signal.signal(signal.SIGPIPE, signal.SIG_DFL)
    try:
        inflate(_read_stdin, _write_stdout)
    except (zlib.error, GzipError, OSError) as failure:
        sys.stderr.write(f"gzip: {failure}\n")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
