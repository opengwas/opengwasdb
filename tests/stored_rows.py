"""Reading back what an association sequence stores, in a test.

A test that checks what a writer stored reads it through the Association
Reader's `inspect`: every row of an Analysis, decoded, invalid ones included and
none refused. It reads whatever imputed mask the sequence carries and owes none.
"""

from __future__ import annotations

from pathlib import Path

from opengwasdb.store_reader.associations import Cells, CsrReader, Inspection
from opengwasdb.store_reader.encoding.plan import StoreEncoding
from opengwasdb.store_reader.guard import ReleaseIdentity


def stored_rows(
    store: str | Path,
    analysis: int,
    encoding: StoreEncoding | None = None,
    identity: ReleaseIdentity | None = None,
) -> Inspection:
    """Every stored row of one Analysis, variants ascending. `identity` names a bare
    sequence's release, which has no manifest to (ogquery#13)."""
    reader = CsrReader.open(store, encoding, requires_mask=False, identity=identity)
    return reader.inspect(Cells.analysis(analysis), expect_spaces=reader.spaces)
