"""The two checks every JSON record of a file's or a count's identity makes of its values: a
non-negative whole number, and a SHA-256 as lower-case hex.

A store manifest's CPRA entries (`validation.rules.cpra_manifest`), a Hybrid Increment's pins
(`layouts.hybrid.increment`), a CPRA-native panel's manifest (`ld.format.cpra_panel`) and the
completion record's rule each hold values to these, so they live here, below every layer that
records one (#535's review).
"""

from __future__ import annotations

import re
from typing import Final

_SHA256: Final = re.compile(r"[0-9a-f]{64}")


def is_count(value: object) -> bool:
    """A non-negative JSON integer. In Python, `bool` is also an `int`, and is not one."""
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def is_sha256(value: object) -> bool:
    """A SHA-256 digest as 64 lower-case hex digits."""
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None
