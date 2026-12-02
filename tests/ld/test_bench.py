"""ogld#9's serving measurements (`scripts/ld/bench/serving.py`) fail loudly rather than record a
plausible wrong number.

ADR 0094 rests on how late an event loop's ticks wake while ogld reads beside it: a run that
recorded no tick has measured nothing, and its lag is refused rather than read as none. The
figures themselves are re-run, not unit-tested (#534).
"""

from __future__ import annotations

import importlib
import sys

import pytest
from ld_script_modules import SCRIPTS

for _path in (SCRIPTS / "bench", SCRIPTS):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))
serving = importlib.import_module("serving")


def test_no_tick_is_refused_not_read_as_no_lag() -> None:
    with pytest.raises(ValueError, match="no tick"):
        serving.summary([])
