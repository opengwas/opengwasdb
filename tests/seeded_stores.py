"""A `conftest` Store fixture built once a module, each test given its own copy.

`ragged_store_path` and `hybrid_store_path` build a release per test. A module whose
tests each change one copy calls `seeded("ragged_store_path")` and binds the two
fixtures it returns at module level: the release is built once, under
`<name>_seed`, and the fixture of the original name is a private copy of it, so a
test still cannot change another's.
"""

from __future__ import annotations

from pathlib import Path
from shutil import copytree

import conftest
import pytest


def seeded(name: str) -> tuple[object, object]:
    """The module-scoped build of `conftest`'s fixture `name`, and a per-test copy of it
    under `name`."""
    build = getattr(conftest, name).__wrapped__

    @pytest.fixture(scope="module", name=f"{name}_seed")
    def seed(tmp_path_factory: pytest.TempPathFactory) -> Path:
        return Path(build(tmp_path_factory.mktemp(name)))

    @pytest.fixture(name=name)
    def copy(request: pytest.FixtureRequest, tmp_path: Path) -> Path:
        built: Path = request.getfixturevalue(f"{name}_seed")
        return Path(copytree(built, tmp_path / built.name))

    return seed, copy
