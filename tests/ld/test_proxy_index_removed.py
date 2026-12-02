"""The Proxy Index is gone (opengwas/ogld#72).

The package source names no array of the component. The one place that still names it is the
removal `opengwasdb ld derive-partners --drop-index` makes, and a migration that writes Far Pairs
from a store too old to read (ADR 0093).
"""

from __future__ import annotations

import ast
from pathlib import Path

import opengwasdb.ld

#: The package whose source must not name the component.
PACKAGE = Path(opengwasdb.ld.__file__).resolve().parent


def sources() -> list[Path]:
    return sorted(PACKAGE.rglob("*.py"))


def index_paths(source: Path) -> list[tuple[int, str]]:
    """The string constants of `source` that are the component's directory or a path under it."""
    tree = ast.parse(source.read_text())
    return [
        (node.lineno, node.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and (node.value == "index" or node.value.startswith("index/"))
    ]


def test_the_only_source_that_names_the_component_s_directory_is_its_removal() -> None:
    # A spelling guard, not a proof: the transport test below is what shows no read happens.
    # `opengwasdb/ld/store/assembly.py` is where `--drop-index` removes the directory; the migration
    # helper (`derive_far_pairs`) takes the group as an argument and names no path.
    found = {
        str(path.relative_to(PACKAGE)): index_paths(path) for path in sources() if index_paths(path)
    }
    assert list(found) == ["store/assembly.py"], found
