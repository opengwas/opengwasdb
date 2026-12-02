"""The engine's layering: the import graph, and the baseline of upward imports.

Issue #359, decision 8 on opengwas/opengwasdb-stores#416. `components.yaml`
declares six layers and says a component may import from its own layer or below.
The code does not obey that everywhere, and enforcing it outright would block
current work, so the imports that go against it are measured and listed in
`docs/architecture/layering-baseline.yaml`. CI fails on an upward import the
baseline does not list -- a new one -- and on a listed import that has gone, so
the list only ever shrinks.

The fixtures are module sources written by hand and a model written by hand, and
every expectation is a literal. An expectation computed the way the checker
computes it would pass by construction and could never disagree with it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from architecture_model import (
    BaselineError,
    check_independence,
    check_layering,
    engine_sources,
    import_graph,
    independent_pairs,
    load_baseline,
    load_model,
)

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "docs" / "architecture" / "components.yaml"
BASELINE_PATH = ROOT / "docs" / "architecture" / "layering-baseline.yaml"


def _component(component_id: str, name: str, layer: int, paths: list[str]) -> dict[str, Any]:
    """One fixture component, complete except for the fields the model requires."""
    return {
        "id": component_id,
        "name": name,
        "container": "engine",
        "layer": layer,
        "stages": ["cross"],
        "summary": f"The {name} component.",
        "paths": paths,
    }


MODEL: dict[str, Any] = {
    "repo": "opengwas/opengwasdb",
    "layers": [
        {"layer": 3, "name": "Layouts"},
        {"layer": 1, "name": "Storage and input"},
        {"layer": 0, "name": "Foundations"},
    ],
    "components": [
        _component("model", "Store contract model", 0, ["opengwasdb/model/"]),
        _component("readers", "Source Readers", 1, ["opengwasdb/readers/"]),
        _component("encoding", "Store Encoding", 1, ["opengwasdb/encoding/"]),
        _component("dense", "Dense Layout", 3, ["opengwasdb/layouts/dense/"]),
    ],
}


def test_a_function_local_or_type_only_import_counts() -> None:
    """Decision 8: they still couple the code, and #416's numbers count them."""
    sources = {
        "opengwasdb/model/manifest.py": (
            "from typing import TYPE_CHECKING\n"
            "if TYPE_CHECKING:\n"
            "    from opengwasdb.readers.interface import Kind\n"
            "\n"
            "def load():\n"
            "    from opengwasdb.readers.interface import Reader\n"
            "    return Reader\n"
        ),
        "opengwasdb/readers/interface.py": "Kind = object\nReader = object\n",
    }

    assert [(edge.name, edge.destination) for edge in import_graph(MODEL, sources)] == [
        ("opengwasdb.readers.interface.Kind", "readers"),
        ("opengwasdb.readers.interface.Reader", "readers"),
    ]


def test_an_upward_import_the_baseline_does_not_list_is_reported() -> None:
    graph = import_graph(
        MODEL,
        {
            "opengwasdb/model/manifest.py": (
                "from opengwasdb.layouts.dense.build_vcf import _read_manifest\n"
            ),
            "opengwasdb/layouts/dense/build_vcf.py": "def _read_manifest() -> None: ...\n",
        },
    )

    assert check_layering(MODEL, graph, baseline=()) == [
        "opengwasdb/model/manifest.py: imports opengwasdb.layouts.dense.build_vcf._read_manifest"
        " from component 'model' (layer 0) into 'dense' (layer 3), which is higher; move the"
        " import or the claim, because docs/architecture/layering-baseline.yaml only shrinks"
    ]


def test_a_baseline_entry_whose_import_is_gone_is_reported() -> None:
    baseline = (("opengwasdb/model/manifest.py", "opengwasdb.readers.interface.Kind"),)

    assert check_layering(MODEL, (), baseline) == [
        "opengwasdb/model/manifest.py: imports opengwasdb.readers.interface.Kind, listed in"
        " docs/architecture/layering-baseline.yaml, is no longer an upward import; delete the entry"
    ]


def _write_baseline(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "layering-baseline.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_an_entry_that_is_not_a_file_and_name_pair_fails(tmp_path: Path) -> None:
    text = "allowed:\n  - file: opengwasdb/model/manifest.py\n"

    with pytest.raises(BaselineError) as error:
        load_baseline(_write_baseline(tmp_path, text))

    assert "entry #0 must be a mapping with only 'file' and 'name'" in str(error.value)


# --------------------------------------------------------------------------
# This repository: the measurement, and the baseline it is held to
# --------------------------------------------------------------------------


def test_this_repository_has_no_upward_import_the_baseline_does_not_list() -> None:
    sources = engine_sources(ROOT)
    assert len(sources) > 100  # the listing is the engine's source, not a corner of it
    model = load_model(MODEL_PATH)

    graph = import_graph(model, sources)
    assert len(graph) > 500  # a graph this size is the code's imports, not a few of them

    assert check_layering(model, graph, load_baseline(BASELINE_PATH)) == []


def test_an_import_between_independent_siblings_fails_in_either_direction() -> None:
    model = {
        **MODEL,
        "components": [
            _component("one", "One", 3, ["opengwasdb/one/"]),
            _component("two", "Two", 3, ["opengwasdb/two/"]),
        ],
        "independent": [["one", "two"]],
    }
    for importer, imported in (("one", "two"), ("two", "one")):
        graph = import_graph(
            model,
            {
                f"opengwasdb/{importer}/a.py": f"from opengwasdb.{imported}.b import x\n",
                f"opengwasdb/{imported}/b.py": "x = 1\n",
            },
        )
        assert check_layering(model, graph, baseline=()) == []  # the same layer: allowed
        assert len(check_independence(model, graph)) == 1


def test_this_repository_keeps_its_independent_siblings_apart() -> None:
    model = load_model(MODEL_PATH)
    assert ("ld-build", "ld-query") in independent_pairs(model)
    assert check_independence(model, import_graph(model, engine_sources(ROOT))) == []
