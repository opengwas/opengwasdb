"""`docs/architecture/components.yaml`: the engine's claims and the checks over them.

Issue #358. The map's ownership half is only worth something if it cannot drift
from the code, so this repository's CI fails here on an engine source file no
component claims, on a claim that matches no tracked file, and on a layer the
model does not declare. The model itself is hand-written; what is checked is
only its agreement with `git ls-files`.

The fixtures are small models written by hand, and every expectation is a
literal. An expectation computed the way the checker computes it would pass by
construction and could never disagree with it.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml
from architecture_model import (
    ModelError,
    check_model,
    claims,
    component_for_path,
    load_model,
    parse_tracked_paths,
)

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "docs" / "architecture" / "components.yaml"

LAYERS = [{"layer": 1, "name": "Storage and input"}, {"layer": 0, "name": "Foundations"}]


def _component(**fields: Any) -> dict[str, Any]:
    """One fixture component, complete except for what the caller overrides."""
    component: dict[str, Any] = {
        "id": "store",
        "name": "Store Release envelope",
        "container": "engine",
        "layer": 1,
        "stages": ["build"],
        "summary": "Paths, manifest, format versions.",
        "paths": ["opengwasdb/store/"],
    }
    component.update(fields)
    return component


def _model(
    *components: dict[str, Any], layers: list[dict[str, Any]] | None = None
) -> dict[str, Any]:
    return {
        "repo": "opengwas/opengwasdb",
        "layers": LAYERS if layers is None else layers,
        "components": list(components),
    }


MODEL_COMPONENT = _component(
    id="model",
    name="Store contract model",
    layer=0,
    stages=["cross"],
    summary="analyses.tsv and the statistic helpers.",
    paths=["opengwasdb/model/", "opengwasdb/stats.py"],
)

TRACKED = [
    "opengwasdb/model/manifest.py",
    "opengwasdb/stats.py",
    "opengwasdb/store/arrays.py",
    "opengwasdb/store/open.py",
]


def test_an_unclaimed_source_file_is_reported_by_path() -> None:
    model = _model(_component(), MODEL_COMPONENT)

    problems = check_model(model, [*TRACKED, "opengwasdb/build/zz.py"])

    assert problems == [
        "opengwasdb/build/zz.py: no component claims this file; add a path for it to a component"
        " in docs/architecture/components.yaml"
    ]


def test_a_claim_that_matches_no_tracked_file_is_reported() -> None:
    """A claim on code that has been deleted or moved is stale, and says so."""
    maintenance = _component(
        id="maintenance",
        name="Repair and re-encode",
        layer=1,
        stages=["cross"],
        summary="Representation-only repairs.",
        paths=["opengwasdb/repair.py"],
    )

    problems = check_model(
        _model(_component(), MODEL_COMPONENT, maintenance), ["opengwasdb/store/arrays.py"]
    )

    assert problems == [
        "opengwasdb/model/: claimed by component 'model', but no tracked file matches;"
        " fix or remove the claim in docs/architecture/components.yaml",
        "opengwasdb/repair.py: claimed by component 'maintenance', but no tracked file matches;"
        " fix or remove the claim in docs/architecture/components.yaml",
        "opengwasdb/stats.py: claimed by component 'model', but no tracked file matches;"
        " fix or remove the claim in docs/architecture/components.yaml",
    ]


def test_a_component_whose_layer_is_not_declared_is_reported() -> None:
    problems = check_model(_model(_component(layer=7), MODEL_COMPONENT), TRACKED)

    assert problems == [
        "component 'store' declares layer 7, which the model's layers do not declare;"
        " fix one of them in docs/architecture/components.yaml"
    ]


def test_a_prefix_two_components_claim_is_reported() -> None:
    """Sharing a prefix would make ownership a guess, so it is an error."""
    resolution = _component(
        id="resolution", name="Analysis Resolution", stages=["resolve"], paths=["opengwasdb/store/"]
    )

    problems = check_model(
        _model(_component(), resolution), ["opengwasdb/store/arrays.py", "opengwasdb/store/open.py"]
    )

    assert problems == [
        "opengwasdb/store/: claimed by 'resolution' and 'store'; give each component its own"
        " paths in docs/architecture/components.yaml"
    ]


YAML = """\
repo: opengwas/opengwasdb
layers:
  - {layer: 1, name: Storage and input}
  - {layer: 0, name: Foundations}
components:
  - id: store
    name: Store Release envelope
    container: engine
    layer: 1
    stages: [build]
    summary: Paths, manifest, format versions.
    paths: [opengwasdb/store/]
  - id: model
    name: Store contract model
    container: engine
    layer: 0
    stages: [cross]
    summary: analyses.tsv and the statistic helpers.
    paths: [opengwasdb/model/, opengwasdb/stats.py]
"""


def _write_model(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "components.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_a_complete_model_loads(tmp_path: Path) -> None:
    model = load_model(_write_model(tmp_path, YAML))

    assert model["repo"] == "opengwas/opengwasdb"
    assert [(c["id"], c["layer"], c["paths"]) for c in model["components"]] == [
        ("store", 1, ["opengwasdb/store/"]),
        ("model", 0, ["opengwasdb/model/", "opengwasdb/stats.py"]),
    ]


@pytest.mark.parametrize("key", ["id"])
def test_a_component_missing_a_required_key_fails_naming_it(tmp_path: Path, key: str) -> None:
    incomplete = _component()
    assert key in incomplete  # the key was there to remove
    del incomplete[key]
    path = _write_model(tmp_path, yaml.safe_dump(_model(incomplete, MODEL_COMPONENT)))

    with pytest.raises(ModelError) as error:
        load_model(path)

    assert f"has no '{key}'" in str(error.value)
    # The component is named by id, or by name when the id is what went missing.
    assert ("'store'" in str(error.value)) or ("Store Release envelope" in str(error.value))


def test_two_components_sharing_an_id_fail_naming_it(tmp_path: Path) -> None:
    text = YAML.replace("- id: model", "- id: store")

    with pytest.raises(ModelError) as error:
        load_model(_write_model(tmp_path, text))

    assert str(error.value) == (
        "component 'store' is declared twice; ids must be unique"
        " in docs/architecture/components.yaml"
    )


def _tracked_paths() -> list[str]:
    """The files git tracks under `opengwasdb/`, as the site collector reads them."""
    listed = subprocess.run(
        ["git", "ls-files", "-z", "--", "opengwasdb/"],
        cwd=ROOT,
        check=True,
        capture_output=True,
    )
    return parse_tracked_paths(listed.stdout)


def test_this_repositorys_model_claims_every_engine_source_file() -> None:
    tracked = _tracked_paths()
    assert "opengwasdb/store/convert.py" in tracked  # the listing is not empty
    assert "opengwasdb/build" not in tracked  # paths are files, not directories

    assert check_model(load_model(MODEL_PATH), tracked) == []


#: Paths a decision placed, and the component that owns each: one moved by decision 8,
#: the longer prefix winning (routing sits inside Variant Identity's directory), and the
#: Store Reader's import path (#464, now ogquery's re-exports, #475) beside a path the
#: component that lost it keeps.
OWNERS = {
    "opengwasdb/store/convert.py": "maintenance",
    "opengwasdb/variants/routing/route.py": "routing",
    "opengwasdb/store_reader/facade.py": "store_reader",
    "opengwasdb/query/__init__.py": "query",
}


def test_each_placed_path_sits_on_the_component_that_owns_it() -> None:
    model = load_model(MODEL_PATH)
    owned = claims(model)
    assert {path: component_for_path(owned, path) for path in OWNERS} == OWNERS
    assert next(
        component["layer"] for component in model["components"]
        if component["id"] == "store_reader"
    ) == 0
