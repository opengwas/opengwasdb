"""What opengwasdb holds of the Store Reader contract bundles beyond reading them (#474, #576).

The bundle (`tests/store_reader_contract/`) is read by its own contract test, which
builds nothing. Two of its claims need opengwasdb itself: its generator re-stamps what a
build records of when and where it ran and refuses a release that keeps any of it, and
`ogdb validate` fails exactly the releases the README names (`LEGACY_STATES`), each on
the rule it names. That a fresh run of the generator writes the committed bundle byte for
byte is `pixi run -e dev contract-check` (`scripts/check_store_reader_contract.py`).
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import sys
from pathlib import Path
from types import ModuleType

import pytest

from opengwasdb.store.convert import validate_store

BUNDLE = Path(__file__).resolve().parent / "store_reader_contract"


def load_generator() -> ModuleType:
    """`generate.py`, imported by its path: its directory is not a package. Importing it
    puts the bundle's directory on the path, so `contract_reader` imports after it."""
    spec = importlib.util.spec_from_file_location(
        "store_reader_contract_generate", BUNDLE / "generate.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def generator() -> ModuleType:
    return load_generator()


def _built(root: Path, manifest: dict) -> Path:
    """A stand-in release: a manifest and an `overview.html`, as a build stamps them."""
    release = root / "release"
    release.mkdir()
    (release / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (release / "overview.html").write_text(
        f"<td>{manifest.get('created_at', '')}</td>", encoding="utf-8"
    )
    return release


def test_normalise_re_stamps_the_fields_it_knows(tmp_path: Path, generator: ModuleType):
    build_root = tmp_path / "build"
    release = _built(tmp_path, {
        "created_at": "2026-11-24T17:33:04.950692+00:00",
        "provenance": {"source_manifest": f"{build_root}/ragged/manifest.tsv"},
        "subset": {"builder_version": "0.42.0", "created_at": "2026-11-24T17:33:05+00:00"},
    })
    generator.normalise(release, build_root)
    text = (release / "manifest.json").read_text(encoding="utf-8")
    assert "17:33" not in text and "0.42.0" not in text and str(build_root) not in text
    assert text.count(generator.STAMP) == 2 and generator.BUILDER_VERSION in text
    assert generator.STAMP in (release / "overview.html").read_text(encoding="utf-8")


def test_normalise_refuses_a_time_or_path_in_a_field_it_does_not_know(
    tmp_path: Path, generator: ModuleType
):
    """A builder that adds a stamp field fails generation by name, never a byte diff."""
    value = "/tmp/pytest-of-someone/build/sources.tsv"
    release = _built(tmp_path, {"created_at": "2026-11-24T17:33:04+00:00", "host_scratch": value})
    with pytest.raises(AssertionError, match=re.escape(value)):
        generator.normalise(release, tmp_path / "build")


def test_a_pinned_version_is_what_every_build_reads_and_is_then_restored(
    generator: ModuleType,
):
    """`pinned_version` is what the 0.4.0 build records of its software: the module's
    `__version__`, read when the completion panel is written, and `installed_version`,
    which the Clumps writer imported before the pin. Afterwards both are as before."""
    import opengwasdb.version as installed
    from opengwasdb.clumps import installed_version as clumps_version

    before = (installed.__version__, installed.installed_version())
    with generator.pinned_version("pinned-for-test"):
        from opengwasdb.version import __version__ as read_by_the_panel

        assert read_by_the_panel == "pinned-for-test"
        assert clumps_version() == "pinned-for-test"
        assert installed.version("numpy") != "pinned-for-test"
    assert (installed.__version__, installed.installed_version()) == before


def _readme_refusals(bundle: Path) -> dict[str, set[tuple[str, str]]]:
    """A bundle `README.md`'s table of what `ogdb validate` fails: release -> (rule, target)."""
    readme = (bundle / "README.md").read_text(encoding="utf-8")
    section = readme.split("<!-- validate-fails -->")[1].split("<!-- /validate-fails -->")[0]
    rows = re.findall(r"^\| `([a-z_]+)` \| `([a-z_.]+)` \| `([a-z_./]+)` \|", section, flags=re.M)
    found: dict[str, set[tuple[str, str]]] = {}
    for name, rule, target in rows:
        found.setdefault(name, set()).add((rule, target))
    return found


#: Each bundle by its format, and how many releases its README names as failing: the 0.3.0
#: bundle's four `LEGACY_STATES`, and none at 0.4.0, which no build wrote a legacy state at.
FAILING = {"0.3.0": 4, "0.4.0": 0}


@pytest.mark.filterwarnings("ignore::ogquery.format.MixedCpraNormalForms")
@pytest.mark.parametrize("fmt", list(FAILING))
def test_ogdb_validate_fails_exactly_the_releases_the_readme_names(
    fmt: str, generator: ModuleType
):
    """Every release, asked the rules the README names: each it names fails on exactly
    those, and no other fails any. A bundle that names none is asked every rule. (The rules
    that read a 0.4.0 release's Byte Genome and dbSNP table are run by the generator,
    `require_cpra_release`: neither is committed.)"""
    from contract_reader import BUNDLES, release_names

    bundle, edition = BUNDLES[fmt], generator.EDITIONS[fmt]
    named = _readme_refusals(bundle)
    assert set(named) == set(edition.legacy_states), sorted(named)
    assert len(named) == FAILING[fmt]
    # With the Top-Hit Counts, which a tier without `analysis_offsets` is counted for.
    rules = {rule for found in named.values() for rule, _target in found}
    asked = rules | {"analyses.top_hit_counts"} if rules else None
    names = release_names(bundle)
    assert sorted(edition.plantings) == names
    for name in names:
        result = validate_store(bundle / "releases" / name, rules=asked)
        failed = {(f.rule, f.target) for f in result.findings if f.severity == "error"}
        assert failed == named.get(name, set()), (name, result.errors)


# ── the 0.4.0 bundle (#576) ────────────────────────────────────────────────────────


def test_the_0_4_0_bundle_s_version_is_its_generator_s(generator: ModuleType):
    from contract_reader import BUNDLES

    version = (BUNDLES["0.4.0"] / "VERSION").read_text(encoding="utf-8")
    assert version == f"bundle {generator.CPRA.bundle_version}\nformat_version 0.4.0\n"


def test_the_contract_test_names_what_the_world_wrote():
    """The contract test cannot import opengwasdb's test helpers (it moves to ogquery
    whole), so it names the world's states as literals: they are the world's."""
    import cpra_contract_world as world

    contract = _contract_test_module()
    assert contract.CPRA_ALIASES == world.aliases()
    assert contract.CPRA_DISPUTE == (
        world.DISPUTED.cpra, *(f"rs{r}" for r in world.DISPUTED_RSIDS)
    )
    assert contract.CPRA_MULTI_ALLELIC == f"rs{world.MULTI_ALLELIC_RSID}"
    [deletion] = [s.cpra for s in world.SITES if len(s.ref) > len(s.alt)]
    assert contract.CPRA_DELETION == deletion
    assert contract.CPRA_OVERFLOW_ONLY == world.OVERFLOW_ONLY
    held = {s.cpra for s in world.SITES}
    assert contract.CPRA_ABSENT_INDEL not in held
    assert contract.CPRA_INPUT_MTIME_NS == world.INPUT_MTIME_NS
    assert contract.CPRA_LD_CHROMOSOMES == tuple(c for c in world.CONTIGS if c != "MT")
    assert contract.CPRA_UNASSIGNED == world.UNASSIGNED


def test_opengwasdb_ld_validate_passes_both_0_4_0_ld_resources(tmp_path: Path):
    """`opengwasdb ld validate` passes the bundle's LD Store and its Genotype Store, the
    latter placed beside its genotype inputs at their recorded mtime, as a reader places it."""
    import cpra_contract_world as world
    from contract_reader import BUNDLES
    from typer.testing import CliRunner

    from opengwasdb.cli.main import app

    placed = Path(shutil.copytree(BUNDLES["0.4.0"] / "ld", tmp_path / "ld"))
    for path in (placed / "genotypes").iterdir():
        os.utime(path, ns=(world.INPUT_MTIME_NS, world.INPUT_MTIME_NS))
    for store in ("ld_store", "genotype_store"):
        result = CliRunner().invoke(app, ["ld", "validate", str(placed / store)])
        assert result.exit_code == 0, (store, result.output)
        assert "FAIL" not in result.output and "ok" in result.output, (store, result.output)


def _contract_test_module() -> ModuleType:
    """`test_store_reader_contract.py`, imported by its path (`load_generator` puts its
    directory on the path, so its `contract_reader` import resolves)."""
    load_generator()
    spec = importlib.util.spec_from_file_location(
        "store_reader_contract_test", BUNDLE / "test_store_reader_contract.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
