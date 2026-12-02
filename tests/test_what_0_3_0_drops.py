"""What format 0.3.0 drops, and the rules that still hold its releases to it.

Before 0.3.0 a Top-Hit tier stored `abs_z` and `p_value` beside `z`, and `index.sqlite`
held tables besides `completion_quality`. Nothing but the validator read the pair, so
0.3.0 drops both, and keeps `index.sqlite` only for `completion_quality` (ADR 0102,
#471). A 0.3.0 Hybrid's Dense Component carries `manifest.json`, `data.zarr`,
`dense_to_shared.npy` and, Reference-Completed, `index.sqlite`: no Variant Table, `.tbi`,
ALID, position or rsID sidecar, `analyses.tsv` or `overview.html` (ADR 0102 §4, ADR 0105,
#472). Its rows are named by the shared axis through the map
(`panel_axis.PanelVariantAxis`). These tests hold:

- `hybrid.dense_to_shared` and `hybrid.coverage` each fail by itself, coverage never
  restating the range and order rule, and the rewrite refuses a map that does not name
  each Dense row's own variant;
- on a 0.2 release, `top_hits.abs_z` recomputes |z| and p from z through
  `opengwasdb.store_reader.stats` and fails a stored `p_value` that disagrees;
- a 0.3.0 tier carrying either array fails `top_hits.arrays`, and a rebuilt index keeps
  its release's format;
- a 0.3.0 `index.sqlite` holding a dropped table fails `sqlite.provenance_only`.

Every release here is one of the session's `digest_releases`, copied before it is changed.
"""

from __future__ import annotations

import math
import shutil
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest
from format_0_2_3 import as_0_2_3
from scipy.special import erfc

from opengwasdb import top_hits
from opengwasdb.store import arrays as store_arrays
from opengwasdb.store.open import DENSE_COMPONENT_COPIES, open_store
from opengwasdb.store.rewrite import RewriteError, rewrite_release
from opengwasdb.store_reader.hybrid import panel_rows
from opengwasdb.store_reader.layout import TOP_HIT_CHUNK_SIZE, ArrayRole
from opengwasdb.validation import validate_store


def _copy(store: Path, tmp_path: Path, name: str = "store") -> Path:
    return Path(shutil.copytree(store, tmp_path / name))


def _entries(directory: Path) -> set[str]:
    return {path.name for path in directory.iterdir()}


@pytest.fixture(scope="module")
def hybrids(digest_releases: dict[str, Path]) -> dict[str, Path]:
    """The two Hybrid digest releases, asserted meaningful: each maps several panel rows
    and holds off-panel rows, so a search of the map has both kinds to tell apart."""
    found = {name: digest_releases[name] for name in ("hybrid_observed", "hybrid_completed")}
    for path in found.values():
        mapped = np.load(path / "dense" / "dense_to_shared.npy")
        n_shared = open_store(path).variant_axis(aliases=False).n_variants
        assert 2 < len(mapped) < n_shared, "fixture: some rows on the panel and some off it"
    return found


# ── the panel view ──────────────────────────────────────────────────────────


def test_panel_rows_tells_each_shared_row_on_the_panel_from_one_off_it():
    mapped = np.array([2, 5, 6, 9], dtype=np.int32)
    asked = np.array([-1, 0, 2, 3, 5, 6, 8, 9, 10, 2**40], dtype=np.int64)
    on_panel, rows = panel_rows(mapped, asked)
    assert on_panel.tolist() == [False, False, True, False, True, True, False, True, False, False]
    assert rows.tolist() == [-1, -1, 0, -1, 1, 2, -1, 3, -1, -1]


def test_a_missing_variant_table_raises_rather_than_crashing(hybrids):
    """pysam's BGZF reader ends the process on a missing file, which is what reading a
    0.3.0 Dense Component's table as a 0.2 one's would do."""
    code = (
        "import sys\n"
        "from opengwasdb.variants.legacy_table import iter_variant_records\n"
        "try:\n"
        "    next(iter_variant_records(sys.argv[1]))\n"
        "except FileNotFoundError:\n"
        "    sys.exit(3)\n"
    )
    missing = hybrids["hybrid_observed"] / "dense" / "variants.tsv.gz"
    assert not missing.exists()
    out = subprocess.run([sys.executable, "-c", code, str(missing)], capture_output=True)
    assert out.returncode == 3, out.stderr[-2000:]


# ── the validation rules, each by its own corruption ────────────────────────


def _mapped_corruptly(store: Path, edit) -> None:
    path = store / "dense" / "dense_to_shared.npy"
    mapped = np.load(path).astype(np.int64)
    np.save(path, np.asarray(edit(mapped), dtype=np.int32))


def _twice(mapped: np.ndarray, _n_shared: int) -> np.ndarray:
    mapped[1] = mapped[0]
    return mapped


def test_coverage_judges_only_the_length(hybrids, tmp_path):
    """Asked directly of a map whose fault is `hybrid.dense_to_shared`'s, `coverage` finds
    nothing: it never restates the range and order rule, even where nothing skips it."""
    from opengwasdb.validation.rule import ValidationOptions
    from opengwasdb.validation.rules.hybrid import coverage
    from opengwasdb.validation.validate import release_targets

    store = _copy(hybrids["hybrid_observed"], tmp_path)
    n_shared = open_store(store).variant_axis(aliases=False).n_variants
    _mapped_corruptly(store, lambda mapped: _twice(mapped, n_shared))
    assert validate_store(store, rules=["hybrid.dense_to_shared"]).failed(), "fixture: a bad map"
    root = release_targets(open_store(store), ValidationOptions())[0]
    assert list(coverage(root)) == []


def test_a_0_2_map_naming_another_variant_fails_coverage(hybrids, tmp_path):
    """Before 0.3.0 the Dense side carries its own ALIDs, and coverage compares them, as
    it did before #472: the one corruption only a Dense copy can show."""
    store = as_0_2_3(_copy(hybrids["hybrid_observed"], tmp_path))
    mapped = np.load(store / "dense" / "dense_to_shared.npy").astype(np.int64)
    n_shared = len(np.load(store / "variant_offsets.npy", mmap_mode="r"))
    assert mapped[-1] + 1 < n_shared, "fixture: a shared row after the last panel row"
    _mapped_corruptly(store, lambda m: np.concatenate([m[:-1], [m[-1] + 1]]))
    result = validate_store(store, rules=["hybrid.coverage"])
    assert result.failed() == {"hybrid.coverage"}, result.errors


# ── the rewrite ─────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def legacy_hybrid(hybrids, tmp_path_factory) -> Path:
    """The Observed-Only Hybrid in its 0.2.3 form, with a Dense copy to drop."""
    root = tmp_path_factory.mktemp("legacy-hybrid")
    legacy = as_0_2_3(Path(shutil.copytree(hybrids["hybrid_observed"], root / "store")))
    assert DENSE_COMPONENT_COPIES <= _entries(legacy / "dense"), "fixture: the 0.2.3 copies"
    return legacy


@pytest.mark.parametrize(
    ("edit", "says"),
    [
        (lambda m: m[[1, 0, *range(2, len(m))]], "is not ascending"),
        (lambda m: np.concatenate([m[:-1], [m[-1] + 1]]), "which holds"),
    ],
)
def test_the_rewrite_refuses_a_map_that_misnames_a_dense_row(
    legacy_hybrid, tmp_path, edit, says
):
    source = _copy(legacy_hybrid, tmp_path, "source")
    mapped = np.load(source / "dense" / "dense_to_shared.npy").astype(np.int64)
    n_shared = len(np.load(source / "variant_offsets.npy", mmap_mode="r"))
    assert mapped[-1] + 1 < n_shared, "fixture: a shared row after the last panel row"
    _mapped_corruptly(source, edit)
    with pytest.raises(RewriteError, match=says):
        rewrite_release(source, tmp_path / "rewritten")
    assert not (tmp_path / "rewritten").exists()


# ── Top-Hit tiers and index.sqlite (#471) ───────────────────────────────────


def _copy_release(digest_releases: dict[str, Path], tmp_path: Path, name: str) -> Path:
    return Path(shutil.copytree(digest_releases[name], tmp_path / name))


def _tier_with_rows(data: Path) -> tuple[str, int]:
    """The loosest tier holding a row, and how many it holds: a fixture asserted meaningful."""
    root = store_arrays.open_group(data, "r")
    tiers = {key: int(root["top_hits"][key]["z"].shape[0]) for key in root["top_hits"]}
    held = {key: n for key, n in tiers.items() if n}
    assert held, f"{data} holds no Top-Hit row: a corrupted tier would corrupt nothing"
    key = max(held, key=lambda k: float(root["top_hits"][k].attrs["threshold"]))
    return key, held[key]


def _rewrite_tier_array(data: Path, key: str, name: str, values: np.ndarray) -> None:
    root = store_arrays.open_group_for_write(data, "a")
    root["top_hits"][key][name][:] = values


def _as_0_2_3(digest_releases: dict[str, Path], tmp_path: Path, name: str) -> Path:
    return as_0_2_3(_copy_release(digest_releases, tmp_path, name))


def test_the_abs_z_rule_fails_a_stored_p_value_that_disagrees(
    digest_releases: dict[str, Path], tmp_path: Path
):
    """The 0.2 tier holds what `_write_tier` stored before #471, |z| as float32 and
    erfc of it, and what the rule recomputes agrees with it until a `p_value` moves."""
    release = _as_0_2_3(digest_releases, tmp_path, "dense_observed")
    key, _ = _tier_with_rows(release / "data.zarr")
    root = store_arrays.open_group(release / "data.zarr", "r")
    tier = root["top_hits"][key]
    stored_abs_z, stored_p = tier["abs_z"][:], tier["p_value"][:]
    assert np.array_equal(stored_abs_z, np.abs(tier["z"][:]))
    np.testing.assert_allclose(
        stored_p, erfc(stored_abs_z.astype("float64") / math.sqrt(2.0)), rtol=1e-12
    )
    abs_z, recomputed_p = top_hits.recomputed_abs_z_and_p(tier["z"][:])
    np.testing.assert_allclose(abs_z, stored_abs_z, rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(recomputed_p, stored_p, rtol=1e-3, atol=0.0)
    assert validate_store(release).ok
    p_value = np.asarray(stored_p)
    p_value[0] *= 10
    _rewrite_tier_array(release / "data.zarr", key, "p_value", p_value)
    assert "top_hits.abs_z" in validate_store(release).failed()


def test_a_0_3_0_tier_that_still_stores_abs_z_fails_its_arrays_rule(
    digest_releases: dict[str, Path], tmp_path: Path
):
    release = _copy_release(digest_releases, tmp_path, "ragged_completed")
    key, _ = _tier_with_rows(release / "data.zarr")
    root = store_arrays.open_group_for_write(release / "data.zarr", "a")
    tier = root["top_hits"][key]
    abs_z = np.abs(np.asarray(tier["z"][:], dtype=np.float32))
    store_arrays.create_array(
        tier, "p_value", ArrayRole.TOP_HIT_INDEX,
        data=erfc(abs_z.astype("float64") / math.sqrt(2.0)), dtype="float64",
        compressor=store_arrays.compressor(), hint=TOP_HIT_CHUNK_SIZE,
    )
    result = validate_store(release)
    assert "top_hits.arrays" in result.failed()
    assert any("carries p_value, which format 0.3.0 does not store" in e for e in result.errors)


def test_a_rebuilt_index_keeps_its_release_s_format(
    digest_releases: dict[str, Path], tmp_path: Path
):
    """A rebuild writes 0.3.0 tiers into a 0.3.0 release, and a 0.2 release's keep the
    `abs_z` and `p_value` its format stores (#313, #471); both validate."""
    from typer.testing import CliRunner

    from opengwasdb.cli.main import app

    name, command = "ragged_observed", "build-ragged-top-hits"
    current = _copy_release(digest_releases, tmp_path / "current", name)
    legacy = _as_0_2_3(digest_releases, tmp_path / "legacy", name)
    for release, stored in ((current, set()), (legacy, set(top_hits.STORED_P_ARRAYS))):
        result = CliRunner().invoke(app, [command, str(release)])
        assert result.exit_code == 0, result.output
        root = store_arrays.open_group(release / "data.zarr", "r")
        tiers = list(root["top_hits"])
        assert len(tiers) == 3
        for key in tiers:
            assert top_hits.STORED_P_ARRAYS & set(root["top_hits"][key].keys()) == stored
        assert validate_store(release).ok, (release, validate_store(release).errors)


def test_a_0_3_0_index_holding_a_dropped_table_fails_provenance_only(
    digest_releases: dict[str, Path], tmp_path: Path
):
    release = _copy_release(digest_releases, tmp_path, "dense_completed")
    with closing(sqlite3.connect(release / "index.sqlite")) as connection:
        connection.execute("CREATE TABLE variant_aliases (alias TEXT, variant_index INTEGER)")
        connection.commit()
    result = validate_store(release)
    assert "sqlite.provenance_only" in result.failed()
    assert any("index.sqlite holds variant_aliases" in e for e in result.errors)
