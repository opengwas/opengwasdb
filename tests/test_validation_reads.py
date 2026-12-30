"""`validate` reads each plane of a Dense grid once (issue #55, ADR 0074).

The rules that judge a grid's values -- the Top-Hit Index's included -- fold over
one streamed read of it: each band's `z`, `se`, `eaf` and imputed codes are read
once and decoded from those codes, SE against the band's own frequency read, and
the per-variant `eaf_baseline`, `eaf_reference` and `on_panel` are read once for
the plan rules and every band. Before, a full `validate` read `se`, `eaf` and the
per-variant arrays three times and the imputed mask six.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from residual_stores import dense_completed
from store_reads import element_reads, times_read

from opengwasdb.store.open import open_store
from opengwasdb.validation import validate_store

#: The rules that fold over the Dense band scan, and what they run after.
VALUE_RULES = {
    "associations.decodable",
    "associations.se_infinite",
    "associations.se_negative",
    "associations.markers_paired",
    "associations.markers_canonical",
    "completion.mask_binary",
    "completion.imputed_present",
    "completion.off_panel",
    "completion.declaration",
    "completion.imputed_total",
    "completion.missing_total",
    "associations.eaf_range",
    "side_tables.z_overflow",
    "side_tables.eaf_exceptions",
    "side_tables.se_exceptions",
}


def test_the_value_rules_read_each_plane_once(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    _each_plane_read_once(tmp_path, monkeypatch, VALUE_RULES)


def test_validate_reads_each_plane_once(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    _each_plane_read_once(tmp_path, monkeypatch, None)


def _each_plane_read_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rules: set[str] | None
) -> None:
    store, _observed, _panel = dense_completed(tmp_path)
    opened = open_store(store)
    root = opened.arrays(mode="r")
    planes = ("z", "se", "eaf", "imputed", "eaf_baseline", "eaf_reference", "on_panel")
    assert opened.manifest.encoding.se.is_residual, "residual se is what shares the eaf read"
    assert all(name in root for name in planes), "the fixture must carry every plane"

    with element_reads(monkeypatch) as counts:
        result = validate_store(store, rules=rules)

    assert result.ok, result.errors
    # The fixture has no `records/complete.json` beside it, which `completion.recorded_total`
    # records as a skip (#545): it reads no plane, so the one read each is unaffected. Nor has
    # it an SNV in a turned stretch, which `associations.palindrome_strand` says once it has read.
    judged = set(result.skipped) - {"completion.recorded_total", "associations.palindrome_strand"}
    assert not any(name.startswith(("associations", "completion")) for name in judged)
    assert {name: times_read(counts, root[name]) for name in planes} == dict.fromkeys(planes, 1.0)


#: The rules that hold an Increment's `se_exact`, the cell rules folds on the same scan.
SE_EXACT_RULES = {
    "se_exact.increment_only", "se_exact.shape", "se_exact.dtype", "se_exact.se_plane",
    "se_exact.rounds_to_se", "se_exact.missingness", "se_exact.finite",
}


@pytest.fixture(scope="module")
def exact_increment(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """An Increment of an `int8_residual` release, as `build-hybrid --increment-of` writes
    it: its `se` plane `float16`, and `se_exact` beside it in both components (#522)."""
    from splice_increments import build_increment
    from splice_releases import build_published, varied_se

    root = tmp_path_factory.mktemp("exact")
    seed = build_published(root / "seed", se=varied_se, residual=True)
    return build_increment(root / "increment", seed, se=varied_se)


def _exact_reads(
    release: Path, monkeypatch: pytest.MonkeyPatch, rules: set[str] | None
) -> dict[tuple[str, str], float]:
    """How many times over a full `validate` under `rules` read each component's `se` and
    `se_exact`, the release passing."""
    components = {"dense": open_store(release / "dense").arrays(mode="r"),
                  "overflow": open_store(release).arrays(mode="r")["ragged"]}
    assert all("se_exact" in group and "se" in group for group in components.values())
    with element_reads(monkeypatch) as counts:
        result = validate_store(release, rules=rules)
    assert result.ok, result.errors
    assert not SE_EXACT_RULES.intersection(result.skipped), result.skipped
    return {(key, name): times_read(counts, group[name])
            for key, group in components.items() for name in ("se", "se_exact")}


def test_the_se_exact_rules_ride_the_value_scan(
    exact_increment: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The `se_exact` rules fold over the association scan (#522 fix round 8, 5): beside
    the value rules, each component's `se_exact` is read once and `se` no more often."""
    alone = _exact_reads(exact_increment, monkeypatch, VALUE_RULES)
    beside = _exact_reads(exact_increment, monkeypatch, VALUE_RULES | SE_EXACT_RULES)
    assert {key: beside[key] for key in beside if key[1] == "se_exact"} == {
        ("dense", "se_exact"): 1.0, ("overflow", "se_exact"): 1.0}
    assert {k: v for k, v in beside.items() if k[1] == "se"} == {
        k: v for k, v in alone.items() if k[1] == "se"}


def test_validate_reads_se_exact_once(
    exact_increment: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reads = _exact_reads(exact_increment, monkeypatch, None)
    assert {key: reads[key] for key in reads if key[1] == "se_exact"} == {
        ("dense", "se_exact"): 1.0, ("overflow", "se_exact"): 1.0}
