"""An Increment for a completed Dense release: built on its axis, completed on its panel, and
refused wherever it would not be pinned to it (ADR 0125 §2, §5)."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from opengwasdb.encoding.r2_pred import R2_NONE
from opengwasdb.layouts.increment import PinError
from opengwasdb.store.fingerprint import release_fingerprint
from opengwasdb.store.open import open_store
from tests.cpra_stores import axis_cpras, dropped, zarr_values
from tests.dbsnp_writer_fixtures import dbsnp_writer_table, primary_genome
from tests.dense_increments import (
    ADDED_BY_PANEL,
    INCREMENT_IDS,
    OFF_AXIS,
    SOURCE_IDS,
    World,
    _own_chain,
    built_world,
    cells,
    cli,
    copied,
    increment_rows,
    manifest_of,
    provenance,
    refused,
    set_provenance,
    source_rows,
)

pytestmark = pytest.mark.filterwarnings("ignore::ogquery.format.MixedCpraNormalForms")


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> World:
    return built_world(tmp_path_factory.mktemp("dense-increment"))


@pytest.fixture
def world(built: World, tmp_path: Path) -> World:
    return copied(built, tmp_path / "world")


def test_the_fixture_source_is_what_the_increment_must_meet(built: World) -> None:
    """SOURCE codes EAF and SE as residuals, and has rows its completion added, which hold no
    EAF Baseline: without them the tests below would hold nothing."""
    encoding = manifest_of(built.source)["encoding"]
    assert encoding["eaf"]["kind"] == encoding["se"]["kind"] == "int8_residual"
    baseline = open_store(built.source).arrays(mode="r")["eaf_baseline"][:]
    unnamed = [c for c, b in zip(axis_cpras(built.source), baseline, strict=True) if np.isnan(b)]
    assert tuple(unnamed) == ADDED_BY_PANEL


def test_an_increment_is_built_on_its_release_s_axis_from_either_assembly(built: World) -> None:
    axis = axis_cpras(built.source)
    assert axis_cpras(built.observed) == axis
    for analysis in INCREMENT_IDS:
        held = cells(built.observed, analysis)
        given = {f"{c}:{p}:{r}:{a}": (es / se, se, af)
                 for c, p, r, a, es, se, af in increment_rows(analysis)}
        kept = {cpra: value for cpra, value in given.items() if cpra in set(axis)}
        assert len(given) - len(kept) == OFF_AXIS[analysis]
        assert held.keys() == kept.keys()
        for cpra, value in kept.items():
            assert held[cpra] == pytest.approx(value, rel=2e-3), cpra
    # A row SOURCE's completion added, and none of its Analyses observed, is kept.
    assert ADDED_BY_PANEL[0] in cells(built.observed, "added-38")


def test_an_axis_in_another_order_or_short_a_row_is_not_the_release_s(world: World) -> None:
    """The splice adds columns by row number, so an axis merely holding the same variants
    would put each statistic against another variant."""
    from opengwasdb.layouts.dense.increment import DenseIncrementTarget, require_source_axis

    axis = DenseIncrementTarget.open(world.source).axis().alids
    assert axis == axis_cpras(world.source)
    require_source_axis(axis, axis_cpras(world.source))
    for other in ([axis[1], axis[0], *axis[2:]], axis[:-1]):
        with pytest.raises(PinError, match="is not SOURCE's"):
            require_source_axis(other, axis)


def test_an_increment_records_what_it_was_pinned_to_and_every_row_it_lost(built: World) -> None:
    held = provenance(built.observed)
    source = manifest_of(built.source)
    assert held["increment_of"] == {"store_id": source["store_id"],
                                    "release_id": source["release_id"]}
    assert held["increment_source"] == {
        "source_path": str(built.source.resolve()),
        "source_fingerprint": release_fingerprint(built.source),
    }
    assert held["increment_rows"] == {"analyses": [
        {"analysis_id": a, "rows_read": len(increment_rows(a)), "off_axis": OFF_AXIS[a]}
        for a in INCREMENT_IDS
    ]}
    assert {a: counts["off_axis"] for a, counts in dropped(built.observed).items()} == OFF_AXIS
    inputs, theirs = held["build_inputs"], provenance(built.source)["build_inputs"]
    assert [row["source_assembly"] for row in inputs["source_assembly"]] == ["hg38", "hg19"]
    for key in ("cpra_normal_form", "byte_genome_sha256", "dbsnp", "dbsnp_inputs"):
        assert inputs[key] == theirs[key], key


def test_an_increment_s_frequencies_are_verified_against_the_release_s_baselines(
    built: World,
) -> None:
    held = provenance(built.observed)["eaf_orientation"]
    assert held["reference_id"] == f"release:{manifest_of(built.source)['release_id']}"
    assert [(a["analysis_id"], a["outcome"]) for a in held["analyses"]] == [
        (a, "passed") for a in INCREMENT_IDS]


def test_an_increment_carries_its_exact_ses_through_completion(built: World) -> None:
    for store in (built.observed, built.increment):
        encoding = manifest_of(store)["encoding"]
        assert (encoding["se"]["kind"], encoding["eaf"]["kind"]) == ("float16", "float32")
        root = open_store(store).arrays(mode="r")
        exact, se = root["se_exact"][:], root["se"][:]
        assert exact.dtype == np.float32
        np.testing.assert_array_equal(exact.astype(np.float16), se)
        given = {f"{r[0]}:{r[1]}:{r[2]}:{r[3]}": np.float32(r[5])
                 for r in increment_rows("added-38")}
        rows = {cpra: i for i, cpra in enumerate(axis_cpras(store))}
        for cpra, value in given.items():
            assert cpra not in rows or exact[rows[cpra], 0] == value, cpra
    assert np.isfinite(exact).sum() > np.isfinite(
        open_store(built.observed).arrays(mode="r")["se_exact"][:]).sum(), "a fill's SE is carried"


def test_an_increment_completes_on_the_axis_and_panel_of_its_release(built: World) -> None:
    source, increment = (open_store(s).arrays(mode="r") for s in (built.source, built.increment))
    assert axis_cpras(built.increment) == axis_cpras(built.source)
    for name in ("on_panel", "eaf_reference"):
        assert increment[name][:].tobytes() == source[name][:].tobytes(), name
    completion = provenance(built.increment)["completion"]
    assert completion["n_variants_new"] == 0 and completion["n_imputed"] > 0
    rows = [axis_cpras(built.increment).index(cpra) for cpra in ADDED_BY_PANEL]
    scores = increment["r2_pred"][:][rows, 0]
    assert scores[0] == R2_NONE and scores[1] != R2_NONE, "one observed, the other imputed"
    # What the splice needs of the build survives the completion.
    for key in ("build_inputs", "increment_of", "increment_source", "increment_rows"):
        assert provenance(built.increment)[key] == provenance(built.observed)[key], key


@pytest.mark.parametrize("name", ["observed", "increment"])
def test_an_increment_validates(built: World, name: str) -> None:
    store = getattr(built, name)
    report = json.loads(cli("validate", str(store), "--format", "json",
                            "--byte-genome", str(built.genome), "--dbsnp", str(built.dbsnp)))
    assert report["errors"] == [], report["errors"]


def test_workers_write_the_increment_one_process_writes(built: World, tmp_path: Path) -> None:
    with _own_chain(built.chain):
        cli(*built.increment_args(tmp_path / "forked", "--n-workers", "3"))
    assert zarr_values(tmp_path / "forked") == zarr_values(built.observed)
    assert provenance(tmp_path / "forked")["increment_rows"] == (
        provenance(built.observed)["increment_rows"])


def _attestation(source: Path, path: Path, **changed: Any) -> Path:
    """The registry's attestation of a SOURCE that recorded no `build_inputs`."""
    from opengwasdb.variants.dbsnp_build import cpra_dbsnp_identity

    held, manifest = provenance(source), manifest_of(source)
    path.write_text(json.dumps({
        "format_version": manifest["format_version"], "store_id": manifest["store_id"],
        "release_id": manifest["release_id"], "source_fingerprint": release_fingerprint(source),
        "cpra_normal_form": manifest["cpra_normal_form"],
        "dbsnp": cpra_dbsnp_identity(held["dbsnp"]),
        "ld_panel_digest": held["completion"]["ld_panel_digest"],
        "attested_by": "fixture", "evidence": {"fixture": "dense"}, **changed,
    }), encoding="utf-8")
    return path


def test_a_release_built_before_build_inputs_is_pinned_by_an_attestation(world: World) -> None:
    files = provenance(world.source)["build_inputs"]["dbsnp_inputs"]
    set_provenance(world.source, build_inputs=None)
    out = world.root / "again"
    assert "SOURCE records no dbsnp_inputs" in refused(*world.increment_args(out))
    record = _attestation(world.source, world.root / "record.json", dbsnp_inputs=files)
    with _own_chain(world.chain):
        cli(*world.increment_args(out, "--source-record", str(record)))
    held = provenance(out)["increment_source"]
    assert held["attested_by"] == "fixture" and held["dbsnp_inputs"] == files
    world.complete(out, world.root / "again-completed")
    # The attestation, like SOURCE itself, says which release and which files.
    for changed, said in (
        ({"release_id": "another"}, "release_id differs from SOURCE"),
        ({"evidence": None}, "must name the accepted evidence"),
        ({"attested_by": None}, "names no attested_by"),
        ({"dbsnp_inputs": {}}, "must pin every consumed dbSNP file"),
        ({"dbsnp_inputs": None}, "SOURCE records no dbsnp_inputs"),
        ({"dbsnp_inputs": {k: "0" * 64 for k in files}}, "dbsnp_inputs: the Increment's"),
    ):
        record = _attestation(world.source, record, **{"dbsnp_inputs": files, **changed})
        assert said in refused(*world.increment_args(
            world.root / "no", "--source-record", str(record))), changed


def test_an_attestation_may_not_contradict_what_the_release_recorded(world: World) -> None:
    files = provenance(world.source)["build_inputs"]["dbsnp_inputs"]
    record = _attestation(world.source, world.root / "record.json",
                          dbsnp_inputs={k: "0" * 64 for k in files})
    assert "dbsnp_inputs differs from SOURCE's build_inputs" in refused(
        *world.increment_args(world.root / "no", "--source-record", str(record)))


def _older_admission(world: World) -> None:
    admission = provenance(world.source)["admission"]
    set_provenance(world.source, admission={**admission, "rules": "admission/17"})


def _other_genome(world: World) -> None:
    for path in [world.genome, *world.root.glob("genome.*")]:
        path.unlink()
    primary_genome(world.genome, changed=True)
    dbsnp_writer_table(world.root / "other", world.genome)
    world.references[-1] = str(world.root / "other" / "table")


def _other_dbsnp(world: World) -> None:
    dbsnp_writer_table(world.root / "other", world.genome, alias=101)
    world.references[-1] = str(world.root / "other" / "table")


@pytest.mark.parametrize(("change", "extra", "said"), [
    (None, ["--variant-reference", "x.tsv"], "an Increment's axis is its SOURCE's own"),
    (None, ["--eaf-reference", "x.tsv"], "verified against its SOURCE's EAF Baselines"),
    (None, ["--store-id", "another"], "store_id: the Increment's 'another'"),
    (None, ["--allow-unverified-eaf"], "allow_unverified: the Increment's True, SOURCE's False"),
    (_older_admission, [], "Admission rules differ from this writer's"),
    (_other_genome, [], "byte_genome_sha256: the Increment's"),
    (_other_dbsnp, [], "dbsnp: the Increment's"),
], ids=lambda value: getattr(value, "__name__", None))
def test_a_build_not_pinned_to_its_release_is_refused_before_a_source_is_read(
    world: World, monkeypatch: pytest.MonkeyPatch, change: Callable[[World], None] | None,
    extra: list[str], said: str,
) -> None:
    from opengwasdb.layouts.dense import build_vcf

    def read(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("a source was read")

    monkeypatch.setattr(build_vcf, "_verify_effect_consistency", read)
    if change is not None:
        change(world)
    out = world.root / "no"
    assert said in refused(*world.increment_args(out, *extra))
    assert not out.exists()


def test_only_a_completed_0_4_0_dense_release_takes_an_increment(world: World) -> None:
    from opengwasdb.completion.ld_panel import PanelSource
    from opengwasdb.layouts.dense.complete import complete_dense_store
    from tests.test_cpra_builds import _HG19_ROWS, build_study
    from tests.test_cpra_completion import write_panel

    completed, out = world.source, world.root / "no"
    world.source = world.root / "source.observed"
    assert "a observed_only dense release" in refused(*world.increment_args(out))
    older = build_study(world.root / "older", None, _HG19_ROWS[1:])
    world.source = world.root / "older-completed"
    panel = write_panel(world.root / "older-panel")
    complete_dense_store(older, world.source, PanelSource(str(panel), "EUR"))
    version = manifest_of(world.source)["format_version"]
    assert version.startswith("0.3") and manifest_of(completed)["format_version"] == "0.4.0"
    assert f"format {version}; an Increment of a Dense release" in refused(
        *world.increment_args(out))


def test_an_increment_writes_nothing_into_its_release_and_needs_its_references(
    world: World,
) -> None:
    before = release_fingerprint(world.source)
    assert "must be outside its SOURCE" in refused(
        *world.increment_args(world.source / "inside"))
    assert "must be outside its SOURCE" in refused(*world.complete_args(
        world.observed, world.source / "inside", "--increment-of", str(world.source)))
    assert release_fingerprint(world.source) == before
    args = world.increment_args(world.root / "no")
    at = args.index("--byte-genome")
    assert "needs --byte-genome and --dbsnp" in refused(*args[:at], *args[at + 4:])
    build = world.build_args(world.root / "source.tsv", world.root / "no")
    record = _attestation(world.source, world.root / "record.json")
    assert "for --increment-of only" in refused(*build, "--source-record", str(record))


def test_an_increment_reported_against_the_other_allele_is_refused(world: World) -> None:
    """A consensus of one or two Analyses could not say which is flipped; the release can."""
    flipped = [(*row[:6], 1 - row[6]) for row in increment_rows("added-38")]
    world.manifest("increment", {"added-38": (flipped, "hg38")})
    assert "anti-correlated" in refused(*world.increment_args(world.root / "no"))


def test_an_analysis_with_no_row_on_the_axis_is_refused(world: World) -> None:
    off = [row for row in increment_rows("added-38") if row[1] in (100_013, 101_900)]
    assert len(off) == OFF_AXIS["added-38"]
    world.manifest("increment", {"added-38": (off, "hg38")})
    assert "no associations" in refused(*world.increment_args(world.root / "no"))


def _edit_completion(world: World, **changed: Any) -> None:
    """SOURCE as another completion would have left it, the Increment pinned to that."""
    held = provenance(world.source)["completion"]
    set_provenance(world.source, completion={**held, **changed})
    source = provenance(world.observed)["increment_source"]
    set_provenance(world.observed, increment_source={
        **source, "source_path": str(world.source.resolve()),
        "source_fingerprint": release_fingerprint(world.source)})


@pytest.mark.parametrize(("changed", "extra", "said"), [
    ({}, ["--min-cor", "0.7"], "min-cor or thresh differs"),
    ({}, ["--thresh", "0.8"], "min-cor or thresh differs"),
    ({}, ["--max-components", "2"], "max-components differs"),
    ({"ld_panel_digest": "0" * 64}, [], "LD panel or ancestry differs"),
    ({"ancestry": "EAS"}, [], "LD panel or ancestry differs"),
    ({"method": "another"}, [], "records method 'another'"),
    ({"r2_pred_basis": None}, [], "records r2_pred_basis None"),
], ids=["min-cor", "thresh", "max-components", "panel", "ancestry", "method", "r2-basis"])
def test_an_increment_is_completed_as_its_release_was(
    world: World, changed: dict[str, Any], extra: list[str], said: str
) -> None:
    _edit_completion(world, **changed)
    out = world.root / "no"
    assert said in refused(*world.complete_args(world.observed, out, *extra))
    assert not out.exists()


def test_an_increment_completes_only_beside_the_release_it_was_built_for(
    world: World, built: World
) -> None:
    out = world.root / "no"
    # A copy at another path is the same release, byte for byte; an edited one is not.
    world.complete(world.observed, world.root / "moved", "--increment-of", str(world.source))
    set_provenance(world.source, note="edited since")
    assert "or it has changed since" in refused(*world.complete_args(
        world.observed, out, "--increment-of", str(world.source)))
    assert "applies only to an Increment" in refused(*world.complete_args(
        world.root / "source.observed", out, "--increment-of", str(built.source)))
    set_provenance(world.observed, increment_source=None)
    assert "requires its build's increment_source" in refused(
        *world.complete_args(world.observed, out))


def test_a_panel_variant_the_release_does_not_hold_is_refused(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The panel's digest stands and SOURCE's axis lacks one of its rows: completing would
    widen the axis, which no splice of a Dense release can take."""
    from opengwasdb.layouts.dense import complete

    real = complete._union_variant_table

    def widened(variants: Any, held: Any, panel: set[str], **kwargs: Any) -> Any:
        return real(variants, held, {*panel, "1:101990:C:T"}, **kwargs)

    monkeypatch.setattr(complete, "_union_variant_table", widened)
    assert "would add 1 variant(s) its SOURCE's axis does not hold" in refused(
        *world.complete_args(world.observed, world.root / "no"))


@pytest.mark.parametrize("edited", [False, True], ids=["resumes", "source-changed"])
def test_an_interrupted_increment_completion_resumes_under_the_same_pins(
    world: World, monkeypatch: pytest.MonkeyPatch, edited: bool
) -> None:
    from opengwasdb.completion.checkpoint import checkpoint_dir_for
    from opengwasdb.layouts.dense import complete
    from tests.test_cpra_completion import _project_on_the_first_eigenvector

    _project_on_the_first_eigenvector(monkeypatch)
    out = world.root / "resumed"
    with monkeypatch.context() as patch:
        def stop(*_args: Any, **_kwargs: Any) -> Any:
            raise KeyboardInterrupt

        patch.setattr(complete, "_stream_completed_arrays", stop)
        with pytest.raises(BaseException) as stopped:
            cli(*world.complete_args(world.observed, out, "--increment-of", str(world.source)))
        assert not isinstance(stopped.value, SystemExit)
    checkpoint = checkpoint_dir_for(out)
    assert checkpoint.is_dir() and not out.exists()
    if edited:
        set_provenance(world.source, note="edited since")
        assert "or it has changed since" in refused("complete-dense-resume", str(checkpoint))
        return
    cli("complete-dense-resume", str(checkpoint))
    assert zarr_values(out) == zarr_values(world.increment)


def test_the_source_rows_and_ids_are_what_the_module_says(built: World) -> None:
    assert len(source_rows(0)) == 1_043 and len(axis_cpras(built.source)) == 1_045
    for i, analysis in enumerate(SOURCE_IDS):
        observed = {f"{r[0]}:{r[1]}:{r[2]}:{r[3]}" for r in source_rows(i)}
        assert observed < cells(built.source, analysis).keys(), "its fills besides"
