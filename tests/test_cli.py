from __future__ import annotations

import json
import math
import re
import shutil
import sys
from typing import Any

import numpy as np
import pytest
from cli_output import normalize_cli_output
from dense_sources import write_dense_manifest
from typer.testing import CliRunner

from opengwasdb.cli.main import _format_p, app
from opengwasdb.store.open import open_store


def _build_dense(source_path, store_path, *options: str):
    """`build-dense` through the CLI, its Admission record beside the Store."""
    return CliRunner().invoke(
        app,
        [
            "build-dense", str(store_path), "--manifest", str(write_dense_manifest(source_path)),
            "--admission-record", f"{store_path}.admission", *options,
        ],
    )



def _fixture_store(tmp_path, source_path):
    """The `cli-fixture` Store of the fixture source, built through the CLI."""
    store_path = tmp_path / "cli-store.opengwasdb"
    build = _build_dense(
        source_path, store_path, "--store-id", "cli-fixture", "--release-id", "observed-v1"
    )
    assert build.exit_code == 0, build.output
    return store_path, build



def test_format_p_underflow_and_nan():
    # Ordinary p, e.g. p=0.05 -> log10(p) ~= -1.301.
    assert _format_p(0.05, math.log10(0.05)) == "0.05"
    # Past float64's own representable range (issue #104: FADS1/FADS2 reaches
    # |z|=47.8), an explicit sentinel replaces a silent 0.
    assert _format_p(0.0, -320.0) == "<1e-300"
    assert _format_p(math.nan, math.nan) == "NA"



def test_cli_build_validate_info_and_query_workflow(tmp_path, source_path):
    runner = CliRunner()
    store_path, build = _fixture_store(tmp_path, source_path)
    assert json.loads(build.output)["n_variants"] == 3

    validate = runner.invoke(app, ["validate", str(store_path)])
    assert validate.exit_code == 0, validate.output
    assert validate.output.strip() == "valid"

    info = runner.invoke(app, ["info", str(store_path)])
    assert info.exit_code == 0, info.output
    assert "store_id: cli-fixture" in info.output
    assert "primary_layout: dense" in info.output

    phewas = runner.invoke(app, ["query-phewas", str(store_path), "rs1", "--format", "json"])
    assert phewas.exit_code == 0, phewas.output
    phewas_rows = json.loads(phewas.output)
    assert sorted(r["analysis_index"] for r in phewas_rows) == [0, 1]
    # json is the record keyed by index -- no resolved/human-readable fields,
    # and `eaf`/`association_status` with them (issue #394).
    assert set(phewas_rows[0]) == {
        "variant_index", "analysis_index", "z", "se", "beta", "pval", "log10_p", "eaf",
        "association_status",
    }

    range_query = runner.invoke(app, ["query-range-phewas", str(store_path), "1", "150", "350",
                                       "--format", "json"])
    assert range_query.exit_code == 0, range_query.output
    range_rows = json.loads(range_query.output)
    assert len(range_rows) == 2

    analysis = runner.invoke(app, ["query-analysis", str(store_path), "a1", "--format", "json"])
    assert analysis.exit_code == 0, analysis.output
    assert len(json.loads(analysis.output)) == 2

    top_hits = runner.invoke(app, ["query-top-hits", str(store_path), "--format", "json"])
    assert top_hits.exit_code == 0, top_hits.output
    assert [row["z"] for row in json.loads(top_hits.output)] == [6.0, 6.0]

    lookup = runner.invoke(
        app, ["query-lookup", str(store_path), "rs1", "a1,a2", "--format", "json"]
    )
    assert lookup.exit_code == 0, lookup.output
    assert [row["analysis_index"] for row in json.loads(lookup.output)] == [0, 1]

    _assert_variant_info_adds_only_rsid(runner, store_path)
    _assert_regenerate_overview_rewrites_from_persisted_data_only(runner, store_path)
    _assert_info_and_validate_format_json(runner, store_path, tmp_path, build)


# Literal bytes of a 0.3.0 Store's query output, so a change for 0.4.0 (#544) cannot move it:
# the `alid` columns, no `cpra`, nothing on stderr, exit 0. Captured from `main` before #544.
_LEGACY_HEADER = "\t".join([
    "analysis_id", "analysis_label", "chromosome", "position", "alid", "effect_allele",
    "other_allele", "z", "se", "beta", "p", "eaf", "association_status",
]) + "\n"
_LEGACY_ROWS = {
    key: "\t".join(fields) + "\n"
    for key, fields in {
        "a1": ("a1", "Height primary", "1", "100", "1:100:A:G", "A", "G", "2", "0.0999756",
               "0.199951", "0.0455", ".", "observed"),
        "a2": ("a2", "Disease primary", "1", "100", "1:100:A:G", "A", "G", "6", "0.199951",
               "1.19971", "1.97e-09", ".", "observed"),
        "a2-300": ("a2", "Disease primary", "1", "300", "1:300:A:G", "A", "G", "6", "0.5",
                   "3", "1.97e-09", ".", "observed"),
        "a1-200": ("a1", "Height primary", "1", "200", "1:200:C:T", "C", "T", "-3",
                   "0.199951", "-0.599854", "0.0027", ".", "observed"),
    }.items()
}
_LEGACY_JSON = (
    '[{"analysis_index": 0, "association_status": "observed", "beta": 0.199951171875, '
    '"eaf": null, "log10_p": -1.341986084476956, "pval": 0.04550026389635844, '
    '"se": 0.0999755859375, "variant_index": 0, "z": 2.0}, {"analysis_index": 1, '
    '"association_status": "observed", "beta": 1.19970703125, "eaf": null, '
    '"log10_p": -8.704834331812725, "pval": 1.9731752900754024e-09, '
    '"se": 0.199951171875, "variant_index": 0, "z": 6.0}]\n'
)


@pytest.mark.parametrize(
    ("args", "keys"),
    [
        (["query-phewas", "rs1"], ["a1", "a2"]),
        (["query-lookup", "rs1,rs3", "a1,a2"], ["a1", "a2", "a2-300"]),
        (["query-range-phewas", "1", "1", "500"], ["a1", "a2", "a1-200", "a2-300"]),
        (["query-top-hits"], ["a2", "a2-300"]),
    ],
)
def test_a_0_3_0_stores_query_output_is_byte_for_byte_unchanged(
    tmp_path, source_path, args, keys
):
    store_path, _ = _fixture_store(tmp_path, source_path)
    result = CliRunner().invoke(app, [args[0], str(store_path), *args[1:]])
    assert result.exit_code == 0
    assert result.stderr == ""
    rows = "".join(_LEGACY_ROWS[key] for key in keys)
    assert result.stdout == _LEGACY_HEADER + rows


_FROM_ERFC = re.compile(r'("(?:pval|log10_p)": )([-+0-9.e]+)')


def test_a_0_3_0_stores_json_output_is_unchanged(tmp_path, source_path):
    """Byte for byte, except the last bits of `pval` and `log10_p`: they come from libm's
    erfc, which differs by platform (ogquery.stats holds them to five ulps)."""
    store_path, _ = _fixture_store(tmp_path, source_path)
    result = CliRunner().invoke(app, ["query-phewas", str(store_path), "rs1", "--format", "json"])
    assert (result.exit_code, result.stderr) == (0, "")
    assert _FROM_ERFC.sub(r"\1~", result.stdout) == _FROM_ERFC.sub(r"\1~", _LEGACY_JSON)
    got = [float(m[2]) for m in _FROM_ERFC.finditer(result.stdout)]
    legacy = [float(m[2]) for m in _FROM_ERFC.finditer(_LEGACY_JSON)]
    assert len(legacy) == 4
    assert got == pytest.approx(legacy, rel=5 * sys.float_info.epsilon, abs=0)



def _assert_variant_info_adds_only_rsid(runner, store_path):
    without_it = runner.invoke(app, ["query-phewas", str(store_path), "rs1"])
    assert without_it.exit_code == 0, without_it.output
    default_header = without_it.output.splitlines()[0].split("\t")
    assert "eaf" in default_header
    assert "rsid" not in default_header

    with_it = runner.invoke(app, ["query-phewas", str(store_path), "rs1", "--variant-info"])
    assert with_it.exit_code == 0, with_it.output
    header, *rows = [line.split("\t") for line in with_it.output.strip("\n").split("\n")]
    assert header == [
        "analysis_id", "analysis_label", "rsid", "chromosome", "position", "alid",
        "effect_allele", "other_allele", "z", "se", "beta", "p", "eaf", "association_status",
    ]
    assert all(row[2] == "rs1" for row in rows)
    # This fixture's source has no allele frequency, so eaf is the store's own
    # missing marker rather than a fabricated value (ADR 0036). --variant-info
    # adds rsid; it does not change whether eaf is returned (issue #136).
    assert all(row[12] == "." for row in rows)
    default_rows = [
        line.split("\t") for line in without_it.output.strip("\n").split("\n")[1:]
    ]
    for default_row, variant_row in zip(default_rows, rows, strict=True):
        assert variant_row[:2] + variant_row[3:] == default_row



def _assert_regenerate_overview_rewrites_from_persisted_data_only(runner, store_path):
    # A 0.3.0 Observed-Only release has no index.sqlite (#471); the command must not
    # make one.
    assert not (store_path / "index.sqlite").exists()
    analyses_tsv_before = (store_path / "analyses.tsv").read_text(encoding="utf-8")

    # Simulate a stale/corrupted overview.html the command must overwrite.
    (store_path / "overview.html").write_text("stale", encoding="utf-8")

    result = runner.invoke(app, ["regenerate-overview", str(store_path)])
    assert result.exit_code == 0, result.output
    assert "wrote" in result.output

    content = (store_path / "overview.html").read_text(encoding="utf-8")
    assert "cli-fixture" in content  # header reads manifest.json fresh
    assert "stale" not in content

    # No rebuild -- analyses.tsv and index.sqlite are untouched (issue #23 AC3).
    assert not (store_path / "index.sqlite").exists()
    assert (store_path / "analyses.tsv").read_text(encoding="utf-8") == analyses_tsv_before



def test_cli_build_dense_refuses_a_coverage_a_dense_matrix_cannot_hold(tmp_path, source_path):
    """Issue #298: `--association-coverage cis` is refused before any build runs,
    as a CLI error naming the option rather than a traceback out of the builder.
    """
    store_path = tmp_path / "refused.opengwasdb"

    build = _build_dense(
        source_path, store_path,
        "--store-id", "cf",
        "--release-id", "ov1",
        "--association-coverage", "cis",
    )

    assert build.exit_code != 0
    assert "can carry only gwas" in normalize_cli_output(build.output)
    assert not store_path.exists()



def _assert_info_and_validate_format_json(runner, store_path, tmp_path, build):
    """Issue #175: info and validate support machine-readable --format json. Last, as it
    breaks the Store."""

    build_summary = json.loads(build.output.strip().splitlines()[-1])
    assert build_summary["association_coverage"] == "gwas"

    # 1. info default text output vs --format json
    info_text = runner.invoke(app, ["info", str(store_path)])
    assert info_text.exit_code == 0, info_text.output
    assert "store_id: cli-fixture" in info_text.output
    assert "encoding: z=" in info_text.output

    info_json = runner.invoke(app, ["info", str(store_path), "--format", "json"])
    assert info_json.exit_code == 0, info_json.output
    info_data = json.loads(info_json.output)
    assert set(info_data) == {
        "store_id", "release_id", "format_version", "primary_layout",
        "association_coverage", "completion_state", "reference_assembly", "encoding",
        "opengwasdb_version", "provenance", "n_analyses",
    }
    assert isinstance(info_data["provenance"], dict)
    assert info_data["store_id"] == "cli-fixture"
    assert info_data["release_id"] == "observed-v1"
    assert info_data["format_version"] == "0.3.0"
    assert info_data["primary_layout"] == "dense"
    assert info_data["association_coverage"] == "gwas"
    assert info_data["completion_state"] == "observed_only"
    assert info_data["reference_assembly"] == "GRCh37"
    assert isinstance(info_data["encoding"], dict)
    assert info_data["encoding"]["version"] == 3
    assert info_data["encoding"]["z"] == {"kind": "int16_fixed", "scale": 1024}
    assert info_data["encoding"]["se"] == {"kind": "float16"}
    assert info_data["encoding"]["eaf"] == {"kind": "absent"}

    # 2. validate --format json on valid store
    val_json = runner.invoke(app, ["validate", str(store_path), "--format", "json"])
    assert val_json.exit_code == 0, val_json.output
    assert val_json.stderr == ""
    val_data = json.loads(val_json.output)
    assert set(val_data) == {"ok", "errors", "warnings", "findings"}
    assert {key: val_data[key] for key in ("ok", "errors", "warnings")} == {
        "ok": True, "errors": [], "warnings": []
    }

    # 3. validate --format json on invalid store (exits non-zero but emits JSON on stdout)
    shutil.rmtree(store_path / "data.zarr" / "z", ignore_errors=True)

    val_bad = runner.invoke(app, ["validate", str(store_path), "--format", "json"])
    assert val_bad.exit_code != 0
    bad_data = json.loads(val_bad.output)
    assert bad_data["ok"] is False
    assert len(bad_data["errors"]) > 0
    assert isinstance(bad_data["warnings"], list)



def _validate_json(store_path) -> tuple[int, dict, str]:
    """`validate --format json`'s exit code, payload and stderr."""
    out = CliRunner().invoke(app, ["validate", str(store_path), "--format", "json"])
    return out.exit_code, json.loads(out.output), out.stderr



def test_validate_format_json_names_the_rule_behind_each_failure(dense_store_path):
    """#378: a finding carries the rule that made it beside the message it always had."""
    se = open_store(dense_store_path).arrays(mode="a")["se"]
    assert se.dtype == np.dtype("float16"), "the fixture must reach the float16 se branch"
    se[0, 0] = np.float16(-0.1)  # associations.se_negative

    code, payload, _ = _validate_json(dense_store_path)

    assert code == 1
    assert payload["errors"] == ["se contains negative finite values"]
    assert [f for f in payload["findings"] if f["severity"] == "error"] == [
        {
            "rule": "associations.se_negative",
            "severity": "error",
            "target": "data.zarr",
            "message": payload["errors"][0],
        }
    ]



_BUILDERS = (
    "build-dense",
    "build-dense-vcf",
    "build-hybrid",
    "build-hybrid-from-catalogue",
    "build-ragged-ssf",
    "build-ragged-besd",
)



def test_every_builder_requires_its_admission_record_path():
    """#357: a default beside OUTPUT_PATH would follow a staging name, so a
    workflow that renames `store.opengwasdb.partial` into place would leave the
    record behind as `store.opengwasdb.partial.admission`. The caller names it."""
    from typer.main import get_command

    for command in _BUILDERS:
        params = {param.name: param for param in get_command(app).commands[command].params}
        assert params["admission_record"].opts == ["--admission-record"], command
        assert params["admission_record"].required, command


@pytest.mark.parametrize(
    ("command", "module", "entry"),
    [
        (["complete-dense", "SRC", "DST", "--ld-panel", "PANEL"],
         "opengwasdb.layouts.dense.complete", "complete_dense_store"),
        (["complete-dense-resume", "CKPT"], "opengwasdb.layouts.dense.complete",
         "resume_dense_completion"),
        (["complete-ragged", "SRC", "DST", "--ld-panel", "PANEL"],
         "opengwasdb.layouts.ragged.complete", "complete_ragged_store"),
        (["complete-ragged-resume", "CKPT"], "opengwasdb.layouts.ragged.complete",
         "resume_ragged_completion"),
        (["complete-hybrid", "SRC", "DST", "--ld-panel", "PANEL"],
         "opengwasdb.layouts.hybrid.complete", "complete_hybrid_store"),
        (["complete-hybrid-resume", "CKPT"], "opengwasdb.layouts.hybrid.complete",
         "resume_hybrid_completion"),
        (["build-dense-rho", "SRC"], "opengwasdb.layouts.dense.rho", "build_dense_rho"),
        (["build-indexed-subset", "SRC", "hm3", "--variant-list", "LIST",
          "--reference-assembly", "GRCh38"], "opengwasdb.cli.main", "build_indexed_subset"),
    ],
)
@pytest.mark.completion_workers
def test_a_completion_runs_on_every_usable_cpu_unless_told(
    command: list[str], module: str, entry: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#599 policy: a completion command asks for every CPU it may run on (`usable_cpus`)
    where no --n-workers is given, each pool then capped by memory; one given is kept.
    So do the post-build passes over a release's grid: `build-dense-rho`, which ran on one
    worker unless told (2,763 s on OGS-00011 in v0.40.0's re-splice), and
    `build-indexed-subset`, which had no workers at all (hm3: 5,331 s)."""
    import importlib

    from typer.testing import CliRunner

    from opengwasdb.cli.main import app
    from opengwasdb.completion.options import CompletionOptions
    from opengwasdb.encoding import memory

    asked: list[int] = []

    class Stop(Exception):
        pass

    def stopped(*args: Any, **kwargs: Any) -> Any:
        workers = kwargs.get("n_workers")
        if workers is None:
            workers = next(a for a in args if isinstance(a, CompletionOptions)).n_workers
        asked.append(int(workers))
        raise Stop

    monkeypatch.setattr(memory, "usable_cpus", lambda: 37)
    monkeypatch.setattr(importlib.import_module(module), entry, stopped)
    for extra, want in (([], 37), (["--n-workers", "5"], 5)):
        result = CliRunner().invoke(app, [*command, *extra])
        assert isinstance(result.exception, Stop), (result.output, result.exception)
        assert asked[-1] == want, (command, extra, asked)
