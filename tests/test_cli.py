from __future__ import annotations

import json
import math
import re
import shutil
import sys

import numpy as np
import pytest
from cli_output import normalize_cli_output
from dense_sources import write_dense_manifest
from format_0_2_3 import follow_stamp
from residual_fixtures import write_gwas_vcf_with_eaf
from typer.testing import CliRunner

from opengwasdb.cli.main import _format_p, app
from opengwasdb.query import query_store
from opengwasdb.store.open import open_store
from opengwasdb.store_reader.stats import association_statistics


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


def test_cli_query_defaults_to_resolved_tsv(tmp_path, source_path):
    runner = CliRunner()
    store_path, _ = _fixture_store(tmp_path, source_path)

    phewas = runner.invoke(app, ["query-phewas", str(store_path), "rs1"])
    assert phewas.exit_code == 0, phewas.output
    lines = phewas.output.strip("\n").split("\n")
    header, *rows = [line.split("\t") for line in lines]
    # rsid is opt-in (--variant-info), not part of the default columns
    # (issue #104 follow-up): it's the one identity field that still needs
    # a variants.tsv.gz lookup, so it's the one thing a caller pays for
    # only when they ask for it. eaf is different -- it is already
    # materialised in the query result, so it is a default column (issue
    # #136).
    assert header == [
        "analysis_id", "analysis_label", "chromosome", "position", "alid",
        "effect_allele", "other_allele", "z", "se", "beta", "p", "eaf", "association_status",
    ]
    assert len(rows) == 2
    by_analysis = {row[0]: row for row in rows}
    assert set(by_analysis) == {"a1", "a2"}
    a1_row = by_analysis["a1"]
    assert a1_row[1] == "Height primary"  # analysis_label
    assert a1_row[2] == "1"  # chromosome
    assert a1_row[3] == "100"  # position
    assert a1_row[7] == "2"  # z
    assert a1_row[12] == "observed"  # association_status
    assert float(a1_row[10]) < 0.05  # p, parseable and plausible
    # This fixture's source carries no allele frequency, so eaf is the store's
    # own missing marker (ADR 0036), shown as "." rather than fabricated.
    assert a1_row[11] == "."

    # An explicit --format tsv is equivalent to the default.
    explicit = runner.invoke(app, ["query-phewas", str(store_path), "rs1", "--format", "tsv"])
    assert explicit.output == phewas.output

    range_query = runner.invoke(app, ["query-range-phewas", str(store_path), "1", "1", "500"])
    assert range_query.exit_code == 0, range_query.output
    range_lines = range_query.output.strip("\n").split("\n")
    assert all(len(line.split("\t")) == 13 for line in range_lines)


def test_cli_query_prints_the_store_reader_s_beta_and_p(tmp_path, source_path):
    """Both formats print `association_statistics`' values, not a second derivation (ADR 0104)."""
    runner = CliRunner()
    store_path, _ = _fixture_store(tmp_path, source_path)
    with query_store(store_path) as q:
        record = q.range_phewas("1", 1, 500)
        resolved = {(row["analysis_id"], row["alid"]): row for row in q.resolve(record)}
    assert record.count >= 2
    derived = association_statistics(record["z"], record["se"])

    as_json = runner.invoke(app, ["query-range-phewas", str(store_path), "1", "1", "500",
                                  "--format", "json"])
    assert as_json.exit_code == 0, as_json.output
    rows = json.loads(as_json.output)
    assert len(rows) == record.count
    for i, row in enumerate(rows):
        assert (row["variant_index"], row["analysis_index"]) == (
            int(record["variant_index"][i]), int(record["analysis_index"][i])
        )
        assert row["beta"] == float(derived.beta[i]) == float(record["beta"][i])
        assert row["pval"] == float(derived.pval[i]) == float(record["pval"][i])
        assert row["log10_p"] == float(derived.log10_p[i])

    as_tsv = runner.invoke(app, ["query-range-phewas", str(store_path), "1", "1", "500"])
    assert as_tsv.exit_code == 0, as_tsv.output
    header, *lines = [line.split("\t") for line in as_tsv.output.strip("\n").split("\n")]
    assert len(lines) == record.count
    for line in lines:
        want = resolved[(line[header.index("analysis_id")], line[header.index("alid")])]
        assert line[header.index("beta")] == f"{want['beta']:.6g}"
        assert line[header.index("p")] == f"{want['pval']:.3g}"


def test_cli_default_tsv_shows_materialised_eaf(tmp_path):
    """Issue #136: eaf is already in the query result, so the default TSV
    prints it -- without --variant-info and without a new EAF read."""
    vcf = write_gwas_vcf_with_eaf(
        tmp_path / "trait.vcf",
        ["1\t100000\t.\tA\tG\t.\tPASS\t.\tES:SE:AF\t0.6:0.3:0.25\n"],
    )
    manifest = tmp_path / "manifest.tsv"
    manifest.write_text(
        "trait_id\tfile_path\ttrait_name\tn\tstored_effect_scale"
        "\toriginal_sd_method\tsource_assembly\n"
        f"trait_a\t{vcf}\tTrait A\t1000\tsd\tdeclared_standardised\thg38\n",
        encoding="utf-8",
    )
    store_path = tmp_path / "eaf-store.opengwasdb"
    runner = CliRunner()
    build = runner.invoke(
        app,
        [
            "build-dense-vcf", str(manifest), str(store_path),
            "--admission-record", str(tmp_path / "admission"),
            "--store-id", "eaf-cli", "--release-id", "v1",
        ],
    )
    assert build.exit_code == 0, build.output

    result = runner.invoke(app, ["query-phewas", str(store_path), "1:100000:A:G"])
    assert result.exit_code == 0, result.output
    header, *rows = [line.split("\t") for line in result.output.strip("\n").split("\n")]
    assert "eaf" in header and "rsid" not in header
    assert header.index("eaf") == header.index("association_status") - 1
    # The source reported effect allele G at 0.25. A is the stored effect
    # allele (lexicographic ALID order), so the stored -- and therefore
    # default-printed -- frequency is 1 - 0.25 = 0.75 (ADR 0036).
    assert float(rows[0][header.index("eaf")]) == pytest.approx(0.75, abs=1e-6)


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


def test_cli_query_variant_info_adds_only_rsid(tmp_path, source_path):
    runner = CliRunner()
    store_path, _ = _fixture_store(tmp_path, source_path)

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


def test_cli_regenerate_overview_rewrites_from_persisted_data_only(tmp_path, source_path):
    runner = CliRunner()
    store_path, _ = _fixture_store(tmp_path, source_path)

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


def _hybrid_vcf(tmp_path, name, rows):
    header = (
        "##fileformat=VCFv4.2\n"
        "##FORMAT=<ID=ES,Number=A,Type=Float,Description=\"Effect size\">\n"
        "##FORMAT=<ID=SE,Number=A,Type=Float,Description=\"Standard error\">\n"
        "##FORMAT=<ID=EZ,Number=A,Type=Float,Description=\"Z-score\">\n"
        "##SAMPLE=<ID=S,StudyType=Continuous>\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS\n"
    )
    p = tmp_path / f"{name}.vcf"
    p.write_text(header + "".join(rows), encoding="utf-8")
    return p


def test_cli_build_hybrid_validate_and_query(tmp_path):
    runner = CliRunner()
    vcf = _hybrid_vcf(
        tmp_path,
        "trait_a",
        [
            "1\t100000\t.\tA\tG\t.\tPASS\t.\tES:SE\t2.0:0.5\n",   # on-panel
            "1\t1000000\t.\tC\tT\t.\tPASS\t.\tES:SE\t1.5:0.3\n",  # OFF-panel -> overflow
            "1\t1500000\t.\tG\tA\t.\tPASS\t.\tES:SE\t0.6:0.2\n",  # on-panel
        ],
    )
    manifest = tmp_path / "manifest.tsv"
    manifest.write_text(
        "trait_id\tfile_path\ttrait_name\tn\tstored_effect_scale\toriginal_sd_method\n"
        f"trait_a\t{vcf}\tTrait A\t1000\tsd\tdeclared_standardised\n",
        encoding="utf-8",
    )
    panel = tmp_path / "panel.txt"
    panel.write_text("1:100000:A:G\n1:1564620:A:G\n", encoding="utf-8")

    store = tmp_path / "hybrid-cli.opengwasdb"
    build = runner.invoke(
        app,
        [
            "build-hybrid", str(manifest), str(store),
            "--reference-panel", str(panel),
            "--admission-record", str(tmp_path / "admission"),
            "--store-id", "hyb-cli", "--release-id", "v1",
        ],
    )
    assert build.exit_code == 0, build.output
    out = json.loads(build.output.strip().splitlines()[-1])
    assert out["n_panel"] == 2 and out["n_off_panel"] == 1
    # #294's contract for the reader in opengwasdb-stores: a Hybrid release can
    # only be `gwas`, and the command says so (#298).
    assert out["association_coverage"] == "gwas"

    validate = runner.invoke(app, ["validate", str(store)])
    assert validate.exit_code == 0, validate.output

    info = runner.invoke(app, ["info", str(store)])
    assert "primary_layout: hybrid" in info.output

    # Off-panel variant is served from the overflow.
    lookup = runner.invoke(
        app, ["query-lookup", str(store), "1:1064620:C:T", "trait_a", "--format", "json"]
    )
    assert lookup.exit_code == 0, lookup.output
    assert len(json.loads(lookup.output.strip().splitlines()[-1])) == 1


def test_cli_info_and_validate_format_json(tmp_path, source_path):
    """Issue #175: info and validate support machine-readable --format json."""
    import gzip
    import shutil

    runner = CliRunner()
    store_path = tmp_path / "cli-store.opengwasdb"
    build = _build_dense(source_path, store_path, "--store-id", "cf", "--release-id", "ov1")
    assert build.exit_code == 0, build.output
    build_summary = json.loads(build.output.strip().splitlines()[-1])
    assert build_summary["association_coverage"] == "gwas"

    # 1. info default text output vs --format json
    info_text = runner.invoke(app, ["info", str(store_path)])
    assert info_text.exit_code == 0, info_text.output
    assert "store_id: cf" in info_text.output
    assert "encoding: z=" in info_text.output

    info_json = runner.invoke(app, ["info", str(store_path), "--format", "json"])
    assert info_json.exit_code == 0, info_json.output
    info_data = json.loads(info_json.output)
    assert set(info_data) == {
        "store_id", "release_id", "format_version", "primary_layout",
        "association_coverage", "completion_state", "reference_assembly", "encoding",
        "opengwasdb_version", "provenance", "n_analyses",
    }
    assert info_data["n_analyses"] == 2
    assert isinstance(info_data["provenance"], dict)
    assert info_data["store_id"] == "cf"
    assert info_data["release_id"] == "ov1"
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

    # 3. validate --format json on store with warnings
    warn_filtered_dir = tmp_path / "warn_filtered"
    warn_filtered_dir.mkdir()
    from tests.ssf_builds import build_ragged_from_ssf

    with gzip.open(warn_filtered_dir / "trait_warn.tsv.gz", "wt", encoding="utf-8") as fh:
        fh.write("chromosome\tbase_pair_location\teffect_allele\tother_allele\tbeta\tstandard_error\teffect_allele_frequency\n")
        fh.write("2\t500000\tC\tT\t2.5\t0.25\t0.35\n")

    warn_manifest = tmp_path / "warn_manifest.tsv"
    warn_manifest.write_text(
        "analysis_index\tanalysis_id\tsample_size\tsource_file\tsource_genome_build\n"
        "0\ttrait_warn\t1000\ttrait_warn.tsv.gz\tGRCh38\n",
        encoding="utf-8",
    )
    warn_store_path = tmp_path / "warn-store.opengwasdb"
    build_ragged_from_ssf(
        warn_manifest, warn_filtered_dir, warn_store_path, store_id="warn_store", release_id="v1",
        allow_unverified_eaf=True, association_coverage="cis_and_signals",
    )

    val_warn = runner.invoke(app, ["validate", str(warn_store_path), "--format", "json"])
    assert val_warn.exit_code == 0, val_warn.output
    assert val_warn.stderr == ""
    warn_data = json.loads(val_warn.output)
    assert warn_data["ok"] is True
    assert warn_data["errors"] == []
    assert len(warn_data["warnings"]) == 1
    assert "unverified" in warn_data["warnings"][0]

    # 4. validate --format json on invalid store (exits non-zero but emits JSON on stdout)
    shutil.rmtree(store_path / "data.zarr" / "z", ignore_errors=True)

    val_bad = runner.invoke(app, ["validate", str(store_path), "--format", "json"])
    assert val_bad.exit_code != 0
    bad_data = json.loads(val_bad.output)
    assert bad_data["ok"] is False
    assert len(bad_data["errors"]) > 0
    assert isinstance(bad_data["warnings"], list)


# `dense_store_path`'s source reports no frequency, so `encoding.eaf` is absent and
# the frequency rule has nothing to judge.
NO_FREQUENCY_SKIP = {
    "rule": "associations.eaf_range",
    "severity": "skip",
    "target": "data.zarr",
    "message": "no frequencies",
}

#: What `00e91b1` printed in `warnings` for `dense_store_path` with one `+inf` se, its
#: consequence restated when ADR 0104 made a query read `beta` and `pval` there as NaN
#: (#473): the keys and the shape of the payload are `00e91b1`'s.
INFINITE_SE_WARNING = (
    "1 cell(s) of data.zarr/se hold an infinite se: a source standard error above the "
    "plane's range is stored as +inf beside a finite z, although the source value was "
    "finite, so a query reads beta and pval there as NaN (issue #338, ADR 0104). The "
    "first Analyses holding one: 'a1'"
)


def _validate_json(store_path) -> tuple[int, dict, str]:
    """`validate --format json`'s exit code, payload and stderr."""
    out = CliRunner().invoke(app, ["validate", str(store_path), "--format", "json"])
    return out.exit_code, json.loads(out.output), out.stderr


#: The three keys `validate --format json` printed before #378 added `findings`.
_BEFORE_378 = ("ok", "errors", "warnings")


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


def test_validate_format_json_lists_a_skipped_rule_with_its_reason(dense_store_path):
    """#378: a release whose rule had nothing to judge no longer reads as a pass.

    A release with no `eaf` plane is valid, and the frequency rule is skipped rather
    than passed: `ok`, `errors` and `warnings` cannot tell the two apart.
    """
    encoding = open_store(dense_store_path).manifest.encoding
    assert encoding.eaf.is_absent, "the fixture must reach the no-eaf-plane branch"

    code, payload, stderr = _validate_json(dense_store_path)

    assert (code, stderr) == (0, "")
    assert (payload["ok"], payload["errors"], payload["warnings"]) == (True, [], [])
    assert payload["findings"] == [NO_FREQUENCY_SKIP]


def test_validate_format_json_reports_ok_errors_and_warnings_as_before(
    dense_store_path, tmp_path
):
    """#378 adds a key: the three it had say exactly what `00e91b1` printed."""
    failing = tmp_path / "failing.opengwasdb"
    shutil.copytree(dense_store_path, failing)
    open_store(failing).arrays(mode="a")["se"][0, 0] = np.float16(-0.1)
    warning = tmp_path / "warning.opengwasdb"
    shutil.copytree(dense_store_path, warning)
    # A `+inf` SE is a warning in a release before format 0.2.3, which held one as a
    # value; from 0.2.3 it is an error (issue #338).
    manifest = json.loads((warning / "manifest.json").read_text(encoding="utf-8"))
    (warning / "manifest.json").write_text(
        json.dumps({**manifest, "format_version": "0.2.2"}), encoding="utf-8"
    )
    follow_stamp(warning)
    open_store(warning).arrays(mode="a")["se"][0, 0] = float("inf")

    def before_378(store_path) -> dict:
        payload = _validate_json(store_path)[1]
        assert set(payload) == {*_BEFORE_378, "findings"}
        return {key: value for key, value in payload.items() if key in _BEFORE_378}

    assert before_378(dense_store_path) == {"ok": True, "errors": [], "warnings": []}
    assert before_378(failing) == {
        "ok": False, "errors": ["se contains negative finite values"], "warnings": []
    }
    assert before_378(warning) == {"ok": True, "errors": [], "warnings": [INFINITE_SE_WARNING]}




_BUILDERS = (
    "build-dense",
    "build-dense-vcf",
    "build-hybrid",
    "build-hybrid-from-catalogue",
    "build-ragged-ssf",
    "build-ragged-besd",
)


@pytest.mark.parametrize("command", _BUILDERS)
def test_every_builder_requires_its_admission_record_path(command: str):
    """#357: a default beside OUTPUT_PATH would follow a staging name, so a
    workflow that renames `store.opengwasdb.partial` into place would leave the
    record behind as `store.opengwasdb.partial.admission`. The caller names it."""
    from typer.main import get_command

    params = {param.name: param for param in get_command(app).commands[command].params}
    assert params["admission_record"].opts == ["--admission-record"]
    assert params["admission_record"].required


def test_a_build_without_an_admission_record_is_refused_before_writing(tmp_path, source_path):
    store_path = tmp_path / "cli-store.opengwasdb"

    result = CliRunner().invoke(
        app,
        [
            "build-dense", str(store_path), "--manifest", str(write_dense_manifest(source_path)),
            "--store-id", "cli-fixture", "--release-id", "observed-v1",
        ],
    )

    assert result.exit_code == 2
    assert "--admission-record" in normalize_cli_output(result.output)
    assert not store_path.exists()
    assert not (tmp_path / "cli-store.opengwasdb.admission").exists()
