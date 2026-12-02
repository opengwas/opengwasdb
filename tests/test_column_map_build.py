"""The build commands read `opengwasdb.column-map` Analyses through `--column-map` (#281).

A Store built from provider files through their Column Map must hold what the
Store built from the same Analyses' GWAS-SSF rewrite holds -- the rewrite is
exactly what the map replaces -- and a mapped Analysis with no map is refused
before anything is built.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from column_map_fixtures import array_bytes
from typer.testing import CliRunner

from opengwasdb.cli.main import app
from opengwasdb.query import query_store

_FIXTURES = Path(__file__).parent / "fixtures"
_MVP = _FIXTURES / "dbgap_mvp"
_MANIFEST_HEADER = (
    "analysis_id\tsource_file\tanalysis_label\tsample_size\tstored_effect_scale"
    "\toriginal_sd_method\toriginal_sd\tsource_reader_capability\tsource_assembly\n"
)
_MVP_SHAPES = {
    "continuous": ("sd", "declared_standardised"),
    "binary": ("log_or", "binary_trait"),
    "meta": ("sd", "declared_standardised"),
}


def _mvp_manifest(path: Path, *, raw: bool) -> Path:
    capability = "opengwasdb.column-map" if raw else "opengwasdb.gwas-ssf"
    lines = [_MANIFEST_HEADER]
    for shape, (scale, method) in _MVP_SHAPES.items():
        source = _MVP / ("raw" if raw else "gwas_ssf") / f"{shape}.tsv"
        cells = [f"mvp_{shape}", str(source), f"MVP {shape}", "50000", scale, method, ""]
        lines.append("\t".join([*cells, capability, "GRCh38"]) + "\n")
    path.write_text("".join(lines), encoding="utf-8")
    return path


def _invoke(*args: str) -> Any:
    return CliRunner().invoke(app, list(args))


def _store_contents(store: Path, analyses: list[str]) -> dict[str, Any]:
    query = query_store(store)
    try:
        variants = [
            (row["alid"], row["rsid"]) for _index, row in sorted(query.variants_table().items())
        ]
        contents: dict[str, Any] = {"variants": variants}
        for analysis_id in analyses:
            result = query.analysis(analysis_id)
            contents[analysis_id] = {
                key: array_bytes(value)
                for key, value in sorted(result.items())
                if isinstance(value, np.ndarray)
            }
    finally:
        query.close()
    return contents


def _finngen_manifest(path: Path, capability: str) -> Path:
    path.write_text(
        _MANIFEST_HEADER
        + f"finngen\t{_FIXTURES / 'finngen_r13.tsv'}\tFinnGen\t500000\tlog_or\tbinary_trait"
        f"\t\t{capability}\tGRCh38\n",
        encoding="utf-8",
    )
    return path


def test_a_mapped_analysis_without_a_map_is_refused_before_building(tmp_path: Path) -> None:
    store = tmp_path / "raw.opengwasdb"

    result = _invoke(
        "build-dense-vcf", str(_mvp_manifest(tmp_path / "raw.tsv", raw=True)), str(store),
        "--admission-record", str(tmp_path / "admission"),
        "--store-id", "mvp", "--release-id", "r1",
    )

    assert result.exit_code != 0
    assert "--column-map" in str(result.exception) + result.output
    assert not store.exists()


def test_a_mapped_row_with_no_build_anywhere_is_refused_by_the_build(tmp_path: Path) -> None:
    """The build's own fallback is hg19; a `per_analysis` map must not inherit it."""
    column_map = tmp_path / "per-analysis.toml"
    column_map.write_text(
        (_MVP / "mvp-gia.toml").read_text(encoding="utf-8")
        .replace('genome_build = "GRCh38"', 'genome_build = "per_analysis"'),
        encoding="utf-8",
    )
    manifest = _mvp_manifest(tmp_path / "raw.tsv", raw=True)
    manifest.write_text(
        "\n".join(line.rsplit("\t", 1)[0] for line in manifest.read_text().splitlines()) + "\n",
        encoding="utf-8",
    )
    assert "source_assembly" not in manifest.read_text(), "the rows must declare no build"
    store = tmp_path / "raw.opengwasdb"

    result = _invoke(
        "build-dense-vcf", str(manifest), str(store),
        "--admission-record", str(tmp_path / "admission"),
        "--store-id", "mvp", "--release-id", "r1",
        "--column-map", str(column_map),
    )

    assert result.exit_code != 0
    assert "per_analysis" in str(result.exception) + result.output
    assert not store.exists()


def _finngen_map_copy(path: Path) -> Path:
    """The built-in FinnGen map's text in a file of the caller's choosing."""
    import opengwasdb.readers as readers

    text = Path(readers.__file__).parent / "column_maps" / "finngen-r13.toml"
    path.write_text(
        text.read_text(encoding="utf-8").replace('name = "finngen-r13"', 'name = "finngen-copy"'),
        encoding="utf-8",
    )
    return path


def _crashed_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, column_map: str | Path
) -> Path:
    """A checkpointed mapped Hybrid build, crashed in the joint SE fit; its store path."""
    from opengwasdb.layouts.hybrid import build as hybrid_build

    panel = tmp_path / "panel.txt"
    panel.write_text("1:13668:A:G\n1:19234:A:G\n", encoding="utf-8")
    store = tmp_path / "store.opengwasdb"
    manifest = _finngen_manifest(tmp_path / "m.tsv", "opengwasdb.column-map")

    def _explode(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("simulated crash in the joint SE fit")

    with monkeypatch.context() as patched:
        patched.setattr(hybrid_build, "_fit_joint_se", _explode)
        with pytest.raises(RuntimeError, match="simulated"):
            hybrid_build.build_hybrid_from_vcf_manifest(
                manifest, store, reference_panel=panel, store_id="f", release_id="r",
                checkpoint=True, column_map=column_map,
            )
    return store


def test_a_checkpointed_hybrid_resumes_only_with_the_map_it_started_with(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from opengwasdb.layouts.hybrid.build import resume_hybrid_build
    from opengwasdb.layouts.hybrid.checkpoint import checkpoint_dir_for

    column_map = _finngen_map_copy(tmp_path / "finngen.toml")
    store = _crashed_checkpoint(tmp_path, monkeypatch, column_map)
    column_map.write_text(column_map.read_text() + "# edited\n", encoding="utf-8")

    with pytest.raises(ValueError, match="has changed since"):
        resume_hybrid_build(checkpoint_dir_for(store))


def test_a_checkpoint_resumes_a_relative_map_path_from_another_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`./gwas-ssf` is a file, not the built-in, and stays that file on resume."""
    from opengwasdb.layouts.hybrid.build import resume_hybrid_build
    from opengwasdb.layouts.hybrid.checkpoint import checkpoint_dir_for

    started, elsewhere = tmp_path / "started", tmp_path / "elsewhere"
    started.mkdir()
    elsewhere.mkdir()
    _finngen_map_copy(started / "gwas-ssf")
    monkeypatch.chdir(started)
    store = _crashed_checkpoint(tmp_path, monkeypatch, "./gwas-ssf")
    monkeypatch.chdir(elsewhere)

    resume_hybrid_build(checkpoint_dir_for(store))

    assert _store_contents(store, ["finngen"])["variants"], "the resumed store must be built"
