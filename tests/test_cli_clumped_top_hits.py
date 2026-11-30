"""Clumped Top-Hit Query output at the CLI/Store Reader boundary (issue #419)."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from typer.testing import CliRunner

import opengwasdb.cli.main as cli
from opengwasdb.store_reader.associations import Associations


def test_clumped_json_reports_the_shared_lead_index_and_absence(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    associations = Associations.from_decoded(
        np.array([4, 8, 12], dtype=np.int32),
        2,
        z=np.array([7.0, 6.0, 5.5], dtype=np.float32),
        se=np.full(3, 0.25, dtype=np.float32),
    )
    identity = {
        "name": "test-eur", "kind": "ld_store", "format_version": "0.3.0",
        "samples_sha256": None, "provenance_sha256": "a" * 64, "r2": 0.25, "kb": 10_000.0,
    }
    ld_store = SimpleNamespace(**identity)

    def top_hits(
        *, analysis_id: str, clump: bool, limit: int, threshold: float,
        clump_options: object,
    ) -> SimpleNamespace:
        assert (analysis_id, clump, limit, threshold) == ("a3", True, 2, 5e-8)
        assert clump_options is None
        return SimpleNamespace(
            associations=associations,
            lead_variant_index=np.array([4, 4, -1]),
            r=np.array([1.0, -0.5, np.nan]),
            clump_status=("lead", "member", "absent"),
            source=("stored", "stored", "stored"),
            ld_store=(ld_store, ld_store, None),
        )

    monkeypatch.setattr(cli, "query_store", lambda _: SimpleNamespace(top_hits=top_hits))
    result = CliRunner().invoke(
        cli.app,
        ["query-top-hits", str(tmp_path), "--analysis-id", "a3", "--clump", "--limit", "2",
         "--format", "json"],
    )
    assert result.exit_code == 0, result.output
    rows = json.loads(result.stdout)
    assert [row["variant_index"] for row in rows] == [4, 8, 12]
    assert [row["analysis_index"] for row in rows] == [2, 2, 2]
    assert [row["lead_variant_index"] for row in rows] == [4, 4, None]
    assert [row["r"] for row in rows] == [1.0, -0.5, None]
    assert [row["clump_status"] for row in rows] == ["lead", "member", "absent"]
    assert [row["source"] for row in rows] == ["stored", "stored", "stored"]
    assert [row["ld_store"] for row in rows] == [identity, identity, None]


@pytest.mark.parametrize(("version", "identity"), [
    ("0.3.0", {"alid": "1:90:G:A", "effect_allele": "G", "other_allele": "A"}),
    ("0.4.0", {"ref": "A", "alt": "G", "cpra": "1:90:A:G"}),
])
def test_clumped_tsv_identifies_a_hit_and_its_lead(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, version: str, identity: dict[str, str]
) -> None:
    associations = Associations.from_decoded(
        np.array([8], dtype=np.int32), 2, z=np.array([6.0]), se=np.array([0.25])
    )

    def resolve(result: Associations, *, include_variant_info: bool) -> list[dict[str, object]]:
        assert result is associations
        assert include_variant_info
        return [{
            "analysis_id": "a3", "analysis_label": "Test Analysis", "rsid": "rs8",
            "chromosome": "1", "position": 90, **identity, "z": 6.0, "se": 0.25,
            "beta": 1.5, "pval": 1.973e-9, "log10_p": -8.705, "eaf": ".",
            "association_status": "observed",
        }]

    clumped = SimpleNamespace(
        associations=associations, lead_variant_index=np.array([4]), r=np.array([-0.5]),
        clump_status=("member",), source=("computed",), ld_store=(None,),
    )
    monkeypatch.setattr(cli, "query_store", lambda _: SimpleNamespace(
        top_hits=lambda **_: clumped, resolve=resolve,
        store=SimpleNamespace(manifest=SimpleNamespace(format_version=version)),
    ))
    result = CliRunner().invoke(cli.app, ["query-top-hits", str(tmp_path), "--clump",
                                         "--variant-info"])
    assert result.exit_code == 0, result.output
    reader = csv.DictReader(io.StringIO(result.stdout), delimiter="\t")
    assert reader.fieldnames is not None
    assert reader.fieldnames[5:8] == list(identity)
    row, = reader
    assert {key: row[key] for key in identity} == identity
    assert {key: row[key] for key in (
        "analysis_id", "rsid", "variant_index", "lead_variant_index", "r", "clump_status",
        "source", "ld_store",
    )} == {
        "analysis_id": "a3", "rsid": "rs8", "variant_index": "8", "lead_variant_index": "4",
        "r": "-0.5", "clump_status": "member", "source": "computed", "ld_store": ".",
    }


@pytest.mark.parametrize(("option", "value"), [
    ("--ld-store", "ld.zarr"),
    ("--default-ld-store", "EUR=ld.zarr"),
    ("--ld-store-y", "EUR=y.zarr"),
    ("--ld-store-mt", "EUR=mt.zarr"),
    ("--r2", "0"),
    ("--kb", "0"),
])
def test_clump_options_require_clumping(tmp_path: Path, option: str, value: str) -> None:
    result = CliRunner().invoke(cli.app, ["query-top-hits", str(tmp_path), option, value])
    assert result.exit_code == 2, result.output
    assert "requires --clump" in result.output, result.output


@pytest.mark.parametrize(("analysis_id", "explicit"), [
    pytest.param(None, False, id="unscoped"),
    pytest.param("a1", False, id="scoped-default"),
    pytest.param("a1", True, id="scoped-explicit"),
])
def test_clumped_query_opens_only_locations_for_its_analyses(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, analysis_id: str | None, explicit: bool,
) -> None:
    from ogquery.clumped_top_hits import ClumpedTopHits, TopHitClumpOptions

    location = Path(__file__).parent / "ld/data/test-panel/store"
    assert location.is_dir()
    unused = tmp_path / "unused"
    analyses = {
        0: {"analysis_id": "a1", "assigned_ancestry": " EUR "},
        1: {"analysis_id": "a2", "assigned_ancestry": "AFR"},
    }

    def top_hits(*, clump_options: TopHitClumpOptions, **scope: object) -> ClumpedTopHits:
        ancestries = {"EUR", "AFR"} if analysis_id is None else {"EUR"}
        assert scope["analysis_id"] == analysis_id
        assert (clump_options.ld_store is not None) == explicit
        assert set(clump_options.ld_stores) == (set() if explicit else ancestries)
        assert set(clump_options.ld_stores_y) == ancestries
        assert set(clump_options.ld_stores_mt) == ancestries
        assert (clump_options.r2, clump_options.kb) == (0.5, 5000)
        assert all(
            store.provenance["panel"]["id"]
            for stores in (clump_options.ld_stores_y, clump_options.ld_stores_mt)
            for store in stores.values()
        )
        empty = np.empty(0)
        return ClumpedTopHits(Associations.empty(), empty, empty, empty, empty, ())

    query = SimpleNamespace(top_hits=top_hits, analyses_table=lambda: analyses)
    monkeypatch.setattr(cli, "query_store", lambda _: query)
    primary = unused if explicit else location
    afr = location if analysis_id is None else unused
    scope = [] if analysis_id is None else ["--analysis-id", analysis_id]
    override = ["--ld-store", str(location)] if explicit else []
    result = CliRunner().invoke(cli.app, [
        "query-top-hits", str(tmp_path), "--clump", "--format", "json",
        *scope, *override,
        "--default-ld-store", f"EUR={primary}", "--default-ld-store", f"AFR={afr}",
        "--default-ld-store", f"EAS={unused}",
        "--ld-store-y", f"EUR={location}", "--ld-store-y", f"AFR={afr}",
        "--ld-store-y", f"EAS={unused}",
        "--ld-store-mt", f"EUR={location}", "--ld-store-mt", f"AFR={afr}",
        "--ld-store-mt", f"EAS={unused}",
        "--r2", "0.5", "--kb", "5000",
    ])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == []


def test_unknown_analysis_takes_precedence_over_an_unusable_ld_store(
    dense_fixture_store: Path, tmp_path: Path,
) -> None:
    from opengwasdb.store_reader.analyses import UnknownAnalysisError

    result = CliRunner().invoke(cli.app, [
        "query-top-hits", str(dense_fixture_store), "--analysis-id", "unknown", "--clump",
        "--ld-store", str(tmp_path / "unused"), "--format", "json",
    ])
    assert result.exit_code == 1
    assert result.stdout == ""
    assert result.stderr == f"{UnknownAnalysisError('unknown')}\n"


def test_clumped_query_prints_the_original_cpra_mismatch_on_stderr(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    from ogquery.format import CpraNormalFormMismatch

    diagnostic = "fixture Store and LD Store name different CPRA reference sequences"

    def top_hits(**_: object) -> None:
        raise CpraNormalFormMismatch(diagnostic)

    monkeypatch.setattr(cli, "query_store", lambda _: SimpleNamespace(top_hits=top_hits))
    result = CliRunner().invoke(cli.app, [
        "query-top-hits", str(tmp_path), "--clump", "--format", "json",
    ])
    assert result.exit_code == 1
    assert result.stdout == ""
    assert result.stderr == f"{diagnostic}\n"
