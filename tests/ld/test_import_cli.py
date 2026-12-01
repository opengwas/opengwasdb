"""Published LD import through the CLI, existing validator and reader (opengwas/ogld#93)."""

import io
import json
import urllib.request
from pathlib import Path

import numpy as np
import pytest
from import_cli_args import FIXTURE, required_import_args
from ogquery.ld.store import StoreReader

import opengwasdb.ld
from opengwasdb.ld.build.importing import run
from opengwasdb.ld.cli import main
from opengwasdb.ld.format import REQUIRED_KEYS


def import_args(out: Path, work: Path) -> list[str]:
    return [
        *required_import_args(out, work),
        "--ledger",
        str(FIXTURE / "ledger.json"),
        "--parts",
        str(FIXTURE),
    ]


@pytest.mark.parametrize(
    "alias",
    ["direct", "supplied-symlink", "cache-symlink", "parts-inside-cache", "cache-inside-parts"],
)
def test_cli_refuses_parts_and_download_cache_that_overlap(
    tmp_path, capsys, monkeypatch, alias: str
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    cache = work / "parts"
    supplied = tmp_path / "supplied"
    if alias == "direct":
        cache.mkdir()
        supplied = cache
    elif alias == "supplied-symlink":
        cache.mkdir()
        supplied.symlink_to(cache, target_is_directory=True)
    elif alias == "cache-symlink":
        supplied.mkdir()
        cache.symlink_to(supplied, target_is_directory=True)
    elif alias == "parts-inside-cache":
        supplied = cache / "supplied"
        supplied.mkdir(parents=True)
    else:
        supplied = work

    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda url, *, timeout: io.BytesIO((FIXTURE / url.rsplit("/", 1)[-1]).read_bytes()),
    )
    args = import_args(tmp_path / "import.store", work)
    args[args.index("--parts") + 1] = str(supplied)
    assert main(args) == 2
    refusal = capsys.readouterr().err
    assert str(supplied) in refusal
    assert str(cache) in refusal
    assert not (cache / ".sha256").exists()


@pytest.fixture(scope="module")
def joined_store(tmp_path_factory):
    root = tmp_path_factory.mktemp("literal-joined-import")
    out = root / "import.store"
    assert main(import_args(out, root / "work")) == 0
    return out


def test_joined_chromosome_two_has_literal_signed_codes(joined_store) -> None:
    # r for ALT as published (#462): part-1's correlations 1/4, 1/2 and -1/2 unchanged. A 0.2.0
    # import keyed the middle variant `2:2:A:G` (A1 = A, its ALT) and negated the other two (A1 =
    # A, their REF), giving -1/4, 1/2 and 1/2.
    with opengwasdb.ld.open(joined_store) as store:
        result = store.matrix(["2:1:A:C", "2:2:G:A", "2:4000001:A:G"])
        np.testing.assert_array_equal(
            result.r * 2047,
            [[2047, 512, 1024], [512, 2047, -1024], [1024, -1024, 2047]],
        )


def test_joined_cross_chromosome_pairs_are_not_measured(joined_store) -> None:
    with opengwasdb.ld.open(joined_store) as store:
        result = store.matrix(["1:1:A:C", "2:2:G:A"])
        np.testing.assert_array_equal(result.r, [[1, np.nan], [np.nan, 1]])
        np.testing.assert_array_equal(
            result.kinds(), [["stored", "not_measured"], ["not_measured", "stored"]]
        )


def test_joined_alid_lookups_name_literal_global_rows_on_both_chromosomes(joined_store) -> None:
    with StoreReader.open(joined_store) as reader:
        rows = reader.rows_of(["2:4000001:A:G", "1:1:A:C", "2:1:A:C", "1:4000001:A:G", "2:99:A:C"])
        np.testing.assert_array_equal(rows, [5, 0, 3, 2, -1])
        np.testing.assert_array_equal(
            reader.alids_of(np.array([0, 3, 5])), ["1:1:A:C", "2:1:A:C", "2:4000001:A:G"]
        )


def test_joined_component_counts_are_literal_sums(joined_store) -> None:
    with opengwasdb.ld.open(joined_store) as store:
        # Per chromosome: one Near Band pair, two far candidates/pairs, six directed partners.
        assert store.provenance["counts"] == {
            "near_pairs": 2,
            "far_candidates": 4,
            "far_pairs": 4,
            "partner_entries": 12,
            "cpras_left_out": 0,
        }


def test_cli_delete_preserves_supplied_parts_and_deletes_only_downloads(
    tmp_path, monkeypatch, capsys
) -> None:
    work = tmp_path / "work"
    cache = work / "parts"
    cache.mkdir(parents=True)
    supplied = tmp_path / "supplied"
    supplied.mkdir()
    original = (FIXTURE / "part-0").read_bytes()
    (supplied / "part-0").write_bytes(original)
    (cache / "part-0").write_bytes(original)
    fetches = []

    def fetch(url):
        name = url.rsplit("/", 1)[-1]
        fetches.append(name)
        return io.BytesIO((FIXTURE / name).read_bytes())

    monkeypatch.setattr(run, "PinnedHttps", lambda: fetch)
    args = import_args(tmp_path / "import.store", work)
    args[args.index("--parts") + 1] = str(supplied)
    assert main([*args, "--delete-parts"]) == 0
    assert fetches == ["part-1"]
    assert (supplied / "part-0").read_bytes() == original
    assert (cache / "part-0").read_bytes() == original
    assert not (cache / "part-1").exists()
    assert not (supplied / "part-1").exists()
    assert json.loads((cache / ".sha256/part-0.json").read_text())["downloaded"] is False
    assert json.loads((cache / ".sha256/part-1.json").read_text())["downloaded"] is True
    assert "kept 1 unowned part" in capsys.readouterr().out


def test_cli_import_writes_literal_signed_codes_and_complete_provenance(tmp_path, capsys) -> None:
    out = tmp_path / "import.store"
    assert main(import_args(out, tmp_path / "work")) == 0
    assert main(["validate", str(out)]) == 0
    with opengwasdb.ld.open(out) as store:
        assert store.provenance["n_variants"] == 6
        # part-0's correlations 1/2, -1/2 and 1/4, for ALT as published (#462).
        got = store.matrix(["1:1:A:C", "1:2:G:A", "1:4000001:A:G"]).r
        np.testing.assert_array_equal(
            got * 2047, [[2047, 1024, -1024], [1024, 2047, 512], [-1024, 512, 2047]]
        )
        record = store.provenance
    assert record["format_version"] == "0.3.0"
    for dotted in REQUIRED_KEYS:
        if dotted == "counts.alids_left_out":
            continue  # a CPRA store counts `cpras_left_out` in its place (ld-store §7)
        value = record
        for key in dotted.split("."):
            value = value[key]
    source = json.loads(record["source"]["description"])
    assert source["producer_commit"] == "ca9a04cd4c95ebcd6eb92b2096281508b8becf86"
    assert source["far_bp_by_chromosome"] == {"1": 10_000_000, "2": 10_000_000}
    assert source["transformation"] == (
        "r_ij = C_ij / sqrt(C_ii * C_jj); signed for ALT, the source's ALT"
    )
    assert source["url"].startswith("https://pan-ukb")
    # metadata, TSV, chain, the Byte Genome's sidecar and two parts
    assert len(record["source"]["sha256"]) == 6
    assert record["far_code_floor"] == 65
    assert record["t_far"] == record["t_partner"] == 0.001
    assert "ok  " in capsys.readouterr().out


def test_download_workers_reach_ensure_all(tmp_path, monkeypatch) -> None:
    workers = []
    ensure_all = run.Parts.ensure_all

    def spy(self, names, count=8):
        workers.append(count)
        return ensure_all(self, names, count)

    monkeypatch.setattr(run.Parts, "ensure_all", spy)
    work = tmp_path / "work"
    assert main([*import_args(tmp_path / "a.store", work), "--download-workers", "3"]) == 0
    assert set(workers) == {3}


def test_download_workers_default_to_eight(tmp_path, monkeypatch) -> None:
    workers = []
    ensure_all = run.Parts.ensure_all
    monkeypatch.setattr(
        run.Parts,
        "ensure_all",
        lambda self, names, count=8: workers.append(count) or ensure_all(self, names, count),
    )
    assert main([*import_args(tmp_path / "a.store", tmp_path / "work")]) == 0
    assert set(workers) == {8}


@pytest.mark.parametrize("value", ["0", "-1", "x"])
def test_download_workers_below_one_are_refused(tmp_path, capsys, value) -> None:
    with pytest.raises(SystemExit):
        main([*import_args(tmp_path / "a.store", tmp_path / "work"), "--download-workers", value])
    assert "--download-workers" in capsys.readouterr().err
