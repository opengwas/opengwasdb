"""The Top-Hit Index: its cutoff, its structural rules, what `top_hits` answers from it on
each layout (#53, #483), and `n_hits_*` against its tiers -- the rule
`analyses.top_hit_counts` and the repair `opengwasdb recount-top-hits` (#509).

The owner's decision (24 Nov): a Dense release answers from its stored tiers and never
scans its grid (a scan on OGS-00016 is hours); a Hybrid answers from its stored tiers too,
because its Dense Component cannot scan; a Ragged release scans an unstored threshold,
which is cheap on sparse data. Since #584 a Dense or Hybrid release answers any threshold
at or below its loosest stored tier, from the tightest tier that covers it, cut there.

The oracle is a brute-force filter of each Analysis's own associations, computed once
per release: a stored tier, and a Ragged scan, must answer exactly its rows, in genomic
order, for all Analyses, each Analysis, a `limit`, and `observed_only`.

A stale count is planted by rewriting one Analysis's `n_hits_5e8` in place, as a release
published before #509's fix holds one.
"""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import numpy as np
import plane_edits
import pytest
import zarr
from typer.testing import CliRunner

from opengwasdb import top_hits
from opengwasdb.cli.main import app
from opengwasdb.layouts.dense.top_hits import build_top_hit_indexes
from opengwasdb.model.analyses import write_analysis_columns
from opengwasdb.query import query_store
from opengwasdb.store import arrays as store_arrays
from opengwasdb.store.top_hit_counts import recount_top_hits
from opengwasdb.store_reader import top_hits as reader_top_hits
from opengwasdb.store_reader.analyses import read_analyses
from opengwasdb.store_reader.encoding.planes import DenseZPlane
from opengwasdb.store_reader.manifest import StoreManifest
from opengwasdb.store_reader.stats import z_critical
from opengwasdb.validation import validate_store

#: One Reference-Completed release per layout.
RELEASES = ["dense_completed", "ragged_completed", "hybrid_completed"]
STORED = 5e-4
#: A threshold no tier holds: a Ragged release scans it, and its imputed rows reach it.
UNSTORED = 0.2
RULE = "analyses.top_hit_counts"


def test_z_critical_is_the_two_sided_normal_cutoff():
    assert z_critical(5e-8) == pytest.approx(5.4513, abs=1e-4)
    assert math.erfc(z_critical(5e-6) / math.sqrt(2)) == pytest.approx(5e-6)


def test_the_structural_rules_name_what_is_wrong(tmp_path):
    columns = {
        "variant_index": np.array([40, 10, 30, 20, 5, 7], dtype=np.int32),
        "analysis_index": np.array([2, 0, 2, 0, 1, 2], dtype=np.int32),
        "z": np.array([6.0, -7.0, 5.0, 4.0, 9.0, -3.6], dtype=np.float32),
        "se": np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6], dtype=np.float32),
        "imputed": np.array([0, 0, 1, 0, 0, 1], dtype=np.uint8),
    }
    writable = store_arrays.open_group_for_write(tmp_path / "data.zarr", "a")
    top_hits.write_index(writable, columns, (5e-8, 5e-6, 5e-4), n_analyses=3)
    group = store_arrays.open_group(tmp_path / "data.zarr")["top_hits/p_5e_04"]
    arrays = reader_top_hits.tier_arrays(group)
    assert top_hits.structural_problem(arrays, group, 3, expects_imputed=True) is None

    swapped = dict(arrays, rows=arrays["rows"][::-1].copy())
    assert "non-genomic" in str(top_hits.structural_problem(swapped, group, 3, True))
    short = dict(arrays, offsets=arrays["offsets"][:-1])
    assert "invalid analysis offsets" in str(top_hits.structural_problem(short, group, 3, True))
    no_imputed = dict(arrays, imputed_values=None)
    assert "missing imputed" in str(top_hits.structural_problem(no_imputed, group, 3, True))


def _key(result) -> list[tuple]:
    return list(
        zip(
            result.analysis_index.tolist(),
            result.variant_index.tolist(),
            result.z.tolist(),
            result.status.tolist(),
            strict=True,
        )
    )


@pytest.fixture(scope="module")
def releases(digest_releases, tmp_path_factory):
    """The completed releases, the Dense one copied with one imputed cell made a
    decisive top hit (z = 8) and its index rebuilt: the shared fixture's imputed
    cells are all low-|z|, so no stored tier would hold a row for `observed_only`
    to drop."""
    dense = shutil.copytree(
        digest_releases["dense_completed"], tmp_path_factory.mktemp("hit") / "dense"
    )
    root = zarr.open_group(str(dense / "data.zarr"), mode="r+", zarr_format=3)
    rows, cols = np.where(np.asarray(root["imputed"][:], dtype=bool))
    plane_edits.patch(root, StoreManifest.load(dense).encoding, DenseZPlane,
                      rows[:1], cols[:1], np.array([8.0], dtype=np.float32))
    build_top_hit_indexes(dense)
    return {**{name: digest_releases[name] for name in RELEASES}, "dense_completed": dense}


@pytest.fixture(scope="module")
def oracle(releases):
    """Every association of every Analysis, once per release and `observed_only`."""
    everything = {}
    for name in RELEASES:
        with query_store(releases[name]) as q:
            ids = [row["analysis_id"] for _, row in sorted(q.analyses_table().items())]
            for observed in (False, True):
                everything[name, observed] = {
                    aid: _key(q.analysis(aid, observed_only=observed)) for aid in ids
                }
    return everything


def _expected(oracle, name, threshold, *, analysis_id=None, observed_only=False, limit=None):
    """The rows of the Analysis (or all) with |z| above the cutoff, in genomic order."""
    cutoff = z_critical(threshold)
    per_analysis = oracle[name, observed_only]
    ids = [analysis_id] if analysis_id else list(per_analysis)
    rows = [r for aid in ids for r in per_analysis[aid] if abs(r[2]) >= cutoff]
    return sorted(rows, key=lambda r: (r[0], r[1]))[:limit]


def _asked(q, oracle, name, threshold):
    """`top_hits` at `threshold` against the oracle: all, each Analysis, `limit`."""
    for observed in (False, True):
        want = _expected(oracle, name, threshold, observed_only=observed)
        assert _key(q.top_hits(threshold=threshold, observed_only=observed)) == want
        for limit in (1, 3):
            got = q.top_hits(threshold=threshold, limit=limit, observed_only=observed)
            assert _key(got) == want[:limit]
        for aid in oracle[name, False]:
            one = _expected(oracle, name, threshold, analysis_id=aid, observed_only=observed)
            got = q.top_hits(analysis_id=aid, threshold=threshold, observed_only=observed)
            assert _key(got) == one


def _drops_an_imputed_hit(oracle, name, threshold) -> bool:
    everything = _expected(oracle, name, threshold)
    return len(_expected(oracle, name, threshold, observed_only=True)) < len(everything)


@pytest.mark.parametrize("name", RELEASES)
def test_a_stored_tier_equals_the_brute_force_answer(releases, oracle, name):
    assert _expected(oracle, name, STORED), "a fixture asserted meaningful"
    with query_store(releases[name]) as q:
        _asked(q, oracle, name, STORED)
        if name == "dense_completed":
            assert _drops_an_imputed_hit(oracle, name, STORED), "a stored imputed hit"
        if name == "ragged_completed":
            assert _drops_an_imputed_hit(oracle, name, UNSTORED), "a scanned imputed hit"
            _asked(q, oracle, name, UNSTORED)


def test_the_cli_refuses_an_unstored_threshold_on_a_dense_release(digest_releases):
    ran = CliRunner().invoke(
        app, ["query-top-hits", str(digest_releases["dense_observed"]), "--threshold", "0.2"]
    )
    assert ran.exit_code == 1
    assert "not a stored top-hit tier" in ran.output
    assert "5e-08, 5e-06, 0.0005" in ran.output


# ── n_hits_* against the tiers (#509) ─────────────────────────────────────────


def _copy(digest_releases: dict[str, Path], name: str, tmp_path: Path) -> Path:
    return Path(shutil.copytree(digest_releases[name], tmp_path / name))


def _plant_stale(table: Path, column: str = "n_hits_5e8") -> str:
    """Add one to the first Analysis's `column`; return its `analysis_id`."""
    rows = read_analyses(table).rows
    values = [row[column] for row in rows]
    values[0] = str(int(values[0]) + 1)
    write_analysis_columns(table, {column: values})
    return rows[0]["analysis_id"]


def _rule_findings(release: Path) -> list:
    return [f for f in validate_store(release, rules={RULE}).findings if f.rule == RULE]


def _swap_first_two_rows(table: Path) -> None:
    """Reorder `table`'s first two data rows, whole: a permuted table, as written."""
    header, first, second, *rest = table.read_text(encoding="utf-8").splitlines(keepends=True)
    table.write_text("".join([header, second, first, *rest]), encoding="utf-8")


def test_a_permuted_stale_table_is_repaired_in_its_own_row_order(digest_releases, tmp_path):
    """The rule matches rows by `analysis_index`, so the command does too: a table whose
    rows are out of order is recounted, not refused, and keeps its order."""
    release = _copy(digest_releases, "dense_observed", tmp_path)
    table = release / "analyses.tsv"
    _swap_first_two_rows(table)
    order = [row["analysis_id"] for row in read_analyses(table).rows]
    assert [row["analysis_index"] for row in read_analyses(table).rows][:2] == ["1", "0"]
    assert _rule_findings(release) == [], "a permuted table counts its tiers"
    analysis = _plant_stale(table)
    assert _rule_findings(release), "the planted count is stale"

    run = recount_top_hits(release)

    assert [t.n_analyses_changed for t in run.tables] == [1]
    assert [row["analysis_id"] for row in read_analyses(table).rows] == order
    assert analysis == order[0]
    assert _rule_findings(release) == []


def test_the_cli_prints_what_changed_and_refuses_with_exit_1(digest_releases, tmp_path):
    release = _copy(digest_releases, "hybrid_completed", tmp_path)
    _plant_stale(release / "analyses.tsv")
    runner = CliRunner()

    done = runner.invoke(app, ["recount-top-hits", str(release)])

    assert done.exit_code == 0, done.output
    payload = json.loads(done.output)
    assert payload["tables"][0]["changed"]["n_hits_5e8"] == 1
    assert payload["written"] == [str(release / "analyses.tsv")]
    shutil.rmtree(release / "data.zarr" / "top_hits")
    refused = runner.invoke(app, ["recount-top-hits", str(release)])
    assert refused.exit_code == 1 and "has no Top-Hit Index" in refused.output
