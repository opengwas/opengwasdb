"""Tests for scripts/migrate_store_to_analyses_tsv.py (issue #24).

There is no old-layout fixture builder left in the codebase (issue #22 removed
the SQLite `analyses` table and the `ancestry.tsv` sidecar from every build
path) -- so these tests build a store the current way, then hand-revert it to
the pre-#22 layout the migration script targets.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import sqlite3
from pathlib import Path

import pytest
from format_0_2_3 import follow_stamp

from opengwasdb.store_reader.analyses import read_analyses
from opengwasdb.validation import validate_store

_SCRIPT_PATH = (
    Path(__file__).resolve().parent.parent / "scripts" / "migrate_store_to_analyses_tsv.py"
)
_spec = importlib.util.spec_from_file_location("migrate_store_to_analyses_tsv", _SCRIPT_PATH)
assert _spec is not None and _spec.loader is not None
migrate_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(migrate_module)

_OLD_SIDECAR_FIELDS = ["trait_id", "assigned_ancestry", "completed_against"]


def _stamp_before_0_2_3(store_path: Path) -> None:
    """Every old layout predates format 0.2.3, so the reverted fixture is stamped
    0.2.2: migration cannot know how many associations such a release left out for
    an SE above 65,504, and leaves `n_missing_se_out_of_range` blank -- unknown,
    which a release before 0.2.3 may say, and never 0 (issue #338)."""
    manifest_path = store_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_path.write_text(json.dumps({**manifest, "format_version": "0.2.2"}), encoding="utf-8")
    follow_stamp(store_path)


def _revert_to_old_layout(store_path: Path, ancestry: dict[str, str] | None = None) -> None:
    """Convert a freshly-built (post-#22) store back into the pre-#22 layout:
    a SQLite `analyses` table instead of `analyses.tsv`, and (optionally) an
    `ancestry.tsv` + `ancestry_provenance.json` sidecar pair."""
    _stamp_before_0_2_3(store_path)
    table = read_analyses(store_path / "analyses.tsv")
    (store_path / "analyses.tsv").unlink()
    (store_path / "overview.html").unlink()

    connection = sqlite3.connect(store_path / "index.sqlite")
    try:
        connection.execute(
            """
            CREATE TABLE analyses (
                analysis_index INTEGER PRIMARY KEY,
                analysis_id TEXT NOT NULL UNIQUE,
                phenotype_id TEXT,
                phenotype_label TEXT,
                analysis_label TEXT,
                stored_effect_scale TEXT NOT NULL
            )
            """
        )
        # phenotype_id/phenotype_label aren't columns of a current build's
        # analyses.tsv (retired, ADR 0034) -- synthesise plausible pre-#22
        # values here rather than sourcing them from `table.rows`, since the
        # point of this fixture is a historical layout the current builder no
        # longer produces.
        connection.executemany(
            "INSERT INTO analyses(analysis_index, analysis_id, phenotype_id, "
            "phenotype_label, analysis_label, stored_effect_scale) VALUES (?, ?, ?, ?, ?, ?)",
            [
                (
                    int(row["analysis_index"]), row["analysis_id"],
                    f"p_{row['analysis_id']}", row["analysis_label"] or None,
                    row["analysis_label"] or None, row["stored_effect_scale"],
                )
                for row in table.rows
            ],
        )
        connection.commit()
    finally:
        connection.close()

    if ancestry:
        sidecar = store_path / "ancestry.tsv"
        with open(sidecar, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=_OLD_SIDECAR_FIELDS, delimiter="\t")
            writer.writeheader()
            for analysis_id, assigned in ancestry.items():
                writer.writerow(
                    {
                        "trait_id": analysis_id,
                        "assigned_ancestry": assigned,
                        "completed_against": "",
                    }
                )
        (store_path / "ancestry_provenance.json").write_text(
            json.dumps(
                {
                    "catalogue_version": "cat-v1",
                    "subset_filter": "assigned_ancestry == EUR",
                    "ancestry_reference_version": "prive2022-hg38",
                    "n_analyses": len(ancestry),
                },
                indent=2, sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )


def test_migrate_translates_legacy_sd_units_to_current_vocabulary(dense_store_path):
    # Pre-issue-#16 stores (and every real UKB-B production store) were built
    # when StoredEffectScale's SD member was still spelled "sd_units"; issue
    # #16 renamed it to "sd" without a migration path. A store carrying the
    # old spelling must not fail validation after migration -- the value is a
    # known historical rename, not something migrate_store has to guess.
    _revert_to_old_layout(dense_store_path)
    connection = sqlite3.connect(dense_store_path / "index.sqlite")
    try:
        connection.execute(
            "UPDATE analyses SET stored_effect_scale = 'sd_units' WHERE analysis_id = 'a1'"
        )
        connection.commit()
    finally:
        connection.close()

    migrate_module.migrate_store(dense_store_path)

    rows = {r["analysis_id"]: r for r in read_analyses(dense_store_path / "analyses.tsv").rows}
    assert rows["a1"]["stored_effect_scale"] == "sd"
    assert rows["a2"]["stored_effect_scale"] == "log_or"  # untouched -- already current vocabulary

    # a1 is now `sd` over the migration's `unavailable` method, which the SD rule fails.
    result = validate_store(dense_store_path)
    assert result.failed() == {"analyses.sd_scale_standardised"}, result.errors


def test_migrate_analyses_tsv_in_place_raises_when_already_migrated(dense_store_path):
    with pytest.raises(ValueError, match="already migrated"):
        migrate_module.migrate_analyses_tsv_in_place(dense_store_path)
