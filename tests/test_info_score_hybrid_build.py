"""Hybrid build's declared-INFO filter and its recorded counts.

Stores #175/#176: a build must drop exactly the associations a declared policy
*and* a declared MAF threshold exclude, *before* Dense/Overflow routing, the
EAF/SE writes and the top-hit counts, and must record per-Analysis dispositions
in `manifest.json`'s `provenance.info_score` block. Under #176 only a usable
score strictly below a positive threshold is dropped, so rows whose score is
missing, malformed, non-finite or out of range are retained. The rows here are
hg38, so a row needs no liftover and a probe of the built store can be read back
as the source wrote it.

The filtered fixture is one Analysis whose seven associations carry a score
across the dispositions, plus one association with no effect size at all -- the
row a Source Reader drops before any INFO policy runs, which is exactly why the
builder's denominator and the resolver's `canonical_rows_*` are not the same
population.
"""

from __future__ import annotations

import gzip
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

from opengwasdb.layouts.hybrid.build import build_hybrid_from_vcf_manifest
from opengwasdb.model.info_score_policy import InfoScorePolicy, InfoScoreState
from opengwasdb.query import query_store
from opengwasdb.readers.interface import ImputationScoreDeclaration, ImputationScoreKind
from opengwasdb.store_reader.analyses import read_analyses
from opengwasdb.variants.routing import AssociationBatch

DECLARATION = ImputationScoreDeclaration(
    "quality_metric", ImputationScoreKind.IMPUTATION_INFO, "Provider Table 2 INFO"
)
FILTERED = InfoScorePolicy(0.7, DECLARATION, InfoScoreState.FILTERED)

#: On-panel hg38 sites (the Dense Component axis), A1 first so no row flips.
PANEL_ALIDS = tuple(f"1:{position}:A:C" for position in (1000, 1001, 1002, 1003, 1004, 1005))
#: Off-panel, so only a routing decision can place it.
OFF_PANEL_ALID = "1:2000:A:C"

#: `(position, beta, standard_error, declared score cell)`: one row per INFO
#: disposition, plus the two rows that must survive a 0.7 threshold (one at it,
#: so equality is exercised).
SCORED_ROWS: tuple[tuple[int, float, float, str], ...] = (
    (1000, 2.0, 0.5, "0.9"),  # kept, on-panel, z 4.0
    (1001, 1.5, 0.3, "0.7"),  # kept -- exactly at the threshold, z 5.0
    (2000, 1.0, 0.2, "0.69"),  # dropped: below threshold, off-panel
    (1002, 0.5, 0.1, "NA"),  # kept: missing, z 5.0
    (1003, 0.4, 0.1, "oops"),  # kept: malformed, z 4.0
    (1004, 0.3, 0.1, "inf"),  # kept: nonfinite, z 3.0
    (1005, 0.2, 0.1, "1.1"),  # kept: out of range (usable), z 2.0
)
#: No effect size: the Source Reader drops this row before the INFO filter ever
#: sees its (usable) score.
NO_EFFECT_ROW = (3000, "NA", "0.1", "0.9")


#: The source columns: the GWAS-SSF required fields plus the declared score.
_SSF_HEADER = (
    "chromosome\tbase_pair_location\teffect_allele\tother_allele\tbeta\tstandard_error"
    "\tquality_metric"
)


def _write_source(path: Path, rows: list[tuple]) -> Path:
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        fh.write(_SSF_HEADER + "\n")
        for position, beta, se, score in rows:
            fh.write("\t".join(["1", str(position), "A", "C", str(beta), str(se), score]) + "\n")
    return path


def _manifest(
    tmp_path: Path, source: Path, policy: str, analysis_id: str = "GCST_INFO"
) -> Path:
    """One `analyses.tsv` row; `policy` is the raw threshold cell, so `"NaN"` and
    a missing column are both expressible."""
    columns = [
        "analysis_id", "source_file", "source_reader_capability", "stored_effect_scale",
        "original_sd_method", "sample_size", "source_assembly",
    ]
    values = [
        analysis_id, str(source), "opengwasdb.gwas-ssf", "sd", "declared_standardised",
        "1000", "hg38",
    ]
    if policy != "legacy":
        columns.append("info_score_threshold")
        values.append(policy)
    if policy not in ("legacy", "NaN"):
        columns += [
            "imputation_score_column",
            "imputation_score_kind",
            "imputation_score_provenance",
        ]
        values += ["quality_metric", "imputation_info", "Provider Table 2 INFO"]
    path = tmp_path / "analyses.tsv"
    path.write_text("\t".join(columns) + "\n" + "\t".join(values) + "\n", encoding="utf-8")
    return path


def _panel(tmp_path: Path, alids: Sequence[str] = PANEL_ALIDS) -> Path:
    panel = tmp_path / "panel.txt"
    panel.write_text("\n".join(alids) + "\n", encoding="utf-8")
    return panel


def _build(
    tmp_path: Path,
    policy: str,
    *,
    rows: Sequence[tuple] | None = None,
    panel: Sequence[str] = PANEL_ALIDS,
    n_workers: int = 1,
    analysis_id: str = "GCST_INFO",
) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    source = _write_source(
        tmp_path / f"{analysis_id}.tsv.gz",
        [*SCORED_ROWS, NO_EFFECT_ROW] if rows is None else list(rows),
    )
    manifest = _manifest(tmp_path, source, policy, analysis_id)
    store = tmp_path / f"store_{policy}_{n_workers}.opengwasdb"
    build_hybrid_from_vcf_manifest(
        manifest,
        store,
        reference_panel=_panel(tmp_path, panel),
        store_id="hybrid-info-test",
        release_id="v1",
        n_workers=n_workers,
    )
    return store


def _info_analyses(store: Path) -> list[dict]:
    manifest = json.loads((store / "manifest.json").read_text(encoding="utf-8"))
    return manifest["provenance"]["info_score"]["analyses"]


def _hits(store: Path, analysis_id: str = "GCST_INFO") -> dict[str, str]:
    rows = {row["analysis_id"]: row for row in read_analyses(store / "analyses.tsv").rows}
    return rows[analysis_id]


def test_score_buffers_out_of_step_with_the_batch_fail_loudly():
    """One batch's columns hold its rows. A score column left holding an earlier
    batch would filter one batch's rows against another's mask -- the state that
    made the first version of this filter raise IndexError or keep the wrong rows
    -- so it is refused rather than routed (stores #175)."""

    def batch(scores: list[float]) -> AssociationBatch:
        return AssociationBatch(
            chromosome=["1"],
            position=[1000],
            ref=["A"],
            alt=["G"],
            z=np.array([1.0]),
            se=np.array([0.5]),
            eaf=np.array([np.nan]),
            imputation_score=np.array(scores),
            imputation_status=np.array(["usable"] * len(scores), dtype=object),
        )

    with pytest.raises(ValueError, match=r"hold \[1, 2\] row"):
        batch([0.9, 0.7])
    assert len(batch([0.9])) == 1


def test_declared_threshold_drops_rows_before_routing_and_counts_each_reason(tmp_path):
    """The green path: a 0.7 threshold keeps the two rows at or above it (the
    one exactly at it included) and every unscored row, and drops only the
    0.69 row -- so the dropped row reaches neither the dense fill, the overflow
    spill nor the top hits (stores #176).
    """
    store = _build(tmp_path, "0.7", n_workers=2)
    entries = _info_analyses(store)
    assert len(entries) == 1
    entry = entries[0]
    assert entry["analysis_id"] == "GCST_INFO"
    assert entry["info_score_state"] == "filtered"
    assert entry["info_score_threshold"] == 0.7
    # Seven associations reached the filter: the no-effect row never did.
    assert entry["associations_observed"] == len(SCORED_ROWS)
    assert entry["associations_retained"] == 6
    assert entry["associations_usable"] == 4
    assert entry["associations_below_threshold"] == 1
    assert entry["associations_missing"] == 1
    assert entry["associations_malformed"] == 1
    assert entry["associations_nonfinite"] == 1
    assert entry["associations_out_of_range"] == 1

    query = query_store(store)
    kept = query.lookup(list(PANEL_ALIDS), ["GCST_INFO"])
    # Six kept panel rows carry a cell, with the kept z values.
    assert kept["z"].size == 6
    assert sorted(round(float(value), 3) for value in kept["z"]) == [2.0, 3.0, 4.0, 4.0, 5.0, 5.0]
    # The below-threshold row was off-panel, so a filter applied after routing
    # would have left it in the Ragged Overflow.
    assert query.lookup([OFF_PANEL_ALID], ["GCST_INFO"])["z"].size == 0
    # Unscored rows are retained, each stored against its own z.
    for alid in ("1:1002:A:C", "1:1003:A:C", "1:1004:A:C", "1:1005:A:C"):
        assert query.lookup([alid], ["GCST_INFO"])["z"].size == 1, alid
    query.close()

    hits = _hits(store)
    # Four kept rows clear the 5e-4 tier; two clear 5e-6. The dropped 0.69 row
    # would have added one to neither tier, and the old semantics would have
    # dropped the four unscored/out-of-range rows below their z values.
    assert hits["n_hits_5e4"] == "4"
    assert hits["n_hits_5e6"] == "2"


