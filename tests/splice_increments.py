"""Increments of `splice_releases`' release, for `splice-release --add` (#522, ADR 0112 §3).

Each is built as a registry builds one: `build-hybrid --increment-of SOURCE` from VCF rows,
with the release's reference panel, its Assigned Ancestries recorded, then completed
against the release's own LD panel. The Analyses:

- `f`: the panel's rows at a z of its own and EAFs near the release's, plus `I_ONLY`:
  off-panel variants no SOURCE Analysis observes, one of which sorts between two of
  `E_ONLY`'s (ADR 0112 §8a "an off-panel variant that only I observes");
- `g`: the release's off-panel rows only, so it has no Dense observation: an
  Overflow-only Analysis, with Rho's `overflow_only` record (§4);
- `a`: a new version of SOURCE's `a`, for a replace (`--drop a --add`), whose z differs
  from SOURCE's at every row, so an answer from the old `a` is told from the new.

Every row carries an EAF; every `OUTLIER_EVERY`th row of `f` an outlier z beyond the
`int16_fixed` range and an EAF far from the release's, so the new cells reach both
exception tables. `NAMED` rows carry an rsID in `f`'s source, where the release names
nothing: a new variant's name is the Increment's, and a SOURCE blank stays blank (§7).
`FLIPPED` reports every EAF against the other allele, for D1's refusal.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from contextlib import closing
from pathlib import Path
from typing import Any

import numpy as np
from clump_stores import Row, _block_ld, panel_rows, set_ancestry
from splice_releases import E_ONLY, OUTLIER_EVERY, SeOf, _eaf, cell

from opengwasdb.completion.ld_panel import PanelSource
from opengwasdb.completion.options import CompletionOptions
from opengwasdb.layouts.hybrid.build import build_hybrid_from_vcf_manifest
from opengwasdb.layouts.hybrid.complete import complete_hybrid_store
from opengwasdb.query import query_store

#: Off-panel variants only the Increment observes. The first sorts between E_ONLY's
#: first two (chromosome 21, 14000171 < 20000000 < 30000001).
I_ONLY = (
    Row("21", 20000000, "C", "G", 7.0),
    Row("22", 20450123, "A", "T", -6.4),
)

#: Each added Analysis's Assigned Ancestry.
ANCESTRY = {"f": "EUR", "g": "EUR", "a": "EUR", "h": "EUR"}

#: rsIDs `f`'s source gives: one new variant's, and one of a panel row the release
#: holds unnamed.
NAMED = {I_ONLY[0].alid: "rs900000001", panel_rows()[10].alid: "rs900000002"}

#: An Analysis whose source reports each EAF against the other allele.
FLIPPED = "h"


def _snvs() -> list[Row]:
    return [r for r in panel_rows() if len(r.ref) == len(r.alt) == 1]


def off_panel_rows() -> list[Row]:
    """The panel's rows the release's reference panel left out, less the LD panel's (whose
    rows completion adds to the Dense Component, folding what is observed there onto it):
    rows that stay in the Overflow."""
    on = {r.alid for r in _snvs()[::2]} | set(_block_ld()[0])
    return [r for r in panel_rows() if r.alid not in on]


def _sorted(rows: list[Row]) -> list[Row]:
    return sorted(rows, key=lambda row: (int(row.chrom), row.pos, row.alid))


def increment_rows() -> dict[str, list[Row]]:
    """Each added Analysis's rows (module docstring)."""
    return {
        "f": _sorted([Row(r.chrom, r.pos, r.ref, r.alt, 0.9 * r.z) for r in panel_rows()]
                     + list(I_ONLY)),
        "g": _sorted([Row(r.chrom, r.pos, r.ref, r.alt, 0.8 * r.z) for r in off_panel_rows()]
                     + list(I_ONLY)),
        "a": [Row(r.chrom, r.pos, r.ref, r.alt, -0.5 * r.z) for r in panel_rows()],
    }


def _cell(analysis_id: str, i: int, row: Row, se: SeOf | None = None,
          without_eaf: frozenset[str] = frozenset()) -> str:
    """One row's values: `f`'s outliers, `FLIPPED`'s EAFs against the other allele, an SE
    of `se`'s where given, and no EAF for an Analysis in `without_eaf`."""
    eaf = _eaf(analysis_id, row.pos)
    eaf = float("nan") if analysis_id in without_eaf else (
        round(1 - eaf, 4) if analysis_id == FLIPPED else eaf)
    return cell(analysis_id, i, row, eaf, se,
                outlier=analysis_id == "f" and i % OUTLIER_EVERY == 0)


def _id(analysis_id: str, row: Row, names: Mapping[tuple[str, str], str] | None = None) -> str:
    if names is not None:
        return names.get((analysis_id, row.alid), ".")
    return NAMED.get(row.alid, ".") if analysis_id == "f" else "."


def build_increment_observed(
    root: Path,
    source: Path,
    analyses: Mapping[str, list[Row]],
    *,
    source_record: Mapping[str, Any] | None = None,
    ancestry: Mapping[str, str] | None = None,
    names: Mapping[tuple[str, str], str] | None = None,
    se: SeOf | None = None,
    without_eaf: frozenset[str] = frozenset(),
    **build: Any,
) -> Path:
    """The Observed-Only Increment of `analyses` for `source`, as `build-hybrid
    --increment-of` writes it, with each row's Assigned Ancestry recorded; its SEs
    `se`'s, and no EAF for the Analyses in `without_eaf`."""
    from test_hybrid_build import make_manifest, make_vcf

    root.mkdir(parents=True, exist_ok=True)
    entries = []
    for analysis_id, rows in analyses.items():
        lines = [
            f"{r.chrom}\t{r.pos}\t{_id(analysis_id, r, names)}\t{r.ref}\t{r.alt}\t.\tPASS\t.\t"
            f"ES:SE:AF\t{_cell(analysis_id, i, r, se, without_eaf)}\n"
            for i, r in enumerate(rows)
        ]
        entries.append((analysis_id, make_vcf(root, analysis_id, lines), analysis_id))
    panel = root / "panel.txt"
    panel.write_text("".join(f"{r.alid}\n" for r in _snvs()[::2]), encoding="utf-8")
    store = root / "observed.opengwasdb"
    build_hybrid_from_vcf_manifest(
        make_manifest(root, entries), store, reference_panel=panel, store_id="splice",
        release_id="increment-obs", source_assembly="GRCh38", increment_of=source,
        source_record=source_record, **build,
    )
    wanted = dict(ANCESTRY) if ancestry is None else dict(ancestry)
    set_ancestry(store, {aid: wanted.get(aid, "") for aid in analyses})
    return store


def analysis_answer(release: Path, analysis_id: str) -> dict[str, dict[str, float]]:
    """One Analysis's associations keyed by ALID: z, se, eaf and status, decoded through
    the query surface."""
    query = query_store(release)
    try:
        answer = query.analysis(analysis_id)
        with closing(query.store.variant_axis(aliases=False)) as axis:
            alids = axis.identity_by_indices(
                np.asarray(answer["variant_index"]), expect_space=answer.variant_space
            )["alid"]
    finally:
        query.close()
    status = np.asarray(answer.status)
    return {
        str(alid): {name: float(np.asarray(answer[name])[i]) for name in ("z", "se", "eaf")}
        | {"status": int(status[i])}
        for i, alid in enumerate(alids)
    }


def source_panel(source: Path) -> Path:
    """The LD panel the release's completion read, from its own record."""
    completion = json.loads((source / "manifest.json").read_text())["provenance"]["completion"]
    return Path(completion["ld_panel_path"])


def build_increment(
    root: Path, source: Path, analyses: Mapping[str, list[Row]] | None = None,
    **observed_options: Any,
) -> Path:
    """The completed Increment, against the release's own LD panel and ancestry;
    `observed_options` go to `build_increment_observed`."""
    observed = build_increment_observed(
        root / "observed", source, increment_rows() if analyses is None else analyses,
        **observed_options,
    )
    increment = root / "increment.opengwasdb"
    complete_hybrid_store(
        observed, increment, PanelSource(source_panel(source), ancestry="EUR"),
        CompletionOptions(min_cor=0.0, release_id="increment"),
    )
    return increment


__all__ = ["ANCESTRY", "E_ONLY", "FLIPPED", "I_ONLY", "NAMED", "analysis_answer", "build_increment",
           "build_increment_observed", "increment_rows", "off_panel_rows", "source_panel"]
