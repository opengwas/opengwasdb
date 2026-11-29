"""A Reference-Completed Hybrid with every post step, for `splice-release` (#521, ADR 0109).

Built with the package's own builders from Test Panel rows (`clump_stores`), so it carries
what a published Hybrid carries: a Dense Component and an Overflow, a completion that imputes,
Top-Hit tiers in both components, Clumps against the Test Panel's LD Store, a Rho Matrix and
an Indexed Variant Subset. Five Analyses:

- `a`, `b`, `c`, `d` are `clump_stores`' (`b` leaves two rows out, which completion imputes;
  `c` has no Assigned Ancestry and `d` is AFR);
- `e` observes every third row, and also `E_ONLY`, three off-panel variants no other
  Analysis observes: a drop of `e` prunes them from the shared axis (ADR 0109 §6).

Every row carries an EAF. Every `OUTLIER_EVERY`th row of `c` and `e` carries a z beyond the
`int16_fixed` range and an EAF far from the other Analyses', so both components' exception
tables hold entries of a kept and of a dropped Analysis. A test copies the release before
writing into it.
"""

from __future__ import annotations

import shutil
from collections.abc import Mapping
from pathlib import Path

from clump_stores import (
    LD_STORE,
    Row,
    analysis_rows,
    completion_panel,
    panel_rows,
    set_ancestry,
)

from opengwasdb.clumps import clump_store
from opengwasdb.completion.ld_panel import PanelSource
from opengwasdb.completion.options import CompletionOptions
from opengwasdb.layouts.dense.indexed_subsets import build_indexed_subset
from opengwasdb.layouts.dense.rho import build_dense_rho
from opengwasdb.layouts.hybrid.build import build_hybrid_from_vcf_manifest
from opengwasdb.layouts.hybrid.complete import complete_hybrid_store

#: Each Analysis's Assigned Ancestry; blank is Unassigned.
ANCESTRY = {"a": "EUR", "b": "EUR", "c": "", "d": "AFR", "e": "EUR"}

#: Off-panel variants only `e` observes, at a z that clears 5e-8. Positions the Test Panel
#: does not hold.
E_ONLY = (
    Row("21", 14000171, "C", "T", 7.5),
    Row("21", 30000001, "A", "C", -8.0),
    Row("22", 20450011, "G", "T", 6.0),
)

#: The Rho Matrix's settings: a narrow window and few nulls, so a 1,061-row panel gives
#: finite estimates.
RHO_WINDOW_BP = 1_000
RHO_MIN_NULLS = 20

#: The subset's name, and the share of panel SNVs its list names.
SUBSET = "hm3"

#: Every this-many-th row of `OUTLIERS` is an exception in `z` and in `eaf`.
OUTLIER_EVERY = 37
OUTLIERS = frozenset({"c", "e"})
OUTLIER_Z = 45.0
OUTLIER_EAF = 0.985


def splice_rows() -> dict[str, list[Row]]:
    """Each Analysis's rows (module docstring)."""
    rows = dict(analysis_rows())
    rows["e"] = sorted(
        [r for i, r in enumerate(panel_rows()) if i % 3 == 0] + list(E_ONLY),
        key=lambda row: (int(row.chrom), row.pos, row.alid),
    )
    return rows


def _eaf(analysis_id: str, position: int) -> float:
    """A deterministic EAF in (0.05, 0.95): the variant's, nudged per Analysis, so every
    Analysis agrees in orientation and each cell differs from the variant's baseline."""
    base = 0.08 + ((position // 7) % 80) / 100.0
    return round(base + 0.007 * (ord(analysis_id) - 99), 4)


def _cell(analysis_id: str, i: int, row: Row) -> str:
    """One VCF row's `ES:SE:AF` values: an outlier on every `OUTLIER_EVERY`th row of
    `OUTLIERS` (module docstring)."""
    if analysis_id in OUTLIERS and i % OUTLIER_EVERY == 0:
        return f"{OUTLIER_Z}:1:{OUTLIER_EAF}"
    return f"{row.z}:1:{_eaf(analysis_id, row.pos)}"


def build_observed(
    root: Path, ids: tuple[str, ...] | None = None,
    names: Mapping[tuple[str, str], str] | None = None, on_rsid_conflict: str = "refuse",
) -> Path:
    """The Observed-Only Hybrid of the five Analyses, or of `ids` among them: panel every
    other SNV. `names` gives an rsID to an `(analysis_id, ALID)` row's source."""
    from test_hybrid_build import make_manifest, make_vcf

    root.mkdir(parents=True, exist_ok=True)
    entries = []
    for analysis_id, rows in sorted(splice_rows().items()):
        if ids is not None and analysis_id not in ids:
            continue
        lines = [
            f"{r.chrom}\t{r.pos}\t{(names or {}).get((analysis_id, r.alid), '.')}\t{r.ref}"
            f"\t{r.alt}\t.\tPASS\t.\tES:SE:AF\t{_cell(analysis_id, i, r)}\n"
            for i, r in enumerate(rows)
        ]
        entries.append((analysis_id, make_vcf(root, analysis_id, lines), analysis_id))
    snvs = [r for r in panel_rows() if len(r.ref) == len(r.alt) == 1]
    panel = root / "panel.txt"
    panel.write_text("".join(f"{r.alid}\n" for r in snvs[::2]), encoding="utf-8")
    store = root / "observed.opengwasdb"
    build_hybrid_from_vcf_manifest(
        make_manifest(root, entries), store, reference_panel=panel, store_id="splice",
        release_id="splice-obs", source_assembly="GRCh38", on_rsid_conflict=on_rsid_conflict,
    )
    set_ancestry(store, {aid: ANCESTRY[aid] for aid in ANCESTRY if ids is None or aid in ids})
    return store


def subset_list(root: Path) -> Path:
    """The subset's variant list: every fourth panel SNV of the Dense axis."""
    snvs = [r for r in panel_rows() if len(r.ref) == len(r.alt) == 1]
    path = root / f"{SUBSET}.alid.txt"
    path.write_text("".join(f"{r.alid}\n" for r in snvs[::4]), encoding="utf-8")
    return path


def build_published(
    root: Path, ids: tuple[str, ...] | None = None,
    names: Mapping[tuple[str, str], str] | None = None, on_rsid_conflict: str = "refuse",
) -> Path:
    """The release a splice reads: completed, clumped, with Rho and an Indexed Subset; of
    `ids` only, named by `names`, for the equivalence test's R_B and R_union (§8a)."""
    observed = build_observed(root / "observed", ids, names, on_rsid_conflict)
    release = root / "release.opengwasdb"
    complete_hybrid_store(
        observed, release, PanelSource(completion_panel(root / "ld_panel"), ancestry="EUR"),
        CompletionOptions(min_cor=0.0, release_id="splice-rel"),
    )
    build_dense_rho(release, window_bp=RHO_WINDOW_BP, min_nulls=RHO_MIN_NULLS)
    build_indexed_subset(
        release, SUBSET, subset_list(root), reference_assembly="GRCh38", overflow_only="skip"
    )
    clump_store(release, {"EUR": LD_STORE})
    return release


def copied(store: Path, directory: Path) -> Path:
    """A private copy of a built release, for a test that writes into it."""
    return Path(shutil.copytree(store, directory / store.name))
