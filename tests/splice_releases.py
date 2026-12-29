"""A Reference-Completed Hybrid with every post step, for `splice-release` (#521, ADR 0112).

Built with the package's own builders from Test Panel rows (`clump_stores`), so it carries
what a published Hybrid carries: a Dense Component and an Overflow, a completion that imputes,
Top-Hit tiers in both components, Clumps against the Test Panel's LD Store, a Rho Matrix and
an Indexed Variant Subset. Five Analyses:

- `a`, `b`, `c`, `d` are `clump_stores`' (`b` leaves two rows out, which completion imputes;
  `c` has no Assigned Ancestry and `d` is AFR);
- `e` observes every third row, and also `E_ONLY`, three off-panel variants no other
  Analysis observes: a drop of `e` prunes them from the shared axis (ADR 0112 §6).

Every row carries an EAF. Every `OUTLIER_EVERY`th row of `c` and `e` carries a z beyond the
`int16_fixed` range and an EAF far from the other Analyses', so both components' exception
tables hold entries of a kept and of a dropped Analysis. A test copies the release before
writing into it.

Every SE is 1 unless a builder is given `se`, a function of the Analysis, the cell's EAF and
the row (`varied_se`); `residual_se()` builds a release whose `se` is `int8_residual`
(ruling 10's case).
"""

from __future__ import annotations

import math
import shutil
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any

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


#: An SE for a VCF row: of its Analysis, the cell's EAF and the row.
SeOf = Callable[[str, float, Row], float]


def varied_se(analysis_id: str, eaf: float, row: Row) -> float:
    """An SE that follows its EAF as a real Analysis's does, ``c / sqrt(2f(1 - f))``, with
    a per-row wobble of up to 15% and a scale per Analysis: a residual plane's fit has a
    slope to find, and its cells sit off it, within any candidate range."""
    wobble = 1.0 + 0.15 * (((row.pos // 11) % 13) / 6.0 - 1.0)
    scale = 0.02 + 0.002 * (ord(analysis_id) - ord("a"))
    return round(scale / math.sqrt(2.0 * eaf * (1.0 - eaf)) * wobble, 6)


def cell(analysis_id: str, i: int, row: Row, eaf: float, se: SeOf | None, *,
         outlier: bool) -> str:
    """One VCF row's `ES:SE:AF` values: `OUTLIER_Z` and `OUTLIER_EAF` where `outlier`, an
    SE of 1 unless `se` gives one, the effect `z * se` so the stored z is the row's, and
    `.` for an EAF that is NaN."""
    z, f = (OUTLIER_Z, eaf if math.isnan(eaf) else OUTLIER_EAF) if outlier else (row.z, eaf)
    if se is None or math.isnan(f):
        return f"{z}:1:{'.' if math.isnan(f) else f}"
    s = se(analysis_id, f, row)
    return f"{z * s!r}:{s}:{f}"


def _cell(analysis_id: str, i: int, row: Row, se: SeOf | None = None) -> str:
    """One VCF row's values: an outlier on every `OUTLIER_EVERY`th row of `OUTLIERS`
    (module docstring)."""
    return cell(analysis_id, i, row, _eaf(analysis_id, row.pos), se,
                outlier=analysis_id in OUTLIERS and i % OUTLIER_EVERY == 0)


@contextmanager
def residual_se() -> Iterator[None]:
    """Builds inside choose `int8_residual` SE wherever a build's gates pass it: a Trial
    release's few cells never save bytes against `float16`, which a release at scale does
    (the owner's 20-Analysis base chose range 1.0), so only that comparison is set aside.
    The fit, the gates and the rewrite are the build's own."""
    from unittest import mock

    import opengwasdb.encoding.se as se_module

    with mock.patch.object(se_module, "_charged_jointly",
                           lambda dense, overflow, **_: dense + overflow):
        yield


@contextmanager
def answer_proof_stood_down() -> Iterator[None]:
    """Splices inside skip the answer proof (`splice.proof._answer_proof`), which asks
    every question of both releases and is most of a splice's cost. Only for a splice whose
    test proves something else (a record, a name, a count): the names and cell proofs and
    `validate` still run, and the answer proof is proven on each module's own splice."""
    import pytest

    from opengwasdb.splice import proof as splice_proof

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(splice_proof, "_answer_proof", lambda *_args: ({}, []))
        yield


def build_observed(
    root: Path, ids: tuple[str, ...] | None = None,
    names: Mapping[tuple[str, str], str] | None = None, on_rsid_conflict: str = "refuse",
    se: SeOf | None = None, left_out: Mapping[str, frozenset[str]] | None = None,
) -> Path:
    """The Observed-Only Hybrid of the five Analyses, or of `ids` among them: panel every
    other SNV. `names` gives an rsID to an `(analysis_id, ALID)` row's source; `left_out`
    leaves an Analysis's rows at those ALIDs out of its source."""
    from test_hybrid_build import make_manifest, make_vcf

    root.mkdir(parents=True, exist_ok=True)
    entries = []
    for analysis_id, rows in sorted(splice_rows().items()):
        if ids is not None and analysis_id not in ids:
            continue
        omit = (left_out or {}).get(analysis_id, frozenset())
        rows = [r for r in rows if r.alid not in omit]
        lines = [
            f"{r.chrom}\t{r.pos}\t{(names or {}).get((analysis_id, r.alid), '.')}\t{r.ref}"
            f"\t{r.alt}\t.\tPASS\t.\tES:SE:AF\t{_cell(analysis_id, i, r, se)}\n"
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
    *, se: SeOf | None = None, residual: bool = False,
    left_out: Mapping[str, frozenset[str]] | None = None,
) -> Path:
    """The release a splice reads: completed, clumped, with Rho and an Indexed Subset; of
    `ids` only, named by `names`, for the equivalence test's R_B and R_union (§8a); its
    SEs `se`'s, and its `se` plan `int8_residual` where `residual` (`residual_se`)."""
    release = root / "release.opengwasdb"
    with residual_se() if residual else nullcontext():
        observed = build_observed(root / "observed", ids, names, on_rsid_conflict, se, left_out)
        complete_hybrid_store(
            observed, release, PanelSource(completion_panel(root / "ld_panel"), ancestry="EUR"),
            CompletionOptions(min_cor=0.0, release_id="splice-rel"),
        )
    build_dense_rho(release, window_bp=RHO_WINDOW_BP, min_nulls=RHO_MIN_NULLS, n_workers=1)
    build_indexed_subset(
        release, SUBSET, subset_list(root), reference_assembly="GRCh38", overflow_only="skip",
        n_workers=1,
    )
    clump_store(release, {"EUR": LD_STORE})
    return release


def copied(store: Path, directory: Path) -> Path:
    """A private copy of a built release, for a test that writes into it."""
    return Path(shutil.copytree(store, directory / store.name))


def scores_of(
    release: Path, analyses: list[str], *, imputed: bool = True
) -> dict[tuple[str, str], tuple[str, Any, Any]]:
    """Every cell the named Analyses hold, by (CPRA, Analysis): its status, `r2_pred` and
    `effective_n` as the pinned reader returns them (NaN as None), so a splice that moves a
    cell is compared by what it says and not by where it sits. Unless `imputed` is False, at
    least one cell is imputed: a fixture with none proves nothing about a score."""
    import numpy as np
    from ogquery.release import open_release

    found: dict[tuple[str, str], tuple[str, Any, Any]] = {}
    with open_release(release).query() as query:
        table = query.variants_table()
        for analysis in analyses:
            rows = query.analysis(analysis)
            for i in range(rows.count):
                scored = [float(rows[name][i]) for name in ("r2_pred", "effective_n")]
                found[(table[int(rows["variant_index"][i])]["cpra"], analysis)] = (
                    str(rows["association_status"][i]),
                    *(None if np.isnan(x) else x for x in scored),
                )
    assert not imputed or any(
        status == "imputed" and r2 is not None for status, r2, _ in found.values()), found
    return found
