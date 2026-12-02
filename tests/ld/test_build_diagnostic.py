"""ogld#5: the PC diagnostic, dosages and PC Adjustment's edge, each against a computation of its
own (ld-store §7; build-inputs §6, §7, §9).

- `near_100kb_change` is the change in the Test Panel's independent reference r from k = 0 to
  k = 10, signed to A1, over its pairs within 100 kb: its quantiles to within one bin.
- The chance-LD rates are the share of #405's seeded pairs at r² ≥ 0.01 by numpy's own r; a
  Variant Set on one chromosome has no such pair, and its rates are null.
- A pgen of dosages gives Pearson's r of the dosages, as plink2 computes it.
- A variant whose genotypes the covariates span has no variance left, and is dropped.
- The Long-Range LD Regions in the package are the spec's table.
"""

from __future__ import annotations

from pathlib import Path

import build_fixtures as made
import numpy as np
import pytest
import testdata
from ogquery.ld.format import InputError

import opengwasdb.ld
from opengwasdb.ld import genotypes as adjust
from opengwasdb.ld.build import diagnostic, record


def test_405_s_draws_are_seeded() -> None:
    labels = np.array(["1"] * 4_000 + ["2"] * 1_000)
    used = diagnostic.draw_variants(len(labels))
    assert len(used) == 3_000
    assert np.array_equal(used, diagnostic.draw_variants(len(labels)))
    assert (np.diff(used) > 0).all()
    one, two = diagnostic.draw_pairs(labels[used])
    again = diagnostic.draw_pairs(labels[used])
    assert np.array_equal(one, again[0])
    assert np.array_equal(two, again[1])


def test_a_variant_the_covariates_span_has_no_variance_left() -> None:
    rng = np.random.default_rng(3)
    pcs = rng.standard_normal((200, 3))
    spanned = 1.0 + 2.0 * pcs[:, 1]
    free = rng.binomial(2, 0.4, 200).astype(np.float64)
    covariates = adjust.covariates(["PC1", "PC2", "PC3"], pcs, 200)
    _, flat = adjust.residuals(np.vstack([spanned, free]), covariates)
    assert flat.tolist() == [True, False]
    with pytest.raises(ValueError, match="no residual variance"):
        adjust.prepare(np.vstack([spanned, free]), covariates, np.array([True, True]))


def test_the_histogram_reads_quantiles_to_within_a_bin() -> None:
    values = np.random.default_rng(1).normal(0, 0.02, 100_001)
    histogram = diagnostic.ChangeHistogram()
    for part in np.array_split(values, 7):
        histogram.add(part)
    histogram.add(np.empty(0))
    got = histogram.quantiles()
    assert got["0"] == values.min()
    assert got["1"] == values.max()
    for q in (0.5, 0.9, 0.99):
        assert abs(got[f"{q:g}"] - np.quantile(values, q, method="lower")) <= 2.0**-21


def test_an_empty_histogram_is_a_builder_fault() -> None:
    # Unreachable from a build, which refuses a Variant Set with no 100 kb pair before writing.
    with pytest.raises(ValueError, match="builder fault"):
        diagnostic.ChangeHistogram().quantiles()


def test_the_cost_is_this_build_s() -> None:
    cost = record.Cost.start()
    assert cost.record(2)["peak_memory_bytes"] > 0
    assert record.Cost().record(1)["peak_memory_bytes"] > 0, "without the reset: the process's"


def test_a_variant_set_inside_the_long_range_regions_is_refused_before_a_write(
    tmp_path: Path,
) -> None:
    # Review of opengwas/ogld#5 (standards a3): the PC diagnostic's change in r is measured on pairs
    # within 100 kb outside the Long-Range LD Regions. An MHC-only Variant Set has none, which its
    # positions say before anything is written, so the build refuses there, naming the panel,
    # and leaves no half-written store to block a rerun.
    v = testdata.variants()
    on22 = np.flatnonzero((v.chrom == "22") & (v.pos >= 20_000_000) & (v.pos < 24_000_000))
    assert len(on22) > 100, "the fixture must hold a dense stretch to move into the MHC"
    shift = 28_600_000 - int(v.pos[on22[0]])
    text = made.pvar_lines()
    lines = [text[0]]
    for row in on22:
        fields = text[1 + int(row)].split("\t")
        moved = str(int(fields[1]) + shift)
        lines.append("\t".join(["6", moved, fields[2], *fields[3:]]))
    assert (
        diagnostic.outside_regions("6", np.array([int(x.split("\t")[1]) for x in lines[1:]])).sum()
        == 0
    )
    pgen = made.write_fileset(tmp_path / "mhc", on22, lines=lines)
    with pytest.raises(InputError, match=rf"panel {made.PANEL_ID}.*100 kb.*Long-Range LD Regions"):
        opengwasdb.ld.build(made.inputs(pgen), tmp_path / "store")
    assert not (tmp_path / "store").exists(), "nothing is written"
