"""The PC Check, `opengwasdb.ld.build.pc_check` (build-inputs.md §8): the one implementation,
adopted from
lane 2d's reference `scripts/test_panel/pc_check.py` by ogld#5.

The owner's rule (7 November 2026): a PC is local, and dropped, when one 4 Mb window explains at
least 10% of it, more than a random vector's best window does (the window-side null), and the
rest of the genome explains at most 0.05 of what that window does (rest share / window share).

Two kinds of evidence. Real scans from the prototype, whose verdicts the rule was chosen on
(`proto/1-build-inputs@c1c1639:prototypes/build-inputs/results/rule_power.tsv`), and
hand-built genotypes for the case real data lacks: a noise PC in a small panel, whose best window
explains well over 10% of it by chance at 60 samples. And the Test Panel's own scan, which the
reference made before the adoption and the manifest holds: the adopted module must give it again.
"""

from __future__ import annotations

from typing import Final

import numpy as np
import numpy.typing as npt
import pytest
import testdata
from ld_script_modules import load_script
from ogquery.ld.format import InputError

from opengwasdb.ld.build import pc_check

CHROMS, STEP_BP = 3, 20_000
# A small panel, where chance alone gives a noise PC a best window over 10%; and a panel the size
# of AMR's, where a local axis's rest share (about 5 / n per window, by chance) is small enough
# against its window share for the ratio to drop it. Below n of about 100 the ratio cannot drop
# any PC: chance alone puts every window at 5 / n.
SMALL, PANEL = 60, 300


def _genome(n: int, seed: int = 7) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unlinked genotypes for n samples: 2,000 variants every 20 kb on each of 3 chromosomes."""
    rng = np.random.default_rng(seed)
    per = 2_000
    chrom = np.repeat([str(c) for c in range(1, CHROMS + 1)], per)
    pos = np.tile(np.arange(1, per + 1) * STEP_BP, CHROMS)
    freq = rng.uniform(0.1, 0.5, len(pos))
    return chrom, pos, rng.binomial(2, freq[:, None], (len(pos), n)).astype(np.int8)


def _local_axis(g: np.ndarray, pos: np.ndarray, chrom: np.ndarray) -> np.ndarray:
    """The top sample-space PC of one 4 Mb window's genotypes, chromosome 2, 10-14 Mb."""
    rows = (chrom == "2") & (pos >= 10_000_000) & (pos < 14_000_000)
    x = g[rows].astype(np.float64)
    x -= x.mean(axis=1, keepdims=True)
    return np.linalg.svd(x.T, full_matrices=False)[0][:, 0]


# window_share, window_null_q99, rest_share, rest_null_q99, and the owner's verdict.
REAL_SCANS = {
    # 93% one window, but H1/H2 frequency gives the rest of the genome a trace of ancestry:
    # rest share above its null, so the earlier "no better than chance" rule kept it.
    "EUR 17q21.31 karyotype score": (0.934288, 0.0398293, 0.00725251, 0.00710721, True),
    # EUR's north-south axis, LCT its best window: must be kept.
    "EUR PC2": (0.195118, 0.038234, 0.0203655, 0.0069868, False),
    # AMR's noisiest-looking PC, rest share below its null: must be kept.
    "AMR PC7": (0.0852417, 0.0981663, 0.0168256, 0.0235512, False),
}


def test_the_owner_s_rule_on_real_scans() -> None:
    for name, (window_share, window_null, rest_share, _rest_null, local) in REAL_SCANS.items():
        assert pc_check.is_local(window_share, window_null, rest_share) is local, name


def _scanned(n: int) -> tuple[object, np.ndarray, np.ndarray]:
    chrom, pos, g = _genome(n)
    windows = pc_check.windows(chrom, pos, g)
    noise = np.random.default_rng(11).standard_normal((n, 19))
    return windows, _local_axis(g, pos, chrom), noise


@pytest.fixture(scope="module")
def small() -> tuple[object, np.ndarray, np.ndarray]:
    return _scanned(SMALL)


def test_the_test_panel_s_scan_is_the_one_its_manifest_holds() -> None:
    # The manifest's scan was made by lane 2d's reference before ogld#5 adopted it; the adopted
    # module, given every passing row, selects the common ones itself and gives it again.
    v = testdata.variants()
    passing = np.flatnonzero(v.passes_filters)
    g = load_script("make_test_store").alt_counts(passing.astype(np.int64))
    windows = pc_check.windows(v.chrom[passing], v.pos[passing], g, threads=2)
    checked = pc_check.check(windows, testdata.pcs().values)
    held = testdata.manifest()["pc_check"]
    assert len(windows.where) == held["windows"] == 33
    assert checked.report().keys() == held.keys()
    for ours, theirs in zip(checked.record["scan"], held["scan"], strict=True):
        assert ours["window"] == theirs["window"]
        assert ours["local"] is theirs["local"]
        for key in ("window_share", "rest_share", "ratio", "window_null_q99", "rest_null_q99"):
            assert ours[key] == pytest.approx(theirs[key], rel=0, abs=1e-12), (ours["pc"], key)
    assert checked.covariates == list(held["covariates"])


def test_a_scan_without_windows_apart_from_the_best_is_refused() -> None:
    chrom, pos, g = _genome(SMALL)
    # One chromosome's first 4 Mb: two windows, starting 2 Mb apart, so each overlaps the other.
    on_one = (pos < 4_000_000) & (chrom == "1")
    windows = pc_check.windows(chrom[on_one], pos[on_one], g[on_one])
    assert len(windows.where) == 2
    noise = np.random.default_rng(3).standard_normal((SMALL, 5))
    with pytest.raises(InputError, match="rest share is undefined"):
        pc_check.check(windows, noise)


# ------------------------------------------------------------------

# The PC Check's pass holds a window's genotypes, not a chromosome's (opengwas/ogld#25).
#
# `pc_check.stream_windows` finds the windows `pc_check.windows` finds, but reads each window's
# thinned variants when it is scanned. So the scan is the same answer, and what is held is bounded
# by `MAX_VARIANTS` rows a window and `threads` windows at once, whatever the chromosome's rows.
# Expected values are `pc_check.windows` over the whole genotype matrix, the reference
# implementation the stream must reproduce.


#: A window thins to at most this many variants here, so a small fixture is thinned too.
THIN: Final = 40
SAMPLES: Final = 300


@pytest.fixture
def thin(monkeypatch: pytest.MonkeyPatch) -> int:
    monkeypatch.setattr(pc_check, "MAX_VARIANTS", THIN)
    return THIN


def _chromosome(
    rows: int, span: int = 17_000_000, seed: int = 3
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float32]]:
    """`rows` variants spread over `span` bp (the last window partial), float32 genotypes of
    SAMPLES samples; a tenth of them rare (MAF < 0.05), so the selection matters."""
    rng = np.random.default_rng(seed)
    pos = np.sort(rng.choice(np.arange(1, span), rows, replace=False)).astype(np.int64)
    freq = np.where(rng.random(rows) < 0.1, 0.005, rng.uniform(0.1, 0.5, rows))
    return pos, rng.binomial(2, freq[:, None], (rows, SAMPLES)).astype(np.float32)


class Reads:
    """A `read` over genotypes `g` that remembers how many rows each call asked for."""

    def __init__(self, g: npt.NDArray[np.float32]) -> None:
        self.g, self.sizes = g, []

    def __call__(self, rows: npt.NDArray[np.intp]) -> npt.NDArray[np.float32]:
        self.sizes.append(len(rows))
        return self.g[rows]

    sizes: list[int]


def test_a_chromosome_with_no_common_variant_has_no_windows(thin: int) -> None:
    pos, g = _chromosome(300)
    rare = np.zeros_like(g)
    rare[:, :2] = 1
    assert not pc_check.common(rare).any()
    streamed = pc_check.stream_windows("5", pos, pc_check.common(rare), Reads(rare), SAMPLES)
    assert streamed.where == []
    assert streamed.basis.shape == (SAMPLES, 0)
    both = pc_check.windows(
        np.array(["5"] * 300 + ["6"] * len(pos)), np.tile(pos, 2), np.concatenate([rare, g])
    )
    assert {c for c, _ in both.where} == {"6"}, "the chromosome with no common variant is skipped"
