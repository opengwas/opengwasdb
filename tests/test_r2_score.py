"""The r2_pred score's basis and its inputs (#558, epic #556, ADR 0116), scored on the
components the block's fit keeps (#579)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import cast

import numpy as np
import pytest

from opengwasdb.completion import r2_score
from opengwasdb.completion.ld_panel import (
    LDBlock,
    OpenedPanel,
    PanelSampleCountMissing,
    PanelSampleCounts,
    load_block,
    load_ld_eigenvectors,
)
from opengwasdb.completion.r2_score import (
    ReferenceNMissing,
    ScoreBasis,
    predicted_r2,
    reference_sample_sizes,
    score_basis,
)
from opengwasdb.encoding.r2_pred import encode_r2
from opengwasdb.ld.format import cpra_panel as fmt
from opengwasdb.model.analyses import Analysis
from opengwasdb.model.ld_panel_files import bound_panel_inputs, scan_panel_inputs
from tests.ld_blocks import write_ld_block

_N_ROWS = 60
_PANEL_N = 500
_BLOCK = "1/1000-1590"


def _ld() -> np.ndarray:
    """LD decaying with distance (``0.92^|i-j|``), with one row's LD variance pushed above
    one, as clipped negative eigenvalues leave it in a real panel."""
    distance = np.abs(np.subtract.outer(np.arange(_N_ROWS), np.arange(_N_ROWS)))
    ld = 0.92 ** distance
    ld[5, 5] = 1.08
    return ld


def _panel(root: Path, *, components: int | None = None) -> LDBlock:
    """One block of `_ld`, its eigendecomposition stored whole or, with ``components``, only
    its leading ``components`` eigenvectors."""
    rng = np.random.default_rng(526)
    snps = [
        (f"1:{1000 + 10 * i}:A:G", float(rng.uniform(0.05, 0.95)), 1000 + 10 * i)
        for i in range(_N_ROWS)
    ]
    block_dir = root / "EUR" / "1"
    write_ld_block(block_dir, "1000-1590", snps, write_matrix=False)
    values, vectors = np.linalg.eigh(_ld())
    vectors = vectors[:, ::-1][:, :components]
    np.savez(block_dir / "1000-1590.ldeig", values=values[::-1], vectors=vectors)
    block = load_block(block_dir / "1000-1590.tsv")
    assert block is not None
    return block


@pytest.fixture
def block(tmp_path: Path) -> LDBlock:
    return _panel(tmp_path / "panel")


def _basis(block: LDBlock) -> ScoreBasis:
    """The block's score basis: the eigensystem its fit keeps, its rows signed as the fit's."""
    values, vectors = load_ld_eigenvectors(block)
    return score_basis(values, block.oriented_eigenvectors(vectors), _PANEL_N)


def _scores(
    block: LDBlock, tags: np.ndarray, targets: np.ndarray, weights: np.ndarray | None,
) -> np.ndarray:
    return predicted_r2(_basis(block), tags, targets, weights)


class _CountedLinalg:
    """`scipy.linalg` as the score uses it, counting its factorisations."""

    def __init__(self) -> None:
        import scipy.linalg

        self._linalg = scipy.linalg
        self.factored = 0

    def cholesky(self, a: np.ndarray, *, lower: bool, check_finite: bool) -> np.ndarray:
        self.factored += 1
        return cast(np.ndarray, self._linalg.cholesky(a, lower=lower, check_finite=check_finite))

    def solve_triangular(
        self, a: np.ndarray, b: np.ndarray, *, lower: bool, check_finite: bool
    ) -> np.ndarray:
        return cast(np.ndarray, self._linalg.solve_triangular(
            a, b, lower=lower, check_finite=check_finite
        ))


def test_a_tag_set_scored_again_reuses_its_factor_and_no_other_does(
    block: LDBlock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A block's Analyses from one source share their tags, and the factor is the score's
    cost (stores#601): a tag set and weights scored before reuse theirs, and each score is
    the one a fresh basis gives. Other tags, or other weights, are factored afresh."""
    targets = np.r_[3:40:10, 44:52]
    tags = np.setdiff1d(np.arange(_N_ROWS), targets)
    reweighted = np.ones(len(tags))
    reweighted[::7] = 0.25
    cases = [  # (tags, targets, weights, factored afresh)
        (tags, targets[:6], None, True),
        (tags, targets, None, False),  # the same tags: its first six targets already solved
        (tags, targets[::-1], np.ones(len(tags)), False),  # weights of one are no weights
        (tags, targets, reweighted, True),
        (tags[1:], targets, None, True),
        (tags, targets[2:], None, False),
    ]
    expected = [_scores(block, t, g, w) for t, g, w, _ in cases]
    # The fixture: the scores spread, and the cases score differently, so a reused factor
    # would show.
    assert expected[1].max() - expected[1].min() > 0.1 and expected[1].max() < 1
    assert not np.allclose(expected[1], expected[3])
    assert not np.allclose(expected[1], expected[4])
    linalg = _CountedLinalg()
    monkeypatch.setattr(r2_score, "_linalg", linalg)
    basis = _basis(block)
    for (t, g, w, afresh), want in zip(cases, expected, strict=True):
        before = linalg.factored
        got = predicted_r2(basis, t, g, w)
        assert linalg.factored - before == int(afresh)
        assert got == pytest.approx(want, abs=1e-12)
        assert np.array_equal(encode_r2(got), encode_r2(want))


# ── The panel's sample count, from the record its panel kind keeps ──────────────────────────


def _opened(root: Path, blocks: dict[str, dict[str, object]] | None) -> OpenedPanel:
    provenance = None if blocks is None else cast(fmt.PanelProvenance, {"blocks": blocks})
    return OpenedPanel(root / "EUR", "EUR", "0" * 64, provenance)


def test_each_block_takes_its_sample_count_from_the_panel_s_manifest(tmp_path: Path) -> None:
    counts = PanelSampleCounts.of_panel(
        _opened(tmp_path, {_BLOCK: {"n": 608}, "X/1-2": {"n": 4}, "Y/1-2": {}})
    )
    assert counts.of(_BLOCK) == 608
    with pytest.raises(PanelSampleCountMissing, match="X/1-2 .* n = 4"):
        counts.of("X/1-2")
    with pytest.raises(PanelSampleCountMissing, match="Y/1-2 .* n = None"):
        counts.of("Y/1-2")
    with pytest.raises(PanelSampleCountMissing, match="2/9-10 .* does not record it"):
        counts.of("2/9-10")


def _block_provenance(root: Path, **record: object) -> Path:
    """A panel keyed on read's provenance of `_BLOCK`, beside its table, holding ``record``."""
    path = root / "EUR" / f"{_BLOCK}.provenance.json"
    path.write_text(json.dumps(record), encoding="utf-8")
    return path


def test_a_panel_keyed_on_read_takes_each_block_s_count_from_its_provenance(
    tmp_path: Path,
) -> None:
    """``n_individuals`` of ``<block>.provenance.json``: the record the calibration read
    (epic #556, ruling (b)), read as an input the completion binds."""
    root = tmp_path / "panel"
    _panel(root)
    _block_provenance(root, n_individuals=771, n_variants_input=_N_ROWS)
    opened = _opened(root, None)
    assert PanelSampleCounts.of_panel(opened).of(_BLOCK) == 771
    with bound_panel_inputs(scan_panel_inputs(root, "EUR", cpra=True)):
        counts = PanelSampleCounts.of_panel(opened)
    assert counts.of(_BLOCK) == 771
    with pytest.raises(PanelSampleCountMissing, match="2/9-10 .* holds no table of it"):
        counts.of("2/9-10")


def test_a_block_whose_panel_has_neither_record_is_refused(tmp_path: Path) -> None:
    root = tmp_path / "panel"
    _panel(root)
    opened = _opened(root, None)
    before = scan_panel_inputs(root, "EUR", cpra=True)
    missing = r"1000-1590\.provenance\.json does not exist"
    with pytest.raises(PanelSampleCountMissing, match=missing):
        PanelSampleCounts.of_panel(opened).of(_BLOCK)
    for record, found in (({"n_variants_input": _N_ROWS}, "None"), ({"n_individuals": 4}, "4")):
        _block_provenance(root, **record)
        with pytest.raises(PanelSampleCountMissing, match=f"gives it n_individuals = {found}"):
            PanelSampleCounts.of_panel(opened).of(_BLOCK)
    _block_provenance(root, n_individuals=771)
    with bound_panel_inputs(before), pytest.raises(PanelSampleCountMissing, match="not exist"):
        PanelSampleCounts.of_panel(opened).of(_BLOCK)  # never a record the inventory lacks
    with pytest.raises(PanelSampleCountMissing, match="no gated panel"):
        PanelSampleCounts.of_panel(None).of(_BLOCK)


# ── Each Analysis's reference N ──────────────────────────────────────────────────────────


def test_an_analysis_to_be_completed_without_a_positive_sample_size_is_refused_by_name() -> None:
    analyses = [
        (0, Analysis(analysis_id="kept", sample_size="12000")),
        (1, Analysis(analysis_id="blank", sample_size="")),
        (2, Analysis(analysis_id="zero", sample_size="0")),
        (3, Analysis(analysis_id="text", sample_size="NA")),
    ]
    sizes = reference_sample_sizes(analyses)
    assert list(sizes) == [0, 1, 2, 3] and sizes.of(0) == 12_000.0
    for index, name in [(1, "blank ('')"), (2, "zero ('0')"), (3, "text ('NA')")]:
        assert not sizes.known(index)
        with pytest.raises(ReferenceNMissing, match=rf"Analysis {re.escape(name)} has fills"):
            sizes.of(index)
    assert list(sizes.subset([0, 2])) == [0, 2]
