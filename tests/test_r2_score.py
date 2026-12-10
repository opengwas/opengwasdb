"""The r2_pred score's basis, its Gram cache and its inputs (#558, epic #556, ADR 0116).

The cache here is built in the test by the recipe of #526's builder (`tests.gram_caches`),
from a small eigendecomposition the test writes beside a panel block.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

from opengwasdb.completion import r2_score
from opengwasdb.completion.ld_panel import (
    EigenvectorsShort,
    LDBlock,
    OpenedPanel,
    PanelSampleCountMissing,
    PanelSampleCounts,
    load_block,
)
from opengwasdb.completion.r2_score import (
    GRAM_CACHE_READY,
    GramCache,
    GramCacheRefused,
    ReferenceNMissing,
    ScoreBasis,
    block_score_basis,
    gram_cache_param,
    predicted_r2,
    recorded_gram_cache,
    reference_sample_sizes,
)
from opengwasdb.encoding.r2_pred import encode_r2
from opengwasdb.ld.format import cpra_panel as fmt
from opengwasdb.model.analyses import Analysis
from opengwasdb.model.ld_panel_files import bound_panel_inputs, scan_panel_inputs
from tests.gram_caches import write_gram_cache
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


def _write_cache(cache: Path, block: LDBlock, n: int, **override: object) -> Path:
    assert block.ldeig_npz_path is not None
    return write_gram_cache(cache, block.block_id, block.ldeig_npz_path, n, **override)


@pytest.fixture
def block(tmp_path: Path) -> LDBlock:
    return _panel(tmp_path / "panel")


def _scores(
    block: LDBlock, cache: GramCache | None, tags: np.ndarray, targets: np.ndarray,
    weights: np.ndarray | None,
) -> np.ndarray:
    basis = block_score_basis(block, _PANEL_N, cache)
    assert (basis.gram is not None) == (cache is not None)
    return predicted_r2(basis, tags, targets, weights)


@pytest.mark.parametrize("reweighted", [False, True], ids=["unweighted", "a-below-one"])
def test_the_cached_and_direct_scores_give_equal_codes(
    block: LDBlock, tmp_path: Path, reweighted: bool
) -> None:
    cache = tmp_path / "cache"
    _write_cache(cache, block, _PANEL_N)
    # Scattered targets, each between two tags, and a run of eight with none near.
    targets = np.r_[3:40:10, 44:52]
    tags = np.setdiff1d(np.arange(_N_ROWS), targets)
    weights = None
    if reweighted:
        weights = np.ones(len(tags))
        weights[::7] = 0.25
    direct = _scores(block, None, tags, targets, weights)
    cached = _scores(block, GramCache.open(cache), tags, targets, weights)
    # The fixture: the scores spread (0.55 to 0.82), and the dense tag set takes the cache.
    assert direct.min() < 0.6 and 0.8 < direct.max() < 1
    assert len(tags) > 3 * len(targets)
    assert cached == pytest.approx(direct, abs=1e-10)
    assert np.array_equal(encode_r2(cached), encode_r2(direct))
    # And it is the cache that scored them: a poisoned cached matrix poisons the scores.
    basis = block_score_basis(block, _PANEL_N, GramCache.open(cache))
    poisoned = type(basis)(basis.w, basis.d, np.full_like(basis.gram, np.nan))
    assert np.isnan(predicted_r2(poisoned, tags, targets, weights)).all()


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


@pytest.mark.parametrize("cached", [False, True], ids=["direct", "gram-cache"])
def test_a_tag_set_scored_again_reuses_its_factor_and_no_other_does(
    block: LDBlock, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cached: bool
) -> None:
    """A block's Analyses from one source share their tags, and the factor is the score's
    cost (stores#601): a tag set and weights scored before reuse theirs, and each score is
    the one a fresh basis gives. Other tags, or other weights, are factored afresh."""
    cache = None
    if cached:
        _write_cache(tmp_path / "cache", block, _PANEL_N)
        cache = GramCache.open(tmp_path / "cache")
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
    expected = [_scores(block, cache, t, g, w) for t, g, w, _ in cases]
    # The fixture: the cases score differently, so a reused factor would show.
    assert not np.allclose(expected[1], expected[3])
    assert not np.allclose(expected[1], expected[4])
    linalg = _CountedLinalg()
    monkeypatch.setattr(r2_score, "_linalg", linalg)
    basis = block_score_basis(block, _PANEL_N, cache)
    for (t, g, w, afresh), want in zip(cases, expected, strict=True):
        before = linalg.factored
        got = predicted_r2(basis, t, g, w)
        assert linalg.factored - before == int(afresh)
        assert got == pytest.approx(want, abs=1e-12)
        assert np.array_equal(encode_r2(got), encode_r2(want))


def test_a_sparse_tag_set_is_scored_directly_whatever_the_cache(
    block: LDBlock, tmp_path: Path
) -> None:
    cache = tmp_path / "cache"
    _write_cache(cache, block, _PANEL_N)
    basis = block_score_basis(block, _PANEL_N, GramCache.open(cache))
    tags, targets = np.arange(0, _N_ROWS, 6), np.array([1, 2, 31])
    poisoned = type(basis)(basis.w, basis.d, np.full_like(basis.gram, np.nan))
    assert np.isfinite(predicted_r2(poisoned, tags, targets, None)).all()


@pytest.mark.parametrize(
    ("override", "named"),
    [
        ({"eigendecomposition_sha256": "0" * 64}, "eigendecomposition_sha256"),
        ({"variance_target": 0.9}, "variance_target"),
        ({"n_reference": _PANEL_N + 1}, "n_reference"),
        ({"components": 3}, "components"),
        ({"row_variance": np.zeros(_N_ROWS)}, "row variance"),
        ({"eigendecomposition_sha256": None}, "names no eigendecomposition_sha256"),
        ({"variance_target": None}, "names no variance_target"),
        ({"n_reference": None}, "names no n_reference"),
    ],
)
def test_a_cache_not_of_the_panel_block_is_refused(
    block: LDBlock, tmp_path: Path, override: dict[str, object], named: str
) -> None:
    cache = tmp_path / "cache"
    _write_cache(cache, block, _PANEL_N, **override)
    with pytest.raises(GramCacheRefused, match=named):
        block_score_basis(block, _PANEL_N, GramCache.open(cache))


def _cache_of(cache: Path, block_id: str, basis: ScoreBasis, **fields: object) -> None:
    """A cache block of ``basis`` itself, naming only ``fields`` of what binds it."""
    k = basis.w.shape[1]
    gram = basis.w.T @ (basis.w / (1 - basis.d)[:, None]) + np.eye(k)
    path = cache / f"{block_id}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, Any] = dict(
        components=k, row_variance=basis.d, gram_lower=gram[np.tril_indices(k)], **fields
    )
    np.savez(path, **arrays)
    (cache / GRAM_CACHE_READY).write_text(json.dumps({"variance_target": 0.95}))


def test_a_cache_is_never_bound_to_a_block_without_an_archive_by_naming_no_sha(
    tmp_path: Path,
) -> None:
    """A block read from its LD matrix stores no archive: a cache naming no SHA-256 is no
    cache of it, though everything it does name matches."""
    rng = np.random.default_rng(1)
    snps = [(f"1:{1000 + 10 * i}:A:G", float(rng.uniform(0.1, 0.9)), 1000 + 10 * i)
            for i in range(12)]
    write_ld_block(tmp_path / "panel" / "EUR" / "1", "1000-1110", snps)
    block = load_block(tmp_path / "panel" / "EUR" / "1" / "1000-1110.tsv")
    assert block is not None and block.ldeig_npz_path is None
    basis = block_score_basis(block, _PANEL_N, None)
    cache = tmp_path / "cache"
    _cache_of(cache, block.block_id, basis, variance_target=0.95, n_reference=_PANEL_N)
    with pytest.raises(GramCacheRefused, match="stores no eigendecomposition archive"):
        block_score_basis(block, _PANEL_N, GramCache.open(cache))


def test_a_cache_whose_matrix_is_not_the_basis_s_is_refused(
    block: LDBlock, tmp_path: Path
) -> None:
    """Every field and the row variance match, and the matrix is a well-formed one of the
    right size, but not this basis's: it would score other codes, so it is refused."""
    cache = tmp_path / "cache"
    path = _write_cache(cache, block, _PANEL_N)
    with np.load(path) as saved:
        arrays = {name: saved[name] for name in saved.files}
    k = int(arrays["components"])
    other = np.eye(k) * 30.0 + 0.5
    np.savez(path, **{**arrays, "gram_lower": other[np.tril_indices(k)]})
    with pytest.raises(GramCacheRefused, match="row variance or matrix differs"):
        block_score_basis(block, _PANEL_N, GramCache.open(cache))


def test_a_block_whose_archive_cannot_reach_95_percent_is_refused(tmp_path: Path) -> None:
    """The archive stores the leading eigenvectors holding 0.91 of the LD's variance: the
    score's basis is 95%, which a cache is built on, so the block is refused, never scored
    on less."""
    values = np.linalg.eigvalsh(_ld())[::-1]
    stored = int(np.searchsorted(values.cumsum() / values.sum(), 0.91) + 1)
    assert values[:stored].sum() / values.sum() < 0.95
    block = _panel(tmp_path / "panel", components=stored)
    with pytest.raises(EigenvectorsShort, match="needed for the 0.95"):
        block_score_basis(block, _PANEL_N, None)


def test_a_cache_without_the_block_or_not_ready_is_refused(
    block: LDBlock, tmp_path: Path
) -> None:
    cache = tmp_path / "cache"
    with pytest.raises(GramCacheRefused, match="not ready"):
        GramCache.open(cache)
    _write_cache(cache, block, _PANEL_N).unlink()
    with pytest.raises(GramCacheRefused, match=f"holds no {_BLOCK}"):
        block_score_basis(block, _PANEL_N, GramCache.open(cache))
    (cache / GRAM_CACHE_READY).write_text(json.dumps({"variance_target": 0.9}))
    with pytest.raises(GramCacheRefused, match="variance 0.9, not 0.95"):
        GramCache.open(cache)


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


# ── What a checkpoint records of the cache ─────────────────────────────────────────────────


def test_a_checkpoint_records_the_cache_s_absolute_path_and_its_content(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The path, resolved, so a resume from any directory opens the same cache; and the
    SHA-256 of its files, so a resume whose cache changed since the checkpoint was written is
    refused by name (#569 fix round 1): its fills were scored by the cache as it was, and a
    changed off-diagonal entry passes every binding `GramCache.bind` checks."""
    archive = tmp_path / "block.ldeig.npz"
    np.savez(archive, values=np.array([2.0, 1.0]), vectors=np.eye(2))
    block = write_gram_cache(tmp_path / "cache", "1/100-200", archive, 1000)
    monkeypatch.chdir(tmp_path)
    params = gram_cache_param(Path("cache"))
    assert params["r2_gram_cache"] == str(tmp_path.resolve() / "cache")
    assert re.fullmatch("[0-9a-f]{64}", str(params["r2_gram_cache_sha256"]))
    monkeypatch.chdir("/")
    assert recorded_gram_cache(params) == tmp_path.resolve() / "cache"
    with np.load(block) as saved:
        arrays = {name: saved[name] for name in saved.files}
    assert arrays["gram_lower"].size > 1, "fixture: the matrix has an off-diagonal entry"
    original = block.read_bytes()
    arrays["gram_lower"][1] += 0.25
    np.savez(block, **arrays)
    with pytest.raises(GramCacheRefused, match=r"Gram cache .*cache changed since"):
        recorded_gram_cache(params)
    block.write_bytes(original)
    assert recorded_gram_cache(params) == tmp_path.resolve() / "cache"
    with pytest.raises(GramCacheRefused, match="records no r2_gram_cache_sha256"):
        recorded_gram_cache({"r2_gram_cache": params["r2_gram_cache"]})
    assert gram_cache_param(None) == {"r2_gram_cache": None}
    assert recorded_gram_cache({}) is None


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
