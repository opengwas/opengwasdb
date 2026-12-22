"""Unit tests for the ragged imputation kernel (issue 038)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from opengwasdb.completion.impute import (
    elastic_net_impute,
    ld_pca,
    poly_rescale,
)


def _random_pd_ld(n: int, rng: np.random.Generator) -> np.ndarray:
    A = rng.standard_normal((n, n))
    return A @ A.T + np.eye(n) * n * 0.1


@pytest.fixture
def rng():
    return np.random.default_rng(42)


@pytest.fixture
def small_ld(rng):
    return _random_pd_ld(20, rng)


def _elastic_net_cv(z: np.ndarray, E: np.ndarray, weights: np.ndarray | None) -> np.ndarray:
    """The fit as `elastic_net_impute` called scikit-learn before #599: the reference."""
    from sklearn.linear_model import ElasticNetCV

    seen = np.isfinite(z)
    model = ElasticNetCV(
        l1_ratio=0.5, fit_intercept=False, cv=min(5, max(2, int(seen.sum()) - 1)),
        max_iter=2000,
    )
    if weights is None:
        model.fit(E[seen], z[seen])
    else:
        model.fit(E[seen], z[seen], sample_weight=weights[seen])
    return model.predict(E).astype(np.float64)


def _design(rng: np.random.Generator, rows: int, comps: int) -> np.ndarray:
    return np.linalg.qr(rng.standard_normal((rows, comps)))[0]


def _analysis(
    rng: np.random.Generator, E: np.ndarray, seen: np.ndarray, weighted: bool
) -> tuple[np.ndarray, np.ndarray | None]:
    z = E @ rng.standard_normal(E.shape[1]) * 4 + rng.standard_normal(len(E))
    z[~seen] = np.nan
    weights = np.minimum(1.0, rng.uniform(0.2, 1.5, len(E))) if weighted else None
    return z, weights


class TestElasticNetImpute:


    def test_returns_none_all_missing(self, small_ld):
        vals, vecs = ld_pca(small_ld, thresh=0.9)
        z = np.full(small_ld.shape[0], np.nan)
        assert elastic_net_impute(z, vecs, len(vals)) is None

    def test_too_few_or_identical_tags_are_no_fill(self, small_ld):
        """The fits the kernel has always left unfilled, before any fit is tried: under two
        tags, or tags that all hold one z."""
        vals, vecs = ld_pca(small_ld, thresh=0.9)
        one = np.full(small_ld.shape[0], np.nan)
        one[3] = 1.5
        same = np.full(small_ld.shape[0], np.nan)
        same[:6] = 2.0
        assert elastic_net_impute(one, vecs, len(vals)) is None
        assert elastic_net_impute(same, vecs, len(vals)) is None

    def test_a_fit_that_raises_fails_its_block(self, monkeypatch):
        """#599 review: a fit scikit-learn cannot run -- 1.5.2's `_alpha_grid` refuses the
        `positive` this kernel passes -- is an error, not a fit that found nothing: counted
        as no fill, it silently left every cell of every block missing."""
        from opengwasdb.completion import elastic_net

        def refused(*args, **kwargs):
            raise TypeError("_alpha_grid() got an unexpected keyword argument 'positive'")

        monkeypatch.setattr(elastic_net, "_alpha_grid", refused)
        rng = np.random.default_rng(599)
        E = _design(rng, 60, 10)
        seen = np.zeros(60, dtype=bool)
        seen[:30] = True
        z, _ = _analysis(rng, E, seen, False)
        with pytest.raises(TypeError, match="positive"):
            elastic_net_impute(z, E, 10)

    def test_scikit_learn_is_bounded_to_the_versions_the_fit_is_verified_on(self):
        """#599 review: the fit calls scikit-learn's private path functions, held bit for bit
        to `ElasticNetCV` by the tests above on 1.9.0 and 1.9.1; 1.5.2 to 1.8.0 fail them.
        Both dependency tables bound it there, and the installed one is within."""
        import tomllib

        import sklearn
        from packaging.specifiers import SpecifierSet

        project = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())
        declared = [
            d.removeprefix("scikit-learn") for d in project["project"]["dependencies"]
            if d.startswith("scikit-learn")
        ]
        pixi = project["tool"]["pixi"]["dependencies"]["scikit-learn"]
        assert declared == [">=1.9,<1.10"]
        assert pixi == ">=1.9,<1.10"
        assert sklearn.__version__ in SpecifierSet(declared[0])

    @pytest.mark.parametrize("weighted", [False, True])
    @pytest.mark.parametrize(
        ("rows", "comps", "observed"),
        [
            (400, 30, 300),  # every fold has a Gram (more training rows than components)
            (400, 60, 70),  # no fold has one: the kernel reads the design
            (200, 40, 48),  # folds either side of the Gram's threshold
            (60, 10, 3),  # three tags: two folds
            (60, 10, 5),  # four folds
        ],
    )
    def test_fits_bit_for_bit_as_elastic_net_cv(self, rows, comps, observed, weighted):
        """#599: the fit is `ElasticNetCV`'s, computed without its per-alpha checks, and
        every value it returns is the same float, weighted or not, with or without a Gram,
        at every fold count. Under one BLAS thread, as a completion's workers fit."""
        from opengwasdb.build.ordered_pool import single_threaded_blas

        rng = np.random.default_rng(rows * comps + observed + weighted)
        E = _design(rng, rows, comps)
        seen = np.zeros(rows, dtype=bool)
        seen[rng.choice(rows, observed, replace=False)] = True
        z, weights = _analysis(rng, E, seen, weighted)
        with single_threaded_blas():
            got = elastic_net_impute(z, E, comps, weights)
            want = _elastic_net_cv(z, E, weights)
        assert got is not None
        assert np.array_equal(got, want)

    @pytest.mark.parametrize("comps", [25, 1], ids=["25-components", "one-component"])
    def test_a_block_shares_each_tag_set_and_changes_no_fit(self, monkeypatch, comps):
        """#599: inside one block's `shared_fits`, Analyses observed at the same rows share
        one path (its folds and their Gram matrices), an Analysis alone in its tag set and a
        weighted one get the fit they would alone, and every fit is `ElasticNetCV`'s.

        One component (review round 3): the shared design is then one column, Fortran-
        and C-contiguous at once, so scikit-learn takes it uncopied; a weighted fit (a
        per-variant N Analysis) that rescaled it in place left the scalar-N Analysis after
        it, at the same tags, a design of the weighted rows, and other fills."""
        from opengwasdb.build.ordered_pool import single_threaded_blas
        from opengwasdb.completion import elastic_net

        made: list[int] = []
        real = elastic_net.ElasticNetPath

        def counted(X: np.ndarray) -> elastic_net.ElasticNetPath:
            made.append(len(X))
            return real(X)

        monkeypatch.setattr(elastic_net, "ElasticNetPath", counted)
        rng = np.random.default_rng(599)
        E = _design(rng, 300, comps)
        shared = np.zeros(300, dtype=bool)
        shared[rng.choice(300, 200, replace=False)] = True
        alone = np.zeros(300, dtype=bool)
        alone[rng.choice(300, 150, replace=False)] = True
        analyses = [
            _analysis(rng, E, shared, False), _analysis(rng, E, alone, False),
            _analysis(rng, E, shared, False), _analysis(rng, E, shared, True),
            _analysis(rng, E, shared, False),
        ]
        with single_threaded_blas():
            with elastic_net.shared_fits(E):
                got = [elastic_net_impute(z, E, comps, w) for z, w in analyses]
                cached = list(elastic_net._SHARED.get().paths.values())
            want = [_elastic_net_cv(z, E, w) for z, w in analyses]
        # No fit wrote into what the block shares: each path's design, and each fold's
        # training design, its kernel's copy and its Gram, are what a fresh path computes.
        for path in cached:
            tags = {200: shared, 150: alone}[len(path.X)]
            fresh = real(E[tags])
            assert np.array_equal(path.X, fresh.X)
            for kept, new in zip(path.folds, fresh.folds, strict=True):
                fresh._unweighted(new)
                for name in ("X_train", "X_train_f", "gram"):
                    held = getattr(kept, name)
                    assert held is None or np.array_equal(held, getattr(new, name)), name
        assert made == [200, 150], "three unweighted Analyses at one tag set share one path"
        assert analyses[3][1] is not None and analyses[4][1] is None, (
            "fixture: a weighted Analysis, then an unweighted one, at one tag set")
        for g, w in zip(got, want, strict=True):
            assert g is not None
            assert np.array_equal(g, w)


class TestPolyRescale:

    def test_output_length_matches_input(self, rng):
        n = 50
        pred = rng.standard_normal(n)
        truth = pred * 1.5
        truth[:5] = np.nan
        adj, _ = poly_rescale(truth, pred)
        assert len(adj) == n


class TestBlocksOverVariants:
    """Issue #102's block-enumeration rule, unit-level.

    An Analysis with no Trait position is completed over the blocks it already
    holds enough of a region in. "Enough" is `impute.min_observed_points()` --
    the number `poly_rescale` actually requires before it returns anything but
    NaN -- and "holds" counts the Analysis's observations **at the block's own
    panel SNPs**, which is what `completion.block.run_block` counts when it
    decides whether it can fit. Counting positions inside the block's
    base-pair extent instead would include off-panel variants and enumerate
    blocks that go on to impute nothing.

    Spec §17's "do not expand singleton suggestive associations" falls out of
    the same threshold.
    """

    @staticmethod
    def _panel_dir(tmp_path, blocks: dict[str, list[str]]) -> Path:
        """A panel of one chromosome, each block listing the given ALIDs.

        The LD matrix beside each TSV is not incidental: `load_block` returns
        None without either a matrix or an eigendecomposition, so a panel of
        bare TSVs reads as no blocks at all.
        """
        import gzip
        import io

        chrom_dir = tmp_path / "panel" / "EUR" / "1"
        chrom_dir.mkdir(parents=True, exist_ok=True)
        for name, alids in blocks.items():
            lines = ["CHR\tSNP\tOA\tEA\tEAF\tBP"]
            for alid in alids:
                chrom, pos, a1, a2 = alid.split(":")
                lines.append(f"{chrom}\t{chrom}:{pos}_{a1}_{a2}\t{a2}\t{a1}\t0.3\t{pos}")
            (chrom_dir / f"{name}.tsv").write_text("\n".join(lines) + "\n")
            n = len(alids)
            rng = np.random.default_rng(0)
            A = rng.standard_normal((n, n))
            ld = A @ A.T + np.eye(n) * n * 0.1
            buf = io.BytesIO()
            with gzip.GzipFile(fileobj=buf, mode="wb") as gz:
                for row in ld:
                    gz.write(("\t".join(f"{v:.6f}" for v in row) + "\n").encode())
            (chrom_dir / f"{name}.unphased.vcor1.gz").write_bytes(buf.getvalue())
        return tmp_path / "panel"

    @staticmethod
    def _alids(*positions: int) -> list[str]:
        return [f"1:{p}:A:G" for p in positions]

    def test_a_block_the_analysis_has_enough_of_is_enumerated(self, tmp_path):
        from opengwasdb.completion.impute import min_observed_points
        from opengwasdb.completion.ld_panel import blocks_over_variants

        n = min_observed_points()
        panel = self._panel_dir(tmp_path, {"1-1000": self._alids(*range(100, 100 + 10 * n, 10))})
        observed = {alid: [7] for alid in self._alids(*range(100, 100 + 10 * n, 10))}

        found = blocks_over_variants(panel, "EUR", observed, ["1"])
        assert [b.block_id for b in found[7]] == ["1/1-1000"]


    def test_a_panel_with_no_blocks_for_the_chromosome_is_not_an_error(self, tmp_path):
        from opengwasdb.completion.ld_panel import blocks_over_variants

        (tmp_path / "panel" / "EUR").mkdir(parents=True)
        assert blocks_over_variants(
            tmp_path / "panel", "EUR", {"1:100:A:G": [0]}, ["1"]
        ) == {}

    def test_no_gene_target_less_analyses_reads_no_panel_at_all(self, tmp_path):
        from opengwasdb.completion.ld_panel import blocks_over_variants

        assert blocks_over_variants(tmp_path / "nonexistent", "EUR", {}, ["1"]) == {}
