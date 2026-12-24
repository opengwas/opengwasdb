"""The completion's elastic net, ``ElasticNetCV(l1_ratio=0.5, fit_intercept=False, cv=k,
max_iter=2000)``, fitted bit for bit as scikit-learn fits it, without its per-call overhead,
and sharing what one block's Analyses with one tag set have in common (#599).

A 0.4.0 completion of OGS-00011 fits 4.84 million (block, Analysis) pairs. Profiled on a real
block of it (chr22, 11,401 rows, 3,317 Analyses; 782 s), scikit-learn spent 331 s in
``check_array``: ``enet_path`` validates its Gram matrix again at every one of its 100
alphas, on every fold, so a fit ran 515 array checks, each one a finiteness pass over the
Gram and a dataframe-library probe. The coordinate descent itself was at most 215 s.

`ElasticNetPath` runs the same computation as `sklearn.linear_model.ElasticNetCV.fit` and
`predict`, step for step, with scikit-learn's own functions (`_alpha_grid`, `_pre_fit`,
``enet_path``, `ElasticNet`), so each value is computed by the same code on the same arrays:

- the cross-validation path is ``enet_path(..., check_input=False)``, which skips only the
  checks; every array it is given is already what the checks would have returned (a
  Fortran-ordered ``float64`` design, contiguous ``y`` and ``Xy``, a C-ordered Gram);
- an Analysis fitted without weights shares its tag set's folds, their Fortran-ordered
  training designs and their Gram matrices (``np.dot(X.T, X)`` of the identical training
  rows), which scikit-learn computes again for every Analysis;
- the final refit and the prediction are scikit-learn's own `ElasticNet` calls.

A weighted fit (an Analysis fitted at each tag's own N, epic #556 ruling 3) rescales its
training rows by its weights, so it shares only its folds.

The replica is held to `ElasticNetCV` bit for bit by its test, on random designs with and
without weights, every fold count and both coordinate-descent kernels (with and without a
Gram matrix); a scikit-learn upgrade that changes the computation fails it.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field

import numpy as np

# One import of scikit-learn, which ships no type stubs (one mypy finding, as the
# `ElasticNetCV` import it replaces had): its coordinate-descent module loads every
# module this one reads, its `_base`, `model_selection` and `utils.extmath` among them.
import sklearn.linear_model._coordinate_descent

ElasticNet = sklearn.linear_model.ElasticNet
KFold = sklearn.model_selection.KFold
_pre_fit = sklearn.linear_model._base._pre_fit
_alpha_grid = sklearn.linear_model._coordinate_descent._alpha_grid
enet_path = sklearn.linear_model._coordinate_descent.enet_path
safe_sparse_dot = sklearn.utils.extmath.safe_sparse_dot

__all__ = ["ElasticNetPath", "fit_settings", "shared_fits", "shared_path"]

#: `ElasticNetCV`'s settings as `impute.elastic_net_impute` has always called it.
L1_RATIO = 0.5
MAX_ITER = 2000
EPS = 1e-3
N_ALPHAS = 100
TOL = 1e-4


@contextmanager
def fit_settings() -> Iterator[None]:
    """scikit-learn's configuration for a block's fits: parameter validation off (the
    parameters are this module's constants) and the finiteness checks assumed (every
    design, response and weight is finite by construction: the tags are the finite rows).
    Neither changes a computed value."""
    with sklearn.config_context(assume_finite=True, skip_parameter_validation=True):
        yield


def design(X_train: np.ndarray, precompute: object) -> np.ndarray:
    """The training design ``enet_path`` is given: Fortran-ordered, as `_path_residuals`
    orders it, where the kernel without a Gram reads it; as it is where the Gram kernel
    runs, which reads only the Gram, ``Xy`` and ``y`` (the copy was a quarter of a fit)."""
    if isinstance(precompute, np.ndarray):
        return X_train
    return np.asfortranarray(X_train)


@dataclass
class _Fold:
    """One fold of a tag set's design: its rows, and, for an unweighted fit, the training
    design scikit-learn would build (`_path_residuals`), Fortran-ordered, and its Gram
    (None where the fold has no more rows than columns, so no Gram is used)."""

    train: np.ndarray
    test: np.ndarray
    X_test: np.ndarray
    X_train: np.ndarray | None = None
    X_train_f: np.ndarray | None = None
    gram: np.ndarray | None = None


@dataclass
class ElasticNetPath:
    """The fits of one tag set: ``X`` is the eigenvector design at the tags (C-ordered, as
    ``E[mask]`` gives it). Built once per distinct tag set of a block, it serves every
    Analysis observed there."""

    X: np.ndarray
    folds: list[_Fold] = field(init=False)

    def __post_init__(self) -> None:
        self.X = np.asarray(self.X, dtype=np.float64)
        n_obs = self.X.shape[0]
        cv = min(5, max(2, n_obs - 1))
        self.folds = [
            _Fold(train, test, self.X[test]) for train, test in KFold(cv).split(self.X)
        ]

    def _unweighted(self, fold: _Fold) -> _Fold:
        """``fold`` with its unweighted training design and Gram, computed once."""
        if fold.X_train_f is None:
            X_train = self.X[fold.train]
            n_samples, n_features = X_train.shape
            if n_samples > n_features:  # `_pre_fit`'s "auto"
                gram = np.empty((n_features, n_features), dtype=X_train.dtype, order="C")
                np.dot(X_train.T, X_train, out=gram)
                fold.gram = gram
            fold.X_train = X_train
            # The Gram kernel reads only the Gram, Xy and y: the design is ordered for the
            # kernel that reads it (`design`).
            fold.X_train_f = X_train if fold.gram is not None else np.asfortranarray(X_train)
        return fold

    def predict(self, E: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None) -> np.ndarray:
        """``ElasticNetCV(...).fit(X, y, sample_weight).predict(E)``, bit for bit."""
        y = np.ascontiguousarray(y, dtype=np.float64)
        sw = None if sample_weight is None else np.array(sample_weight, dtype=np.float64)
        alphas = _alpha_grid(
            self.X, y, l1_ratio=L1_RATIO, fit_intercept=False, positive=False, eps=EPS,
            n_alphas=N_ALPHAS, sample_weight=sw,
        )
        mse = np.mean(
            np.reshape([self._fold_mse(fold, y, sw, alphas) for fold in self.folds],
                       (1, len(self.folds), -1)),
            axis=1,
        )[0]
        best_alpha = alphas[np.argmin(mse)]
        model = ElasticNet(
            alpha=best_alpha, l1_ratio=L1_RATIO, fit_intercept=False, precompute=False,
            max_iter=MAX_ITER, tol=TOL, copy_X=False,
        )
        if sw is None:
            model.fit(self.X, y)
        else:
            # A weighted fit rescales its design in place (`copy_X=False`), and a one-column
            # design is the shared path's own, Fortran-ordered already, so scikit-learn
            # takes it uncopied: it gets a private copy, the one a wider design gets.
            model.fit(np.array(self.X, order="F"), y, sample_weight=sw)
        predicted: np.ndarray = model.predict(E)
        return predicted

    def _fold_mse(
        self, fold: _Fold, y: np.ndarray, sw: np.ndarray | None, alphas: np.ndarray
    ) -> np.ndarray:
        """`sklearn.linear_model._coordinate_descent._path_residuals` for one fold."""
        y_train, y_test = y[fold.train], y[fold.test]
        if sw is None:
            self._unweighted(fold)
            assert fold.X_train is not None
            precompute: object = "auto" if fold.gram is None else fold.gram
            X_train, y_train, X_offset, y_offset, X_scale, precompute, Xy = _pre_fit(
                fold.X_train, y_train, None, precompute, fit_intercept=False, copy=False,
                check_gram=False,
            )
            X_train_f = fold.X_train_f
            sw_train = sw_test = None
        else:
            sw_train, sw_test = sw[fold.train], sw[fold.test]
            sw_train *= fold.train.shape[0] / np.sum(sw_train)
            X_train, y_train, X_offset, y_offset, X_scale, precompute, Xy = _pre_fit(
                self.X[fold.train], y_train, None, "auto", fit_intercept=False, copy=False,
                sample_weight=sw_train,
            )
            X_train_f = design(X_train, precompute)
        _, coefs, _ = enet_path(
            X_train_f, y_train, l1_ratio=L1_RATIO, eps=EPS, alphas=alphas,
            precompute=precompute, Xy=Xy, copy_X=False, coef_init=None, verbose=False,
            return_n_iter=False, positive=False, check_input=False, X_offset=X_offset,
            X_scale=X_scale, sample_weight=sw_train, tol=TOL, max_iter=MAX_ITER,
            random_state=None, selection="cyclic",
        )
        coefs = coefs[np.newaxis, :, :]
        y_offset = np.atleast_1d(y_offset)
        y_test = y_test[:, np.newaxis]
        intercepts = y_offset[:, np.newaxis] - np.dot(X_offset, coefs)
        residues = safe_sparse_dot(fold.X_test, coefs) - y_test[:, :, np.newaxis]
        residues += intercepts
        if sw_test is None:
            this_mse = (residues**2).mean(axis=0)
        else:
            this_mse = np.average(residues**2, weights=sw_test, axis=0)
        mean: np.ndarray = this_mse.mean(axis=0)
        return mean


#: How many tag sets' designs a block keeps (`shared_fits`): a Dense block's unweighted
#: Analyses mostly share a few, and each holds its folds' training designs twice (C and
#: Fortran order), up to 16 MB each at 10,000 tags and 200 components.
_SHARED_TAG_SETS = 4


@dataclass
class _Shared:
    """The block's eigenvectors (by identity: the array its fits are given) and its tag
    sets' paths, least recently used first."""

    eigenvectors: np.ndarray
    paths: OrderedDict[bytes, ElasticNetPath] = field(default_factory=OrderedDict)


_SHARED: ContextVar[_Shared | None] = ContextVar("shared_elastic_net_paths", default=None)


@contextmanager
def shared_fits(eigenvectors: np.ndarray) -> Iterator[None]:
    """Within this, the fits on ``eigenvectors`` (this very array) share each tag set's
    folds, training designs and Gram matrices (`shared_path`): one LD block's fits, whose
    Analyses a Dense source mostly observes at the same rows."""
    token = _SHARED.set(_Shared(eigenvectors))
    try:
        yield
    finally:
        _SHARED.reset(token)


def shared_path(eigenvectors: np.ndarray, E: np.ndarray, mask: np.ndarray) -> ElasticNetPath:
    """The path of the tags ``mask`` on the design ``E`` (``eigenvectors``' fitted columns):
    the block's, shared, inside `shared_fits` on ``eigenvectors``, else a path of its own.
    Sharing changes no value: a path computes what a fresh one would (`ElasticNetPath`)."""
    shared = _SHARED.get()
    if shared is None or shared.eigenvectors is not eigenvectors:
        return ElasticNetPath(E[mask])
    key = mask.tobytes() + repr(E.shape).encode()
    path = shared.paths.get(key)
    if path is None:
        path = ElasticNetPath(E[mask])
        shared.paths[key] = path
        while len(shared.paths) > _SHARED_TAG_SETS:
            shared.paths.popitem(last=False)
    else:
        shared.paths.move_to_end(key)
    return path
