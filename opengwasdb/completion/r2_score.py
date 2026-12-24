"""Each fill's r2_pred score: how much of a target's variance a block's observed tags
predict (epic #556, ADR 0116).

The score is computed on the components the block's Z fit keeps (#579): its eigensystem
at the fit's variance share, capped at ``max_components`` where one is set. A score on
more of the block's LD than the fit used (the 95% basis the score had before) credits
the fit with accuracy it does not have: on the Pan-UKB EUR panel with the fit capped at
200, fills scored 0.8-0.9 achieved 0.51 on UK Biobank and 0.29 on FinnGen
(`docs/benchmark-output/opengwasdb_579_completion_calibration.html`). The basis is shrunk
toward independence by ``2 / sqrt(panel n)``, the block's own sample count from its
CPRA-native panel's manifest (`PanelSampleCounts`). With ``w`` the shrunk, oriented basis
and ``d`` its row variance, a target ``t``'s score given tags ``T`` weighted by ``a`` is

    r2 = d_t - w_t' (I + sum_T a w w' / (1 - a d))^-1 w_t,

which `predicted_r2` computes.

The tag weight is ``a = min(1, n / reference_n)``, the same weight the elastic net
fits by; without a source N every tag has ``a = 1``. ``reference_n`` is the largest N an
Analysis that keeps per-variant N stores, and every other Analysis's recorded
``sample_size`` (ruling 2, amended for #587 on 14 December; `reference_sample_sizes`).
"""

from __future__ import annotations

import importlib
from collections import OrderedDict
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import Protocol, cast

import numpy as np

from opengwasdb.build.phenotype_sd import usable_sample_sizes
from opengwasdb.model.analyses import Analysis, spell_reference_n

__all__ = [
    "ReferenceNMissing",
    "ReferenceSampleSizes",
    "ScoreBasis",
    "predicted_r2",
    "reference_n_text",
    "reference_sample_sizes",
    "sample_size_reference_n",
    "score_basis",
]

class ReferenceNMissing(ValueError):
    """An Analysis that has fills to fit records no usable ``sample_size``."""


#: How many tag sets' factors a block's basis keeps (`ScoreBasis.solved`): enough for the
#: few a Dense source's Analyses share, each a components-square matrix (stores#601).
_SOLVED_TAG_SETS = 4


@dataclass
class _Solved:
    """One tag set's Cholesky factor, and each target's quadratic form once solved (NaN
    until then), in block rows."""

    lower: np.ndarray
    forms: np.ndarray


@dataclass(frozen=True)
class ScoreBasis:
    """One block's score basis: ``w`` (rows by components) and its row variance ``d``.

    ``solved`` keeps the factors of the tag sets last scored, by tags and weights: a
    block's Analyses from one source mostly share them, and the factor is the score's
    whole cost (stores#601, 97% of a Pan-UKB EUR completion's time)."""

    w: np.ndarray
    d: np.ndarray
    solved: OrderedDict[tuple[bytes, bytes | None], _Solved] = field(
        default_factory=OrderedDict, init=False, repr=False, compare=False
    )


def score_basis(values: np.ndarray, vectors: np.ndarray, panel_n: int) -> ScoreBasis:
    """The score basis of the eigensystem a block's fit keeps: ``values`` and
    ``vectors``, its rows signed as the fit's are (#579).

    Each row's LD variance is scaled down to one where clipping negative eigenvalues
    left it above one, then shrunk by ``1 - 2 / sqrt(panel_n)``.
    """
    x = vectors * np.sqrt(np.maximum(values, 0.0))
    row_variance = np.einsum("ij,ij->i", x, x)
    x /= np.sqrt(np.maximum(1.0, row_variance))[:, None]
    x *= np.sqrt(1.0 - 2.0 / np.sqrt(panel_n))
    d = np.einsum("ij,ij->i", x, x)
    return ScoreBasis(x, d)


def predicted_r2(
    basis: ScoreBasis, tags: np.ndarray, targets: np.ndarray, weights: np.ndarray | None
) -> np.ndarray:
    """Each target's score given the tags (block row indices), each tag weighted by
    ``weights`` (``a``; None for one each). A tag set and weights scored before in this
    block reuse its factor and any target's form already solved (`ScoreBasis.solved`)."""
    a = np.ones(len(tags)) if weights is None else np.asarray(weights, dtype=np.float64)
    tags = np.asarray(tags, dtype=np.int64)
    targets = np.asarray(targets, dtype=np.int64)
    key = (tags.tobytes(), None if bool((a == 1.0).all()) else a.tobytes())
    solved = basis.solved.get(key)
    if solved is None:
        solved = _Solved(_factor(basis, tags, a), np.full(len(basis.d), np.nan))
        basis.solved[key] = solved
        while len(basis.solved) > _SOLVED_TAG_SETS:
            basis.solved.popitem(last=False)
    else:
        basis.solved.move_to_end(key)
    unsolved = np.unique(targets[np.isnan(solved.forms[targets])])
    if len(unsolved):
        solved.forms[unsolved] = _forms(solved.lower, basis.w[unsolved].T)
    scores: np.ndarray = basis.d[targets] - solved.forms[targets]
    return scores


def _factor(basis: ScoreBasis, tags: np.ndarray, a: np.ndarray) -> np.ndarray:
    """The Cholesky factor of ``I + sum over tags of a w w' / (1 - a d)``."""
    w, d = basis.w, basis.d
    rows = w[tags] * np.sqrt(a / (1.0 - a * d[tags]))[:, None]
    gram = rows.T @ rows
    gram.flat[:: len(gram) + 1] += 1.0
    return _linalg.cholesky(gram, lower=True, check_finite=False)


@dataclass(frozen=True)
class ReferenceSampleSizes:
    """Each Analysis to be completed's reference N by ``analysis_index``: the largest N it
    stores, where it keeps per-variant N, else its recorded ``sample_size``, whatever its
    ``sample_size_kind`` (ruling 2, #587); or, for one with neither (a ``sample_size`` that
    is blank, not a number, or not finite and positive), its name.

    No default stands in for a missing one: `of` refuses, naming the Analysis, when it
    is asked for the N of an Analysis that has fills to fit (§12.2), since a fill's
    beta, SE and effective N all scale by it. An Analysis that receives no fills
    completes without one.
    """

    sizes: Mapping[int, float]
    #: ``analysis_index`` -> ``"<analysis_id> ('<sample_size>')"`` of each without one.
    missing: Mapping[int, str]

    def __iter__(self) -> Iterator[int]:
        """Every Analysis to be completed, by ``analysis_index``, with an N or without."""
        return iter(sorted({*self.sizes, *self.missing}))

    def __contains__(self, analysis: object) -> bool:
        return analysis in self.sizes or analysis in self.missing

    def known(self, analysis: int) -> bool:
        """Whether ``analysis`` records a usable reference N."""
        return analysis in self.sizes

    def of(self, analysis: int) -> float:
        """``analysis``'s reference N; refused, by name, where it records none."""
        if analysis in self.missing:
            raise ReferenceNMissing(
                f"Analysis {self.missing[analysis]} has fills to fit but records no "
                "positive sample_size: each imputed cell's beta, SE and effective N scale by "
                "it. Record it in analyses.tsv and restart the completion with --overwrite: "
                "a checkpoint is bound to the sample sizes it was written with"
            )
        return self.sizes[analysis]

    def subset(self, analyses: Iterable[int]) -> ReferenceSampleSizes:
        """The same, for ``analyses`` only."""
        keep = set(analyses)
        return ReferenceSampleSizes(
            {i: n for i, n in self.sizes.items() if i in keep},
            {i: name for i, name in self.missing.items() if i in keep},
        )


def reference_sample_sizes(
    analyses: Iterable[tuple[int, Analysis]], largest: Mapping[int, float] | None = None
) -> ReferenceSampleSizes:
    """The `ReferenceSampleSizes` of ``analyses``, the ``(analysis_index, Analysis)`` that
    would receive fills: ``largest[index]``, the largest N the Analysis stores, where it
    keeps per-variant N (#587, owner ruling of 14 December), else its ``sample_size``.
    Refuses nothing: an Analysis with neither is refused only once it has fills to fit
    (`ReferenceSampleSizes.of`)."""
    sizes: dict[int, float] = {}
    missing: dict[int, str] = {}
    stored = largest or {}
    for index, analysis in analyses:
        n = (sample_size_reference_n(stored[index]) if index in stored
             else sample_size_reference_n(analysis.sample_size))
        if n is not None:
            sizes[index] = n
        else:
            missing[index] = f"{analysis.analysis_id} ({analysis.sample_size!r})"
    return ReferenceSampleSizes(sizes, missing)


def sample_size_reference_n(sample_size: str | float | None) -> float | None:
    """A recorded `sample_size` as a reference N: the number, where it reads as a finite
    positive one; None where it is blank, unreadable or not positive. The one reading of
    the rule a completion before #587 applied to every Analysis, which a splice restates
    for an older SOURCE (`splice_reference_n`)."""
    if sample_size is None:
        return None
    try:
        n = float(sample_size)
    except ValueError:
        return None
    return n if usable_sample_sizes(n) else None


def reference_n_text(
    reference_n: ReferenceSampleSizes | None, analysis: int, completed: bool
) -> str | None:
    """Analysis ``analysis``'s `completion_reference_n` (#587): its reference N, a whole
    count without a decimal point, blank where it was not completed or has none; None for a
    0.3 completion (``reference_n`` None), which records no column."""
    if reference_n is None:
        return None
    if not completed or not reference_n.known(analysis):
        return ""
    return spell_reference_n(reference_n.of(analysis))


class _Linalg(Protocol):
    """`scipy.linalg`, as far as the score's solve uses it: scipy publishes no type stubs, so
    the calls are declared here and checked (as `overview.py` binds scipy)."""

    def cholesky(self, a: np.ndarray, *, lower: bool, check_finite: bool) -> np.ndarray:
        """The Cholesky factor of a symmetric positive-definite matrix."""

    def solve_triangular(
        self, a: np.ndarray, b: np.ndarray, *, lower: bool, check_finite: bool
    ) -> np.ndarray:
        """``x`` with ``a x = b``, ``a`` triangular."""


_linalg = cast(_Linalg, importlib.import_module("scipy.linalg"))


def _forms(lower: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    """``v' (L L')^-1 v`` for each column ``v`` of ``vectors``, ``L`` the Cholesky factor
    ``lower``: a triangular solve, several times faster than a general one."""
    x = _linalg.solve_triangular(lower, vectors, lower=True, check_finite=False)
    forms: np.ndarray = np.einsum("ij,ij->j", x, x)
    return forms
