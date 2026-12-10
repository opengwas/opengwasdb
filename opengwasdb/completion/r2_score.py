"""Each fill's r2_pred score: how much of a target's variance a block's observed tags
predict (epic #556, ADR 0116).

The score is computed on the block's LD at 95% retained variance (`SCORE_VARIANCE`;
the Z fit stays at 90%), shrunk toward independence by ``2 / sqrt(panel n)``, the
block's own sample count from its CPRA-native panel's manifest (`PanelSampleCounts`). With ``w``
the shrunk, oriented basis and ``d`` its row variance, a target ``t``'s score given
tags ``T`` weighted by ``a`` is

    r2 = d_t - w_t' (I + sum_T a w w' / (1 - a d))^-1 w_t,

which `predicted_r2` computes directly, or from a panel Gram cache's all-rows matrix
(`GramCache`) with the non-tags taken out, whichever touches fewer rows. The two
agree to rounding: a cache only saves time.

The tag weight is ``a = min(1, n / reference_n)``, the same weight the elastic net
fits by; without a source N every tag has ``a = 1``. ``reference_n`` is the
Analysis's recorded ``sample_size`` (ruling 2, `reference_sample_sizes`).
"""

from __future__ import annotations

import importlib
import json
from collections import OrderedDict
from collections.abc import Iterable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Protocol, cast

import numpy as np

from opengwasdb.build.phenotype_sd import usable_sample_sizes
from opengwasdb.completion.ld_panel import (
    LDBlock,
    eigendecomposition_sha256,
    load_ld_eigenvectors,
)
from opengwasdb.model.analyses import Analysis
from opengwasdb.model.digests import compute_file_sha256, files_sha256

__all__ = [
    "GRAM_CACHE_DIGEST_PARAM",
    "GRAM_CACHE_PARAM",
    "GRAM_CACHE_READY",
    "SCORE_VARIANCE",
    "GramCache",
    "GramCacheRefused",
    "ReferenceNMissing",
    "ReferenceSampleSizes",
    "ScoreBasis",
    "block_score_basis",
    "gram_cache_param",
    "predicted_r2",
    "recorded_gram_cache",
    "reference_sample_sizes",
    "score_basis",
]

#: The LD variance the score's basis retains; the Z fit keeps its own 0.90.
SCORE_VARIANCE = 0.95

#: The file a Gram cache's builder writes last, once every block is cached.
GRAM_CACHE_READY = "complete.json"

#: The key a completion's checkpoint (``build_params.json``) records its Gram cache under.
GRAM_CACHE_PARAM = "r2_gram_cache"

#: The key it records the SHA-256 of that cache's files under (`gram_cache_digest`).
GRAM_CACHE_DIGEST_PARAM = "r2_gram_cache_sha256"

#: How many of a cache's files are hashed at once: 34.5 GB of the EUR cache in 4 s, read warm.
_HASH_THREADS = 16

#: What a cache block must name, each equal to the panel block's own, to be bound to it.
_BINDING = ("eigendecomposition_sha256", "variance_target", "n_reference", "components")

#: How far a cached row variance may sit from the one the panel's eigendecomposition
#: gives before the cache is taken to describe another basis.
_ROW_VARIANCE_TOLERANCE = 1e-9
#: How far, relatively, a cached matrix's diagonal may sit from the basis's.
_GRAM_TOLERANCE = 1e-8


class ReferenceNMissing(ValueError):
    """An Analysis that has fills to fit records no usable ``sample_size``."""


class GramCacheRefused(ValueError):
    """A Gram cache that is not ready, or not of the panel block it is asked for."""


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
    """One block's score basis: ``w`` (rows by components), its row variance ``d``, and,
    from a Gram cache, ``I + sum over every row of w w' / (1 - d)`` (or None).

    ``solved`` keeps the factors of the tag sets last scored, by tags and weights: a
    block's Analyses from one source mostly share them, and the factor is the score's
    whole cost (stores#601, 97% of a Pan-UKB EUR completion's time)."""

    w: np.ndarray
    d: np.ndarray
    gram: np.ndarray | None = None
    solved: OrderedDict[tuple[bytes, bytes | None], _Solved] = field(
        default_factory=OrderedDict, init=False, repr=False, compare=False
    )


def score_basis(values: np.ndarray, vectors: np.ndarray, panel_n: int) -> ScoreBasis:
    """The basis of an eigendecomposition already truncated to `SCORE_VARIANCE`.

    Each row's LD variance is scaled down to one where clipping negative eigenvalues
    left it above one, then shrunk by ``1 - 2 / sqrt(panel_n)``: the panel cache's
    recipe, so the direct and cached scores share it.
    """
    x = vectors * np.sqrt(np.maximum(values, 0.0))
    row_variance = np.einsum("ij,ij->i", x, x)
    x /= np.sqrt(np.maximum(1.0, row_variance))[:, None]
    x *= np.sqrt(1.0 - 2.0 / np.sqrt(panel_n))
    d = np.einsum("ij,ij->i", x, x)
    return ScoreBasis(x, d)


def block_score_basis(block: LDBlock, panel_n: int, cache: GramCache | None) -> ScoreBasis:
    """``block``'s basis, its rows signed as the fit's are, bound to ``cache`` if given."""
    values, vectors = load_ld_eigenvectors(block, SCORE_VARIANCE, required=True)
    basis = score_basis(values, block.oriented_eigenvectors(vectors), panel_n)
    return basis if cache is None else cache.bind(block, panel_n, basis)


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
    """The Cholesky factor of ``I + sum over tags of a w w' / (1 - a d)``, directly or from
    the Gram cache, whichever touches fewer rows."""
    w, d = basis.w, basis.d
    reweighted = np.flatnonzero(a < 1.0)
    n_absent = len(d) - len(tags)
    if basis.gram is not None and n_absent + len(reweighted) < len(tags):
        gram = _cached_complement(basis, tags, a, reweighted)
    else:
        rows = w[tags] * np.sqrt(a / (1.0 - a * d[tags]))[:, None]
        gram = rows.T @ rows
        gram.flat[:: len(gram) + 1] += 1.0
    return _linalg.cholesky(gram, lower=True, check_finite=False)


def _cached_complement(
    basis: ScoreBasis, tags: np.ndarray, a: np.ndarray, reweighted: np.ndarray
) -> np.ndarray:
    """The cached all-rows matrix less every non-tag's term, and less the part of a
    down-weighted tag's term its weight takes away."""
    assert basis.gram is not None
    w, d = basis.w, basis.d
    absent = np.ones(len(d), dtype=bool)
    absent[tags] = False
    rows = w[absent] / np.sqrt(1.0 - d[absent])[:, None]
    gram = basis.gram - rows.T @ rows
    if len(reweighted):
        at = tags[reweighted]
        weight = a[reweighted]
        less = 1.0 / (1.0 - d[at]) - weight / (1.0 - weight * d[at])
        scaled = w[at] * np.sqrt(less)[:, None]
        gram -= scaled.T @ scaled
    return gram


@dataclass(frozen=True)
class GramCache:
    """A panel's Gram cache (``<directory>/<chr>/<block>.npz``, ready once its builder
    wrote `GRAM_CACHE_READY`): per block the all-rows matrix of the 95% basis, packed as
    its lower triangle, with what it was made from."""

    directory: Path

    @classmethod
    def open(cls, directory: str | Path) -> GramCache:
        """The cache at ``directory``, refused unless its builder marked it complete at
        `SCORE_VARIANCE`."""
        path = Path(directory)
        ready = path / GRAM_CACHE_READY
        try:
            record = json.loads(ready.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise GramCacheRefused(
                f"Gram cache {path} is not ready: it has no {GRAM_CACHE_READY}"
            ) from exc
        except ValueError as exc:
            raise GramCacheRefused(f"Gram cache {ready} cannot be read: {exc}") from exc
        if not isinstance(record, dict) or record.get("variance_target") != SCORE_VARIANCE:
            found = record.get("variance_target") if isinstance(record, dict) else record
            raise GramCacheRefused(
                f"Gram cache {path} was built at variance {found!r}, not {SCORE_VARIANCE}"
            )
        return cls(path)

    def block_path(self, block_id: str) -> Path:
        """Where the cache holds LD block ``block_id`` (``<chr>/<block>``): the one place
        `bind` reads a block from."""
        return self.directory / f"{block_id}.npz"

    def block_paths(self) -> list[Path]:
        """Every block the cache holds, each as `block_path` names it, in path order: each
        ``<chr>/<block>.npz`` under the cache, a chromosome directory or block that is a
        symlink included, since `bind` reads through one (#569 fix round 2)."""
        return sorted(
            path
            for chromosome in self.directory.iterdir() if chromosome.is_dir()
            for path in chromosome.glob("*.npz") if path.is_file()
        )

    def bind(self, block: LDBlock, panel_n: int, basis: ScoreBasis) -> ScoreBasis:
        """``basis`` with the block's cached matrix, once the cache is shown to be of
        this panel block: it names the SHA-256 of the block's eigendecomposition archive,
        `SCORE_VARIANCE`, the block's panel sample count and the basis's rank, each equal to
        the panel's, and its row variance and its matrix's diagonal are the basis's. A field
        it does not name is refused, never taken to match."""
        path = self.block_path(block.block_id)
        cached = _cached_arrays(path, self.directory, block)
        _require_binding(path, block, cached, {
            "eigendecomposition_sha256": _archive_sha256(block),
            "variance_target": SCORE_VARIANCE,
            "n_reference": panel_n,
            "components": basis.w.shape[1],
        })
        gram = _same_basis(cached.get("row_variance"), cached.get("gram_lower"), basis)
        if gram is None:
            raise GramCacheRefused(
                f"Gram cache {path} does not hold the basis of LD block {block.block_id}: "
                "its row variance or matrix differs from the panel's"
            )
        return replace(basis, d=cached["row_variance"].astype(np.float64), gram=gram)


def _archive_sha256(block: LDBlock) -> str:
    """The SHA-256 of the block's eigendecomposition archive, which a cache is bound by."""
    sha = eigendecomposition_sha256(block)
    if sha is None:
        raise GramCacheRefused(
            f"LD block {block.block_id} stores no eigendecomposition archive, so no Gram "
            "cache can be bound to it"
        )
    return sha


def _require_binding(
    path: Path, block: LDBlock, cached: Mapping[str, np.ndarray], expected: Mapping[str, Any]
) -> None:
    """Refuse a cache block that does not name each `_BINDING` field as the panel's."""
    for name in _BINDING:
        if name not in cached:
            raise GramCacheRefused(
                f"Gram cache {path} names no {name}, so it cannot be bound to LD block "
                f"{block.block_id}: refused, never taken to match"
            )
        found, value = cached[name].item(), expected[name]
        if found != value:
            raise GramCacheRefused(
                f"Gram cache {path} is not of LD block {block.block_id}: its {name} is "
                f"{found!r}, the panel's {value!r}"
            )


def _cached_arrays(path: Path, directory: Path, block: LDBlock) -> dict[str, np.ndarray]:
    try:
        with np.load(path, allow_pickle=False) as saved:
            return {name: saved[name] for name in saved.files}
    except FileNotFoundError as exc:
        raise GramCacheRefused(f"Gram cache {directory} holds no {block.block_id}") from exc


def _same_basis(
    row_variance: np.ndarray | None, lower: np.ndarray | None, basis: ScoreBasis
) -> np.ndarray | None:
    """The cached matrix, unpacked, where the cached row variance is the basis's and the
    matrix's diagonal is ``1 + sum over rows of w^2 / (1 - d)``, as the basis gives it
    (a check in the time the basis took to make); None where either is not."""
    k = basis.w.shape[1]
    if (
        row_variance is None or lower is None
        or row_variance.shape != basis.d.shape or lower.shape != (k * (k + 1) // 2,)
        or not np.allclose(row_variance, basis.d, rtol=0, atol=_ROW_VARIANCE_TOLERANCE)
    ):
        return None
    gram = np.zeros((k, k))
    gram[np.tril_indices(k)] = lower
    gram = gram + np.tril(gram, -1).T
    diagonal = 1.0 + np.einsum("ij,ij->j", basis.w, basis.w / (1.0 - basis.d)[:, None])
    if not np.allclose(np.diag(gram), diagonal, rtol=_GRAM_TOLERANCE, atol=0):
        return None
    return gram


@dataclass(frozen=True)
class ReferenceSampleSizes:
    """Each Analysis to be completed's reference N by ``analysis_index``: its recorded
    ``sample_size``, whatever its ``sample_size_kind`` (ruling 2), or, for one whose
    ``sample_size`` is blank, not a number, or not finite and positive, its name.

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


def reference_sample_sizes(analyses: Iterable[tuple[int, Analysis]]) -> ReferenceSampleSizes:
    """The `ReferenceSampleSizes` of ``analyses``, the ``(analysis_index, Analysis)`` that
    would receive fills. Refuses nothing: an Analysis without a usable ``sample_size`` is
    refused only once it has fills to fit (`ReferenceSampleSizes.of`)."""
    sizes: dict[int, float] = {}
    missing: dict[int, str] = {}
    for index, analysis in analyses:
        try:
            n = float(analysis.sample_size)
        except ValueError:
            n = float("nan")
        if usable_sample_sizes(n):
            sizes[index] = n
        else:
            missing[index] = f"{analysis.analysis_id} ({analysis.sample_size!r})"
    return ReferenceSampleSizes(sizes, missing)


def gram_cache_param(cache: Path | None) -> dict[str, str | None]:
    """The checkpoint's record of a completion's Gram cache: its absolute path, resolved when
    the completion starts, so a resume from any working directory opens the same cache; and
    the SHA-256 of what it holds (`gram_cache_digest`), so a resume is held to that cache."""
    if cache is None:
        return {GRAM_CACHE_PARAM: None}
    path = Path(cache).resolve()
    return {GRAM_CACHE_PARAM: str(path), GRAM_CACHE_DIGEST_PARAM: gram_cache_digest(path)}


def recorded_gram_cache(params: Mapping[str, Any]) -> Path | None:
    """The Gram cache a checkpoint's ``params`` record (`gram_cache_param`), or None; refused,
    by name, where it no longer holds what it held when the checkpoint was written, or the
    checkpoint records no digest of it (#569). The checkpoint's fills were scored by that
    cache, and a changed matrix entry passes every binding a block's cache is held to
    (`GramCache.bind`), so a resume reading it would mix scores from two caches."""
    recorded = params.get(GRAM_CACHE_PARAM)
    if recorded is None:
        return None
    path = Path(recorded)
    expected = params.get(GRAM_CACHE_DIGEST_PARAM)
    if expected is None:
        raise GramCacheRefused(
            f"This checkpoint names Gram cache {path} but records no {GRAM_CACHE_DIGEST_PARAM},"
            " so the cache its fills were scored by is unknown. Restart the completion with "
            "--overwrite"
        )
    if gram_cache_digest(path) != expected:
        raise GramCacheRefused(
            f"Gram cache {path} changed since this checkpoint was written: its fills were "
            "scored by the cache as it was. Restore the cache, or restart the completion "
            "with --overwrite"
        )
    return path


def gram_cache_digest(directory: Path) -> str:
    """The identity (`files_sha256`) of each file a completion reads of the Gram cache at
    ``directory``: its `GRAM_CACHE_READY` record and every block, as the cache lists them
    (`GramCache.block_paths`), so one changed byte of any block `bind` can read changes it.
    The cache is refused first unless it is ready (`GramCache.open`)."""
    cache = GramCache.open(directory)
    root = cache.directory
    files = [root / GRAM_CACHE_READY, *cache.block_paths()]
    with ThreadPoolExecutor(_HASH_THREADS) as pool:
        digests = list(pool.map(lambda path: compute_file_sha256(path, 1 << 20), files))
    return files_sha256(
        (path.relative_to(root).as_posix(), path.stat().st_size, digest)
        for path, digest in zip(files, digests, strict=True)
    )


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
