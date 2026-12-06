"""An r2_pred Gram cache for a panel block, written in a test by the recipe of #526's builder
(``panel_cache.py`` ``block_cache``): 95% retained variance, rows above unit variance scaled
to one, shrinkage ``2 / sqrt(n)``. Never by the code under test."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from opengwasdb.completion.r2_score import GRAM_CACHE_READY


def write_gram_cache(
    cache: Path, block_id: str, archive: Path, n: int, **override: object
) -> Path:
    """The cache's archive for ``block_id`` from the eigendecomposition at ``archive``, and its
    ready marker. ``override`` replaces a field; an override of None leaves the field out."""
    with np.load(archive) as data:
        values, vectors = np.maximum(data["values"], 0), data["vectors"]
    k = int(np.searchsorted(values.cumsum(), 0.95 * values.sum()) + 1)
    x = vectors[:, :k] * np.sqrt(values[:k])
    row_variance = np.einsum("ij,ij->i", x, x)
    n_scaled_rows = int((row_variance > 1).sum())
    x /= np.sqrt(np.maximum(1, row_variance))[:, None]
    shrinkage = 2 / np.sqrt(n)
    row_variance = (1 - shrinkage) * np.minimum(1, row_variance)
    x *= np.sqrt((1 - shrinkage) / (1 - row_variance))[:, None]
    gram = x.T @ x
    gram.flat[:: k + 1] += 1
    arrays: dict[str, Any] = dict(
        eigendecomposition_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
        variance_target=0.95, shrinkage=shrinkage, n_reference=n, components=k,
        n_scaled_rows=n_scaled_rows, row_variance=row_variance,
        gram_lower=gram[np.tril_indices(k)],
    )
    arrays.update(override)
    path = cache / f"{block_id}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **{name: value for name, value in arrays.items() if value is not None})
    (cache / GRAM_CACHE_READY).write_text(json.dumps({"variance_target": 0.95}))
    return path
