"""The largest SE an `int8_residual` plane can decode for each Analysis, from its model and
the frequencies it predicts from, without decoding a cell (ADR 0122 §13).

A residual plane holds ``log(se) = c0 + c1 log(2 f (1 - f)) + code * step`` (spec §6a),
``c0`` and ``c1`` per Analysis in its `se_coefficients`. Multiplying every SE by a factor
moves ``c0`` by its log (`store.effect_rescale`), and so moves every cell the model predicts;
a release holds no SE above `SE_FLOAT16_MAX` (65,504, spec §15). Decoding the cells to see
is a read of the whole plane, its frequencies decoded beside it: on OGS-00009 about
35 minutes at 32 workers, for a correction that takes about a minute. This bounds them instead.

- **A predicted cell's code** is at most 127: the two lowest codes are `SE_MISSING` and
  `SE_EXCEPTION`, and an exception's exact SE is judged where it is multiplied.
- **Its frequency** is one the plane decodes: an observed cell's is within the EAF codes'
  range (`EAF_CODE_MIN` to `EAF_CODE_MAX` steps) of its variant's `eaf_baseline` on the
  logit scale, an imputed cell's is its variant's `eaf_reference`, an exceptional one's is
  in `eaf_exception_value`, and a `float16` frequency is one of that type's values in (0, 1).
- **So** ``log(2 f (1 - f))``, at most ``log(1/2)``, is at least its value at the most
  extreme of those frequencies (it is concave in f), and the largest SE the model can decode
  for an Analysis follows from its ``c0`` and the sign of its ``c1``.

These are 1-D arrays, one value a variant: about 5 seconds on OGS-00009. The bound is an
upper bound, not a count: an Analysis whose bound crosses 65,504 may hold no cell that does.
On OGS-00009 the largest bound is 105.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from opengwasdb.store.open import open_store
from opengwasdb.store_reader.encoding.codec import (
    EAF_BASELINE,
    EAF_EXCEPTION_VALUE,
    EAF_REFERENCE,
    expit,
    logit,
)
from opengwasdb.store_reader.encoding.plan import EAF_CODE_MAX, EAF_CODE_MIN, StoreEncoding

__all__ = ["largest_decodable"]

#: The largest code of a predicted cell (an `int8`'s largest).
_CODE_MAX = int(np.iinfo(np.int8).max)
_LOG_HALF = math.log(0.5)
#: The frequencies a `float16` plane can hold in (0, 1) nearest its ends.
_FLOAT16_ENDS = np.asarray(
    [np.finfo(np.float16).smallest_subnormal, np.nextafter(np.float16(1), np.float16(0))],
    dtype=np.float32,
)
_FREQUENCY_LEAVES = (EAF_BASELINE, EAF_REFERENCE, EAF_EXCEPTION_VALUE)


def largest_decodable(component: Path, coefficients: str) -> np.ndarray:
    """Per Analysis, the largest SE a predicted cell of the residual plane(s) that decode with
    ``coefficients`` (its path in ``component``'s `data.zarr`) can decode to, as the plane
    stands (module docstring)."""
    release = open_store(component)
    group = release.arrays()
    parent = coefficients.rpartition("/")[0]
    encoding = _encoding_of(release, group, parent)
    model = np.asarray(group[coefficients][:], dtype=np.float64)
    least = _least_log_variance(component / "data.zarr", group, parent, encoding)
    slope = model[:, 1]
    with np.errstate(invalid="ignore", over="ignore"):
        predicted = model[:, 0] + np.where(slope < 0, slope * least, slope * _LOG_HALF)
        largest: np.ndarray = np.exp(predicted + _CODE_MAX * encoding.se.step)
    return largest


def _encoding_of(release: Any, group: Any, parent: str) -> StoreEncoding:
    """An Indexed Variant Subset's own encoding, which it declares; else the component's."""
    if parent.startswith("indexed_subsets/"):
        return StoreEncoding.from_manifest(dict(group[parent].attrs)["encoding"])
    encoding: StoreEncoding = release.manifest.encoding
    return encoding


def _least_log_variance(
    root: Path, group: Any, parent: str, encoding: StoreEncoding
) -> float:
    """The least ``log(2 f (1 - f))`` of any frequency a cell under ``parent`` decodes, or
    ``-inf`` where nothing bounds them."""
    found = [_FLOAT16_ENDS] if encoding.eaf.kind == "float16" else []
    for path in _frequency_arrays(root, parent):
        values = np.asarray(group[path][:], dtype=np.float32)
        if path.rpartition("/")[2] == EAF_BASELINE:
            centre = logit(values)
            values = np.concatenate([
                expit(centre + EAF_CODE_MIN * encoding.eaf.step),
                expit(centre + EAF_CODE_MAX * encoding.eaf.step),
            ]).astype(np.float32)  # fmt: skip
        found.append(values)
    if not found:
        return -math.inf
    f = np.concatenate(found).astype(np.float64)
    f = f[np.isfinite(f) & (f > 0) & (f < 1)]
    return float(np.log(2.0 * f * (1.0 - f)).min()) if len(f) else -math.inf


def _frequency_arrays(root: Path, parent: str) -> list[str]:
    """Each array under ``parent`` that holds frequencies a cell can decode, by its path in
    the group: the planes it holds share them, a subset's own included."""
    base = root / parent
    found = []
    for meta in sorted(base.rglob("zarr.json")):
        if meta.parent.name in _FREQUENCY_LEAVES and json.loads(
            meta.read_text(encoding="utf-8")
        ).get("node_type") == "array":
            found.append(meta.parent.relative_to(root).as_posix())
    return found
