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
- **Its frequency** is one the decoder can hand it, and every array under the coefficients'
  group that holds one is taken in (`_sources`): an `int8_residual` plane's cells decode
  within the EAF codes' range (`EAF_CODE_MIN` to `EAF_CODE_MAX` steps) of their variant's
  `eaf_baseline` on the logit scale; a `float16` or `float32` plane's cells are their own
  values; an imputed cell's is its variant's `eaf_reference`; an exceptional one's is in
  `eaf_exception_value`. A Top-Hit tier's `eaf` copies a decoded cell's and is not read.
  An array of frequencies the module cannot classify (an `eaf`
  plane of another type, an `int8` plane with no baseline to decode by, an `eaf_*` array it
  does not know) leaves the frequencies unbounded, and the bound infinite: it never leaves
  one out.
- **So** ``log(2 f (1 - f))``, at most ``log(1/2)``, is at least its value at the frequency
  nearest 0 or 1, and only each array's least and greatest frequency strictly within (0, 1)
  is needed. A cell at exactly 0, 1 or NaN predicts no finite SE, and the decoder refuses
  one (`decode_se`). A residual endpoint is rounded to `float32` as the decoder rounds a
  cell; one that rounds to 0 or 1 stands for the cells just inside it, and becomes the
  nearest `float32` within (0, 1), never dropped.

Each array is reduced once, to its extrema, in units of whole inner chunks across the
builders' fork pool (`_UNIT_ELEMENTS` values a unit), an array two planes share included:
no worker holds more than a unit, and the parent only the extrema. The bound is an upper
bound, not a count: an Analysis whose bound crosses 65,504 may hold no cell that does.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from opengwasdb.build.ordered_pool import ordered_map
from opengwasdb.encoding.memory import pool_workers
from opengwasdb.store.banded_pass import OpensOnce
from opengwasdb.store.open import open_store
from opengwasdb.store_reader.arrays import inner_chunk_of
from opengwasdb.store_reader.encoding.codec import (
    EAF_BASELINE,
    EAF_EXCEPTION_INDEX,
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
#: The `float32` frequencies nearest 0 and 1 within (0, 1): where a rounded endpoint goes.
_INSIDE_LOW = float(np.nextafter(np.float32(0), np.float32(1)))
_INSIDE_HIGH = float(np.nextafter(np.float32(1), np.float32(0)))
#: The most values a worker reduces at once: 64 MiB of `float32`, about three times that
#: held while it is filtered.
_UNIT_ELEMENTS = 1 << 24
_PLANE = "eaf"
_TOP_HITS = "top_hits"
_KNOWN = (_PLANE, EAF_BASELINE, EAF_REFERENCE, EAF_EXCEPTION_VALUE, EAF_EXCEPTION_INDEX)

Extrema = tuple[float, float] | None


@dataclass(frozen=True)
class _Source:
    """An array a predicted cell's frequency can come from, and how: its own values, a
    baseline its cells' codes move within ``step`` logits a code, or nothing that bounds."""

    component: str
    path: str
    kind: str  # "values", "baseline" or "unbounded"
    step: float = 0.0


def largest_decodable(
    planes: Sequence[tuple[Path, str]], n_workers: int = 1
) -> list[np.ndarray]:
    """For each ``(component, coefficients)``, a residual plane's coefficients by their path
    in ``component``'s `data.zarr`, the largest SE a predicted cell of the plane(s) that
    decode with them can decode to, per Analysis, as they stand (module docstring)."""
    sources = {plane: _sources(*plane) for plane in planes}
    unique = sorted({(s.component, s.path) for found in sources.values() for s in found
                     if s.kind != "unbounded"})
    extrema = _extrema(unique, n_workers)
    return [_largest(component, coefficients, sources[(component, coefficients)], extrema)
            for component, coefficients in planes]


def _largest(
    component: Path, coefficients: str, sources: Sequence[_Source],
    extrema: Mapping[tuple[str, str], Extrema],
) -> np.ndarray:
    release = open_store(component)
    group = release.arrays()
    model = np.asarray(group[coefficients][:], dtype=np.float64)
    step = _encoding_of(release, group, coefficients.rpartition("/")[0]).se.step
    least = _least_log_variance(sources, extrema)
    slope = model[:, 1]
    with np.errstate(invalid="ignore", over="ignore"):
        predicted = model[:, 0] + np.where(slope < 0, slope * least, slope * _LOG_HALF)
        largest: np.ndarray = np.exp(predicted + _CODE_MAX * step)
    return largest


def _least_log_variance(
    sources: Sequence[_Source], extrema: Mapping[tuple[str, str], Extrema]
) -> float:
    """The least ``log(2 f (1 - f))`` of any frequency a predicted cell can decode from, or
    ``-inf`` where something leaves them unbounded or nothing bounds them."""
    if not sources or any(s.kind == "unbounded" for s in sources):
        return -math.inf
    ends = []
    for source in sources:
        found = extrema[(source.component, source.path)]
        if found is not None:
            ends.extend(_ends(source, *found))
    if not ends:
        return -math.inf
    f = np.asarray(ends, dtype=np.float64)
    return float(np.log(2.0 * f * (1.0 - f)).min())


def _ends(source: _Source, low: float, high: float) -> list[float]:
    """The frequencies nearest 0 and 1 a cell can decode from ``source``, whose values within
    (0, 1) run from ``low`` to ``high``."""
    if source.kind == "values":
        return [low, high]
    decoded = expit(np.asarray([logit(np.asarray([low]))[0] + EAF_CODE_MIN * source.step,
                                logit(np.asarray([high]))[0] + EAF_CODE_MAX * source.step]))
    least, most = (float(value) for value in decoded.astype(np.float32))
    return [least if least > 0.0 else _INSIDE_LOW, most if most < 1.0 else _INSIDE_HIGH]


def _encoding_of(release: Any, group: Any, parent: str) -> StoreEncoding:
    """An Indexed Variant Subset's own encoding, which it declares; else the component's."""
    if parent.startswith("indexed_subsets/"):
        return StoreEncoding.from_manifest(dict(group[parent].attrs)["encoding"])
    encoding: StoreEncoding = release.manifest.encoding
    return encoding


def _sources(component: Path, coefficients: str) -> list[_Source]:
    """Every array under the coefficients' group a predicted cell's frequency can come from
    (module docstring), and whether each bounds them."""
    release = open_store(component)
    group = release.arrays()
    arrays = _eaf_arrays(component / "data.zarr", coefficients.rpartition("/")[0])
    baselines = {path.rpartition("/")[0] for path in arrays
                 if path.rpartition("/")[2] == EAF_BASELINE}
    found = (_classified(release, group, path, baselines) for path in arrays)
    return [_Source(str(component), path, kind, step)
            for path, (kind, step) in zip(arrays, found, strict=True) if kind]


def _classified(release: Any, group: Any, path: str, baselines: set[str]) -> tuple[str, float]:
    """How the array at ``path`` bounds a cell's frequency (`_Source.kind`, and a baseline's
    step), or ``""`` where it holds none or is bounded elsewhere."""
    owner, _, leaf = path.rpartition("/")
    dtype = group[path].dtype
    if leaf == EAF_EXCEPTION_INDEX:
        return "", 0.0
    if leaf == EAF_BASELINE:
        return "baseline", _encoding_of(release, group, _subset_of(owner)).eaf.step
    if leaf == _PLANE and dtype == np.int8 and _decoded_by(owner, baselines):
        return "", 0.0  # its cells decode within its baseline's range, taken in there
    if leaf in _KNOWN and dtype.kind == "f":
        return "values", 0.0
    return "unbounded", 0.0


def _decoded_by(owner: str, baselines: set[str]) -> bool:
    """Whether an `int8` plane in group ``owner`` has a baseline in its group or one above
    (a Ragged release's `by_variant` plane decodes by its `ragged` group's)."""
    parts = owner.split("/") if owner else []
    return any("/".join(parts[:depth]) in baselines for depth in range(len(parts) + 1))


def _subset_of(owner: str) -> str:
    """The Indexed Variant Subset a group lies in (`indexed_subsets/<name>`), or ``""``."""
    parts = owner.split("/")
    return "/".join(parts[:2]) if parts[0] == "indexed_subsets" and len(parts) > 1 else ""


def _eaf_arrays(root: Path, parent: str) -> list[str]:
    """Each array under ``parent`` whose name says it holds frequencies (`eaf`, `eaf_*`), by
    its path in the group: the planes there share them, a subset's own included."""
    found = []
    for meta in sorted((root / parent).rglob("zarr.json")):
        leaf = meta.parent.name
        if _TOP_HITS in meta.parent.relative_to(root).parts:
            continue  # a Top Hit's frequency is a copy of a cell's, never decoded from
        if (leaf == _PLANE or leaf.startswith(f"{_PLANE}_")) and json.loads(
            meta.read_text(encoding="utf-8")
        ).get("node_type") == "array":
            found.append(meta.parent.relative_to(root).as_posix())
    return found


# ── Each array reduced once, to its extrema, across the workers ──────────────


@dataclass(frozen=True)
class _Reduce(OpensOnce):
    """What every worker holds: the components whose arrays it reduces, opened once in each
    process."""

    components: tuple[str, ...]

    def group(self, component: str) -> Any:
        opened: dict[str, Any] = self.opened(lambda: {})
        if component not in opened:
            opened[component] = open_store(Path(component)).arrays()
        return opened[component]


Unit = tuple[str, str, int, int]


def _extrema(arrays: Sequence[tuple[str, str]], n_workers: int) -> dict[tuple[str, str], Extrema]:
    """Each array's least and greatest value strictly within (0, 1), None where it holds
    none, from one read of it in units of whole inner chunks across the workers."""
    work = _Reduce(tuple(sorted({component for component, _ in arrays})))
    units = list(_units(work, arrays))
    widest = max((math.prod(_shape(work, unit)) for unit in units), default=0)
    workers = pool_workers(n_workers, 16 * widest, what="the SE bound's frequencies",
                           unit="frequency unit", units=len(units), result_bytes=64)
    found: dict[tuple[str, str], Extrema] = dict.fromkeys(arrays)
    for (component, path, _lo, _hi), reduced in zip(
        units, ordered_map(_reduce_unit, units, workers, shared=work), strict=True
    ):
        found[(component, path)] = _joined(found[(component, path)], reduced)
    return found


def _units(work: _Reduce, arrays: Sequence[tuple[str, str]]) -> Iterator[Unit]:
    """Each array's units: spans of its first axis, a whole number of inner chunks high, of
    at most `_UNIT_ELEMENTS` values across its other axes (one inner chunk where that is
    more)."""
    for component, path in arrays:
        array = work.group(component)[path]
        shape = tuple(int(n) for n in array.shape)
        if not shape or not shape[0]:
            continue
        height = inner_chunk_of(array)[0]
        across = max(math.prod(shape[1:]), 1)
        rows = max(height, (_UNIT_ELEMENTS // across) // height * height)
        for lo in range(0, shape[0], rows):
            yield component, path, lo, min(lo + rows, shape[0])


def _shape(work: _Reduce, unit: Unit) -> tuple[int, ...]:
    component, path, lo, hi = unit
    return (hi - lo, *(int(n) for n in work.group(component)[path].shape[1:]))


def _reduce_unit(work: _Reduce, unit: Unit) -> Extrema:
    component, path, lo, hi = unit
    values = np.asarray(work.group(component)[path][lo:hi]).ravel()
    inside = values[(values > 0) & (values < 1)]  # NaN is neither
    if not len(inside):
        return None
    return float(inside.min()), float(inside.max())


def _joined(held: Extrema, more: Extrema) -> Extrema:
    if held is None or more is None:
        return more if held is None else held
    return min(held[0], more[0]), max(held[1], more[1])
