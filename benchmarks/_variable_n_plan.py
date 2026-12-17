"""The variable-N calibration's plan: which Analyses and blocks are held out, and the
gate evaluation passes before it reads anything (#595, protocol §5 and §10).

The plan is written before evaluation and fixed by its sha256. Evaluation reads it only
under that hash, with every input approved and holding the manifest the plan names. A
missing hash, approval, input or manifest stops evaluation (`PlanRefused`). Nothing here
substitutes a default for a missing approval.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Collection, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

#: Class A's strata of largest stored N / sample_size (protocol §5): half-open, and
#: excluding 1, which is class B.
STRATA = ((0.0, 0.5), (0.5, 0.95), (0.95, 1.0), (1.0, float("inf")))


class PlanRefused(ValueError):
    """The plan, its hash, an approval or an input is missing or not what was approved."""


def analysis_classes(
    rows: Iterable[tuple[str, str, float, float | None]], exclude: Collection[str] = ()
) -> dict[str, list[tuple[str, float]]]:
    """Each Analysis ``(analysis_id, sample_size_scope, sample_size, largest stored N)``
    by class, with its ratio largest / sample_size: A, a `variant_level` Analysis whose
    reference N the correction changed (ratio not 1); B, one it left alone; C, one that
    keeps no N (the unchanged controls)."""
    classes: dict[str, list[tuple[str, float]]] = {"A": [], "B": [], "C": []}
    for analysis_id, scope, sample_size, largest in rows:
        if analysis_id in exclude:
            continue
        if scope != "variant_level":
            classes["C"].append((analysis_id, 1.0))
            continue
        if largest is None:
            raise ValueError(f"{analysis_id} keeps per-variant N but stores no largest N")
        ratio = largest / sample_size
        classes["B" if ratio == 1.0 else "A"].append((analysis_id, ratio))
    return classes


def _stratum(ratio: float) -> int:
    """The `STRATA` index of a class-A ratio."""
    if ratio == 1.0 or not ratio >= 0.0:
        raise ValueError(f"ratio {ratio} is in no class-A stratum")
    if ratio > 1.0:
        return len(STRATA) - 1
    return next(k for k, (lo, hi) in enumerate(STRATA) if lo <= ratio < hi)


def select_class(
    population: Sequence[tuple[str, float]], allocation: int | Sequence[int],
    forced: Collection[str], seed: Sequence[int],
) -> dict[str, Any]:
    """Draw a class's Analyses. ``allocation`` is a count, or one per `STRATA` for class A,
    counting the ``forced`` Analyses, drawn first. A stratum short of its count gives all it
    has and carries the rest to the next stratum in order (then from the first, once); what
    is still short is the ``shortfall``. Members are drawn in id order from
    ``default_rng(seed)``, so a plan is reproducible from its seed."""
    single = isinstance(allocation, int)
    want = [int(allocation)] if single else [int(a) for a in allocation]
    members: list[list[str]] = [[] for _ in want]
    for analysis_id, ratio in sorted(population):
        members[0 if single else _stratum(ratio)].append(analysis_id)
    selected: list[str] = []
    for analysis_id in sorted(forced):
        k = next((i for i, m in enumerate(members) if analysis_id in m), None)
        if k is None:
            raise ValueError(f"forced Analysis {analysis_id} is not in this class")
        members[k].remove(analysis_id)
        selected.append(analysis_id)
        want[k] -= 1
    rng = np.random.default_rng(list(seed))

    def draw(k: int, need: int) -> int:
        take = min(need, len(members[k]))
        drawn = rng.choice(members[k], take, replace=False).tolist() if take else []
        members[k] = [m for m in members[k] if m not in drawn]
        selected.extend(drawn)
        return take

    carry = 0
    for k in range(len(want)):
        need = max(0, want[k]) + carry
        carry = need - draw(k, need)
    for k in range(len(want)):
        if carry:
            carry -= draw(k, carry)
    return {"selected": selected, "shortfall": carry}


def signal_blocks(peaks: Mapping[str, float], exclude: Collection[str], k: int) -> list[str]:
    """The ``k`` blocks holding an Analysis's strongest observed |z| (``peaks``, by block),
    outside the random set ``exclude``: the signal stratum, reported apart (protocol §5)."""
    ranked = sorted((b for b in peaks if b not in exclude), key=lambda b: (-peaks[b], b))
    return ranked[:k]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_plan(path: Path, sha256: str | None) -> dict[str, Any]:
    """The plan at ``path``, refused unless its sha256 is ``sha256`` and each Store in it is
    marked approved, present, and holds the manifest the plan names."""
    path = Path(path)
    if not sha256:
        raise PlanRefused(f"{path}: no plan sha256 given; evaluation reads only a recorded plan")
    if not path.is_file():
        raise PlanRefused(f"{path}: the plan is missing")
    if _sha256(path) != sha256:
        raise PlanRefused(f"{path}: its sha256 is {_sha256(path)}, not the recorded {sha256}")
    plan: dict[str, Any] = json.loads(path.read_text())
    for store in plan["stores"]:
        label = store["label"]
        if store.get("approved") is not True:
            raise PlanRefused(f"{label}: {store['root']} is not approved for evaluation")
        manifest = Path(store["root"]) / "manifest.json"
        if not manifest.is_file():
            raise PlanRefused(f"{label}: {manifest} is missing")
        if _sha256(manifest) != store.get("manifest_sha256"):
            raise PlanRefused(
                f"{label}: {manifest} has sha256 {_sha256(manifest)}, not the plan's "
                f"{store.get('manifest_sha256')}: the release is not the one approved"
            )
    return plan
