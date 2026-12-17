"""The variable-N calibration's plan: which Analyses and blocks are held out, and the
gate evaluation passes before it reads anything (#595, protocol §5 and §10).

The protocol (`PROTOCOL_595`) fixes the selection rules, the seed and the model; a plan is
drawn under it and fixed by its sha256. Evaluation reads the plan once, under that hash,
and refuses it (`PlanRefused`) unless it is complete and agrees with the protocol:
- every Store approved, and known to the protocol;
- its model (the cap, the gate and thresh), exclusions and forced Analyses the protocol's;
- classes B and C both present, the controls;
- each input file holding the digest the plan recorded;
- the engine revision the plan was drawn at.
Nothing here substitutes a default for a missing approval or input.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from opengwasdb.model.digests import compute_file_sha256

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
    """Draw a class's Analyses: the ``forced`` ones first, then ``allocation`` more, a count,
    or one per `STRATA` for class A (protocol §5: "GCST90239668 (forced) + 5"). A stratum
    short of its count gives all it has and carries the rest to the next stratum in order
    (then from the first, once); what is still short is the ``shortfall``. Members are drawn
    in id order from ``default_rng(seed)``, so a plan is reproducible from its seed."""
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
    rng = np.random.default_rng(list(seed))

    def draw(k: int, need: int) -> int:
        take = min(need, len(members[k]))
        drawn = rng.choice(members[k], take, replace=False).tolist() if take else []
        members[k] = [m for m in members[k] if m not in drawn]
        selected.extend(drawn)
        return take

    carry = 0
    for k in range(len(want)):
        need = want[k] + carry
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


@dataclass(frozen=True)
class StoreProtocol:
    """One ancestry's part of the protocol (§1, §5): its model and its selection."""

    ancestry: str
    #: The Pan-UKB EUR cap; None for an uncapped (HGDP+1kGP) panel.
    max_components: int | None
    #: How many more to draw beside the forced, by class: A one per `STRATA`; "all", the
    #: whole class.
    allocation: Mapping[str, int | tuple[int, ...] | str]
    forced: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    exclude: frozenset[str] = frozenset()
    min_cor: float = 0.7
    thresh: float = 0.9


@dataclass(frozen=True)
class Protocol:
    """The preregistered protocol a plan is drawn and evaluated under."""

    name: str
    #: The protocol document's sha256: the plan names it, and evaluation checks it.
    document_sha256: str
    seed: int
    min_eligible: int
    random_blocks: int
    extension_blocks: int
    signal_blocks: int
    stores: Mapping[str, StoreProtocol]


#: The 15 study-count Analyses, GCST011071 to GCST011086 but GCST011079 (protocol §5).
STUDY_COUNT = frozenset(f"GCST{n:06d}" for n in range(11071, 11087) if n != 11079)

#: The approved protocol (`notes/595-protocol.md` of the #579 orchestration, its
#: tolerances approved by the owner on 17 Dec 2026). Evaluation on real Stores uses this
#: and nothing else.
PROTOCOL_595 = Protocol(
    name="opengwasdb#595 variable-N calibration",
    document_sha256="9f813c6518f4752bf0fdf9de3872e9f6f58787f4e2d868d34dbb0306563f157c",
    seed=595, min_eligible=50, random_blocks=40, extension_blocks=40, signal_blocks=5,
    stores={
        "EUR": StoreProtocol("EUR", 200, {"A": (3, 3, 1, 1), "B": 6, "C": 6},
                             exclude=STUDY_COUNT),
        "EAS": StoreProtocol("EAS", None, {"A": "all", "B": 5, "C": 6}),
        "AFR": StoreProtocol("AFR", None, {"A": (2, 1, 0, 2), "B": 3, "C": 6},
                             forced={"A": ("GCST90239668",), "B": ("GCST90239674",)}),
    },
)


def input_digests(root: Path, byte_genome: Path, *, hybrid: bool) -> dict[str, str]:
    """The sha256 (`compute_file_sha256`) of each file a Store's evaluation reads its
    Analyses and their metadata from: the release's manifest and analyses.tsv, a Hybrid's
    Dense Component's too, and the byte genome. Keys are paths under ``root``, or
    ``byte_genome``."""
    names = ["manifest.json", "analyses.tsv"]
    if hybrid:
        names += ["dense/manifest.json", "dense/analyses.tsv"]
    out = {name: compute_file_sha256(Path(root) / name) for name in names}
    out["byte_genome"] = compute_file_sha256(byte_genome)
    return out


def _require(record: Mapping[str, Any], keys: Iterable[str], where: str) -> None:
    missing = [k for k in keys if k not in record]
    if missing:
        raise PlanRefused(f"{where}: the plan is incomplete, it records no {missing}")


_PLAN_KEYS = ("protocol", "seed", "min_eligible", "engine_rev", "stores")
_STORE_KEYS = ("label", "root", "ld_dir", "ancestry", "byte_genome", "max_components",
               "min_cor", "thresh", "approved", "inputs", "panel_version", "exclude", "forced",
               "analyses", "frozen", "blocks")


def load_plan(
    path: Path, sha256: str | None, protocol: Protocol, engine_rev: str
) -> dict[str, Any]:
    """The plan at ``path``, read once: its bytes are hashed and parsed. Refused unless its
    sha256 is ``sha256``, it was drawn at the running ``engine_rev`` under ``protocol``,
    and each Store in it is complete, approved, agrees with the protocol and holds the
    input files the plan recorded (`_check_store`)."""
    path = Path(path)
    if not sha256:
        raise PlanRefused(f"{path}: no plan sha256 given; evaluation reads only a recorded plan")
    if not path.is_file():
        raise PlanRefused(f"{path}: the plan is missing")
    raw = path.read_bytes()
    found = hashlib.sha256(raw).hexdigest()
    if found != sha256:
        raise PlanRefused(f"{path}: its sha256 is {found}, not the recorded {sha256}")
    plan: dict[str, Any] = json.loads(raw)
    _require(plan, _PLAN_KEYS, str(path))
    expected = {"name": protocol.name, "document_sha256": protocol.document_sha256}
    if plan["protocol"] != expected:
        raise PlanRefused(f"{path}: drawn under protocol {plan['protocol']}, not {expected}")
    for key in ("seed", "min_eligible"):
        if plan[key] != getattr(protocol, key):
            raise PlanRefused(f"{path}: its {key} {plan[key]} is not the protocol's")
    if not engine_rev:
        raise PlanRefused("the running engine revision is unknown (not a git checkout)")
    if engine_rev.endswith("-dirty"):
        raise PlanRefused(
            f"engine revision {engine_rev}: the package or benchmarks have uncommitted "
            "changes; evaluate at the committed revision the plan was drawn at"
        )
    if plan["engine_rev"] != engine_rev:
        raise PlanRefused(
            f"{path}: drawn at engine revision {plan['engine_rev']}, not the running "
            f"{engine_rev}: evaluate at the revision the plan was drawn and approved at"
        )
    for store in plan["stores"]:
        _check_store(store, protocol)
    return plan


def _check_store(store: Mapping[str, Any], protocol: Protocol) -> None:
    """One Store of a plan, refused unless complete, approved, the protocol's, and on the
    inputs the plan recorded."""
    _require(store, _STORE_KEYS, f"Store {store.get('label')}")
    label = store["label"]
    if label not in protocol.stores:
        raise PlanRefused(f"{label}: the protocol has no Store {label}")
    rule = protocol.stores[label]
    if store["approved"] is not True:
        raise PlanRefused(f"{label}: {store['root']} is not approved for evaluation")
    for key in ("ancestry", "max_components", "min_cor", "thresh"):
        if store[key] != getattr(rule, key):
            raise PlanRefused(f"{label}: its {key} {store[key]!r} is not the protocol's "
                              f"{getattr(rule, key)!r}")
    if sorted(store["exclude"]) != sorted(rule.exclude):
        raise PlanRefused(f"{label}: its exclude list is not the protocol's")
    analyses = store["analyses"]
    _require(analyses, ("A", "B", "C"), f"{label} analyses")
    selected = [a for klass in ("A", "B", "C") for a in analyses[klass]]
    excluded = sorted(set(selected) & rule.exclude)
    if excluded:
        raise PlanRefused(f"{label}: excluded Analyses {excluded} are selected")
    for klass, ids in rule.forced.items():
        if not set(ids) <= set(analyses[klass]) or store["forced"].get(klass) != list(ids):
            raise PlanRefused(f"{label}: forced class {klass} Analyses {list(ids)} are missing")
    for klass in ("A", "B", "C"):
        if not analyses[klass]:
            raise PlanRefused(f"{label}: no class {klass} Analysis is selected; B and C are "
                              "the controls, A the question")
    unfrozen = [a for a in selected if a not in store["frozen"]]
    if unfrozen:
        raise PlanRefused(f"{label}: no frozen metadata for {unfrozen}")
    _require(store["blocks"], ("R", "E", "S"), f"{label} blocks")
    if sorted(store["blocks"]["S"]) != sorted(analyses["A"]):
        raise PlanRefused(f"{label}: the signal blocks are not one set per class-A Analysis")
    root = Path(store["root"])
    for name, digest in store["inputs"].items():
        file = Path(store["byte_genome"]) if name == "byte_genome" else root / name
        if not file.is_file():
            raise PlanRefused(f"{label}: input {file} is missing")
        if compute_file_sha256(file) != digest:
            raise PlanRefused(
                f"{label}: {name} has changed since the plan was drawn: the release is not "
                "the one approved"
            )
