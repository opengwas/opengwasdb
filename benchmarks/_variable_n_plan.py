"""The variable-N calibration's plan: which Analyses and blocks are held out, and the
check every plan passes before evaluation reads a result (#595, protocol §5 and §10).

This module is the one owner of drawing a plan (`draw_selection`) and of checking one
(`load_plan`, `require_redrawn`). The protocol (`PROTOCOL_595`) fixes the selection rules,
the seed, the model and the tolerances; a plan is drawn under it and fixed by its sha256.
Evaluation reads the plan once, under that hash, and refuses it (`PlanRefused`) unless:
- it covers every ancestry of the protocol, and each Store in it is approved and complete;
- its model, exclusions and forced Analyses are the protocol's;
- its classes are disjoint, B and C (the controls) are both present, and every selected
  Analysis has frozen metadata of its own class;
- its blocks are unique and autosomal: R and E disjoint, each class-A Analysis's signal
  blocks outside R and no more than the protocol's count;
- it was drawn at the running engine revision;
and, once each release is open (`require_redrawn`), unless the release's content, the
byte genome and the panel hash to what the plan recorded and the whole selection, drawn
again from the release under the protocol's seeds, is the plan's. A plan's word is never
taken for its own membership. Nothing here substitutes a default for a missing input.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from benchmarks._variable_n_holdout import Tolerances
from opengwasdb.build.ordered_pool import ordered_map
from opengwasdb.completion.r2_score import sample_size_reference_n
from opengwasdb.model.digests import compute_file_sha256, files_sha256

#: Class A's strata of largest stored N / sample_size (protocol §5): half-open, and
#: excluding 1, which is class B.
STRATA = ((0.0, 0.5), (0.5, 0.95), (0.95, 1.0), (1.0, float("inf")))
#: Chromosomes outside the draw (protocol §5).
NOT_AUTOSOMAL = frozenset({"X", "Y", "MT"})


class PlanRefused(ValueError):
    """The plan, its hash, an approval or an input is missing or not what was approved."""


def analysis_classes(
    rows: Iterable[tuple[str, str, float, float | None]],
) -> dict[str, list[tuple[str, float]]]:
    """Each Analysis ``(analysis_id, sample_size_scope, sample_size, largest stored N)``
    by class, with its ratio largest / sample_size: A, a `variant_level` Analysis whose
    reference N the correction changed (ratio not 1); B, one it left alone; C, one that
    keeps no N (the unchanged controls)."""
    classes: dict[str, list[tuple[str, float]]] = {"A": [], "B": [], "C": []}
    for analysis_id, scope, sample_size, largest in rows:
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
    forced: Collection[str], rng: np.random.Generator,
) -> dict[str, Any]:
    """Draw a class's Analyses: the ``forced`` ones first, then ``allocation`` more, a count,
    or one per `STRATA` for class A (protocol §5: "GCST90239668 (forced) + 5"). A stratum
    short of its count gives all it has and carries the rest to the next stratum in order
    (then from the first, once); what is still short is the ``shortfall``. Members are drawn
    in id order from ``rng``, the Store's one Analysis stream (`draw_selection`), so a plan
    is reproducible from its seed."""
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


def signal_blocks(
    peaks: Mapping[str, float], position: Mapping[str, Any], exclude: Collection[str], k: int
) -> list[str]:
    """The ``k`` blocks holding an Analysis's strongest observed |z| (``peaks``, by block),
    outside the random set ``exclude``, walked by descending |z| with ties broken by
    genome ``position``: the signal stratum, reported apart (protocol §5)."""
    ranked = sorted((b for b in peaks if b not in exclude), key=lambda b: (-peaks[b], position[b]))
    return ranked[:k]


def autosomal(block_id: str) -> bool:
    return block_id.split("/", 1)[0] not in NOT_AUTOSOMAL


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
class BlockInventory:
    """The AFR comparison's own blocks, by identity, as the owner approves them (protocol
    §9's "18 + 3 blocks" and 21 probe dumps): the blocks whose fills the corrected rule lost
    (``lost``), those of them without r (``undefined``), the control blocks (``controls``),
    and the block each probe dump is the fit input of (``dumps``, by dump name). Only an
    approved inventory names them: none is inferred from a replay's own inputs."""

    lost: tuple[str, ...]
    undefined: tuple[str, ...]
    controls: tuple[str, ...]
    dumps: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class FrozenRegression:
    """What the AFR comparison observed, which a replay must reproduce, not merely some
    change (protocol §9; #595's issue text): the Analysis lost ``lost_cells`` stored fills,
    by variant identity, from ``lost_blocks`` blocks whose gate the corrected rule failed,
    ``undefined_blocks`` of them without r, and gained none; the control changed no
    block's count and no stored fill; on
    ``control_blocks`` control blocks the Analysis's codes rose and the control's stayed;
    and the ``probe_dumps`` dumped fit inputs refit, at ``reference_ns`` and each of
    ``scales``, to the recorded table, each at a reference N to the r replayed on its own
    block. Which blocks and dumps those are is the approved ``inventory``'s; without one,
    a replay can match every count but is never called reproduced. An inventory must hold
    these counts, each dump on one of its blocks."""

    analysis: str
    control: str
    lost_cells: int
    lost_blocks: int
    undefined_blocks: int
    control_blocks: int
    probe_dumps: int
    reference_ns: tuple[float, ...]
    scales: tuple[float, ...]
    inventory: BlockInventory | None = None

    def __post_init__(self) -> None:
        inv = self.inventory
        if inv is None:
            return
        names = [name for name, _ in inv.dumps]
        problems = [
            *([f"{len(set(inv.lost))} lost blocks, not {self.lost_blocks}"]
              if len(set(inv.lost)) != len(inv.lost) or len(inv.lost) != self.lost_blocks
              else []),
            *([f"undefined blocks {inv.undefined} are not {self.undefined_blocks} of the "
               "lost"] if len(set(inv.undefined)) != self.undefined_blocks
              or not set(inv.undefined) <= set(inv.lost) else []),
            *([f"{len(inv.controls)} control blocks, not {self.control_blocks}"]
              if len(set(inv.controls)) != self.control_blocks
              or set(inv.controls) & set(inv.lost) else []),
            *([f"{len(set(names))} dumps, not {self.probe_dumps}"]
              if len(set(names)) != len(names) or len(names) != self.probe_dumps else []),
            *([f"dumps on no block of it: {sorted(b for _, b in inv.dumps)}"]
              if not {b for _, b in inv.dumps} <= {*inv.lost, *inv.controls} else []),
        ]
        if problems:
            raise ValueError(f"the inventory is not the frozen regression's: {problems}")


@dataclass(frozen=True)
class Protocol:
    """The preregistered protocol a plan is drawn and evaluated under, its tolerances and
    bootstrap draws included: the command line offers no other."""

    name: str
    #: The protocol document's sha256: the plan names it, and evaluation checks it.
    document_sha256: str
    seed: int
    min_eligible: int
    random_blocks: int
    extension_blocks: int
    signal_blocks: int
    stores: Mapping[str, StoreProtocol]
    tolerances: Tolerances = field(default_factory=Tolerances)
    #: Each Store's evaluation limit (protocol §10, "3 h per Store, then abort with a
    #: partial record"): past it, its process is stopped wherever it is
    #: (`_variable_n_supervise.run_supervised`).
    store_hours: float = 3.0
    #: The AFR regression a replay reproduces (protocol §9); None, a protocol with none.
    regression: FrozenRegression | None = None


#: The 15 study-count Analyses, GCST011071 to GCST011086 but GCST011079 (protocol §5).
STUDY_COUNT = frozenset(f"GCST{n:06d}" for n in range(11071, 11087) if n != 11079)

#: The AFR comparison's block inventory, approved by the owner on 21 Dec 2026
#: (opengwas/opengwasdb#595, comment 7905813112), transcribed read-only from the artefacts
#: of `dryrun/587-refn` of the #579 orchestration, not from its report:
#: - ``lost``: the 18 blocks whose GCST90239668 imputed count went from more than 0 to 0
#:   in the completed releases' `completion_quality` (base, then new), 19,783 cells in
#:   all; no other block's count changed, either Analysis's;
#: - ``undefined``: the 3 of them without r under the corrected rule;
#: - ``controls``: the 3 other blocks dumped, where both Analyses impute under both rules;
#: - ``dumps``: the 21 dumps of `probe/`, the rows of `refit.txt`, each named for its block
#:   and its positions within it.
#: It is committed before `plan` and `replay-inputs` are run, since both bind the engine
#: revision.
_AFR_LOST = (
    "1/157303905-160499666",
    "14/66863805-70186600",
    "14/96096908-97646169",
    "16/24344311-26119504",
    "16/53043342-55682638",
    "16/84696752-85853990",
    "19/50549175-51460729",
    "19/6613333-8667046",
    "2/156072670-159347299",
    "2/233792846-235613517",
    "20/12037214-13707828",
    "4/23769405-25733420",
    "4/40199965-42214022",
    "6/123592379-126347894",
    "6/135614756-138017959",
    "6/19453617-21684705",
    "7/153804583-154760466",
    "7/80259194-82392081",
)
_AFR_CONTROLS = (
    "1/102190802-103548953",
    "1/103548953-105886179",
    "1/105886179-109703087",
)
AFR_INVENTORY = BlockInventory(
    lost=_AFR_LOST,
    undefined=("16/24344311-26119504", "20/12037214-13707828", "6/135614756-138017959"),
    controls=_AFR_CONTROLS,
    dumps=tuple((block.replace("/", "_"), block) for block in (*_AFR_LOST, *_AFR_CONTROLS)),
)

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
    regression=FrozenRegression(
        "GCST90239668", "GCST90239674", lost_cells=19_783, lost_blocks=18,
        undefined_blocks=3, control_blocks=3, probe_dumps=21,
        reference_ns=(29_612.0, 99_432.0), scales=(1.0, 3.0, 10.0),
        inventory=AFR_INVENTORY,
    ),
)


# ── Drawing (protocol §5) ────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Census:
    """What a Store offers a draw, read by the driver from the release: each Analysis
    ``(analysis_id, scope, sample_size as a reference N or None where it is not usable
    (`sample_size_reference_n`), largest stored N or None, completed by production)``;
    its panel blocks in genome order, with each one's position; and, given Analyses
    and blocks, each Analysis's largest observed |z| by block."""

    analyses: Sequence[tuple[str, str, float | None, float | None, bool]]
    blocks: Sequence[str]
    position: Mapping[str, Any]
    peaks: Callable[[Sequence[str], Sequence[str]], Mapping[str, Mapping[str, float]]]


def draw_selection(
    census: Census, rule: StoreProtocol, protocol: Protocol, store_no: int
) -> dict[str, Any]:
    """One Store's selection under ``protocol``, the same from the same release and seeds:
    - each Analysis production does not complete, the protocol excludes, or without a
      usable (finite, positive) sample_size, with its reason;
    - the population of each class and the Analyses drawn from it (`select_class`), A, B
      then C from one stream, ``default_rng([seed, 0, store_no])``; "all" takes the whole
      class and draws nothing;
    - R, the protocol's random blocks from the autosomes (seed ``[seed, 1, store_no]``),
      refused (`PlanRefused`) where the autosomes hold fewer;
    - E, the extension, from the rest (``[seed, 1, store_no, 1]``, protocol §8), kept
      apart from S;
    - S, up to the protocol's signal blocks per class-A Analysis outside R (`signal_blocks`).
    """
    excluded: dict[str, str] = {}
    rows = []
    for analysis_id, scope, sample_size, largest, completed in census.analyses:
        if analysis_id in rule.exclude:
            excluded[analysis_id] = "excluded by the protocol"
        elif not completed:
            excluded[analysis_id] = "not completed by production"
        elif sample_size is None or sample_size_reference_n(sample_size) is None:
            excluded[analysis_id] = "no usable sample_size"
        else:
            rows.append((analysis_id, scope, float(sample_size), largest))
    classes = analysis_classes(rows)
    analyses: dict[str, list[str]] = {}
    shortfall: dict[str, int] = {}
    stream = np.random.default_rng([protocol.seed, 0, store_no])
    for klass in ("A", "B", "C"):
        allocation = rule.allocation[klass]
        if allocation == "all":
            analyses[klass], shortfall[klass] = sorted(a for a, _ in classes[klass]), 0
            continue
        drawn = select_class(classes[klass], allocation, set(rule.forced.get(klass, ())),
                             stream)
        analyses[klass], shortfall[klass] = sorted(drawn["selected"]), drawn["shortfall"]
    pool = [b for b in census.blocks if autosomal(b)]
    random_blocks = _draw_blocks(pool, protocol.random_blocks, [protocol.seed, 1, store_no])
    if len(random_blocks) != protocol.random_blocks:
        raise PlanRefused(f"{len(pool)} autosomal blocks: fewer than the protocol's "
                          f"{protocol.random_blocks} random blocks")
    rest = [b for b in pool if b not in set(random_blocks)]
    extension = _draw_blocks(rest, protocol.extension_blocks, [protocol.seed, 1, store_no, 1])
    peaks = census.peaks(analyses["A"], pool) if analyses["A"] else {}
    signal = {a: signal_blocks(peaks[a], census.position, random_blocks, protocol.signal_blocks)
              for a in analyses["A"]}
    return {
        "excluded": dict(sorted(excluded.items())),
        "population": {k: len(v) for k, v in classes.items()},
        "analyses": analyses, "shortfall": shortfall,
        "blocks": {"R": random_blocks, "E": extension, "S": signal},
    }


def _draw_blocks(pool: Sequence[str], count: int, seed: list[int]) -> list[str]:
    take = min(count, len(pool))
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(list(pool), take, replace=False).tolist()) if take else []


# ── Binding the inputs ───────────────────────────────────────────────────────────────────


def _file_entry(root: Path, path: str) -> tuple[str, int, str]:
    """One file's path under ``root``, size and content digest (`compute_file_sha256`)."""
    file = Path(path)
    return file.relative_to(root).as_posix(), file.stat().st_size, compute_file_sha256(file)


def release_digest(root: Path, workers: int = 1) -> str:
    """The content of every file under a release, the nested Dense Component, its planes,
    maps and indexes included (`files_sha256` of each file's path, size and
    `compute_file_sha256`): one changed byte anywhere changes it. A linked directory is
    followed and bound under its link's path; a directory reached twice (a link loop, or
    two links to one place) and one that cannot be listed are refused, never skipped. The
    files are listed here and hashed file by file across ``workers`` forked processes
    (`ordered_map`), in listing order: the digest is the one process's."""
    root = Path(root)

    def refuse(exc: OSError) -> None:
        raise PlanRefused(f"{exc.filename}: cannot be listed to bind the release") from exc

    paths: list[str] = []
    seen: set[str] = set()
    for directory, _, names in os.walk(root, onerror=refuse, followlinks=True):
        real = os.path.realpath(directory)
        if real in seen:
            raise PlanRefused(f"{directory}: reached twice through links; bind it once")
        seen.add(real)
        paths.extend(str(Path(directory) / name) for name in names)
    if not paths:
        raise PlanRefused(f"{root}: no files to bind")
    return files_sha256(sorted(ordered_map(_file_entry, paths, workers, shared=root)))


def input_digests(root: Path, byte_genome: Path, workers: int = 1) -> dict[str, str]:
    """What a Store's evaluation reads, bound by content: the release (`release_digest`,
    over ``workers``) and the byte genome. The panel is bound by its own gate's digest
    beside these."""
    return {"release": release_digest(root, workers),
            "byte_genome": compute_file_sha256(byte_genome)}


# ── Checking a plan ──────────────────────────────────────────────────────────────────────


def _require(record: Mapping[str, Any], keys: Iterable[str], where: str) -> None:
    missing = [k for k in keys if k not in record]
    if missing:
        raise PlanRefused(f"{where}: the plan is incomplete, it records no {missing}")


_PLAN_KEYS = ("protocol", "seed", "min_eligible", "engine_rev", "stores")
#: What `require_redrawn` draws again from the release and compares.
REDRAWN = ("inputs", "panel_digest", "floors", "largest", "excluded", "population",
           "analyses", "shortfall", "frozen", "blocks")
_STORE_KEYS = ("label", "root", "ld_dir", "ancestry", "byte_genome", "max_components",
               "min_cor", "thresh", "approved", "exclude", "forced", *REDRAWN)


def load_plan(
    path: Path, sha256: str | None, protocol: Protocol, engine_rev: str
) -> dict[str, Any]:
    """The plan at ``path``, read once: its bytes are hashed and parsed. Refused unless its
    sha256 is ``sha256``, it was drawn at the running ``engine_rev`` under ``protocol``,
    it covers each of the protocol's Stores once, and each is complete, approved and
    agrees with the protocol (`_check_store`)."""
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
    require_coverage([s.get("label") for s in plan["stores"]], protocol)
    for store in plan["stores"]:
        _check_store(store, protocol)
    return plan


def require_coverage(labels: Sequence[Any], protocol: Protocol) -> None:
    """Refused unless ``labels`` name each of the protocol's Stores exactly once: every
    ancestry is evaluated (protocol §1), and none twice."""
    if sorted(map(str, labels)) != sorted(protocol.stores):
        raise PlanRefused(
            f"the plan covers Stores {sorted(map(str, labels))}, not the protocol's "
            f"{sorted(protocol.stores)} once each: every ancestry needs its own evidence"
        )


def _check_store(store: Mapping[str, Any], protocol: Protocol) -> None:
    """One Store of a plan, refused unless complete, approved, the protocol's, and its
    selection shaped as the protocol draws one (`_check_selection`)."""
    _require(store, _STORE_KEYS, f"Store {store.get('label')}")
    label = store["label"]
    rule = protocol.stores[label]
    if store["approved"] is not True:
        raise PlanRefused(f"{label}: {store['root']} is not approved for evaluation")
    for key in ("ancestry", "max_components", "min_cor", "thresh"):
        if store[key] != getattr(rule, key):
            raise PlanRefused(f"{label}: its {key} {store[key]!r} is not the protocol's "
                              f"{getattr(rule, key)!r}")
    if sorted(store["exclude"]) != sorted(rule.exclude):
        raise PlanRefused(f"{label}: its exclude list is not the protocol's")
    _require(store["inputs"], ("release", "byte_genome"), f"{label} inputs")
    _check_selection(label, store, rule, protocol)


def _check_selection(
    label: str, store: Mapping[str, Any], rule: StoreProtocol, protocol: Protocol
) -> None:
    analyses = store["analyses"]
    _require(analyses, ("A", "B", "C"), f"{label} analyses")
    selected = [a for klass in ("A", "B", "C") for a in analyses[klass]]
    if len(set(selected)) != len(selected):
        raise PlanRefused(f"{label}: an Analysis is selected twice, in one class or two")
    excluded = sorted(set(selected) & (rule.exclude | set(store["excluded"])))
    if excluded:
        raise PlanRefused(f"{label}: excluded Analyses {excluded} are selected")
    for klass, ids in rule.forced.items():
        if not set(ids) <= set(analyses[klass]) or store["forced"].get(klass) != list(ids):
            raise PlanRefused(f"{label}: forced class {klass} Analyses {list(ids)} are missing")
    for klass in ("A", "B", "C"):
        if not analyses[klass]:
            raise PlanRefused(f"{label}: no class {klass} Analysis is selected; B and C are "
                              "the controls, A the question")
    unfrozen = [a for k in ("A", "B", "C") for a in analyses[k]
                if store["frozen"].get(a, {}).get("class") != k]
    if unfrozen:
        raise PlanRefused(f"{label}: no frozen metadata of their own class for {unfrozen}")
    blocks = store["blocks"]
    _require(blocks, ("R", "E", "S"), f"{label} blocks")
    random_blocks, extension = blocks["R"], blocks["E"]
    for name, ids, cap in (("R", random_blocks, protocol.random_blocks),
                           ("E", extension, protocol.extension_blocks)):
        _check_blocks(label, name, ids, cap)
    if len(random_blocks) != protocol.random_blocks:
        raise PlanRefused(f"{label}: R holds {len(random_blocks)} random blocks, not the "
                          f"protocol's {protocol.random_blocks}")
    if set(random_blocks) & set(extension):
        raise PlanRefused(f"{label}: blocks are in both R and E")
    if sorted(blocks["S"]) != sorted(analyses["A"]):
        raise PlanRefused(f"{label}: the signal blocks are not one set per class-A Analysis")
    for analysis_id, ids in blocks["S"].items():
        _check_blocks(label, f"S of {analysis_id}", ids, protocol.signal_blocks)
        if set(ids) & set(random_blocks):
            raise PlanRefused(f"{label}: signal blocks of {analysis_id} are in R")


def _check_blocks(label: str, name: str, ids: Sequence[str], cap: int) -> None:
    if len(set(ids)) != len(ids):
        raise PlanRefused(f"{label}: blocks repeat within {name}")
    if len(ids) > cap:
        raise PlanRefused(f"{label}: {name} holds {len(ids)} blocks, over the protocol's {cap}")
    outside = [b for b in ids if not autosomal(b)]
    if outside:
        raise PlanRefused(f"{label}: {name} holds blocks off the autosomes: {outside}")


def require_redrawn(entry: Mapping[str, Any], redrawn: Mapping[str, Any]) -> None:
    """Refused unless every `REDRAWN` field of a plan's Store ``entry`` is the one drawn
    again from its open release (``redrawn``): the inputs' content and the panel's digest,
    the exclusions and populations, the selection and its frozen metadata, and the blocks."""
    changed = [key for key in REDRAWN if entry[key] != redrawn[key]]
    if changed:
        raise PlanRefused(
            f"{entry['label']}: the plan's {changed} are not what the release gives when "
            "drawn again under the protocol: the release or the plan is not the approved one"
        )
