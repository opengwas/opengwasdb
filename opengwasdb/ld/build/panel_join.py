"""Join finished CPRA-native panels of one ancestry into one (#516, ADR 0120).

A composite is generated in one run (`cpra_panel.generate_composite`). Pan-UKB's non-European LD
cannot be: its matrices are terabytes, fetched, decomposed and deleted a chromosome at a time, so
each chromosome is a panel of its own, and X, Y and MT come from the ancestry's HGDP+1kGP panel.
A join decomposes nothing. It takes each input's blocks as they are, their files hard-linked (or
copied, across file systems), under one manifest whose blocks name their own sources, and
publishes it only once the one gate has hashed every file against it.

Each input gives the chromosomes it is asked for, or all it holds, and a chromosome comes from
one input: two giving one is refused, never settled by their order, so a chromosome missing from
one input is never filled from another unasked.
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
import shutil
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ogquery.ld.format import InputError

from opengwasdb.completion.ld_panel import open_cpra_panel_at
from opengwasdb.ld.build.cpra_panel import GeneratedPanel, SourceGenome
from opengwasdb.ld.format import cpra_panel as fmt
from opengwasdb.store.open import DestinationExistsError, staged_named_group

#: The rules every input shares: one panel has one of each.
_SHARED_RULES = ("mac_min", "mac_min_haploid", "samples", "stored_variance", "block_bounds")


@dataclass(frozen=True)
class PanelInput:
    """One finished panel, its ancestry's directory (`<root>/<ancestry>`), and the chromosomes it
    gives: all it holds where empty."""

    path: Path
    chromosomes: tuple[str, ...] = ()


@dataclass(frozen=True)
class _Taken:
    """An input's manifest, its file's SHA-256, and the blocks and chromosomes taken of it."""

    path: Path
    sha256: str
    provenance: fmt.PanelProvenance
    blocks: dict[str, fmt.BlockRecord]
    empty: list[str]
    chromosomes: list[str]


def join_panels(inputs: Sequence[PanelInput], root: Path, *, ancestry: str) -> GeneratedPanel:
    """Write `root/ancestry`, the panel of every input's chosen blocks, and return its provenance
    and digest. Refused before any file is linked where an input is of another ancestry, Byte
    Genome or rule than the first, holds no block on a chromosome asked of it, or gives a
    chromosome another input gives. The joined panel passes the one gate, which hashes every
    file, before it is published, or is not published."""
    if not inputs:
        raise InputError("a panel is joined from at least one panel")
    taken = [_take(each) for each in inputs]
    _require_one_panel(taken, ancestry)
    provenance = _joined(taken, ancestry)
    final = root / ancestry
    if final.exists():
        raise InputError(f"{final} exists: a panel is written once, never over another")
    root.mkdir(parents=True, exist_ok=True)
    try:
        with staged_named_group(final) as work:
            for each in taken:
                _link_blocks(each, work)
            (work / fmt.PROVENANCE_FILE).write_text(
                json.dumps({fmt.PROVENANCE_KEY: provenance}, indent=1, sort_keys=True) + "\n"
            )
            genome = SourceGenome(provenance["sequence_digest"])
            gated = open_cpra_panel_at(work.resolve(), ancestry, genome)
    except DestinationExistsError as exists:
        raise InputError(f"{final} exists: a panel is written once, never over another") from exists
    return GeneratedPanel(provenance, gated.digest)


def _chromosome(block: str) -> str:
    return block.split("/", 1)[0]


def _take(given: PanelInput) -> _Taken:
    """`given`'s manifest, read once, and what it gives (`_chosen`)."""
    path = given.path / fmt.PROVENANCE_FILE
    try:
        data = path.read_bytes()
    except FileNotFoundError as missing:
        raise InputError(f"{given.path} is not a CPRA-native panel: it holds no {path.name}") \
            from missing
    provenance = fmt.parse_provenance(json.loads(data), str(path))
    chosen = _chosen(given, provenance)
    return _Taken(
        given.path, hashlib.sha256(data).hexdigest(), provenance,
        {name: provenance["blocks"][name] for name in _on(chosen, provenance["blocks"])},
        _on(chosen, provenance["empty_blocks"]), sorted(chosen),
    )


def _on(chromosomes: set[str], blocks: Iterable[str]) -> list[str]:
    return [name for name in blocks if _chromosome(name) in chromosomes]


def _chosen(given: PanelInput, provenance: fmt.PanelProvenance) -> set[str]:
    """The chromosomes `given` gives: those asked of it, refused where it holds no block on one,
    or every one its manifest names."""
    held = set(map(_chromosome, provenance["blocks"]))
    absent = sorted(set(given.chromosomes) - held)
    if absent:
        raise InputError(f"{given.path} holds no block on chromosome {', '.join(absent)}")
    return set(given.chromosomes) or held | set(map(_chromosome, provenance["empty_blocks"]))


def _require_one_panel(taken: list[_Taken], ancestry: str) -> None:
    """Every input `ancestry`'s, on the first's Byte Genome and rules, giving chromosomes no
    other gives."""
    first, givers = taken[0], dict[str, Path]()
    for each in taken:
        record = each.provenance
        if record["ancestry"] != ancestry:
            raise InputError(f"{each.path} is a panel of {record['ancestry']!r}, not {ancestry!r}")
        _require_same("Byte Genome", first, each, "sequence_digest", record["sequence_digest"],
                      first.provenance["sequence_digest"])
        for rule in _SHARED_RULES:
            _require_same("rule", first, each, rule, record["rules"].get(rule),
                          first.provenance["rules"].get(rule))
        for chrom in each.chromosomes:
            if chrom in givers:
                raise InputError(
                    f"chromosome {chrom} is given by both {givers[chrom]} and {each.path}: name "
                    "the chromosomes each panel gives"
                )
            givers[chrom] = each.path


def _require_same(
    what: str, first: _Taken, each: _Taken, name: str, value: object, expected: object
) -> None:
    if value != expected:
        raise InputError(
            f"{each.path} and {first.path} are not of one {what}: {name} is {value!r} and "
            f"{expected!r}"
        )


def _joined(taken: list[_Taken], ancestry: str) -> fmt.PanelProvenance:
    """The joined panel's provenance: each source once, every block's `source` its place there."""
    from opengwasdb.version import __version__

    sources: list[fmt.SourceRecord] = []
    blocks: dict[str, fmt.BlockRecord] = {}
    for each in taken:
        blocks.update(_placed(each, sources))
    return {
        "format": fmt.FORMAT,
        "format_version": fmt.VERSION,
        "ancestry": ancestry,
        "sequence_digest": taken[0].provenance["sequence_digest"],
        "sources": sources,
        "rules": _rules(taken, {source["kind"] for source in sources}),
        "blocks": blocks,
        "empty_blocks": [name for each in taken for name in each.empty],
        "software": {"opengwasdb": __version__},
    }


def _placed(each: _Taken, sources: list[fmt.SourceRecord]) -> dict[str, fmt.BlockRecord]:
    """The input's blocks, each `source` its place in `sources`, where a source its blocks use is
    added if new; a source none of them uses is not the joined panel's."""
    theirs = each.provenance["sources"]
    used = sorted({block["source"] for block in each.blocks.values()})
    place = {index: _place(sources, theirs[index], each.path) for index in used}
    return {name: {**block, "source": place[block["source"]]}
            for name, block in each.blocks.items()}


def _rules(taken: list[_Taken], kinds: set[str]) -> dict[str, Any]:
    """The rules the inputs share, each source kind's method, their regions files, and in
    `joined_from` each input, its manifest's SHA-256 and its chromosomes."""
    first = taken[0].provenance["rules"]
    regions = (region for each in taken for region in each.provenance["rules"].get("regions", []))
    return {
        **{rule: first.get(rule) for rule in _SHARED_RULES},
        "ld": _methods(taken, kinds),
        "regions": _once(regions),
        "joined_from": [
            {"path": str(each.path), "manifest_sha256": each.sha256,
             "chromosomes": each.chromosomes}
            for each in taken
        ],
    }


def _place(sources: list[fmt.SourceRecord], source: fmt.SourceRecord, path: Path) -> int:
    """Where `source` stands in `sources`, added where it is new; refused where another record
    has its digest."""
    for index, held in enumerate(sources):
        if held["digest"] == source["digest"]:
            if held != source:
                raise InputError(f"{path} records source {source!r}, another records it {held!r}")
            return index
    sources.append(source)
    return len(sources) - 1


def _methods(taken: list[_Taken], kinds: set[str]) -> dict[str, str]:
    """How each kind of source gave its LD (`rules.ld`), refused where two inputs say it of one
    kind differently: one panel's blocks of a kind are made one way."""
    methods: dict[str, str] = {}
    for each in taken:
        for kind, method in each.provenance["rules"]["ld"].items():
            if kind in kinds and methods.setdefault(kind, method) != method:
                raise InputError(
                    f"{each.path}: its {kind} blocks' LD is {method!r}, another input's "
                    f"{methods[kind]!r}"
                )
    return methods


def _once(regions: Iterable[Any]) -> list[Any]:
    kept: list[Any] = []
    for region in regions:
        if region not in kept:
            kept.append(region)
    return kept


def _link_blocks(each: _Taken, work: Path) -> None:
    """The input's block files under `work`: linked, so a panel is not stored twice, or copied
    where the input is on another file system."""
    for block in each.blocks.values():
        for name in block["files"]:
            made = work / name
            made.parent.mkdir(exist_ok=True)
            try:
                os.link(each.path / name, made)
            except OSError as problem:
                if problem.errno != errno.EXDEV:
                    raise
                shutil.copyfile(each.path / name, made)


__all__ = ["PanelInput", "join_panels"]
