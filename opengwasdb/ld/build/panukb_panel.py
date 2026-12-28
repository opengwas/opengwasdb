"""A completion panel of one ancestry's autosomes from Pan-UKB's published LD (#516, ADR 0121).

The matrix parts a panel needs are terabytes (AFR 2.2 TB, EAS 0.8 TB), more than need be held at
once. So the panel is built a chromosome at a time: its variants are lifted and cut into blocks
(`panukb_source.stage_chromosome`), its parts fetched, a panel of that chromosome generated, and
its parts deleted. The next chromosome is fetched while one is generated, so at most two
chromosomes' parts are held. The chromosomes are then joined (`panel_join.join_panels`).

A build is resumed by running it again with the same work directory: a chromosome whose panel is
finished is kept, if it is of this release, lift and block set, and refused otherwise.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ogquery.ld.format import InputError

from opengwasdb.ld.build.cpra_panel import (
    BlockSpan,
    GeneratedPanel,
    Jobs,
    generate_panel,
)
from opengwasdb.ld.build.importing.download import (
    Fetch,
    Parts,
    PinnedHttps,
    atomic_json,
    listing,
    parts_prefix,
)
from opengwasdb.ld.build.panel_join import PanelInput, join_panels
from opengwasdb.ld.build.panukb_source import (
    PanukbMatrixSource,
    Reference,
    Release,
    chromosomes_of,
    stage_chromosome,
    stage_parts,
)
from opengwasdb.ld.format import cpra_panel as fmt

#: Seconds to wait for a connection to the bucket. Some connects hang even to an address that has
#: answered; one that succeeds takes well under a second, and a build makes thousands.
_CONNECT_TIMEOUT = 4.0


@dataclass(frozen=True)
class Resources:
    """What a build may use at once: the blocks decomposed (`Jobs`), the processes lifting
    variants and the parts downloaded."""

    jobs: Jobs = field(default_factory=lambda: Jobs(1, 4))
    lift_processes: int = 8
    downloads: int = 8


@dataclass(frozen=True)
class BlockSet:
    """The blocks a panel is cut into and the regions files they were read from."""

    spans: Sequence[BlockSpan]
    regions: Sequence[fmt.RegionsRecord] = ()


class _Build:
    """One build: its release, reference, work directory and resources."""

    def __init__(
        self, ancestry: str, reference: Reference, work: Path, resources: Resources, fetch: Fetch,
        regions: Sequence[fmt.RegionsRecord],
    ) -> None:
        self._regions = regions
        self._ancestry, self._reference, self._resources = ancestry, reference, resources
        self._work, self._fetch = work, fetch
        self._release = Release(ancestry, work / "release", fetch)
        self._source = self._release.record(reference.chain)

    def _listing(self) -> list[dict[str, Any]]:
        """Every part's name and size as the bucket lists them, read once for a work directory."""
        path = self._work / "parts.json"
        if not path.exists():
            atomic_json(path, listing(parts_prefix(self._release.group), self._fetch))
        found: list[dict[str, Any]] = json.loads(path.read_text())
        return found

    def finished(self, chrom: str, spans: Sequence[BlockSpan]) -> bool:
        """Whether `chrom`'s panel is made, refused where it is of another source or block set."""
        path = self._panel(chrom) / fmt.PROVENANCE_FILE
        if not path.exists():
            return False
        made = fmt.parse_provenance(json.loads(path.read_bytes()), str(path))
        blocks = set(made["blocks"]) | set(made["empty_blocks"])
        if made["sources"] != [self._source] or blocks != {span.name for span in spans}:
            raise InputError(
                f"{path.parent} is of another release, lift or block set: use a new work directory"
            )
        return True

    def _panel(self, chrom: str) -> Path:
        return self._work / "panels" / chrom / self._ancestry

    def fetch(self, chrom: str, spans: Sequence[BlockSpan]) -> Path:
        """The chromosome staged, and its matrix parts fetched beside it."""
        folder = self._work / "stages" / chrom
        record = stage_chromosome(self._release, self._reference, spans, folder,
                                  processes=self._resources.lift_processes)
        Parts(
            folder / "parts", self._listing(), fetch=self._fetch,
            prefix=parts_prefix(self._release.group),
        ).ensure_all(stage_parts(record), self._resources.downloads)
        return folder

    def generate(self, chrom: str, spans: Sequence[BlockSpan], folder: Path) -> None:
        """The chromosome's panel, its largest blocks first; its stage and parts then deleted."""
        with PanukbMatrixSource.open(folder) as source:
            largest = sorted(spans, key=lambda span: span.start - span.end)
            generate_panel(source, largest, self._panel(chrom).parent, ancestry=self._ancestry,
                           regions=self._regions, jobs=self._resources.jobs)
        shutil.rmtree(folder)

    def input(self, chrom: str) -> PanelInput:
        return PanelInput(self._panel(chrom))


def build_panukb_panel(
    blocks: BlockSet, out: Path, *, ancestry: str, reference: Reference, work: Path,
    resources: Resources | None = None, fetch: Fetch | None = None,
) -> GeneratedPanel:
    """Write `out/ancestry`, the panel of `blocks` from Pan-UKB's `ancestry` LD, and return its
    provenance and digest. Every file a build holds until then is under `work`."""
    if (out / ancestry).exists():
        raise InputError(f"{out / ancestry} exists: a panel is written once, never over another")
    build = _Build(ancestry, reference, work, resources or Resources(),
                   fetch or PinnedHttps(connect_timeout=_CONNECT_TIMEOUT), blocks.regions)
    by_chromosome = chromosomes_of(blocks.spans)
    todo = [(chrom, its) for chrom, its in by_chromosome.items() if not build.finished(chrom, its)]
    _generate_each(build, todo)
    return join_panels([build.input(chrom) for chrom in by_chromosome], out, ancestry=ancestry)


def _generate_each(build: _Build, todo: list[tuple[str, list[BlockSpan]]]) -> None:
    """Each chromosome generated in turn while the next is fetched."""
    with ThreadPoolExecutor(1) as ahead:
        fetched: list[Future[Path]] = []
        for place, (chrom, spans) in enumerate(todo):
            ready = fetched.pop() if fetched else ahead.submit(build.fetch, chrom, spans)
            folder = ready.result()
            if place + 1 < len(todo):
                fetched.append(ahead.submit(build.fetch, *todo[place + 1]))
            build.generate(chrom, spans, folder)


__all__ = ["BlockSet", "Resources", "build_panukb_panel"]
