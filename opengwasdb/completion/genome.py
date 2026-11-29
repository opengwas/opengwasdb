"""The Byte Genome a Reference Completion keys its panel by, and the sources it completes
(#517; store-format §2, §13 "Completing a 0.4.0 release", §21.4).

A 0.4.0 source is completed to 0.4.0, its panel rows keyed by CPRA against the Byte Genome
`--byte-genome PATH` names (`ld_panel.load_block`'s `genome`). `completion_genome` makes the
refusals spec §2 states once, before any association or variant is read:

- a 0.4.0 source with no Byte Genome: no 0.4.0 path settles a REF any other way;
- a Byte Genome that is not GRCh38's, or whose bytes are not what its sidecar records
  (`open_cpra_build`, `ByteGenome.verify`);
- a Byte Genome whose sequence digest is not the one the source's `cpra_normal_form` names,
  naming both;

and the one of §21.4 for a 0.4 package: a source older than 0.4.0, completed with a Byte
Genome, is refused by its `format_version`, saying to rebuild it at 0.4.0, as completing it
would place REF:ALT panel variants signed for ALT beside its A1-signed ones.

TEMPORARY (epic #525): a source older than 0.4.0 completed *without* a Byte Genome is still
completed to 0.3.0, as the builders still write 0.3.0 without one (`build/cpra_build.py`). The
epic's last engine slice retires 0.3.0 writing, and then the option is required of every
completion and every older source refused.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ogquery.genome import ByteGenome

from opengwasdb.build.cpra_build import BYTE_GENOME_OPTION, open_cpra_build
from opengwasdb.store_reader.format import UnsupportedFormatVersion, carries_cpra, cpra_normal_form
from opengwasdb.store_reader.manifest import StoreManifest


class ByteGenomeRequired(UnsupportedFormatVersion):
    """A 0.4.0 source asked to be completed with no Byte Genome (spec §2)."""


class ByteGenomeNotTheSources(ValueError):
    """A Byte Genome whose sequence digest is not the one the source's CPRAs were formed on
    (spec §2): a panel keyed against it would name other CPRAs than the source's."""


class OlderSourceRefused(UnsupportedFormatVersion):
    """A source older than 0.4.0 asked of a 0.4 completion (spec §21.4)."""


def recorded_genome(genome: CompletionGenome | None) -> str | None:
    """What a checkpoint's `build_params.json` records of ``genome``: its resolved path, which a
    resumed completion verifies again (`completion_genome`); None for a 0.3 source."""
    return None if genome is None else str(genome.path.resolve())


@dataclass(frozen=True)
class CompletionGenome:
    """The Byte Genome a 0.4.0 completion keys its panel by: its path, as the caller gave it,
    and the sequence digest computed from its bytes when it was verified.

    A block worker opens it again by ``path`` (`opened`), since a memory-mapped genome cannot
    be sent to a process; the block it reads is held to the plan's reading of the same block
    (`BlockPlacement.require`), which keyed every row through the verified handle."""

    path: Path
    digest: str

    def opened(self) -> ByteGenome:
        """The handle `completion_genome` verified, which a forked block worker inherits (a
        read-only mapping shares no file offset); one opened again by ``path`` in a process
        that did not verify it, as a block worker started otherwise would be."""
        handle = _OPENED.get(self.path)
        if handle is None:
            handle = _OPENED[self.path] = ByteGenome.open(self.path)
        return handle


#: The genomes this process has opened, by path: the verified handle first.
_OPENED: dict[Path, ByteGenome] = {}


def completion_genome(
    manifest: StoreManifest, byte_genome: str | Path | None, *, source: str
) -> CompletionGenome | None:
    """The Byte Genome a completion of the release ``manifest`` describes keys its panel by,
    verified, or None for a source older than 0.4.0 completed without one (the 0.3 path).

    Refuses, naming `--byte-genome`: a 0.4.0 source with none (`ByteGenomeRequired`); a source
    older than 0.4.0 with one (`OlderSourceRefused`, §21.4); and a genome that is not GRCh38's,
    not what its sidecar records, or not the sequence the source names
    (`ByteGenomeNotTheSources`), naming both digests (§2)."""
    # `_completes_cpra` first: it refuses a 0.4.0 source given no genome, and is True only
    # for one given a genome.
    if not _completes_cpra(manifest, byte_genome, source=source) or byte_genome is None:
        return None
    wanted = cpra_normal_form(manifest).sequence
    if wanted is None:  # a 0.4.0 manifest's form always names one (`parse_cpra_normal_form`)
        raise ByteGenomeRequired(f"{source}'s cpra_normal_form names no sequence (spec §2)")
    build = open_cpra_build(byte_genome)
    if build.digest != wanted.digest:
        build.genome.close()
        raise ByteGenomeNotTheSources(
            f"{BYTE_GENOME_OPTION} {byte_genome} has sequence digest {build.digest}, but "
            f"{source}'s CPRAs were formed on {wanted.digest} (its cpra_normal_form): a "
            "panel keyed against it would not name the source's CPRAs (spec §2)"
        )
    path = Path(byte_genome)
    stale = _OPENED.pop(path, None)
    if stale is not None and stale is not build.genome:
        stale.close()
    _OPENED[path] = build.genome
    return CompletionGenome(path, build.digest)


def _completes_cpra(
    manifest: StoreManifest, byte_genome: str | Path | None, *, source: str
) -> bool:
    """Whether a completion of ``manifest``'s release, given ``byte_genome`` or none, is a
    0.4.0 one; refusing a 0.4.0 source with none (spec §2) and an older one with one (§21.4).
    """
    version = manifest.format_version
    if not carries_cpra(version):
        if byte_genome is not None:
            raise OlderSourceRefused(
                f"{source} is format_version={version!r}, and a completion given "
                f"{BYTE_GENOME_OPTION} completes a 0.4.0 source only: completing it would place "
                "REF:ALT panel variants, signed for ALT, beside its A1-signed ones. Rebuild it at "
                f"0.4.0 (a build given {BYTE_GENOME_OPTION}) and complete the rebuilt release "
                "(spec §21.4)"
            )
        return False
    if byte_genome is None:
        raise ByteGenomeRequired(
            f"{source} is format_version={version!r}, keyed by CPRA: completing it needs "
            f"{BYTE_GENOME_OPTION} PATH, the Byte Genome its CPRAs were formed on, to key the "
            "panel's rows by (spec §2)"
        )
    return True


class CpraCompletionNotBuilt(UnsupportedFormatVersion):
    """A 0.4.0 source of a layout whose completion of 0.4.0 is not built (#517)."""


def refuse_cpra_layout(
    manifest: StoreManifest, byte_genome: str | Path | None, *, source: str, layout: str
) -> None:
    """The series refusals of `completion_genome` for a layout that completes only the 0.3
    series yet (Ragged, Hybrid), and the refusal of a 0.4.0 source given its Byte Genome:
    only Dense completes one. TEMPORARY (epic #525): no builder writes a 0.4.0 Ragged or
    Hybrid release yet (#517's builders slice, part 2), so there is none to build and test
    their completion of 0.4.0 against."""
    if _completes_cpra(manifest, byte_genome, source=source):
        raise CpraCompletionNotBuilt(
            f"{source} is a format 0.4.0 {layout} release: this build completes a 0.4.0 Dense "
            f"release only. {layout} completion of 0.4.0 lands with the 0.4.0 {layout} builder "
            "(#517, epic #525)"
        )
