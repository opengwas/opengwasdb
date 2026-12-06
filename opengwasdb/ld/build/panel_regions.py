"""The regions file of a legacy LD panel's autosomal blocks (#539, ADR 0115).

The EUR composite panel takes its autosomal blocks from the panel it replaces, the UKB EUR
panel (`/data/opengwasdb/reference/ld/EUR/<chrom>/<start>-<end>.*`, owner ruling 2 Dec 2026).
That panel has no regions file: its blocks are named by their files. `panel_regions` derives
one from the names of its `.ldeig.npz` files, so the same directory always gives the same
bytes, whose SHA-256 the panel then records in `rules.regions`:

    pixi run -e dev python -m opengwasdb.ld.build.panel_regions \\
        /data/opengwasdb/reference/ld/EUR ukb_eur_regions_hg38.tsv

It writes `chr start end`, tab-separated, chromosomes 1 to 22 in order and each one's blocks by
start, the form `cpra_panel.read_blocks` reads. A directory without all 22 autosomes, a
subdirectory that is not one, or a block file whose name is not `<start>-<end>`, with start at
most end, is refused, never skipped.
"""

from __future__ import annotations

import re
import sys
from collections.abc import Sequence
from pathlib import Path

from ogquery.ld.format import InputError

#: The autosomes a legacy panel holds, in the regions file's order.
AUTOSOMES: tuple[str, ...] = tuple(str(chrom) for chrom in range(1, 23))
#: The suffix of a legacy block's eigendecomposition: one file per block.
BLOCK_SUFFIX = ".ldeig.npz"
_NAME = re.compile(r"(\d+)-(\d+)")


def panel_regions(directory: Path) -> str:
    """The regions file of the autosomal blocks under `directory` (module docstring)."""
    found = _autosomes(directory)
    lines = ["chr\tstart\tend"]
    for chrom in AUTOSOMES:
        spans = sorted(_blocks(found[chrom]))
        if not spans:
            raise InputError(f"{found[chrom]}: no block ({BLOCK_SUFFIX})")
        lines += [f"{chrom}\t{start}\t{end}" for start, end in spans]
    return "\n".join(lines) + "\n"


def _autosomes(directory: Path) -> dict[str, Path]:
    """Each autosome's directory under `directory`; refused unless there is one for each of 1
    to 22 and no other."""
    found = {entry.name: entry for entry in directory.iterdir() if entry.is_dir()}
    other = sorted(set(found) - set(AUTOSOMES))
    missing = [chrom for chrom in AUTOSOMES if chrom not in found]
    if other or missing:
        raise InputError(
            f"{directory}: a legacy panel holds a directory per autosome, 1 to 22; it has "
            f"{other} besides and lacks {missing}"
        )
    return found


def _blocks(directory: Path) -> list[tuple[int, int]]:
    spans = []
    for path in directory.iterdir():
        if not path.name.endswith(BLOCK_SUFFIX):
            continue
        name = path.name.removesuffix(BLOCK_SUFFIX)
        match = _NAME.fullmatch(name)
        if match is None or int(match[2]) < int(match[1]):
            raise InputError(f"{path}: a block is named <start>-<end>, start at most end")
        spans.append((int(match[1]), int(match[2])))
    return spans


def main(argv: Sequence[str] | None = None) -> int:
    """`python -m opengwasdb.ld.build.panel_regions PANEL_DIR OUT`: write the regions file of
    PANEL_DIR's blocks to OUT, which must not exist."""
    directory, out = (Path(arg) for arg in (argv if argv is not None else sys.argv[1:]))
    if out.exists():
        raise InputError(f"{out} exists: a regions file is written once")
    out.write_text(panel_regions(directory))
    return 0


__all__ = ["AUTOSOMES", "BLOCK_SUFFIX", "main", "panel_regions"]

if __name__ == "__main__":
    raise SystemExit(main())
