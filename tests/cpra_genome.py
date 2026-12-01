"""A small GRCh38 Byte Genome for the 0.4.0 build tests (#517), worked by hand.

Contigs 1 and 3 are each `LENGTH` bases of a background pattern, with `WINDOW` written
from 1-based position `START`. The window sits at a realistic position, because a build
drops a GRCh38 site the real assembly has no sequence at (chr1 begins with 10 kb of `N`).
Contig 3 carries the same window, so an hg19 source on chr3 lifted by a forward identity
chain (`liftover_fixtures.write_two_strand_chain`) lands on the same bases.

Each base of the window, by 1-based position (`START` + i - 1 for `WINDOW[i - 1]`):

    100001 G  100002 A  100003 T  100004 C  100005 A  100006 A  100007 A  100008 A
    100009 G  100010 T  100011 C  100012 A  100013 C  100014 A  100015 C  100016 A
    100017 G  100018 G  100019 T  100020 T  100021 A  100022 C  100023 G  100024 T

so `AAAA` at 100005-100008 is a homopolymer anchored by `C` at 100004: a deletion of one
`A` anywhere in it is left-aligned to `100004:CA:C`.
"""

from __future__ import annotations

from pathlib import Path

from ogquery.genome import ByteGenome, write_byte_genome

LENGTH = 200_000
START = 100_001
WINDOW = "GATCAAAAGTCACACAGGTTACGTACGT"
#: The background; position ``p`` outside the window holds ``BACKGROUND[(p - 1) % 4]``.
BACKGROUND = "TGCA"


def contig() -> str:
    """One contig's bases."""
    bases = (BACKGROUND * (LENGTH // len(BACKGROUND) + 1))[:LENGTH]
    at = START - 1
    return bases[:at] + WINDOW + bases[at + len(WINDOW) :]


def write_genome(path: Path) -> Path:
    """Write the genome at ``path`` (and its sidecar), asserting it holds the window."""
    bases = contig()
    write_byte_genome(
        path,
        [("1", [bases]), ("3", [bases])],
        assembly="GRCh38",
        provenance={"source": {"path": "tests/cpra_genome.py"}},
    )
    with ByteGenome.open(path) as genome:
        assert genome.fetch("1", START - 1, START + 23) == WINDOW[:24]
        assert genome.fetch("1", 100_003, 100_008) == "CAAAA"
        assert genome.fetch("3", 100_016, 100_017) == "G"
    return path
