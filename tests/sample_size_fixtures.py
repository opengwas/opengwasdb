"""What the per-variant N test studies share (ADR 0117, #585, #586): the Analysis whose
GWAS-VCF N varies, and how a test reads a release's manifest."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

#: The varying Analysis's GWAS-VCF rows ``(chrom, position, REF, ALT, ES, SE, AF)``, its
#: assembly, and each row's `SS` as spelt.
VARY_VCF: tuple[str, list[Any], list[str]] = ("hg19", [
    ("3", 100_009, "G", "A", 0.2, 0.1, 0.5),
    # GRCh38 carries C, the ALT, so the lift swaps it to 3:100011:C:T, its N kept.
    ("3", 100_011, "T", "C", 0.6, 0.1, 0.25),
    ("3", 100_003, "T", "C", 0.2, 0.1, 0.5),
    # SE 0: Admission drops the row, and its N 0.3, which would stop the build, with it.
    ("3", 100_010, "T", "C", 0.2, 0.0, 0.5),
    # Twice, agreeing: the rows collapse, and the first one's N is kept.
    ("3", 100_002, "A", "C", 0.2, 0.1, 0.5),
    ("3", 100_002, "A", "C", 0.2, 0.1, 0.5),
], ["1000", "2000.5", ".", "0.3", "3000", "4000"])


def manifest_of(path: Path) -> dict[str, Any]:
    """The manifest of the release, or component, at ``path``."""
    loaded: dict[str, Any] = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    return loaded
