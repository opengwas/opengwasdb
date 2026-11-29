"""gnomAD's sex karyotypes for a benchmark, read by their one reader (#519).

`scripts/ld/make_sex_file.karyotypes` parses `gnomad_sex_imputation`'s `sex_karyotype` from the
HGDP+1kGP subset's sample metadata into plink's SEX codes (`opengwasdb.ld.build.alleles`'
`MALE`, `FEMALE`, `UNKNOWN`). A benchmark takes them from there rather than parse the metadata
again, or read a file some other run wrote.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts" / "ld"


def sex_codes(meta: Path) -> dict[str, str]:
    """Each sample's SEX code (`alleles.MALE`, `FEMALE` or `UNKNOWN`), by IID."""
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    make_sex_file = importlib.import_module("make_sex_file")
    return dict(make_sex_file.karyotypes(meta))
