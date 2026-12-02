"""Two Dense VCF builds whose Pass 2 meets every case a Routing Key can, and their spills.

`tests/golden/pass2_spills.json` holds the spills these builds wrote at
`39c74f2`, when Pass 2 found each association's row by a binary search over its
Routing Key's bytes. Running this module writes the file again:

    pixi run -e dev python tests/pass2_fixtures.py

so a test comparing against it checks the integer key join against the search
it replaced, never the join against itself.

Both builds read the same two GWAS-VCF Analyses on GRCh38. Until #479 they were
declared hg19 and lifted by a chain that mapped chr2 onto its reverse strand,
chr3 onto itself and chr5 nowhere; a lift now refuses an indel (ADR 0108 §2),
and these rows hold indels, so they are given as the GRCh38 rows that lift
produced: chr2 mirrored and complemented, chr3 unchanged, chr5's unplaced rows
left out. This golden, written again by `39c74f2`'s code then, is unchanged
(`hybrid_pass2_fixtures`' lost the chr5 rows' off-reference keys). `two_pass` routes by the
sources' own union. `single_pass` routes by a
Variant Reference extracted from the first Analysis alone, so the second
Analysis's own sites are on no axis.
"""

from __future__ import annotations

import json
import sys
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest
from extraction_fixtures import extract_from_manifest

from opengwasdb.layouts.dense import build_vcf
from opengwasdb.variants.axis import VariantAxis

GOLDEN = Path(__file__).parent / "golden" / "pass2_spills.json"

#: 300 inserted bases: a Routing Key of more than 300 bytes.
LONG = "ACGT" * 75
INSERTED = "A" + LONG
#: The long deletion's reference allele, as one Analysis spells it.
DELETED = "A" + LONG

_HEADER = (
    "##fileformat=VCFv4.2\n"
    '##FILTER=<ID=PASS,Description="All filters passed">\n'
    '##FORMAT=<ID=ES,Number=A,Type=Float,Description="Effect size">\n'
    '##FORMAT=<ID=SE,Number=A,Type=Float,Description="Standard error">\n'
    '##FORMAT=<ID=AF,Number=A,Type=Float,Description="Allele frequency">\n'
    "##SAMPLE=<ID=STUDY1,StudyType=Continuous>\n"
    "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tSTUDY1\n"
)

#: ``(chrom, GRCh38 position, REF, ALT, ES, SE, AF)``, in file order.
Row = tuple[str, int, str, str, float, float, float]

ALPHA: list[Row] = [
    # hg19 2:1000:G:A and 2:2000:T:A, as the reverse-strand block placed them (#284).
    ("2", 999_001, "C", "T", 0.2, 0.1, 0.2),
    ("2", 998_001, "A", "T", 0.3, 0.1, 0.3),
    ("3", 1_000, "G", "A", 0.2, 0.1, 0.2),
    # A long insertion and a long deletion at one position: two variants.
    ("3", 5_000, "A", INSERTED, -0.1, 0.05, 0.1),
    ("3", 5_000, DELETED, "A", 0.3, 0.06, 0.02),
    # BMI_IRN's insertion and deletion of one repeat: two variants (ADR 0079).
    ("3", 6_000, "G", "GGGGCC", -0.00115727, 0.0135908, 0.00828552),
    ("3", 6_000, "GGGGCC", "G", 0.0226233, 0.05058, 0.000487289),
    # One site in lower and upper case, agreeing: one association, collapsed.
    ("3", 7_000, "c", "t", 0.5, 0.1, 0.4),
    ("3", 7_000, "C", "T", 0.5, 0.1, 0.4),
    # One site in two mixed-case spellings that disagree: both dropped.
    ("3", 8_000, "a", "G", 0.4, 0.1, 0.3),
    ("3", 8_000, "A", "g", 0.6, 0.1, 0.3),
    # An exact copy: collapsed.
    ("3", 9_000, "A", "G", 0.1, 0.1, 0.5),
    ("3", 9_000, "A", "G", 0.1, 0.1, 0.5),
    # A mixed-case deletion, which the other Analysis spells in upper case.
    ("3", 10_000, "acgT", "a", -0.2, 0.1, 0.25),
]

BETA: list[Row] = [
    ("2", 999_001, "c", "t", 0.25, 0.1, 0.2),
    ("3", 1_000, "G", "A", 0.25, 0.1, 0.2),
    ("3", 5_000, "a", INSERTED.lower(), -0.15, 0.05, 0.1),
    ("3", 6_000, "GGGGCC", "G", 0.02, 0.05, 0.0005),
    ("3", 10_000, "ACGT", "A", -0.3, 0.1, 0.25),
    # Sites only this Analysis names: on no axis of the single-pass build.
    ("3", 12_000, "T", "C", 0.9, 0.1, 0.6),
    ("3", 13_000, "A", "AT", 0.1, 0.1, 0.1),
    ("3", 13_000, "A", "AT", 0.2, 0.1, 0.1),
    ("3", 13_000, "AT", "A", 0.3, 0.1, 0.1),
]

ANALYSES = {"alpha": ALPHA, "beta": BETA}
BUILDS = ("two_pass", "single_pass")

#: The spill arrays `_spill_column` writes, in its order.
SPILL_ARRAYS = ("rows", "z", "se", "eaf")

Spills = dict[int, dict[str, np.ndarray]]


def write_vcf(
    path: Path, rows: list[Row], ids: list[str] | None = None
) -> Path:
    """A GWAS-VCF of ``rows``, each ``(chrom, position, REF, ALT, ES, SE, AF)``, each
    record's ID ``ids[i]`` (``.``, none, where not given)."""
    named = ["."] * len(rows) if ids is None else ids
    assert len(named) == len(rows)
    body = "".join(
        f"{chrom}\t{pos}\t{rsid}\t{ref}\t{alt}\t.\tPASS\t.\tES:SE:AF\t{es}:{se}:{af}\n"
        for (chrom, pos, ref, alt, es, se, af), rsid in zip(rows, named, strict=True)
    )
    path.write_text(_HEADER + body, encoding="utf-8")
    return path


def _manifest(directory: Path, names: list[str]) -> Path:
    lines = [
        "trait_id\tfile_path\ttrait_name\tn\tstored_effect_scale\toriginal_sd_method"
        "\toriginal_sd\tsource_assembly"
    ]
    for name in names:
        source = write_vcf(directory / f"{name}.vcf", ANALYSES[name])
        lines.append(f"{name}\t{source}\t{name}\t1000\tsd\tdeclared_standardised\t\thg38")
    manifest = directory / f"manifest-{'-'.join(names)}.tsv"
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return manifest


@contextmanager
def captured_spills(monkeypatch: pytest.MonkeyPatch) -> Iterator[Spills]:
    """Every column `_spill_column` writes while the block runs, by column.

    The build runs in this process (one worker), so the spill is seen exactly
    as it is handed to the writer, before the writer's own refusal.
    """
    spills: Spills = {}
    write = build_vcf._spill_column

    def capture(spill_dir: Path, col_idx: int, *arrays: np.ndarray) -> None:
        spills[col_idx] = {
            name: np.array(array, copy=True)
            for name, array in zip(SPILL_ARRAYS, arrays, strict=True)
        }
        write(spill_dir, col_idx, *arrays)

    monkeypatch.setattr(build_vcf, "_spill_column", capture)
    yield spills


def build(directory: Path, which: str) -> Path:
    """Build ``which`` of `BUILDS` under ``directory``; returns the Store."""
    directory.mkdir(parents=True, exist_ok=True)
    manifest = _manifest(directory, list(ANALYSES))
    reference = None
    if which == "single_pass":
        reference = directory / "alpha.variant-ref.tsv.gz"
        extract_from_manifest(_manifest(directory, ["alpha"]), reference)
    store = directory / f"{which}.opengwasdb"
    build_vcf.build_dense_from_vcf_manifest(
        manifest, store, store_id="s", release_id="r", variant_reference=reference,
    )
    return store


def axis(store: Path) -> list[str]:
    return [variant.alid for variant in VariantAxis(store).all()]


def pinned(spills: Spills, alids: list[str]) -> dict[str, object]:
    """What the golden file records of one build: its axis, and each column's
    spill arrays with their dtypes."""
    return {
        "alids": alids,
        "columns": {
            str(col): {
                name: {"dtype": str(array.dtype), "values": array.tolist()}
                for name, array in arrays.items()
            }
            for col, arrays in sorted(spills.items())
        },
    }


def write_golden(path: Path, builds: tuple[str, ...], build_one, capture, axis_of, pin) -> None:
    """Build each of ``builds`` with ``build_one`` under ``capture``, and write
    what ``pin`` records of its spills and axis to ``path``. Both golden files'
    generators call this with their own build, capture and pin."""
    golden = {}
    with tempfile.TemporaryDirectory() as tmp, pytest.MonkeyPatch.context() as patch:
        for which in builds:
            with capture(patch) as spills:
                store = build_one(Path(tmp) / which, which)
            golden[which] = pin(spills, axis_of(store))
    path.write_text(json.dumps(golden, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {path}")


def _write_golden() -> None:
    write_golden(GOLDEN, BUILDS, build, captured_spills, axis, pinned)


if __name__ == "__main__":
    _write_golden()
    sys.exit(0)
