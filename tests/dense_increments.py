"""A completed 0.4.0 Dense SOURCE and an Increment for it (ADR 0125 §2), built once through
the commands the Registry runs, for the tests of the Increment and of its splice.

SOURCE holds three Analyses on GRCh38: 520 SNVs on each of chromosomes 1 and 3, and the
panel's first three rows. Its completion adds the panel's other two, `ADDED_BY_PANEL`, which no
Analysis of it observed. The Increment holds one Analysis from a GRCh38 file, which observes one
of those two, and one from an hg19 file, lifted. Each file also has rows SOURCE's axis has no
place for.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from ogquery.release import open_release
from typer.testing import CliRunner

from opengwasdb.admission import admission_record_for
from opengwasdb.cli.main import app
from tests.cli_output import normalize_cli_output
from tests.cpra_genome import contig
from tests.cpra_hybrid_cases import _HEADER, _VCF, _row
from tests.dbsnp_writer_fixtures import dbsnp_writer_table, primary_genome
from tests.liftover_fixtures import write_two_strand_chain
from tests.pass2_fixtures import write_vcf
from tests.splice_releases import residual_se
from tests.test_cpra_completion import _project_on_the_first_eigenvector
from tests.test_cpra_panel_completion import _digest, native_panel

STORE_ID = "dense-fixture"
SOURCE_IDS = ("base-0", "base-1", "base-2")
INCREMENT_IDS = ("added-38", "added-19")
#: The panel's rows SOURCE's completion adds; `added-38` observes the first.
ADDED_BY_PANEL = ("1:100016:A:G", "1:100021:A:G")
#: Rows of each Increment file with no place on SOURCE's axis.
OFF_AXIS = {"added-38": 2, "added-19": 1}
_TAGS = [
    ("1", 100_003, "T", "C", 0.5, 0.1, 0.2), ("1", 100_004, "CA", "C", 0.3, 0.1, 0.3),
    ("1", 100_011, "C", "T", 0.4, 0.1, 0.7),
]
Row = tuple[str, int, str, str, float, float, float]


def _snvs(chromosome: str, start: int = 101_000, n: int = 520, shift: float = 0.0) -> list[Row]:
    """An SNV at each of ``n`` positions, REF the genome's base. The SE follows the frequency,
    as a real one does, so a residual SE model fits it, to the digits a GWAS-VCF reader
    keeps."""
    bases = contig()
    out: list[Row] = []
    for pos in range(start, start + n):
        ref, af = bases[pos - 1], 0.1 + 0.02 * (pos % 35) + shift
        out.append((chromosome, pos, ref, "A" if ref != "A" else "C", 0.38 * (-1) ** pos,
                    round(0.05 / float(np.sqrt(2 * af * (1 - af))), 5), af))
    return out


def source_rows(i: int) -> list[Row]:
    tags = [(*row[:6], row[6] + i * 0.002) for row in _TAGS]
    return [*tags, *_snvs("1", shift=i * 0.002), *_snvs("3", shift=i * 0.002)]


def increment_rows(analysis: str) -> list[Row]:
    """`added-38`: SOURCE's chromosome 1 and tags, one panel-added row, and two off its axis.
    `added-19`: its chromosome 3 on hg19, which the fixture's chain lifts in place, and one off
    its axis."""
    if analysis == "added-19":
        return [*_snvs("3", shift=0.004), *_snvs("3", 101_900, 1)]
    rows = [
        *_TAGS, *_snvs("1", shift=0.004), *_snvs("1", 101_900, 1),
        ("1", 100_013, "C", "T", -0.9, 0.1, 0.4), ("1", 100_016, "A", "G", 0.6, 0.1, 0.25),
    ]
    return sorted(rows, key=lambda row: row[1])


def cli(*args: str) -> str:
    result = CliRunner().invoke(app, list(args))
    assert result.exit_code == 0, (result.output, result.exception)
    return result.stdout


def refused(*args: str) -> str:
    """The message a command refuses with, as one unstyled line."""
    result = CliRunner().invoke(app, list(args))
    assert result.exit_code != 0, result.output
    text = result.output if isinstance(result.exception, SystemExit) else str(result.exception)
    return normalize_cli_output(text)


class World:
    """Where the fixture's files are, and the commands that build them."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.genome, self.dbsnp = root / "genome", root / "dbsnp" / "table"
        self.panel, self.chain = root / "ld-panel", root / "two_strand.chain"
        self.source, self.observed = root / "source", root / "increment.observed"
        self.increment = root / "increment"
        self.references = ["--byte-genome", str(self.genome), "--dbsnp", str(self.dbsnp)]

    def manifest(self, name: str, rows: dict[str, tuple[list[Row], str]]) -> Path:
        path = self.root / f"{name}.tsv"
        path.write_text(_HEADER + "".join(
            _row(trait, write_vcf(self.root / f"{name}-{trait}.vcf", held), _VCF, assembly)
            for trait, (held, assembly) in rows.items()
        ), encoding="utf-8")
        return path

    def build_args(self, manifest: Path, out: Path, *extra: str) -> list[str]:
        return ["build-dense-vcf", str(manifest), str(out), *self.references, "--store-id",
                STORE_ID, "--release-id", out.name, "--admission-record",
                str(admission_record_for(out)), *extra]

    def increment_args(self, out: Path, *extra: str) -> list[str]:
        return self.build_args(self.root / "increment.tsv", out, "--increment-of",
                               str(self.source), *extra)

    def complete_args(self, observed: Path, out: Path, *extra: str) -> list[str]:
        return ["complete-dense", str(observed), str(out), *self.references, "--ld-panel",
                str(self.panel), "--release-id", out.name, *([] if "--min-cor" in extra else
                                                            ["--min-cor", "0"]), *extra]

    def complete(self, observed: Path, out: Path, *extra: str) -> None:
        with pytest.MonkeyPatch.context() as patch:
            _project_on_the_first_eigenvector(patch)  # the fit's projection, so it imputes
            cli(*self.complete_args(observed, out, *extra))


def built_world(root: Path) -> World:
    """SOURCE, completed; the Increment, observed and completed."""
    world = World(root)
    primary_genome(world.genome)
    dbsnp_writer_table(root / "dbsnp", world.genome)
    native_panel(world.panel, _digest(world.genome))
    write_two_strand_chain(world.chain)
    base = world.manifest("source", {a: (source_rows(i), "hg38") for i, a in enumerate(SOURCE_IDS)})
    with residual_se():
        cli(*world.build_args(base, root / "source.observed"))
    world.complete(root / "source.observed", world.source)
    world.manifest("increment", {
        "added-38": (increment_rows("added-38"), "hg38"),
        "added-19": (increment_rows("added-19"), "hg19"),
    })
    # The chain is a keyword of the builder, which the command leaves at pyliftover's own.
    with _own_chain(world.chain):
        cli(*world.increment_args(world.observed))
    world.complete(world.observed, world.increment)
    return world


def _own_chain(chain: Path) -> Any:
    """Builds inside lift by ``chain``, which places the fixture's hg19 rows."""
    from unittest import mock

    from opengwasdb.layouts.dense import build_vcf

    real = build_vcf._prepare_axis

    def lifted(staged: Any, out: Any, rows: Any, _chain: Any, *args: Any) -> Any:
        return real(staged, out, rows, chain, *args)

    return mock.patch.object(build_vcf, "_prepare_axis", lifted)


def copied(world: World, root: Path) -> World:
    """A private copy a test may change, its Increment's record of SOURCE's path included."""
    shutil.copytree(world.root, root, dirs_exist_ok=True)
    return World(root)


def provenance(store: Path) -> dict[str, Any]:
    return dict(manifest_of(store)["provenance"])


def manifest_of(store: Path) -> dict[str, Any]:
    return dict(json.loads((store / "manifest.json").read_text(encoding="utf-8")))


def set_provenance(store: Path, **blocks: Any) -> None:
    """Rewrite each provenance block given; None removes it."""
    manifest = manifest_of(store)
    for key, value in blocks.items():
        manifest["provenance"].pop(key, None)
        if value is not None:
            manifest["provenance"][key] = value
    (store / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def cells(store: Path, analysis: str) -> dict[str, tuple[float, float, float]]:
    """Each CPRA's (z, SE, EAF) for one Analysis, read through the reader."""
    release = open_release(store)
    axis = release.variant_axis(aliases=False)
    rows = np.arange(axis.n_variants, dtype=np.int64)
    cpras = list(axis.identity_by_indices(rows, expect_space=axis.index_space)["cpra"])
    with release.query() as query:
        found = query.lookup(cpras, [analysis])
        return {
            cpras[int(found["variant_index"][k])]: (
                float(found["z"][k]), float(found["se"][k]), float(found["eaf"][k]))
            for k in range(found.count)
        }
