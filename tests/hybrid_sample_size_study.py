"""The Hybrid study the `test_hybrid_sample_size*` modules build: its sources keep their
per-variant N in both components (#586, ADR 0117).

One 0.4.0 Hybrid study, built from GWAS-VCFs whose FORMAT `SS` is each row's N, with a
Variant Reference that a panel narrows, so an Analysis's rows reach the Dense Component
(on the panel) and the Ragged Overflow (on the reference, off the panel, or on neither:
a 0.4.0 build's CPRA routing places every source site in Pass 1, so it folds nothing):

- `vary`, on hg19 chr3 and lifted, Dense only: its N varies; a lift swaps one row, which
  keeps its N; a duplicate collapses to its first row's N; an SE-0 row is dropped with its
  N of 0.3; and 2000.5 rounds to 2000.
- `cross`: its Dense N is one figure, 5000, and its Overflow N another, 6000. Judged over
  both components, it varies.
- `const`: 5000 on every row of both components. It keeps none.
- `notn`: its `SS` is not a sample size, and its manifest row says so.
- `offref`: two of its rows are off the reference, placed by Pass 1's routing; one of them
  is there twice, agreeing, with two N, and keeps the first.

A build routed by a Variant Reference alone places only what the reference names, and
folds the rest in from the off-reference spill: `OFF_REFERENCE` is that Analysis.

A flagged Analysis has a column of the Dense Component's `n` grid and its Overflow cells in
the root's `n` plane; every other Analysis's Overflow cells hold the missing code. Every
expected N is a literal of the fixture below.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import zarr
from typer.testing import CliRunner

from opengwasdb.cli.main import app
from opengwasdb.layouts.hybrid.build import build_hybrid_from_vcf_manifest
from opengwasdb.store_reader.encoding.plan import N_MISSING
from opengwasdb.store_reader.hybrid import dense_component_path, dense_to_shared_path
from opengwasdb.variants.reference import CPRA_MARKER
from tests.cpra_stores import analyses_column, axis_cpras
from tests.dbsnp_writer_fixtures import genome as genome
from tests.dbsnp_writer_fixtures import study_dbsnp
from tests.liftover_fixtures import write_two_strand_chain
from tests.pass2_fixtures import write_vcf
from tests.sample_size_fixtures import VARY_VCF, manifest_of

NOT_N = "the SS field holds an allele frequency, not a sample size"

#: Each Analysis's GWAS-VCF rows ``(chrom, position, REF, ALT, ES, SE, AF)``, its
#: assembly, and each row's `SS` as spelt.
STUDY: dict[str, tuple[str, list[Any], list[str]]] = {
    "vary": VARY_VCF,
    "cross": ("hg38", [
        ("1", 100_001, "G", "A", 0.2, 0.1, 0.3),
        ("1", 100_002, "A", "C", 0.2, 0.1, 0.3),
        # On the reference, off the panel: the Overflow.
        ("1", 100_003, "T", "C", 0.2, 0.1, 0.3),
    ], ["5000", "5000", "6000"]),
    "const": ("hg38", [
        ("1", 100_001, "G", "A", 0.3, 0.1, 0.3),
        ("1", 100_003, "T", "C", 0.3, 0.1, 0.3),
    ], ["5000", "5000"]),
    "notn": ("hg38", [("1", 100_002, "A", "C", 0.2, 0.1, 0.3)], ["0.25"]),
    "offref": ("hg38", [
        ("1", 100_001, "G", "A", 0.4, 0.1, 0.3),
        # Off the reference: Pass 1's routing places both in the Overflow.
        ("1", 100_012, "A", "G", 0.4, 0.1, 0.3),
        ("1", 100_013, "C", "T", 0.4, 0.1, 0.3),
        ("1", 100_013, "C", "T", 0.4, 0.1, 0.3),
    ], ["7000", "7100", "7200", "7300"]),
}

#: The Analyses the Variant Reference is extracted from: `offref`'s off-reference rows are
#: in none of them.
EXTRACTED = ("vary", "cross", "const", "notn")

#: The Dense Component's panel: every reference variant but `1:100003:T:C`.
PANEL = (
    "1:100001:G:A", "1:100002:A:C",
    "3:100002:A:C", "3:100003:T:C", "3:100009:G:A", "3:100011:C:T",
)

#: A distinct `n` for each Analysis, so an N held to another Analysis's shows.
DISTINCT_SIZES = {"vary": "11000", "cross": "12000", "const": "13000", "notn": "14000",
                  "offref": "15000"}

#: Each flagged Analysis's stored N by CPRA, by hand from `STUDY`, per component: the
#: Dense Component's, then the Overflow's.
DENSE_N = {
    "vary": {
        "3:100009:G:A": 1000, "3:100011:C:T": 2000, "3:100003:T:C": N_MISSING,
        "3:100002:A:C": 3000,
    },
    "cross": {"1:100001:G:A": 5000, "1:100002:A:C": 5000},
    "offref": {"1:100001:G:A": 7000},
}

OVERFLOW_N = {
    "vary": {},
    "cross": {"1:100003:T:C": 6000},
    "offref": {"1:100012:A:G": 7100, "1:100013:C:T": 7200},
}


def write_study(
    tmp: Path, study: dict[str, tuple[str, list[Any], list[str]]] = STUDY,
    *, opt_out: dict[str, str] | None = None, n_of: dict[str, str] | None = None,
) -> Path:
    """The study's manifest (and its extraction's): each Analysis's `n` 10000, or its
    ``n_of``, and its ``opt_out`` reason, `notn`'s alone by default."""
    opt_out = {"notn": NOT_N} if opt_out is None else opt_out
    lines = [
        "trait_id\tfile_path\ttrait_name\tn\tstored_effect_scale\toriginal_sd_method"
        "\tsource_assembly\tsample_size_column_exclusion_reason\tsample_size_scope"
    ]
    extraction = list(lines[:1])
    for analysis, (assembly, rows, sizes) in study.items():
        source = write_vcf(tmp / f"{analysis}.vcf", rows, sample_sizes=sizes)
        line = (
            f"{analysis}\t{source}\t{analysis}\t{(n_of or {}).get(analysis, '10000')}"
            "\tsd\tdeclared_standardised"
            f"\t{assembly}\t{opt_out.get(analysis, '')}\tanalysis_level"
        )
        lines.append(line)
        if analysis in EXTRACTED:
            extraction.append(line)
    (tmp / "extract.tsv").write_text("\n".join(extraction) + "\n", encoding="utf-8")
    manifest = tmp / "manifest.tsv"
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return manifest


def build_study(
    tmp: Path, genome: Path, manifest: Path, *, extract: Path | None = None,
    **overrides: Any,
) -> Path:
    chain = write_two_strand_chain(tmp / "two_strand.chain")
    reference = tmp / "study.variant-ref.tsv.gz"
    result = CliRunner().invoke(app, [
        "extract-variant-reference", str(extract or tmp / "extract.tsv"),
        "--output-path", str(reference), "--chain-file", str(chain),
        "--byte-genome", str(genome), "--dbsnp", str(study_dbsnp(genome)),
    ])
    assert result.exit_code == 0, (result.output, result.exception)
    reference.write_bytes(gzip.compress(gzip.decompress(reference.read_bytes()), mtime=0))
    panel = tmp / "panel.txt"
    panel.write_text(CPRA_MARKER + "\n".join(PANEL) + "\n", encoding="utf-8")
    store = tmp / "hybrid.opengwasdb"
    build_hybrid_from_vcf_manifest(
        manifest, store, variant_reference=reference, reference_panel=panel,
        chain_file=chain, store_id="n", release_id="r1", byte_genome=genome,
        dbsnp=study_dbsnp(genome), **overrides,
    )
    return store


@pytest.fixture(scope="module")
def store(genome: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    tmp = tmp_path_factory.mktemp("n-hybrid")
    return build_study(tmp, genome, write_study(tmp))


def dense_cpras(store: Path) -> list[str]:
    """Each Dense Component row's CPRA, through its map onto the shared axis."""
    shared = axis_cpras(store)
    return [shared[int(row)] for row in np.load(dense_to_shared_path(store))]


def dense_n(store: Path) -> dict[str, dict[str, int]]:
    """Each column of the Dense Component's `n` grid, by its Analysis, by CPRA."""
    ids = list(analyses_column(store, "analysis_id"))
    columns = manifest_of(dense_component_path(store))["encoding"]["n_grid"]["analysis_index"]
    grid = np.asarray(zarr.open_group(dense_component_path(store) / "data.zarr", mode="r")["n"])
    cpras = dense_cpras(store)
    return {
        ids[index]: dict(zip(cpras, grid[:, j].tolist(), strict=True))
        for j, index in enumerate(columns)
    }


def overflow_n(store: Path) -> dict[str, dict[str, int]]:
    """Each Analysis's Overflow `n` codes, by CPRA."""
    ids = list(analyses_column(store, "analysis_id"))
    ragged = zarr.open_group(store / "data.zarr" / "ragged", mode="r")
    offsets = np.asarray(ragged["offsets"])
    variants, codes = np.asarray(ragged["variant_index"]), np.asarray(ragged["n"])
    shared = axis_cpras(store)
    return {
        analysis: {
            shared[int(v)]: int(c)
            for v, c in zip(variants[offsets[k]:offsets[k + 1]], codes[offsets[k]:offsets[k + 1]],
                            strict=True)
        }
        for k, analysis in enumerate(ids)
    }


def _failed(store: Path) -> set[str]:
    from opengwasdb.validation import validate_store

    return set(validate_store(store).failed())


def _copy(store: Path, tmp_path: Path) -> Path:
    import shutil

    return Path(shutil.copytree(store, tmp_path / "copy.opengwasdb"))


def _completed(
    store: Path, tmp_path: Path, genome: Path, name: str = "completed.opengwasdb"
) -> Path:
    from opengwasdb.completion.ld_panel import PanelSource
    from opengwasdb.layouts.hybrid.complete import complete_hybrid_store

    out = tmp_path / name
    panel = tmp_path / "panel"
    complete_hybrid_store(
        store, out,
        PanelSource(str(panel if panel.exists() else _completion_panel(panel)), "EUR"),
        byte_genome=genome, dbsnp=study_dbsnp(genome),
    )
    return out


#: The completion panel: the build's, and `1:100003:T:C`, which it extends the Dense
#: Component by, so `cross`'s and `const`'s Overflow rows there cross onto it, and two
#: rows no Analysis observes, which `cross` is completed at.
COMPLETION_PANEL = {
    "1": ["1:100001:G:A", "1:100002:A:C", "1:100003:T:C", "1:100009:G:A", "1:100011:C:T"],
    "3": ["3:100002:A:C", "3:100003:T:C", "3:100009:G:A", "3:100011:C:T"],
}


def _completion_panel(root: Path) -> Path:
    """One all-ones block per chromosome of `COMPLETION_PANEL`, each row's EA its ALT."""
    for chrom, cpras in COMPLETION_PANEL.items():
        block = root / "EUR" / chrom
        block.mkdir(parents=True)
        name = f"{cpras[0].split(':')[1]}-{cpras[-1].split(':')[1]}"
        lines = ["CHR\tSNP\tOA\tEA\tEAF\tBP\tREF"]
        for cpra in cpras:
            _, pos, ref, alt = cpra.split(":")
            lines.append(f"{chrom}\t{cpra}\t{ref}\t{alt}\t0.4\t{pos}\t")
        (block / f"{name}.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
        values, vectors = np.linalg.eigh(np.ones((len(cpras), len(cpras))))
        np.savez_compressed(block / f"{name}.ldeig", values=values[::-1], vectors=vectors[:, ::-1])
        (block / f"{name}.provenance.json").write_text(
            json.dumps({"n_individuals": 1000}), encoding="utf-8"
        )
    return root


#: Why the owner left an Analysis uncompleted (14 Dec): its `n` column counts studies.
STUDY_COUNTS = "n column holds study counts, not a sample size (owner, 14 Dec)"
