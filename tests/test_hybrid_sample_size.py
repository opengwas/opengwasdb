"""A Hybrid Store keeps its sources' per-variant N in both components (#586, ADR 0117).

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
import mmap
import os
import shutil
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pytest
import zarr
from ogquery.release import open_release
from typer.testing import CliRunner

from opengwasdb.cli.main import app
from opengwasdb.layouts.hybrid import build as hybrid_build
from opengwasdb.layouts.hybrid.build import build_hybrid_from_vcf_manifest, resume_hybrid_build
from opengwasdb.layouts.hybrid.checkpoint import (
    BUILD_PARAMS,
    CHECKPOINT_FORMAT_VERSION,
    SPILL_DIR,
    checkpoint_dir_for,
)
from opengwasdb.layouts.hybrid.sample_size import write_dense_grid
from opengwasdb.model.analyses import read_analysis_records
from opengwasdb.store.arrays import compressor, create_array
from opengwasdb.store.open import OpenGWASDBStore
from opengwasdb.store_reader.encoding.plan import N_MISSING
from opengwasdb.store_reader.hybrid import dense_component_path, dense_to_shared_path
from opengwasdb.store_reader.layout import ArrayRole
from opengwasdb.variants.reference import CPRA_MARKER
from tests.cpra_stores import analyses_column, axis_cpras, set_analyses_cells
from tests.dbsnp_writer_fixtures import genome as genome
from tests.dbsnp_writer_fixtures import study_dbsnp
from tests.liftover_fixtures import write_two_strand_chain
from tests.pass2_fixtures import write_vcf
from tests.sample_size_fixtures import VARY_VCF, manifest_of

pytestmark = pytest.mark.filterwarnings("ignore::ogquery.format.MixedCpraNormalForms")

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
#: Each Analysis's Overflow cells: an unflagged Analysis's hold the missing code.
UNFLAGGED_OVERFLOW = {"const": ["1:100003:T:C"], "notn": []}


def write_study(
    tmp: Path, study: dict[str, tuple[str, list[Any], list[str]]] = STUDY,
    *, opt_out: dict[str, str] | None = None,
) -> Path:
    opt_out = {"notn": NOT_N} if opt_out is None else opt_out
    lines = [
        "trait_id\tfile_path\ttrait_name\tn\tstored_effect_scale\toriginal_sd_method"
        "\tsource_assembly\tsample_size_column_exclusion_reason\tsample_size_scope"
    ]
    extraction = list(lines[:1])
    for analysis, (assembly, rows, sizes) in study.items():
        source = write_vcf(tmp / f"{analysis}.vcf", rows, sample_sizes=sizes)
        line = (
            f"{analysis}\t{source}\t{analysis}\t10000\tsd\tdeclared_standardised"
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


def test_the_fixture_reaches_each_component(store: Path) -> None:
    """The study's rows are where its cases say: the panel, and the Overflow, on the
    reference and off it."""
    assert sorted(dense_cpras(store)) == sorted(PANEL)
    shared = set(axis_cpras(store))
    assert {"1:100003:T:C", "1:100012:A:G", "1:100013:C:T"} <= shared - set(PANEL)
    assert "3:100011:T:C" not in shared, "the lift swapped vary's row"


def test_an_analysis_whose_n_differs_only_across_components_is_variant_level(
    store: Path,
) -> None:
    """`cross`'s Dense N is one figure and its Overflow N another, so it varies;
    `const`'s is one figure in both, so it keeps none, in either component."""
    assert analyses_column(store, "sample_size_scope") == {
        "vary": "variant_level", "cross": "variant_level", "const": "analysis_level",
        "notn": "analysis_level", "offref": "variant_level",
    }
    assert set(dense_n(store)) == {"vary", "cross", "offref"}
    overflow = overflow_n(store)
    assert overflow["const"] == dict.fromkeys(UNFLAGGED_OVERFLOW["const"], N_MISSING)
    assert overflow["notn"] == {}


def test_each_component_stores_each_row_s_source_n_by_cpra(store: Path) -> None:
    """The Dense grid and the Overflow plane hold the fixture's N, through the
    lift's swap, the duplicate's first row, the dropped row and the rounding."""
    dense, overflow = dense_n(store), overflow_n(store)
    cpras = dense_cpras(store)
    for analysis, expected in DENSE_N.items():
        assert dense[analysis] == {cpra: expected.get(cpra, N_MISSING) for cpra in cpras}, analysis
    for analysis, expected in OVERFLOW_N.items():
        assert overflow[analysis] == expected, analysis


def test_each_off_reference_row_keeps_its_n(store: Path) -> None:
    """`offref`'s off-reference rows reach the Overflow, and their N with them, the
    duplicate keeping its first row's: none is lost to NaN."""
    assert overflow_n(store)["offref"] == {"1:100012:A:G": 7100, "1:100013:C:T": 7200}


#: An Analysis for a build routed by a Variant Reference alone, with no CPRA routing:
#: Pass 1 places only the sites the reference names, so Pass 2 spills every other row to
#: the off-reference spill (`{col}.unk.npz`) and the fold places it in the Overflow. Its
#: one on-reference row reports no N: every N it has is in the folded rows, one of them
#: there twice, agreeing, with two N, and one an indel, whose key is hashed.
OFF_REFERENCE: tuple[str, list[Any], list[str]] = ("hg38", [
    ("1", 100_001, "G", "A", 0.4, 0.1, 0.3),
    ("1", 100_012, "A", "G", 0.4, 0.1, 0.3),
    ("1", 100_013, "C", "T", 0.4, 0.1, 0.3),
    ("1", 100_013, "C", "T", 0.4, 0.1, 0.3),
    ("1", 100_014, "C", "CT", 0.4, 0.1, 0.3),
], [".", "7100", "7200", "7300", "7400"])


def test_the_off_reference_fold_carries_each_row_s_n(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rows the reference does not name reach the Overflow only through the off-reference
    spill and the fold, and each keeps its own N, the duplicate its first row's. They are
    the Analysis's only N, so the judge sees N vary only through the fold, and refuses the
    0.3 build, which cannot keep it: lost there, the build would publish the Analysis as
    holding none."""
    from opengwasdb.variants.reference import write_variant_reference

    folded: list[int] = []
    real = hybrid_build._load_off_reference

    def counted(*args: Any) -> Any:
        rows, unresolved = real(*args)
        folded.append(0 if rows is None else len(rows[0]))
        return rows, unresolved

    monkeypatch.setattr(hybrid_build, "_load_off_reference", counted)
    manifest = write_study(tmp_path, {"fold": OFF_REFERENCE}, opt_out={})
    reference = tmp_path / "on-reference.variant-ref.tsv.gz"
    write_variant_reference(
        reference, ["1:100001:G:A"], {("1", 100_001, "G", "A"): "1:100001:G:A"},
        reoriented=(),
    )
    store = tmp_path / "folded.opengwasdb"
    with pytest.raises(ValueError, match="Analyses fold hold a per-variant N"):
        build_hybrid_from_vcf_manifest(
            manifest, store, variant_reference=reference, store_id="n", release_id="r1",
            checkpoint=True,
        )
    assert folded == [3], "the fold resolved the three distinct off-reference keys"
    spill = checkpoint_dir_for(store) / SPILL_DIR
    assert not list(spill.glob("*.unk.npz")), "the fold consumed the off-reference spill"
    with np.load(spill / "0.ovf.npz") as data:
        assert sorted(data["n"].tolist()) == [7100.0, 7200.0, 7400.0]


def test_the_plan_splits_by_component_and_provenance_covers_both(store: Path) -> None:
    root, dense = manifest_of(store), manifest_of(dense_component_path(store))
    assert dense["encoding"]["n_grid"] == {"kind": "uint32", "analysis_index": [0, 1, 4]}
    assert "n" not in dense["encoding"]
    assert root["encoding"]["n"] == {"kind": "uint32"} and "n_grid" not in root["encoding"]
    block = root["provenance"]["sample_size"]
    vary, cross, offref = block["analyses"]
    assert [vary["analysis_id"], cross["analysis_id"], offref["analysis_id"]] == [
        "vary", "cross", "offref",
    ]
    assert vary["column"] == "SS" and vary["source_file"].endswith("vary.vcf")
    assert (vary["n_rows"], vary["n_missing"], vary["n_rounded"]) == (4, 1, 1)
    assert vary["max_rounding"] == 0.5
    # Over both components: two Dense rows and one Overflow row; one and two for `offref`.
    assert (cross["n_rows"], cross["n_missing"], cross["n_rounded"]) == (3, 0, 0)
    assert (offref["n_rows"], offref["n_missing"]) == (3, 0)
    assert block["excluded"] == [{"analysis_id": "notn", "reason": NOT_N}]
    assert "sample_size" not in dense.get("provenance", {})


@pytest.mark.parametrize(
    ("analysis", "rows", "sizes", "names"),
    [
        # Below 1 on an Overflow row: the refusal names it on the shared axis.
        ("cross", STUDY["cross"][1][:3], ["5000", "5000", "0.6"], ["cross", "1:100003:T:C"]),
        # Below 1 on a Dense row.
        ("const", STUDY["const"][1], ["0.5", "5000"], ["const", "1:100001:G:A"]),
    ],
    ids=["overflow-row", "dense-row"],
)
def test_an_n_below_one_in_either_component_stops_the_build_naming_the_row(
    genome: Path, tmp_path: Path, analysis: str, rows: list[Any], sizes: list[str],
    names: list[str],
) -> None:
    study = {name: STUDY[name] for name in EXTRACTED if name != analysis}
    study[analysis] = ("hg38", rows, sizes)
    with pytest.raises(ValueError, match="below 1") as refused:
        build_study(tmp_path, genome, write_study(tmp_path, study))
    for name in names:
        assert name in str(refused.value)


def _failed(store: Path) -> set[str]:
    from opengwasdb.validation import validate_store

    return set(validate_store(store).failed())


def test_ogdb_validate_accepts_a_hybrid_that_keeps_n(store: Path) -> None:
    """Each component declares its half of the plan, and the validator accepts the pair."""
    assert manifest_of(store)["encoding"]["n"] == {"kind": "uint32"}
    assert _failed(store) == set()


def test_a_reader_reads_the_overflow_n_beside_the_release_s_se(store: Path) -> None:
    """ogquery opens the release and reads each Overflow cell's N under the release's SE
    plan (ADR 0117 lifted the float16 rule): missing for an Analysis that keeps none."""
    from ogquery.csr import RaggedCSRReader

    opened = OpenGWASDBStore.open(store)
    assert opened.manifest.encoding.n is not None
    csr = RaggedCSRReader(store)
    offsets = np.asarray(zarr.open_group(str(store / "data.zarr" / "ragged"))["offsets"])
    names = list(analyses_column(store, "analysis_id"))
    for index, name in enumerate(names):
        n = csr.n_slice(int(offsets[index]), int(offsets[index + 1]))
        expected = sorted(float(v) for v in OVERFLOW_N.get(name, {}).values())
        assert sorted(n[~np.isnan(n)].tolist()) == expected, name


def _copy(store: Path, tmp_path: Path) -> Path:
    import shutil

    return Path(shutil.copytree(store, tmp_path / "copy.opengwasdb"))


def _edit(path: Path, change: Any) -> None:
    declared = json.loads(path.read_text(encoding="utf-8"))
    change(declared["encoding"])
    path.write_text(json.dumps(declared, indent=2), encoding="utf-8")


def _overflow_declares_the_grid(copy: Path) -> None:
    grid = manifest_of(dense_component_path(copy))["encoding"]["n_grid"]
    _edit(copy / "manifest.json", lambda e: e.update(n_grid=grid))


def _dense_declares_a_plane(copy: Path) -> None:
    _edit(dense_component_path(copy) / "manifest.json", lambda e: e.update(n={"kind": "uint32"}))


def _overflow_declares_no_plane(copy: Path) -> None:
    _edit(copy / "manifest.json", lambda e: e.pop("n"))


def _unflagged_overflow_holds_n(copy: Path) -> None:
    """`const`, analysis_level, given an N in its Overflow cell."""
    ragged = zarr.open_group(str(copy / "data.zarr" / "ragged"), mode="r+")
    offsets = np.asarray(ragged["offsets"])
    index = list(analyses_column(copy, "analysis_id")).index("const")
    plane = np.asarray(ragged["n"])
    plane[int(offsets[index])] = 5000
    ragged["n"][:] = plane


@pytest.mark.parametrize(
    ("break_it", "failed"),
    [
        # Only a Dense grid carries `n_grid`; only the Overflow an `n` plane.
        (_overflow_declares_the_grid, {"encoding.n", "hybrid.plan"}),
        (_dense_declares_a_plane, {"encoding.n", "hybrid.plan"}),
        # The plane is still there: undeclared, and the halves no longer pair.
        (_overflow_declares_no_plane, {"encoding.n", "hybrid.plan"}),
        # `const`, analysis_level, holding an N; the by-variant copy (ADR 0060) still
        # holds the missing code it was built from.
        (
            _unflagged_overflow_holds_n,
            {"sample_size.scope", "by_variant.planes", "by_variant.sample"},
        ),
    ],
    ids=lambda case: case.__name__.strip("_") if callable(case) else None,
)
def test_validate_refuses_each_broken_hybrid_n_by_name(
    store: Path, tmp_path: Path, break_it: Any, failed: set[str]
) -> None:
    copy = _copy(store, tmp_path)
    break_it(copy)
    assert _failed(copy) == failed


@pytest.mark.parametrize(
    ("analysis", "sample_size", "failed"),
    [
        # `cross`'s largest N is its Overflow's 6,000, its Dense Component's 5,000: at
        # 550,000 only the Dense column is under 1%, and an Analysis's largest N is over
        # both components.
        ("cross", "550000", set()),
        ("cross", "700000", {"sample_size.largest_n"}),
        # `vary` keeps N in its Dense column alone, 3,000 at most.
        ("vary", "400000", {"sample_size.largest_n"}),
    ],
)
def test_validate_refuses_an_analysis_whose_largest_n_is_under_1pc_of_its_sample_size(
    store: Path, tmp_path: Path, analysis: str, sample_size: str, failed: set[str]
) -> None:
    """#587, 14 December: a stored release written with a column of study counts fails."""
    copy = _copy(store, tmp_path)
    set_analyses_cells(copy, "sample_size", sample_size, only=analysis)
    assert _failed(copy) == failed


def _clear_dense_column(copy: Path, analysis: str) -> None:
    """Every Dense cell of ``analysis``'s grid column set to the missing code."""
    grid_of = manifest_of(dense_component_path(copy))["encoding"]["n_grid"]["analysis_index"]
    index = list(analyses_column(copy, "analysis_id")).index(analysis)
    grid = zarr.open_group(str(dense_component_path(copy) / "data.zarr"), mode="r+")["n"]
    codes = np.asarray(grid)
    codes[:, grid_of.index(index)] = N_MISSING
    grid[:] = codes


@pytest.mark.parametrize(
    ("analysis", "failed"),
    [
        # `cross` keeps its Overflow N, 6000: a column of missing codes is one whose N is
        # all off the panel.
        ("cross", set()),
        # `vary` holds no Overflow cell: its column was its only N.
        ("vary", {"dense_sample_size.codes"}),
    ],
)
def test_an_empty_dense_column_is_one_whose_n_is_all_in_the_overflow(
    store: Path, tmp_path: Path, analysis: str, failed: set[str]
) -> None:
    copy = _copy(store, tmp_path)
    _clear_dense_column(copy, analysis)
    assert _failed(copy) == failed


def test_the_empty_column_rule_reads_the_overflow_only_in_the_shared_scan(
    store: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The Overflow's N comes from the association scan that reads its plane once, never
    from a segment the rule reads for itself (spec §20)."""
    from opengwasdb.validation.rules import dense_sample_size

    def read_alone(*_args: Any) -> Any:
        raise AssertionError("the rule read the Overflow's n plane outside the scan")

    monkeypatch.setattr(dense_sample_size, "sequence_arrays", read_alone, raising=False)
    copy = _copy(store, tmp_path)
    _clear_dense_column(copy, "cross")
    assert _failed(copy) == set()


@pytest.mark.parametrize("analysis", ["cross", "vary"])
def test_the_empty_column_rule_judges_alike_whichever_component_is_read_first(
    store: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, analysis: str
) -> None:
    """A Hybrid's columns are judged when the second component's pass ends: with the Dense
    Component's targets judged before the Overflow (the rule run alone, so no earlier
    fold reads the Overflow first), `cross` still passes and `vary` is still refused, now
    on the Overflow's target."""
    from opengwasdb.validation import validate

    real = validate.release_targets

    def dense_first(*args: Any) -> Any:
        release, sequence, *component = real(*args)
        return [release, *component, sequence]

    monkeypatch.setattr(validate, "release_targets", dense_first)
    copy = _copy(store, tmp_path)
    _clear_dense_column(copy, analysis)
    found = [
        (f.rule, f.target)
        for f in validate.validate_store(copy, rules=["dense_sample_size.codes"]).findings
        if f.severity.value == "error"
    ]
    assert found == (
        [] if analysis == "cross" else [("dense_sample_size.codes", "data.zarr/ragged")]
    )


#: A band height below the fixture's Dense row count, so the grid is written in two bands.
BAND = 4


def _stored_files(array_dir: Path) -> dict[str, bytes]:
    """Every file of an array, by its path under the array, as written."""
    return {
        str(path.relative_to(array_dir)): path.read_bytes()
        for path in sorted(array_dir.rglob("*")) if path.is_file()
    }


def _bands_built(monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, int]]:
    """The row band of each write `write_dense_grid` makes, as it builds them."""
    from opengwasdb.layouts.dense import sample_size as dense_sample_size

    built: list[tuple[int, int]] = []
    real = dense_sample_size._grid_band

    def spy(columns: Any, start: int, stop: int) -> np.ndarray:
        built.append((start, stop))
        return real(columns, start, stop)

    monkeypatch.setattr(dense_sample_size, "_grid_band", spy)
    return built


def _grid_columns(codes: np.ndarray, kind: str, spill: Path) -> list[np.ndarray]:
    """The grid's columns as a caller passes them: in memory, or a `numpy.memmap` of
    each, as `uint32` codes or as whole counts with NaN where missing."""
    columns = []
    for j in range(codes.shape[1]):
        column = codes[:, j]
        if kind.endswith("counts"):
            column = np.where(column == N_MISSING, np.nan, column.astype(np.float64))
        if kind.startswith("memmap"):
            mapped = np.lib.format.open_memmap(
                spill / f"{j}.npy", mode="w+", dtype=column.dtype, shape=column.shape
            )
            mapped[:] = column
            mapped.flush()
            column = np.load(spill / f"{j}.npy", mmap_mode="r")
            assert isinstance(column, np.memmap), "fixture: the column is a memmap"
        columns.append(column)
    return columns


@pytest.mark.parametrize("kind", ["codes", "counts", "memmap_codes", "memmap_counts"])
@pytest.mark.parametrize("band_rows", [None, BAND])
def test_the_banded_grid_writer_writes_the_bytes_a_whole_grid_write_does(
    store: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str,
    band_rows: int | None,
) -> None:
    """`write_dense_grid` writes a row band at a time from each column, in memory or a
    memmap (#588's OGS-00011 repair), and stores byte for byte what one whole-grid
    write of the same codes stores: in one band, and in several, the last one short."""
    codes = np.asarray(
        zarr.open_group(dense_component_path(store) / "data.zarr", mode="r")["n"]
    )
    n_rows = len(codes)
    assert codes.shape[1] > 1 and BAND < n_rows < 2 * BAND, (
        f"fixture: several flagged columns, in a band of {BAND} and a short one: {codes.shape}"
    )
    assert (codes != N_MISSING).any() and (codes == N_MISSING).any(), (
        "fixture: the grid holds both sizes and missing codes"
    )
    whole = zarr.open_group(tmp_path / "whole.zarr", mode="w", zarr_format=3)
    create_array(
        whole, "n", ArrayRole.DENSE_SAMPLE_SIZE_GRID, data=codes, fill_value=N_MISSING,
        compressor=compressor(),
    )
    spill = tmp_path / "columns"
    spill.mkdir()
    banded = zarr.open_group(tmp_path / "banded.zarr", mode="w", zarr_format=3)
    columns = _grid_columns(codes, kind, spill)
    built = _bands_built(monkeypatch)
    write_dense_grid(banded, columns, n_rows, band_rows=band_rows)

    # One band per shard row (the fixture's grid is in one), or per `band_rows`.
    assert built == ([(0, n_rows)] if band_rows is None else [(0, BAND), (BAND, n_rows)])

    wrote = _stored_files(tmp_path / "banded.zarr" / "n")
    assert len(wrote) > 1, "fixture: the array holds metadata and a shard"
    assert wrote == _stored_files(tmp_path / "whole.zarr" / "n")
    assert np.array_equal(np.asarray(banded["n"]), codes)


class _AdvisedMap(mmap.mmap):
    """A mapping that records each `madvise` asked of it, in order, with every advice
    asked of the page cache (`_advised`)."""

    def madvise(self, option: int, *span: int) -> None:
        _advised.append((_MADVICE[option], *span))
        super().madvise(option, *span)


_MADVICE = {
    mmap.MADV_RANDOM: "random", mmap.MADV_WILLNEED: "willneed",
    mmap.MADV_DONTNEED: "dontneed",
}
_advised: list[tuple[Any, ...]] = []


def _advised_column(path: Path, mode: Literal["r", "c"], monkeypatch: pytest.MonkeyPatch) -> Any:
    """``path`` as a `numpy.memmap` whose mapping records the advice it is given."""
    _advised.clear()
    with monkeypatch.context() as patched:
        patched.setattr(mmap, "mmap", _AdvisedMap)
        column = np.load(path, mmap_mode=mode)
    assert isinstance(column.base, _AdvisedMap), "fixture: the column's mapping records"
    return column


@pytest.mark.parametrize("mode", ["r", "c", None])
def test_the_grid_writer_drops_each_band_of_a_memmap_column_from_the_page_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: Literal["r", "c"] | None
) -> None:
    """A memmap column is read a band at a time, each band asked for whole and nothing
    around it (`MADV_RANDOM`, `MADV_WILLNEED`) before it is read, and once written,
    unmapped (`MADV_DONTNEED`) and advised out of the page cache (`POSIX_FADV_DONTNEED`),
    so #588's spill files do not evict a host's cached Stores; an in-memory column, and
    a copy-on-write memmap, are left alone."""
    n_rows, band = 10, 4
    codes = np.arange(1, n_rows + 1, dtype=np.uint32)
    path = tmp_path / "column.npy"
    np.save(path, codes)
    column = codes.copy() if mode is None else _advised_column(path, mode, monkeypatch)
    assert isinstance(column, np.memmap) == (mode is not None), "fixture: the column kind"
    advised: list[tuple[str, int, int]] = []

    def spy(fd: int, offset: int, length: int, advice: int) -> None:
        assert advice == os.POSIX_FADV_DONTNEED
        advised.append((os.readlink(f"/proc/self/fd/{fd}"), offset, length))
        _advised.append(("fadvise", length))

    monkeypatch.setattr(os, "posix_fadvise", spy)
    built = _bands_built(monkeypatch)
    group = zarr.open_group(tmp_path / "n.zarr", mode="w", zarr_format=3)
    write_dense_grid(group, [column, codes * 2], n_rows, band_rows=band)

    assert np.array_equal(np.asarray(group["n"]), np.stack([codes, codes * 2], axis=1))
    assert built == [(0, 4), (4, 8), (8, 10)], "one write per band"
    if mode != "r":
        assert advised == [] and _advised == []
        return
    # The column is one page: each band asks for it, and gives it back once written.
    page = (0, len(column.base))
    assert _advised == [
        ("random",), ("willneed", *page), ("dontneed", *page), ("fadvise", page[1]),
    ] * len(built)
    assert len(advised) == len(built), "one advice per band"
    assert {name for name, _, _ in advised} == {str(path)}
    header = path.stat().st_size - codes.nbytes
    assert all(o <= header and o + n >= header + codes.nbytes for _, o, n in advised), (
        "each band's pages lie in the advised span (a page covers the whole column)"
    )


def test_the_grid_writer_bands_a_grid_by_its_shard_rows_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With no `band_rows`, a band is a shard row, 100,000 rows (ADR 0117): a memmap of
    100,003 rows is written in two bands, the last of three rows, each read, written and
    given back to the page cache in turn."""
    n_rows = 100_003
    codes = (np.arange(n_rows, dtype=np.uint32) % 50_000) + 1
    codes[::7] = N_MISSING
    path = tmp_path / "column.npy"
    np.save(path, codes)
    column = _advised_column(path, "r", monkeypatch)
    built = _bands_built(monkeypatch)
    group = zarr.open_group(tmp_path / "n.zarr", mode="w", zarr_format=3)
    write_dense_grid(group, [column], n_rows)

    assert group["n"].shards[0] == 100_000, "fixture: the grid's shard is 100,000 rows"
    assert built == [(0, 100_000), (100_000, n_rows)]
    assert [entry[0] for entry in _advised].count("dontneed") == len(built)
    assert np.array_equal(np.asarray(group["n"])[:, 0], codes)


@pytest.mark.parametrize("column, refused", [
    (np.ones(3, dtype=np.uint32), r"shape \(3,\)"),
    (np.ones(5, dtype=np.int64), "int64"),
])
def test_the_grid_writer_refuses_a_column_that_is_not_one_count_per_row(
    tmp_path: Path, column: np.ndarray, refused: str
) -> None:
    group = zarr.open_group(tmp_path / "n.zarr", mode="w", zarr_format=3)
    with pytest.raises((ValueError, TypeError), match=refused):
        write_dense_grid(group, [np.ones(5, dtype=np.uint32), column], 5)
    assert "n" not in group


def test_the_grid_writer_refuses_a_uint32_code_that_is_no_sample_size(
    tmp_path: Path,
) -> None:
    """A `uint32` column is written as the codes it holds, so each is checked as the plane
    writer checks its own: 0 is no sample size (ADR 0067, ADR 0117). (Every other code
    above `N_MAX`, 2³² − 2, is the missing code.) Refused by column and row, in the band
    that holds it."""
    column = np.array([7, 8, 9, 10, 0, N_MISSING], dtype=np.uint32)
    group = zarr.open_group(tmp_path / "n.zarr", mode="w", zarr_format=3)
    with pytest.raises(ValueError, match=r"column 1.*row 4.*code 0"):
        write_dense_grid(group, [np.ones(6, dtype=np.uint32), column], 6, band_rows=4)


def test_a_0_3_hybrid_whose_n_varies_is_refused_rather_than_dropping_it(
    tmp_path: Path,
) -> None:
    """A 0.3-series Hybrid (no Byte Genome, no dbSNP) holds no grid: `cross`, whose N vary
    across its components, stops the build, naming it, rather than losing its N."""
    manifest = write_study(tmp_path, {"cross": STUDY["cross"], "const": STUDY["const"]})
    panel = tmp_path / "panel.txt"
    panel.write_text("1:100001:G:A\n1:100002:A:C\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Analyses cross hold a per-variant N.*0.4.0"):
        build_hybrid_from_vcf_manifest(
            manifest, tmp_path / "hybrid.opengwasdb", reference_panel=panel,
            store_id="n", release_id="r1",
        )


def _overflow_spill_with_n(spill_dir: Path) -> None:
    """One column's Overflow spill, rows out of order, each with its source's N."""
    from opengwasdb.layouts.hybrid.overflow_spills import overflow_spill

    np.savez(
        overflow_spill(spill_dir, 0), variant_index=np.array([5, 2], dtype=np.int64),
        z=np.array([1.0, 2.0]), se=np.array([0.1, 0.1]), eaf=np.full(2, np.nan),
        n=np.array([2000.4, 1000.6]),
    )


def test_the_overflow_stores_the_judgement_s_whole_n_and_rounds_nothing(
    tmp_path: Path,
) -> None:
    """The judge rounds once (ADR 0117): the Overflow CSR takes each kept Analysis's
    whole N from the judgement, by variant index, never rounding its spill again."""
    from opengwasdb.layouts.hybrid.overflow_spills import assemble_overflow_csr
    from opengwasdb.store_reader.encoding.plan import (
        EafEncoding,
        NEncoding,
        SeEncoding,
        StoreEncoding,
        ZEncoding,
    )

    _overflow_spill_with_n(tmp_path)
    judged = {0: (np.array([2, 5]), np.array([1111.0, 2222.0]))}
    csr, _ = assemble_overflow_csr(tmp_path, 1, 6, overflow_n=judged, consume_spills=False)
    plan = StoreEncoding(
        z=ZEncoding("float16"), se=SeEncoding("float16"), eaf=EafEncoding("absent"),
        n=NEncoding(),
    )
    csr.flush(tmp_path / "s", plan)
    stored = zarr.open_group(tmp_path / "s" / "data.zarr" / "ragged", mode="r")
    assert stored["variant_index"][:].tolist() == [2, 5]
    assert stored["n"][:].tolist() == [1111, 2222], "the judgement's counts, not a rounding"

    with pytest.raises(ValueError, match="judged.*2 row"):
        assemble_overflow_csr(
            tmp_path, 1, 6, overflow_n={0: (np.array([2, 4]), np.array([1.0, 2.0]))},
            consume_spills=False,
        )


def _checkpoint_interrupted_in(
    step: str, tmp: Path, genome: Path, monkeypatch: pytest.MonkeyPatch
) -> Path:
    """The study built with `--checkpoint` until ``step``, a function of the build,
    fails: the checkpoint a resume re-enters."""
    def _explode(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError(f"simulated crash in {step}")

    monkeypatch.setattr(hybrid_build, step, _explode)
    with pytest.raises(RuntimeError, match=f"simulated crash in {step}"):
        build_study(tmp, genome, write_study(tmp), checkpoint=True)
    monkeypatch.undo()
    checkpoint = checkpoint_dir_for(tmp / "hybrid.opengwasdb")
    assert checkpoint.is_dir() and any(checkpoint.iterdir()), (
        "fixture: the failed build left a checkpoint"
    )
    return checkpoint


def _checkpoint_interrupted_at_the_plan(
    tmp: Path, genome: Path, monkeypatch: pytest.MonkeyPatch
) -> Path:
    """Interrupted in the plan, after Pass 2, the fold and orientation have recorded
    their phases: the judge still to read each column's N from its spills."""
    return _checkpoint_interrupted_in("_plan_joint_encoding", tmp, genome, monkeypatch)


def _phases(checkpoint: Path) -> set[str]:
    return {path.stem for path in checkpoint.glob("*.done")}


def test_a_resume_refuses_a_checkpoint_that_lost_an_overflow_spill_before_the_fold(
    genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Interrupted before the fold is marked, an Overflow spill Pass 2 wrote is what the
    fold reads: lost, the resume would publish `cross` without its Overflow association
    and its N of 6000. It is refused by name (ADR 0053)."""
    checkpoint = _checkpoint_interrupted_in(
        "_drop_unassociated", tmp_path, genome, monkeypatch
    )
    assert "pass2" in _phases(checkpoint) and "fold" not in _phases(checkpoint), (
        f"fixture: interrupted between Pass 2 and the fold: {_phases(checkpoint)}"
    )
    spill = checkpoint / SPILL_DIR / f"{list(STUDY).index('cross')}.ovf.npz"
    assert spill.exists(), "fixture: `cross` spilled its Overflow row"
    spill.unlink()
    with pytest.raises(ValueError, match=rf"{spill.name}.*Start the build again"):
        resume_hybrid_build(checkpoint)
    assert not (tmp_path / "hybrid.opengwasdb").exists()


def _staged_grid_file(checkpoint: Path) -> Path:
    """A file of the staged Dense Component's N grid: its shard."""
    (grid,) = checkpoint.glob("staged/dense/data.zarr/n")
    files = [p for p in grid.rglob("*") if p.is_file()]
    shard = [p for p in files if p.name != "zarr.json"]
    assert shard, f"fixture: the plan staged the N grid: {files}"
    return shard[0]


@pytest.mark.parametrize("lose", ["grid", "metadata", "plan_sample_sizes"])
def test_a_resume_past_the_plan_refuses_a_lost_or_torn_n_record(
    genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lose: str
) -> None:
    """Once the plan is marked, its N grid is staged and its Overflow N recorded beside
    it: a resume reads both and writes neither again, so a lost or torn one is refused
    by name rather than published as missing (ADR 0053, ADR 0117)."""
    checkpoint = _checkpoint_interrupted_in(
        "_write_dense_component_bands", tmp_path, genome, monkeypatch
    )
    assert "plan" in _phases(checkpoint), f"fixture: the plan is marked: {_phases(checkpoint)}"
    shard = _staged_grid_file(checkpoint)
    target = {
        "grid": shard, "metadata": next(checkpoint.glob("staged/dense/data.zarr/n/zarr.json")),
        "plan_sample_sizes": checkpoint / "plan_sample_sizes.npz",
    }[lose]
    assert target.exists(), f"fixture: {target} is recorded"
    if lose == "grid":
        target.write_bytes(target.read_bytes()[:-1])  # torn, not gone
    else:
        target.unlink()
    with pytest.raises(ValueError, match=rf"{target.name}.*Start the build again"):
        resume_hybrid_build(checkpoint)


def test_a_resume_refuses_a_plan_record_without_a_kept_analysis_s_overflow_n(
    genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A plan that keeps `cross`'s N must record its Overflow N: one recorded without it,
    though whole on disk, would store `cross`'s 6000 as missing. It is refused by name."""
    checkpoint = _checkpoint_interrupted_in(
        "_write_dense_component_bands", tmp_path, genome, monkeypatch
    )
    record = checkpoint / "plan_sample_sizes.npz"
    cross = list(STUDY).index("cross")
    with np.load(record) as data:
        kept = {name: data[name] for name in data.files if not name.endswith(f"_{cross}")}
    assert len(kept) < len(np.load(record).files), "fixture: `cross` was recorded"
    np.savez(record, **kept)
    plan = json.loads((checkpoint / "plan.json").read_text(encoding="utf-8"))
    sizes = plan.get("files", {}).get("checkpoint", {})
    if record.name in sizes:  # the record agrees with the file: only its entry is gone
        sizes[record.name] = record.stat().st_size
        (checkpoint / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    with pytest.raises(ValueError, match=rf"{record.name}.*analysis_index {cross}"):
        resume_hybrid_build(checkpoint)


def test_a_resumed_build_keeps_the_n_an_uninterrupted_one_does(
    store: Path, genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkpoint = _checkpoint_interrupted_at_the_plan(tmp_path, genome, monkeypatch)
    resume_hybrid_build(checkpoint)
    resumed = tmp_path / "hybrid.opengwasdb"
    assert analyses_column(resumed, "sample_size_scope") == analyses_column(
        store, "sample_size_scope"
    )
    assert dense_n(resumed) == dense_n(store)
    assert overflow_n(resumed) == overflow_n(store)


def test_a_resume_refuses_a_checkpoint_that_lost_an_n_spill_naming_it(
    genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A spill holding a column's Dense N, lost after the fold, is refused by name: read
    through, it would leave that Analysis judged on its Overflow alone, and publish a
    varying N as `analysis_level`, which `validate` cannot tell (ADR 0053, ADR 0117)."""
    checkpoint = _checkpoint_interrupted_at_the_plan(tmp_path, genome, monkeypatch)
    spill = checkpoint / SPILL_DIR / f"{list(STUDY).index('vary')}.sample_size.npz"
    assert spill.exists(), "fixture: the varying Analysis spilled its Dense rows' N"
    spill.unlink()
    with pytest.raises(ValueError, match=rf"{spill.name}.*Start the build again"):
        resume_hybrid_build(checkpoint)
    assert not (tmp_path / "hybrid.opengwasdb").exists()


def test_a_resume_refuses_a_checkpoint_from_before_builds_kept_n(
    genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A checkpoint of the format before a Hybrid build kept N records no plan's
    `keeps_n` and inventories no N spill, so a build that reads N refuses it, rather
    than read its plan as keeping none."""
    checkpoint = _checkpoint_interrupted_at_the_plan(tmp_path, genome, monkeypatch)
    params = json.loads((checkpoint / BUILD_PARAMS).read_text(encoding="utf-8"))
    assert params["format_version"] == CHECKPOINT_FORMAT_VERSION, "fixture: a current record"
    params["format_version"] = 12
    (checkpoint / BUILD_PARAMS).write_text(json.dumps(params), encoding="utf-8")
    with pytest.raises(ValueError, match="format version 12"):
        resume_hybrid_build(checkpoint)


FLAGGED = ("vary", "cross", "offref")


@pytest.mark.parametrize("drop", [("cross",), FLAGGED])
def test_a_splice_carries_each_kept_analysis_s_n(
    store: Path, genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    drop: tuple[str, ...],
) -> None:
    """#587's sixth criterion (#586's seam 7 refused this release). A splice of a completed
    Hybrid that keeps N carries each kept Analysis's Dense grid column, under its new
    index, and its Overflow N, code for code, and its provenance; dropping every Analysis
    that keeps N leaves a release that declares none. The splice proves and validates it."""
    from tests.test_cpra_completion import _project_on_the_first_eigenvector

    _project_on_the_first_eigenvector(monkeypatch)
    completed = _completed(store, tmp_path, genome)
    grid, overflow = dense_n(completed), overflow_n(completed)
    assert set(grid) == set(FLAGGED) and grid["cross"], "fixture: the completion kept N"
    spliced = tmp_path / "spliced"
    result = CliRunner().invoke(app, [
        "splice-release", str(completed), str(spliced), "--drop", ",".join(drop),
        "--byte-genome", str(genome), "--dbsnp", str(study_dbsnp(genome)),
    ])
    assert result.exit_code == 0, (result.output, result.exception)
    assert json.loads(result.stdout)["validate"]["ok"]
    kept = [analysis for analysis in FLAGGED if analysis not in drop]
    root, dense = manifest_of(spliced), manifest_of(dense_component_path(spliced))
    recorded = [entry["analysis_id"] for entry in root["provenance"]["sample_size"]["analyses"]]
    assert recorded == kept
    if not kept:
        assert "n" not in root["encoding"] and "n_grid" not in dense["encoding"]
        assert "n" not in zarr.open_group(dense_component_path(spliced) / "data.zarr", mode="r")
        assert "n" not in zarr.open_group(spliced / "data.zarr" / "ragged", mode="r")
        return
    assert root["encoding"]["n"] == {"kind": "uint32"}
    ids = list(analyses_column(spliced, "analysis_id"))
    assert dense["encoding"]["n_grid"]["analysis_index"] == [ids.index(a) for a in kept]
    assert dense_n(spliced) == {analysis: grid[analysis] for analysis in kept}
    assert overflow_n(spliced) == {analysis: overflow[analysis] for analysis in ids}


#: The Increment's one Analysis: N varying over its Dense Component rows and two Overflow
#: rows, one of which (`1:100003:T:C`) crosses onto the completion panel, as SOURCE's
#: `cross` does: splice-add requires both sides to record crossovers alike.
ADDED = ("hg38", [
    ("1", 100_001, "G", "A", 0.25, 0.1, 0.3),
    ("1", 100_002, "A", "C", 0.25, 0.1, 0.3),
    ("1", 100_003, "T", "C", 0.25, 0.1, 0.3),
    ("1", 100_012, "A", "G", 0.25, 0.1, 0.3),
], ["4000", "4500", "4700", "4800"])


def _increment(
    source: Path, store: Path, tmp_path: Path, genome: Path, monkeypatch: pytest.MonkeyPatch,
    study: dict[str, tuple[str, list[Any], list[str]]],
    not_imputed: dict[str, str] | None = None,
) -> tuple[Path, Path]:
    """An Increment of ``source`` holding ``study``, built and completed (``not_imputed``
    left Observed-Only), and the source record it was built with."""
    from opengwasdb.completion.ld_panel import PanelSource
    from opengwasdb.layouts.hybrid.complete import complete_hybrid_store
    from tests.test_splice_cpra_add import _source_record

    # Three rows cannot reach the 500 an orientation is verified on against SOURCE's EAF
    # Baselines, to which an Increment is pinned (ADR 0112 §3); orientation is not these
    # tests', so its verdict is not enforced here.
    monkeypatch.setattr(hybrid_build, "enforce_eaf_orientation", lambda *a, **k: None)
    tmp = tmp_path / "increment-inputs"
    tmp.mkdir()
    built = store.parent
    record = _source_record(source, built / "study.variant-ref.tsv.gz", study_dbsnp(genome),
                            tmp / "source.json", panel=built / "panel.txt")
    observed = tmp_path / "increment.observed"
    build_hybrid_from_vcf_manifest(
        write_study(tmp, study, opt_out={}), observed,
        variant_reference=built / "study.variant-ref.tsv.gz",
        reference_panel=built / "panel.txt", chain_file=built / "two_strand.chain",
        store_id="n", release_id="inc", byte_genome=genome, dbsnp=study_dbsnp(genome),
        increment_of=source, source_record=json.loads(record.read_text()),
    )
    increment = tmp_path / "increment.opengwasdb"
    complete_hybrid_store(
        observed, increment, PanelSource(str(tmp_path / "panel"), "EUR"),
        byte_genome=genome, dbsnp=study_dbsnp(genome), increment_of=source,
        not_imputed=not_imputed,
    )
    return increment, record


def _spliced(
    source: Path, increment: Path, record: Path, genome: Path, tmp_path: Path, *args: str,
) -> Any:
    return CliRunner().invoke(app, [
        "splice-release", str(source), str(tmp_path / "spliced"), "--add", str(increment),
        "--source-record", str(record),
        "--byte-genome", str(genome), "--dbsnp", str(study_dbsnp(genome)), *args,
    ])


def test_a_splice_adds_an_increment_that_keeps_n(
    store: Path, genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#587's sixth criterion, for an add. An Increment of a Hybrid that keeps N keeps its
    own Analyses' N, built and completed, and a splice adding it carries both sides' N:
    SOURCE's columns and segments as they were, and the added Analysis's after them."""
    from tests.test_cpra_completion import _project_on_the_first_eigenvector

    _project_on_the_first_eigenvector(monkeypatch)
    source = _completed(store, tmp_path, genome)
    written, builds = _counting_crossovers_and_builds(monkeypatch)
    increment, record = _increment(source, store, tmp_path, genome, monkeypatch,
                                   {"added": ADDED})
    added_grid, added_overflow = dense_n(increment)["added"], overflow_n(increment)["added"]
    assert [added_grid[c] for c in ("1:100001:G:A", "1:100002:A:C", "1:100003:T:C")] == [
        4000, 4500, 4700], "fixture: the Increment keeps N, its crossover's in the grid"
    assert added_overflow == {"1:100012:A:G": 4800}, "fixture: and in its Overflow"
    _the_increment_s_crossover_is_written_once(increment, written, builds)
    result = _spliced(source, increment, record, genome, tmp_path)
    assert result.exit_code == 0, (result.output, result.exception)
    assert json.loads(result.stdout)["validate"]["ok"]
    spliced = tmp_path / "spliced"
    assert dense_n(spliced) == {**dense_n(source), "added": added_grid}
    assert overflow_n(spliced) == {**overflow_n(source), "added": added_overflow}
    recorded = manifest_of(spliced)["provenance"]["sample_size"]["analyses"]
    assert [entry["analysis_id"] for entry in recorded] == [*FLAGGED, "added"]


def _the_increment_s_crossover_is_written_once(
    increment: Path, written: list[int], builds: list[int],
) -> None:
    """An Increment's completion writes its crossover in the Dense pass's band write, once,
    and builds the Dense Top-Hit Index once, from the final cells (#593): the crossover is
    an observation with no score, its exact SE and source N held; the records count the
    one cell it overwrote; and every tier and Top-Hit Count is the final cells'."""
    from tests.test_hybrid_completion import _tiers_are_the_final_cells

    overwritten = manifest_of(dense_component_path(increment))["provenance"]["completion"][
        "crossover_overwritten"]
    assert sum(overwritten["n_imputed"]) + sum(overwritten["n_missing"]) == 1
    assert (sum(written), builds) == (1, [1])
    with open_release(increment).query() as query:
        hits = query.lookup(["1:100003:T:C"], ["added"])
        assert hits.count == 1
        found = {key: hits[key][0] for key in ("association_status", "r2_pred", "se", "n")}
    assert found["association_status"] == "observed"
    assert found["r2_pred"] is None or np.isnan(found["r2_pred"]), "no imputation score"
    assert float(found["se"]) == pytest.approx(0.1, rel=1e-3), "its exact SE"
    assert int(found["n"]) == 4700, "its source N"
    # z 2.5: the crossover is a hit at no tier, so the tiers are held to the brute force.
    _tiers_are_the_final_cells(increment, None)


def _counting_crossovers_and_builds(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[list[int], list[int]]:
    from tests.test_cpra_hybrid import _counting_crossovers_and_builds as counting

    return counting(monkeypatch)


#: The Analyses #579's targeted repair replaces (`cross`, completed with the fix) or leaves
#: Observed-Only (`vary`, whose N counts studies), and the one it drops (`offref`), so that
#: every kept Analysis's reference N was its `sample_size` under either rule.
REPLACED, LEFT_UNCOMPLETED, DROPPED_ONLY = "cross", "vary", "offref"


def _replace_into_an_older_completion(
    store: Path, genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    *, strip: str, repaired: bool = False,
) -> tuple[Path, Any]:
    """#579's targeted repair at fixture scale: SOURCE completed, the Increment re-completes
    `cross` and leaves `vary` uncompleted, and the splice replaces both and drops `offref`.
    ``strip`` names the side whose `completion_reference_n` is taken away, as a completion
    from before #587's ruling leaves it: `source` or `increment`. ``repaired`` gives SOURCE
    the record `repair-sample-sizes` leaves, as OGS-00011's was repaired in place."""
    from tests.test_cpra_completion import _project_on_the_first_eigenvector

    _project_on_the_first_eigenvector(monkeypatch)
    source = _completed(store, tmp_path, genome)
    if strip == "source":
        set_analyses_cells(source, "completion_reference_n", None)
    if repaired:
        _record_an_in_place_repair(source)
    increment, record = _increment(
        source, store, tmp_path, genome, monkeypatch,
        {REPLACED: ADDED, LEFT_UNCOMPLETED: ADDED}, not_imputed={LEFT_UNCOMPLETED: STUDY_COUNTS},
    )
    if strip == "increment":
        set_analyses_cells(increment, "completion_reference_n", None)
    drop = ",".join((REPLACED, LEFT_UNCOMPLETED, DROPPED_ONLY))
    return tmp_path / "spliced", _spliced(source, increment, record, genome, tmp_path,
                                          "--drop", drop)


def test_a_splice_states_the_reference_n_an_older_completion_applied(
    store: Path, genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#579's targeted repair. SOURCE was completed before #587's ruling, so its
    `analyses.tsv` records no `completion_reference_n`: its reference N was each Analysis's
    `sample_size`. A splice adding an Increment that records the column writes it for every
    row: the Increment's values, and for each kept completed row its `sample_size`, blank
    for one not completed; the lineage entry says so. The Increment's `not_imputed` record
    is carried, and the release validates."""
    spliced, result = _replace_into_an_older_completion(
        store, genome, tmp_path, monkeypatch, strip="source")
    assert result.exit_code == 0, (result.output, result.exception)
    assert json.loads(result.stdout)["validate"]["ok"]
    assert analyses_column(spliced, "completed_against") == {
        "const": "EUR", "notn": "EUR", REPLACED: "EUR", LEFT_UNCOMPLETED: ""}
    assert analyses_column(spliced, "completion_reference_n") == {
        "const": "10000", "notn": "10000", REPLACED: "4800", LEFT_UNCOMPLETED: ""}
    record = [{"analysis_id": LEFT_UNCOMPLETED, "reason": STUDY_COUNTS}]
    for component in (spliced, dense_component_path(spliced)):
        assert manifest_of(component)["provenance"]["completion"]["not_imputed"] == record
    entry = manifest_of(spliced)["provenance"]["lineage"][-1]
    assert entry["completion_reference_n"]["filled_from"] == "sample_size"
    assert entry["completion_reference_n"]["analyses"] == ["const", "notn"]


#: What `repair-sample-sizes` finds for each SOURCE Analysis (`AnalysisRepair`): the three
#: whose N varies flagged, `const` read and constant, `notn` excluded by its manifest.
REPAIRED = {
    "vary": ("flagged", {"rows_read": 3, "rows_routed": 3, "rows_matched": 3}),
    "cross": ("flagged", {"rows_read": 3, "rows_routed": 3, "rows_matched": 3}),
    "const": ("raw_constant", {"rows_read": 2}),
    "notn": ("excluded", {}),
    "offref": ("flagged", {"rows_read": 4, "rows_routed": 4, "rows_matched": 3,
                           "rows_unmatched": 1}),
}


def _record_an_in_place_repair(source: Path) -> dict[str, Any]:
    """SOURCE's root manifest given `provenance.sample_size_repair` as `repair-sample-sizes`
    writes it (`_repair_record`): a line per Analysis it examined, and the flagged ids."""
    from opengwasdb.store import open_store
    from opengwasdb.store.sample_size_repair import AnalysisRepair, RepairInputs, _repair_record

    ids = list(analyses_column(source, "analysis_id"))
    outcomes = [AnalysisRepair(aid, ids.index(aid), outcome, **counts)
                for aid, (outcome, counts) in REPAIRED.items()]
    record = _repair_record(outcomes, RepairInputs(Path("m.tsv"), Path("g.2bit"), Path("d")),
                            "2026-12-13T00:00:00+00:00")
    assert sorted(record["flagged"]) == sorted(FLAGGED), "fixture: the Analyses that keep N"
    open_store(source).amend_provenance({"sample_size_repair": record})
    return record


def test_a_splice_carries_an_in_place_repair_s_record_for_the_kept(
    store: Path, genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#579's targeted repair met OGS-00011's in-place N repair (13 Dec): SOURCE's
    `sample_size_repair` holds a line per Analysis examined and the ids it flagged. The
    splice keeps the kept Analyses' lines, exactly, and flags only among them (#597): a
    replaced Analysis was rebuilt from its sources, so the repair no longer describes it,
    and the Increment holds no such record. OGS-00011's copy flagged all 955 after it."""
    spliced, result = _replace_into_an_older_completion(
        store, genome, tmp_path, monkeypatch, strip="source", repaired=True)
    assert result.exit_code == 0, (result.output, result.exception)
    assert json.loads(result.stdout)["validate"]["ok"]
    written = manifest_of(tmp_path / "completed.opengwasdb")["provenance"]["sample_size_repair"]
    repair = manifest_of(spliced)["provenance"]["sample_size_repair"]
    kept = [line for line in written["analyses"] if line["analysis_id"] == "const"]
    assert repair == {**written, "flagged": [], "analyses": kept}


def test_a_splice_plan_refuses_a_per_analysis_record_it_cannot_carry(
    store: Path, genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A per-Analysis provenance list splice does not know is refused by `--plan`, before
    anything is staged, not hours into the splice at its tables phase (#579, 16 Dec)."""
    from tests.test_cpra_completion import _project_on_the_first_eigenvector

    _project_on_the_first_eigenvector(monkeypatch)
    source = _completed(store, tmp_path, genome)
    path = source / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["provenance"]["made_up"] = {"analyses": [{"analysis_id": "const"}]}
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    increment, record = _increment(source, store, tmp_path, genome, monkeypatch,
                                   {REPLACED: ADDED})
    result = _spliced(source, increment, record, genome, tmp_path, "--drop", REPLACED, "--plan")
    assert result.exit_code != 0
    assert "made_up/analyses" in result.output
    assert not (tmp_path / "spliced").exists()


@pytest.mark.parametrize("sample_size", ["10000", "12.5", "1e5", "0", "-3", "", "nan", "inf",
                                         "abc"])
def test_a_splice_reads_a_sample_size_as_completion_reads_it(sample_size: str) -> None:
    """The reference N a splice restates for an older SOURCE's kept row is the one that
    completion applied (#579): its `sample_size` read by completion's own reader
    (`sample_size_reference_n`), not a copy of it (review, fix round 1), so a value one
    reads as no N the other never fills."""
    from types import SimpleNamespace

    from opengwasdb.completion import r2_score
    from opengwasdb.layouts.hybrid import splice_reference_n

    assert splice_reference_n.sample_size_reference_n is r2_score.sample_size_reference_n
    analysis: Any = SimpleNamespace(analysis_id="kept", sample_size=sample_size)
    completion = r2_score.reference_n_text(
        r2_score.reference_sample_sizes([(0, analysis)]), 0, completed=True)
    filled = splice_reference_n.filled_value(
        {"completed_against": "EUR", "sample_size": sample_size})
    assert filled == completion
    assert splice_reference_n.filled_value(
        {"completed_against": "", "sample_size": sample_size}) == ""


def test_a_splice_refuses_an_increment_that_records_no_reference_n_where_source_does(
    store: Path, genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The other way round, the added rows would be stated at no reference N where the
    kept ones are: refused by name before anything is written."""
    spliced, result = _replace_into_an_older_completion(
        store, genome, tmp_path, monkeypatch, strip="increment")
    assert result.exit_code != 0
    assert "completion_reference_n" in str(result.exception) + result.output, result.output
    assert not spliced.exists()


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


def test_complete_hybrid_completes_both_components_with_n(
    store: Path, genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#587's third criterion. `complete-hybrid` fits each flagged Analysis's Dense
    Component tags at their stored N; the completed Dense Component's grid holds each
    observed cell's source N, a crossover's Overflow N included, and the missing code at
    every fill; and the rebuilt Overflow's `n` plane holds the N of every row it keeps."""
    from opengwasdb.completion import block
    from opengwasdb.validation import validate_store
    from tests.test_cpra_completion import _project_on_the_first_eigenvector

    _project_on_the_first_eigenvector(monkeypatch)
    fitted: dict[tuple[int, int], float] = {}
    kernel = block.complete_block_for_analysis

    def spy(z, se, eaf, positions, *args, n_dense=None, **kwargs):
        if n_dense is not None:
            fitted.update({
                (int(p), round(float(abs(z_)), 3)): float(n)
                for p, n, z_ in zip(positions, n_dense, z, strict=True) if np.isfinite(z_)
            })
        return kernel(z, se, eaf, positions, *args, n_dense=n_dense, **kwargs)

    monkeypatch.setattr(block, "complete_block_for_analysis", spy)
    out = _completed(store, tmp_path, genome)
    # The fit was given `vary`'s Dense N at its tags (its 3000 and 1000 among them).
    assert {1000.0, 2000.0, 3000.0} <= set(fitted.values())
    assert "1:100003:T:C" in dense_cpras(out), "fixture: the panel extended the component"
    grid = dense_n(out)
    want_dense = {
        analysis: {**cells, **({"1:100003:T:C": 6000} if analysis == "cross" else {})}
        for analysis, cells in DENSE_N.items()
    }
    for analysis, cells in want_dense.items():
        held = {c: n for c, n in grid[analysis].items() if n != N_MISSING}
        assert held == {c: n for c, n in cells.items() if n != N_MISSING}, analysis
    imputed = _imputed_dense_cells(out)
    for analysis, cells in grid.items():
        assert all(cells[c] == N_MISSING for c in imputed[analysis]), analysis
    assert set(imputed["cross"]) == {"1:100009:G:A", "1:100011:C:T"}, "fixture: cross is filled"
    overflow = overflow_n(out)
    want_overflow = {**OVERFLOW_N, "cross": {}}  # its one Overflow row crossed over
    for analysis, cells in want_overflow.items():
        assert overflow[analysis] == cells, analysis
    assert overflow["const"] == {}, "const's Overflow row crossed over too"
    assert validate_store(out).errors == []
    _assert_column_parts_write_the_n_a_whole_band_does(store, tmp_path, genome, monkeypatch)


def _assert_column_parts_write_the_n_a_whole_band_does(
    store: Path, tmp_path: Path, genome: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#599 review round 2: a band split by column shard writes its planes a part at a
    time, but the `n` grid, narrower than the planes, a band at a time from its parts'
    columns of it. In shards two Analyses wide, a band in parts writes the completed Dense
    Component a band written whole does, its `n` grid among it."""
    from reader_constants import set_reader_constant

    import opengwasdb.layouts.dense.complete as dense_complete
    import opengwasdb.store_reader.layout as layout_module
    from tests.cpra_stores import zarr_values

    set_reader_constant(monkeypatch, layout_module, "DENSE_SHARD_SHAPE", (2, 2))
    set_reader_constant(monkeypatch, layout_module, "DENSE_CHUNK_SHAPE", (1, 2))
    monkeypatch.setattr(dense_complete, "DEFAULT_CHUNK_SHAPE", (1, 2))
    monkeypatch.setattr(dense_complete, "_BAND_ROWS", 2)
    whole = _completed(store, tmp_path, genome, "whole.opengwasdb")
    sizes: list[int] = []
    real = dense_complete._write_band_sizes

    def spied(plan: Any, band: int, r0: int, r1: int) -> None:
        sizes.append(len([p for p in plan.parts if p.j1 > p.j0]))
        real(plan, band, r0, r1)

    monkeypatch.setattr(dense_complete, "_write_band_sizes", spied)
    monkeypatch.setattr(dense_complete, "_PART_SHARDS", 1)
    parts = _completed(store, tmp_path, genome, "parts.opengwasdb")
    grid = zarr.open_group(str(parts / "dense" / "data.zarr"), mode="r")
    assert grid["n"].shape[1] < grid["z"].shape[1], "fixture: the n grid is narrower"
    assert sizes and max(sizes) >= 2, "fixture: a band's n rows from two parts"
    assert zarr_values(parts / "dense") == zarr_values(whole / "dense")
    assert zarr_values(parts) == zarr_values(whole)


def test_complete_hybrid_reads_the_overflow_once_for_its_largest_n(
    store: Path, genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each Analysis's reference N is the largest N it stores in either component (#587),
    and the Overflow's is taken in the completion's one decode of the Overflow, never in a
    pass of its own (#593): every source read is counted by component, plane and phase, and
    no phase but the decode reads a plane of the Overflow's associations, its `n` among
    them. `cross`'s largest is its Overflow's 6,000, above its Dense Component's 5,000, and
    is the N it is completed at; `vary`'s, the Dense Component's 3,000, is read from the
    grid; and an N code no count spells, in the Overflow, is refused before any block runs,
    as the decode refuses it."""
    from benchmarks.benchmark_hybrid_finalisation import counting_source_reads
    from opengwasdb.layouts.dense import complete as dense_complete
    from tests.test_cpra_completion import _project_on_the_first_eigenvector
    from tests.test_cpra_hybrid import _require_one_overflow_pass

    _project_on_the_first_eigenvector(monkeypatch)
    plans: list[Any] = []
    real = dense_complete._scoring_plan

    def kept(*args: Any, **kwargs: Any) -> Any:
        plans.append(real(*args, **kwargs))
        return plans[-1]

    monkeypatch.setattr(dense_complete, "_scoring_plan", kept)
    with counting_source_reads(store) as reads:
        out = _completed(store, tmp_path, genome)
    assert "n" in reads.by_plane("overflow"), "fixture: the Overflow keeps N"
    _require_one_overflow_pass(reads, store, "n")
    [plan] = plans
    ids = [a.analysis_id for a in read_analysis_records(store / "analyses.tsv")]
    reference = {ids[i]: n for i, n in plan.reference_n.sizes.items()}
    assert (reference["cross"], reference["vary"]) == (6000.0, 3000.0), reference
    recorded = {a.analysis_id: a.completion_reference_n
                for a in read_analysis_records(out / "analyses.tsv")}
    assert recorded["cross"] == "6000", recorded

    damaged = Path(shutil.copytree(store, tmp_path / "damaged.opengwasdb"))
    plane = zarr.open_array(damaged / "data.zarr" / "ragged" / "n", mode="r+")
    codes = np.asarray(plane[:])
    codes[0] = 0
    plane[:] = codes
    blocks: list[int] = []
    run_block = dense_complete._run_block
    monkeypatch.setattr(dense_complete, "_run_block",
                        lambda *a, **k: blocks.append(1) or run_block(*a, **k))
    with pytest.raises(ValueError, match="n code 0, which is no sample size"):
        _completed(damaged, tmp_path / "again", genome)
    assert blocks == []


#: Why the owner left an Analysis uncompleted (14 Dec): its `n` column counts studies.
STUDY_COUNTS = "n column holds study counts, not a sample size (owner, 14 Dec)"


def _complete_not_imputing(
    store: Path, genome: Path, tmp_path: Path, named: dict[str, str] | str,
    out: str = "completed",
) -> tuple[Path, Any]:
    """`complete-hybrid --not-imputed` of ``store``, the named Analyses and reasons in a
    JSON file (``named`` as text is written as it is): the destination and the CLI's
    result."""
    notes = tmp_path / f"{out}.not-imputed.json"
    notes.write_text(named if isinstance(named, str) else json.dumps(named), encoding="utf-8")
    panel = tmp_path / "panel"
    if not panel.exists():
        _completion_panel(panel)
    dst = tmp_path / f"{out}.opengwasdb"
    result = CliRunner().invoke(app, [
        "complete-hybrid", str(store), str(dst), "--ld-panel", str(panel),
        "--byte-genome", str(genome), "--dbsnp", str(study_dbsnp(genome)),
        "--not-imputed", str(notes),
    ])
    return dst, result


def test_complete_hybrid_leaves_each_named_analysis_uncompleted(
    store: Path, genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The owner's ruling of 14 Dec (#579): an Analysis whose `n` counts studies is not
    completed. `--not-imputed` leaves it Observed-Only inside the completed release: no
    imputed cell, `completed_against` and `completion_reference_n` blank, while every
    other Analysis is completed; both manifests record it, with its reason, in
    `provenance.completion.not_imputed`, which is the evidence `validate` reads."""
    from opengwasdb.validation import validate_store
    from tests.test_cpra_completion import _project_on_the_first_eigenvector

    _project_on_the_first_eigenvector(monkeypatch)
    out, result = _complete_not_imputing(store, genome, tmp_path, {"cross": STUDY_COUNTS})
    assert result.exit_code == 0, (result.output, result.exception)
    against = analyses_column(out, "completed_against")
    assert against["cross"] == "" and against["vary"] == "EUR", against
    assert analyses_column(out, "completion_n_imputed_total")["cross"] == "0"
    assert analyses_column(out, "completion_reference_n")["cross"] == ""
    # Completed, cross holds two fills (test_complete_hybrid_completes_both_components_with_n).
    assert _imputed_dense_cells(out)["cross"] == [], "cross is left Observed-Only"
    record = [{"analysis_id": "cross", "reason": STUDY_COUNTS}]
    for component in (out, dense_component_path(out)):
        assert manifest_of(component)["provenance"]["completion"]["not_imputed"] == record
    assert validate_store(out).errors == []


def _edit_completion(copy: Path, change: Any) -> None:
    """``change`` both manifests' `provenance.completion`."""
    for component in (copy, dense_component_path(copy)):
        path = component / "manifest.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        change(manifest["provenance"]["completion"])
        path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def _forget_not_imputed(copy: Path) -> None:
    _edit_completion(copy, lambda completion: completion.pop("not_imputed"))


def _forget_the_root_record(copy: Path) -> None:
    path = copy / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["provenance"]["completion"].pop("not_imputed")
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def _name_a_completed_analysis(copy: Path) -> None:
    _edit_completion(copy, lambda completion: completion["not_imputed"].append(
        {"analysis_id": "vary", "reason": STUDY_COUNTS}))


def _name_an_unknown_analysis(copy: Path) -> None:
    _edit_completion(copy, lambda completion: completion["not_imputed"].append(
        {"analysis_id": "ghost", "reason": STUDY_COUNTS}))


def _name_one_twice(copy: Path) -> None:
    """A blank reason hidden behind a valid one for the same id (review, fix round 1)."""
    _edit_completion(copy, lambda completion: completion["not_imputed"].insert(
        0, {"analysis_id": "cross", "reason": " "}))


def _leave_a_fully_observed_analysis_unrecorded(copy: Path) -> None:
    """`vary` holds no imputed and no missing cell (the fixture says so): blanked, it is an
    eligible Analysis left uncompleted with nothing for the attempt counts to miss, which
    only the routing rule can see (review, fix round 1)."""
    assert analyses_column(copy, "completion_n_missing_total")["vary"] == "0", "fixture"
    assert analyses_column(copy, "completion_n_imputed_total")["vary"] == "0", "fixture"
    set_analyses_cells(copy, "completed_against", "", only="vary")
    set_analyses_cells(copy, "completion_reference_n", "", only="vary")


ROUTING = "completion.not_imputed"


@pytest.mark.parametrize(("break_it", "expected"), [
    (_forget_not_imputed, {ROUTING: "'cross'", "completion.quality_counts": "analysis 1:"}),
    (_forget_the_root_record, {ROUTING: "Dense Component"}),
    (_name_a_completed_analysis, {ROUTING: "'vary'"}),
    (_name_an_unknown_analysis, {ROUTING: "'ghost'"}),
    (_name_one_twice, {ROUTING: "more than once"}),
    (_leave_a_fully_observed_analysis_unrecorded, {ROUTING: "'vary'"}),
], ids=["no-record", "no-root-record", "names-a-completed", "names-unknown", "names-twice",
        "fully-observed-unrecorded"])
def test_validate_holds_an_uncompleted_analysis_to_its_record(
    store: Path, genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    break_it: Any, expected: dict[str, str],
) -> None:
    """Routing has a rule of its own, `completion.not_imputed` (#579, fix round 1): an
    Analysis the ancestry filter admits and the release leaves uncompleted is named in both
    manifests' `not_imputed`, identically; without it the release fails as a broken filter
    would, cells to miss or none. A record naming an Analysis twice, one the release does
    not hold, or one that was completed after all fails it too. The intact release passes."""
    from opengwasdb.validation import validate_store
    from opengwasdb.validation.rule import Severity
    from tests.test_cpra_completion import _project_on_the_first_eigenvector

    _project_on_the_first_eigenvector(monkeypatch)
    out, result = _complete_not_imputing(store, genome, tmp_path, {"cross": STUDY_COUNTS})
    assert result.exit_code == 0, (result.output, result.exception)
    assert validate_store(out).errors == [], "fixture: the intact release validates"
    break_it(out)
    failed = [(f.rule, f.message) for f in validate_store(out).findings
              if f.severity is Severity.ERROR]
    for rule, text in expected.items():
        assert any(name == rule and text in message for name, message in failed), failed
    assert {name for name, _message in failed} <= {*expected, "completion.quality_counts"}, failed


@pytest.mark.parametrize(("named", "refusal"), [
    ({"nobody": STUDY_COUNTS}, "'nobody'"),
    ({"cross": " "}, "reason"),
    ('{"cross": " ", "cross": "' + STUDY_COUNTS + '"}', "more than once"),
])
def test_complete_hybrid_refuses_a_not_imputed_list_it_cannot_honour(
    store: Path, genome: Path, tmp_path: Path, named: dict[str, str] | str, refusal: str,
) -> None:
    """An id the source does not hold, one named with no reason, or one named twice (a
    blank reason hidden behind a valid one, which a JSON object would keep only the last
    of) is refused before anything is written."""
    from tests.cli_output import normalize_cli_output

    out, result = _complete_not_imputing(store, genome, tmp_path, named)
    assert result.exit_code != 0
    said = normalize_cli_output(str(result.exception) + result.output)
    assert refusal in said, (result.output, result.exception)
    assert not out.exists()


def _imputed_dense_cells(store: Path) -> dict[str, list[str]]:
    """Each Analysis's imputed Dense Component cells, by CPRA."""
    ids = list(analyses_column(store, "analysis_id"))
    codes = np.asarray(
        zarr.open_group(dense_component_path(store) / "data.zarr", mode="r")["r2_pred"]
    )
    cpras = dense_cpras(store)
    return {
        analysis: [cpras[r] for r in np.flatnonzero(codes[:, j] != 255).tolist()]
        for j, analysis in enumerate(ids)
    }


#: The contract bundle's Hybrid, whose SE the joint fit codes `int8_residual`.
CONTRACT_HYBRID = (
    Path(__file__).parent / "store_reader_contract" / "0.4.0" / "releases" / "hybrid_observed"
)


def test_a_hybrid_keeping_n_keeps_its_residual_se_and_validates(tmp_path: Path) -> None:
    """The contract world's `b` keeps its N (all on the panel): its Hybrid declares the two
    halves beside `int8_residual` SE, ogquery opens it, and `ogdb validate` accepts it."""
    from ogquery.csr import RaggedCSRReader

    root, dense = manifest_of(CONTRACT_HYBRID), manifest_of(dense_component_path(CONTRACT_HYBRID))
    assert root["encoding"]["se"]["kind"] == "int8_residual"
    assert dense["encoding"]["se"] == root["encoding"]["se"]
    index = list(analyses_column(CONTRACT_HYBRID, "analysis_id")).index("b")
    assert dense["encoding"]["n_grid"] == {"kind": "uint32", "analysis_index": [index]}
    assert root["encoding"]["n"] == {"kind": "uint32"} and "n" not in dense["encoding"]
    n = RaggedCSRReader(CONTRACT_HYBRID).n_slice(0, 10**9)
    assert len(n) and np.isnan(n).all()  # `b` has no Overflow row, and only `b` keeps N
    assert _failed(_copy(CONTRACT_HYBRID, tmp_path)) == set()


def test_the_largest_n_of_decoded_counts_is_the_largest_of_their_codes() -> None:
    """A Hybrid completion takes each Analysis's largest Overflow N from its decode (#593):
    the counts the Store Reader decodes the codes to, exactly, in `float64`, NaN for the
    missing code. Their maximum is the maximum `sequence_largest_sample_sizes` takes over
    the codes, as `int64`, an Analysis holding none absent, whatever the pieces: in
    `analysis_index` order, as a decode reads them, or shuffled. A count no code spells --
    0, a fraction, above `N_MAX` -- is refused by Analysis, never read as one; the codes'
    own refusal is unchanged."""
    from ogquery.encoding.codec import decode_sample_sizes

    from opengwasdb.store.largest_sample_size import LargestSampleSizes
    from opengwasdb.store_reader.encoding.plan import N_MAX

    rng = np.random.default_rng(593)
    analysis = np.sort(rng.integers(0, 7, 5_000))
    codes = rng.integers(1, 3_000_000, 5_000).astype(np.uint32)
    codes[rng.random(5_000) < 0.3] = N_MISSING
    codes[analysis == 4] = N_MISSING  # one Analysis holding no N
    codes[17] = N_MAX
    by_codes, by_counts = LargestSampleSizes(7), LargestSampleSizes(7)
    for part in np.array_split(np.arange(5_000), 9):
        by_codes.add_codes(analysis[part], codes[part], "codes")
        by_counts.add(analysis[part], decode_sample_sizes(codes[part], "uint32"))
    want = {int(a): float(codes[(analysis == a) & (codes != N_MISSING)].astype(np.int64).max())
            for a in range(7) if a != 4}
    assert by_codes.sizes() == by_counts.sizes() == want
    assert want[int(analysis[17])] == float(N_MAX)
    shuffled, unsorted = rng.permutation(5_000), LargestSampleSizes(7)
    for part in np.array_split(shuffled, 9):
        unsorted.add(analysis[part], decode_sample_sizes(codes[part], "uint32"))
    assert unsorted.sizes() == want
    for bad in (0.0, 2.5, float(N_MAX) + 1, -3.0):
        counts = np.array([10.0, bad, np.nan])
        with pytest.raises(ValueError, match=r"analysis_index 6 holds N .*no sample size"):
            LargestSampleSizes(7).add(np.array([5, 6, 6]), counts)
    with pytest.raises(ValueError, match="analysis_index 3 holds code 0"):
        LargestSampleSizes(7).add_codes(np.array([3]), np.array([0], dtype=np.uint32), "x")


def test_one_banded_pass_reads_the_grids_floors_and_largest_n_as_a_serial_read(
    store: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """A completion reads a Dense grid's observed MAF floors and the largest N of its `n`
    grid in one banded pass before its blocks (`grid_observations`, #599). Split a row a
    band across forked workers, it gives exactly what one whole serial read gives: the
    lowest usable MAF of each Analysis's cells with a Z, and its column's largest N. One
    Analysis's lowest-frequency cell is read with its EAF and no Z, a missing cell, so it
    floors nothing: its floor is its next one, never that cell's."""
    import dataclasses

    from opengwasdb.store import observed_maf_floor
    from opengwasdb.store.largest_sample_size import grid_largest_sample_sizes
    from opengwasdb.store.observed_maf_floor import FloorReader, grid_observations
    from opengwasdb.store.open import open_store
    from opengwasdb.store_reader.associations import Cells, DenseGridReader

    dense = open_store(dense_component_path(store))
    ids = [a.analysis_id for a in read_analysis_records(store / "analyses.tsv")]
    reader = DenseGridReader.open(dense.arrays(mode="r"), dense.manifest.encoding, source="test")
    whole = reader.inspect(
        Cells.variants(np.arange(reader.n_variants)), expect_spaces=reader.spaces
    ).associations("test")
    z = whole.z.reshape(-1, len(ids)).copy()
    eaf = whole.eaf.reshape(-1, len(ids)).astype(np.float64)
    maf = np.where(np.isnan(z) | np.isnan(eaf), np.inf, np.minimum(eaf, 1 - eaf))
    unique = [c for c in range(len(ids)) if np.isfinite(maf[:, c]).sum() > 1
              and (maf[:, c] == maf[:, c].min()).sum() == 1]
    assert unique, "fixture: an Analysis with one lowest-frequency cell and others"
    hidden = (int(np.argmin(maf[:, unique[0]])), unique[0])
    z[hidden] = np.nan  # its EAF stays: a missing cell, read with a frequency
    eaf[np.isnan(z)] = np.nan
    serial = FloorReader(ids)
    serial.add_grid(eaf)
    largest = grid_largest_sample_sizes(dense)
    assert reader.n_variants > 2 and largest and serial.floors().floors, "fixture"
    assert serial.floors().floors[hidden[1]] > maf[hidden], "fixture: the hidden cell floored"

    class _Hiding:
        """The grid's reader, its cell ``hidden`` read with its EAF and no Z."""

        def __init__(self, real: Any) -> None:
            self.real = real

        def __getattr__(self, name: str) -> Any:
            return getattr(self.real, name)

        def inspect(self, cells: Any, **kwargs: Any) -> Any:
            return _HiddenZ(self.real.inspect(cells, **kwargs), np.asarray(cells.vi),
                            self.real.n_analyses)

    class _HiddenZ:
        def __init__(self, found: Any, rows: np.ndarray, width: int) -> None:
            self.found, self.rows, self.width = found, rows, width

        def associations(self, source: str) -> Any:
            got = self.found.associations(source)
            zz = np.array(got.z).reshape(-1, self.width)
            zz[np.flatnonzero(self.rows == hidden[0]), hidden[1]] = np.nan
            return dataclasses.replace(got, z=zz.reshape(-1))

    real_open = observed_maf_floor.DenseGridReader.open
    monkeypatch.setattr(observed_maf_floor.DenseGridReader, "open",
                        lambda *a, **k: _Hiding(real_open(*a, **k)))

    rows = reader.n_variants
    monkeypatch.setattr(observed_maf_floor, "grid_bands",
                        lambda *a, **k: [(r, r + 1) for r in range(rows)])
    for workers in (1, 3):
        found = grid_observations(dense, ids, floors=True, n_workers=workers)
        assert found.floors == serial.floors(), workers
        assert found.largest == largest, workers
    assert grid_observations(dense, ids, floors=False, n_workers=3).floors is None
    monkeypatch.undo()
    _assert_release_floors_take_the_workers(store, ids, monkeypatch, tmp_path)


def _assert_release_floors_take_the_workers(
    store: Path, ids: list[str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """#599 review round 2: a build records its floors (`release_floors`) over its grid and
    its Overflow, each in a banded pass across the build's workers, and gets what one
    process gets. A window a cell and a band a window, so the Overflow is several bands.

    Review round 3: a floor is a frequency's, so neither pass reads an N: not the Dense
    Component's `n` grid, which the grid pass reduces only for a caller asking its largest
    N, nor the Overflow's `n` plane."""
    from read_counts import counted_reads

    from opengwasdb.store import observed_maf_floor
    from opengwasdb.store.observed_maf_floor import release_floors

    serial = release_floors(store, ids)
    assert serial.floors, "fixture: floors"
    passes: list[tuple[str, int, int]] = []
    real = observed_maf_floor.banded_pass

    def spied(work: Any, bands: Any, n_workers: int, **kwargs: Any) -> Any:
        passes.append((kwargs["what"], n_workers, len(bands)))
        return real(work, bands, n_workers, **kwargs)

    monkeypatch.setattr(observed_maf_floor, "banded_pass", spied)
    monkeypatch.setattr(observed_maf_floor, "_SEQUENCE_WINDOW", 1)
    monkeypatch.setattr(observed_maf_floor, "_SEQUENCE_BAND_WINDOWS", 1)
    with counted_reads(monkeypatch, tmp_path / "floor-reads") as reads:
        assert release_floors(store, ids, n_workers=3) == serial
    for plane in ("dense/data.zarr/z", "data.zarr/ragged/z"):
        assert reads.bytes_read(store, plane) > 0, f"fixture: the floors read {plane}"
    for plane in ("dense/data.zarr/n", "data.zarr/ragged/n"):
        assert (store / plane).exists(), f"fixture: the release keeps {plane}"
        assert reads.bytes_read(store, plane) == 0, f"floors read {plane}"
    assert {what for what, _, _ in passes} == {
        "the observed MAF floors and largest N", "the observed MAF floors of a sequence"}
    assert all(workers == 3 for _, workers, _ in passes), passes
    assert max(n for what, _, n in passes if "sequence" in what) > 1, "fixture: bands"


def _made(directory: Path) -> Path:
    directory.mkdir()
    return directory


def test_a_resume_s_overflow_decode_reduces_no_n_but_still_refuses_a_bad_one(
    store: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#599 review: a Hybrid completion's resume decodes the Overflow again for its columns
    (`summarise=False`), its largest N already in its checkpoint, so it reduces none: the
    decode of this Overflow, which keeps N, used to take every window's maxima and discard
    them. It still refuses an N that is no sample size, as a fresh decode does, and a
    fresh decode (`summarise`) takes each Analysis's largest Overflow N."""
    from opengwasdb.layouts.hybrid import complete as hybrid_complete
    from tests.test_cpra_completion import derivations

    derived = derivations(monkeypatch)
    resumed = hybrid_complete._read_overflow_columns(
        store, summarise=False, scratch=_made(tmp_path / "resumed"))
    assert derived == [], "a resume's decode reduced N it discards"
    assert resumed.record.largest is None
    fresh = hybrid_complete._read_overflow_columns(
        store, summarise=True, scratch=_made(tmp_path / "fresh"))
    assert "add" in derived, "fixture: a fresh decode reduces the N its Overflow keeps"
    names = list(analyses_column(store, "analysis_id"))
    assert fresh.record.largest == {
        names.index(name): float(max(sizes.values()))
        for name, sizes in OVERFLOW_N.items() if sizes
    }

    real = hybrid_complete.CsrReader.read

    def zero_n(self: Any, *args: Any, **kwargs: Any) -> Any:
        found = real(self, *args, **kwargs)
        if found.n is not None and (~np.isnan(found.n)).any():
            found.n[np.flatnonzero(~np.isnan(found.n))[0]] = 0.0
        return found

    monkeypatch.setattr(hybrid_complete.CsrReader, "read", zero_n)
    with pytest.raises(ValueError, match="no sample size"):
        hybrid_complete._read_overflow_columns(
            store, summarise=False, scratch=_made(tmp_path / "bad"))


def test_the_overflow_is_decoded_in_bands_across_workers_as_one_process_decodes_it(
    store: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#599 review: a Hybrid completion's one decode of its Overflow runs as a banded pass
    across the completion's workers, each band whole windows of the reader's: the columns
    written, the variants used, the floors and the largest N are the one-process decode's,
    whatever the split (here a window a cell and a band a window)."""
    from opengwasdb.layouts.hybrid import complete as hybrid_complete
    from tests.cpra_stores import without_observed_floors

    source = tmp_path / "source.opengwasdb"
    shutil.copytree(store, source)
    without_observed_floors(source)  # built before #568: the decode derives its floors

    def decoded(name: str, workers: int) -> Any:
        return hybrid_complete._read_overflow_columns(
            source, summarise=True, scratch=_made(tmp_path / name), n_workers=workers)

    serial = decoded("serial", 1)
    bands: list[int] = []
    real = hybrid_complete.banded_pass

    def spied(work: Any, cut: Any, *args: Any, **kwargs: Any) -> Any:
        bands.append(len(cut))
        return real(work, cut, *args, **kwargs)

    monkeypatch.setattr(hybrid_complete, "banded_pass", spied)
    monkeypatch.setattr(hybrid_complete, "_DECODE_WINDOW", 1)
    monkeypatch.setattr(hybrid_complete, "_DECODE_BAND_WINDOWS", 1)
    banded = decoded("banded", 3)
    total = int(serial.offsets[-1])
    assert total > 3 and bands == [total], "fixture: the decode ran a band a cell"
    for name in ("variant_index", "z", "se", "eaf", "n"):
        want, got = getattr(serial, name)[0:total], getattr(banded, name)[0:total]
        assert want.dtype == got.dtype and want.tobytes() == got.tobytes(), name
    assert bytes(serial.used).rstrip(b"\0") == bytes(banded.used).rstrip(b"\0")
    assert serial.record.largest and banded.record.largest == serial.record.largest
    assert serial.record.floors is not None and serial.record.floors.floors
    assert banded.record.floors == serial.record.floors


def test_the_sequence_s_largest_n_is_read_in_bands_across_workers(
    store: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#599 review: a Ragged completion's fallback read of each Analysis's largest N, over
    its `n` plane, runs as a banded pass across the completion's workers: the bands' largest,
    taken together, are the serial read's, whatever their split (here, this Hybrid's
    Overflow plane a cell a band)."""
    from opengwasdb.store import largest_sample_size
    from opengwasdb.store_reader.stored import sequence_arrays

    plane = sequence_arrays(store)["n"]
    assert int(plane.shape[0]) > 2, "fixture: the plane splits into several bands"
    monkeypatch.setattr(largest_sample_size, "_SEQUENCE_STEP", 1)
    passes: list[tuple[int, int]] = []
    real = largest_sample_size.banded_pass

    def counted(work: Any, bands: Any, n_workers: int, **kwargs: Any) -> Any:
        passes.append((len(bands), n_workers))
        return real(work, bands, n_workers, **kwargs)

    monkeypatch.setattr(largest_sample_size, "banded_pass", counted)
    names = list(analyses_column(store, "analysis_id"))
    want = {names.index(name): float(max(sizes.values()))
            for name, sizes in OVERFLOW_N.items() if sizes}
    assert largest_sample_size.sequence_largest_sample_sizes(store, n_workers=3) == want
    assert passes == [(int(plane.shape[0]), 3)]


def test_the_overflow_decode_reads_each_chunk_of_its_planes_once(
    store: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#599 review: the Overflow's banded decode reads each chunk of each plane it decodes
    once, in whichever worker, its bands cut at whole windows of whole chunks. Planes
    stored a window to a chunk, so a band re-reading a neighbour's chunk shows."""
    from read_counts import counted_reads, rechunked

    from opengwasdb.layouts.hybrid import complete as hybrid_complete

    source = tmp_path / "source.opengwasdb"
    shutil.copytree(store, source)
    planes = ("z", "se", "eaf", "n", "variant_index")
    rechunked(source, (1,), (1,), planes=planes, group_path="data.zarr/ragged")
    monkeypatch.setattr(hybrid_complete, "_DECODE_WINDOW", 1)
    monkeypatch.setattr(hybrid_complete, "_DECODE_BAND_WINDOWS", 1)
    with counted_reads(monkeypatch, tmp_path / "reads") as reads:
        hybrid_complete._read_overflow_columns(
            source, summarise=True, scratch=_made(tmp_path / "decoded"), n_workers=3)
    for plane in planes:
        counts = reads.chunk_reads(source, f"data.zarr/ragged/{plane}")
        assert len(counts) > 2, f"fixture: {plane} in several chunks, each read"
        assert len(reads.processes(source, f"data.zarr/ragged/{plane}")) > 1, plane
        assert set(counts.values()) == {READS_A_DECODE[plane]}, (plane, counts)


#: How often the decode reads each chunk of a plane. The reader reads `variant_index`
#: twice a window: for the rows, and for the EAF baseline's gather (ogquery's
#: `RaggedEafPlane.read_slice`), which no caller of the reader can hand the first read.
READS_A_DECODE = {"z": 1, "se": 1, "eaf": 1, "n": 1, "variant_index": 2}
