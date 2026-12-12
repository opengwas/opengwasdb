"""A Hybrid Store keeps its sources' per-variant N in both components (#586, ADR 0117).

One 0.4.0 Hybrid study, built from GWAS-VCFs whose FORMAT `SS` is each row's N, with a
Variant Reference that a panel narrows, so an Analysis's rows reach the Dense Component
(on the panel), the Ragged Overflow by routing (on the reference, off the panel) and the
Ragged Overflow through the off-reference fold (on neither):

- `vary`, on hg19 chr3 and lifted, Dense only: its N varies; a lift swaps one row, which
  keeps its N; a duplicate collapses to its first row's N; an SE-0 row is dropped with its
  N of 0.3; and 2000.5 rounds to 2000.
- `cross`: its Dense N is one figure, 5000, and its Overflow N another, 6000. Judged over
  both components, it varies.
- `const`: 5000 on every row of both components. It keeps none.
- `notn`: its `SS` is not a sample size, and its manifest row says so.
- `fold`: two of its rows are off the reference, so its Overflow N reaches the store only
  through the fold; one of them is there twice, agreeing, with two N, and keeps the first.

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
from opengwasdb.store.open import OpenGWASDBStore
from opengwasdb.store_reader.encoding.plan import N_MISSING
from opengwasdb.store_reader.hybrid import dense_component_path, dense_to_shared_path
from opengwasdb.variants.reference import CPRA_MARKER
from tests.cpra_stores import analyses_column, axis_cpras
from tests.dbsnp_writer_fixtures import primary_genome, study_dbsnp
from tests.liftover_fixtures import write_two_strand_chain
from tests.pass2_fixtures import write_vcf

pytestmark = pytest.mark.filterwarnings("ignore::ogquery.format.MixedCpraNormalForms")

NOT_N = "the SS field holds an allele frequency, not a sample size"

#: Each Analysis's GWAS-VCF rows ``(chrom, position, REF, ALT, ES, SE, AF)``, its
#: assembly, and each row's `SS` as spelt.
STUDY: dict[str, tuple[str, list[Any], list[str]]] = {
    "vary": ("hg19", [
        ("3", 100_009, "G", "A", 0.2, 0.1, 0.5),
        # GRCh38 carries C, the ALT, so the lift swaps it to 3:100011:C:T, its N kept.
        ("3", 100_011, "T", "C", 0.6, 0.1, 0.25),
        ("3", 100_003, "T", "C", 0.2, 0.1, 0.5),
        # SE 0: Admission drops the row, and its N 0.3, which would stop the build, with it.
        ("3", 100_010, "T", "C", 0.2, 0.0, 0.5),
        # Twice, agreeing: the rows collapse, and the first one's N is kept.
        ("3", 100_002, "A", "C", 0.2, 0.1, 0.5),
        ("3", 100_002, "A", "C", 0.2, 0.1, 0.5),
    ], ["1000", "2000.5", ".", "0.3", "3000", "4000"]),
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
    "fold": ("hg38", [
        ("1", 100_001, "G", "A", 0.4, 0.1, 0.3),
        # Off the reference: the fold places both in the Overflow.
        ("1", 100_012, "A", "G", 0.4, 0.1, 0.3),
        ("1", 100_013, "C", "T", 0.4, 0.1, 0.3),
        ("1", 100_013, "C", "T", 0.4, 0.1, 0.3),
    ], ["7000", "7100", "7200", "7300"]),
}

#: The Analyses the Variant Reference is extracted from: `fold`'s off-reference rows are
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
    "fold": {"1:100001:G:A": 7000},
}
OVERFLOW_N = {
    "vary": {},
    "cross": {"1:100003:T:C": 6000},
    "fold": {"1:100012:A:G": 7100, "1:100013:C:T": 7200},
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


def build_study(tmp: Path, genome: Path, manifest: Path, *, extract: Path | None = None) -> Path:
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
        dbsnp=study_dbsnp(genome),
    )
    return store


@pytest.fixture(scope="module")
def genome(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return primary_genome(tmp_path_factory.mktemp("genome") / "grch38.bytes")


@pytest.fixture(scope="module")
def store(genome: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    tmp = tmp_path_factory.mktemp("n-hybrid")
    return build_study(tmp, genome, write_study(tmp))


def _manifest(path: Path) -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    return loaded


def dense_cpras(store: Path) -> list[str]:
    """Each Dense Component row's CPRA, through its map onto the shared axis."""
    shared = axis_cpras(store)
    return [shared[int(row)] for row in np.load(dense_to_shared_path(store))]


def dense_n(store: Path) -> dict[str, dict[str, int]]:
    """Each column of the Dense Component's `n` grid, by its Analysis, by CPRA."""
    ids = list(analyses_column(store, "analysis_id"))
    columns = _manifest(dense_component_path(store))["encoding"]["n_grid"]["analysis_index"]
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


def test_the_fixture_reaches_each_component_and_the_fold(store: Path) -> None:
    """The study's rows are where its cases say: the panel, the routed Overflow and the
    folded Overflow."""
    assert sorted(dense_cpras(store)) == sorted(PANEL)
    shared = set(axis_cpras(store))
    assert {"1:100003:T:C", "1:100012:A:G", "1:100013:C:T"} <= shared - set(PANEL)
    assert "3:100011:T:C" not in shared, "the lift swapped vary's row"


def test_an_analysis_whose_n_differs_only_across_components_is_variant_level(
    store: Path,
) -> None:
    """Seam 1: `cross`'s Dense N is one figure and its Overflow N another, so it varies;
    `const`'s is one figure in both, so it keeps none, in either component."""
    assert analyses_column(store, "sample_size_scope") == {
        "vary": "variant_level", "cross": "variant_level", "const": "analysis_level",
        "notn": "analysis_level", "fold": "variant_level",
    }
    assert set(dense_n(store)) == {"vary", "cross", "fold"}
    overflow = overflow_n(store)
    assert overflow["const"] == dict.fromkeys(UNFLAGGED_OVERFLOW["const"], N_MISSING)
    assert overflow["notn"] == {}


def test_each_component_stores_each_row_s_source_n_by_cpra(store: Path) -> None:
    """Seam 2: the Dense grid and the Overflow plane hold the fixture's N, through the
    lift's swap, the duplicate's first row, the dropped row and the rounding."""
    dense, overflow = dense_n(store), overflow_n(store)
    cpras = dense_cpras(store)
    for analysis, expected in DENSE_N.items():
        assert dense[analysis] == {cpra: expected.get(cpra, N_MISSING) for cpra in cpras}, analysis
    for analysis, expected in OVERFLOW_N.items():
        assert overflow[analysis] == expected, analysis


def test_the_fold_keeps_each_off_reference_row_s_n(store: Path) -> None:
    """Seam 3: `fold`'s off-reference rows reach the Overflow through the fold, and their
    N with them, the duplicate keeping its first row's: none is lost to NaN."""
    assert overflow_n(store)["fold"] == {"1:100012:A:G": 7100, "1:100013:C:T": 7200}


def test_the_plan_splits_by_component_and_provenance_covers_both(store: Path) -> None:
    root, dense = _manifest(store), _manifest(dense_component_path(store))
    assert dense["encoding"]["n_grid"] == {"kind": "uint32", "analysis_index": [0, 1, 4]}
    assert "n" not in dense["encoding"]
    assert root["encoding"]["n"] == {"kind": "uint32"} and "n_grid" not in root["encoding"]
    block = root["provenance"]["sample_size"]
    vary, cross, fold = block["analyses"]
    assert [vary["analysis_id"], cross["analysis_id"], fold["analysis_id"]] == [
        "vary", "cross", "fold",
    ]
    assert vary["column"] == "SS" and vary["source_file"].endswith("vary.vcf")
    assert (vary["n_rows"], vary["n_missing"], vary["n_rounded"]) == (4, 1, 1)
    assert vary["max_rounding"] == 0.5
    # Over both components: two Dense rows and one Overflow row; two and two for `fold`.
    assert (cross["n_rows"], cross["n_missing"], cross["n_rounded"]) == (3, 0, 0)
    assert (fold["n_rows"], fold["n_missing"]) == (3, 0)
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
    assert _manifest(store)["encoding"]["n"] == {"kind": "uint32"}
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
    grid = _manifest(dense_component_path(copy))["encoding"]["n_grid"]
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


def _clear_dense_column(copy: Path, analysis: str) -> None:
    """Every Dense cell of ``analysis``'s grid column set to the missing code."""
    grid_of = _manifest(dense_component_path(copy))["encoding"]["n_grid"]["analysis_index"]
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


def test_a_splice_or_increment_of_a_hybrid_that_keeps_n_is_refused(store: Path) -> None:
    """Splice and Increment do not yet carry N: every one of them checks its release here
    first, and refuses one that keeps N rather than dropping it."""
    from opengwasdb.layouts.hybrid.increment import PinError, require_splice_formats
    from opengwasdb.store.open import open_store

    with pytest.raises(PinError, match=r"keeps per-variant N.*#586"):
        require_splice_formats(open_store(store), cpra_drop_plan=True)


#: The contract bundle's Hybrid, whose SE the joint fit codes `int8_residual`.
CONTRACT_HYBRID = (
    Path(__file__).parent / "store_reader_contract" / "0.4.0" / "releases" / "hybrid_observed"
)


def test_a_hybrid_keeping_n_keeps_its_residual_se_and_validates(tmp_path: Path) -> None:
    """The contract world's `b` keeps its N (all on the panel): its Hybrid declares the two
    halves beside `int8_residual` SE, ogquery opens it, and `ogdb validate` accepts it."""
    from ogquery.csr import RaggedCSRReader

    root, dense = _manifest(CONTRACT_HYBRID), _manifest(dense_component_path(CONTRACT_HYBRID))
    assert root["encoding"]["se"]["kind"] == "int8_residual"
    assert dense["encoding"]["se"] == root["encoding"]["se"]
    index = list(analyses_column(CONTRACT_HYBRID, "analysis_id")).index("b")
    assert dense["encoding"]["n_grid"] == {"kind": "uint32", "analysis_index": [index]}
    assert root["encoding"]["n"] == {"kind": "uint32"} and "n" not in dense["encoding"]
    n = RaggedCSRReader(CONTRACT_HYBRID).n_slice(0, 10**9)
    assert len(n) and np.isnan(n).all()  # `b` has no Overflow row, and only `b` keeps N
    assert _failed(_copy(CONTRACT_HYBRID, tmp_path)) == set()
