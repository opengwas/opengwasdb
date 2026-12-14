"""`build-ragged-ssf` keeps its sources' per-variant N (#586, ADR 0117).

A GWAS-SSF's `n` column is each row's N. The rules are the Dense and Hybrid builds' (the
model's `judge_sample_sizes`): an Analysis whose stored N vary is `variant_level` and keeps
them in the `n` plane; every other Analysis is `analysis_level`, and its cells hold the
missing code. One 0.4.0 study, every expected N a literal of the rows below:

- `vary`, on hg19 chr3 and lifted: its N vary; a row flipped to ALT keeps its N; a
  duplicate collapses to its first row's N; an SE-0 row is dropped with its N of 0.3;
  2000.5 rounds to 2000; `NA` is missing.
- `const`: 5000 on every row. It keeps none.
- `notn`: its `n` column is not a sample size, and its manifest row says so.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import zarr

from opengwasdb.admission.record import admission_record_for
from opengwasdb.store_reader.encoding.plan import N_MISSING
from tests.cpra_stores import analyses_column, axis_cpras
from tests.dbsnp_writer_fixtures import genome as genome
from tests.dbsnp_writer_fixtures import run_ragged_writer
from tests.liftover_fixtures import write_two_strand_chain
from tests.ssf_builds import declare_scale

pytestmark = pytest.mark.filterwarnings("ignore::ogquery.format.MixedCpraNormalForms")

_HEADER = (
    "chromosome\tbase_pair_location\tother_allele\teffect_allele\tbeta\tstandard_error"
    "\teffect_allele_frequency\thm_code\tn"
)
NOT_N = "the n column holds an allele count, not a sample size"

#: Each Analysis's build and rows: (chromosome, position, other, effect, beta, SE, EAF,
#: hm_code, n).
STUDY: dict[str, tuple[str, list[tuple[Any, ...]]]] = {
    "vary": ("hg19", [
        ("3", 100_009, "G", "A", 0.3, 0.1, 0.5, "10", "1000"),
        # Undeclared, its effect allele C the genome's: 3:100011:C:T, flipped; N kept.
        ("3", 100_011, "T", "C", 0.3, 0.1, 0.4, "12", "2000.5"),
        # SE 0: Admission drops the row, and its N, 0.3, which would stop the build.
        ("3", 100_013, "C", "T", 0.3, 0.0, 0.5, "10", "0.3"),
        # Twice, agreeing: the rows collapse, and the first one's N is kept.
        ("3", 100_002, "A", "C", 0.2, 0.1, 0.5, "10", "3000"),
        ("3", 100_002, "A", "C", 0.2, 0.1, 0.5, "10", "4000"),
        ("3", 100_003, "T", "C", 0.2, 0.1, 0.5, "10", "NA"),
    ]),
    "const": ("hg38", [
        ("1", 100_003, "T", "C", 0.5, 0.1, 0.2, "10", "5000"),
        ("1", 100_011, "C", "T", -0.2, 0.1, 0.7, "10", "5000"),
    ]),
    "notn": ("hg38", [("1", 100_003, "T", "C", 0.2, 0.1, 0.3, "10", "0.25")]),
}

#: `vary`'s stored N by CPRA, by hand: 2000.5 rounds to 2000 (half to even), the duplicate
#: keeps 3000, `NA` is missing, and the SE-0 row is not stored.
VARY_N = {
    "3:100009:G:A": 1000, "3:100011:C:T": 2000, "3:100002:A:C": 3000,
    "3:100003:T:C": N_MISSING,
}


def write_study(
    tmp: Path, study: dict[str, tuple[str, list[tuple[Any, ...]]]] = STUDY,
    *, sample_size: str | None = None,
) -> tuple[Path, Path]:
    """The study's manifest and sources; with ``sample_size``, every Analysis records it."""
    source_dir = tmp / "source"
    source_dir.mkdir()
    lines = [
        "analysis_index\tanalysis_id\tfiltered_file\tsource_genome_build"
        "\tsample_size_column_exclusion_reason" + ("" if sample_size is None else "\tsample_size")
    ]
    for index, (analysis, (build, rows)) in enumerate(study.items()):
        with gzip.open(source_dir / f"{analysis}.tsv.gz", "wt", encoding="utf-8") as fh:
            fh.write(_HEADER + "\n" + "".join("\t".join(map(str, r)) + "\n" for r in rows))
        reason = NOT_N if analysis == "notn" else ""
        lines.append(
            f"{index}\t{analysis}\t{analysis}.tsv.gz\t{build}\t{reason}"
            + ("" if sample_size is None else f"\t{sample_size}")
        )
    manifest = tmp / "manifest.tsv"
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    declare_scale(manifest)
    return manifest, source_dir


def build_study(tmp: Path, genome: Path | None, manifest: Path, sources: Path) -> Path:
    store = tmp / "ragged.opengwasdb"
    run_ragged_writer([
        "build-ragged-ssf", str(manifest), str(sources), str(store),
        "--admission-record", str(admission_record_for(store)),
        "--store-id", "n", "--release-id", "r1", "--association-coverage", "cis_and_signals",
        "--allow-unverified-eaf", "--chain-file", str(write_two_strand_chain(tmp / "c.chain")),
    ], genome, tmp / "dbsnp")
    return store


@pytest.fixture(scope="module")
def store(genome: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    tmp = tmp_path_factory.mktemp("n-ragged")
    return build_study(tmp, genome, *write_study(tmp))


def stored_n(store: Path) -> dict[str, dict[str, int]]:
    """Each Analysis's stored `n` codes, by the CPRA of each cell."""
    ragged = zarr.open_group(str(store / "data.zarr" / "ragged"), mode="r")
    offsets, index = np.asarray(ragged["offsets"]), np.asarray(ragged["variant_index"])
    codes, cpras = np.asarray(ragged["n"]), axis_cpras(store)
    return {
        name: {
            cpras[int(index[at])]: int(codes[at])
            for at in range(int(offsets[i]), int(offsets[i + 1]))
        }
        for i, name in enumerate(analyses_column(store, "analysis_id"))
    }


def test_each_row_keeps_its_source_n_by_cpra(store: Path) -> None:
    held = stored_n(store)
    assert held["vary"] == VARY_N
    # Unflagged: one N, or one the manifest says is none, and every cell missing.
    assert held["const"] == {"1:100003:T:C": N_MISSING, "1:100011:C:T": N_MISSING}
    assert set(held["notn"].values()) == {N_MISSING}


def test_only_a_varying_analysis_is_variant_level(store: Path) -> None:
    assert analyses_column(store, "sample_size_scope") == {
        "vary": "variant_level", "const": "analysis_level", "notn": "analysis_level",
    }
    manifest = json.loads((store / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["encoding"]["n"] == {"kind": "uint32"}
    block = manifest["provenance"]["sample_size"]
    (vary,) = block["analyses"]
    assert vary["analysis_id"] == "vary" and vary["column"] == "n"
    assert (vary["n_rows"], vary["n_missing"], vary["n_rounded"]) == (4, 1, 1)
    assert block["excluded"] == [{"analysis_id": "notn", "reason": NOT_N}]


def test_ogdb_validate_accepts_it(store: Path) -> None:
    from opengwasdb.validation import validate_store

    assert set(validate_store(store).failed()) == set()


def test_ogdb_validate_refuses_an_n_plane_under_1pc_of_sample_size(
    store: Path, tmp_path: Path
) -> None:
    """`vary`'s largest N, 3,000, under 1% of a sample_size of 1,000,000 (#587)."""
    import shutil

    from opengwasdb.validation import validate_store
    from tests.cpra_stores import set_analyses_cells

    copy = Path(shutil.copytree(store, tmp_path / "copy.opengwasdb"))
    set_analyses_cells(copy, "sample_size", "1000000", only="vary")
    assert set(validate_store(copy).failed()) == {"sample_size.largest_n"}


def test_a_release_whose_n_is_one_figure_declares_no_plane(
    genome: Path, tmp_path: Path
) -> None:
    store = build_study(tmp_path, genome, *write_study(tmp_path, {"const": STUDY["const"]}))
    manifest = json.loads((store / "manifest.json").read_text(encoding="utf-8"))
    assert "n" not in manifest["encoding"]
    assert "n" not in zarr.open_group(str(store / "data.zarr" / "ragged"), mode="r")


def test_an_n_below_one_stops_the_build_naming_the_row(genome: Path, tmp_path: Path) -> None:
    rows = [*STUDY["const"][1][:1], ("1", 100_011, "C", "T", -0.2, 0.1, 0.7, "10", "0.6")]
    with pytest.raises(AssertionError, match=r"const.*1:100011:C:T.*below 1"):
        build_study(tmp_path, genome, *write_study(tmp_path, {"const": ("hg38", rows)}))


def test_an_n_column_under_1pc_of_sample_size_stops_the_build_naming_it(
    genome: Path, tmp_path: Path
) -> None:
    """A column of study counts (10 to 52) against a `sample_size` of 10,000 is no sample
    size, though every N is a whole number above 1 (#587, 14 December)."""
    rows = [("1", 100_003, "T", "C", 0.5, 0.1, 0.2, "10", "10"),
            ("1", 100_011, "C", "T", -0.2, 0.1, 0.7, "10", "52")]
    manifest = write_study(tmp_path, {"counts": ("hg38", rows)}, sample_size="10000")
    with pytest.raises(
        AssertionError, match=r"counts.*largest N 52.*under 1% of its sample_size 10000"
    ):
        build_study(tmp_path, genome, *manifest)


def test_a_0_3_build_whose_n_varies_is_refused(tmp_path: Path) -> None:
    """A 0.3-series build (no Byte Genome) holds no N: `vary` stops it, named."""
    with pytest.raises(AssertionError, match=r"Analyses vary hold a per-variant N.*0\.4\.0"):
        build_study(tmp_path, None, *write_study(tmp_path, {"vary": STUDY["vary"]}))
