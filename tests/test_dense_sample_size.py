"""A Dense Store keeps its sources' per-variant N (ADR 0117).

One 0.4.0 study mixes five Analyses: `const`, whose N is the same on every row; `vary`,
whose N varies, is missing on one row, is fractional on two and is unusable on a row
Admission drops; `none`, with no N column; `notn`, whose `n` column is not a sample size
and whose manifest row says so; and `near`, whose N varies only below the rounding, so
that it is flagged on the source's N and stores one whole count twice. Only `vary` and
`near` hold a column of the `n` grid, and their stored N are the fixture's own numbers,
rounded half to even, read straight from the array.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import zarr

from opengwasdb.build.observed import build_dense_observed_from_manifest
from opengwasdb.layouts.dense.build_vcf import build_dense_from_vcf_manifest
from opengwasdb.store_reader.encoding.plan import N_MISSING
from tests.cpra_stores import analyses_column, axis_cpras, set_analyses_cells
from tests.dbsnp_writer_fixtures import genome as genome
from tests.dbsnp_writer_fixtures import study_dbsnp
from tests.liftover_fixtures import write_two_strand_chain
from tests.pass2_fixtures import write_vcf
from tests.sample_size_fixtures import VARY_VCF, manifest_of

_HEADER = "chromosome\tposition\teffect_allele\tother_allele\tbeta\tse\teaf"

#: Each Analysis's rows: (position, effect allele = ALT, other allele = REF on the test
#: genome, beta, SE, N as the file spells it, or None for a file with no N column).
STUDY: dict[str, list[tuple[int, str, str, float, float, str | None]]] = {
    "const": [
        (100_001, "A", "G", 0.2, 0.1, "5000"),
        (100_002, "C", "A", 0.2, 0.1, "5000"),
        (100_011, "T", "C", 0.2, 0.1, "5000"),
    ],
    "vary": [
        (100_001, "A", "G", 0.2, 0.1, "1000"),
        (100_002, "C", "A", 0.2, 0.1, "2000"),
        (100_003, "C", "T", 0.2, 0.1, "NA"),
        (100_004, "G", "C", 0.2, 0.1, "1500.4"),
        (100_009, "A", "G", 0.2, 0.1, "2500.5"),
        # SE 0: Admission drops the row, and its N with it.
        (100_010, "C", "T", 0.2, 0.0, "0.3"),
    ],
    "none": [
        (100_002, "C", "A", 0.2, 0.1, None),
        (100_012, "G", "A", 0.2, 0.1, None),
    ],
    "notn": [
        (100_001, "A", "G", 0.2, 0.1, "0.25"),
        (100_013, "T", "C", 0.2, 0.1, "0.75"),
    ],
    # The source's N varies; both round to 1000 (ADR 0117: the source's N decides).
    "near": [
        (100_001, "A", "G", 0.2, 0.1, "1000.1"),
        (100_002, "C", "A", 0.2, 0.1, "1000.4"),
    ],
}

#: `vary`'s stored N by CPRA, from `STUDY` by hand: 1500.4 rounds to 1500, and 2500.5 to
#: 2500 (half to even); the NA row is missing; every row `vary` has no cell at is missing.
VARY_N = {
    "1:100001:G:A": 1000,
    "1:100002:A:C": 2000,
    "1:100003:T:C": N_MISSING,
    "1:100004:C:G": 1500,
    "1:100009:G:A": 2500,
    "1:100011:C:T": N_MISSING,
    "1:100012:A:G": N_MISSING,
    "1:100013:C:T": N_MISSING,
}

#: `near`'s stored N by CPRA: both rows round to 1000.
NEAR_N = {cpra: N_MISSING for cpra in VARY_N} | {"1:100001:G:A": 1000, "1:100002:A:C": 1000}

NOT_N = "the n column holds an allele frequency, not a sample size"


def write_study(
    tmp: Path,
    study: dict[str, list[Any]] = STUDY,
    *,
    opt_out: dict[str, str] | None = None,
    scope: str = "analysis_level",
) -> Path:
    """A build manifest of ``study``'s association TSVs; ``opt_out`` gives an Analysis's
    `sample_size_column_exclusion_reason`, and every Analysis declares ``scope``, as a
    stores generator declares `analysis_level` for all."""
    opt_out = {"notn": NOT_N} if opt_out is None else opt_out
    lines = [
        "trait_id\tfile_path\ttrait_name\tn\tstored_effect_scale\toriginal_sd_method"
        "\tsource_assembly\tsample_size_column_exclusion_reason\tsample_size_scope"
    ]
    for analysis, rows in study.items():
        with_n = rows[0][5] is not None
        source = tmp / f"{analysis}.tsv"
        source.write_text(
            _HEADER + ("\tn\n" if with_n else "\n")
            + "".join(
                f"1\t{pos}\t{ea}\t{oa}\t{beta}\t{se}\t0.3" + (f"\t{n}\n" if with_n else "\n")
                for pos, ea, oa, beta, se, n in rows
            ),
            encoding="utf-8",
        )
        lines.append(
            f"{analysis}\t{source}\t{analysis}\t10000\tsd\tdeclared_standardised\thg38"
            f"\t{opt_out.get(analysis, '')}\t{scope}"
        )
    manifest = tmp / "manifest.tsv"
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return manifest


def build_study(tmp: Path, genome: Path, manifest: Path) -> Path:
    store = tmp / "dense.opengwasdb"
    build_dense_observed_from_manifest(
        manifest, store, store_id="n", release_id="r1", reference_assembly="GRCh38",
        byte_genome=genome, dbsnp=study_dbsnp(genome),
    )
    return store


@pytest.fixture(scope="module")
def store(genome: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    tmp = tmp_path_factory.mktemp("n-study")
    return build_study(tmp, genome, write_study(tmp))


def test_the_grid_holds_the_varying_analyses_alone_row_by_row(store: Path) -> None:
    cpras = axis_cpras(store)
    assert sorted(cpras) == sorted(VARY_N), "the fixture's variants are the Store's"
    order = list(analyses_column(store, "analysis_id"))
    assert order == ["const", "vary", "none", "notn", "near"]
    declared = manifest_of(store)["encoding"]["n_grid"]
    assert declared == {"kind": "uint32", "analysis_index": [1, 4]}
    grid = zarr.open_group(store / "data.zarr", mode="r")["n"]
    assert grid.dtype == np.uint32 and grid.shape == (len(cpras), 2)
    assert dict(zip(cpras, grid[:, 0].tolist(), strict=True)) == VARY_N
    assert dict(zip(cpras, grid[:, 1].tolist(), strict=True)) == NEAR_N


def test_only_the_analyses_whose_source_n_varies_are_flagged(store: Path) -> None:
    assert analyses_column(store, "sample_size_scope") == {
        "const": "analysis_level", "vary": "variant_level",
        "none": "analysis_level", "notn": "analysis_level", "near": "variant_level",
    }
    # Each keeps the sample_size its manifest row gave it.
    assert set(analyses_column(store, "sample_size").values()) == {"10000"}


def test_provenance_records_each_analysis_s_n_source_rounding_and_exclusion(
    store: Path,
) -> None:
    block = manifest_of(store)["provenance"]["sample_size"]
    vary, near = block["analyses"]
    assert vary["analysis_id"] == "vary"
    assert vary["source_file"].endswith("vary.tsv") and vary["column"] == "n"
    assert (vary["n_rows"], vary["n_missing"]) == (5, 1)
    assert (vary["n_rounded"], vary["max_rounding"]) == (2, 0.5)
    assert near["analysis_id"] == "near"
    assert (near["n_rows"], near["n_missing"], near["n_rounded"]) == (2, 0, 2)
    assert near["max_rounding"] == pytest.approx(0.4)
    # The rows overrode each one's manifest scope, and the block says what it was.
    assert vary["declared_sample_size_scope"] == near["declared_sample_size_scope"] == (
        "analysis_level"
    )
    assert block["excluded"] == [{"analysis_id": "notn", "reason": NOT_N}]


#: A column of study counts, as GCST011071-011086's `n` holds (10 to 52) against a
#: `sample_size` of 14,000 to 1.9 million: every N is a whole number above 1, and the
#: largest is under 1% of the Analysis's `sample_size`, 10,000 here (#587, 14 December).
_STUDY_COUNTS = [(100_001, "A", "G", 0.2, 0.1, "10"), (100_002, "C", "A", 0.2, 0.1, "52")]


@pytest.mark.parametrize(
    ("analysis", "rows", "names", "refusal"),
    [
        ("vary", [(100_001, "A", "G", 0.2, 0.1, "1000"), (100_002, "C", "A", 0.2, 0.1, "0.6")],
         ["vary", "1:100002:A:C"], "below 1"),
        ("notn", [(100_001, "A", "G", 0.2, 0.1, "0.25")], ["notn", "1:100001:G:A"], "below 1"),
        ("counts", _STUDY_COUNTS,
         ["counts", "largest N 52", "sample_size 10000", "sample_size_column_exclusion_reason"],
         "under 1% of its sample_size"),
    ],
    ids=["below-one", "not-opted-out", "under-1pc-of-sample-size"],
)
def test_an_n_below_one_stops_the_build_naming_the_analysis_and_the_row(
    genome: Path, tmp_path: Path, analysis: str, rows: list[Any], names: list[str],
    refusal: str,
) -> None:
    with pytest.raises(ValueError, match=refusal) as refused:
        build_study(tmp_path, genome, write_study(tmp_path, {analysis: rows}, opt_out={}))
    for name in names:
        assert name in str(refused.value)


def test_a_column_of_study_counts_opted_out_is_not_read(genome: Path, tmp_path: Path) -> None:
    """The 1% refusal's opt-out is the N-below-1 refusal's: a manifest that says the column
    is not a sample size builds, and the Analysis keeps no N (ADR 0117 decision 6)."""
    reason = "the n column holds the number of studies, not a sample size"
    store = build_study(
        tmp_path, genome,
        write_study(tmp_path, {"counts": _STUDY_COUNTS, "vary": STUDY["vary"]},
                    opt_out={"counts": reason}),
    )
    assert analyses_column(store, "sample_size_scope") == {
        "counts": "analysis_level", "vary": "variant_level",
    }
    assert manifest_of(store)["encoding"]["n_grid"]["analysis_index"] == [1]
    assert manifest_of(store)["provenance"]["sample_size"]["excluded"] == [
        {"analysis_id": "counts", "reason": reason}
    ]


def test_a_0_3_build_refuses_a_per_variant_n_rather_than_drop_it(tmp_path: Path) -> None:
    """Only a 0.4.0 release carries the grid (ADR 0117): an ALID build is refused."""
    manifest = write_study(tmp_path, {"vary": STUDY["vary"][:2]}, opt_out={})
    with pytest.raises(ValueError, match="only a 0.4.0 release stores"):
        build_dense_observed_from_manifest(
            manifest, tmp_path / "s", store_id="n", release_id="r1",
            reference_assembly="GRCh38",
        )


def test_a_declared_variant_level_scope_the_rows_do_not_back_stops_the_build(
    genome: Path, tmp_path: Path
) -> None:
    """The rows decide a Dense Analysis's scope: the manifest's `analysis_level` (every
    generator's default) gives way to them, and its `variant_level` with constant N is a
    claim the Store could not back."""
    manifest = write_study(
        tmp_path, {"const": STUDY["const"]}, opt_out={}, scope="variant_level"
    )
    with pytest.raises(ValueError, match="declare sample_size_scope=variant_level"):
        build_study(tmp_path, genome, manifest)


def _copy(store: Path, tmp_path: Path) -> Path:
    copy = tmp_path / store.name
    shutil.copytree(store, copy)
    return copy


def _failed(store: Path) -> set[str]:
    from opengwasdb.validation import validate_store

    result = validate_store(store)
    return set(result.failed())


def _set_n_grid(store: Path, n_grid: dict[str, Any] | None) -> None:
    manifest = manifest_of(store)
    if n_grid is None:
        del manifest["encoding"]["n_grid"]
    else:
        manifest["encoding"]["n_grid"] = n_grid
    (store / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def _rewrite_grid(
    store: Path, values: np.ndarray, dtype: Any = np.uint32, fill_value: int | None = None
) -> None:
    from opengwasdb.store import arrays as store_arrays
    from opengwasdb.store_reader.layout import ArrayRole

    root = store_arrays.open_group_for_write(store / "data.zarr", "a")
    store_arrays.create_array(
        root, "n", ArrayRole.DENSE_SAMPLE_SIZE_GRID, data=values.astype(dtype),
        fill_value=np.iinfo(dtype).max if fill_value is None else fill_value,
        compressor=store_arrays.compressor(), overwrite=True,
    )


def _grid(store: Path) -> np.ndarray:
    return np.asarray(zarr.open_group(store / "data.zarr", mode="r")["n"][...])


#: A study Dense completion weights by N (#587), on two LD clusters of the test genome's
#: SNVs. `lown` is flagged: its tags in cluster A carry N near its `sample_size` of 10,000,
#: its two in cluster B a tenth of it, and every tag's SE is `0.01 sqrt(10000 / n)`, as a
#: row of N n reports it. `flat` observes the same rows at one N throughout, so it is
#: unflagged. Each row is (position, ALT, REF, N).
_CLUSTER_A = [(100_001, "A", "G", 9000), (100_002, "C", "A", 9500),
              (100_003, "C", "T", 10000), (100_004, "G", "C", 9800), (100_009, "A", "G", 9900)]
_CLUSTER_B_TAGS = [(100_011, "T", "C", 1000), (100_012, "G", "A", 1500)]
#: Cluster B's rows neither Analysis observes: the targets.
_CLUSTER_B_TARGETS = [(100_013, "T", "C"), (100_016, "G", "A"), (100_021, "G", "A")]
_REFERENCE_N = 10_000
_PANEL_EAF = 0.4


def _weighted_study(tmp: Path, *, with_n: bool = True) -> Path:
    """`lown` and `flat`'s build manifest; without ``with_n`` neither source reports N."""
    rows = [*_CLUSTER_A, *_CLUSTER_B_TAGS]
    study = {
        "lown": [(pos, alt, ref, 0.02, 0.01 * np.sqrt(_REFERENCE_N / n),
                  str(n) if with_n else None) for pos, alt, ref, n in rows],
        "flat": [(pos, alt, ref, 0.02, 0.01, "10000" if with_n else None)
                 for pos, alt, ref, _ in rows],
    }
    return write_study(tmp, study, opt_out={})


def _two_cluster_panel(root: Path) -> Path:
    """One block of every row above, its LD two all-ones clusters (A, then B), its
    eigensystem written as the two clusters' indicator vectors at eigenvalue 5 each."""
    from tests.test_cpra_completion import _write_panel_block

    rows = [(pos, alt, ref) for pos, alt, ref, _ in [*_CLUSTER_A, *_CLUSTER_B_TAGS]]
    rows += _CLUSTER_B_TARGETS
    name = "100001-100021"
    _write_panel_block(root, name, [
        (f"1:{pos}:{ref}:{alt}", pos, alt, _PANEL_EAF, "") for pos, alt, ref in rows
    ])
    vectors = np.zeros((len(rows), 2))
    vectors[:5, 0] = vectors[5:, 1] = 1 / np.sqrt(5)
    np.savez_compressed(
        root / "EUR" / "1" / f"{name}.ldeig", values=np.array([5.0, 5.0]), vectors=vectors
    )
    return root


def _predicted_se(tag_n: list[float], tag_se: list[float], cluster_b_n: list[float]) -> float:
    """A cluster-B target's imputed SE by spec §12.2, worked here, not by the code: `s` the
    median of `se sqrt(h n)` over every tag, and the score of a cluster-B target, which
    only cluster B's tags predict, `d - d / (1 + sum a d / (1 - a d))` with
    `d = 1 - 2 / sqrt(panel n)` and `a = min(1, n / reference_n)`; the SE is
    `s / sqrt(h reference_n code / 254)`."""
    from tests.test_cpra_completion import PANEL_N

    h = 2 * _PANEL_EAF * (1 - _PANEL_EAF)
    s = float(np.median(np.asarray(tag_se) * np.sqrt(h * np.asarray(tag_n))))
    d = 1 - 2 / np.sqrt(PANEL_N)
    a = np.minimum(1.0, np.asarray(cluster_b_n) / _REFERENCE_N)
    r = d - d / (1 + float(np.sum(a * d / (1 - a * d))))
    code = int(np.clip(np.round(r * 254), 0, 254))
    return s / float(np.sqrt(h * _REFERENCE_N * code / 254))


def _complete_weighted(
    tmp: Path, genome: Path, monkeypatch: pytest.MonkeyPatch, *, with_n: bool,
    lown_sample_size: str | None = None,
) -> tuple[Path, Path]:
    """The study built (with or without its N) and completed against the two clusters,
    the fit replaced by a constant one: a fill's SE does not depend on its z. With
    ``lown_sample_size``, `lown`'s recorded `sample_size` is that before it completes."""
    from opengwasdb.completion import block
    from opengwasdb.completion.ld_panel import PanelSource
    from opengwasdb.layouts.dense.complete import complete_dense_store

    monkeypatch.setattr(
        block, "impute_z_block",
        lambda z, vectors, values, *, min_cor, sample_weight=None: (np.full(len(z), 0.5), 0.9),
    )
    monkeypatch.setattr(block, "min_observed_points", lambda: 1)
    tmp.mkdir(parents=True)
    source = build_study(tmp, genome, _weighted_study(tmp, with_n=with_n))
    if lown_sample_size is not None:
        set_analyses_cells(source, "sample_size", lown_sample_size, only="lown")
    out = tmp / "completed.opengwasdb"
    complete_dense_store(
        source, out, PanelSource(str(_two_cluster_panel(tmp / "panel")), "EUR"),
        byte_genome=genome, dbsnp=study_dbsnp(genome),
    )
    return source, out


def _rows(store: Path, analysis: str) -> dict[str, dict[str, Any]]:
    """``analysis``'s rows by CPRA, read through ogquery."""
    from ogquery.release import open_release

    release = open_release(store)
    with release.query() as q:
        found = q.analysis(analysis)
        axis = release.variant_axis(aliases=False)
        cpras = axis.identity_by_indices(
            np.asarray(found["variant_index"], dtype=np.int64), expect_space=axis.index_space
        )["cpra"]
        columns = [c for c in ("z", "se", "r2_pred", "n") if c in found]
        return {
            str(cpra): {c: found[c][k] for c in columns} for k, cpra in enumerate(cpras)
        }


def test_complete_dense_weights_a_flagged_analysis_s_fit_and_score_by_its_tags_n(
    genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#587's first criterion. `lown`'s cluster-B targets are predicted only by its two tags
    at a tenth of its `sample_size`: weighted by `a = n / reference_n`, their score falls
    from code 230 to 50, so the imputed SE is larger with N than without, by the ratio spec
    §12.2 predicts (`_predicted_se`, worked from the source's decoded SEs). The source's N
    is carried into the completed release's grid at the observed cells, and an imputed cell
    holds none."""
    with_n, completed = _complete_weighted(tmp_path / "n", genome, monkeypatch, with_n=True)
    _, without = _complete_weighted(tmp_path / "none", genome, monkeypatch, with_n=False)
    tags = _rows(with_n, "lown")
    tag_n = [float(row["n"]) for row in tags.values()]
    tag_se = [float(row["se"]) for row in tags.values()]
    assert sorted(tag_n) == sorted(float(n) for *_, n in [*_CLUSTER_A, *_CLUSTER_B_TAGS])
    cluster_b = [float(n) for *_, n in _CLUSTER_B_TAGS]
    weighted = _predicted_se(tag_n, tag_se, cluster_b)
    unweighted = _predicted_se([_REFERENCE_N] * len(tag_n), tag_se, [_REFERENCE_N] * 2)
    assert weighted / unweighted == pytest.approx(
        np.sqrt(9500 / _REFERENCE_N) * np.sqrt(230 / 50), rel=1e-3
    ), "the worked example: s falls by sqrt(9500 / 10000), the score from code 230 to 50 "\
        "(within the decoded SEs' step)"
    targets = {f"1:{pos}:{ref}:{alt}" for pos, alt, ref in _CLUSTER_B_TARGETS}
    for name, store, want in (("with N", completed, weighted), ("without", without, unweighted)):
        rows = _rows(store, "lown")
        imputed = {c: r for c, r in rows.items() if np.isfinite(r["r2_pred"])}
        assert targets <= imputed.keys(), name
        for cpra in targets:
            assert float(imputed[cpra]["se"]) == pytest.approx(want, rel=5e-3), (name, cpra)
    # The grid itself: the source's code at each tag, the missing code at each fill.
    lown = list(analyses_column(completed, "analysis_id")).index("lown")
    assert manifest_of(completed)["encoding"]["n_grid"]["analysis_index"] == [lown]
    stored = dict(zip(axis_cpras(completed), _grid(completed)[:, 0].tolist(), strict=True))
    assert stored == {
        cpra: int(tags[cpra]["n"]) if cpra in tags else N_MISSING for cpra in stored
    }
    assert targets <= stored.keys()
    # #587's fourth criterion: each (Analysis, block) row says how many tags its fit was
    # given and how its fills were scored.
    assert _audit(completed) == {"lown": (7, "exact"), "flat": (7, "exact")}
    from opengwasdb.validation import validate_store

    assert validate_store(completed).errors == []


def _audit(store: Path) -> dict[str, tuple[int, str | None]]:
    """Each Analysis's `completion_quality` row of the one block, as (n_observed,
    r2_pred_scoring)."""
    import sqlite3
    from contextlib import closing

    ids = list(analyses_column(store, "analysis_id"))
    with closing(sqlite3.connect(store / "index.sqlite")) as db:
        return {
            ids[int(a)]: (int(n), scoring) for a, n, scoring in db.execute(
                "SELECT analysis_index, n_observed, r2_pred_scoring FROM completion_quality"
            )
        }


def test_complete_dense_completes_an_unflagged_analysis_as_without_n(
    genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#587's second criterion: `flat`, whose N does not vary, completes to the same codes
    in every plane whether its sources report N or not."""
    _, with_n = _complete_weighted(tmp_path / "n", genome, monkeypatch, with_n=True)
    _, without = _complete_weighted(tmp_path / "none", genome, monkeypatch, with_n=False)
    flat = list(analyses_column(with_n, "analysis_id")).index("flat")
    assert list(analyses_column(without, "analysis_id")).index("flat") == flat
    a = zarr.open_group(with_n / "data.zarr", mode="r")
    b = zarr.open_group(without / "data.zarr", mode="r")
    assert np.isfinite(np.asarray(b["z"][:, flat], dtype=np.float32)).any()
    for plane in ("z", "se", "r2_pred", "eaf"):
        assert np.array_equal(a[plane][:, flat], b[plane][:, flat]), plane


@pytest.mark.parametrize(
    "sample_size", ["40000", "5000"], ids=["above-the-largest-n", "below-the-largest-n"]
)
def test_complete_dense_scales_a_flagged_analysis_by_its_largest_stored_n(
    genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sample_size: str
) -> None:
    """#587, owner ruling of 14 December: an Analysis that keeps per-variant N is completed
    at its largest stored N, whatever its `sample_size` says. `lown`'s largest is 10,000:
    recorded at 40,000 (every N far below it, as OGS-00033's GCST90239668 is) or at 5,000
    (its top tag above it, so `a` would be capped at 1 below that tag), it completes to the
    same codes in every plane as at 10,000. `flat`, which keeps no N, is unchanged."""
    _, at_largest = _complete_weighted(tmp_path / "at", genome, monkeypatch, with_n=True)
    _, moved = _complete_weighted(
        tmp_path / "moved", genome, monkeypatch, with_n=True, lown_sample_size=sample_size
    )
    assert analyses_column(at_largest, "sample_size")["lown"] == str(_REFERENCE_N)
    assert analyses_column(moved, "sample_size")["lown"] == sample_size
    # The release records the reference N each completed Analysis was scaled to, from which
    # a reader states `effective_n`: `lown`'s largest N, and `flat`'s sample_size.
    for completed in (at_largest, moved):
        assert analyses_column(completed, "completion_reference_n") == {
            "lown": "10000", "flat": "10000",
        }
    assert max(n for *_, n in [*_CLUSTER_A, *_CLUSTER_B_TAGS]) == _REFERENCE_N
    ids = list(analyses_column(at_largest, "analysis_id"))
    assert list(analyses_column(moved, "analysis_id")) == ids
    a = zarr.open_group(at_largest / "data.zarr", mode="r")
    b = zarr.open_group(moved / "data.zarr", mode="r")
    for name in ("lown", "flat"):
        column = ids.index(name)
        assert (np.asarray(a["r2_pred"][:, column]) != 255).sum() >= 3, "fixture: fills"
        for plane in ("z", "se", "r2_pred", "eaf"):
            assert np.array_equal(a[plane][:, column], b[plane][:, column]), (name, plane)


def test_validate_accepts_the_study(store: Path, tmp_path: Path) -> None:
    from opengwasdb.validation import validate_store

    assert validate_store(store).errors == []
    _assert_the_grid_rules_judge(store, tmp_path)


def _assert_the_grid_rules_judge(store: Path, tmp_path: Path) -> None:
    """Each `dense_sample_size` rule applies to ``store``: a run records no finding for a
    rule that does not apply, so a clean result alone would not show it. A copy whose
    grid has the wrong dtype and gives `vary` a column it does not declare fails the
    declaration and scope rules; one holding an invalid code fails the code fold."""
    assert "n" in zarr.open_group(store / "data.zarr", mode="r"), "fixture: a grid"
    assert manifest_of(store)["encoding"].get("n_grid"), "fixture: a declared grid"
    declared = _copy(store, tmp_path / "declared")
    _wrong_dtype_and_a_column_for_an_unflagged_analysis(declared)
    assert _failed(declared) == {"dense_sample_size.declaration", "dense_sample_size.scope"}
    codes = _copy(store, tmp_path / "codes")
    _invalid_code(codes)
    assert _failed(codes) == {"dense_sample_size.codes"}
    # `vary`'s largest N, 2,500, under 1% of a sample_size of 1,000,000: a column of study
    # counts written before the build refused one (#587, 14 December).
    share = _copy(store, tmp_path / "share")
    set_analyses_cells(share, "sample_size", "1000000", only="vary")
    assert _failed(share) == {"sample_size.largest_n"}


def _column_for_an_unflagged_analysis(store: Path) -> None:
    set_analyses_cells(store, "sample_size_scope", "analysis_level", only="vary")


def _flagged_with_no_column(store: Path) -> None:
    set_analyses_cells(store, "sample_size_scope", "variant_level", only="none")


def _all_missing_column(store: Path) -> None:
    _rewrite_grid(store, np.full_like(_grid(store), N_MISSING))


def _invalid_code(store: Path) -> None:
    grid = _grid(store)
    grid[0, 0] = 0
    _rewrite_grid(store, grid)


def _n_where_no_association(store: Path) -> None:
    """`vary` has no association at 1:100011:C:T, so its cell there must be missing."""
    grid = _grid(store)
    row = axis_cpras(store).index("1:100011:C:T")
    assert grid[row, 0] == N_MISSING, "fixture: vary has no N at a variant it lacks"
    grid[row, 0] = 1200
    _rewrite_grid(store, grid)


def _undeclared_grid(store: Path) -> None:
    _set_n_grid(store, None)


def _missing_grid(store: Path) -> None:
    shutil.rmtree(store / "data.zarr" / "n")


def _wrong_dtype(store: Path) -> None:
    _rewrite_grid(store, _grid(store), dtype=np.uint16)


def _declared_wider(store: Path) -> None:
    _set_n_grid(store, {"kind": "uint32", "analysis_index": [0, 1, 4]})


def _index_beyond_the_analyses(store: Path) -> None:
    _set_n_grid(store, {"kind": "uint32", "analysis_index": [1, 9]})


def _fill_value_not_missing(store: Path) -> None:
    """An unwritten chunk would read as N 0 rather than missing."""
    _rewrite_grid(store, _grid(store), fill_value=0)


def _wrong_dtype_and_a_column_for_an_unflagged_analysis(store: Path) -> None:
    """The scope rule reads only the declared column map, so it judges it even where the
    array's dtype is refused."""
    _wrong_dtype(store)
    _column_for_an_unflagged_analysis(store)


def _on_a_0_3_release(store: Path) -> None:
    """The copy replaced by a 0.3 Dense release (`VCF_STUDY`'s Analyses whose N does not
    vary, which a 0.3 build keeps), given a well-formed one-column grid and its
    declaration: a grid only 0.4.0 carries."""
    shutil.rmtree(store)
    work = store.parent / "release-0.3"
    work.mkdir()
    lines = [
        "trait_id\tfile_path\ttrait_name\tn\tstored_effect_scale\toriginal_sd_method"
        "\tsource_assembly"
    ]
    for analysis in ("const", "none"):
        assembly, rows, sizes = VCF_STUDY[analysis]
        source = write_vcf(work / f"{analysis}.vcf", rows, sample_sizes=sizes)
        lines.append(
            f"{analysis}\t{source}\t{analysis}\t10000\tsd\tdeclared_standardised\t{assembly}"
        )
    manifest = work / "manifest.tsv"
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    build_dense_from_vcf_manifest(manifest, store, store_id="n", release_id="r1")
    assert manifest_of(store)["format_version"].startswith("0.3"), "fixture: a 0.3 release"
    assert _failed(store) == set(), "fixture: the 0.3 release is clean before the grid"
    n_variants = int(zarr.open_group(store / "data.zarr", mode="r")["z"].shape[0])
    _rewrite_grid(store, np.full((n_variants, 1), N_MISSING))
    _set_n_grid(store, {"kind": "uint32", "analysis_index": [0]})


#: The committed 0.4.0 contract releases: a Ragged one, and a Hybrid whose outer release
#: is its Ragged Overflow.
_CONTRACT_RELEASES = Path(__file__).parent / "store_reader_contract" / "0.4.0" / "releases"


def _declared_by(release: str, manifest: str) -> Callable[[Path], None]:
    """Replace the copy with ``release``, whose ``manifest`` then declares an n grid that
    only a Dense grid may carry."""

    def break_it(store: Path) -> None:
        shutil.rmtree(store)
        shutil.copytree(_CONTRACT_RELEASES / release, store)
        path = store / manifest
        declared = json.loads(path.read_text(encoding="utf-8"))
        declared["encoding"]["n_grid"] = {"kind": "uint32", "analysis_index": [0]}
        path.write_text(json.dumps(declared, indent=2), encoding="utf-8")

    break_it.__name__ = f"_n_grid_on_{release}"
    return break_it


def _malformed_declaration(store: Path) -> None:
    _set_n_grid(store, {"kind": "uint32", "analysis_index": [4, 1]})


@pytest.mark.parametrize(
    ("break_it", "failed"),
    [
        (_column_for_an_unflagged_analysis, {"dense_sample_size.scope"}),
        (_flagged_with_no_column, {"dense_sample_size.scope"}),
        (_all_missing_column, {"dense_sample_size.codes"}),
        (_invalid_code, {"dense_sample_size.codes"}),
        (_n_where_no_association, {"dense_sample_size.codes"}),
        # An n array nothing declares is the plan's fault; and `vary`, variant_level, has
        # no column either.
        (_undeclared_grid, {"encoding.n", "dense_sample_size.scope"}),
        # The code fold reads the declared grid, so it waits on the declaration.
        (_missing_grid, {"dense_sample_size.declaration"}),
        (_wrong_dtype, {"dense_sample_size.declaration"}),
        # A column for `const`, analysis_level, and one for no Analysis: the scope rule
        # judges the column map too.
        (_declared_wider, {"dense_sample_size.declaration", "dense_sample_size.scope"}),
        (
            _index_beyond_the_analyses,
            {"dense_sample_size.declaration", "dense_sample_size.scope"},
        ),
        (_fill_value_not_missing, {"dense_sample_size.declaration"}),
        (
            _wrong_dtype_and_a_column_for_an_unflagged_analysis,
            {"dense_sample_size.declaration", "dense_sample_size.scope"},
        ),
        (_on_a_0_3_release, {"dense_sample_size.declaration"}),
        # Only a Dense grid carries the n grid: not a Ragged release, nor a Hybrid's
        # Ragged Overflow.
        (_declared_by("ragged_observed", "manifest.json"), {"encoding.n"}),
        (_declared_by("hybrid_observed", "manifest.json"), {"encoding.n", "hybrid.plan"}),
        # A malformed declaration is no plan at all: the manifest does not load.
        (_malformed_declaration, {"manifest.loads"}),
    ],
    ids=lambda case: case.__name__.strip("_") if callable(case) else None,
)
def test_validate_refuses_each_broken_grid_by_name(
    store: Path, tmp_path: Path, break_it: Any, failed: set[str]
) -> None:
    copy = _copy(store, tmp_path)
    break_it(copy)
    assert _failed(copy) == failed


# build-dense-vcf hands its N to the same module (`dense_sample_sizes`). Its study: `vary`,
# on hg19 chr3, lifted by the identity chain; `const`, whose `SS` is one N; `none`, whose
# header declares no `SS`; and `notn`, whose `SS` its manifest says is not a sample size.

#: Each Analysis's GWAS-VCF rows ``(chrom, position, REF, ALT, ES, SE, AF)``, its
#: assembly, and each row's `SS` as spelt (None: the header declares no `SS`).
VCF_STUDY: dict[str, tuple[str, list[Any], list[str] | None]] = {
    "vary": VARY_VCF,
    "const": ("hg38", [
        ("1", 100_001, "G", "A", 0.2, 0.1, 0.3),
        ("1", 100_002, "A", "C", 0.2, 0.1, 0.3),
    ], ["5000", "5000"]),
    "none": ("hg38", [("1", 100_001, "G", "A", 0.2, 0.1, 0.3)], None),
    "notn": ("hg38", [("1", 100_002, "A", "C", 0.2, 0.1, 0.3)], ["0.25"]),
}

#: `vary`'s stored N by CPRA, by hand: 2000.5 rounds to 2000 (half to even), the lifted
#: swap keeps its row's N, the duplicate keeps its first row's, `.` is missing; every
#: other row of the axis is missing.
VCF_VARY_N = {
    "3:100009:G:A": 1000, "3:100011:C:T": 2000, "3:100003:T:C": N_MISSING,
    "3:100002:A:C": 3000,
}


def build_vcf_study(tmp: Path, genome: Path | None) -> Path:
    """`VCF_STUDY` as a Dense VCF build: 0.4.0 with ``genome``, else 0.3."""
    lines = [
        "trait_id\tfile_path\ttrait_name\tn\tstored_effect_scale\toriginal_sd_method"
        "\tsource_assembly\tsample_size_column_exclusion_reason"
    ]
    for analysis, (assembly, rows, sizes) in VCF_STUDY.items():
        source = write_vcf(tmp / f"{analysis}.vcf", rows, sample_sizes=sizes)
        reason = NOT_N if analysis == "notn" else ""
        lines.append(
            f"{analysis}\t{source}\t{analysis}\t10000\tsd\tdeclared_standardised"
            f"\t{assembly}\t{reason}"
        )
    manifest = tmp / "manifest.tsv"
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    store = tmp / "dense-vcf.opengwasdb"
    build_dense_from_vcf_manifest(
        manifest, store, store_id="n", release_id="r1",
        chain_file=write_two_strand_chain(tmp / "two_strand.chain"), byte_genome=genome,
        dbsnp=None if genome is None else study_dbsnp(genome),
    )
    return store


@pytest.fixture(scope="module")
def vcf_store(genome: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    return build_vcf_study(tmp_path_factory.mktemp("n-vcf-study"), genome)


def test_build_dense_vcf_keeps_the_varying_analysis_s_ss_alone_row_by_row(
    vcf_store: Path,
) -> None:
    cpras = axis_cpras(vcf_store)
    assert set(VCF_VARY_N) <= set(cpras), "the fixture's rows are the Store's"
    assert "3:100011:C:T" in cpras and "3:100011:T:C" not in cpras, "the lift swapped it"
    order = list(analyses_column(vcf_store, "analysis_id"))
    assert order == list(VCF_STUDY)
    assert manifest_of(vcf_store)["encoding"]["n_grid"] == {
        "kind": "uint32", "analysis_index": [0],
    }
    grid = zarr.open_group(vcf_store / "data.zarr", mode="r")["n"]
    assert grid.dtype == np.uint32 and grid.shape == (len(cpras), 1)
    want = {cpra: VCF_VARY_N.get(cpra, N_MISSING) for cpra in cpras}
    assert dict(zip(cpras, grid[:, 0].tolist(), strict=True)) == want
    assert analyses_column(vcf_store, "sample_size_scope") == {
        "vary": "variant_level", "const": "analysis_level",
        "none": "analysis_level", "notn": "analysis_level",
    }
    block = manifest_of(vcf_store)["provenance"]["sample_size"]
    (vary,) = block["analyses"]
    assert vary["analysis_id"] == "vary" and vary["column"] == "SS"
    assert vary["source_file"].endswith("vary.vcf")
    assert (vary["n_rows"], vary["n_missing"]) == (4, 1)
    assert (vary["n_rounded"], vary["max_rounding"]) == (1, 0.5)
    assert block["excluded"] == [{"analysis_id": "notn", "reason": NOT_N}]


def test_build_dense_vcf_validates_clean(vcf_store: Path, tmp_path: Path) -> None:
    assert _failed(vcf_store) == set()
    _assert_the_grid_rules_judge(vcf_store, tmp_path)


def test_a_0_3_build_dense_vcf_refuses_a_per_variant_n(
    genome: Path, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="only a 0.4.0 release"):
        build_vcf_study(tmp_path, None)


@pytest.mark.parametrize(
    ("capability", "column"),
    [("opengwasdb.gwas-ssf", "n"), ("opengwasdb.column-map", "N")],
    ids=["gwas-ssf", "column-map"],
)
def test_build_dense_vcf_names_a_tabular_source_s_n_column(
    genome: Path, tmp_path: Path, capability: str, column: str
) -> None:
    """`build-dense-vcf` reads a GWAS-SSF or Column Map source too, and its provenance
    names the column the reader read N from, as the source spells it (ADR 0117)."""
    source = tmp_path / "vary.tsv"
    source.write_text(
        "chromosome\tbase_pair_location\teffect_allele\tother_allele\tbeta\t"
        f"standard_error\teffect_allele_frequency\t{column}\n"
        "1\t100001\tA\tG\t0.2\t0.1\t0.3\t1000\n"
        "1\t100002\tC\tA\t0.2\t0.1\t0.3\t2000\n",
        encoding="utf-8",
    )
    manifest = tmp_path / "manifest.tsv"
    manifest.write_text(
        "trait_id\tfile_path\ttrait_name\tn\tstored_effect_scale\toriginal_sd_method"
        "\tsource_assembly\tsource_reader_capability\n"
        f"vary\t{source}\tvary\t10000\tsd\tdeclared_standardised\thg38\t{capability}\n",
        encoding="utf-8",
    )
    store = tmp_path / "tabular.opengwasdb"
    build_dense_from_vcf_manifest(
        manifest, store, store_id="n", release_id="r1", byte_genome=genome,
        dbsnp=study_dbsnp(genome),
        column_map="gwas-ssf" if capability == "opengwasdb.column-map" else None,
    )
    assert analyses_column(store, "sample_size_scope") == {"vary": "variant_level"}
    (vary,) = manifest_of(store)["provenance"]["sample_size"]["analyses"]
    assert (vary["analysis_id"], vary["column"]) == ("vary", column)
