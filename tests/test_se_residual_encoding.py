from __future__ import annotations

import gzip
import io
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pytest
import zarr
from dense_sources import build_dense_from_records
from numcodecs import Blosc
from residual_fixtures import residual_eligible_records

from opengwasdb.encoding import se as se_module
from opengwasdb.encoding.codec import SeExceptionBuilder, StoreCodec
from opengwasdb.encoding.se import OverflowCells, optimise_dense_se_joint
from opengwasdb.layouts.dense.build import NormalisedAssociation
from opengwasdb.store.arrays import compressor, create_array
from opengwasdb.store_reader.encoding.codec import SeExceptionTable
from opengwasdb.store_reader.encoding.plan import (
    SE_EXCEPTION,
    EafEncoding,
    EncodingMeasurements,
    SeEncoding,
    SeMeasurements,
    StoreEncoding,
    ZEncoding,
)
from opengwasdb.store_reader.layout import ArrayRole
from opengwasdb.validation import validate_store
from opengwasdb.variants import CanonicalVariant


def _plan(residual_range: float = 0.5) -> StoreEncoding:
    return StoreEncoding(
        z=ZEncoding("float16"),
        se=SeEncoding("int8_residual", residual_range),
        eaf=EafEncoding("float32"),
    )


def test_se_residual_requires_eaf_and_valid_coefficients() -> None:
    codec = StoreCodec(_plan(), se_exceptions=SeExceptionTable.empty())
    raw = np.array([0], dtype=np.int8)
    with pytest.raises(ValueError, match="EAF"):
        codec.decode_se(
            raw, eaf=np.array([np.nan]), analysis_index=np.array([0]), coefficients=np.ones((1, 2))
        )
    with pytest.raises(ValueError, match="shape"):
        codec.decode_se(
            raw, eaf=np.array([0.2]), analysis_index=np.array([0]), coefficients=np.ones((1, 3))
        )
    with pytest.raises(ValueError, match="finite"):
        codec.decode_se(
            raw,
            eaf=np.array([0.2]),
            analysis_index=np.array([0]),
            coefficients=np.array([[np.nan, 1.0]]),
        )


def test_decision_chooses_smallest_candidate_only_when_all_gates_pass() -> None:
    measured = SeMeasurements(
        eligible=True,
        exception_fraction={0.5: 0.03, 1.0: 0.01, 2.0: 0.0},
        worst_relative_error={0.5: 0.002, 1.0: 0.004, 2.0: 0.008},
        compressed_bytes={0.5: 50, 1.0: 60, 2.0: 70},
        float16_compressed_bytes=100,
    )
    assert StoreEncoding.decide(EncodingMeasurements(1, se=measured)).se == SeEncoding(
        "int8_residual", 1.0
    )
    assert (
        StoreEncoding.decide(EncodingMeasurements(1, se=SeMeasurements(eligible=False))).se.kind
        == "float16"
    )


def _build_residual_dense_store(tmp_path):
    records, expected = residual_eligible_records()
    store = tmp_path / "dense.opengwasdb"
    build_dense_from_records(
        records,
        store,
        store_id="s",
        release_id="r",
        reference_assembly="GRCh38",
        chunk_shape=(100, 2),
    )
    return store, expected


def test_validation_rejects_malformed_residual_se_side_arrays(tmp_path) -> None:
    store, _ = _build_residual_dense_store(tmp_path)

    def malformed(name):
        path = tmp_path / f"{name}.opengwasdb"
        shutil.copytree(store, path)
        return path, zarr.open_group(str(path / "data.zarr"), mode="a", zarr_format=3)

    path, group = malformed("missing-table")
    del group["se_exception_value"]
    assert validate_store(path).failed() == {"encoding.se"}

    path, group = malformed("bad-coefficients")
    group["se_coefficients"][0, 0] = np.nan
    assert validate_store(path).failed() == {"encoding.se"}

    path, group = malformed("stray-exception")
    del group["se_exception_index"]
    del group["se_exception_value"]
    create_array(
        group, "se_exception_index", ArrayRole.EXCEPTION_TABLE,
        data=np.array([0], dtype=np.int64), compressor=compressor(),
    )
    create_array(
        group, "se_exception_value", ArrayRole.EXCEPTION_TABLE,
        data=np.array([0.1], dtype=np.float32), compressor=compressor(),
    )
    assert any("not marked" in error for error in validate_store(path).errors)

    path, group = malformed("duplicate-exception")
    del group["se_exception_index"]
    del group["se_exception_value"]
    create_array(
        group, "se_exception_index", ArrayRole.EXCEPTION_TABLE,
        data=np.array([1, 1], dtype=np.int64), compressor=compressor(),
    )
    create_array(
        group, "se_exception_value", ArrayRole.EXCEPTION_TABLE,
        data=np.array([0.1, 0.1], dtype=np.float32), compressor=compressor(),
    )
    result = validate_store(path)
    assert result.failed() == {"encoding.se"}
    assert any("duplicates" in error for error in result.errors)

    path, group = malformed("dtype-disagreement")
    raw = np.asarray(group["se"][:], dtype=np.float16)
    chunks = group["se"].chunks
    del group["se"]
    create_array(
        group, "se", ArrayRole.DENSE_STATISTIC_PLANE,
        data=np.asarray(raw, dtype="float16"), compressor=compressor(), inner_chunk=chunks,
    )
    result = validate_store(path)
    assert result.failed() == {"encoding.dtypes"}
    assert any("dtype float16" in error for error in result.errors)


def _single_analysis_dense_group(tmp_path):
    """A 600-row, one-Analysis Dense plane that fits the MAF model cleanly.

    The shared scaffold of the joint-selection fixtures: a `float16` plane the
    coding can beat, plus the EAF and `z` planes it needs around it.
    """
    group = zarr.open_group(str(tmp_path / "dense.zarr"), mode="w", zarr_format=2)
    eaf = np.linspace(0.05, 0.95, 600, dtype=np.float32)[:, None]
    dense_se = np.exp(-3.0 - 0.5 * np.log(2 * eaf * (1 - eaf))).astype(np.float32)
    group.create_array("eaf", data=np.asarray(eaf, dtype="float32"), chunks=(100, 1))
    group.create_array("se", data=np.asarray(dense_se, dtype="float16"), chunks=(100, 1))
    group.create_array("z", data=np.asarray(np.ones_like(eaf), dtype="float16"), chunks=(100, 1))
    preliminary = StoreEncoding(
        z=ZEncoding("float16"),
        se=SeEncoding("float16"),
        eaf=EafEncoding("float32"),
    )
    return group, dense_se, preliminary


def _write_ld_block(
    block_dir: Path,
    name: str,
    variants: list[tuple[str, float, int]],
    *,
    with_eaf: bool = True,
) -> None:
    """One flat-layout LD block: a Variant table and a gzipped correlation matrix.

    `with_eaf=False` drops the frequency column, which is a panel this pipeline
    is required to complete against (issue #113) but cannot supply frequencies
    from. The table's `SNP` column name is the LD panel format's own header, not
    this project's domain vocabulary (see `opengwasdb.completion.ld_panel`).
    """
    block_dir.mkdir(parents=True, exist_ok=True)
    header = "CHR\tSNP\tOA\tEA\tEAF\tBP" if with_eaf else "CHR\tSNP\tOA\tEA\tBP"
    lines = [header]
    for alid, eaf, bp in variants:
        chrom, _, effect, other = alid.split(":")
        frequency = f"{eaf}\t" if with_eaf else ""
        lines.append(f"{chrom}\t{alid}\t{other}\t{effect}\t{frequency}{bp}")
    (block_dir / f"{name}.tsv").write_text("\n".join(lines) + "\n")

    rng = np.random.default_rng(0)
    a = rng.standard_normal((len(variants), len(variants)))
    ld = a @ a.T + np.eye(len(variants)) * len(variants) * 0.1
    buffer = io.BytesIO()
    with gzip.GzipFile(fileobj=buffer, mode="wb", mtime=0) as gz:
        for row in ld:
            gz.write(("\t".join(f"{v:.6f}" for v in row) + "\n").encode())
    (block_dir / f"{name}.unphased.vcor1.gz").write_bytes(buffer.getvalue())


def _residual_source_and_panel(
    tmp_path: Path, *, panel_has_eaf: bool = True
) -> tuple[Path, Path, dict[str, np.ndarray]]:
    """A residual-SE Dense source, and an LD panel adding four imputation targets."""
    n = 200
    frequencies = np.linspace(0.05, 0.95, n, dtype=np.float32)
    records: list[NormalisedAssociation] = []
    expected: dict[str, np.ndarray] = {}
    for col, analysis_id in enumerate(("a", "b")):
        values = np.exp(
            (-3.0 + col * 0.2)
            - 0.5 * np.log(2 * frequencies * (1 - frequencies))
            + 0.12 * np.sin(np.arange(n) * (0.07 + col * 0.01))
        ).astype(np.float32)
        expected[analysis_id] = values
        records.extend(
            NormalisedAssociation(
                analysis_id=analysis_id,
                variant=CanonicalVariant("1", (row + 1) * 1000, "A", "G"),
                z=8.0 if row % 50 == 0 else 1.0,
                se=float(values[row]),
                eaf=float(frequencies[row]),
            )
            # `b` leaves the last four variants unobserved, so completion has
            # somewhere to impute into a store that already has every row.
            for row in range(n if analysis_id == "a" else n - 4)
        )
    source = tmp_path / "obs.opengwasdb"
    build_dense_from_records(
        records,
        source,
        store_id="s",
        release_id="obs",
        reference_assembly="GRCh38",
        chunk_shape=(100, 2),
    )

    panel = tmp_path / "ld_panel"
    _write_ld_block(
        panel / "EUR" / "1",
        "1000-200000",
        [
            (f"1:{(row + 1) * 1000}:A:G", float(frequencies[row]), (row + 1) * 1000)
            for row in range(n)
        ],
        with_eaf=panel_has_eaf,
    )
    return source, panel, expected


def test_encoding_a_finite_se_without_eaf_is_refused_at_the_source() -> None:
    """A residual plane must not hold a finite `se` at a cell with no EAF (#159).

    The codec used to turn such a cell into an exact exception, which stored the
    value but left the plane outside the contract #118 and #138-#140 describe --
    a residual plane over a complete-EAF store. Encoding is where that has to
    fail: a decode-time refusal rejects data the encoder itself just wrote, and
    a store that only this package can read is the failure this project exists
    to avoid.
    """
    eaf = np.array([0.2, np.nan], dtype=np.float32)
    se = np.array([0.05, 0.04], dtype=np.float32)
    coefficients = np.array([[np.log(0.03), -0.5]], dtype=np.float32)
    codec = StoreCodec(_plan())
    with pytest.raises(ValueError, match="finite EAF"):
        codec.encode_se(
            se,
            eaf=eaf,
            analysis_index=np.zeros(2, dtype=np.int64),
            coefficients=coefficients,
            positions=np.arange(2, dtype=np.int64),
            exceptions=SeExceptionBuilder(),
        )


def test_decoding_refuses_any_non_missing_cell_without_eaf() -> None:
    """The decode-side half of the same rule (#159).

    An exception code is no longer exempt. It cannot arise from a missing
    frequency any more, so a plane that has one there did not come from this
    encoder, and guessing what it meant is worse than refusing it.
    """
    codec = StoreCodec(_plan())
    codec.se_exceptions = SeExceptionTable(
        np.array([1], dtype=np.int64), np.array([0.04], dtype=np.float32)
    )
    raw = np.array([0, SE_EXCEPTION], dtype=np.int8)
    with pytest.raises(ValueError, match="finite EAF"):
        codec.decode_se(
            raw,
            eaf=np.array([0.2, np.nan], dtype=np.float32),
            analysis_index=np.zeros(2, dtype=np.int64),
            coefficients=np.array([[np.log(0.03), -0.5]], dtype=np.float32),
            positions=np.arange(2, dtype=np.int64),
        )


@pytest.mark.parametrize(
    ("se", "eaf", "ai", "n_analyses", "match"),
    [
        (
            np.array([0.1, 0.2], dtype=np.float32),
            np.array([0.2], dtype=np.float32),
            np.array([0, 0], dtype=np.int64),
            2,
            "equal lengths",
        ),
        (
            np.zeros((2, 1), dtype=np.float32),
            np.zeros((2, 1), dtype=np.float32),
            np.array([0, 1], dtype=np.int64),
            2,
            "one-dimensional",
        ),
        (
            np.array([0.1, 0.2], dtype=np.float32),
            np.array([0.2, 0.3], dtype=np.float32),
            np.array([0.0, 1.5], dtype=np.float64),
            2,
            "must be integers",
        ),
        (
            np.array([0.1, 0.2], dtype=np.float32),
            np.array([0.2, 0.3], dtype=np.float32),
            np.array([0, 2], dtype=np.int64),
            2,
            r"within \[0, 2\)",
        ),
    ],
)
def test_overflow_cells_rejects_invalid_bundles(se, eaf, ai, n_analyses, match) -> None:
    """#162: swapped arrays or invalid shapes fail loudly before fit/measurement."""
    with pytest.raises(ValueError, match=match):
        OverflowCells(se_values=se, eaf_values=eaf, analysis_indices=ai, n_analyses=n_analyses)


def test_overflow_cells_are_keyword_only() -> None:
    """#162: positional construction is refused so fields cannot be silently swapped."""
    with pytest.raises(TypeError):
        OverflowCells(
            np.array([0.1, 0.2], dtype=np.float32),
            np.array([0.2, 0.3], dtype=np.float32),
            np.array([0, 1], dtype=np.int64),
            2,
        )


def test_overflow_cells_rejects_negative_analysis_count() -> None:
    """`n_analyses` is a count; a negative one is refused, not truncated."""
    with pytest.raises(ValueError, match="n_analyses must be a non-negative integer"):
        OverflowCells(
            se_values=np.array([0.1, 0.2], dtype=np.float32),
            eaf_values=np.array([0.2, 0.3], dtype=np.float32),
            analysis_indices=np.array([0, 1], dtype=np.int64),
            n_analyses=-1,
        )


def test_overflow_cells_rejects_non_integer_analysis_count() -> None:
    """`n_analyses` is a count, never silently truncated from a non-integer: a
    bool is an int to Python, and must still be refused."""
    n_analyses = True
    with pytest.raises(ValueError, match="n_analyses must be a non-negative integer"):
        OverflowCells(
            se_values=np.array([0.1, 0.2], dtype=np.float32),
            eaf_values=np.array([0.2, 0.3], dtype=np.float32),
            analysis_indices=np.array([0, 1], dtype=np.int64),
            n_analyses=n_analyses,
        )


def test_optimise_dense_se_joint_rejects_wrong_overflow_analysis_count(tmp_path) -> None:
    """The Dense component's width is authoritative; a mismatched overflow says so."""
    group, _, preliminary = _single_analysis_dense_group(tmp_path)
    overflow = OverflowCells(
        se_values=np.array([0.1], dtype=np.float32),
        eaf_values=np.array([0.2], dtype=np.float32),
        analysis_indices=np.array([0], dtype=np.int64),
        n_analyses=3,  # dense component has exactly one Analysis
    )
    with pytest.raises(
        ValueError,
        match=r"overflow declares 3 analyses but the Dense component has 1",
    ):
        optimise_dense_se_joint(group, preliminary, overflow=overflow)


# ── the SE measurement charges edge chunks at zarr's padded size (#158) ─────
# zarr stores every chunk at its declared shape, so an edge chunk is padded with
# the array's fill before it is compressed; a measurement that charged it at its
# own length undercharged exactly the planes where the bytes gate is narrowest.


_COMPRESSOR = Blosc(cname="zstd", clevel=3, shuffle=Blosc.BITSHUFFLE)


def _real_zarr_bytes(
    data: np.ndarray, chunks: tuple[int, ...], dtype: str, fill_value: object
) -> int:
    """Sum of the compressed chunk bytes zarr actually stores for `data`.

    Mirrors the builders' `create_array(data=..., chunks=...,
    compressors=...)` call, with the fill value stated explicitly so the test
    controls the padding content. An array whose extent is not a multiple of
    its chunk therefore includes one padded edge chunk, exactly as on a real
    store.

    zarr 2's `zarr.TempStore` is gone in zarr 3, so this writes a real
    temporary v2-format directory -- the same thing the builders write -- and
    sums the chunk files.  `write_empty_chunks` is pinned True to match the
    seam, so a chunk that is entirely the fill value is still charged.
    """
    with tempfile.TemporaryDirectory() as tmp:
        group = zarr.open_group(tmp, mode="w", zarr_format=2)
        group.create_array(
            "measured",
            data=np.asarray(data, dtype=dtype),
            chunks=chunks,
            compressors=_COMPRESSOR,
            fill_value=fill_value,
            config={"write_empty_chunks": True},
        )
        return sum(
            file.stat().st_size
            for file in (Path(tmp) / "measured").iterdir()
            if file.is_file() and not file.name.startswith(".")
        )


def test_side_tables_charge_a_table_that_outgrows_one_chunk_at_padded_size() -> None:
    """A side table longer than EXACT_TABLE_CHUNK ends in a padded edge chunk.

    The rewrite pre-sizes both arrays at ``max(1, min(count, EXACT_TABLE_CHUNK))``
    and writes them slot by slot, so a 450,007-row table is stored in 200,000-row
    chunks and its last 50,007 rows are padded out to 200,000 with the arrays'
    default fill before compression. The final partial flush must be charged at
    that size, while a table small enough to fit one chunk must be charged at
    its own length.
    """
    rng = np.random.default_rng(158)
    for count in (450_007, 45_007):
        index = rng.integers(0, 10**9, size=count) * 2
        index.sort()
        value = (rng.standard_normal(count) * 0.1).astype(np.float32)
        cost = se_module._SideTableCost(_COMPRESSOR, 1)
        cost.add(index, value, np.zeros(count, dtype=np.int64))
        _, charged = cost.finish()
        chunk = min(count, 200_000)
        honest = _real_zarr_bytes(index, (chunk,), "int64", 0) + _real_zarr_bytes(
            value, (chunk,), "float32", 0.0
        )
        assert charged == honest, f"side table of {count} rows charged at the wrong size"
