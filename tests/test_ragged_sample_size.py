"""Per-association sample size in a Ragged BESD build (issue #302, ADR 0067).

eQTLGen's `NrSamples` varies per (gene, SNP) pair from 99 to 31,684, and a
Store held one `sample_size` per Analysis. These tests pin the opt-in `n` plane
`build-ragged-besd --sample-size-table` writes: each pair's N stored exactly, a
pair the table does not name stored as missing -- never estimated -- and a build
without the table unchanged.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from besd_fixtures import write_besd_sparse_3f, write_epi, write_esi, write_sample_size_table

from opengwasdb.layouts.ragged.build_besd import build_ragged_from_besd
from opengwasdb.store_reader.encoding.plan import (
    N_MISSING,
    EncodingMeasurements,
    NEncoding,
    SeMeasurements,
    StoreEncoding,
    UnsupportedEncoding,
)
from tests.cli_output import SCORED_TSV_TAIL, tsv_records

P1 = "ENSG00000000001"
P2 = "ENSG00000000002"

#: Variant order on the axis is position order: rs1, rs2, rs3, rs4.
SNPS = [
    {"chr": "1", "snp_id": "rs1", "bp": 1_000_000, "a1": "A", "a2": "G"},
    {"chr": "1", "snp_id": "rs2", "bp": 1_100_000, "a1": "C", "a2": "T"},
    {"chr": "1", "snp_id": "rs3", "bp": 1_200_000, "a1": "A", "a2": "C"},
    {"chr": "2", "snp_id": "rs4", "bp": 2_000_000, "a1": "G", "a2": "T"},
]
PROBES = [
    {"chr": "1", "probe_id": P1, "bp": 1_050_000, "gene": "GENE1"},
    {"chr": "1", "probe_id": P2, "bp": 1_150_000, "gene": "GENE2"},
]
#: P1 holds rs1, rs2, rs3; P2 holds rs2 and rs4. z = beta / se.
ASSOCIATIONS = [
    [(0, 0.10, 0.02), (1, -0.20, 0.03), (2, 0.50, 0.05)],
    [(1, 0.30, 0.04), (3, -0.15, 0.025)],
]
#: Grouped by probe, in `.epi` order, any order within a probe. P1's rs2 is
#: absent; P2's rs1 names no association of P2's; ENSG...99 is no probe at all.
TABLE = [
    (P1, "rs3", "1200"),
    (P1, "rs1", "1000"),
    (P2, "rs4", "2400"),
    (P2, "rs2", "2100"),
    (P2, "rs1", "2000"),
    ("ENSG00000000099", "rs1", "50"),
]
#: Each Analysis's N in variant order, NaN where the table names no N.
EXPECTED_N = {P1: [1000.0, np.nan, 1200.0], P2: [2100.0, 2400.0]}


def _fixture(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    write_esi(root / "test.esi", SNPS)
    write_epi(root / "test.epi", PROBES)
    write_besd_sparse_3f(root / "test.besd", len(PROBES), ASSOCIATIONS)
    return root / "test"


def _table(root: Path, rows: list[tuple[str, str, str]] = TABLE, name: str = "n.tsv.gz") -> Path:
    path = root / name
    write_sample_size_table(path, rows)
    return path


def _build(
    root: Path,
    *,
    table: Path | None,
    name: str = "out.opengwasdb",
    analyses_path: Path | None = None,
    store_esi_eaf: bool = False,
) -> Path:
    out = root / name
    fixture = root / "fixture"
    build_ragged_from_besd(
        fixture / "test" if (fixture / "test.besd").exists() else _fixture(fixture),
        out,
        store_id="test",
        release_id="v1",
        association_coverage="cis",
        sample_size_table=table,
        analyses_path=analyses_path,
        store_esi_eaf=store_esi_eaf,
    )
    return out


@pytest.fixture(scope="module")
def sampled(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("sampled")
    return _build(root, table=_table(root))


# ── The plan ────────────────────────────────────────────────────────────────


def test_a_plan_without_a_sample_size_input_declares_no_n() -> None:
    plan = StoreEncoding.decide(EncodingMeasurements(n_analyses=2))
    assert plan.n is None
    assert "n" not in plan.to_manifest()


def test_an_n_plan_is_uint32_and_round_trips_through_the_manifest() -> None:
    plan = StoreEncoding.decide(EncodingMeasurements(n_analyses=2, n_plane=True))
    assert plan.n == NEncoding(kind="uint32")
    assert plan.to_manifest()["n"] == {"kind": "uint32"}
    assert plan.to_manifest()["version"] == 3, "an additive plane must not bump the block"
    assert StoreEncoding.from_manifest(plan.to_manifest()) == plan
    assert N_MISSING == 2**32 - 1


def test_an_n_kind_this_build_does_not_implement_is_refused() -> None:
    block = StoreEncoding.decide(EncodingMeasurements(n_analyses=1, n_plane=True)).to_manifest()
    block["n"] = {"kind": "float32"}
    with pytest.raises(UnsupportedEncoding, match="n encoding kind 'float32'"):
        StoreEncoding.from_manifest(block)


def test_setting_reference_eaf_keeps_the_n_plan() -> None:
    plan = StoreEncoding.decide(EncodingMeasurements(n_analyses=1, n_plane=True))
    assert plan.with_eaf_reference(True).n == plan.n


# ── The builder ─────────────────────────────────────────────────────────────


def _analysis_n(store: Path, analysis_id: str) -> np.ndarray:
    from opengwasdb.query import query_store

    result = query_store(store).analysis(analysis_id)
    order = np.argsort(result["variant_index"])
    return np.asarray(result["n"], dtype=np.float64)[order]


def test_each_pair_stores_its_published_n_and_an_absent_pair_is_missing(sampled: Path) -> None:
    for analysis_id, expected in EXPECTED_N.items():
        np.testing.assert_array_equal(_analysis_n(sampled, analysis_id), expected)


def test_the_table_identity_and_its_match_counts_are_recorded(
    sampled: Path, tmp_path: Path
) -> None:
    record = json.loads((sampled / "manifest.json").read_text())["provenance"][
        "sample_size_table"
    ]
    table = Path(record["path"])
    assert record["sha256"] == hashlib.sha256(table.read_bytes()).hexdigest()
    assert record["n_rows"] == 6
    assert record["n_rows_matched"] == 4
    assert record["n_rows_unmatched"] == 2
    assert record["n_associations"] == 5
    assert record["n_associations_missing"] == 1


def test_an_analysis_given_n_declares_variant_level_scope(sampled: Path) -> None:
    from opengwasdb.store_reader.analyses import read_analyses

    rows = read_analyses(sampled / "analyses.tsv").rows
    assert {r["analysis_id"]: r["sample_size_scope"] for r in rows} == {
        P1: "variant_level",
        P2: "variant_level",
    }


# ── Opt-in only ─────────────────────────────────────────────────────────────


# ── The by-variant copy and the query facade ────────────────────────────────


def _n_by_pair(result: dict[str, np.ndarray]) -> dict[tuple[int, int], float]:
    return {
        (int(v), int(a)): float(n)
        for v, a, n in zip(
            result["variant_index"], result["analysis_index"], result["n"], strict=True
        )
    }


def _csr_n_by_pair(store: Path) -> dict[tuple[int, int], float]:
    from opengwasdb.store_reader.csr import RaggedCSRReader

    csr = RaggedCSRReader(store)
    offsets = np.asarray(csr._offsets[:], dtype=np.int64)
    pairs: dict[tuple[int, int], float] = {}
    for analysis in range(csr.n_analyses):
        start, end = int(offsets[analysis]), int(offsets[analysis + 1])
        vi = np.asarray(csr._variant_index[start:end])
        for v, n in zip(vi, csr.n_slice(start, end), strict=True):
            pairs[(int(v), analysis)] = float(n)
    return pairs


def _same(left: dict[tuple[int, int], float], right: dict[tuple[int, int], float]) -> bool:
    return left.keys() == right.keys() and all(
        (np.isnan(left[k]) and np.isnan(right[k])) or left[k] == right[k] for k in left
    )


def test_the_by_variant_copy_holds_the_csr_codes(sampled: Path) -> None:
    from opengwasdb.store_reader.by_variant import ByVariantReader

    reader = ByVariantReader(sampled)
    first, last = reader.rows_for_variant_range(0, 3, expect_space=reader.index_space)
    block = reader.decode(0, 3, first, last, expect_space=reader.index_space)
    assert _same(_n_by_pair(block), _csr_n_by_pair(sampled))


# ── Validation ──────────────────────────────────────────────────────────────


def _copy(store: Path, tmp_path: Path) -> Path:
    import shutil

    copy = tmp_path / store.name
    shutil.copytree(store, copy)
    return copy


def _errors(store: Path) -> list[str]:
    from opengwasdb.validation import validate_store

    return validate_store(store).errors


def _rewrite(store: Path, name: str, values: np.ndarray) -> None:
    """Replace one `ragged/` (or `ragged/by_variant/`) array whole, keeping its layout."""
    from opengwasdb.store import arrays as store_arrays
    from opengwasdb.store_reader.layout import ArrayRole

    group, _, leaf = f"data.zarr/ragged/{name}".rpartition("/")
    root = store_arrays.open_group_for_write(store / group, "a")
    store_arrays.create_array(
        root,
        leaf,
        ArrayRole.ASSOCIATION_SEQUENCE,
        data=values,
        dtype=values.dtype,
        compressor=store_arrays.compressor(),
        overwrite=True,
    )


def _plane(store: Path, name: str = "n") -> np.ndarray:
    from opengwasdb.store import arrays as store_arrays

    return np.asarray(store_arrays.open_group(store / "data.zarr" / "ragged")[name][:])


def test_validate_rejects_an_n_plane_of_the_wrong_length_by_name(
    sampled: Path, tmp_path: Path
) -> None:
    store = _copy(sampled, tmp_path)
    _rewrite(store, "n", np.append(_plane(store), np.uint32(7)))
    errors = _errors(store)
    assert any("data.zarr/ragged/n has 6 entries but offsets imply 5" in e for e in errors), errors


def test_validate_rejects_a_zero_sample_size_by_name(sampled: Path, tmp_path: Path) -> None:
    store = _copy(sampled, tmp_path)
    plane = _plane(store)
    plane[0] = 0
    _rewrite(store, "n", plane)
    _rewrite(store, "by_variant/n", plane[np.argsort([0, 1, 2, 1, 3], kind="stable")])
    errors = _errors(store)
    assert any("data.zarr/ragged/n" in e and "neither" in e for e in errors), errors


def test_validate_rejects_a_declared_n_plane_that_is_missing(
    sampled: Path, tmp_path: Path
) -> None:
    import shutil

    store = _copy(sampled, tmp_path)
    shutil.rmtree(store / "data.zarr" / "ragged" / "n")
    from opengwasdb.validation import validate_store

    result = validate_store(store)
    assert "encoding.n" in result.failed(), result.errors
    assert any("declares an n plane but carries none" in e for e in result.errors)


def test_validate_rejects_analysis_level_scope_on_an_analysis_with_n(
    sampled: Path, tmp_path: Path
) -> None:
    store = _copy(sampled, tmp_path)
    tsv = store / "analyses.tsv"
    lines = tsv.read_text().splitlines()
    header = lines[0].split("\t")
    column = header.index("sample_size_scope")
    row = lines[1].split("\t")
    assert row[header.index("analysis_id")] == P1
    row[column] = "analysis_level"
    lines[1] = "\t".join(row)
    tsv.write_text("\n".join(lines) + "\n")
    errors = _errors(store)
    assert any(
        P1 in e and "sample_size_scope='analysis_level'" in e for e in errors
    ), errors


def test_validate_rejects_a_by_variant_n_that_disagrees_with_the_csr(
    sampled: Path, tmp_path: Path
) -> None:
    store = _copy(sampled, tmp_path)
    copied = np.asarray(_plane(store, "by_variant/n"))
    assert copied[0] == 1000, "the first by-variant row must be P1's rs1 for this to mean anything"
    copied[0] = 999
    _rewrite(store, "by_variant/n", copied)
    errors = _errors(store)
    assert any("by_variant" in e and "n code" in e for e in errors), errors
    # A copy is held whole, not by sample: a row the sampled comparison does not read is
    # refused by name (`by_variant.planes`), the Analysis-sorted N standing as it is.
    copied[0] = 1000
    copied[-1] = copied[-1] + 1
    _rewrite(store, "by_variant/n", copied)
    from opengwasdb.validation.rules import by_variant

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(by_variant, "_sample_non_empty_variants", lambda offsets, _n: offsets[:1] * 0)
        errors = _errors(store)
    assert not any("n code" in e for e in errors), "fixture: the sample reads variant 0 only"
    assert any("ragged/by_variant/n: its codes are not" in e for e in errors), errors


# ── The `.esi` frequency, stored per association when asked ─────────────────

#: 600 variants: enough overlap (>= 500) and spread for the orientation check
#: to read a direction. Odd rows list the alleles against canonical order, so
#: their stored effect allele is the source's `a2` and the cell holds 1 - f.
N_FREQUENCY_SNPS = 600


def _frequency(i: int) -> float:
    return round(0.05 + 0.9 * i / (N_FREQUENCY_SNPS - 1), 6)


def _frequency_snps() -> list[dict]:
    return [
        {
            "chr": "1",
            "snp_id": f"rs{9000 + i}",
            "bp": 1_000_000 + 100 * i,
            "a1": "A" if i % 2 == 0 else "G",
            "a2": "G" if i % 2 == 0 else "A",
            "freq": f"{_frequency(i)}",
        }
        for i in range(N_FREQUENCY_SNPS)
    ]


def _stored_frequency(i: int) -> float:
    return _frequency(i) if i % 2 == 0 else 1.0 - _frequency(i)


def _frequency_fixture(root: Path) -> Path:
    """Three probes over the 600 variants, each probe a third of them."""
    root.mkdir(parents=True, exist_ok=True)
    write_esi(root / "test.esi", _frequency_snps())
    probes = [
        {"chr": "1", "probe_id": f"ENSG0000000010{k}", "bp": 1_000_000 + 20_000 * k}
        for k in range(3)
    ]
    write_epi(root / "test.epi", probes)
    write_besd_sparse_3f(
        root / "test.besd",
        3,
        [[(i, 0.01 * (i % 7 - 3), 0.02) for i in range(k, N_FREQUENCY_SNPS, 3)] for k in range(3)],
    )
    return root / "test"


def _reference(root: Path, *, against_other_allele: bool = False) -> Path:
    """An `alid`/`eaf` reference table, A1-oriented, near the `.esi` frequencies."""
    lines = ["alid\teaf"]
    for i, snp in enumerate(_frequency_snps()):
        frequency = _stored_frequency(i)
        if against_other_allele:
            frequency = 1.0 - frequency
        lines.append(f"1:{snp['bp']}:A:G\t{min(0.99, frequency + 0.01):.6f}")
    path = root / "reference.tsv"
    path.write_text("\n".join(lines) + "\n")
    return path


def _build_frequencies(
    root: Path,
    *,
    eaf_reference: Path | None = None,
    store_esi_eaf: bool = True,
    sample_size_table: Path | None = None,
    name: str = "freq.opengwasdb",
) -> Path:
    out = root / name
    fixture = root / "freq-fixture"
    build_ragged_from_besd(
        fixture / "test" if (fixture / "test.besd").exists() else _frequency_fixture(fixture),
        out,
        store_id="test",
        release_id="v1",
        association_coverage="cis",
        store_esi_eaf=store_esi_eaf,
        eaf_reference=eaf_reference,
        sample_size_table=sample_size_table,
    )
    return out


@pytest.fixture(scope="module")
def frequencies(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("frequencies")
    return _build_frequencies(root, eaf_reference=_reference(root))


def test_the_esi_frequency_is_stored_and_a_flipped_allele_stores_one_minus_f(
    frequencies: Path,
) -> None:
    from opengwasdb.query import query_store

    result = query_store(frequencies).analysis("ENSG00000000100")
    eaf = dict(zip(result["variant_index"].tolist(), result["eaf"].tolist(), strict=True))
    # Probe 0 holds variants 0, 3, 6, ...: variant 0 lists A/G (canonical), so it
    # stores f = 0.05; variant 3 lists G/A (flipped), so it stores 1 - f.
    assert _frequency(3) == pytest.approx(0.054508)
    assert eaf[0] == pytest.approx(0.05, abs=1e-6)
    assert eaf[3] == pytest.approx(1.0 - 0.054508, abs=1e-6)
    assert len(eaf) == 200
    for variant, value in eaf.items():
        assert value == pytest.approx(_stored_frequency(variant), abs=1e-6), variant


def test_an_esi_reported_against_the_other_allele_fails_the_build(tmp_path: Path) -> None:
    from opengwasdb.build.eaf_orientation import EafOrientationError

    with pytest.raises(EafOrientationError, match="anti-correlated"):
        _build_frequencies(
            tmp_path, eaf_reference=_reference(tmp_path, against_other_allele=True)
        )
    assert not (tmp_path / "freq.opengwasdb").exists()


def test_the_flag_on_an_esi_without_frequencies_fails(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="store_esi_eaf was requested but the .esi reports no"):
        _build(tmp_path, table=None, store_esi_eaf=True)
    assert not (tmp_path / "out.opengwasdb").exists()


# ── An `n` plane leaves `se`'s coding to its measurements (ADR 0117, #586) ──


def _se_measurements_that_choose_a_residual() -> SeMeasurements:
    return SeMeasurements(
        eligible=True,
        exception_fraction={0.5: 0.0},
        worst_relative_error={0.5: 0.002},
        compressed_bytes={0.5: 100},
        float16_compressed_bytes=1000,
    )


def test_an_n_plan_codes_se_as_the_measurements_say() -> None:
    """ADR 0067 §4 kept `se` in `float16` beside an `n` plane; ADR 0117 lifts it."""
    measured = _se_measurements_that_choose_a_residual()
    without = StoreEncoding.decide(EncodingMeasurements(n_analyses=1, se=measured))
    assert without.se.is_residual, "the measurements must choose a residual to mean anything"
    with_n = StoreEncoding.decide(EncodingMeasurements(n_analyses=1, se=measured, n_plane=True))
    assert with_n.se == without.se


def test_the_loader_reads_residual_se_beside_an_n_plan() -> None:
    block = StoreEncoding.decide(EncodingMeasurements(n_analyses=1, n_plane=True)).to_manifest()
    block["se"] = {"kind": "int8_residual", "residual_range": 0.5}
    plan = StoreEncoding.from_manifest(block)
    assert plan.n == NEncoding() and plan.se.is_residual


def test_the_validation_rule_accepts_residual_se_beside_an_n_plan() -> None:
    """The rule itself: an `n` plane beside a residual `se` is no fault of `encoding.n`,
    while a plane its plan does not declare still is, so the rule can still fail."""
    from dataclasses import replace

    from opengwasdb.store_reader.encoding.plan import SeEncoding
    from opengwasdb.validation.rule import Kind, Target
    from opengwasdb.validation.rules import encoding
    from opengwasdb.validation.run import evaluate

    plan = replace(
        StoreEncoding.decide(EncodingMeasurements(n_analyses=1, n_plane=True)),
        se=SeEncoding("int8_residual", 0.5),
    )
    group = {"n": np.ones(1, dtype=np.uint32)}
    sequence = Target(Kind.CSR, "data.zarr/ragged", group=group, encoding=plan)
    assert [f.message for f in evaluate(encoding.RULES, [sequence]).of("encoding.n")] == []
    undeclared = Target(
        Kind.CSR, "data.zarr/ragged", group=group, encoding=replace(plan, n=None)
    )
    assert [f.message for f in evaluate(encoding.RULES, [undeclared]).of("encoding.n")] == [
        "data.zarr/ragged carries an n plane but the manifest declares none; a reader "
        "following the plan would never read those sample sizes (ADR 0067)"
    ]


def _writer_with_n() -> Any:
    """A Ragged writer holding two Analyses, the first with each row's N, the second with
    none."""
    from opengwasdb.encoding.sd_units import PhenotypeSd
    from opengwasdb.layouts.ragged.zarr_csr import RaggedCSRWriter

    writer = RaggedCSRWriter(4)
    writer.add_analysis(
        np.arange(3), np.ones(3), np.full(3, 0.1), n=np.array([1000.0, np.nan, 2500.0]),
        phenotype_sd=PhenotypeSd.APPLIED,
    )
    writer.add_analysis(
        np.arange(2), np.ones(2), np.full(2, 0.1), phenotype_sd=PhenotypeSd.APPLIED
    )
    return writer


@pytest.mark.parametrize("flush", ["flush", "flush_regions"])
def test_every_flush_writes_the_n_plane_through_the_one_plane_writer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flush: str
) -> None:
    """A build's flush, a completion's flush by regions and a repair in place write the
    `n` plane through `write_sample_size_plane` alone (ADR 0117)."""
    import zarr

    from opengwasdb.layouts.ragged import zarr_csr
    from opengwasdb.store_reader.encoding.plan import EafEncoding, SeEncoding, ZEncoding

    real = zarr_csr.write_sample_size_plane
    calls: list[dict[int, list[int]]] = []

    def spy(root: Any, offsets: np.ndarray, codes: Any, **kwargs: Any) -> None:
        calls.append({index: segment.tolist() for index, segment in codes.items()})
        real(root, offsets, codes, **kwargs)

    monkeypatch.setattr(zarr_csr, "write_sample_size_plane", spy)
    plan = StoreEncoding(
        z=ZEncoding("float16"), se=SeEncoding("float16"), eaf=EafEncoding("absent"),
        n=NEncoding(),
    )
    store = tmp_path / "n.opengwasdb"
    getattr(_writer_with_n(), flush)(store, plan)
    assert calls == [{0: [1000, N_MISSING, 2500]}]
    stored = zarr.open_group(store / "data.zarr" / "ragged", mode="r")["n"][:]
    assert stored.tolist() == [1000, N_MISSING, 2500, N_MISSING, N_MISSING]


@pytest.mark.parametrize("segment, refused", [
    (np.array([np.nan, 1.9]), "uint32"),
    (np.array([7, 0], dtype=np.uint32), "0"),
])
def test_the_plane_writer_refuses_anything_but_valid_codes(
    tmp_path: Path, segment: np.ndarray, refused: str
) -> None:
    """The plane holds `uint32` codes, 1 and up or the missing code: a float N would be
    cast (NaN and 1.9 to 0 and 1), and 0 is no sample size (ADR 0067), so each is refused
    before the plane is created."""
    import zarr

    from opengwasdb.layouts.ragged.zarr_csr import write_sample_size_plane

    root = zarr.open_group(tmp_path / "ragged", mode="w", zarr_format=3)
    with pytest.raises(ValueError, match=refused):
        write_sample_size_plane(root, np.array([0, 2]), {0: segment})
    assert "n" not in root


def test_a_besd_build_with_an_n_plane_still_keeps_se_float16(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The BESD builder's own choice now that the format allows a residual beside `n`
    (ADR 0067 §4, ADR 0117): it measures no SE residual for a release with a plane."""
    from opengwasdb.layouts.ragged.zarr_csr import RaggedCSRWriter

    measured: list[bool] = []
    real = RaggedCSRWriter.se_measurements

    def spy(self: RaggedCSRWriter, encoding: StoreEncoding) -> SeMeasurements:
        measured.append(True)
        return real(self, encoding)

    monkeypatch.setattr(RaggedCSRWriter, "se_measurements", spy)
    reference = _reference(tmp_path)
    _build_frequencies(tmp_path, eaf_reference=reference, name="without.opengwasdb")
    assert measured, "a build without a plane measures the residual"
    measured.clear()
    table = _table(tmp_path, [("ENSG00000000100", "rs9000", "1000")])
    out = _build_frequencies(tmp_path, eaf_reference=reference, sample_size_table=table)
    assert measured == []
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["encoding"]["se"] == {"kind": "float16"} and "n" in manifest["encoding"]


# ── N is exact at the precision boundaries ──────────────────────────────────

MISSING_CODE = 4_294_967_295


def test_the_missing_code_is_refused_as_an_observed_count(tmp_path: Path) -> None:
    from opengwasdb.encoding import encode_sample_sizes
    from opengwasdb.layouts.ragged.sample_size_table import SampleSizeTableError

    with pytest.raises(ValueError, match="4294967295.0"):
        encode_sample_sizes(np.array([MISSING_CODE], dtype=np.float64))
    with pytest.raises(SampleSizeTableError, match="n '4294967295' is not a whole number"):
        _build(tmp_path, table=_table(tmp_path, [(P1, "rs1", "4294967295")]))


# ── The table's format is enforced, not guessed at ──────────────────────────


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        (
            [(P2, "rs2", "2100"), (P1, "rs1", "1000")],
            "rows for probe 'ENSG00000000001' arrive after the build reached probe "
            "'ENSG00000000002'",
        ),
        ([(P1, "rs1", "1000"), (P1, "rs1", "1000")], "appears twice"),
        ([("ENSG00000000099", "rs1", "50")], "gives none of the build's 5 associations an N"),
    ],
)
def test_a_malformed_table_fails_the_build_by_line(
    tmp_path: Path, rows: list[tuple[str, str, str]], message: str
) -> None:
    from opengwasdb.layouts.ragged.sample_size_table import SampleSizeTableError

    with pytest.raises(SampleSizeTableError, match=message):
        _build(tmp_path, table=_table(tmp_path, rows, name="bad.tsv"))
    assert not (tmp_path / "out.opengwasdb").exists()


def test_a_block_out_of_order_mid_table_is_refused_when_it_is_met(tmp_path: Path) -> None:
    """A block for a probe the build has passed, followed by more probes.

    The end-of-table drain cannot see this one: the rows of the later probe
    are served, so skipping the stray block would leave the table looking
    consumed while one probe's N silently went unread.
    """
    from opengwasdb.layouts.ragged.sample_size_table import (
        SampleSizeTable,
        SampleSizeTableError,
    )

    table = SampleSizeTable(
        _table(tmp_path, [("B", "rs1", "20"), ("A", "rs1", "10"), ("C", "rs1", "30")]),
        ["A", "B", "C"],
    )
    assert table.sizes_for("A") == {}, "A's block comes after B's, so A meets B first"
    assert table.sizes_for("B") == {"rs1": 20}
    with pytest.raises(SampleSizeTableError, match="arrive after the build reached probe 'C'"):
        table.sizes_for("C")


def test_a_manifest_declaring_analysis_level_scope_for_a_sampled_probe_fails(
    tmp_path: Path,
) -> None:
    manifest = tmp_path / "analyses.tsv"
    manifest.write_text(
        "analysis_id\tsample_size\tsample_size_scope\n"
        f"{P1}\t31684\tanalysis_level\n{P2}\t31684\t\n"
    )
    with pytest.raises(ValueError, match="declares sample_size_scope='analysis_level'"):
        _build(tmp_path, table=_table(tmp_path), analyses_path=manifest)


# ── Completion and the CLI ──────────────────────────────────────────────────


#: A 0.4.0 BESD probe `p1` over `test_cpra_ragged_build`'s GRCh38 rows, with its first row's
#: beta raised so a fill clears the Top-Hit tier: (row, beta, SE, N) by CPRA. rs3 (1:100003) is
#: dropped by the build; rs4's pair is absent from the N table, so its N is missing.
def test_ragged_completion_refuses_a_0_3_source_with_an_n_plane(
    sampled: Path, tmp_path: Path
) -> None:
    """Spec §15.1: a 0.3-series release's writers are unchanged, so a 0.3 source with an
    `n` plane is refused, as before epic #556; carrying N through is 0.4.0's (below)."""
    from opengwasdb.completion.ld_panel import PanelSource
    from opengwasdb.layouts.ragged.complete import complete_ragged_store
    from opengwasdb.store_reader.format import carries_cpra
    from opengwasdb.store_reader.manifest import StoreManifest

    manifest = StoreManifest.load(sampled)
    assert manifest.encoding.n is not None and not carries_cpra(manifest.format_version)
    with pytest.raises(ValueError, match=r"sample-size plane .* format 0\.4\.0 only"):
        complete_ragged_store(
            sampled, tmp_path / "completed.opengwasdb", PanelSource(tmp_path / "ld")
        )
    assert not (tmp_path / "completed.opengwasdb").exists()


_CPRA_N = {
    "1:100011:C:T": ("rs1", 1.2, 0.1, 1000.0),
    "1:100009:G:A": ("rs2", 0.3, 0.1, 4000.0),
    "1:100013:C:T": ("rs4", 0.4, 0.2, np.nan),
}
#: p1's recorded `sample_size`, its reference N (epic #556, ruling 2).
_REFERENCE_N = 4000.0


@dataclass(frozen=True)
class _CompletedN:
    """A 0.4.0 Ragged source with an `n` plane, its completion, and what the kernel was given:
    per block row position, the N it fitted each observed tag by."""

    source: Path
    completed: Path
    genome: Path
    dbsnp: Path
    panel: Path
    fitted_n: dict[int, float]
    #: The completion's WARNING lines (`opengwasdb.layouts.ragged.complete`).
    warnings: list[str]


@pytest.fixture(scope="module")
def completed_n(tmp_path_factory: pytest.TempPathFactory) -> _CompletedN:
    """`build-ragged-besd --sample-size-table` at 0.4.0, then `complete-ragged`, once."""
    from typer.testing import CliRunner

    from opengwasdb.cli.main import app
    from opengwasdb.completion import block
    from tests.dbsnp_writer_fixtures import dbsnp_writer_table, primary_genome
    from tests.test_cpra_completion import _project_on_the_first_eigenvector, _write_panel_block
    from tests.test_cpra_ragged_build import _GRCH38, _file_set
    from tests.test_cpra_ragged_completion import PANEL_BLOCK, PANEL_ROWS

    root = tmp_path_factory.mktemp("cpra-n")
    genome = primary_genome(root / "genome.bytes")
    dbsnp = dbsnp_writer_table(root / "dbsnp", genome)
    rows = [(_GRCH38[0][0], (1.2, 0.1)), *_GRCH38[1:]]
    prefix = _file_set(root / "besd", rows)
    table = _table(root, [("p1", "rs1", "1000"), ("p1", "rs2", "4000")])
    analyses = root / "analyses.tsv"
    analyses.write_text(f"analysis_id\tsample_size\np1\t{int(_REFERENCE_N)}\n", encoding="utf-8")
    source = root / "observed"
    runner = CliRunner()
    built = runner.invoke(app, [
        "build-ragged-besd", str(prefix), str(source), "--store-id", "n", "--release-id", "r1",
        "--association-coverage", "cis", "--admission-record", str(root / "admission"),
        "--store-esi-eaf", "--allow-unverified-eaf", "--sample-size-table", str(table),
        "--analyses", str(analyses), "--byte-genome", str(genome), "--dbsnp", str(dbsnp),
    ])
    assert built.exit_code == 0, (built.output, built.exception)
    panel = root / "panel"
    _write_panel_block(panel, PANEL_BLOCK, PANEL_ROWS)

    fitted: dict[int, float] = {}
    kernel = block.complete_block_for_analysis

    def spy(z, se, eaf, positions, *args, n_dense=None, **kwargs):
        assert n_dense is not None, "a source with an n plane gives the kernel each tag's N"
        fitted.update(
            {int(p): float(n) for p, n, z_ in zip(positions, n_dense, z, strict=True)
             if np.isfinite(z_)}
        )
        return kernel(z, se, eaf, positions, *args, n_dense=n_dense, **kwargs)

    completed = root / "completed"
    logged = _Recorded()
    completion_log = logging.getLogger("opengwasdb.layouts.ragged.complete")
    completion_log.addHandler(logged)
    try:
        with pytest.MonkeyPatch.context() as patch:
            _project_on_the_first_eigenvector(patch)
            patch.setattr(block, "complete_block_for_analysis", spy)
            result = runner.invoke(app, [
                "complete-ragged", str(source), str(completed), "--ld-panel", str(panel),
                "--byte-genome", str(genome), "--dbsnp", str(dbsnp), "--release-id", "completed",
            ])
    finally:
        completion_log.removeHandler(logged)
    assert result.exit_code == 0, (result.output, result.exception)
    return _CompletedN(source, completed, genome, dbsnp, panel, fitted, logged.messages)


class _Recorded(logging.Handler):
    """Every WARNING a logger emits, as its message: what a module fixture can keep."""

    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


def _by_cpra(store: Path, read: Any) -> dict[str, dict[str, float]]:
    """Each row ``read(query)`` returns, by CPRA: status, n, r2_pred, effective_n, z, se, eaf."""
    from ogquery.release import open_release

    from tests.cpra_stores import axis_cpras

    cpras = axis_cpras(store)
    with open_release(store).query() as query:
        rows = read(query)
    return {
        cpras[int(rows["variant_index"][k])]: {
            "status": float(rows.status[k]),
            **{  # an Observed-Only source has no score columns
                key: float(rows[key][k]) if key in rows else np.nan
                for key in ("n", "r2_pred", "effective_n", "z", "se", "eaf")
            },
        }
        for k in range(rows.count)
    }


def test_ragged_completion_carries_source_n_and_scores_each_fill(
    completed_n: _CompletedN,
) -> None:
    """Epic #556: a source with an `n` plane completes. Each observed row keeps its N exactly,
    each imputed row holds the missing code, the kernel fitted each tag by its source N (the
    reference N where the plane holds none), and every fill carries a score whose
    `effective_n` and SE agree with it."""
    from opengwasdb.completion.precision import effective_n, imputed_se, se_scale_s
    from opengwasdb.encoding.r2_pred import R2_NONE
    from opengwasdb.store import arrays as store_arrays
    from opengwasdb.validation.validate import validate_store
    from tests.cpra_stores import values

    assert set(values(completed_n.source)) == set(_CPRA_N)  # the fixture holds what it names
    assert json.loads((completed_n.source / "manifest.json").read_text())["encoding"]["n"]
    assert completed_n.fitted_n == {
        100_011: 1000.0, 100_009: 4000.0, 100_013: _REFERENCE_N,  # rs4's N is missing
    }
    # The stand-in is never silent: the one (Analysis, block) that used it says how often.
    assert [w for w in completed_n.warnings if "reference N" in w] == [
        "Analysis 0, LD block 1/100005-100022: 1 observed tag(s) whose n holds the missing "
        "code given the Analysis's reference N, 4000, as their N while preparing the fit (its "
        "largest stored N, or its sample_size where it stores none; epic #556, #587)"
    ]

    observed = _by_cpra(completed_n.source, lambda q: q.analysis("p1"))
    rows = _by_cpra(completed_n.completed, lambda q: q.analysis("p1"))
    for cpra, (_, _, _, n) in _CPRA_N.items():
        assert rows[cpra]["n"] == observed[cpra]["n"] or np.isnan(n)
        assert np.isnan(rows[cpra]["n"]) == np.isnan(n)
        assert np.isnan(rows[cpra]["r2_pred"]) and np.isnan(rows[cpra]["effective_n"])
        assert (rows[cpra]["z"], rows[cpra]["se"]) == (observed[cpra]["z"], observed[cpra]["se"])
    imputed = {cpra: row for cpra, row in rows.items() if cpra not in _CPRA_N}
    # The panel's indels, left-aligned, and its placed SNVs; 1:100022 is not placed.
    assert set(imputed) == {"1:100004:CA:C", "1:100004:CAA:C", "1:100016:A:G", "1:100021:A:G"}
    for row in imputed.values():
        assert np.isnan(row["n"])
        assert 0 < row["r2_pred"] <= 1
    codes = np.array([round(row["r2_pred"] * 254) for row in imputed.values()])
    assert np.array_equal(
        [row["effective_n"] for row in imputed.values()], effective_n(_REFERENCE_N, codes)
    )
    # Ruling 3's SE from the tags' own N: s is the median of se * sqrt(2pq * n) at the panel's
    # p, then SE = s / sqrt(2pq * N_ref * r). The SE plane is float16 beside an n plane.
    tag_p = {"1:100011:C:T": 0.2, "1:100009:G:A": 0.6, "1:100013:C:T": 0.1}
    s = se_scale_s(
        np.array([observed[c]["se"] for c in tag_p]), np.array(list(tag_p.values())),
        np.array([completed_n.fitted_n[int(c.split(":")[1])] for c in tag_p]),
    )
    se = np.array([row["se"] for row in imputed.values()])
    want = imputed_se(s, [row["eaf"] for row in imputed.values()], _REFERENCE_N, codes)
    np.testing.assert_allclose(se, want, rtol=2.0**-11, atol=0)
    assert max(abs(row["z"]) for row in imputed.values()) > 5.45  # a fill reaches the tier

    ragged = store_arrays.open_group(completed_n.completed / "data.zarr", "r")["ragged"]
    assert ragged["se"].dtype == np.float16 and "imputed" not in ragged
    held = np.asarray(ragged["r2_pred"][...])
    flat_n = np.asarray(ragged["n"][...])
    assert (flat_n[held != R2_NONE] == N_MISSING).all() and (held != R2_NONE).sum() == 4
    validation = validate_store(
        completed_n.completed, byte_genome=completed_n.genome, dbsnp=completed_n.dbsnp
    )
    assert validation.ok, validation.findings


#: The epic's motivation (#556): one true beta, read at two tags in perfect LD.
_TRUE_BETA = 0.05
#: Every panel row's ALT frequency, so the tags and the targets share one 2pq.
_PQ_EAF = 0.3
_MOTIVATION_N = 10_000.0
#: Each Analysis's two tags' N: both small, both large, and one of each; and `low` again,
#: recorded at its largest N rather than at `_MOTIVATION_N`.
_TAG_N = {
    "low": (1_000, 1_000), "high": (10_000, 10_000), "mixed": (1_000, 10_000),
    "low_at_its_n": (1_000, 1_000),
}
#: Each Analysis's recorded `sample_size`.
_RECORDED_N = {name: 1_000.0 if name == "low_at_its_n" else _MOTIVATION_N for name in _TAG_N}


def test_two_tags_in_perfect_ld_at_n_1000_and_10000_give_one_imputed_beta(
    tmp_path: Path,
) -> None:
    """Epic #556's motivation, end to end: a Ragged source with an `n` plane, two tags in
    perfect LD carrying the same true beta, at n = 1,000 and n = 10,000. Their Z differ by
    sqrt(10); `complete-ragged` imputes the same beta whichever N each tag carries, read back
    through ogquery, and each fill's SE is s / sqrt(2pq * N_ref * decode(code)), within the
    `float16` SE's step. Fitted on the raw Z (0.3), the n = 1,000 Analysis's beta would be
    sqrt(10) times smaller. The fit is the hand-worked projection, so this tests the
    reference-N scale, `s`, the score and the SE around it; the elastic net's weights are
    `test_reference_n_fit`'s.

    The reference N is each Analysis's largest stored N, not its `sample_size` (#587, owner
    ruling of 14 December): `low`, recorded at 10,000, completes exactly as `low_at_its_n`,
    recorded at its tags' 1,000, so its tags are not down-weighted against a sample it
    never had, and its SE and `effective_n` are at 1,000."""
    from typer.testing import CliRunner

    from opengwasdb.cli.main import app
    from opengwasdb.completion.precision import effective_n, imputed_se, se_scale_s
    from tests.dbsnp_writer_fixtures import dbsnp_writer_table, primary_genome
    from tests.test_cpra_completion import _project_on_the_first_eigenvector, _write_panel_block
    from tests.test_cpra_ragged_completion import PANEL_BLOCK

    h = 2 * _PQ_EAF * (1 - _PQ_EAF)
    genome = primary_genome(tmp_path / "genome.bytes")
    dbsnp = dbsnp_writer_table(tmp_path / "dbsnp", genome)
    besd = tmp_path / "besd"
    besd.mkdir()
    # rs1 is 1:100011:C:T and rs2 1:100009:G:A, each with its ALT as a1.
    write_esi(besd / "test.esi", [
        {"chr": "1", "snp_id": "rs1", "bp": 100_011, "a1": "T", "a2": "C", "freq": _PQ_EAF},
        {"chr": "1", "snp_id": "rs2", "bp": 100_009, "a1": "A", "a2": "G", "freq": _PQ_EAF},
    ])
    write_epi(besd / "test.epi", [
        {"chr": "1", "probe_id": name, "bp": 100_000} for name in _TAG_N
    ])
    # Each tag's SE is 1 / sqrt(2pq * n), so s is 1 up to the `float16` SE's rounding, and
    # its z = beta / SE.
    write_besd_sparse_3f(besd / "test.besd", len(_TAG_N), [
        [(tag, _TRUE_BETA, 1 / np.sqrt(h * n)) for tag, n in enumerate(ns)]
        for ns in _TAG_N.values()
    ])
    table = _table(tmp_path, [
        (name, f"rs{tag + 1}", str(n)) for name, ns in _TAG_N.items() for tag, n in enumerate(ns)
    ])
    analyses = tmp_path / "analyses.tsv"
    analyses.write_text(
        "analysis_id\tsample_size\n"
        + "".join(f"{name}\t{int(_RECORDED_N[name])}\n" for name in _TAG_N),
        encoding="utf-8",
    )
    source, completed = tmp_path / "observed", tmp_path / "completed"
    runner = CliRunner()
    built = runner.invoke(app, [
        "build-ragged-besd", str(besd / "test"), str(source), "--store-id", "m",
        "--release-id", "r1", "--association-coverage", "cis",
        "--admission-record", str(tmp_path / "admission"), "--store-esi-eaf",
        "--allow-unverified-eaf", "--sample-size-table", str(table),
        "--analyses", str(analyses), "--byte-genome", str(genome), "--dbsnp", str(dbsnp),
    ])
    assert built.exit_code == 0, (built.output, built.exception)
    panel = tmp_path / "panel"
    _write_panel_block(panel, PANEL_BLOCK, [
        (cpra, int(cpra.split(":")[1]), cpra.split(":")[3], _PQ_EAF, "")
        for cpra in ("1:100009:G:A", "1:100011:C:T", "1:100016:A:G", "1:100021:A:G")
    ])
    with pytest.MonkeyPatch.context() as patch:
        _project_on_the_first_eigenvector(patch)
        result = runner.invoke(app, [
            "complete-ragged", str(source), str(completed), "--ld-panel", str(panel),
            "--byte-genome", str(genome), "--dbsnp", str(dbsnp), "--release-id", "completed",
        ])
    assert result.exit_code == 0, (result.output, result.exception)

    targets = {"1:100016:A:G", "1:100021:A:G"}
    beta: dict[str, float] = {}
    codes: dict[str, int] = {}
    tags = ("1:100011:C:T", "1:100009:G:A")
    for name, ns in _TAG_N.items():
        observed = _by_cpra(source, lambda q, a=name: q.analysis(a))
        # The fixture: one beta at both tags, whose Z differ by sqrt(10) where their N do.
        tag_z = [observed[c]["z"] for c in tags]
        assert [observed[c]["n"] for c in tags] == list(ns)
        assert tag_z[1] / tag_z[0] == pytest.approx(np.sqrt(ns[1] / ns[0]), rel=1e-3)
        # Ruling 3's s, from the tags' stored SEs and their own N, as the kernel reads them.
        scale = float(se_scale_s(
            np.array([observed[c]["se"] for c in tags]), np.full(2, _PQ_EAF), np.array(ns, float)
        ))
        assert scale == pytest.approx(1.0, rel=2.0**-10)
        rows = _by_cpra(completed, lambda q, a=name: q.analysis(a))
        imputed = {c: row for c, row in rows.items() if not np.isnan(row["r2_pred"])}
        assert imputed.keys() == targets, name
        reference_n = float(max(ns))
        for cpra, row in imputed.items():
            code = round(row["r2_pred"] * 254)
            assert row["effective_n"] == effective_n(reference_n, code)
            # The SE is from the decoded code, and the beta the tags' shared one, times s.
            want = imputed_se(scale, _PQ_EAF, reference_n, code)
            assert row["se"] == pytest.approx(float(want), rel=2.0**-11), (name, cpra)
            beta[f"{name} {cpra}"] = row["z"] * row["se"]
            assert beta[f"{name} {cpra}"] == pytest.approx(_TRUE_BETA * scale, rel=2.0**-10)
            codes[f"{name} {cpra}"] = code
    # One beta, whichever N the tags carry: on the raw Z, `low`'s would be sqrt(10) smaller.
    np.testing.assert_allclose(list(beta.values()), _TRUE_BETA, rtol=2.0**-9)
    # Weighted by min(1, n / N_ref), a tag at a tenth of its Analysis's largest N predicts
    # less: a smaller score, a larger SE, the same beta. `low`'s tags are at its largest N.
    assert codes["mixed 1:100016:A:G"] < codes["low 1:100016:A:G"] == codes["high 1:100016:A:G"]
    # Each completed Analysis records the reference N it was scaled to (#587).
    from tests.cpra_stores import analyses_column

    assert analyses_column(completed, "completion_reference_n") == {
        name: str(max(ns)) for name, ns in _TAG_N.items()
    }
    assert analyses_column(source, "sample_size")["low"] == "10000"
    # `sample_size` no longer matters once N is kept: `low` is `low_at_its_n`, cell for cell.
    low = _by_cpra(completed, lambda q: q.analysis("low"))
    assert low.keys() >= targets
    np.testing.assert_equal(low, _by_cpra(completed, lambda q: q.analysis("low_at_its_n")))


def test_both_ragged_orders_and_the_top_hits_agree_on_status_score_and_n(
    completed_n: _CompletedN,
) -> None:
    """The by-variant copy and the Top-Hit Index answer each cell as the CSR rows do."""
    rows = _by_cpra(completed_n.completed, lambda q: q.analysis("p1"))
    for cpra, row in rows.items():
        by_variant = _by_cpra(completed_n.completed, lambda q, c=cpra: q.phewas(c))
        assert by_variant.keys() == {cpra}
        np.testing.assert_equal(by_variant[cpra], row)
    hits = _by_cpra(completed_n.completed, lambda q: q.top_hits(analysis_id="p1"))
    assert any(not np.isnan(hit["r2_pred"]) for hit in hits.values())  # an imputed hit
    for cpra, hit in hits.items():
        np.testing.assert_equal(hit, rows[cpra])
    # The tier's own copy, read as stored: a query may take a score from the CSR.
    csr = _stored_codes(completed_n.completed / "data.zarr" / "ragged")
    tiered = 0
    for name, tier in _tiers(completed_n.completed):
        assert "r2_pred" in tier, name
        held = zip(
            tier["analysis_index"][...], tier["variant_index"][...], tier["r2_pred"][...],
            strict=True,
        )
        for ai, vi, code in held:
            assert code == csr[int(ai), int(vi)], (name, ai, vi)
            tiered += code != 255
    assert tiered, "fixture: a tier holds an imputed hit"

    # The CLI prints what the reader answers (spec §19): each row's `r2_pred` and
    # `effective_n` under `--format json`, `null` where the row is not imputed.
    from typer.testing import CliRunner

    from opengwasdb.cli.main import app

    for command, args, answered in [
        ("query-analysis", ("p1",), rows),
        ("query-top-hits", (), hits),  # p1 is the release's one Analysis
    ]:
        printed = CliRunner().invoke(
            app, [command, str(completed_n.completed), *args, "--format", "json"]
        )
        assert printed.exit_code == 0, (printed.output, printed.exception)
        json_rows = {row["cpra"]: row for row in json.loads(printed.stdout)}
        assert json_rows.keys() == answered.keys(), command
        for cpra, row in json_rows.items():
            for key in ("r2_pred", "effective_n"):
                want = answered[cpra][key]
                assert row[key] == (None if np.isnan(want) else want), (command, cpra, key)
        assert any(row["r2_pred"] is not None for row in json_rows.values()), command
        # The TSV adds both just before association_status, after `n` (one rule for the
        # optional columns, spec §19), `.` where the row is not imputed.
        tsv = CliRunner().invoke(app, [command, str(completed_n.completed), *args])
        assert tsv.exit_code == 0, (tsv.output, tsv.exception)
        header, records = tsv_records(tsv.stdout)
        assert header[-5:] == ["eaf", "n", *SCORED_TSV_TAIL], (command, header)
        assert {row["cpra"] for row in records} == answered.keys(), command
        for row in records:
            for key in ("r2_pred", "effective_n"):
                want = float(answered[row["cpra"]][key])
                assert row[key] == ("." if np.isnan(want) else repr(want)), (command, key)


def _stored_codes(ragged: Path) -> dict[tuple[int, int], int]:
    """Each (Analysis, variant) cell's `r2_pred` code, as the CSR rows store it."""
    import zarr

    group = zarr.open_group(str(ragged), mode="r")
    offsets = np.asarray(group["offsets"][...])
    analysis = np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))
    cells = zip(analysis, group["variant_index"][...], group["r2_pred"][...], strict=True)
    return {(int(a), int(v)): int(c) for a, v, c in cells}


def _tiers(store: Path) -> list[tuple[str, Any]]:
    """Each Top-Hit tier group, by name."""
    import zarr

    root = zarr.open_group(str(store / "data.zarr" / "top_hits"), mode="r")
    return sorted(root.groups())


def test_validate_rejects_an_imputed_row_holding_a_sample_size(
    completed_n: _CompletedN, tmp_path: Path
) -> None:
    """An imputed row holds the missing code (spec §15.1): a size there would read as its N."""
    import shutil

    from opengwasdb.encoding.r2_pred import R2_NONE
    from opengwasdb.store import arrays as store_arrays

    store = Path(shutil.copytree(completed_n.completed, tmp_path / "corrupt"))
    ragged = store_arrays.open_group_for_write(store / "data.zarr", "a")["ragged"]
    at = int(np.flatnonzero(np.asarray(ragged["r2_pred"][...]) != R2_NONE)[0])
    # One Analysis: its CSR rows and the by-variant copy are in the same (variant) order, so
    # both orders are given the same size and still agree; only this rule can see it.
    for group in (ragged, ragged["by_variant"]):
        codes = np.asarray(group["n"][...])
        assert codes[at] == N_MISSING  # what the writer stored there
        codes[at] = 4000
        group["n"][...] = codes

    from opengwasdb.validation.validate import validate_store

    result = validate_store(store, byte_genome=completed_n.genome, dbsnp=completed_n.dbsnp)
    assert result.failed() == {"sample_size.imputed_missing"}
    assert [f.message for f in result.of("sample_size.imputed_missing")] == [
        f"data.zarr/ragged/n holds a sample size at 1 imputed row(s), which hold the missing "
        f"code {N_MISSING}: an imputed row has no N of its own (first at flat position {at}; "
        "spec §15.1)"
    ]



def test_the_observed_view_check_holds_each_observed_rows_n_to_the_source(
    completed_n: _CompletedN, tmp_path: Path
) -> None:
    """§15.1: an observed row keeps its source N exactly. A completion that changed one, in
    both CSR orders so that they still agree, fails `check-observed-view` by `n_mismatch`."""
    import shutil

    from opengwasdb.store import arrays as store_arrays
    from opengwasdb.validation.observed_view import check_observed_view

    def verdict(target: Path) -> dict:
        return check_observed_view(
            completed_n.source, target, seed=2, n_random=10, ld_panel=completed_n.panel
        ).record

    clean = verdict(completed_n.completed)
    assert clean["passed"] and clean["totals"]["n_mismatch"] == 0
    assert "n_mismatch" in clean["failing_counters"]

    store = Path(shutil.copytree(completed_n.completed, tmp_path / "changed-n"))
    ragged = store_arrays.open_group_for_write(store / "data.zarr", "a")["ragged"]
    for group in (ragged, ragged["by_variant"]):  # one Analysis: both orders alike
        codes = np.asarray(group["n"][...])
        assert (codes == 1000).sum() == 1, "fixture: rs1, the one observed row at n = 1,000"
        codes[codes == 1000] = 2000
        group["n"][...] = codes
    changed = verdict(store)
    assert not changed["passed"]
    assert changed["totals"]["n_mismatch"] == 1
    assert changed["failures"] == ["n_mismatch"]


def test_the_cli_builds_the_plane_and_query_output_shows_n(tmp_path: Path) -> None:
    from typer.testing import CliRunner

    from opengwasdb.cli.main import app

    runner = CliRunner()
    out = tmp_path / "cli.opengwasdb"
    built = runner.invoke(
        app,
        [
            "build-ragged-besd", str(_fixture(tmp_path / "fixture")), str(out),
            "--association-coverage", "cis",
            "--admission-record", str(tmp_path / "admission"),
            "--store-id", "cli", "--release-id", "v1",
            "--sample-size-table", str(_table(tmp_path)),
        ],
    )
    assert built.exit_code == 0, built.output
    queried = runner.invoke(app, ["query-analysis", str(out), P1])
    assert queried.exit_code == 0, queried.output
    lines = [line.split("\t") for line in queried.output.strip().splitlines()]
    header = lines[0]
    assert header[-3:] == ["eaf", "n", "association_status"]
    n_by_alid = {row[header.index("alid")]: row[header.index("n")] for row in lines[1:]}
    assert n_by_alid == {"1:1000000:A:G": "1000", "1:1100000:C:T": ".", "1:1200000:A:C": "1200"}
    described = runner.invoke(app, ["info", str(out)])
    assert described.exit_code == 0, described.output
    assert ", n=uint32" in described.output


def test_the_cli_stores_the_esi_frequency_only_with_its_flag(tmp_path: Path) -> None:
    from typer.testing import CliRunner

    from opengwasdb.cli.main import app

    prefix = _frequency_fixture(tmp_path / "freq-fixture")
    reference = _reference(tmp_path)
    base = [
        "build-ragged-besd", str(prefix), "--association-coverage", "cis",
        "--admission-record", str(tmp_path / "admission"),
        "--store-id", "cli", "--release-id", "v1",
    ]
    runner = CliRunner()
    stored = runner.invoke(
        app,
        [*base[:2], str(tmp_path / "eaf.opengwasdb"), *base[2:], "--store-esi-eaf",
         "--eaf-reference", str(reference)],
    )
    assert stored.exit_code == 0, stored.output
    plan = json.loads((tmp_path / "eaf.opengwasdb" / "manifest.json").read_text())["encoding"]
    assert plan["eaf"]["kind"] != "absent"
    refused = runner.invoke(
        app, [*base[:2], str(tmp_path / "ref.opengwasdb"), *base[2:], "--eaf-reference",
              str(reference)],
    )
    assert refused.exit_code != 0
    assert "only with store_esi_eaf" in str(refused.exception)
    assert not (tmp_path / "ref.opengwasdb").exists()
