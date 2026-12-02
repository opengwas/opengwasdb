"""Residual-coded `eaf` end to end, on the layouts that store it (#116, ADR 0036).

ADR 0037 §2 and §4 are about stores, not arithmetic: a frequency put in by a
builder has to come back out of a query to within half a step of the range the
store declares, the ones the coding cannot express have to come back *exactly*,
and an Analysis that reported none has to come back as NaN rather than as a
residual of zero.

Every source reports its frequency for G, the allele that sorts second, so the
canonical ALID makes A the stored effect allele and the build has to flip the
frequency with `z` (the VCF's `AF` is the ALT allele's; the GWAS-SSF names G as
its effect allele). A store that did not would hold the frequency of the other
allele from the one the stored effect refers to -- a plausible, wrong number.

The fixtures are deliberately wider than a single cell: the encoding tree only
chooses the residual coding when the per-variant baseline amortises over enough
EAF-bearing cells, so a one-variant store is (correctly) left in `float32` and
would prove nothing about the codec.
"""

from __future__ import annotations

import gzip
import io
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import zarr
from store_assertions import replace_exception_table

from opengwasdb.completion.ld_panel import PanelSource
from opengwasdb.completion.options import CompletionOptions
from opengwasdb.layouts.dense.build_vcf import build_dense_from_vcf_manifest
from opengwasdb.layouts.dense.complete import complete_dense_store
from opengwasdb.layouts.hybrid.build import build_hybrid_from_vcf_manifest
from opengwasdb.layouts.hybrid.complete import (
    HybridCompletionError,
    _dense_completion_provenance,
    complete_hybrid_store,
)
from opengwasdb.model.enums import EafScope
from opengwasdb.query import query_store
from opengwasdb.repair import repair_eaf_chunks
from opengwasdb.store.open import open_store
from opengwasdb.store_reader.analyses import read_analyses
from opengwasdb.store_reader.encoding.codec import (
    EAF_BASELINE,
    EAF_EXCEPTION_INDEX,
    EAF_EXCEPTION_VALUE,
    EAF_REFERENCE,
)
from opengwasdb.store_reader.hybrid import dense_component_path
from opengwasdb.validation import validate_store
from tests.ssf_builds import build_ragged_from_ssf

# Eight variants across four Analyses. The frequencies agree closely between
# Analyses -- which is what makes an 8-bit residual work at all -- except at
# 1:600, where one Analysis is three orders of magnitude away and lands in the
# exception table, and 1:700, where one is monomorphic and so reports no
# frequency at all.
_POSITIONS = [100, 200, 300, 400, 500, 600, 700, 800]
_BASE_EAF = [0.05, 0.12, 0.30, 0.47, 0.62, 0.008, 0.21, 0.91]
_ANALYSES = ["a1", "a2", "a3", "a4"]

#: The panel's frequency at the one variant no Analysis observed. Distinct from
#: every stored frequency, so "the imputed cell read the panel" and "the
#: imputed cell read a neighbour" cannot be confused.
PANEL_ONLY_EAF = 0.4

#: Per Analysis, `{position: stored effect-allele (A) frequency}`. The sources
#: report `1 - ` these for G.
_EAF: dict[str, dict[int, float]] = {}
for _col, _analysis in enumerate(_ANALYSES):
    _EAF[_analysis] = {
        pos: round(base * (1.0 + 0.01 * (_col - 1)), 6)
        for pos, base in zip(_POSITIONS, _BASE_EAF, strict=True)
    }
# a3 disagrees wildly at 1:600 -- a founder-effect-sized difference, far
# outside any candidate range, so it must be stored exactly.
_EAF["a3"][600] = 0.85
# a4 is monomorphic at 1:700. `parse_af` reads exactly 0 or 1 as *missing*
# (stores #176), so this cell reaches no builder at all and reads back as NaN
# rather than as a zero confusable with MAF zero.
_EAF["a4"][700] = 0.0
# a2 reports no frequency at 1:300, which must read back as NaN and not as a
# residual of zero.
_EAF["a2"][300] = float("nan")

_VCF_HEADER = (
    "##fileformat=VCFv4.2\n"
    '##FILTER=<ID=PASS,Description="All filters passed">\n'
    '##FORMAT=<ID=ES,Number=A,Type=Float,Description="Effect size">\n'
    '##FORMAT=<ID=SE,Number=A,Type=Float,Description="Standard error">\n'
    '##FORMAT=<ID=EZ,Number=A,Type=Float,Description="Z-score">\n'
    '##FORMAT=<ID=AF,Number=A,Type=Float,Description="Allele frequency">\n'
    "##SAMPLE=<ID={sample},StudyType=Continuous>\n"
    "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t{sample}\n"
)


def _z_for(analysis: str, position: int) -> float:
    """A distinct, ordinary z for every cell, so nothing collides by accident."""
    return round(0.5 + 0.1 * _ANALYSES.index(analysis) + 0.001 * position, 4)


def _vcf(tmp_path: Path, analysis: str) -> Path:
    path = tmp_path / f"{analysis}.vcf"
    lines = [_VCF_HEADER.format(sample=analysis.upper())]
    for pos in _POSITIONS:
        eaf = _EAF[analysis][pos]
        if np.isnan(eaf):
            lines.append(f"1\t{pos}\t.\tA\tG\t.\tPASS\t.\tES:SE\t0.6:0.3\n")
        else:
            z = _z_for(analysis, pos)
            lines.append(
                f"1\t{pos}\t.\tA\tG\t.\tPASS\t.\tES:SE:AF\t{z * 0.3:.6f}:0.3:{1 - eaf:.6f}\n"
            )
    path.write_text("".join(lines), encoding="utf-8")
    return path


def _vcf_manifest(tmp_path: Path) -> Path:
    path = tmp_path / "manifest.tsv"
    rows = [
        "trait_id\tfile_path\ttrait_name\tn\tstored_effect_scale\toriginal_sd_method"
        "\tsource_assembly"
    ]
    for analysis in _ANALYSES:
        rows.append(
            f"{analysis}\t{_vcf(tmp_path, analysis)}\t{analysis}\t10000\tsd"
            "\tdeclared_standardised\thg38"
        )
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


def _write_ssf_sources(filtered: Path, manifest: Path, *, frequencies: bool) -> Path:
    """One GWAS-SSF file per Analysis under ``filtered``, and the manifest naming them.

    With ``frequencies``, each reports its `_EAF` frequencies for G, the allele
    that sorts second, so the build must flip them (and `beta`) to A. Without,
    the effect allele is A and the frequency column is empty.
    """
    filtered.mkdir()
    manifest_rows = ["analysis_index\tanalysis_id\tfiltered_file\tn\tsource_genome_build"]
    for index, analysis in enumerate(_ANALYSES):
        with gzip.open(filtered / f"{analysis}.tsv.gz", "wt", encoding="utf-8") as fh:
            fh.write(
                "chromosome\tbase_pair_location\teffect_allele\tother_allele\t"
                "beta\tstandard_error\teffect_allele_frequency\n"
            )
            for pos in _POSITIONS:
                beta = _z_for(analysis, pos) * 0.3
                if not frequencies:
                    fh.write(f"1\t{pos}\tA\tG\t{beta:.6f}\t0.3\t\n")
                    continue
                eaf = _EAF[analysis][pos]
                reported = "" if np.isnan(eaf) else f"{1 - eaf:.6f}"
                fh.write(f"1\t{pos}\tG\tA\t{-beta:.6f}\t0.3\t{reported}\n")
        manifest_rows.append(f"{index}\t{analysis}\t{analysis}.tsv.gz\t10000\tGRCh38")
    manifest.write_text("\n".join(manifest_rows) + "\n", encoding="utf-8")
    return manifest


def _copy_store(seed: Path, directory: Path) -> Path:
    out = directory / seed.name
    shutil.copytree(seed, out)
    return out


@pytest.fixture(scope="module")
def _dense_store_seed(tmp_path_factory: pytest.TempPathFactory) -> Path:
    seed_path = tmp_path_factory.mktemp("eaf-dense-store")
    out = seed_path / "dense.opengwasdb"
    build_dense_from_vcf_manifest(
        _vcf_manifest(seed_path), out, store_id="eafenc", release_id="v1",
        allow_unverified_eaf=True,
    )
    return out


@pytest.fixture
def dense_store(tmp_path: Path, _dense_store_seed: Path) -> Path:
    return _copy_store(_dense_store_seed, tmp_path)


@pytest.fixture(scope="module")
def _ragged_store_seed(tmp_path_factory: pytest.TempPathFactory) -> Path:
    seed_path = tmp_path_factory.mktemp("eaf-ragged-store")
    filtered = seed_path / "ssf"
    manifest = _write_ssf_sources(filtered, seed_path / "ssf_manifest.tsv", frequencies=True)
    out = seed_path / "ragged.opengwasdb"
    build_ragged_from_ssf(
        manifest, filtered, out, store_id="eafenc", release_id="v1", allow_unverified_eaf=True,
        association_coverage="cis_and_signals",
    )
    return out


#: The panel the Hybrid fixture is built against: half the fixture's variants
#: sit on it (Dense Component), half do not (Ragged Overflow).
_ON_PANEL = _POSITIONS[:4]


@pytest.fixture(scope="module")
def _hybrid_store_seed(tmp_path_factory: pytest.TempPathFactory) -> Path:
    seed_path = tmp_path_factory.mktemp("eaf-hybrid-store")
    panel = seed_path / "panel.txt"
    panel.write_text(
        "\n".join(f"1:{pos}:A:G" for pos in _ON_PANEL) + "\n", encoding="utf-8"
    )
    out = seed_path / "hybrid.opengwasdb"
    build_hybrid_from_vcf_manifest(
        _vcf_manifest(seed_path), out, reference_panel=panel,
        store_id="eafenc", release_id="v1", allow_unverified_eaf=True,
    )
    return out


def _observed(store: Path) -> dict[tuple[int, str], float]:
    """`{(position, analysis_id): decoded eaf}` over the whole store."""
    with query_store(store) as query:
        variants = query.variants_table()
        analyses = query.analyses_table()
        out: dict[tuple[int, str], float] = {}
        for analysis in analyses.values():
            analysis_id = str(analysis["analysis_id"])
            result = query.analysis(analysis_id)
            for vi, eaf in zip(result["variant_index"], result["eaf"], strict=True):
                out[(int(variants[int(vi)]["position"]), analysis_id)] = float(eaf)
    return out


# ── The plan a real build settles on, and what it gives back ────────────────


@pytest.mark.parametrize("layout", ["dense", "ragged"])
def test_a_build_with_frequencies_writes_the_residual_coding_it_declares(
    layout: str, request: pytest.FixtureRequest
):
    """The fixture reaches the codec: an `int8` plane, a baseline and an
    exception table (written even when empty, ADR 0037 §1), under a plan that
    `analyses.tsv` agrees with."""
    store = request.getfixturevalue(f"_{layout}_store_seed")
    manifest = json.loads((store / "manifest.json").read_text())
    assert manifest["encoding"]["eaf"]["kind"] == "int8_residual"
    assert manifest["encoding"]["eaf"]["residual_range"] in (0.5, 1.0, 2.0)
    assert manifest["format_version"] == "0.3.0"
    root = zarr.open_group(str(store / "data.zarr"), mode="r")
    group = root["ragged"] if layout == "ragged" else root
    assert str(group["eaf"].dtype) == "int8"
    assert group[EAF_BASELINE].shape[0] == len(_POSITIONS)
    assert group[EAF_EXCEPTION_INDEX].shape[0] >= 1  # a3 at 1:600
    assert EAF_EXCEPTION_VALUE in group
    for row in read_analyses(store / "analyses.tsv").rows:
        assert row["eaf_scope"] == EafScope.ASSOCIATION.value


@pytest.mark.parametrize("layout", ["dense", "ragged", "hybrid"])
def test_every_frequency_reads_back_for_the_stored_effect_allele(
    layout: str, request: pytest.FixtureRequest
):
    """Each unclipped frequency within half a step, oriented to A; the clipped
    one exactly; the absent and monomorphic ones as NaN, not zero. The Hybrid
    holds half of them in each component."""
    store = request.getfixturevalue(f"_{layout}_store_seed")
    tolerance = open_store(store).manifest.encoding.eaf.worst_case_relative_error
    observed = _observed(store)
    checked = 0
    for analysis in _ANALYSES:
        for pos in _POSITIONS:
            expected = _EAF[analysis][pos]
            if np.isnan(expected) or expected in (0.0, 1.0):
                continue
            if analysis == "a3" and pos == 600:  # the exception cell
                continue
            got = observed[(pos, analysis)]
            worst = max(
                abs(got - expected) / expected, abs(got - expected) / (1.0 - expected)
            )
            assert worst <= tolerance * 1.05, (analysis, pos, got, expected)
            checked += 1
    assert checked == 29  # the fixture really does exercise the codec
    # a3 is 100x from the baseline at 1:600: clipping it to the range is the
    # founder-effect error ADR 0037 §2 rules out.
    assert observed[(600, "a3")] == pytest.approx(0.85, abs=1e-6)
    assert np.isnan(observed[(700, "a4")])
    assert np.isnan(observed[(300, "a2")])
    assert observed[(300, "a1")] == pytest.approx(_EAF["a1"][300], rel=1e-2)


def make_store_needing_eaf_repair(tmp_path: Path) -> Path:
    """A Dense release whose `eaf_baseline` is one whole-length chunk.

    Releases built before the EAF chunking fix look like this, and
    `repair_eaf_chunks` must rechunk the array to the variant axis's chunk (8 -> 3).
    """
    out = tmp_path / "repair-dense.opengwasdb"
    build_dense_from_vcf_manifest(
        _vcf_manifest(tmp_path), out, store_id="eafenc", release_id="v1",
        chunk_shape=(3, 2), allow_unverified_eaf=True,
    )
    root = open_store(out).arrays(mode="r+")
    baseline = root[EAF_BASELINE][:]
    compressor = root[EAF_BASELINE].compressors[0]
    del root[EAF_BASELINE]
    root.create_array(
        EAF_BASELINE, data=np.asarray(baseline, dtype="float32"), chunks=(len(baseline),),
        compressors=compressor,
    )
    return out


def test_existing_store_can_be_repaired_without_changing_values(
    tmp_path: Path,
):
    out = make_store_needing_eaf_repair(tmp_path)
    before = _observed(out)
    manifest_before = (out / "manifest.json").read_bytes()

    invalid = validate_store(out)
    assert not invalid.ok
    assert any("variant/read axis" in error for error in invalid.errors)

    repaired = repair_eaf_chunks(out)
    assert [(item.old_chunk, item.new_chunk) for item in repaired] == [(8, 3)]
    assert (out / "manifest.json").read_bytes() == manifest_before
    assert validate_store(out).ok
    after = _observed(out)
    assert before.keys() == after.keys()
    for key in before:
        np.testing.assert_equal(after[key], before[key])


# ── What a store must not be able to say ────────────────────────────────────


def test_a_residual_plane_with_no_baseline_is_rejected(dense_store: Path):
    """An `int8` residual plane is meaningless without its baseline -- and
    "meaningless" must not decode to a plausible frequency."""
    root = zarr.open_group(str(dense_store / "data.zarr"), mode="a", zarr_format=3)
    del root[EAF_BASELINE]

    result = validate_store(dense_store)
    assert result.failed() == {"encoding.eaf"}, result.errors
    assert any(EAF_BASELINE in error for error in result.errors), result.errors


def test_a_plane_that_cannot_be_decoded_is_skipped_by_the_range_rule(
    tmp_path: Path, _hybrid_store_seed: Path
):
    """An Overflow whose exception table lost a cell fails that table's rule, and
    an undecodable plane has no frequencies to range-check, and none passed.

    The lost value is the frequency furthest from its baseline -- the rare
    variant a user is filtering on. The range rule is skipped behind the
    exception-table rule, which says which cell cannot be decoded and why;
    selected alone, it reports the plane itself.
    """
    hybrid_store = _copy_store(_hybrid_store_seed, tmp_path)
    overflow = zarr.open_group(str(hybrid_store / "data.zarr" / "ragged"), mode="a")
    assert overflow[EAF_EXCEPTION_INDEX].shape[0] >= 1, "the Overflow must hold an exception"
    lost = int(overflow[EAF_EXCEPTION_INDEX][0])
    replace_exception_table(overflow, EAF_EXCEPTION_INDEX, EAF_EXCEPTION_VALUE)

    result = validate_store(hybrid_store)

    assert result.failed() == {"side_tables.eaf_exceptions"}, result.errors
    assert [f.message for f in result.of("side_tables.eaf_exceptions")] == [
        "Ragged Overflow eaf: 1 eaf exception cell(s) have no entry in the eaf exception "
        f"table (first at flat position {lost})"
    ]
    assert result.skipped["associations.eaf_range"] == ("side_tables.eaf_exceptions",)

    alone = validate_store(hybrid_store, rules=["associations.eaf_range"])

    assert alone.failed() == {"associations.eaf_range"}, alone.errors
    assert [f.message for f in alone.of("associations.eaf_range")] == [
        "Ragged Overflow eaf cannot be decoded under the declared plan"
    ]


def test_a_store_whose_eaf_scope_contradicts_its_plan_is_rejected(dense_store: Path):
    """`eaf_scope` (per Analysis) and the plan (per store) describe the same
    fact at two granularities; their disagreement is the defect that got
    through review on #106."""
    manifest_path = dense_store / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["encoding"]["eaf"] = {"kind": "absent"}
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    result = validate_store(dense_store)
    assert not result.ok
    assert any("eaf_scope=association" in error for error in result.errors), result.errors


# ── Reference EAF for imputed cells (ADR 0037 §4) ───────────────────────────


def _ld_panel(tmp_path: Path) -> Path:
    """A one-block panel covering the store's variants plus one it lacks.

    The panel's frequencies deliberately differ from the store's: substituting
    them for an observed cell is the 3000x error ADR 0037 §4 exists to prevent,
    so the test can only tell the two apart if they disagree. `1:900:A:G` is on
    the panel and in no Analysis, which is what gives completion a cell to
    impute -- and therefore a cell whose frequency must come from the panel.
    """
    root = tmp_path / "ld"
    block_dir = root / "EUR" / "1"
    block_dir.mkdir(parents=True)
    panel = [(pos, min(base * 2.5, 0.97)) for pos, base in zip(_POSITIONS, _BASE_EAF, strict=True)]
    panel.append((900, PANEL_ONLY_EAF))
    rows = ["CHR\tSNP\tOA\tEA\tEAF\tBP"]
    for pos, eaf in panel:
        rows.append(f"1\t1:{pos}_A_G\tG\tA\t{eaf:.6f}\t{pos}")
    (block_dir / "block1.tsv").write_text("\n".join(rows) + "\n", encoding="utf-8")

    # A positive-definite LD matrix over the block, so completion has something
    # to impute from -- without it the block is skipped and the test could not
    # fail (CONTRIBUTING: a test that cannot fail is worse than no test).
    n = len(panel)
    rng = np.random.default_rng(0)
    a = rng.standard_normal((n, n))
    ld = a @ a.T + np.eye(n) * n * 0.1
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0) as gz:
        for row in ld:
            gz.write(("\t".join(f"{v:.6f}" for v in row) + "\n").encode())
    (block_dir / "block1.unphased.vcor1.gz").write_bytes(buf.getvalue())
    return root


def _complete_dense(source: Path, out: Path, panel: Path) -> Path:
    complete_dense_store(
        source, out, PanelSource(panel, ancestry="EUR"),
        CompletionOptions(min_cor=0.0, thresh=0.99),
    )
    return out


@pytest.fixture(scope="module")
def _completed_store_seed(
    tmp_path_factory: pytest.TempPathFactory, _dense_store_seed: Path
) -> Path:
    seed_path = tmp_path_factory.mktemp("eaf-completed-store")
    return _complete_dense(
        _dense_store_seed, seed_path / "dense-completed.opengwasdb", _ld_panel(seed_path)
    )


def test_imputed_cells_read_the_panel_frequency_and_observed_cells_their_own(
    _completed_store_seed: Path,
):
    """An imputed cell's EAF *is* the panel's, identical for every Analysis
    imputed at that variant; a cohort's own frequency is not the panel's, and
    an EAF-less observed cell stays NaN rather than borrowing one (ADR 0037 §4)."""
    store = _completed_store_seed
    assert json.loads((store / "manifest.json").read_text())["encoding"]["eaf"]["reference"]
    with query_store(store) as query:
        result = query.phewas("1:900:A:G")
    imputed = result["association_status"] == "imputed"
    assert imputed.any(), "the fixture imputed nothing, so this test could not fail"
    np.testing.assert_allclose(result["eaf"][imputed], PANEL_ONLY_EAF, atol=1e-6)

    observed = _observed(store)
    assert observed[(100, "a1")] == pytest.approx(_EAF["a1"][100], rel=1e-2)
    assert observed[(100, "a1")] != pytest.approx(min(_BASE_EAF[0] * 2.5, 0.97), rel=1e-3)
    assert np.isnan(observed[(300, "a2")])


def test_a_reference_array_the_plan_does_not_declare_is_rejected(
    tmp_path: Path, _completed_store_seed: Path
):
    completed_store = _copy_store(_completed_store_seed, tmp_path)
    manifest_path = completed_store / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["encoding"]["eaf"].pop("reference")
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    result = validate_store(completed_store)
    assert result.failed() == {"encoding.eaf"}, result.errors
    assert any(EAF_REFERENCE in error for error in result.errors), result.errors


# ── A release with no frequencies of its own (issue #113) ───────────────────


def _vcf_without_frequencies(tmp_path: Path, analysis: str) -> Path:
    """The same Analysis, with no `AF` field on any record."""
    path = tmp_path / f"{analysis}-nofreq.vcf"
    lines = [_VCF_HEADER.format(sample=analysis.upper())]
    for pos in _POSITIONS:
        z = _z_for(analysis, pos)
        lines.append(f"1\t{pos}\t.\tA\tG\t.\tPASS\t.\tES:SE\t{z * 0.3:.6f}:0.3\n")
    path.write_text("".join(lines), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def _store_with_no_frequencies_seed(tmp_path_factory: pytest.TempPathFactory) -> Path:
    seed_path = tmp_path_factory.mktemp("eaf-no-frequency-store")
    manifest_path = seed_path / "nofreq-manifest.tsv"
    rows = [
        "trait_id\tfile_path\ttrait_name\tn\tstored_effect_scale\toriginal_sd_method"
        "\tsource_assembly"
    ]
    for analysis in _ANALYSES:
        rows.append(
            f"{analysis}\t{_vcf_without_frequencies(seed_path, analysis)}\t{analysis}"
            "\t10000\tsd\tdeclared_standardised\thg38"
        )
    manifest_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    out = seed_path / "nofreq.opengwasdb"
    build_dense_from_vcf_manifest(
        manifest_path, out, store_id="nofreq", release_id="v1", allow_unverified_eaf=True
    )
    return out


def test_completing_a_source_with_no_frequencies_carries_panel_eaf_and_stamps_its_scope(
    tmp_path: Path, _store_with_no_frequencies_seed: Path
):
    """Issue #113's whole point: the release has no `eaf` plane to put anything
    in, and its imputed cells still have a frequency -- the panel's. `eaf_scope`
    follows what the release holds, so an Analysis that gained imputed cells
    declares `association` though its source reported none (#106's defect,
    declared metadata disagreeing with the arrays, in a new place)."""
    source = _store_with_no_frequencies_seed
    plan = json.loads((source / "manifest.json").read_text())["encoding"]["eaf"]
    assert plan["kind"] == "absent" and "reference" not in plan, "the source holds frequencies"

    store = _complete_dense(source, tmp_path / "nofreq-completed.opengwasdb", _ld_panel(tmp_path))
    plan = json.loads((store / "manifest.json").read_text())["encoding"]["eaf"]
    assert (plan["kind"], plan["reference"]) == ("absent", True), plan
    assert "eaf" not in zarr.open_group(str(store / "data.zarr"), mode="r")
    with query_store(store) as query:
        result = query.phewas("1:900:A:G")
    imputed = result["association_status"] == "imputed"
    assert imputed.any(), "the fixture imputed nothing, so this test could not fail"
    np.testing.assert_allclose(result["eaf"][imputed], PANEL_ONLY_EAF, atol=1e-6)

    scopes = {row["eaf_scope"] for row in read_analyses(store / "analyses.tsv").rows}
    assert EafScope.ASSOCIATION.value in scopes, scopes


def _panel_without_frequencies(tmp_path: Path) -> Path:
    """The same LD panel with its `EAF` column removed.

    `completion.ld_panel` has always read a missing panel frequency as NaN, so
    a panel without one is a panel this pipeline supports (issue #113) -- not
    an error, and not a reason to refuse to complete a store.
    """
    root = _ld_panel(tmp_path)
    block = root / "EUR" / "1" / "block1.tsv"
    lines = block.read_text(encoding="utf-8").splitlines()
    header = lines[0].split("\t")
    keep = [i for i, name in enumerate(header) if name != "EAF"]
    block.write_text(
        "\n".join("\t".join(line.split("\t")[i] for i in keep) for line in lines) + "\n",
        encoding="utf-8",
    )
    return root


def test_a_panel_with_no_eaf_column_completes_and_keeps_the_stores_own_frequencies(
    tmp_path: Path, _dense_store_seed: Path
):
    """Such a panel completes; it does not fail the run.

    Nothing is imputed against it, because the imputed `se` is scaled by the
    panel's heterozygosity and there is none (`completion/impute.py`, and a
    non-finite `se` is skipped in `completion/block.py`). That is deliberate --
    an `se` derived from a substituted heterozygosity is a fabricated one --
    and the spec says so (§6a), so "no imputed frequency" here is "no imputed
    cell", not a frequency dropped. What is under test is that asking the panel
    for reference EAF does not turn a supported panel into a failed completion,
    taking the store's *own* frequencies down with it.
    """
    out = _complete_dense(
        _dense_store_seed, tmp_path / "nofreq-panel-completed.opengwasdb",
        _panel_without_frequencies(tmp_path),
    )
    manifest = json.loads((out / "manifest.json").read_text())
    assert "reference" not in manifest["encoding"]["eaf"]
    assert EAF_REFERENCE not in zarr.open_group(str(out / "data.zarr"), mode="r")
    assert validate_store(out).ok, validate_store(out).errors

    observed = _observed(out)
    assert observed[(100, "a1")] == pytest.approx(_EAF["a1"][100], rel=1e-2)
    with query_store(out) as query:
        result = query.phewas("1:900:A:G")
    assert np.all(np.isnan(result["eaf"])), "no panel frequency, no imputed frequency"


# ── Hybrid: two components, two variant axes, one plan ──────────────────────
#
# The trap issue #119 named for this change: `dense/` is panel-sized and the
# shared table is the union, so a baseline written against the wrong axis
# returns frequencies that are wrong and plausible -- the same shape as the
# crossover bug in #99 and the EAF bug found in review of #106.


def test_hybrid_components_share_one_plan_and_size_their_own_baselines(
    _hybrid_store_seed: Path,
):
    hybrid_store = _hybrid_store_seed
    hybrid = json.loads((hybrid_store / "manifest.json").read_text())
    dense = json.loads((dense_component_path(hybrid_store) / "manifest.json").read_text())
    assert hybrid["encoding"]["eaf"] == dense["encoding"]["eaf"]
    assert hybrid["encoding"]["eaf"]["kind"] == "int8_residual"

    root = zarr.open_group(str(hybrid_store / "data.zarr"), mode="r")
    dense_root = zarr.open_group(str(dense_component_path(hybrid_store) / "data.zarr"), mode="r")
    # The Dense Component's baseline is panel-sized; the Ragged Overflow's
    # covers the shared union. They are different lengths, and a component
    # holding the other's would decode to plausible nonsense.
    assert dense_root[EAF_BASELINE].shape[0] == len(_ON_PANEL)
    assert root["ragged"][EAF_BASELINE].shape[0] == len(_POSITIONS)


def test_hybrid_validates_against_its_declared_plan(_hybrid_store_seed: Path):
    result = validate_store(_hybrid_store_seed)
    assert result.ok, result.errors


@pytest.fixture(scope="module")
def _completed_hybrid_seed(
    tmp_path_factory: pytest.TempPathFactory, _hybrid_store_seed: Path
) -> Path:
    seed_path = tmp_path_factory.mktemp("eaf-completed-hybrid")
    out = seed_path / "hybrid-completed.opengwasdb"
    complete_hybrid_store(
        _hybrid_store_seed, out, PanelSource(_ld_panel(seed_path), ancestry="EUR"),
        CompletionOptions(min_cor=0.0, thresh=0.99),
    )
    return out


#: Each way a completed Dense Component's manifest can fail to name its panel.
_UNNAMED_PANELS = [
    (lambda m: m["provenance"].pop("completion"), "records no completion provenance"),
    (lambda m: m["provenance"]["completion"].pop("ld_panel_id"), "without ld_panel_id"),
    (lambda m: m["provenance"]["completion"].update(ancestry=None), "without ancestry"),
]


def test_a_hybrid_refuses_to_write_a_manifest_that_names_no_panel(
    tmp_path: Path, _completed_hybrid_seed: Path
):
    """The copy-up fails the completion; it does not write nulls and warn.

    A completed Hybrid manifest with a null `ld_panel_id` is not a smaller
    answer than one naming the panel -- it is a release that cannot say where
    the frequencies on its imputed cells came from, and nothing downstream
    reads it strictly enough to notice (CONTRIBUTING.md, "fail loudly over
    degrading quietly"; #116's one-panel constraint).
    """
    out = _copy_store(_completed_hybrid_seed, tmp_path)
    # Fixture meaningfulness: it reads cleanly before the mutation.
    assert _dense_completion_provenance(out)["ld_panel_id"]

    component_manifest = dense_component_path(out) / "manifest.json"
    pristine = component_manifest.read_text()
    for mutate, expected in _UNNAMED_PANELS:
        manifest = json.loads(pristine)
        mutate(manifest)
        component_manifest.write_text(json.dumps(manifest))
        with pytest.raises(HybridCompletionError, match=expected):
            _dense_completion_provenance(out)


def test_a_root_and_component_that_name_two_panels_fail_validation(
    tmp_path: Path, _completed_hybrid_seed: Path
):
    """A Hybrid completion records the panel its Dense Component read (#327),
    and one completed release names one panel."""
    out = _copy_store(_completed_hybrid_seed, tmp_path)
    assert not [e for e in validate_store(out).errors if "ld_panel" in e]
    path = dense_component_path(out) / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["provenance"]["completion"]["ld_panel_id"] = "other"
    manifest["provenance"]["completion"]["ld_panel_id_source"] = "caller"
    path.write_text(json.dumps(manifest))
    errors = [e for e in validate_store(out).errors if "ld_panel" in e]
    assert any("one panel per completed release" in e for e in errors), errors
