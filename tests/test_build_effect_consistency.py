"""Every build checks each stored z against its source's own p-value (#510, ADR 0069).

OGS-00032 and OGS-00033 published eleven Analyses whose z was wrong by a scale:
the check existed, but only in the resolver, and their Resolution Records were
written by an engine older than it. So each builder now runs the check itself,
beside its EAF orientation check, with that check's shape: an Analysis whose
effect contradicts its p-value refuses the build, naming it and the reason; every
other Analysis is stamped `passed` or `skipped` with its reason in `analyses.tsv`.

The sources are built here from known z, so the verdict each must reach comes
from how the file was made: `beta = z * se` and `p = 2 * sf(|z|)` agree, and
writing `exp(beta)` into `beta` (an odds ratio, GCST002047's defect) does not.
"""

from __future__ import annotations

import gzip
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from opengwasdb.build.effect_consistency import (
    EffectConsistencyError,
)
from opengwasdb.layouts.dense.build_vcf import build_dense_from_vcf_manifest
from opengwasdb.layouts.hybrid.build import build_hybrid_from_vcf_manifest
from opengwasdb.model.analyses import (
    EFFECT_CONSISTENCY_COLUMNS,
    AnalysesTable,
    write_analyses,
    write_analysis_columns,
)
from opengwasdb.model.enums import StoredEffectScale
from opengwasdb.store_reader.analyses import read_analyses
from opengwasdb.validation.rule import Severity, ValidationResult
from opengwasdb.validation.validate import validate_store
from tests.ssf_builds import build_ragged_from_ssf

N_ROWS = 120
_SE = 0.05
#: |z| from 0.5 to 12, both signs: source p-values from ~0.6 down to ~1e-33.
_Z = np.concatenate([np.linspace(0.5, 12.0, N_ROWS // 2), -np.linspace(0.6, 11.0, N_ROWS // 2)])
_SSF = "opengwasdb.gwas-ssf"


def _ssf(path: Path, *, odds_ratio_in_beta: bool = False, with_p: bool = True) -> Path:
    """One GWAS-SSF source at 1:1000.. A/C (A1 = A, so no row is flipped)."""
    beta = _Z * _SE
    shown = np.exp(beta) if odds_ratio_in_beta else beta
    p = 2.0 * stats.norm.sf(np.abs(_Z))
    columns = ["chromosome", "base_pair_location", "effect_allele", "other_allele",
               "beta", "standard_error", "effect_allele_frequency"]
    if with_p:
        columns.append("p_value")
    lines = ["\t".join(columns)]
    for i in range(N_ROWS):
        row = ["1", str(1000 + i), "A", "C", f"{shown[i]:.10g}", f"{_SE:.10g}", "0.3"]
        if with_p:
            row.append(f"{p[i]:.6g}")
        lines.append("\t".join(row))
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return path


def _sources(tmp_path: Path, **kinds: dict[str, bool]) -> dict[str, Path]:
    return {name: _ssf(tmp_path / f"{name}.tsv.gz", **kind) for name, kind in kinds.items()}


def _hybrid_manifest(
    tmp_path: Path, sources: dict[str, Path], declared: dict[str, str] | None = None
) -> Path:
    header = ("trait_id\tfile_path\ttrait_name\tn\tstored_effect_scale\toriginal_sd_method"
              "\toriginal_sd\tsource_assembly\tsource_reader_capability")
    if declared is not None:
        header += "\tp_value_test"
    lines = [header]
    for name, path in sources.items():
        line = f"{name}\t{path}\t{name}\t1000\tsd\tdeclared_standardised\t\thg38\t{_SSF}"
        if declared is not None:
            line += f"\t{declared.get(name, '')}"
        lines.append(line)
    manifest = tmp_path / "manifest.tsv"
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return manifest


def _ragged_manifest(tmp_path: Path, sources: dict[str, Path]) -> Path:
    lines = ["analysis_index\tanalysis_id\tfiltered_file\tn\tsource_genome_build"]
    for index, (name, path) in enumerate(sources.items()):
        lines.append(f"{index}\t{name}\t{path}\t1000\tGRCh38")
    manifest = tmp_path / "ragged_manifest.tsv"
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return manifest


def _build(
    layout: str, tmp_path: Path, sources: dict[str, Path], declared: dict[str, str] | None = None
) -> Path:
    store = tmp_path / f"{layout}.opengwasdb"
    if layout == "ragged":
        build_ragged_from_ssf(
            _ragged_manifest(tmp_path, sources), tmp_path, store, store_id="ec",
            release_id="r1", association_coverage="cis_and_signals",
        )
        return store
    manifest = _hybrid_manifest(tmp_path, sources, declared)
    if layout == "dense":
        build_dense_from_vcf_manifest(manifest, store, store_id="ec", release_id="r1")
        return store
    panel = tmp_path / "panel.txt"
    panel.write_text("".join(f"1:{1000 + i}:A:C\n" for i in range(0, N_ROWS, 2)), "utf-8")
    build_hybrid_from_vcf_manifest(
        manifest, store, reference_panel=panel, store_id="ec", release_id="r1"
    )
    return store


def _rows(store: Path) -> dict[str, dict[str, str]]:
    return {row["analysis_id"]: row for row in read_analyses(store / "analyses.tsv").rows}


def test_the_fixture_odds_ratio_source_really_contradicts_its_p_values(tmp_path: Path):
    """The bad fixture is bad: its implied p and its reported p differ by orders of magnitude."""
    path = _ssf(tmp_path / "bad.tsv.gz", odds_ratio_in_beta=True)
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        rows = [line.rstrip("\n").split("\t") for line in fh][1:]
    z = np.array([float(r[4]) for r in rows]) / _SE
    reported = np.array([float(r[7]) for r in rows])
    implied = 2.0 * stats.norm.sf(np.abs(z))
    gap = np.abs(np.log10(np.maximum(implied, 1e-300)) - np.log10(reported))
    assert np.median(gap) > 10


@pytest.mark.parametrize("layout", ["ragged"])
def test_an_odds_ratio_in_beta_refuses_the_build_naming_it_and_the_reason(
    tmp_path: Path, layout: str
):
    sources = _sources(tmp_path, good1={}, bad={"odds_ratio_in_beta": True}, good2={})
    with pytest.raises(EffectConsistencyError) as refused:
        _build(layout, tmp_path, sources)
    message = str(refused.value)
    assert "bad: refused by median_abs_delta" in message
    assert "good1" not in message and "good2" not in message
    assert not (tmp_path / f"{layout}.opengwasdb").exists()


def _vcf(path: Path, *, odds_ratio_in_es: bool = False, with_lp: bool = True) -> Path:
    """One GWAS-VCF of the same rows as `_ssf`: ES, SE and, unless told not to, LP."""
    beta = _Z * _SE
    shown = np.exp(beta) if odds_ratio_in_es else beta
    lp = -np.log10(2.0 * stats.norm.sf(np.abs(_Z)))
    tags = ["ES", "SE", *(["LP"] if with_lp else [])]
    header = [
        "##fileformat=VCFv4.2",
        '##FORMAT=<ID=ES,Number=A,Type=Float,Description="Effect size">',
        '##FORMAT=<ID=SE,Number=A,Type=Float,Description="Standard error">',
        *(['##FORMAT=<ID=LP,Number=A,Type=Float,Description="-log10 p-value">'] if with_lp
          else []),
        "##SAMPLE=<ID=STUDY1,StudyType=Continuous>",
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tSTUDY1",
    ]
    records = []
    for i in range(N_ROWS):
        values = [f"{shown[i]:.10g}", f"{_SE:.10g}", *([f"{lp[i]:.6g}"] if with_lp else [])]
        records.append(
            f"1\t{1000 + i}\t.\tC\tA\t.\tPASS\t.\t{':'.join(tags)}\t{':'.join(values)}"
        )
    path.write_text("\n".join([*header, *records]) + "\n", encoding="utf-8")
    return path


def _vcf_build(tmp_path: Path, **kinds: dict[str, bool]) -> Path:
    lines = ["trait_id\tfile_path\ttrait_name\tn\tstored_effect_scale\toriginal_sd_method"
             "\tsource_assembly"]
    for name, kind in kinds.items():
        vcf = _vcf(tmp_path / f"{name}.vcf", **kind)
        lines.append(f"{name}\t{vcf}\t{name}\t10000\tsd\tdeclared_standardised\thg38")
    manifest = tmp_path / "vcf_manifest.tsv"
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    store = tmp_path / "dense.opengwasdb"
    build_dense_from_vcf_manifest(manifest, store, store_id="ec", release_id="r1")
    return store


def test_the_fixture_vcf_lp_is_its_rows_own_p(tmp_path: Path):
    """The VCF fixture's LP is -log10 of the p its ES/SE imply, and the odds-ratio one's is
    not: the verdicts below come from how the files were made."""
    for odds_ratio, close in ((False, True), (True, False)):
        path = _vcf(tmp_path / f"or{odds_ratio}.vcf", odds_ratio_in_es=odds_ratio)
        cells = [line.split("\t")[9].split(":") for line in path.read_text().splitlines()
                 if not line.startswith("#")]
        z = np.array([float(c[0]) / float(c[1]) for c in cells])
        lp = np.array([float(c[2]) for c in cells])
        implied = -np.log10(np.maximum(2.0 * stats.norm.sf(np.abs(z)), 1e-300))
        assert bool(np.median(np.abs(implied - lp)) < 1e-4) is close


def test_an_odds_ratio_in_a_gwas_vcf_es_refuses_the_build(tmp_path: Path):
    with pytest.raises(EffectConsistencyError, match="bad: refused by median_abs_delta"):
        _vcf_build(tmp_path, good={}, bad={"odds_ratio_in_es": True})


def test_which_sources_can_carry_a_p_value_is_decided_without_reading_one(tmp_path: Path):
    """`carries_p_value`: the formats with no p-value column at all, a GWAS-VCF by its
    header's LP, a Column Map by whether it maps `p_value`."""
    import dataclasses

    from opengwasdb.readers.column_map import load_column_map
    from opengwasdb.readers.registry import SourceSpec, carries_p_value

    def spec(capability: str, path: Path) -> SourceSpec:
        return SourceSpec("a", str(path), capability, "hg38", StoredEffectScale.SD)

    with_lp = _vcf(tmp_path / "lp.vcf")
    without_lp = _vcf(tmp_path / "no_lp.vcf", with_lp=False)
    assert carries_p_value(spec("opengwasdb.gwas-vcf", with_lp))
    assert not carries_p_value(spec("opengwasdb.gwas-vcf", without_lp))
    assert not carries_p_value(spec("opengwasdb.association-tsv", tmp_path / "x.tsv"))
    assert carries_p_value(spec(_SSF, tmp_path / "x.tsv.gz"))
    mapped = load_column_map("gwas-ssf")
    unmapped = dataclasses.replace(
        mapped,
        optional_columns={k: v for k, v in mapped.optional_columns.items() if k != "p_value"},
    )
    for column_map, expected in ((mapped, True), (unmapped, False)):
        source = SourceSpec(
            "a", str(tmp_path / "x.tsv.gz"), "opengwasdb.column-map", "hg38",
            StoredEffectScale.SD, column_map,
        )
        assert carries_p_value(source) is expected


def test_an_mr_mega_analysis_is_refused_in_the_resolver_s_words(tmp_path: Path):
    """One refusal text for MR-MEGA, the resolver's and every build's (issue #371)."""
    sources = _sources(tmp_path, good={}, meta={})
    with pytest.raises(EffectConsistencyError) as refused:
        _build("hybrid", tmp_path, sources, declared={"meta": "mr_mega"})
    assert (
        "meta: refused by p_value_test_mr_mega -- p_value_test is mr_mega: MR-MEGA divides "
        "each effect by a standard error scaled by its residual mean square, so beta/se is "
        "a t-statistic on (cohorts - 2) degrees of freedom, not a z-score"
    ) in str(refused.value)


def test_an_unknown_declaration_is_refused_naming_its_analysis(tmp_path: Path):
    sources = _sources(tmp_path, good={})
    with pytest.raises(ValueError, match="'good'.*p_value_test 'wald'"):
        _build("hybrid", tmp_path, sources, declared={"good": "wald"})


# --- validation of the recorded outcome ---


_EVIDENCE, _UNCHECKED = "effect_consistency.evidence", "effect_consistency.unchecked"


@pytest.fixture(scope="module")
def _ragged_seed(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """One Ragged build of a good source and one without p-values, never written to."""
    root = tmp_path_factory.mktemp("ragged-seed")
    return _build("ragged", root, _sources(root, good={}, no_p={"with_p": False}))


@pytest.fixture
def ragged_store(_ragged_seed: Path, tmp_path: Path) -> Path:
    """A private copy of the seed, for a test that writes to it."""
    return Path(shutil.copytree(_ragged_seed, tmp_path / "ragged.opengwasdb"))


def _drop_columns(store: Path, dropped: tuple[str, ...]) -> None:
    """Rewrite the store's `analyses.tsv` without `dropped`, every other cell as it was."""
    table = read_analyses(store / "analyses.tsv")
    assert set(dropped) <= set(table.fieldnames)
    kept = tuple(c for c in table.fieldnames if c not in dropped)
    write_analyses(
        store / "analyses.tsv",
        AnalysesTable(kept, tuple({c: row[c] for c in kept} for row in table.rows)),
    )


def _warned(result: ValidationResult, rule: str) -> list[str]:
    return [f.message for f in result.of(rule) if f.severity is Severity.WARNING]


@pytest.mark.parametrize(
    ("cells", "expected"),
    [
        ({"effect_consistency": "refused", "effect_consistency_reason": "median_abs_delta"},
         "recorded effect_consistency=refused (median_abs_delta)"),
        ({"effect_consistency_median_abs_delta": ""},
         "passed effect_consistency without a measurement: effect_consistency_median_abs_delta"),
        ({"effect_consistency": "skipped", "effect_consistency_reason": "felt_like_it",
          "effect_consistency_median_abs_delta": "", "effect_consistency_median_delta": "",
          "effect_consistency_n": ""},
         "skipped effect_consistency with reason 'felt_like_it'"),
    ],
)
def test_evidence_that_says_nothing_true_is_refused(
    ragged_store: Path, cells: dict[str, str], expected: str
):
    store = ragged_store
    rows = read_analyses(store / "analyses.tsv").rows
    assert rows[0]["analysis_id"] == "good" and rows[0]["effect_consistency"] == "passed"
    doctored = {column: [value, rows[1][column]] for column, value in cells.items()}
    write_analysis_columns(store / "analyses.tsv", doctored)
    result = validate_store(store)
    assert result.failed() == {_EVIDENCE}, result.errors
    [error] = [f.message for f in result.of(_EVIDENCE)]
    assert expected in error


def test_a_release_with_the_columns_and_no_outcome_fails(ragged_store: Path):
    """A build since #510 writes the columns; one that stamped nothing in them shipped a
    blank, which reads as unchecked and is not: it fails, as a blank `eaf_orientation`
    does."""
    store = ragged_store
    write_analysis_columns(
        store / "analyses.tsv", {column: ["", ""] for column in EFFECT_CONSISTENCY_COLUMNS}
    )
    assert set(EFFECT_CONSISTENCY_COLUMNS) <= set(read_analyses(store / "analyses.tsv").fieldnames)
    result = validate_store(store)
    assert result.failed() == {_EVIDENCE}, result.errors
    [error] = [f.message for f in result.of(_EVIDENCE)]
    assert error.startswith("2 Analysis/Analyses (first 'good', 'no_p') carry a blank")
    assert _warned(result, _UNCHECKED) == []


def test_a_release_with_some_of_the_columns_fails(ragged_store: Path):
    """A build writes all five or, before #510, none: a partial set is neither."""
    store = ragged_store
    _drop_columns(store, ("effect_consistency_reason",))
    result = validate_store(store)
    assert result.failed() == {_EVIDENCE}, result.errors
    [error] = [f.message for f in result.of(_EVIDENCE)]
    assert "but not effect_consistency_reason" in error


def test_hit_disagreement_is_stamped_logged_and_a_validation_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    from test_resolve_effect_consistency import _rounded_se_file

    source = _rounded_se_file(tmp_path)
    with caplog.at_level("WARNING"):
        store = _build("ragged", tmp_path, {"rounded": source})

    row = _rows(store)["rounded"]
    assert row["effect_consistency"] == "passed", "the median outcome is unchanged"
    assert row["effect_consistency_n_hits_z"] == "17"
    assert row["effect_consistency_n_hits_p"] == "7"
    assert row["effect_consistency_n_z_only_far"] == "10"
    assert row["effect_consistency_n_p_only_far"] == "0"
    assert row["effect_consistency_n_rows_scanned"] == "117"
    assert row["effect_consistency_hits_disagree"] == "true"
    assert row["se_from_p_value"] == "0"
    assert "rounded" in caplog.text and "disagree" in caplog.text

    result = validate_store(store)
    warnings = _warned(result, "effect_consistency.hits_disagreement")
    assert len(warnings) == 1 and "rounded" in warnings[0]
    assert "10" in warnings[0] and "117" in warnings[0]


# --- a resumed Hybrid build ---


def test_an_older_checkpoint_report_keeps_its_verdict_and_leaves_the_scan_blank(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Missing scan keys mean not measured: blank, never 0 or false, and the study files
    are not read again (a file replaced since would give evidence about other rows)."""
    from test_hybrid_checkpoint import _crashing_fit
    from test_resolve_effect_consistency import _rounded_se_file

    from opengwasdb.layouts.hybrid import build as hybrid_build
    from opengwasdb.layouts.hybrid.build import build_hybrid_from_vcf_manifest, resume_hybrid_build
    from opengwasdb.layouts.hybrid.checkpoint import checkpoint_dir_for
    from opengwasdb.model.analyses import EFFECT_CONSISTENCY_SCAN_COLUMNS
    from opengwasdb.store_reader.analyses import read_analyses

    source = _rounded_se_file(tmp_path)
    manifest = _hybrid_manifest(tmp_path, {"rounded": source})
    panel = tmp_path / "panel.txt"
    panel.write_text("".join(f"1:{1000 + i}:A:C\n" for i in range(0, N_ROWS, 2)), "utf-8")
    plain = tmp_path / "plain.opengwasdb"
    settings = dict(reference_panel=panel, store_id="s", release_id="r")
    build_hybrid_from_vcf_manifest(manifest, plain, **settings)
    assert _rows(plain)["rounded"]["effect_consistency_n_rows_scanned"] == "117"
    store = tmp_path / "resumed.opengwasdb"
    _crashing_fit(monkeypatch)
    with pytest.raises(RuntimeError, match="simulated crash in the joint SE fit"):
        build_hybrid_from_vcf_manifest(manifest, store, checkpoint=True, **settings)
    monkeypatch.undo()
    checkpoint = checkpoint_dir_for(store)
    recorded = checkpoint / hybrid_build.EFFECT_CONSISTENCY
    payload = json.loads(recorded.read_text(encoding="utf-8"))
    assert payload["analyses"], "fixture: the first phase recorded evidence"
    payload.pop("rules", None)
    for evidence in payload["analyses"]:
        for key in (
            "n_hits_z", "n_hits_p", "n_z_only_far", "n_p_only_far",
            "n_rows_scanned", "hits_disagree", "se_from_p_value",
        ):
            evidence["measured"].pop(key, None)
    recorded.write_text(json.dumps(payload), encoding="utf-8")

    # The study file changes while the build is stopped: a resume must not read it.
    monkeypatch.setattr(
        hybrid_build, "_verify_effect_consistency",
        lambda *a, **k: pytest.fail("a legacy checkpoint's study files were scanned again"),
    )
    resume_hybrid_build(checkpoint)

    expected = {r["analysis_id"]: r for r in read_analyses(plain / "analyses.tsv").rows}
    actual = {r["analysis_id"]: r for r in read_analyses(store / "analyses.tsv").rows}
    assert actual.keys() == expected.keys()
    for analysis_id, row in actual.items():
        for column in EFFECT_CONSISTENCY_SCAN_COLUMNS:
            assert row[column] == "", (analysis_id, column, row[column])
        for column in ("effect_consistency", "effect_consistency_reason",
                       "effect_consistency_median_abs_delta", "effect_consistency_median_delta"):
            assert row[column] == expected[analysis_id][column], (analysis_id, column)
    # Blank scan columns validate, and are neither a warning nor a recorded pass.
    result = validate_store(store)
    assert result.ok
    assert not result.of("effect_consistency.hits_disagreement")


def test_a_checkpoint_written_before_the_check_measures_it_on_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """A checkpoint from before #510 holds no report: the resume measures and records
    one rather than failing on a file that run never wrote, or stamping nothing."""
    from test_hybrid_checkpoint import _failed_checkpointed_build

    from opengwasdb.layouts.hybrid import build as hybrid_build
    from opengwasdb.layouts.hybrid.build import resume_hybrid_build
    from opengwasdb.layouts.hybrid.checkpoint import checkpoint_dir_for

    store = _failed_checkpointed_build(tmp_path, monkeypatch)
    recorded = checkpoint_dir_for(store) / hybrid_build.EFFECT_CONSISTENCY
    recorded.unlink()
    resume_hybrid_build(checkpoint_dir_for(store))
    outcomes = {row["effect_consistency"] for row in _rows(store).values()}
    assert outcomes and "" not in outcomes
