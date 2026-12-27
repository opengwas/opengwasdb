"""Tests for the resumable manifest resolver pipeline and CLI (issue #208).

Validates:
1. Canonical manifest processing with atomic per-Analysis records and deterministic index.
2. Mixed quantitative, case-control, missing sample size, and controlled failure records.
3. Content-aware resume that skips unchanged successful records without re-execution.
4. Fingerprint invalidation on changed source, method, reference, extraction panel, and config.
5. Error isolation: bad/unreadable sources do not abort or discard other results.
6. Single ancestry reference load per invocation (fork-shared, never reloaded per Analysis).
7. Worker determinism: 1-worker and multi-worker runs yield byte-equivalent records and index.
8. Interrupted write safety: corrupt records are never resumed as successful.
9. Systemic configuration and setup errors fail loudly with non-zero exit codes.
10. CLI help and option contracts.
11. Reference-MAF SD tier resolution with declared reference vs undeclared.
12. Panel extraction and helper edge-cases.
"""

from __future__ import annotations

import gzip
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from typer.testing import CliRunner

import opengwasdb
from opengwasdb.ancestry.reference import AncestryReference, load_reference
from opengwasdb.build import resolve_manifest
from opengwasdb.build.resolve_manifest import (
    ManifestResolutionSummary,
    compute_fingerprint_digest,
    load_extraction_panel,
    parse_af_references,
    resolve_analyses_manifest,
)
from opengwasdb.cli.main import app

N_VARIANTS = 50
_STUDY_N = 10_000.0
_TRUE_SD = 1.5
_POP_GROUPS = ("North-West Europe", "North-East Europe", "West Africa", "East Asia")
_POP_TO_SUPERPOP = {
    "North-West Europe": "EUR",
    "North-East Europe": "EUR",
    "West Africa": "AFR",
    "East Asia": "EAS",
}


def _alid(index: int) -> str:
    return f"1:{1000 + index}:A:C"


def _panel_frequencies() -> np.ndarray:
    rng = np.random.default_rng(208)
    baseline = rng.uniform(0.10, 0.90, size=(N_VARIANTS, 1))
    drift = rng.normal(0.0, 0.05, size=(N_VARIANTS, len(_POP_GROUPS)))
    return np.clip(baseline + drift, 0.02, 0.98)


def _write_panel(directory: Path) -> tuple[Path, Path, AncestryReference]:
    directory.mkdir(parents=True, exist_ok=True)
    frequencies = _panel_frequencies()
    header = ["alid", "chromosome", "position", "effect_allele", "other_allele", "rsid"]
    lines = ["\t".join([*header, *_POP_GROUPS])]
    for index in range(N_VARIANTS):
        alid = _alid(index)
        chrom, pos, a1, a2 = alid.split(":")
        cells = [alid, chrom, pos, a1, a2, f"rs{index}"]
        lines.append("\t".join([*cells, *(f"{v:.6g}" for v in frequencies[index])]))
    ref_path = directory / "ref_freqs.tsv"
    ref_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    groups = ["group\tsuper_pop"]
    groups += [f"{g}\t{_POP_TO_SUPERPOP[g]}" for g in _POP_GROUPS]
    grp_path = directory / "ancestry_groups.tsv"
    grp_path.write_text("\n".join(groups) + "\n", encoding="utf-8")

    ref = load_reference(ref_path, grp_path, maf_floor=0.0)
    return ref_path, grp_path, ref


def _mixture(panel: AncestryReference, weights: Mapping[str, float]) -> np.ndarray:
    freqs = np.zeros(panel.n_variants)
    for group, weight in weights.items():
        freqs += weight * panel.freqs[:, panel.groups.index(group)]
    return freqs


def _se_for(freqs: np.ndarray, *, sd: float = _TRUE_SD, n: float = _STUDY_N) -> np.ndarray:
    return sd / np.sqrt(2.0 * freqs * (1.0 - freqs) * n)


def _write_ssf(path: Path, freqs: np.ndarray, *, beta: float = 0.2, corrupt: bool = False) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if corrupt:
        path.write_bytes(b"\x1f\x8b\x08not-a-valid-gzip-stream")
        return path

    errors = _se_for(freqs)
    header = (
        "chromosome\tbase_pair_location\teffect_allele\tother_allele\tbeta\tstandard_error\t"
        "effect_allele_frequency\n"
    )
    lines = [header]
    for idx, (f, se) in enumerate(zip(freqs, errors, strict=True)):
        lines.append(f"1\t{1000 + idx}\tA\tC\t{beta:.6g}\t{se:.6g}\t{f:.6g}\n")
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        fh.writelines(lines)
    return path


def _write_af_ref(path: Path, freqs: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["chromosome\tposition\teffect_allele\tother_allele\teaf\n"]
    for idx, f in enumerate(freqs):
        lines.append(f"1\t{1000 + idx}\tA\tC\t{f:.6g}\n")
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        fh.writelines(lines)
    return path


@pytest.fixture
def test_setup(tmp_path: Path) -> dict[str, Any]:
    ref_path, grp_path, ref = _write_panel(tmp_path / "reference")
    eur_freqs = _mixture(ref, {"North-West Europe": 0.8, "North-East Europe": 0.2})
    eas_freqs = _mixture(ref, {"East Asia": 1.0})

    src_eur_quant = _write_ssf(tmp_path / "raw" / "GCST_EUR_QUANT.h.tsv.gz", eur_freqs)
    src_eas_quant = _write_ssf(tmp_path / "raw" / "GCST_EAS_QUANT.h.tsv.gz", eas_freqs)
    src_eur_cc = _write_ssf(tmp_path / "raw" / "GCST_EUR_CC.h.tsv.gz", eur_freqs)
    src_eur_no_n = _write_ssf(tmp_path / "raw" / "GCST_EUR_NON.h.tsv.gz", eur_freqs)
    src_eur_ref_maf = _write_ssf(tmp_path / "raw" / "GCST_EUR_REFMAF.h.tsv.gz", eur_freqs)
    src_corrupt = _write_ssf(tmp_path / "raw" / "GCST_CORRUPT.h.tsv.gz", eur_freqs, corrupt=True)

    af_ref_path = _write_af_ref(tmp_path / "reference" / "ukb_eur_af.tsv.gz", eur_freqs)

    panel_variants_path = tmp_path / "reference" / "qc_panel.tsv"
    panel_variants_path.write_text(
        "alid\n" + "\n".join(_alid(i) for i in range(25)) + "\n", encoding="utf-8"
    )

    manifest_lines = [
        "analysis_id\tsource_file\tsource_reader_capability\tstored_effect_scale\t"
        "original_sd_method\tsample_size\tsize_bytes\tp_value_test\n",
        f"GCST_EUR_QUANT\t{src_eur_quant}\topengwasdb.gwas-ssf\tsd\testimated_from_source_maf\t{int(_STUDY_N)}\t{src_eur_quant.stat().st_size}\twald_1df\n",
        f"GCST_EAS_QUANT\t{src_eas_quant}\topengwasdb.gwas-ssf\tsd\testimated_from_source_maf\t{int(_STUDY_N)}\t{src_eas_quant.stat().st_size}\twald_1df\n",
        f"GCST_EUR_CC\t{src_eur_cc}\topengwasdb.gwas-ssf\tlog_or\tbinary_trait\t{int(_STUDY_N)}\t{src_eur_cc.stat().st_size}\twald_1df\n",
        f"GCST_EUR_NON\t{src_eur_no_n}\topengwasdb.gwas-ssf\tsd\testimated_from_source_maf\t\t{src_eur_no_n.stat().st_size}\twald_1df\n",
        f"GCST_CORRUPT\t{src_corrupt}\topengwasdb.gwas-ssf\tsd\testimated_from_source_maf\t{int(_STUDY_N)}\t{src_corrupt.stat().st_size}\twald_1df\n",
    ]
    manifest_path = tmp_path / "analyses.tsv"
    manifest_path.write_text("".join(manifest_lines), encoding="utf-8")

    manifest_ref_maf_lines = [
        "analysis_id\tsource_file\tsource_reader_capability\tstored_effect_scale\t"
        "original_sd_method\tsample_size\tsize_bytes\tp_value_test\n",
        f"GCST_EUR_REFMAF\t{src_eur_ref_maf}\topengwasdb.gwas-ssf\tsd\testimated_from_reference_maf\t{int(_STUDY_N)}\t{src_eur_ref_maf.stat().st_size}\twald_1df\n",
    ]
    manifest_ref_maf_path = tmp_path / "analyses_ref_maf.tsv"
    manifest_ref_maf_path.write_text("".join(manifest_ref_maf_lines), encoding="utf-8")

    return {
        "tmp_path": tmp_path,
        "ref_path": ref_path,
        "grp_path": grp_path,
        "ref": ref,
        "manifest_path": manifest_path,
        "manifest_ref_maf_path": manifest_ref_maf_path,
        "af_ref_path": af_ref_path,
        "panel_variants_path": panel_variants_path,
        "src_eur_quant": src_eur_quant,
        "src_eas_quant": src_eas_quant,
        "src_eur_cc": src_eur_cc,
        "src_eur_no_n": src_eur_no_n,
        "src_eur_ref_maf": src_eur_ref_maf,
        "src_corrupt": src_corrupt,
    }


def _run_standard_resolve(
    setup: dict[str, Any], records_dir: Path, **overrides: Any
) -> ManifestResolutionSummary:
    params: dict[str, Any] = {
        "manifest_path": setup["manifest_path"],
        "records_dir": records_dir,
        "ancestry_reference": setup["ref_path"],
        "ancestry_groups": setup["grp_path"],
        "reference_build": "GRCh38",
        "default_source_build": "GRCh38",
        "n_min": 10,
        "residual_max": 0.25,
        "n_workers": 1,
    }
    params.update(overrides)
    return resolve_analyses_manifest(**params)


def _invoke_cli_resolve(
    runner: CliRunner,
    setup: dict[str, Any],
    manifest_path: Path,
    records_dir: Path,
    *extra_flags: str,
) -> Any:
    base_args = [
        "resolve-analyses",
        str(manifest_path),
        str(records_dir),
        "--ancestry-reference",
        str(setup["ref_path"]),
        "--ancestry-groups",
        str(setup["grp_path"]),
        "--reference-build",
        "GRCh38",
        "--source-build",
        "GRCh38",
    ]
    return runner.invoke(app, [*base_args, *extra_flags])


def test_fingerprint_invalidation_matrix(test_setup: dict[str, Any]) -> None:
    records_dir = test_setup["tmp_path"] / "records_invalidation"
    _run_standard_resolve(test_setup, records_dir, resume=False)

    # Invalidation 1: gate change (tau).
    s_gate = _run_standard_resolve(test_setup, records_dir, tau=0.75, resume=True)
    assert s_gate.n_resumed == 0

    # Invalidation 2: extraction panel added.
    s_panel = _run_standard_resolve(
        test_setup, records_dir, extraction_panel=test_setup["panel_variants_path"], resume=True
    )
    assert s_panel.n_resumed == 0

    # Invalidation 3: evidence sample size changed.
    s_sample = _run_standard_resolve(
        test_setup, records_dir, evidence_sample=500, resume=True
    )
    assert s_sample.n_resumed == 0


def test_atomic_write_and_corrupt_record_handling(test_setup: dict[str, Any]) -> None:
    records_dir = test_setup["tmp_path"] / "records_corrupt_rec"
    _run_standard_resolve(test_setup, records_dir)

    # Intentionally corrupt one JSON record.
    eur_rec = records_dir / "GCST_EUR_QUANT.json"
    eur_rec.write_text("{corrupt json content...", encoding="utf-8")

    # Resume must detect corrupt JSON and rerun that analysis cleanly.
    summary = _run_standard_resolve(test_setup, records_dir, resume=True)
    assert summary.n_resumed == 3
    assert summary.n_success == 4
    with open(eur_rec, encoding="utf-8") as fh:
        fixed = json.load(fh)
    assert fixed["status"] == "success"


def test_reference_maf_sd_tier_resolution(test_setup: dict[str, Any]) -> None:
    records_dir_without = test_setup["tmp_path"] / "records_refmaf_without"
    records_dir_with = test_setup["tmp_path"] / "records_refmaf_with"

    # Without --af-reference: skips SD estimation with explicit reason.
    s_without = _run_standard_resolve(
        test_setup, records_dir_without, manifest_path=test_setup["manifest_ref_maf_path"]
    )
    assert s_without.n_success == 1
    with open(records_dir_without / "GCST_EUR_REFMAF.json", encoding="utf-8") as fh:
        rec_without = json.load(fh)
    assert rec_without["ancestry"]["assigned_ancestry"] == "EUR"
    assert rec_without["phenotype_sd"]["status"] == "skipped"
    assert rec_without["phenotype_sd"]["reason"] == "no_reference_resource_for_ancestry"

    # With --af-reference EUR=/path/to/ukb_eur_af.tsv.gz: computes estimate.
    s_with = _run_standard_resolve(
        test_setup,
        records_dir_with,
        manifest_path=test_setup["manifest_ref_maf_path"],
        af_references=[f"EUR={test_setup['af_ref_path']}"],
    )
    assert s_with.n_success == 1
    with open(records_dir_with / "GCST_EUR_REFMAF.json", encoding="utf-8") as fh:
        rec_with = json.load(fh)
    assert rec_with["ancestry"]["assigned_ancestry"] == "EUR"
    assert rec_with["phenotype_sd"]["status"] == "estimated"
    assert rec_with["phenotype_sd"]["estimate"]["sd"] == pytest.approx(_TRUE_SD, rel=1e-2)
    assert rec_with["phenotype_sd"]["reference_id"] == test_setup["af_ref_path"].name


def test_extraction_panel_and_af_ref_helpers(tmp_path: Path) -> None:
    panel_file = tmp_path / "panel.txt"
    panel_file.write_text("1:100:A:C\n1:200:G:T\n# comment\n\n1:300:C:T\n", encoding="utf-8")
    variants = load_extraction_panel(panel_file)
    assert variants == {"1:100:A:C", "1:200:G:T", "1:300:C:T"}

    empty_panel = tmp_path / "empty_panel.txt"
    empty_panel.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="empty extraction panel"):
        load_extraction_panel(empty_panel)

    with pytest.raises(FileNotFoundError, match="AF reference path not found"):
        parse_af_references(["EUR=/nonexistent/path/ref.tsv.gz"])

    fp1 = {"a": 1, "b": 2}
    fp2 = {"b": 2, "a": 1}
    assert compute_fingerprint_digest(fp1) == compute_fingerprint_digest(fp2)


def test_systemic_errors_raise_and_return_nonzero(test_setup: dict[str, Any]) -> None:
    runner = CliRunner()
    records_dir = test_setup["tmp_path"] / "cli_records"

    # Missing manifest.
    res_miss = _invoke_cli_resolve(
        runner, test_setup, test_setup["tmp_path"] / "nonexistent.tsv", records_dir
    )
    assert res_miss.exit_code != 0

    # Duplicate analysis_id.
    dup_manifest = test_setup["tmp_path"] / "dup.tsv"
    dup_manifest.write_text(
        "analysis_id\tsource_file\tp_value_test\n"
        "GCST1\t/file.tsv\twald_1df\nGCST1\t/file.tsv\twald_1df\n", encoding="utf-8"
    )
    res_dup = _invoke_cli_resolve(runner, test_setup, dup_manifest, records_dir)
    assert res_dup.exit_code != 0

    # Invalid evidence_sample.
    res_inv = _invoke_cli_resolve(
        runner, test_setup, test_setup["manifest_path"], records_dir, "--evidence-sample", "0"
    )
    assert res_inv.exit_code != 0


# --- bounded scans (issue #209) -------------------------------------------


# --- `opengwasdb_git_hash` is the package's commit, not the enclosing repo's ---
#
# The record's hash exists to invalidate a resumed record when the code that
# produced it changes. A `git rev-parse HEAD` run from inside the package
# answers a different question when the package is pip-installed into another
# project's environment (`opengwasdb-stores` installs it into
# `.pixi/envs/.../site-packages`): it returns *that* project's HEAD, so every
# commit there invalidated every resolver record.


@dataclass(frozen=True)
class _Completed:
    """The part of `subprocess.CompletedProcess` the hash helper reads."""

    stdout: str
    returncode: int = 0


def _git_stub(replies: Mapping[str, str]) -> Callable[..., _Completed]:
    """A `subprocess.run` that answers `git` from `replies`, by subcommand.

    A subcommand it has no answer for fails, as an unknown `git` invocation
    would, so a test cannot accidentally accept an unlisted call.
    """
    def run(args: list[str], **_kwargs: Any) -> _Completed:
        key = " ".join(args[1:])
        if key not in replies:
            return _Completed("", returncode=128)
        return _Completed(replies[key])

    return run


class _Distribution:
    """The part of `importlib.metadata.Distribution` the hash helper reads."""

    def __init__(self, recorded: str | None) -> None:
        self._recorded = recorded

    def read_text(self, name: str) -> str | None:
        assert name == "direct_url.json"
        return self._recorded


def _direct_url(commit: str, *, editable: bool = False) -> str:
    recorded: dict[str, Any] = {
        "url": "https://github.com/opengwas/openGWASdb.git",
        "vcs_info": {"vcs": "git", "commit_id": commit, "requested_revision": "dev"},
    }
    if editable:
        recorded["dir_info"] = {"editable": True}
    return json.dumps(recorded)


def _installed(monkeypatch: pytest.MonkeyPatch, recorded: str | None) -> None:
    monkeypatch.setattr(
        "importlib.metadata.distribution", lambda name: _Distribution(recorded)
    )


def _checkout(monkeypatch: pytest.MonkeyPatch, toplevel: Path, head: str = "b" * 40) -> None:
    """Point the helper at a stubbed git whose repository root is `toplevel`."""
    monkeypatch.setattr(
        resolve_manifest,
        "subprocess",
        SimpleNamespace(
            run=_git_stub(
                {"rev-parse --show-toplevel": str(toplevel), "rev-parse HEAD": head}
            )
        ),
    )


def _package_dir() -> Path:
    """The directory holding the `opengwasdb` package under test."""
    return Path(opengwasdb.__file__).resolve().parent


def test_git_hash_prefers_the_installed_distributions_own_commit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A non-editable VCS install records the package's own revision (PEP 610)."""
    _installed(monkeypatch, _direct_url("a" * 40))

    def refuse(*_args: Any, **_kwargs: Any) -> _Completed:
        raise AssertionError("the checkout was consulted for a VCS install")

    monkeypatch.setattr(resolve_manifest, "subprocess", SimpleNamespace(run=refuse))

    assert resolve_manifest._get_git_hash() == "a" * 40


def test_git_hash_is_empty_without_git_or_a_vcs_install(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A local-directory install in a git-less environment has no commit."""
    _installed(monkeypatch, json.dumps({"url": "file:///tmp/opengwasdb"}))
    monkeypatch.setattr(resolve_manifest, "subprocess", SimpleNamespace(run=_git_stub({})))

    assert resolve_manifest._get_git_hash() == ""


@pytest.mark.parametrize("recorded", [None, "not json", "[]"])
def test_git_hash_falls_back_to_the_checkout_for_an_unreadable_direct_url(
    monkeypatch: pytest.MonkeyPatch, recorded: str | None
) -> None:
    """A missing or malformed `direct_url.json` is not an error, just no answer."""
    _installed(monkeypatch, recorded)
    _checkout(monkeypatch, _package_dir().parent)

    assert resolve_manifest._get_git_hash() == "b" * 40


def test_manifest_build_is_required_and_conflicting_aliases_are_refused(tmp_path: Path) -> None:
    missing = tmp_path / "missing-build.tsv"
    missing.write_text(
        "analysis_id\tsource_file\tstored_effect_scale\toriginal_sd_method\tp_value_test\n"
        "a\t/source.tsv.gz\tsd\testimated_from_source_maf\twald_1df\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="source_genome_build"):
        resolve_manifest.read_resolve_manifest(missing)

    conflicting = tmp_path / "conflicting-build.tsv"
    conflicting.write_text(
        "analysis_id\tsource_file\tstored_effect_scale\toriginal_sd_method\t"
        "source_genome_build\tsource_assembly\tp_value_test\n"
        "a\t/source.tsv.gz\tsd\testimated_from_source_maf\tGRCh37\tGRCh38\twald_1df\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="conflicting.*source_genome_build"):
        resolve_manifest.read_resolve_manifest(conflicting)


def test_cross_build_tabular_reader_is_a_controlled_unsupported_configuration(
    test_setup: dict[str, Any]
) -> None:
    records = test_setup["tmp_path"] / "unsupported-cross-build"

    summary = _run_standard_resolve(
        test_setup, records, default_source_build="GRCh37", reference_build="GRCh38"
    )

    assert summary.n_success == 0
    record = json.loads(
        (records / "GCST_EUR_QUANT.json").read_text(encoding="utf-8")
    )
    assert record["status"] == "controlled_failure"
    assert "unsupported cross-build configuration" in record["error"]
    assert record["diagnostics"]["rows_read"] == 0


def test_chain_content_and_stat_invalidate_resume_fingerprint(
    test_setup: dict[str, Any]
) -> None:
    records = test_setup["tmp_path"] / "chain-resume"
    chain = test_setup["tmp_path"] / "fixture.chain"
    chain.write_text("first", encoding="utf-8")
    first = _run_standard_resolve(test_setup, records, chain_file=chain)
    resumed = _run_standard_resolve(test_setup, records, chain_file=chain, resume=True)
    chain.write_text("second-and-different-size", encoding="utf-8")
    changed = _run_standard_resolve(test_setup, records, chain_file=chain, resume=True)

    assert first.n_success == 4
    assert resumed.n_resumed == 4
    assert changed.n_resumed == 0
    record = json.loads(
        (records / "GCST_EUR_QUANT.json").read_text(encoding="utf-8")
    )
    assert record["assembly"]["chain_sha256"] == resolve_manifest.compute_file_sha256(chain)
    assert record["assembly"]["chain_bytes"] == chain.stat().st_size
    assert record["assembly"]["chain_mtime_ns"] == chain.stat().st_mtime_ns


def test_git_hash_falls_back_to_the_checkout_when_the_distribution_is_unknown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A package that is not installed at all is the checkout case, not an error."""

    def missing(name: str) -> Any:
        raise PackageNotFoundError(name)

    monkeypatch.setattr("importlib.metadata.distribution", missing)
    _checkout(monkeypatch, _package_dir().parent)

    assert resolve_manifest._get_git_hash() == "b" * 40




# --- frequencies that are the LD panel's (opengwasdb#609, ADR 0123) ---------


def _panel_frequency_manifest(setup: dict[str, Any], rows: Mapping[str, tuple[str, str, str]]
                              ) -> Path:
    """A resolve manifest with `eaf_source` and `assigned_ancestry` columns: per Analysis,
    (`eaf_source`, `assigned_ancestry`, `original_sd_method`)."""
    sources = {"GCST_EUR_QUANT": setup["src_eur_quant"], "GCST_EAS_QUANT": setup["src_eas_quant"]}
    lines = [
        "analysis_id\tsource_file\tsource_reader_capability\tstored_effect_scale\t"
        "original_sd_method\tsample_size\tp_value_test\teaf_source\tassigned_ancestry\n"
    ]
    for analysis_id, (eaf_source, ancestry, method) in rows.items():
        lines.append(
            f"{analysis_id}\t{sources[analysis_id]}\topengwasdb.gwas-ssf\tsd\t{method}\t"
            f"{int(_STUDY_N)}\twald_1df\t{eaf_source}\t{ancestry}\n"
        )
    path = setup["tmp_path"] / "analyses_panel.tsv"
    path.write_text("".join(lines), encoding="utf-8")
    return path


def test_a_panel_frequency_analysis_is_resolved_without_a_fit(test_setup: dict[str, Any]
                                                             ) -> None:
    """GCST_EAS_QUANT's frequencies fit EAS; marked as the panel's, with the publication's
    EUR, it is EUR without a fit, and its SD comes from its file's frequencies."""
    manifest = _panel_frequency_manifest(test_setup, {
        "GCST_EUR_QUANT": ("", "EAS", "estimated_from_source_maf"),
        "GCST_EAS_QUANT": ("reference_panel", "EUR", "estimated_from_reference_maf"),
    })
    records = test_setup["tmp_path"] / "records_panel"

    summary = _run_standard_resolve(test_setup, records, manifest_path=manifest)

    assert summary.n_success == 2
    study = json.loads((records / "GCST_EUR_QUANT.json").read_text())
    panel = json.loads((records / "GCST_EAS_QUANT.json").read_text())
    # A study row's assigned_ancestry is not read: its fit stands.
    assert study["ancestry"]["assigned_ancestry"] == "EUR"
    assert study["ancestry"]["gate_reason"] == "ok"
    assert panel["ancestry"]["assigned_ancestry"] == "EUR"
    assert panel["ancestry"]["gate_reason"] == "panel_frequencies"
    assert panel["ancestry"]["af_overlap"] == 0
    assert panel["phenotype_sd"]["status"] == "estimated"
    assert panel["phenotype_sd"]["estimate"]["method"] == "estimated_from_reference_maf"
    assert panel["phenotype_sd"]["estimate"]["sd"] == pytest.approx(_TRUE_SD, rel=1e-2)
    # Bound into the fingerprint where it is declared, and absent elsewhere, so a
    # study row's digest is what it was.
    assert panel["fingerprints"]["resolution_config"]["eaf_source"] == "reference_panel"
    assert panel["fingerprints"]["resolution_config"]["declared_ancestry"] == "EUR"
    assert "eaf_source" not in study["fingerprints"]["resolution_config"]
    assert "declared_ancestry" not in study["fingerprints"]["resolution_config"]


@pytest.mark.parametrize(
    ("row", "message"),
    [
        (("panel", "EUR", "estimated_from_reference_maf"),
         "analysis 'GCST_EAS_QUANT' has invalid eaf_source 'panel'"),
        (("reference_panel", "EUR", "estimated_from_source_maf"),
         "analysis 'GCST_EAS_QUANT'.*estimated_from_reference_maf"),
    ],
)
def test_a_resolve_manifest_refuses_what_panel_frequencies_cannot_mean(
    test_setup: dict[str, Any], row: tuple[str, str, str], message: str
) -> None:
    manifest = _panel_frequency_manifest(test_setup, {"GCST_EAS_QUANT": row})

    with pytest.raises(ValueError, match=message):
        resolve_manifest.read_resolve_manifest(manifest, default_source_build="GRCh38")
