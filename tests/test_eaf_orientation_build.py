"""A build refuses to store an allele-flipped EAF column (issue #115).

The unit tests in `test_eaf_orientation.py` cover the correlation and its
gates. These cover the thing a user is actually protected by: a build that
*stops*, before any statistic array is written, when a source reports
`effect_allele_frequency` against the other allele -- and, when it does not
stop, a store that records what was checked and against what, so a later
reader can tell a verified frequency column from an unverified one without
the reference panel still being around.

Every fixture source here is the same study twice over: identical z and se,
with only the frequency column's orientation differing. That is what makes it
the defect it is. Nothing else in the file, or in the store built from it,
distinguishes the two.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from eaf_fixtures import (
    dense_manifest,
    frequencies,
    reference_table,
    write_ssf,
)

from opengwasdb.build.eaf_orientation import EafOrientationError
from opengwasdb.layouts.dense.build_vcf import build_dense_from_vcf_manifest
from opengwasdb.model.enums import EafOrientationOutcome
from opengwasdb.validation import validate_store
from opengwasdb.validation.eaf_audit import audit_eaf_orientation
from tests.ssf_builds import build_ragged_from_ssf


@pytest.fixture
def freqs() -> dict[str, float]:
    return frequencies(seed=3)


@pytest.fixture
def reference_path(tmp_path: Path, freqs: dict[str, float]) -> Path:
    return reference_table(tmp_path / "reference.tsv", freqs)


# ── A build that stops ───────────────────────────────────────────────────────


def _ragged_manifest(path: Path, sources: dict[str, Path]) -> Path:
    lines = ["analysis_index\tanalysis_id\tanalysis_label\tfiltered_file\tn\tsource_genome_build"]
    for index, (analysis_id, source) in enumerate(sources.items()):
        lines.append(f"{index}\t{analysis_id}\t{analysis_id}\t{source.name}\t10000\tGRCh38")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_ragged_build_from_a_flipped_source_fails(tmp_path, freqs, reference_path):
    filtered = tmp_path / "filtered"
    filtered.mkdir()
    sources = {
        "pmid-1": write_ssf(filtered / "ok.tsv.gz", freqs, flipped=False, seed=1),
        "GCST003566": write_ssf(filtered / "flipped.tsv.gz", freqs, flipped=True, seed=2),
    }
    manifest = _ragged_manifest(tmp_path / "manifest.tsv", sources)
    store = tmp_path / "store.opengwasdb"

    with pytest.raises(EafOrientationError) as excinfo:
        build_ragged_from_ssf(
            manifest, filtered, store, store_id="s", release_id="r", eaf_reference=reference_path,
            association_coverage="cis_and_signals",
        )
    assert "GCST003566" in str(excinfo.value)
    # The check runs before the variant axis or CSR exist, so a refused build
    # leaves no half-written store behind.
    assert not store.exists()


# ── What a built store promises, and what an audit can still ask ─────────────


def _strip_orientation_evidence(store: Path) -> None:
    """Make a store look like one built before the check existed.

    Not a contrived state: every Store Release built between ADR 0036 (which
    started retaining EAF) and this check is in exactly it.
    """
    analyses = store / "analyses.tsv"
    lines = analyses.read_text(encoding="utf-8").splitlines()
    header = lines[0].split("\t")
    keep = [i for i, name in enumerate(header) if not name.startswith("eaf_orientation")]
    analyses.write_text(
        "\n".join("\t".join(line.split("\t")[i] for i in keep) for line in lines) + "\n",
        encoding="utf-8",
    )
    manifest_path = store / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["provenance"].pop("eaf_orientation", None)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")


@pytest.fixture(scope="module")
def _checked_seed(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """A Dense release whose one Analysis passed against a reference, and that
    reference: built once, copied by each test that changes it."""
    root = tmp_path_factory.mktemp("eaf-checked")
    freqs = frequencies(seed=3)
    reference = reference_table(root / "reference.tsv", freqs)
    sources = {"GCST005076": write_ssf(root / "a.tsv.gz", freqs, flipped=False, seed=1)}
    store = root / "store.opengwasdb"
    build_dense_from_vcf_manifest(
        dense_manifest(root / "manifest.tsv", sources), store, store_id="s", release_id="r",
        eaf_reference=reference,
    )
    return store, reference


@pytest.fixture
def checked_store(tmp_path: Path, _checked_seed: tuple[Path, Path]) -> Path:
    return Path(shutil.copytree(_checked_seed[0], tmp_path / "store.opengwasdb"))


def test_validation_flags_a_store_that_stores_eaf_it_never_checked(checked_store):
    store = checked_store
    assert validate_store(store).ok

    _strip_orientation_evidence(store)

    result = validate_store(store)
    assert result.failed() == {"eaf_orientation.evidence"}
    assert any("never been checked" in error for error in result.errors)


def test_validation_rejects_evidence_that_contradicts_the_manifest(checked_store):
    """analyses.tsv and manifest.json must agree on what was checked."""
    store = checked_store
    analyses = store / "analyses.tsv"
    analyses.write_text(
        analyses.read_text(encoding="utf-8").replace("\tpassed\t", "\tunverified\t"),
        encoding="utf-8",
    )

    result = validate_store(store)

    assert result.failed() == {"eaf_orientation.evidence"}
    assert any("provenance" in error for error in result.errors)


def test_validation_rejects_an_outcome_the_manifest_holds_no_record_for(checked_store):
    """An outcome in analyses.tsv owes its record in manifest.json
    (`owes_orientation_record`, the rule a splice's plan holds its join to, #597)."""
    store = checked_store
    manifest_path = store / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    assert [r["outcome"] for r in manifest["provenance"]["eaf_orientation"]["analyses"]] == [
        "passed"], "fixture: one Analysis, its record held"
    manifest["provenance"]["eaf_orientation"]["analyses"] = []
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    result = validate_store(store)

    assert result.failed() == {"eaf_orientation.evidence"}
    assert any("has no orientation evidence for it" in error for error in result.errors)


def test_audit_reproduces_a_recorded_pass(_checked_seed):
    store, reference = _checked_seed

    audit = audit_eaf_orientation(store, reference)

    assert audit.ok
    assert audit.disagreements == ()
    (evidence,) = audit.report.evidence
    assert evidence.outcome is EafOrientationOutcome.PASSED
    assert evidence.r > 0.99


