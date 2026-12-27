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

import gzip
import json
import shutil
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pytest
from eaf_fixtures import (
    dense_manifest,
    frequencies,
    panel_alids,
    reference_table,
    write_ssf,
)
from typer.testing import CliRunner

from opengwasdb.build.eaf_orientation import (
    DEFAULT_SAMPLE_SITES,
    EafOrientationError,
    site_hash,
)
from opengwasdb.cli.main import app
from opengwasdb.layouts.dense.build_vcf import build_dense_from_vcf_manifest
from opengwasdb.layouts.hybrid.build import build_hybrid_from_vcf_manifest
from opengwasdb.model.analyses import read_analyses, write_analyses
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


def _ragged_manifest(
    path: Path, sources: dict[str, Path], eaf_source: Mapping[str, str] | None = None
) -> Path:
    header = "analysis_index\tanalysis_id\tanalysis_label\tfiltered_file\tn\tsource_genome_build"
    lines = [header + ("" if eaf_source is None else "\teaf_source")]
    for index, (analysis_id, source) in enumerate(sources.items()):
        cell = "" if eaf_source is None else "\t" + eaf_source.get(analysis_id, "")
        lines.append(
            f"{index}\t{analysis_id}\t{analysis_id}\t{source.name}\t10000\tGRCh38{cell}"
        )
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




# ── An Analysis whose frequencies are the LD panel's (opengwasdb#609, ADR 0123) ──
#
# A study that reports no frequency may be given the LD panel's, marked
# `eaf_source = reference_panel` in its manifest row. Those frequencies agree with
# any panel of that ancestry, and with each other, by construction: a check of
# them would pass whatever the study's effect direction. Every fixture source here
# is the same study (`write_ssf` over one set of frequencies), so without the
# marking each would pass, and the control build below shows that it does.

_OWN = "GCST-own"
_PANEL = ("GCST-panel-1", "GCST-panel-2", "GCST-panel-3")
_PANEL_SOURCE = {analysis_id: "reference_panel" for analysis_id in _PANEL}
_BUILDERS = ("dense", "hybrid", "ragged")


def _one_study_four_times(root: Path, freqs: dict[str, float]) -> dict[str, Path]:
    filtered = root / "filtered"
    filtered.mkdir(exist_ok=True)
    sources = {_OWN: write_ssf(filtered / "own.tsv.gz", freqs, flipped=False, seed=1)}
    for i, analysis_id in enumerate(_PANEL):
        sources[analysis_id] = write_ssf(
            filtered / f"panel-{i}.tsv.gz", freqs, flipped=False, seed=10 + i
        )
    return sources


def _build_with(
    builder: str, root: Path, freqs: dict[str, float], sources: dict[str, Path],
    eaf_source: Mapping[str, str] | None, reference: Path | None, name: str,
) -> Path:
    store = root / f"{name}.opengwasdb"
    manifest = root / f"{name}.tsv"
    if builder == "dense":
        build_dense_from_vcf_manifest(
            dense_manifest(manifest, sources, eaf_source), store, store_id="s",
            release_id="r", eaf_reference=reference,
        )
    elif builder == "hybrid":
        build_hybrid_from_vcf_manifest(
            dense_manifest(manifest, sources, eaf_source), store,
            reference_panel=panel_alids(root / "panel.txt", freqs), store_id="s",
            release_id="r", eaf_reference=reference,
        )
    else:
        build_ragged_from_ssf(
            _ragged_manifest(manifest, sources, eaf_source), root / "filtered", store,
            store_id="s", release_id="r", eaf_reference=reference,
            association_coverage="cis_and_signals",
        )
    return store


def _rows(store: Path) -> dict[str, dict[str, str]]:
    return {row["analysis_id"]: row for row in read_analyses(store / "analyses.tsv").rows}


def _evidence(store: Path) -> dict[str, dict]:
    provenance = json.loads((store / "manifest.json").read_text())["provenance"]
    return {e["analysis_id"]: e for e in provenance["eaf_orientation"]["analyses"]}


@pytest.mark.parametrize("referenced", [False, True], ids=["consensus", "reference"])
@pytest.mark.parametrize("builder", _BUILDERS)
def test_a_build_does_not_verify_frequencies_that_are_the_panels(
    tmp_path, freqs, reference_path, builder, referenced
):
    reference = reference_path if referenced else None
    sources = _one_study_four_times(tmp_path, freqs)

    control = _build_with(builder, tmp_path, freqs, sources, None, reference, "control")
    control_rows = _rows(control)
    assert {a: r["eaf_scope"] for a, r in control_rows.items()} == dict.fromkeys(
        sources, "association"), "fixture: every Analysis stores its frequencies"
    assert {a: r["eaf_orientation"] for a, r in control_rows.items()} == dict.fromkeys(
        sources, "passed"), "fixture: unmarked, the panel's frequencies pass the check"
    assert "eaf_source" not in read_analyses(control / "analyses.tsv").fieldnames, (
        "a manifest without the column builds a Store without it"
    )

    store = _build_with(builder, tmp_path, freqs, sources, _PANEL_SOURCE, reference, "marked")

    rows = _rows(store)
    assert {a: r["eaf_source"] for a, r in rows.items()} == {
        _OWN: "study", **_PANEL_SOURCE}, "a blank cell is the study's own frequencies"
    assert {a: r["eaf_orientation"] for a, r in rows.items()} == {
        _OWN: "passed" if referenced else "unverified",
        **dict.fromkeys(_PANEL, "unverified"),
    }
    evidence = _evidence(store)
    assert [evidence[a].get("eaf_source") for a in sources] == [None, *_PANEL_SOURCE.values()]
    assert all("LD panel" in evidence[a]["note"] for a in _PANEL)
    if not referenced:
        # The panel Analyses join no consensus: one study is left, which is none.
        assert "fewer than the 3" in evidence[_OWN]["note"]
    assert validate_store(store).ok


@pytest.mark.parametrize("builder", _BUILDERS)
def test_an_analysis_is_checked_alike_whatever_panel_analyses_are_beside_it(
    tmp_path, builder
):
    """A panel Analysis takes no part in the check, so it must not take part in choosing
    the variants another Analysis is checked over: 40,000 variants only the panel
    Analyses hold once cut a Ragged build's ordinary Analysis from 900 to 427 sampled
    variants, under the 500 a reference needs. 25,000 are enough to move it from 900:
    more than the 20,000-site sample less its 900."""
    own_freqs = frequencies(seed=44)
    rng = np.random.default_rng(45)
    panel_freqs = {f"2:{100_000 + i * 41}:A:G": float(f)
                   for i, f in enumerate(rng.uniform(0.025, 0.975, size=25_000))}
    every = {**own_freqs, **panel_freqs}
    reference = reference_table(tmp_path / "reference.tsv", every)
    filtered = tmp_path / "filtered"
    filtered.mkdir()
    own = {_OWN: write_ssf(filtered / "own.tsv.gz", own_freqs, flipped=False, seed=25)}
    alone = _evidence(_build_with(builder, tmp_path, every, own, None, reference, "alone"))
    assert (alone[_OWN]["outcome"], alone[_OWN]["n_overlap"]) == ("passed", len(own_freqs)), (
        "fixture: alone, the ordinary Analysis is checked over every one of its variants")
    panel = {a: write_ssf(filtered / f"{a}.tsv.gz", panel_freqs, flipped=False, seed=i)
             for i, a in enumerate(_PANEL)}

    beside = _evidence(_build_with(
        builder, tmp_path, every, {**own, **panel}, _PANEL_SOURCE, reference, "beside"))

    assert {k: beside[_OWN][k] for k in ("outcome", "n_overlap", "r")} == {
        k: alone[_OWN][k] for k in ("outcome", "n_overlap", "r")}
    assert {beside[a]["outcome"] for a in _PANEL} == {"unverified"}


def test_a_ragged_analysis_with_a_conflicting_duplicate_is_checked_alike_beside_a_panel(
    tmp_path,
):
    """A Ragged sample is drawn from the variants a build's admitted rows reach, before a
    conflicting duplicate pair drops its variant from the Analysis's records. Beside a panel
    Analysis, a sample once drawn from the records instead let a variant the Analysis holds
    no record for give its place to one it does, raising 499 overlaps to 500 and turning a
    refusal into a pass. The conflicting variant has the lowest hash, so every sample
    holds it."""
    rng = np.random.default_rng(489)
    own_freqs = {f"1:{1_000_000 + i}:A:G": float(f)
                 for i, f in enumerate(rng.uniform(0.05, 0.95, size=DEFAULT_SAMPLE_SITES + 1))}
    conflict = min(own_freqs, key=site_hash)
    kept = sorted(own_freqs, key=site_hash)[1:]
    panel_freqs = {k.replace("1:", "2:", 1): v for k, v in frequencies(seed=44).items()}
    every = {**own_freqs, **panel_freqs}
    # The reference holds 499 of the sample's variants, and the one variant a sample of
    # the Analysis's records would take in place of the conflicting one.
    shared = {k: own_freqs[k] for k in [*kept[:499], kept[-1]]}
    reference = reference_table(tmp_path / "reference.tsv", {**shared, **panel_freqs})
    filtered = tmp_path / "filtered"
    filtered.mkdir()
    own = write_ssf(filtered / "own.tsv.gz", {conflict: own_freqs[conflict], **own_freqs},
                    flipped=False, seed=2)
    with gzip.open(own, "rt") as stream:
        stream.readline()
        first = stream.readline().strip().split("\t")
    assert ":".join([first[0], first[1], first[3], first[2]]) == conflict, "fixture"
    first[4] = str(-float(first[4]))  # the duplicate's effect contradicts the first row's
    with gzip.open(own, "at") as stream:
        stream.write("\t".join(first) + "\n")
    panel = write_ssf(filtered / "panel.tsv.gz", panel_freqs, flipped=False, seed=3)

    refusals = {}
    for name, sources, eaf_source in (
        ("alone", {_OWN: own}, None),
        ("beside", {_OWN: own, _PANEL[0]: panel}, {_PANEL[0]: "reference_panel"}),
    ):
        with pytest.raises(EafOrientationError) as refused:
            _build_with("ragged", tmp_path, every, sources, eaf_source, reference, name)
        refusals[name] = str(refused.value)

    assert f"{_OWN}: only 499 variants overlap" in refusals["alone"], "fixture"
    assert f"{_OWN}: only 499 variants overlap" in refusals["beside"]


def _marked_store(root: Path) -> Path:
    freqs = frequencies(seed=3)
    reference = reference_table(root / "reference.tsv", freqs)
    sources = _one_study_four_times(root, freqs)
    return _build_with("dense", root, freqs, sources, _PANEL_SOURCE, reference, "marked")


@pytest.fixture(scope="module")
def _marked_seed(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _marked_store(tmp_path_factory.mktemp("eaf-marked"))


def _set_cells(store: Path, analysis_id: str, cells: Mapping[str, str]) -> None:
    table = read_analyses(store / "analyses.tsv")
    rows = tuple({**row, **cells} if row["analysis_id"] == analysis_id else row
                 for row in table.rows)
    write_analyses(store / "analyses.tsv", type(table)(fieldnames=table.fieldnames, rows=rows))


_CONTRADICTIONS = {
    "passed": {"eaf_orientation": "passed", "eaf_orientation_r": "0.999000",
               "eaf_orientation_n": "900"},
    "af_assigned": {"assigned_ancestry": "EUR", "ancestry_assignment_method": "af_assigned"},
    "source_maf": {"original_sd_method": "estimated_from_source_maf", "original_sd": "1.5"},
}


@pytest.mark.parametrize("case", sorted(_CONTRADICTIONS))
def test_validation_refuses_a_panel_analysis_that_claims_its_frequencies_as_evidence(
    tmp_path, _marked_seed, case
):
    store = Path(shutil.copytree(_marked_seed, tmp_path / "store.opengwasdb"))
    panel_analysis = _PANEL[0]
    assert _rows(store)[panel_analysis]["eaf_source"] == "reference_panel", "fixture"
    assert validate_store(store).ok, "fixture: the marked Store is valid as built"

    _set_cells(store, panel_analysis, _CONTRADICTIONS[case])
    if case == "passed":
        # Provenance agrees, so only the contradiction itself is left to find.
        manifest_path = store / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        for entry in manifest["provenance"]["eaf_orientation"]["analyses"]:
            if entry["analysis_id"] == panel_analysis:
                entry["outcome"] = "passed"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    result = validate_store(store)

    assert result.failed() == {"analyses.eaf_source"}
    assert any(panel_analysis in error and "reference_panel" in error
               for error in result.errors)


def test_validation_accepts_what_a_panel_analysis_may_record(tmp_path, _marked_seed):
    store = Path(shutil.copytree(_marked_seed, tmp_path / "store.opengwasdb"))
    _set_cells(store, _PANEL[0], {
        "assigned_ancestry": "EUR", "ancestry_assignment_method": "source_trusted_no_af",
        "original_sd_method": "estimated_from_reference_maf", "original_sd": "1.5",
    })
    _set_cells(store, _PANEL[1], {"ancestry_assignment_method": "unassigned"})

    result = validate_store(store)

    assert result.ok, result.errors
    # Reported apart from an Analysis whose own frequencies could not be verified.
    assert not result.of("eaf_orientation.unverified")
    assert len(result.of("eaf_orientation.panel_frequencies")) == len(_PANEL)


def test_an_audit_does_not_check_frequencies_that_are_the_panels(_marked_seed):
    """`audit-eaf-orientation` correlates against a panel too, so a panel Analysis's
    frequencies would pass it whatever its effect direction (ADR 0123)."""
    store = _marked_seed
    assert {a: r["eaf_orientation"] for a, r in _rows(store).items()} == {
        _OWN: "passed", **dict.fromkeys(_PANEL, "unverified")}, "fixture: as built"

    audit = audit_eaf_orientation(store, store.parent / "reference.tsv")

    by_id = {e.analysis_id: e for e in audit.report.evidence}
    assert by_id[_OWN].outcome is EafOrientationOutcome.PASSED
    assert {a: (by_id[a].outcome, by_id[a].panel_frequencies, by_id[a].n_overlap)
            for a in _PANEL} == dict.fromkeys(
        _PANEL, (EafOrientationOutcome.UNVERIFIED, True, 0))
    assert audit.report.unverified == ()
    assert audit.ok
    reference = str(store.parent / "reference.tsv")
    printed = CliRunner().invoke(
        app, ["audit-eaf-orientation", str(store), "--eaf-reference", reference])
    assert printed.exit_code == 0, printed.output
    assert json.loads(printed.output)["panel_frequencies"] == list(_PANEL)


def test_validation_refuses_an_eaf_source_outside_its_vocabulary(tmp_path, _marked_seed):
    store = Path(shutil.copytree(_marked_seed, tmp_path / "store.opengwasdb"))
    _set_cells(store, _OWN, {"eaf_source": "panel"})

    result = validate_store(store)

    assert result.failed() == {"analyses.vocabularies"}
    assert any(_OWN in error and "eaf_source" in error for error in result.errors)


@pytest.mark.parametrize("builder", _BUILDERS)
def test_a_manifest_with_an_unknown_eaf_source_is_refused_naming_its_analysis(
    tmp_path, freqs, builder
):
    sources = _one_study_four_times(tmp_path, freqs)

    with pytest.raises(ValueError, match=f"{_PANEL[0]}.*eaf_source 'panel'"):
        _build_with(builder, tmp_path, freqs, sources, {_PANEL[0]: "panel"}, None, "bad")
    assert not (tmp_path / "bad.opengwasdb").exists()


@pytest.mark.parametrize(
    ("column", "value"),
    [("ancestry_assignment_method", "af_assigned"),
     ("original_sd_method", "estimated_from_source_maf")],
)
def test_a_manifest_row_contradicting_its_panel_frequencies_is_refused_before_reading(
    tmp_path, freqs, column, value
):
    """What validation would refuse in the Store is refused from the manifest, before
    any source is read (ADR 0123)."""
    sources = _one_study_four_times(tmp_path, freqs)
    manifest = dense_manifest(tmp_path / "m.tsv", sources, _PANEL_SOURCE)
    header, *rows = manifest.read_text(encoding="utf-8").splitlines()
    names = header.split("\t")
    if column not in names:
        names.append(column)
        rows = [row + "\t" for row in rows]
    at = names.index(column)
    cells = [row.split("\t") for row in rows]
    cells[1][at] = value  # the first panel Analysis
    if value == "estimated_from_source_maf":
        names.append("original_sd")
        cells = [[*row, "1.5" if i == 1 else ""] for i, row in enumerate(cells)]
    manifest.write_text("\n".join(["\t".join(names), *map("\t".join, cells)]) + "\n",
                        encoding="utf-8")

    with pytest.raises(ValueError, match=f"{_PANEL[0]}.*reference_panel.*{column}={value}"):
        build_dense_from_vcf_manifest(manifest, tmp_path / "s.opengwasdb", store_id="s",
                                      release_id="r")


def test_a_ragged_build_of_only_panel_analyses_reads_none_of_their_records_to_orient(
    tmp_path, monkeypatch, freqs, reference_path
):
    """The orientation check never puts a panel Analysis's records to it, so it does not
    visit them, and the evidence still says the Analysis stores its frequencies."""
    from opengwasdb.layouts.ragged import build_ssf

    visited = 0

    class Counted(list):
        def __iter__(self):
            nonlocal visited
            for item in super().__iter__():
                visited += 1
                yield item

    original = build_ssf._verify_eaf_orientation

    def counting(analytes, per_analysis, *args, **kwargs):
        assert all(per_analysis), "fixture: every Analysis has records"
        return original(analytes, [Counted(recs) for recs in per_analysis], *args, **kwargs)

    monkeypatch.setattr(build_ssf, "_verify_eaf_orientation", counting)
    filtered = tmp_path / "filtered"
    filtered.mkdir()
    sources = {"only": write_ssf(filtered / "only.tsv.gz", freqs, flipped=False, seed=0)}

    store = _build_with(
        "ragged", tmp_path, freqs, sources, {"only": "reference_panel"}, reference_path, "only"
    )

    assert _rows(store)["only"]["eaf_scope"] == "association", "fixture: it stores a frequency"
    assert visited == 0
    assert _evidence(store)["only"]["stores_eaf"] is True
    assert validate_store(store).ok
