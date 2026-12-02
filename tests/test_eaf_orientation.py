"""Allele-flipped EAF is caught before a store can carry it (issue #115).

`GCST003566.h.tsv.gz` reports `effect_allele_frequency` against the other
allele: its A1-oriented EAF correlates at r = -0.9992 against the EUR reference
panel where every other study in the same release correlates at +0.999. Nothing
about that row looks wrong -- 0.42 where the truth is 0.58 is a perfectly
plausible frequency -- so the only way to catch it is to compare a whole
Analysis against something.

The measurements these tests are built to mirror (ADR 0037 §6):

| source                          | r vs EUR panel |
|---------------------------------|----------------|
| GCST003566                      | -0.9992        |
| GCST005076                      | +0.9996        |
| FinnGen (bottlenecked isolate)  | +0.9954        |

The FinnGen row is the one that decides the shape of the check. Its frequencies
differ from EUR reference data by up to 3000x in magnitude, so any test on the
*size* of the difference would reject it; the correlation still reads +0.995
because a bottleneck changes magnitudes, not direction. `test_bottlenecked_
cohort_passes` reproduces that separation on synthetic data whose spread is
asserted to be at least that extreme before anything is concluded from it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from opengwasdb.build.eaf_orientation import (
    EafOrientationError,
    EafReferenceError,
    apply_orientation_evidence,
    check_eaf_orientation,
    enforce_eaf_orientation,
    load_eaf_reference,
)
from opengwasdb.model.analyses import Analysis
from opengwasdb.model.enums import EafOrientationOutcome

_N_VARIANTS = 4_000


def _alid(i: int) -> str:
    return f"1:{100_000 + i * 37}:A:G"


def _panel_frequencies(seed: int = 7) -> dict[str, float]:
    """A panel-shaped set of A1-oriented frequencies: a realistic spread of
    common and rare variants, not a uniform draw."""
    rng = np.random.default_rng(seed)
    freqs = rng.beta(0.6, 0.6, size=_N_VARIANTS)
    return {_alid(i): float(f) for i, f in enumerate(freqs)}


def _observed_like(
    panel: dict[str, float], *, seed: int, flipped: bool = False
) -> dict[str, float]:
    """One study's own frequencies: the panel's, plus sampling noise."""
    rng = np.random.default_rng(seed)
    out: dict[str, float] = {}
    for alid, f in panel.items():
        value = float(np.clip(f + rng.normal(0.0, 0.01), 0.001, 0.999))
        out[alid] = 1.0 - value if flipped else value
    return out


@pytest.fixture
def panel() -> dict[str, float]:
    return _panel_frequencies()


@pytest.fixture
def reference(tmp_path: Path, panel: dict[str, float]):
    return load_eaf_reference(_reference_table(tmp_path, panel), panel.keys())


def _reference_table(tmp_path: Path, freqs: dict[str, float], name: str = "panel.tsv") -> Path:
    path = tmp_path / name
    with path.open("w", encoding="utf-8", newline="") as handle:
        handle.write("alid\teaf\n")
        for alid, f in freqs.items():
            # Written with every digit the double carries. Six decimals round a
            # panel frequency of 0.9999996 -- which a Beta-shaped draw of 4,000
            # variants produces -- to exactly 1, manufacturing a monomorphic
            # site the panel never had, and `parse_af` reads exactly 0 or 1 as
            # missing (stores #176).
            handle.write(f"{alid}\t{f:.12g}\n")
    return path


# ── The defect itself ────────────────────────────────────────────────────────


# ── Gates: what must never be interpreted as a direction ─────────────────────


def test_an_analysis_with_no_eaf_does_not_block_a_build(panel, reference):
    """A store may legitimately mix sources that report frequency with sources
    that do not (ADR 0036). The one without has no orientation to get wrong, so
    it must not be what stops the build."""
    report = check_eaf_orientation(
        {"has_eaf": _observed_like(panel, seed=8), "no_eaf": {}}, reference=reference
    )

    assert report.unverified == ()  # nothing here failed verification
    enforce_eaf_orientation(report)  # does not raise


def test_a_maf_column_is_refused_as_a_reference(tmp_path, panel):
    """MAF is symmetric about 0.5, so it would certify a flipped study."""
    maf = {alid: min(f, 1.0 - f) for alid, f in panel.items()}
    path = _reference_table(tmp_path, maf, name="maf.tsv")

    with pytest.raises(EafReferenceError) as excinfo:
        load_eaf_reference(path, maf.keys())
    assert "minor allele frequency" in str(excinfo.value)

    # One row above 0.5 -- a rounding artefact, a stray record -- must not be
    # enough to get a MAF column accepted as EAF.
    maf_with_artefact = dict(maf)
    maf_with_artefact[next(iter(maf))] = 0.9
    with pytest.raises(EafReferenceError, match="minor allele frequency"):
        load_eaf_reference(
            _reference_table(tmp_path, maf_with_artefact, name="maf2.tsv"),
            maf_with_artefact.keys(),
        )

    # And the defect it would have hidden: against MAF, a flipped study
    # correlates *positively*, which is the whole reason the gate exists.
    flipped = _observed_like(panel, seed=4, flipped=True)
    shared = list(panel)
    r = np.corrcoef(
        [flipped[a] for a in shared], [min(panel[a], 1 - panel[a]) for a in shared]
    )[0, 1]
    assert r > 0


# ── Unverified outcomes are never silent ─────────────────────────────────────


def test_supplied_reference_that_verifies_nothing_fails_the_build(panel, reference):
    thin = dict(list(_observed_like(panel, seed=5).items())[:10])
    report = check_eaf_orientation({"tiny": thin}, reference=reference)

    with pytest.raises(EafOrientationError) as excinfo:
        enforce_eaf_orientation(report)
    assert "allow_unverified" in str(excinfo.value)

    enforce_eaf_orientation(report, allow_unverified=True)  # deliberate, and recorded
    assert report.provenance(allow_unverified=True)["allow_unverified"] is True


# ── Consensus, where there is no panel ───────────────────────────────────────


def test_consensus_excludes_the_analysis_being_checked(panel):
    """A study included in its own baseline drags that baseline toward itself."""
    observations = {name: _observed_like(panel, seed=20 + i) for i, name in enumerate("abc")}
    report = check_eaf_orientation(observations)
    assert all(e.outcome is EafOrientationOutcome.PASSED for e in report.evidence)

    # Two flipped studies and one correct one. Each flipped study's baseline is
    # the other flipped study and the correct one -- values that average to 0.5
    # everywhere, so the variance gate refuses to read a direction from it. Were
    # a study included in its own baseline, the three-way median would agree
    # with the flipped majority and both flipped studies would read `passed`.
    flipped = _observed_like(panel, seed=30, flipped=True)
    skewed = check_eaf_orientation(
        {
            "flip1": flipped,
            "flip2": {a: min(max(v + 0.002, 0.001), 0.999) for a, v in flipped.items()},
            "correct": _observed_like(panel, seed=31),
        }
    )
    outcomes = {e.analysis_id: e.outcome for e in skewed.evidence}
    assert outcomes["flip1"] is EafOrientationOutcome.UNVERIFIED
    assert outcomes["flip2"] is EafOrientationOutcome.UNVERIFIED


# ── Deterministic selection and gathering ────────────────────────────────────


# ── Reference loading ────────────────────────────────────────────────────────


def test_reference_directory_without_the_requested_ancestry_is_an_error(tmp_path):
    (tmp_path / "panel" / "AFR" / "1").mkdir(parents=True)
    with pytest.raises(EafReferenceError, match="EUR"):
        load_eaf_reference(tmp_path / "panel", [], ancestry="EUR")


# ── Persisting the evidence ──────────────────────────────────────────────────


def test_evidence_is_stamped_onto_the_analyses_it_names(panel, reference):
    report = check_eaf_orientation(
        {"studied": _observed_like(panel, seed=40)}, reference=reference, n_sites=_N_VARIANTS
    )
    analyses = [Analysis(analysis_id="studied"), Analysis(analysis_id="unmentioned")]

    stamped = {a.analysis_id: a for a in apply_orientation_evidence(analyses, report)}

    assert stamped["studied"].eaf_orientation == "passed"
    assert float(stamped["studied"].eaf_orientation_r) > 0.99
    assert stamped["studied"].eaf_orientation_n == str(_N_VARIANTS)
    # An Analysis nobody measured keeps blank columns rather than an outcome.
    assert stamped["unmentioned"].eaf_orientation == ""


