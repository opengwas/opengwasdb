"""`rescale-effects` puts an Analysis on the SD Units of a trait whose SD is known, reading no
cell (ADR 0122, amendment of 30 December 2026)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from opengwasdb.store import effect_rescale
from opengwasdb.store.effect_rescale import EffectRescaleRefusal, rescale_effects
from opengwasdb.store.known_sd import faults
from opengwasdb.validation.validate import validate_store
from tests.dbsnp_writer_fixtures import genome as genome
from tests.test_effect_rescale import _manifest, _rows, _values, named_row, write_named
from tests.test_effect_rescale import mistaken as mistaken

INTERACTION = {"effect_type": "interaction", "effect_exposure": "sex"}
PUBLISHED = "an SD of 17.5 mmHg, table S2"
STANDARDISED = "residuals rank-transformed to normality"


def known(analysis_id: str, sd: str, evidence: str, **columns: str) -> dict[str, str]:
    return named_row(analysis_id, "known_sd", trait_sd=sd, trait_sd_evidence=evidence, **columns)


def test_an_interaction_ends_per_its_traits_published_sd_or_declared_standardised(
    mistaken: Path, tmp_path: Path
) -> None:
    """`d` was divided by 0.4 and `e` by nothing. No basis that reads cells takes an
    interaction, so neither row is measured, and both are labelled in the same run."""
    table = write_named(tmp_path / "t.tsv", [
        known("e", "17.5", PUBLISHED, **INTERACTION),
        known("d", "1", STANDARDISED, **INTERACTION)])
    run = rescale_effects(mistaken, table, into=tmp_path / "fixed")
    factors = {plan.analysis_id: plan.factor for plan in run.analyses}
    assert factors == {"e": pytest.approx(1 / 17.5), "d": pytest.approx(0.4)}
    assert all(plan.implied is None for plan in run.analyses)
    was, now = _rows(mistaken), _rows(tmp_path / "fixed")
    assert {k: v for k, v in now["e"].items() if v != was["e"].get(k, "")} == {
        "original_sd": "17.5", "original_sd_method": "source_provided", **INTERACTION}
    assert now["e"]["original_sd_dispersion"] == ""
    assert (now["d"]["original_sd"], now["d"]["original_sd_method"]) == (
        "", "declared_standardised")
    each = np.array([1.0, 1.0, 1.0, factors["d"], factors["e"]])
    for array in effect_rescale.se_arrays(mistaken):
        if array.layout == "grid":
            before, after = _values(mistaken, array), _values(tmp_path / "fixed", array)
            np.testing.assert_allclose(
                after, before * each[None, : before.shape[1]], rtol=2e-3, equal_nan=True)
    assert validate_store(tmp_path / "fixed").ok

    record = _manifest(tmp_path / "fixed")["provenance"]["effect_rescale"]
    assert effect_rescale.record_faults(record) == []
    line = next(x for x in record["analyses"] if x["analysis_id"] == "e")
    assert (line["trait_sd"], line["trait_sd_evidence"]) == ("17.5", PUBLISHED)
    for broken in ({**line, "trait_sd": "17.6"}, {**line, "factor": 1.0},
                   {**line, "trait_sd_evidence": "an SD of 18"},
                   {k: v for k, v in line.items() if k != "trait_sd_evidence"},
                   {**line, "to": {**line["to"], "original_sd": "18"}},
                   {**line, "basis": "undo_sd"}):
        assert effect_rescale.record_faults({**record, "analyses": [broken]}), broken


@pytest.mark.parametrize("row, message", [
    (known("a", "17.5", PUBLISHED), "divided by an SD its source provided already"),
    (known("a", "", PUBLISHED), "is no SD: a plain positive decimal"),
    (known("a", "0", "an SD of 0"), "is no SD"),
    (known("a", "17.50", "an SD of 17.50"), "is no SD"),
    (known("a", "17.5", ""), "not where that SD is stated"),
    (known("a", "17.5", "an SD of 117.5 or 17.56"), "does not state its trait_sd 17.5"),
    (known("a", "17.5", PUBLISHED, stored_effect_scale="log_or", n_cases="5", n_controls="5"),
     "corrects the SD of an 'sd' Analysis, not 'sd' to 'log_or'"),
    (known("c", "17.5", PUBLISHED), "corrects the SD of an 'sd' Analysis, not 'log_or' to 'sd'"),
    ({**known("a", "17.5", PUBLISHED), "basis": "undo_sd", "stored_effect_scale": "log_or",
      "n_cases": "5", "n_controls": "5"}, "are stated for known_sd only"),
])  # fmt: skip
def test_a_row_without_a_stated_sd_is_refused_by_name(
    mistaken: Path, tmp_path: Path, row: dict[str, str], message: str
) -> None:
    with pytest.raises(EffectRescaleRefusal, match=message):
        rescale_effects(mistaken, write_named(tmp_path / "t.tsv", [row]), plan_only=True)


def test_evidence_states_the_number_itself() -> None:
    assert faults("0.38", "pooled SD of ln(HDL-C) 0.38.") == []
    assert faults("1", STANDARDISED) == []
    assert faults("0.38", "0.381") and faults("0.38", "10.38") and faults(1, STANDARDISED)
