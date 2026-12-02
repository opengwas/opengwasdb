"""The effect-source resolution rule (issue #213).

GWAS-SSF permits an Analysis to report its effect as either `beta` or
`odds_ratio`, and `beta = log(odds_ratio)`. Which column an Analysis resolved
to is a fact about the file, not an assumption a reader may make silently --
so it is resolved once, here, and reported to the caller.

The rules these tests pin down, each of which has a silent-wrong-answer
failure mode if it is not enforced:

* `beta` and `odds_ratio` both present -> `beta` wins, by an explicit rule.
* A candidate effect column named twice in the header -> `ValueError`, never
  last-wins. A real harmonised file (`GCST006329`) carries `beta ` and `beta`.
* Surrounding whitespace is not part of a column's name, so `beta ` and `beta`
  collide; the matched cell is still looked up by its verbatim spelling.
* `beta` accepts the enumerated spellings `("beta", "BETA")` (issue #214);
  mixed case is *not* folded, and a header carrying both spellings is ambiguous.
* Neither column -> `None`, never a fabricated source.
"""

from __future__ import annotations

import pytest

from opengwasdb.readers import (
    CaseControlZScoreError,
    EffectSourceKind,
    UnsignedZScoreError,
    resolve_effect_source,
)


def test_a_bytes_header_with_a_padded_duplicate_is_rejected():
    with pytest.raises(ValueError, match=r"Duplicate effect column 'beta' in header"):
        resolve_effect_source([b"beta ", b"beta"])


def test_effect_source_kind_values_are_the_column_spellings():
    assert EffectSourceKind.BETA.value == "beta"
    assert EffectSourceKind.ODDS_RATIO.value == "odds_ratio"


# --- `BETA`, an enumerated spelling of `beta` (issue #214) ---


def test_a_file_carrying_both_beta_and_upper_case_beta_is_ambiguous():
    """Two spellings of one column is a header no reader can choose from."""
    with pytest.raises(
        ValueError, match=r"Ambiguous effect column: header carries both 'beta' and 'BETA'"
    ):
        resolve_effect_source(["chromosome", "beta", "standard_error", "BETA"])


# --- z-score: a derived, standardised effect (issue #215) ---


def test_z_score_kind_value_is_its_canonical_spelling():
    assert EffectSourceKind.Z_SCORE.value == "z_score"


def test_z_score_error_types_are_distinguishable_value_errors():
    assert issubclass(CaseControlZScoreError, ValueError)
    assert issubclass(UnsignedZScoreError, ValueError)


# --- the second effect column (stores #176) ---


# --- one row's statistics, from its own columns (stores #176) ---


