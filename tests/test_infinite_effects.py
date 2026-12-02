"""D4 on every reader (issue #357): an explicitly infinite effect is `z_nonfinite`.

An infinite EZ, ES or beta is a value the source reports. Each reader keeps it
infinite through to Association Admission, which drops and logs the row as
`z_nonfinite`, rather than replacing an infinite EZ by ES/SE or reading an
infinite beta as no effect (`effect_missing`).
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pytest

from opengwasdb.admission import AnalysisRules, Reason, SourceRows, counting_gate
from opengwasdb.readers import GwasSsfReader
from opengwasdb.readers.column_map import load_column_map
from opengwasdb.readers.column_map_reader import ColumnMapReader
from opengwasdb.readers.interface import ReaderAssociation


def _judged(associations: Iterable[ReaderAssociation]) -> dict[Reason, int]:
    """What a gate with no declared filter drops of a reader's stream, by reason."""
    rows = list(associations)
    gate = counting_gate(AnalysisRules("test"))
    gate.source_rows(
        SourceRows(
            eaf=np.full(len(rows), np.nan),
            se=np.array([row.se for row in rows], dtype=np.float64),
            z=np.array([row.z for row in rows], dtype=np.float64),
            keys_at=lambda positions: [str(rows[i].position) for i in positions.tolist()],
        )
    )
    assert gate.counts.examined == len(rows) > 0, "the fixture must reach the gate"
    return dict(gate.counts.dropped)


def _finngen(path: Path, betas: list[str]) -> Path:
    header = "#chrom\tpos\tref\talt\trsids\tnearest_genes\tpval\tmlogp\tbeta\tsebeta\taf_alt"
    rows = [
        f"1\t{100 * (i + 1)}\tA\tG\t\t\t0.5\t0.3\t{beta}\t0.1\t0.3" for i, beta in enumerate(betas)
    ]
    path.write_text("\n".join([header, *rows]) + "\n", encoding="utf-8")
    return path


def _gwas_ssf(path: Path, betas: list[str]) -> Path:
    header = (
        "chromosome\tbase_pair_location\teffect_allele\tother_allele\tbeta"
        "\tstandard_error\teffect_allele_frequency\tp_value"
    )
    rows = [f"1\t{100 * (i + 1)}\tG\tA\t{beta}\t0.1\t0.3\t0.5" for i, beta in enumerate(betas)]
    path.write_text("\n".join([header, *rows]) + "\n", encoding="utf-8")
    return path


#: An infinite beta either way, an absent one, and a finite one.
BETAS = ["inf", "-Infinity", "NA", "0.2"]
EXPECTED = {Reason.Z_NONFINITE: 2, Reason.EFFECT_MISSING: 1}


@pytest.mark.parametrize("through_map", [False, True], ids=["reader", "column-map"])
def test_an_infinite_beta_is_z_nonfinite_in_gwas_ssf(tmp_path: Path, through_map: bool):
    source = _gwas_ssf(tmp_path / "ssf.tsv", BETAS)
    reader = (
        ColumnMapReader(source, load_column_map("gwas-ssf"))
        if through_map
        else GwasSsfReader(source)
    )

    assert _judged(reader.stream_associations()) == EXPECTED


def _gwas_ssf_with_odds_ratio(path: Path) -> Path:
    """An infinite beta beside a usable odds ratio, an absent beta beside one,
    and a plain beta: the second column is ADR 0055's per-row fallback."""
    path.write_text(
        "chromosome\tbase_pair_location\teffect_allele\tother_allele\tbeta\todds_ratio"
        "\tstandard_error\teffect_allele_frequency\tp_value\n"
        "1\t100\tG\tA\tinf\t1.2\t0.1\t0.3\t0.5\n"
        "1\t200\tG\tA\tNA\t1.2\t0.1\t0.3\t0.5\n"
        "1\t300\tG\tA\t0.2\t1.2\t0.1\t0.3\t0.5\n",
        encoding="utf-8",
    )
    return path


@pytest.mark.parametrize("through_map", [True], ids=["column-map"])
def test_an_infinite_beta_is_not_replaced_by_the_odds_ratio_fallback(
    tmp_path: Path, through_map: bool
):
    """The fallback recovers an effect the row does not report. An infinite
    beta is reported, so the association keeps it and Admission drops the row,
    where the odds ratio's finite z used to be admitted."""
    source = _gwas_ssf_with_odds_ratio(tmp_path / "ssf.tsv")
    reader = (
        ColumnMapReader(source, load_column_map("gwas-ssf"))
        if through_map
        else GwasSsfReader(source)
    )

    associations = list(reader.stream_associations())

    assert [a.position for a in associations] == [100, 200, 300]
    assert np.isinf(associations[0].z)
    assert np.isfinite([a.z for a in associations[1:]]).all()
    assert _judged(associations) == {Reason.Z_NONFINITE: 1}


