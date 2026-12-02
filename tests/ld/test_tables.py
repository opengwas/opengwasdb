"""The parts of the skeleton that are built: result tables, BuildInputs, LDStore's facts, the CLI.

These are containers and plumbing, implemented with the skeleton because every ticket
uses them. The queries that fill them are tests/ld/contract/'s.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import opengwasdb.ld
from opengwasdb.ld import cli
from opengwasdb.ld.store import Partners


def test_partners_refuses_an_indptr_that_does_not_end_at_its_entries() -> None:
    one = np.array([5], dtype=np.int64)
    ok = Partners(
        indptr=np.array([0, 1, 1], dtype=np.int64), partner=one, r=np.array([0.5]), distance=one
    )
    assert len(ok) == 2
    with pytest.raises(ValueError, match="indptr"):
        Partners(
            indptr=np.array([0, 2], dtype=np.int64), partner=one, r=np.array([0.5]), distance=one
        )
    with pytest.raises(ValueError, match="distance"):
        Partners(
            indptr=np.array([0, 1], dtype=np.int64),
            partner=one,
            r=np.array([0.5]),
            distance=np.array([5, 6], dtype=np.int64),
        )


def build_inputs(**overrides: Any) -> opengwasdb.ld.BuildInputs:
    fields: dict[str, Any] = {
        "pgen": (Path("chr22.pgen"),),
        "keep": Path("EUR.keep"),
        "pcs": Path("pcs.eigenvec"),
        "pc_source": "gnomAD v3.1.2 hgdp_tgp_meta.subcontinental_pca.pca_scores",
        "panel_id": "hgdp1kgp-v2-EUR",
        "ancestry": "EUR",
        "genotype_source": "gnomAD v3.1.2 HGDP+1kG",
        "r_scale": 511,
        "t_partner": 0.01,
        "byte_genome": Path("GRCh38.primary.bytes"),
    }
    return opengwasdb.ld.BuildInputs(**{**fields, **overrides})


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"pgen": ()}, "pgen"),
        ({"k": -1}, "negative"),
        ({"k_min": 11}, "k_min"),
        ({"k_min": -1}, "k_min"),
    ],
)
def test_build_inputs_refuse_what_cannot_be_built(overrides: dict[str, Any], message: str) -> None:
    with pytest.raises(opengwasdb.ld.InputError, match=message):
        build_inputs(**overrides)


def test_the_cli_reports_each_rule_and_fails_on_any_finding(
    capsys: pytest.CaptureFixture[str],
) -> None:
    passing: dict[str, list[opengwasdb.ld.Finding]] = {"near.codes": [], "index.symmetric": []}
    assert cli.report(passing) == 0
    one = opengwasdb.ld.Finding("index.symmetric", "22:5", "one direction only")
    assert cli.report({**passing, "index.symmetric": [one]}) == 1
    out = capsys.readouterr().out
    assert "ok   near.codes" in out
    assert "FAIL index.symmetric" in out
    assert "22:5: one direction only" in out


BUILD_ARGS = ["build", "out", "--pgen", "x.pgen", "--keep", "k", "--pcs", "p.eigenvec"]
BUILD_ARGS += ["--pc-source", "s", "--panel-id", "p", "--ancestry", "EUR", "--genotype-source", "g"]
BUILD_ARGS += ["--r-scale", "511", "--t-partner", "0.01", "--byte-genome", "g.bytes"]


def test_the_cli_lets_any_other_fault_propagate(monkeypatch: pytest.MonkeyPatch) -> None:
    # A ValueError from inside the build, such as quantise refusing r = 1.3, is a builder
    # fault: exit 2 ("an input it cannot use") would hide it.
    def fault(inputs: object, out: object, threads: int = 1) -> None:
        raise ValueError("not a correlation, so it has no code: [1.3]")

    monkeypatch.setattr(cli, "build", fault)
    with pytest.raises(ValueError, match="not a correlation"):
        cli.main(BUILD_ARGS)


# ------------------------------------------------------------------ the build's scale (ogld#16)


def test_a_build_with_no_partner_threshold_is_refused_naming_what_is_missing(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # A build input with no default (ADR 0097, D3): each Source Panel's build names its own, and
    # the store refuses one above t_far once the panel's n and k give it (partner-rows §3).
    field = next(f for f in dataclasses.fields(opengwasdb.ld.BuildInputs) if f.name == "t_partner")
    assert field.default is dataclasses.MISSING
    given = {
        f.name: getattr(build_inputs(), f.name)
        for f in dataclasses.fields(opengwasdb.ld.BuildInputs)
    }
    del given["t_partner"]
    with pytest.raises(TypeError, match="t_partner"):
        opengwasdb.ld.BuildInputs(**given)
    unset = BUILD_ARGS[: BUILD_ARGS.index("--t-partner")]
    with pytest.raises(SystemExit) as refused:
        cli.main(unset)
    assert refused.value.code == 2
    assert "Missing option '--t-partner'" in capsys.readouterr().err
    with pytest.raises(opengwasdb.ld.InputError, match="t_partner is the r²"):
        opengwasdb.ld.BuildInputs(**{**given, "t_partner": float("nan")})
