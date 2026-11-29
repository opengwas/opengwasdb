"""The alignment tool's done-when (#518): its CPRAs are a built 0.4.0 Store's rows.

`to-cpra`'s `cpra` for each source row equals, by string, the CPRA the Store holds for it,
and `effect_is_alt` agrees with the Store's REF/ALT: a statistic the source signs for `a1` is
stored as it is where `a1` is ALT and negated where `a1` is REF.

#517's builders lane writes format 0.4.0 in parallel, so `build-dense --byte-genome` does not
exist yet; until it lands the test fails where the build is refused and is `xfail`, strictly:
when #517 merges it passes, which fails the run until this marker is removed.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
from dense_sources import write_dense_manifest
from ogquery.genome import write_byte_genome
from typer.testing import CliRunner

from opengwasdb.cli.main import app
from opengwasdb.variants.naming import to_cpra

#: The genome the fixture source's variants (1:100 A/G, 1:200 T/C, 1:300 G/A) are read on:
#: every base A but a C at 200, so REF is A, C and A at the three sites.
_GENOME = ["A" * 199 + "C" + "A" * 199]


@pytest.mark.xfail(
    strict=True,
    reason="needs #517's builders lane: a 0.4.0 Store from `build-dense --byte-genome`",
)
def test_to_cpra_is_what_a_0_4_0_store_holds(tmp_path: Path, source_path: Path) -> None:
    genome = write_byte_genome(
        tmp_path / "g.bytes", [("1", _GENOME)], assembly="GRCh38", provenance={}
    )
    store = tmp_path / "store.opengwasdb"
    built = CliRunner().invoke(
        app,
        [
            "build-dense", str(store), "--manifest", str(write_dense_manifest(source_path)),
            "--admission-record", f"{store}.admission", "--byte-genome", str(genome),
            "--store-id", "round-trip", "--release-id", "v1",
        ],
    )
    assert built.exit_code == 0, built.output
    manifest = json.loads((store / "manifest.json").read_text())
    assert manifest["format_version"] == "0.4.0"

    with source_path.open(newline="") as handle:
        source = list(csv.DictReader(handle, delimiter="\t"))
    from ogquery.genome import ByteGenome

    with ByteGenome.open(genome) as held:
        aligned = to_cpra(
            held, [r["chromosome"] for r in source],
            np.array([int(r["position"]) for r in source]),
            [r["effect_allele"] for r in source], [r["other_allele"] for r in source],
        )
    assert aligned.status.tolist() == ["ok"] * len(source)

    for row, cpra, ref, alt, effect_is_alt in zip(
        source, aligned.cpra.tolist(), aligned.ref.tolist(), aligned.alt.tolist(),
        aligned.effect_is_alt.tolist(), strict=True,
    ):
        stored = _stored_rows(store, cpra)
        held = stored[row["analysis_id"]]
        assert held["cpra"] == cpra  # by string
        assert cpra.split(":")[2:] == [ref, alt]
        assert effect_is_alt == (row["effect_allele"] == alt)
        # The Store signs for ALT: the source's z, negated where its effect allele is REF.
        assert float(held["z"]) == float(row["z"]) * (1 if effect_is_alt else -1)


def _stored_rows(store: Path, cpra: str) -> dict[str, dict[str, str]]:
    """The Store's rows for ``cpra`` by Analysis, as `query-phewas` prints them (the variant
    column is `cpra` from 0.4.0)."""
    result = CliRunner().invoke(app, ["query-phewas", str(store), cpra])
    assert result.exit_code == 0, result.output
    lines = result.stdout.strip("\n").split("\n")
    header = lines[0].split("\t")
    renamed = ["cpra" if name == "alid" else name for name in header]
    return {
        cells[0]: dict(zip(renamed, cells, strict=True))
        for cells in (line.split("\t") for line in lines[1:])
    }
