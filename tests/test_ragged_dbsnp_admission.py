"""Refuse incomplete or mismatched Ragged writer references before staging."""

from __future__ import annotations

from pathlib import Path

import pytest

from opengwasdb.admission.record import admission_record_for
from opengwasdb.layouts.ragged.build_besd import build_ragged_from_besd
from opengwasdb.layouts.ragged.build_ssf import build_ragged_from_ssf
from opengwasdb.variants.dbsnp import DbsnpError
from tests.dbsnp_writer_fixtures import dbsnp_writer_table, primary_genome


@pytest.fixture(scope="module")
def reference_pair(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    root = tmp_path_factory.mktemp("ragged-naming")
    genome = primary_genome(root / "grch38.bytes")
    return genome, dbsnp_writer_table(root / "dbsnp", genome)


@pytest.mark.parametrize("layout", ["ssf", "besd"])
@pytest.mark.parametrize("bad_input", ["genome-only", "dbsnp-only", "different-genome"])
def test_refusals_preserve_the_destination_and_admission(
    tmp_path: Path, reference_pair: tuple[Path, Path], layout: str, bad_input: str,
) -> None:
    genome: Path | None
    table: Path | None
    genome, table = reference_pair
    match = "--dbsnp and --byte-genome must be supplied together"
    if bad_input == "genome-only":
        table = None
    elif bad_input == "dbsnp-only":
        genome = None
    else:
        genome = primary_genome(tmp_path / "different.bytes", changed=True)
        match = "Byte Genome sequence digest"

    target = tmp_path / "existing.opengwasdb"
    admission = admission_record_for(target)
    for directory in (target, admission):
        directory.mkdir()
        (directory / "previous").write_bytes(b"present before the request")
    before = sorted(tmp_path.rglob("*"))

    # Missing sources show that the refusal happens before source access.
    with pytest.raises(DbsnpError, match=match):
        if layout == "ssf":
            build_ragged_from_ssf(
                tmp_path / "absent.tsv", tmp_path / "filtered", target,
                store_id="test", release_id="r1", association_coverage="cis",
                overwrite=True, byte_genome=genome, dbsnp=table,
            )
        else:
            build_ragged_from_besd(
                tmp_path / "absent", target, store_id="test", release_id="r1",
                association_coverage="cis", overwrite=True, byte_genome=genome, dbsnp=table,
            )
    assert sorted(tmp_path.rglob("*")) == before
    assert all(
        (directory / "previous").read_bytes() == b"present before the request"
        for directory in (target, admission)
    )
