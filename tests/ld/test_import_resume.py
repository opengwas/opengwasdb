"""Chromosome restart and deletion at the public import seam (opengwas/ogld#93)."""

import socket
from dataclasses import replace
from pathlib import Path

import pytest
import zarr
from fasta_genome import fasta_genome
from import_cli_args import required_import_args

import opengwasdb.ld
from opengwasdb.ld.build.importing import run
from opengwasdb.ld.build.importing.run import ImportInputs, import_panukb
from opengwasdb.ld.cli import main

FIXTURE = Path(__file__).parent / "data" / "panukb"


def fixture_inputs(work: Path) -> ImportInputs:
    """The worked Pan-UKB fixture's import (chromosomes 1 and 2), its work directory `work`."""
    return ImportInputs(
        metadata=FIXTURE / "metadata.json",
        variants=FIXTURE / "variants.tsv",
        chain=FIXTURE / "identity.chain",
        byte_genome=fasta_genome(FIXTURE / "reference.fa.gz"),
        ledger=FIXTURE / "ledger.json",
        parts=FIXTURE,
        work=work,
    )


@pytest.fixture(scope="module")
def complete_import(tmp_path_factory):
    root = tmp_path_factory.mktemp("complete-import")
    inputs = fixture_inputs(root / "work")
    import_panukb(inputs, root / "complete.store")
    return inputs, root / "complete.store"


def test_restart_refuses_a_closed_chromosome_claiming_another_panel(
    complete_import, tmp_path
) -> None:
    original, _ = complete_import
    inputs = replace(original, work=tmp_path / "work")

    def interrupt(_name):
        raise InterruptedError("after close")

    out = tmp_path / "resumed.store"
    with pytest.raises(InterruptedError, match="after close"):
        import_panukb(inputs, out, on_chromosome=interrupt)
    root = zarr.open_group(str(inputs.work / "1.store"), mode="r+")
    record = dict(root.attrs["ld_store"])
    record["panel"]["id"] = "another-panel"
    root.attrs["ld_store"] = record
    with pytest.raises(ValueError, match="panel"):
        import_panukb(inputs, out)
    assert not out.exists()


def test_restart_rebuilds_chromosome_interrupted_before_root_metadata(
    complete_import, tmp_path
) -> None:
    original, _ = complete_import
    work = tmp_path / "work"
    unfinished = work / "1.store"
    unfinished.mkdir(parents=True)
    assert not (unfinished / "zarr.json").exists()
    out = tmp_path / "resumed.store"
    import_panukb(replace(original, work=work), out)
    with opengwasdb.ld.open(out) as store:
        assert store.provenance["n_variants"] == 6


# ------------------------------------------------------------------

# `opengwasdb ld import --plan-only`: the plan and lifted tables, with no network.
#
# opengwas/opengwasdb-stores#542.
#
# A plan-only run writes `WORK/plan.json` and each `<chr>.lifted.npz`, then exits. It lists no
# bucket and downloads nothing, and it never creates OUT. Its plan is the plan a full import
# makes: a full import of the same command resumes from it.


def import_args(out: Path, work: Path, *extra: str) -> list[str]:
    """The small import, with no ledger and no supplied parts: a full run lists the bucket."""
    return [
        *required_import_args(out, work),
        *extra,
    ]


class NetworkTouched(AssertionError):
    pass


@pytest.fixture
def no_network(monkeypatch):
    """Every way the import reaches the bucket raises, and each attempt is counted.

    Making the fetcher touches no network, so `PinnedHttps()` returns a fetch that raises
    when called: a full import whose ledger and parts are all supplied never calls it.
    """
    touched: list[str] = []

    def refuse(what):
        def call(*args, **kwargs):
            touched.append(what)
            raise NetworkTouched(what)

        return call

    monkeypatch.setattr(run, "PinnedHttps", lambda: refuse("fetch"))
    monkeypatch.setattr(run, "inventory", refuse("inventory"))
    monkeypatch.setattr(socket, "create_connection", refuse("socket.create_connection"))
    monkeypatch.setattr(socket, "getaddrinfo", refuse("socket.getaddrinfo"))
    return touched


def test_plan_only_refuses_a_work_directory_pinning_other_inputs(
    tmp_path, capsys, no_network
) -> None:
    out, work = tmp_path / "import.store", tmp_path / "work"
    assert main(import_args(out, work, "--plan-only")) == 0
    capsys.readouterr()
    assert main(import_args(out, work, "--plan-only", "--far-target-bp", "9000000")) == 2
    assert "pins different inputs" in capsys.readouterr().err
    assert no_network == []


def test_plan_only_refuses_an_output_that_exists(tmp_path, capsys, no_network) -> None:
    out, work = tmp_path / "import.store", tmp_path / "work"
    out.mkdir()
    assert main(import_args(out, work, "--plan-only")) == 2
    assert "exists" in capsys.readouterr().err
    assert not (work / "plan.json").exists()
    assert no_network == []
