"""#516 / ADR 0120: finished panels of one ancestry joined into one, decomposing nothing.

The oracle is the composite generated in one run from the same sources (`generate_composite`): the
join of its two blocks, each generated as a panel of its own, holds the same files byte for byte
and the same records. Every refusal is made before the destination exists.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest
import test_cpra_panel_ld_store as world
from ogquery.genome import ByteGenome
from ogquery.ld.format import InputError

from opengwasdb.completion.ld_panel import panel_digest
from opengwasdb.ld.build.cpra_panel import BlockSpan, GenotypeStoreSource, generate_panel
from opengwasdb.ld.build.ld_store_source import LdStoreSource
from opengwasdb.ld.build.panel_join import PanelInput, join_panels
from opengwasdb.ld.format.cpra_panel import CpraPanelError

#: `test_cpra_panel_ld_store`'s stores on one genome, and its composite, registered by import.
built, composite = world.built, world.composite
CHR22, PAR = BlockSpan(*world.BLOCK), world.PAR_SPAN
CHR21 = BlockSpan("21", 14_000_000, 16_000_000)

#: The three stores are built in the first test's setup, past ogld's 5 s on a loaded host.
pytestmark = pytest.mark.timeout(60)


@pytest.fixture(scope="module")
def apart(built: dict[str, Path], tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """The composite's two blocks, each a panel of its own: chr22 from the LD Store, PAR1 from the
    Genotype Store; and chr22 from the Genotype Store, which another panel also gives."""
    root = tmp_path_factory.mktemp("apart")
    with LdStoreSource.open(built["ld_store"]) as source:
        generate_panel(source, [CHR22], root / "ld", ancestry="EUR")
    with GenotypeStoreSource.open(built["par_genotypes"]) as genotypes:
        generate_panel(genotypes, [PAR], root / "par", ancestry="EUR")
    with GenotypeStoreSource.open(built["genotypes"]) as genotypes:
        generate_panel(genotypes, [CHR22], root / "gt", ancestry="EUR")
    return {name: root / name / "EUR" for name in ("ld", "par", "gt")}


def _manifest(panel: Path) -> dict[str, Any]:
    record: dict[str, Any] = json.loads((panel / "cpra_panel.json").read_text())["cpra_panel"]
    return record


def _edited(panel: Path, to: Path, edit: Any) -> Path:
    shutil.copytree(panel, to)
    record = _manifest(to)
    edit(record)
    (to / "cpra_panel.json").write_text(json.dumps({"cpra_panel": record}))
    return to


def test_a_join_is_the_composite_generated_in_one_run(
    built: dict[str, Path], composite: Any, apart: dict[str, Path], tmp_path: Path
) -> None:
    whole = _manifest(composite[0] / "EUR")
    made = join_panels([PanelInput(apart["ld"]), PanelInput(apart["par"])], tmp_path / "joined",
                       ancestry="EUR")
    record = made.provenance
    assert record["blocks"] == whole["blocks"] and len(whole["blocks"]) == 2
    assert {block["source"] for block in record["blocks"].values()} == {0, 1}
    assert record["sources"] == whole["sources"]
    assert record["rules"]["ld"] == whole["rules"]["ld"]
    assert [each["chromosomes"] for each in record["rules"]["joined_from"]] == [["22"], ["X"]]
    with ByteGenome.open(built["genome"]) as genome:
        assert made.digest == panel_digest(tmp_path / "joined", "EUR", genome)


def test_a_panel_gives_only_the_chromosomes_asked_of_it(
    composite: Any, apart: dict[str, Path], tmp_path: Path
) -> None:
    """The composite gives X alone, and its LD Store, which gives no block here, is no source."""
    made = join_panels([PanelInput(apart["gt"]), PanelInput(composite[0] / "EUR", ("X",))],
                       tmp_path / "joined", ancestry="EUR")
    kinds = {name: made.provenance["sources"][block["source"]]["kind"]
             for name, block in made.provenance["blocks"].items()}
    assert kinds == {CHR22.name: "genotype_store", PAR.name: "genotype_store"}
    assert len(made.provenance["sources"]) == 2 and set(made.provenance["rules"]["ld"]) == {
        "genotype_store"}


def test_one_source_of_two_panels_is_recorded_once(
    built: dict[str, Path], apart: dict[str, Path], tmp_path: Path
) -> None:
    """As Pan-UKB's chromosomes are, chr21 and chr22 are panels of their own from one source."""
    with LdStoreSource.open(built["ld_store"]) as source:
        generate_panel(source, [CHR21], tmp_path / "chr21", ancestry="EUR")
    made = join_panels([PanelInput(tmp_path / "chr21" / "EUR"), PanelInput(apart["ld"])],
                       tmp_path / "joined", ancestry="EUR")
    assert [source["kind"] for source in made.provenance["sources"]] == ["ld_store"]
    assert {name: block["source"] for name, block in made.provenance["blocks"].items()} == {
        CHR21.name: 0, CHR22.name: 0}


def test_a_source_two_panels_record_differently_is_refused(
    apart: dict[str, Path], tmp_path: Path
) -> None:
    """One digest under two locations: which the joined blocks came from would be a guess."""
    other = _edited(apart["par"], tmp_path / "other" / "EUR", lambda record: record["sources"][
        0].update(digest=_manifest(apart["ld"])["sources"][0]["digest"]))
    with pytest.raises(InputError, match="another records it"):
        join_panels([PanelInput(apart["ld"]), PanelInput(other)], tmp_path / "joined",
                    ancestry="EUR")


@pytest.mark.parametrize(
    ("edit", "named"),
    [
        (lambda r: r.update(ancestry="AFR"), "'AFR', not 'EUR'"),
        (lambda r: r.update(sequence_digest="0" * 64), "Byte Genome"),
        (lambda r: r["rules"].update(stored_variance=0.5), "stored_variance is 0.5"),
        (lambda r: r["rules"].update(mac_min=20), "mac_min is 20"),
    ],
)
def test_an_input_unlike_the_first_is_refused(
    apart: dict[str, Path], tmp_path: Path, edit: Any, named: str
) -> None:
    other = _edited(apart["par"], tmp_path / "other" / "EUR", edit)
    with pytest.raises(InputError, match=named):
        join_panels([PanelInput(apart["ld"]), PanelInput(other)], tmp_path / "joined",
                    ancestry="EUR")
    assert not (tmp_path / "joined").exists()


def test_a_chromosome_two_panels_give_is_refused_naming_both(
    apart: dict[str, Path], tmp_path: Path
) -> None:
    with pytest.raises(InputError, match="chromosome 22 is given by both") as refused:
        join_panels([PanelInput(apart["ld"]), PanelInput(apart["gt"])], tmp_path / "joined",
                    ancestry="EUR")
    assert str(apart["ld"]) in str(refused.value) and str(apart["gt"]) in str(refused.value)


def test_a_chromosome_asked_of_a_panel_without_it_is_refused(
    apart: dict[str, Path], tmp_path: Path
) -> None:
    with pytest.raises(InputError, match="no block on chromosome X"):
        join_panels([PanelInput(apart["ld"], ("22", "X"))], tmp_path / "joined", ancestry="EUR")


def test_a_block_file_changed_since_it_was_made_is_refused_and_nothing_published(
    apart: dict[str, Path], tmp_path: Path
) -> None:
    changed = _edited(apart["par"], tmp_path / "changed" / "EUR", lambda record: None)
    table = next((changed / "X").glob("*.tsv"))
    data = bytearray(table.read_bytes())
    data[-2] ^= 1  # one digit of the last frequency, the size kept
    table.write_bytes(bytes(data))
    with pytest.raises(CpraPanelError, match=table.name):
        join_panels([PanelInput(apart["ld"]), PanelInput(changed)], tmp_path / "joined",
                    ancestry="EUR")
    assert not (tmp_path / "joined" / "EUR").exists()


def test_the_cli_joins_the_chromosomes_named(
    composite: Any, apart: dict[str, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from opengwasdb.ld.cli import main

    argv = ["panel-join", str(tmp_path / "joined"), "--ancestry", "EUR",
            "--panel", str(apart["gt"]), "--panel"]
    assert main([*argv, f"{composite[0] / 'EUR'}="]) == 2
    assert "names no chromosome" in capsys.readouterr().err
    assert main([*argv, f"{composite[0] / 'EUR'}=X"]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert (printed["n_blocks"], len(printed["sources"])) == (2, 2)
