"""#519: an Analysis's chromosome MT rows clump against its ancestry's MT Store, as Y's do.

MT is built from its own keep, the unrelated keep less the samples with no chrM call (owner's
ruling, 28 November 2026), and a store has one sample axis (ADR 0109 decision 5), so MT sits in
a Store of its own: the MT Store, of either sex. `opengwasdb clump` takes it per ancestry
beside the ancestry's LD Store (`--ld-store-mt`), and routes MT rows as it routes Y rows to a
Y Store (`test_clump_y`): through one owner, parameterised by the chromosome.

The stores are real builds from the Test Panel's chr22 calls relabelled (`test_build_ploidy`);
the expected leads come from `LDStore.clump` called directly on the MT Store.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import build_fixtures as fx
import numpy as np
import panel_genome
import pytest
from ogquery.ld.query.ldstore import open as open_ld_store
from ogquery.ld.store import StoreReader
from test_build_ploidy import (
    N,
    chr22,
    hemizygous,
    males_keep,
    mt_positions,
    write,
    x_calls,
)
from test_clump_y import ANCESTRY, ROWS, _rewritten, dense_of, slice_of
from typer.testing import CliRunner

import opengwasdb.ld
from opengwasdb.cli.main import app
from opengwasdb.clumps import (
    ABSENT,
    HAPLOID_MT,
    KB,
    ClumpRefusal,
    MappedLDStore,
    _clump_routed,
    close_ld_stores,
    open_haploid_ld_stores,
    open_ld_stores,
)
from opengwasdb.ld.build import build_genotypes


def _mt_calls() -> np.ndarray:
    """chr22's calls, haploid in everyone (coded 0/2), as MT's are."""
    return hemizygous(fx.hard_calls()[chr22()], np.ones(N, dtype=np.bool_))


@pytest.fixture(scope="module")
def stores(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """An LD Store of X, an LD Store of X and MT together, an MT Store (an LD Store) and an MT
    Genotype Store, each of both sexes from the Test Panel's keep, and a males-only Y Store.
    Built once."""
    root = tmp_path_factory.mktemp("clump_mt")
    x = write(root / "x", "X", x_calls())
    mt = write(root / "mt", "MT", _mt_calls(), positions=mt_positions())
    y = write(root / "y", "Y", _mt_calls())
    placed = panel_genome.records((x, mt, y))
    held = {chrom for chrom, _, _ in placed}
    primary = (*map(str, range(1, 23)), "X", "Y", "MT")
    other_contigs = [(chrom, 1, "A") for chrom in primary if chrom not in held]
    genome = panel_genome.write_genome(root / "genome.bytes", [*placed, *other_contigs])
    opengwasdb.ld.build(fx.inputs(x, byte_genome=genome), root / "genome")
    opengwasdb.ld.build(fx.inputs(x, pgen=(x, mt), byte_genome=genome), root / "genome_mt")
    opengwasdb.ld.build(fx.inputs(mt, byte_genome=genome), root / "mt_store")
    build_genotypes(fx.inputs(mt, byte_genome=genome), root / "mt_genotypes")
    opengwasdb.ld.build(fx.inputs(y, keep=males_keep(root), byte_genome=genome), root / "y_store")
    return {
        **{
            name: root / name
            for name in ("genome", "genome_mt", "mt_store", "mt_genotypes", "y_store")
        },
        "byte_genome": genome,
    }


def _assembly(store: Path) -> str:
    with open_ld_store(store) as ld:
        return str(ld.provenance["reference_assembly"])


@pytest.fixture
def mapped(stores: dict[str, Path]) -> Iterator[dict[str, MappedLDStore]]:
    opened = open_ld_stores(
        {ANCESTRY: stores["genome"]}, reference_assembly=_assembly(stores["genome"])
    )
    yield opened
    close_ld_stores(opened)


def _open_mt(location: Path, mapped: dict[str, MappedLDStore]) -> dict[str, MappedLDStore]:
    return open_haploid_ld_stores(
        HAPLOID_MT, {ANCESTRY: location}, mapped, reference_assembly=_assembly(location)
    )


def test_without_an_mt_store_an_analysis_s_mt_rows_are_absent(
    stores: dict[str, Path], mapped: dict[str, MappedLDStore]
) -> None:
    part, identity = slice_of(stores["genome"], "X", stores["mt_store"], "MT")
    lead, _ = _clump_routed(part, identity, mapped[ANCESTRY], {HAPLOID_MT.chromosome: None})
    assert (lead[:ROWS] >= 0).all(), "every X row is clumped against the LD Store"
    assert (lead[ROWS:] == ABSENT).all(), "the LD Store holds no MT"


@pytest.mark.parametrize(
    ("which", "chromosome", "option"),
    [("genome_mt", "MT", "--ld-store-mt")],
)
def test_an_ld_store_holding_y_or_mt_is_refused_as_an_ld_store(
    stores: dict[str, Path], which: str, chromosome: str, option: str
) -> None:
    """A Y or MT row clumps only against its own store, so an LD Store holding Y or MT would have
    those rows marked absent where 0.29.0 clumped them: it is refused, naming the store, the
    chromosome and the option that takes it (standards review 1, round 1)."""
    with StoreReader.open(stores[which]) as reader:
        alids = reader.variants(np.arange(reader.provenance["n_variants"], dtype=np.int64)).keys
    names = [a for a in alids.tolist() if a.startswith(f"{chromosome}:")]
    with open_ld_store(stores[which]) as ld:
        found = ld.clump(names[:ROWS], np.arange(ROWS, 0, -1, dtype=np.float64), r2=ld.t_far, kb=KB)
    assert names and len(found.absent) == 0, f"the store itself would clump its {chromosome} rows"
    with pytest.raises(ClumpRefusal) as refused:
        open_ld_stores({ANCESTRY: stores[which]}, reference_assembly=_assembly(stores[which]))
    message = str(refused.value)
    assert str(stores[which]) in message and f"holds {chromosome}" in message
    assert option in message


def test_an_mt_store_is_refused_without_its_ancestry_s_ld_store(stores: dict[str, Path]) -> None:
    with pytest.raises(ClumpRefusal, match="MT Store .* without an LD Store for EUR"):
        _open_mt(stores["mt_store"], {})


def test_an_mt_store_without_a_ploidy_record_is_refused(
    stores: dict[str, Path], mapped: dict[str, MappedLDStore], tmp_path: Path
) -> None:
    def unrecorded(provenance: dict[str, Any]) -> None:
        del provenance["variant_filters"]["ploidy"]

    store = _rewritten(stores["mt_store"], tmp_path / "unrecorded", unrecorded)
    with pytest.raises(ClumpRefusal, match="records no variant_filters.ploidy"):
        _open_mt(store, mapped)


def test_an_mt_store_at_another_r_scale_than_its_ld_store_s_is_refused(
    stores: dict[str, Path], mapped: dict[str, MappedLDStore], tmp_path: Path
) -> None:
    mt = write(tmp_path / "mt", "MT", _mt_calls(), positions=mt_positions())
    half = fx.R_SCALE // 2
    opengwasdb.ld.build(fx.inputs(mt, r_scale=half), tmp_path / "s")
    with pytest.raises(ClumpRefusal, match=f"MT Store .* codes r at r_scale {half}"):
        _open_mt(tmp_path / "s", mapped)


def test_clump_takes_an_mt_store_through_ld_store_mt_and_validates(
    stores: dict[str, Path], tmp_path: Path
) -> None:
    """`opengwasdb clump --ld-store-mt EUR=<MT Store>` clumps the MT rows, records the MT Store
    in `ld_stores_mt` (and prints it), and the Store's clumps rules pass, the re-clump with the
    same MT Store included."""
    from opengwasdb.clumps import read_clumps
    from opengwasdb.store import open_store
    from opengwasdb.validation import validate_store
    from opengwasdb.validation.rules.clumps import RULES

    _, identity = slice_of(stores["genome"], "X", stores["mt_store"], "MT")
    store = dense_of(
        identity,
        tmp_path / "xmt.opengwasdb",
        _assembly(stores["genome"]),
        byte_genome=stores["byte_genome"],
    )
    genome, mt = f"EUR={stores['genome']}", f"EUR={stores['mt_store']}"
    done = CliRunner().invoke(app, ["clump", str(store), "--ld-store", genome, "--ld-store-mt", mt])
    assert done.exit_code == 0, done.output
    printed = json.loads(done.stdout)
    assert printed["ld_stores_mt"]["EUR"]["name"] == printed["ld_stores"]["EUR"]["name"]
    assert printed["ld_stores_mt"]["EUR"]["location"] == str(stores["mt_store"])
    assert printed["ld_stores_y"] == {}
    assert printed["markers"]["absent"] == 0, "no MT row is absent: the MT Store holds them"
    (component,) = read_clumps(open_store(store))
    assert component.clumps is not None
    assert (component.clumps.lead >= 0).all()
    assert set(component.clumps.attribute["ld_stores_mt"]) == {"EUR"}
    rules = [rule.name for rule in RULES]
    result = validate_store(
        store,
        rules=rules,
        ld_stores={ANCESTRY: stores["genome"]},
        ld_stores_mt={ANCESTRY: stores["mt_store"]},
    )
    assert result.ok, [f.as_dict() for f in result.findings]
    assert "clumps.reclump" not in result.skipped, "the re-clump ran, with the MT Store"
    unmapped = validate_store(store, rules=rules, ld_stores={ANCESTRY: stores["genome"]})
    messages = [f.message for f in unmapped.of("clumps.reclump")]
    # The Analysis whose MT Store is recorded but not given is not re-clumped: re-clumped, its MT
    # rows would be absent and fail "lead and r differ" (standards review 2, mutation M2).
    assert messages == [
        "ld_stores_mt records an MT Store for EUR, and no --ld-store-mt EUR was given, so its "
        "Analyses are not re-clumped"
    ]


def test_an_mt_store_on_another_sequence_is_refused_in_clumping_and_validation(
    stores: dict[str, Path], tmp_path: Path
) -> None:
    from opengwasdb.validation import validate_store

    def wrong_sequence(provenance: dict[str, Any]) -> None:
        provenance["cpra_normal_form"]["sequence"]["digest"] = "a" * 64

    mt = stores["mt_store"]
    other = _rewritten(mt, tmp_path / "other", wrong_sequence)
    _, identity = slice_of(stores["genome"], "X", mt, "MT")
    release = dense_of(
        identity,
        tmp_path / "xmt.opengwasdb",
        _assembly(stores["genome"]),
        byte_genome=stores["byte_genome"],
    )
    genome = f"EUR={stores['genome']}"
    args = ["clump", str(release), "--ld-store", genome, "--ld-store-mt"]
    refused = CliRunner().invoke(app, [*args, f"EUR={other}"])
    assert refused.exit_code == 1 and str(other) in refused.output
    assert "cannot look up release" in refused.output
    assert CliRunner().invoke(app, [*args, f"EUR={mt}"]).exit_code == 0
    result = validate_store(
        release,
        rules=["clumps.reclump"],
        ld_stores={ANCESTRY: stores["genome"]},
        ld_stores_mt={ANCESTRY: other},
    )
    assert result.failed() == {"clumps.reclump"}
    (finding,) = result.of("clumps.reclump")
    assert str(other) in finding.message and "cannot look up release" in finding.message
