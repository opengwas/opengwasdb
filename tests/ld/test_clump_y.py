"""#519 / ADR 0109 decision 5: an Analysis's chromosome Y rows clump against its ancestry's Y Store.

An LD Store has one sample axis, so Y is built from males alone into a Store of its own (the Y
Store). `opengwasdb clump` takes it per ancestry beside the ancestry's LD Store
(`--ld-store-y`): the Y rows of a clump slice go to the Y Store, every other row to the LD
Store. Without a Y Store, the Y rows are absent from the LD Store, which holds no Y.

The stores are real builds from the Test Panel's chr22 calls relabelled (`test_build_ploidy`);
the expected leads come from `LDStore.clump` called directly on the Y Store, not through the
step's routing.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import build_fixtures as fx
import numpy as np
import pytest
from ogquery.ld.query.ldstore import open as open_ld_store
from test_build_ploidy import MALES, N, chr22, hemizygous, males_keep, table, write, x_calls

import opengwasdb.ld
from opengwasdb.clumps import (
    ABSENT,
    KB,
    ClumpRefusal,
    Identity,
    MappedLDStore,
    Slice,
    _clump_slice,
    close_ld_stores,
    open_ld_stores,
    open_y_ld_stores,
)
from opengwasdb.ld.build import build_genotypes

ANCESTRY = "EUR"
ROWS = 30  # rows of each chromosome in the clump slice


@pytest.fixture(scope="module")
def stores(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """An LD Store of X (both sexes) and two Y Stores of one males-only Y fileset, an LD Store
    and a Genotype Store, built once."""
    root = tmp_path_factory.mktemp("clump_y")
    opengwasdb.ld.build(fx.inputs(write(root / "x", "X", x_calls())), root / "genome")
    calls = hemizygous(fx.hard_calls()[chr22()], np.ones(N, dtype=np.bool_))
    y = write(root / "y", "Y", calls)
    opengwasdb.ld.build(fx.inputs(y, keep=males_keep(root)), root / "y_store")
    build_genotypes(fx.inputs(y, keep=males_keep(root)), root / "y_genotypes")
    return {"genome": root / "genome", "y": root / "y_store", "y_genotypes": root / "y_genotypes"}


def _assembly(store: Path) -> str:
    with open_ld_store(store) as ld:
        return str(ld.provenance["reference_assembly"])


@pytest.fixture
def mapped(stores: dict[str, Path]) -> Iterator[dict[str, MappedLDStore]]:
    opened = open_ld_stores({ANCESTRY: stores["genome"]}, reference_assembly=_assembly(stores["y"]))
    yield opened
    close_ld_stores(opened)


def _slice(stores: dict[str, Path]) -> tuple[Slice, Identity]:
    """A clump slice of the first `ROWS` X variants and the first `ROWS` Y variants, X first,
    strongest first within each."""
    return slice_of(stores["genome"], "X", stores["y"], "Y")


def slice_of(first: Path, first_chrom: str, second: Path, chrom: str) -> tuple[Slice, Identity]:
    """A clump slice of the first `ROWS` `first_chrom` variants of `first` and the first `ROWS`
    `chrom` variants of `second`, in that order, strongest first within each."""
    x = [a for a in table(first).alid.tolist() if a.startswith(f"{first_chrom}:")]
    y = [a for a in table(second).alid.tolist() if a.startswith(f"{chrom}:")]
    names = [*x[:ROWS], *y[:ROWS]]
    chromosome = np.array([first_chrom] * ROWS + [chrom] * ROWS, dtype=object)
    position = np.array([int(a.split(":")[1]) for a in names], dtype=np.int64)
    n = len(names)
    part = Slice(
        parts=[(0, 0, n)],
        shared=np.arange(n, dtype=np.int64),
        abs_z=np.linspace(40.0, 6.0, n),
        imputed=np.zeros(n, dtype=bool),
        identity=np.arange(n, dtype=np.int64),
    )
    identity = Identity(
        chromosome=chromosome,
        position=position,
        sorted_alid=np.array(names, dtype=object),
        swapped=np.zeros(n, dtype=bool),
        indel=np.zeros(n, dtype=bool),
        ambiguous=np.zeros(n, dtype=bool),
    )
    return part, identity


def test_the_fixture_holds_x_in_one_store_and_y_in_the_other(stores: dict[str, Path]) -> None:
    assert {a.split(":")[0] for a in table(stores["genome"]).alid.tolist()} == {"X"}
    assert {a.split(":")[0] for a in table(stores["y"]).alid.tolist()} == {"Y"}
    with open_ld_store(stores["y"]) as ld:
        assert ld.provenance["panel"]["n"] == int(MALES.sum())


def test_without_a_y_store_an_analysis_s_y_rows_are_absent(
    stores: dict[str, Path], mapped: dict[str, MappedLDStore]
) -> None:
    part, identity = _slice(stores)
    lead, _ = _clump_slice(part, identity, mapped[ANCESTRY])
    assert (lead[ROWS:] == ABSENT).all(), "the LD Store holds no Y"
    assert (lead[:ROWS] >= 0).all(), "every X row is clumped against the LD Store"


def test_with_a_y_store_the_y_rows_clump_against_it(
    stores: dict[str, Path], mapped: dict[str, MappedLDStore]
) -> None:
    part, identity = _slice(stores)
    assembly = _assembly(stores["y"])
    y_opened = open_y_ld_stores({ANCESTRY: stores["y"]}, mapped, reference_assembly=assembly)
    try:
        lead, r = _clump_slice(part, identity, mapped[ANCESTRY], y_opened[ANCESTRY])
        scale = y_opened[ANCESTRY].identity["r_scale"]
    finally:
        close_ld_stores(y_opened)
    assert (lead[:ROWS] >= 0).all() and (lead[:ROWS] < ROWS).all(), "X leads stay on X"
    assert (lead[ROWS:] >= ROWS).all(), "every Y row is clumped, led by a Y row"
    # Independently: the Y rows given to the Y Store directly, strongest first.
    names = list(identity.sorted_alid[ROWS:])
    with open_ld_store(stores["y"]) as ld:
        found = ld.clump(names, np.arange(ROWS, 0, -1, dtype=np.float64), r2=ld.t_far, kb=KB)
    offset = {name: ROWS + k for k, name in enumerate(names)}
    expected = np.array([offset[str(lead_alid)] for lead_alid in found.lead])
    assert len(found.absent) == 0
    assert lead[ROWS:].tolist() == expected.tolist()
    assert r[ROWS:].tolist() == np.rint(found.r * scale).astype(int).tolist()
    assert len(set(lead[ROWS:].tolist())) < ROWS, "the fixture clumps some Y rows together"


def test_a_y_store_is_refused_without_its_ancestry_s_ld_store(stores: dict[str, Path]) -> None:
    with pytest.raises(ClumpRefusal, match="without an LD Store"):
        open_y_ld_stores({ANCESTRY: stores["y"]}, {}, reference_assembly=_assembly(stores["y"]))


def test_a_store_of_both_sexes_is_refused_as_a_y_store(
    stores: dict[str, Path], mapped: dict[str, MappedLDStore]
) -> None:
    with pytest.raises(ClumpRefusal, match="holds chromosome Y alone"):
        open_y_ld_stores(
            {ANCESTRY: stores["genome"]}, mapped, reference_assembly=_assembly(stores["y"])
        )


def _rewritten(store: Path, to: Path, edit: Callable[[dict[str, Any]], None]) -> Path:
    """A copy of `store` at `to` with its provenance edited."""
    shutil.copytree(store, to)
    doc = to / "zarr.json"
    meta = json.loads(doc.read_text())
    edit(meta["attributes"]["ld_store"])
    doc.write_text(json.dumps(meta))
    return to


def test_a_store_of_y_that_records_females_is_refused_as_a_y_store(
    stores: dict[str, Path], mapped: dict[str, MappedLDStore], tmp_path: Path
) -> None:
    """A Store whose ploidy names Y alone, but 385 females with its 386 males: only the
    `females` check can refuse it, since its chromosomes are right (review H1)."""

    def both_sexes(provenance: dict[str, Any]) -> None:
        provenance["variant_filters"]["ploidy"]["females"] = 385

    store = _rewritten(stores["y"], tmp_path / "both", both_sexes)
    with open_ld_store(store) as ld:
        assert ld.provenance["variant_filters"]["ploidy"]["chromosomes"] == ["Y"]
    with pytest.raises(ClumpRefusal, match="from males only"):
        open_y_ld_stores({ANCESTRY: store}, mapped, reference_assembly=_assembly(stores["y"]))


def test_a_y_store_at_another_r_scale_than_its_ld_store_s_is_refused(
    stores: dict[str, Path], mapped: dict[str, MappedLDStore], tmp_path: Path
) -> None:
    calls = hemizygous(fx.hard_calls()[chr22()], np.ones(N, dtype=np.bool_))
    y = write(tmp_path / "y", "Y", calls)
    half = fx.R_SCALE // 2
    opengwasdb.ld.build(fx.inputs(y, keep=males_keep(tmp_path), r_scale=half), tmp_path / "s")
    with pytest.raises(ClumpRefusal, match=f"codes r at r_scale {half}"):
        open_y_ld_stores(
            {ANCESTRY: tmp_path / "s"}, mapped, reference_assembly=_assembly(stores["y"])
        )


# ── a Genotype Store as the Y Store (orchestrator ruling, 28 November 2026) ──────────────────
# HGDP+1kGP's X, Y and MT references ship as Genotype Stores (og-dev-hub ADR 0006 retired its
# LD Stores), so an ancestry's Y Store may be one: a Genotype Store holding Y from males.


def test_a_males_only_genotype_store_is_a_y_store(
    stores: dict[str, Path], mapped: dict[str, MappedLDStore]
) -> None:
    """The Y rows clump against the Genotype Store as `LDStore.clump` on it directly gives."""
    part, identity = _slice(stores)
    assembly = _assembly(stores["y"])
    y_opened = open_y_ld_stores(
        {ANCESTRY: stores["y_genotypes"]}, mapped, reference_assembly=assembly
    )
    try:
        assert y_opened[ANCESTRY].identity["kind"] == "genotype_store"
        lead, r = _clump_slice(part, identity, mapped[ANCESTRY], y_opened[ANCESTRY])
        scale = y_opened[ANCESTRY].identity["r_scale"]
    finally:
        close_ld_stores(y_opened)
    assert (lead[:ROWS] >= 0).all() and (lead[:ROWS] < ROWS).all(), "X leads stay on X"
    names = list(identity.sorted_alid[ROWS:])
    with open_ld_store(stores["y_genotypes"]) as ld:
        found = ld.clump(names, np.arange(ROWS, 0, -1, dtype=np.float64), r2=ld.t_far, kb=KB)
    offset = {name: ROWS + k for k, name in enumerate(names)}
    assert len(found.absent) == 0
    assert lead[ROWS:].tolist() == [offset[str(a)] for a in found.lead]
    assert r[ROWS:].tolist() == np.rint(found.r * scale).astype(int).tolist()
    assert len(set(lead[ROWS:].tolist())) < ROWS, "the fixture clumps some Y rows together"


def _dense_of_x_and_y(stores: dict[str, Path], path: Path) -> Path:
    """A Dense Store of one EUR Analysis holding `_slice`'s X and Y rows at a z that clears
    5e-8, strongest first."""
    _, identity = _slice(stores)
    return dense_of(identity, path, _assembly(stores["y"]))


def dense_of(identity: Identity, path: Path, assembly: str) -> Path:
    """A Dense Store of one EUR Analysis holding the rows of a slice's `identity` at a z that
    clears 5e-8, strongest first."""
    from clump_stores import Record, Row, _batch, set_ancestry
    from dense_sources import build_dense_from_records

    z = np.linspace(40.0, 6.0, len(identity.sorted_alid))
    rows = []
    for alid, value in zip(identity.sorted_alid, z, strict=True):
        chrom, pos, a, b = str(alid).split(":")
        rows.append(Row(chrom, int(pos), a, b, float(value)))
    build_dense_from_records(
        [Record("a", row) for row in rows],
        path,
        batch=_batch,
        store_id=f"clump-{path.stem}",
        release_id=f"clump-{path.stem}-obs",
        reference_assembly=assembly,
    )
    set_ancestry(path, {"a": "EUR"})
    return path


def test_clump_takes_a_genotype_store_through_ld_store_y_and_validates(
    stores: dict[str, Path], tmp_path: Path
) -> None:
    """`opengwasdb clump --ld-store-y EUR=<Genotype Store>` clumps the Y rows, records the
    Genotype Store in `ld_stores_y` (and prints it), and the Store's clumps rules pass, the
    re-clump with the same Y Store included."""
    from typer.testing import CliRunner

    from opengwasdb.cli.main import app
    from opengwasdb.clumps import read_clumps
    from opengwasdb.store import open_store
    from opengwasdb.validation import validate_store
    from opengwasdb.validation.rules.clumps import RULES

    store = _dense_of_x_and_y(stores, tmp_path / "xy.opengwasdb")
    genome, y = f"EUR={stores['genome']}", f"EUR={stores['y_genotypes']}"
    done = CliRunner().invoke(app, ["clump", str(store), "--ld-store", genome, "--ld-store-y", y])
    assert done.exit_code == 0, done.output
    printed = json.loads(done.stdout)
    assert printed["ld_stores_y"]["EUR"]["kind"] == "genotype_store"
    assert printed["markers"]["absent"] == 0, "no Y row is absent: the Genotype Store holds them"
    (component,) = read_clumps(open_store(store))
    assert component.clumps is not None
    assert (component.clumps.lead >= 0).all()
    result = validate_store(
        store,
        rules=[rule.name for rule in RULES],
        ld_stores={ANCESTRY: stores["genome"]},
        ld_stores_y={ANCESTRY: stores["y_genotypes"]},
    )
    assert result.ok, [f.as_dict() for f in result.findings]
    assert "clumps.reclump" not in result.skipped, "the re-clump ran, with the Y Store"
