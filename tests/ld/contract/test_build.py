"""ogld#5's contract: the builder, on the Test Panel, against the independent reference r.

The Test Panel's `reference_r(k)` is a short numpy computation in lane 2d's script, checked
against plink2's `--r-unphased` at k = 0 by tests/ld/test_testdata.py. The builder must match it
within the quantisation step: in the Near Band pair by pair, and in which pairs beyond 3 Mb
it keeps, except where a pair's code lies on the far code floor's rounding edge.

The builder also refuses an input with a missing call, and its PC Check (the owner's
local-PC rule, `docs/spec/build-inputs.md` §8) uses the first up to 10 PCs kept, refusing with
fewer than 5 (owner, 7 November 2026; ADR 0088). The hand-built PCs use the Test Panel's 771
samples: the ratio cannot drop any PC below about 100.

Nothing about how the inputs are laid out changes the store: splitting the genotypes into two
filesets whose psams order the samples differently, and a PC File in another row order, build
the store the Test Panel's one fileset builds. And the build's window of unit vectors refuses
rows it does not hold rather than read them as plausible r.

Each k is built once per worker (`built`, shared with the other modules through
tests/ld/build_fixtures.py).
"""

from __future__ import annotations

import re
import shutil
from collections.abc import Iterator
from functools import cache
from pathlib import Path
from typing import Any

import build_fixtures
import numpy as np
import numpy.typing as npt
import panel_genome
import pytest
import support
import testdata
from support import (
    PANEL,
    check_panel_paths,
    cpras,
    panel_data,
    passing_rows,
    reference,
    reference_matrix,
)

import opengwasdb.ld

PANEL_ID = "test-panel-hgdp1kgp-EUR"


def inputs(k: int = support.K, **overrides: Any) -> opengwasdb.ld.BuildInputs:
    """The Test Panel as BuildInputs, from paths alone: nothing here reads a file."""
    fields: dict[str, Any] = {
        "pgen": (PANEL.pgen,),
        "keep": PANEL.keep,
        "pcs": PANEL.pcs if k else None,
        "pc_source": "the Test Panel's PC File (tests/data/test-panel/README.md)" if k else None,
        "panel_id": PANEL_ID,
        "ancestry": "EUR",
        "genotype_source": "HGDP+1kGP phased v2, the Test Panel's slice",
        "r_scale": support.R_SCALE,
        "t_partner": 0.01,
        "k": k,
        "info_min": None,
    }
    merged = {**fields, **overrides}
    merged.setdefault("byte_genome", panel_genome.genome_for(merged["pgen"]))
    return opengwasdb.ld.BuildInputs(**merged)


def built(
    k: int, tmp_path_factory: pytest.TempPathFactory
) -> tuple[opengwasdb.ld.Provenance, Path]:
    """The Test Panel built at k, once per worker and shared with ogld#5's own tests
    (tests/ld/build_fixtures.py); the first call is where a test stops until ogld#5 lands."""
    found = build_fixtures.test_panel_build(k, tmp_path_factory)
    check_panel_paths()
    return found


def near_band_matches(store: opengwasdb.ld.LDStore, k: int) -> int:
    """Assert every reference pair within 3 Mb reads back within half a step; return how many."""
    rows = tuple(int(row) for row in passing_rows())
    m = store.matrix(cpras(rows))
    ref = reference_matrix(k, rows, "alt")
    v = panel_data().variants()
    pos, chrom = v.pos[list(rows)].astype(np.int64), v.chrom[list(rows)]
    near = (np.abs(pos[:, None] - pos[None, :]) <= 3_000_000) & (chrom[:, None] == chrom[None, :])
    assert not np.isnan(ref[near]).any(), "the reference holds every pair within 3 Mb"
    worst = np.abs(m.r[near] - ref[near]).max()
    assert worst <= support.HALF_STEP + support.SLACK, f"a Near Band pair is {worst} off"
    return int(near.sum())


def test_the_near_band_at_k10_matches_the_reference(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    _, out = built(10, tmp_path_factory)
    assert near_band_matches(opengwasdb.ld.open(out), 10) > 1000


def test_the_far_pairs_kept_are_the_reference_s(tmp_path_factory: pytest.TempPathFactory) -> None:
    _, out = built(10, tmp_path_factory)
    ref = reference(10, signed_for="alt")
    far = ref.where((ref.distance > 3_000_000) & (ref.distance <= 10_000_000), "3–10 Mb pairs")
    rows = tuple(int(row) for row in passing_rows())
    m = opengwasdb.ld.open(out).matrix(cpras(rows))
    where = np.full(int(max(rows)) + 1, -1)
    where[list(rows)] = np.arange(len(rows))
    kept = ~np.isnan(m.r[where[far.row_i], where[far.row_j]])
    expected = np.abs(far.code) >= support.FLOOR
    assert expected.any(), "the Test Panel must hold real Far Pairs at k = 10"
    assert (~expected).any(), "the Test Panel must hold 3–10 Mb pairs below t_far"
    # Only a pair whose r × scale lies within float error of the rounding edge may differ.
    edge = np.abs(np.abs(far.r) * support.R_SCALE - (support.FLOOR - 0.5)) < 1e-6
    assert ((kept == expected) | edge).all(), "a Far Pair was kept or dropped against the reference"


def test_the_provenance_records_the_diagnostic_and_the_cost(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    provenance, _ = built(10, tmp_path_factory)
    diagnostic = provenance["pc_diagnostic"]
    assert diagnostic is not None
    rates = [
        diagnostic["rate_r2_ge_0_01_unadjusted"],
        diagnostic["rate_r2_ge_0_01_adjusted"],
        diagnostic["rate_r2_ge_0_01_sampling"],
    ]
    assert all(isinstance(rate, float) and 0.0 <= rate <= 1.0 for rate in rates)
    assert diagnostic["pairs"]["n_pairs"] > 0
    assert set(diagnostic["near_100kb_change"]) == {"0", "0.5", "0.9", "0.99", "1"}
    build = provenance["build"]
    assert isinstance(build["created_at"], str)
    assert build["created_at"].endswith("Z")
    assert build["wall_seconds"] > 0
    assert build["peak_memory_bytes"] > 0
    assert build["threads"] >= 1


def test_the_variant_set_is_the_test_panel_s_passing_rows(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    _, out = built(10, tmp_path_factory)
    v = panel_data().variants()
    failing = np.flatnonzero(~v.passes_filters)
    assert len(failing), "the Test Panel must hold variants the filters remove"
    m = opengwasdb.ld.open(out).matrix(cpras(np.arange(len(v.pos))))
    assert set(m.absent) == set(cpras(failing))


def test_a_pgen_without_info_refuses_an_info_floor(tmp_path: Path) -> None:
    # A sequenced panel has no INFO: info_min must be None, said on purpose, not skipped.
    with pytest.raises(opengwasdb.ld.InputError, match="INFO"):
        opengwasdb.ld.build(inputs(10, info_min=0.8), tmp_path / "store")


def test_a_build_whose_partner_threshold_is_above_t_far_is_refused_naming_both(
    tmp_path: Path,
) -> None:
    # t_partner is never above t_far (partner-rows §3): with a larger one, a pair between the two
    # within near_bp would be in neither component, so the build refuses before writing a store.
    above = 0.5
    assert above > support.T_FAR, "the fixture must be above the panel's t_far to mean anything"
    out = tmp_path / "store"
    with pytest.raises(opengwasdb.ld.InputError) as refused:
        opengwasdb.ld.build(inputs(support.K, t_partner=above), out)
    assert str(above) in str(refused.value), refused.value
    assert str(support.T_FAR) in str(refused.value), refused.value
    assert not out.exists(), "nothing is written before the refusal"


# ------------------------------------------------------------- complete genotypes, local PCs


def read_genotypes(pgen: Path) -> npt.NDArray[np.int8]:
    """Every hard call of a pgen, variants by samples: 0, 1, 2, or −9 where missing."""
    import pgenlib  # the builder's pgen reader, which ogld#5 adds

    reader = pgenlib.PgenReader(str(pgen).encode())
    out = np.empty((reader.get_variant_ct(), reader.get_raw_sample_ct()), dtype=np.int8)
    reader.read_range(0, reader.get_variant_ct(), out)
    reader.close()
    return out


def write_pgen(genotypes: npt.NDArray[np.int8], prefix: Path) -> Path:
    """The Test Panel's pvar and psam beside a pgen of `genotypes`; the new .pgen's path."""
    import pgenlib

    pgen = prefix.with_name(prefix.name + ".pgen")
    writer = pgenlib.PgenWriter(str(pgen).encode(), genotypes.shape[1], genotypes.shape[0], False)
    for row in genotypes:
        writer.append_biallelic(np.ascontiguousarray(row))
    writer.close()
    shutil.copyfile(PANEL.pvar, prefix.with_name(prefix.name + "".join(PANEL.pvar.suffixes)))
    shutil.copyfile(PANEL.psam, prefix.with_name(prefix.name + ".psam"))
    return pgen


def psam_iids(path: Path) -> list[str]:
    lines = path.read_text().splitlines()
    header = lines[0].lstrip("#").split()
    return [line.split()[header.index("IID")] for line in lines[1:]]


def standard(x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    return (x - x.mean()) / x.std()


@cache
def local_axis() -> npt.NDArray[np.float64]:
    """The genotype axis of chr22's densest 2 Mb stretch, in the PC File's sample order.

    The first principal component of the stretch's standardised genotypes. A stretch of at
    most 2 Mb lies wholly in one of the PC Check's windows (4 Mb stepped by 2 Mb), so that
    window explains most of the axis and the rest of the genome about what chance does.
    Computed once per worker, and read-only, since every caller shares it.
    """
    v = panel_data().variants()
    rows = passing_rows()[v.chrom[passing_rows()] == "22"]
    pos = v.pos[rows]
    counts = np.searchsorted(pos, pos + 2_000_000, side="left") - np.arange(len(pos))
    start = int(np.argmax(counts))
    stretch = rows[start : start + int(counts[start])]
    assert len(stretch) >= 100, "the Test Panel must hold a dense 2 Mb stretch on chr22"
    z = read_genotypes(PANEL.pgen)[stretch].astype(np.float64).T
    z = (z - z.mean(axis=0)) / z.std(axis=0)
    axis = np.linalg.svd(z, full_matrices=False)[0][:, 0]
    order = [psam_iids(PANEL.psam).index(iid) for iid in panel_data().pcs().iids]
    out = standard(axis[order])
    out.flags.writeable = False
    return out


def ancestry_pcs(count: int) -> list[npt.NDArray[np.float64]]:
    """The Test Panel's own PC1…PC<count>, which its PC Check keeps (manifest `pc_check`)."""
    values = panel_data().pcs().values
    return [values[:, i] for i in range(count)]


def pc_file(tmp_path: Path, columns: list[npt.NDArray[np.float64]]) -> Path:
    """A PC File of `columns`, PC1 first, for the Test Panel's samples."""
    out = tmp_path / "pcs.eigenvec"
    lines = ["\t".join(["#IID", *[f"PC{i}" for i in range(1, len(columns) + 1)]])]
    for row, iid in enumerate(panel_data().pcs().iids):
        lines.append("\t".join([iid, *(f"{column[row]:.8g}" for column in columns)]))
    out.write_text("\n".join(lines) + "\n")
    return out


def test_an_input_with_a_missing_call_is_refused(
    tmp_path: Path,
) -> None:
    genotypes = read_genotypes(PANEL.pgen)
    assert (genotypes >= 0).all(), "the Test Panel's genotypes must be complete"
    row = int(passing_rows()[0])
    genotypes[row, 0] = -9
    pgen = write_pgen(genotypes, tmp_path / "one-missing")
    with pytest.raises(opengwasdb.ld.InputError, match="missing") as refused:
        opengwasdb.ld.build(inputs(0, pgen=(pgen,)), tmp_path / "store")
    assert str(panel_data().variants().id[row]) in str(refused.value), "it names the variant"
    assert PANEL_ID in str(refused.value), "it names the panel"


def test_fewer_than_five_surviving_pcs_are_refused(
    tmp_path: Path, tmp_path_factory: pytest.TempPathFactory
) -> None:
    built(10, tmp_path_factory)
    pcs = pc_file(tmp_path, [local_axis(), *ancestry_pcs(4)])
    with pytest.raises(opengwasdb.ld.InputError, match=r"\b4\b") as refused:
        opengwasdb.ld.build(inputs(10, pcs=pcs), tmp_path / "store")
    message = str(refused.value)
    # PC5 is in this PC File and kept, so a bare "5" would pass on its name alone.
    assert re.search(r"\b5\b", message), "it names the minimum it needed"
    assert re.search(r"\bPC1\b", message), "it names the dropped PC"


# ------------------------------------------------------------------ what must not change the store


def test_two_filesets_in_two_sample_orders_build_one_store(
    tmp_path: Path, tmp_path_factory: pytest.TempPathFactory
) -> None:
    # chr21 and chr22 in a fileset each, chr22's psam listing the samples backwards: pgenlib
    # returns each fileset's samples in its own psam order, and the build puts them in one. And
    # covariates are matched to genotypes by IID, never by row: the PC File here lists the samples
    # backwards too. A sample matched by row anywhere would change the store.
    v = testdata.variants()
    on21, on22 = np.flatnonzero(v.chrom == "21"), np.flatnonzero(v.chrom == "22")
    first = build_fixtures.write_fileset(tmp_path / "chr21", on21)
    backwards = np.arange(support.N_SAMPLES)[::-1]
    second = build_fixtures.write_fileset(tmp_path / "chr22", on22, samples=backwards)
    lines = testdata.panel().pcs.read_text().splitlines()
    shuffled = tmp_path / "pcs.eigenvec"
    shuffled.write_text("\n".join([lines[0], *reversed(lines[1:])]) + "\n")
    opengwasdb.ld.build(
        build_fixtures.inputs(first, 10, pgen=(first, second), pcs=shuffled), tmp_path / "store"
    )
    build_fixtures.same_store(built(10, tmp_path_factory)[1], tmp_path / "store")


#: 64 rows of three-sample unit vectors, each row its own number, and the unadjusted ones negated.
WINDOW_SOURCE = np.column_stack([np.arange(64.0), np.arange(64.0) + 0.5, -np.arange(64.0)])


def window_blocks(firsts: range | list[int] = range(0, 64, 8)) -> Iterator[tuple[int, Any, Any]]:
    """WINDOW_SOURCE as the build reads it, 8 rows a block, starting at each of `firsts`."""
    for first in firsts:
        rows = WINDOW_SOURCE[first : first + 8]
        from opengwasdb.ld.genotypes import Block

        yield (
            first,
            Block(rows.copy(), rows[:, :2].copy(), rows[:, 0] + 1, np.ones(len(rows))),
            Block(-rows, -rows[:, :2], rows[:, 0] + 2, -np.ones(len(rows))),
        )


@pytest.mark.parametrize(("first", "stop"), [(12, 10)])
def test_the_window_refuses_rows_it_does_not_hold(first: int, stop: int) -> None:
    # Review of opengwas/ogld#17 (standards a5): an assert guarded this, which `python -O` drops,
    # and the wrong rows of the array would then be read as unit vectors: plausible r, never a
    # refusal.
    from opengwasdb.ld.build import tiles

    window = tiles.Window(window_blocks(), capacity=20)
    window.reach(10, keep=0)
    window.reach(24, keep=8)  # holds rows 8 … 23
    np.testing.assert_array_equal(window.rows(8, 24).calls, WINDOW_SOURCE[8:24])
    with pytest.raises(ValueError, match=f"rows {first}–{stop - 1} .*rows 8–23"):
        window.rows(first, stop)


def test_the_window_refuses_a_block_that_does_not_start_where_the_last_ended() -> None:
    # A gap would leave rows of the array unwritten, and an overlap would write rows twice; either
    # way some tile would read rows that are not the chromosome's.
    from opengwasdb.ld.build import tiles

    window = tiles.Window(window_blocks([0, 8, 24]), capacity=40)
    window.reach(16, keep=0)
    with pytest.raises(ValueError, match="starts at row 24, not 16"):
        window.reach(30, keep=0)


def test_the_sorted_table_s_old_name_refuses_rather_than_answer() -> None:
    # A build forms CPRA keys now (#462): the old name is kept only to fail loudly.
    from opengwasdb.ld.build import passes

    with pytest.raises(TypeError, match="cpra_variants_table"):
        passes.variants_table([])
