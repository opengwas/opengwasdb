"""The Observed-View Check on a Hybrid Store (issue #295, stores ADR 0037).

Every test goes through the CLI or the check's one public entry point. The
fixture is an Observed-Only Hybrid built from three GWAS-VCF Analyses with
frequencies, and the `complete-hybrid` output made from it with an LD panel
that extends the Dense axis. Every count asserted below is worked by hand from
the tables in this docstring, never counted with the code under test.

Build panel (the source Dense axis): 12 variants, 1:1000:A:G .. 1:12000:A:G.
Off-panel (the source Overflow): 6 variants, 1:100000:A:G .. 1:105000:A:G.

    Analysis   panel observed          off-panel observed
    trait_a    all 12                  all 6
    trait_b    all 12                  100000, 101000, 102000, 103000
    trait_c    10 (not 11000, 12000)   105000

So the source Dense Component holds 12 x 3 = 36 cells, 34 observed, and the
Overflow 6 + 4 + 1 = 11 associations.

The LD panel covers the 12 panel variants plus 1:6500:A:G (in no Analysis), in
one block, and 1:101000:A:G and 1:104000:A:G in a second. Completion extends the
Dense axis by those three rows. The two off-panel variants are crossovers: their
3 Overflow associations (101000 in trait_a and trait_b, 104000 in trait_a) move
into the Dense Component, leaving 11 - 3 = 8 in the Overflow. Completion imputes
trait_c's two unobserved panel variants; the crossover block has no Dense
observation to impute from.

The Dense Component is built in chunk-rows of 2 source rows, and the completed one
in shards of 4 rows, which the completion writer's band then is. So the Dense grid
has six chunk-rows, and its strata come from the Stores' own geometry. The
completed axis interleaves the three inserted rows:

    child row   0  1  2  3  4  5  6* 7  8  9  10 11 12 13* 14*   (* inserted)
    parent row  0  1  2  3  4  5     6  7  8  9  10 11
"""

from __future__ import annotations

from pathlib import Path
from shutil import copytree

import numpy as np
import plane_edits
import pytest
from format_0_2_3 import as_0_2_3
from presence_fixtures import (
    DENSE_Z_GROUP,
    float_plane_z,
    plant_payload_nan,
)
from reader_constants import set_reader_constant
from residual_fixtures import write_gwas_vcf_with_eaf
from test_check_observed_view import _run, _verdict
from test_hybrid_completion import _write_ld_block

import opengwasdb.layouts.dense.complete as dense_complete
from opengwasdb.completion.ld_panel import PanelSource
from opengwasdb.completion.options import CompletionOptions
from opengwasdb.layouts.hybrid.build import build_hybrid_from_vcf_manifest
from opengwasdb.layouts.hybrid.complete import complete_hybrid_store
from opengwasdb.query import query_store
from opengwasdb.store.open import open_store
from opengwasdb.store_reader import layout as store_layout
from opengwasdb.store_reader.encoding.planes import DenseZPlane
from opengwasdb.variants.axis import VariantAxis

ANALYSES = ("trait_a", "trait_b", "trait_c")
PANEL_POSITIONS = [1000 * (i + 1) for i in range(12)]
OFF_PANEL_POSITIONS = [100_000 + 1000 * j for j in range(6)]
PANEL_ONLY_POSITION = 6500
CROSSOVER_POSITIONS = (101_000, 104_000)
OBSERVED_PANEL = {
    "trait_a": PANEL_POSITIONS,
    "trait_b": PANEL_POSITIONS,
    "trait_c": PANEL_POSITIONS[:10],
}
OBSERVED_OFF_PANEL = {
    "trait_a": OFF_PANEL_POSITIONS,
    "trait_b": OFF_PANEL_POSITIONS[:4],
    "trait_c": OFF_PANEL_POSITIONS[5:],
}
N_PANEL, N_ANALYSES, N_DENSE_OBSERVED, N_INSERTED = 12, 3, 34, 3
N_OVERFLOW, N_CROSSOVERS, N_CROSSOVER_ROWS, N_IMPUTED = 11, 3, 2, 2
# Varied z, so completion's fit has signal to find; scaled per Analysis.
_Z = [2.1, -1.3, 0.8, 3.2, -0.5, 1.7, 2.4, -2.2, 0.9, 1.1, -1.8, 2.6]
_OFF_Z = [1.4, -2.7, 0.6, 2.2, -1.1, 3.5]


def _alid(position: int) -> str:
    return f"1:{position}:A:G"


def _frequency(position: int, column: int) -> float:
    """A frequency per variant, nudged per Analysis so every residual is non-zero."""
    base = 0.08 + 0.8 * ((position // 1000) % 37) / 37
    return base * (1.0 + 0.03 * (column - 1))


def _vcf_rows(column: int, analysis: str) -> list[str]:
    observed = set(OBSERVED_PANEL[analysis]) | set(OBSERVED_OFF_PANEL[analysis])
    rows = []
    for positions, zs in ((PANEL_POSITIONS, _Z), (OFF_PANEL_POSITIONS, _OFF_Z)):
        for position, z in zip(positions, zs, strict=True):
            if position not in observed:
                continue
            se = 0.05 + 0.01 * column + 0.002 * (position // 1000 % 7)
            effect = z * (1.0 + 0.1 * column) * se
            freq = _frequency(position, column)
            rows.append(
                f"1\t{position}\t.\tA\tG\t.\tPASS\t.\tES:SE:AF\t{effect:.6f}:{se:.6f}:{freq:.6f}\n"
            )
    return rows


def _build_observed(root: Path, chunk_shape: tuple[int, int] | None = None) -> Path:
    lines = [
        "trait_id\tfile_path\ttrait_name\tn\tstored_effect_scale\toriginal_sd_method"
        "\tsource_assembly"
    ]
    for column, analysis in enumerate(ANALYSES):
        vcf = write_gwas_vcf_with_eaf(root / f"{analysis}.vcf", _vcf_rows(column, analysis))
        lines.append(f"{analysis}\t{vcf}\t{analysis}\t1000\tsd\tdeclared_standardised\thg38")
    manifest = root / "manifest.tsv"
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    panel = root / "panel.txt"
    panel.write_text("\n".join(_alid(p) for p in PANEL_POSITIONS) + "\n", encoding="utf-8")
    source = root / "obs.opengwasdb"
    shape = {} if chunk_shape is None else {"chunk_shape": chunk_shape}
    build_hybrid_from_vcf_manifest(
        manifest, source, reference_panel=panel, store_id="hyb", release_id="obs-v1", **shape
    )
    return source


def _extending_ld_panel(root: Path) -> Path:
    ld = root / "ld_panel"
    block = sorted([*PANEL_POSITIONS, PANEL_ONLY_POSITION])
    for positions, seed in ((block, 0), (CROSSOVER_POSITIONS, 1)):
        _write_ld_block(
            ld / "EUR" / "1", f"{positions[0]}-{positions[-1]}",
            [(_alid(p), _frequency(p, 1), p) for p in positions], seed=seed,
        )
    return ld


def _complete(observed: Path, root: Path) -> Path:
    completed = root / "comp.opengwasdb"
    complete_hybrid_store(
        observed, completed, PanelSource(_extending_ld_panel(root)),
        CompletionOptions(min_cor=0.0, thresh=0.9, release_id="comp-v1"),
    )
    return completed


@pytest.fixture(scope="module")
def _pair_seed(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    root = tmp_path_factory.mktemp("hybrid-pair")
    # The geometry of `test_check_observed_view._small_chunked_pair`. The Stores carry it
    # once written, so it is patched only while they are built.
    with pytest.MonkeyPatch.context() as patch:
        set_reader_constant(patch, store_layout, "DENSE_SHARD_SHAPE", (4, 2))
        set_reader_constant(patch, store_layout, "DENSE_CHUNK_SHAPE", (2, 1))
        patch.setattr(dense_complete, "DEFAULT_CHUNK_SHAPE", (2, 1))
        patch.setattr(dense_complete, "_BAND_ROWS", 6)
        observed = _build_observed(root, chunk_shape=(2, 1))
        completed = _complete(observed, root)
    z = open_store(completed).dense_component().arrays(mode="r")["z"]
    # Rows: the patch reached the writer.
    assert (z.shards[0], z.chunks[0]) == (4, 2)  # the patch reached the writer
    return observed, completed


@pytest.fixture
def pair(tmp_path: Path, _pair_seed: tuple[Path, Path]) -> tuple[Path, Path]:
    return (
        copytree(_pair_seed[0], tmp_path / "obs.opengwasdb"),
        copytree(_pair_seed[1], tmp_path / "comp.opengwasdb"),
    )


def _dense_alids(store: Path) -> list[str]:
    axis = open_store(store / "dense").variant_axis(aliases=False)
    try:
        return [record.alid for record in axis.all()]
    finally:
        axis.close()


def _dense_cell(store: Path, position: int, analysis: str) -> tuple[np.ndarray, np.ndarray]:
    return (
        np.array([_dense_alids(store).index(_alid(position))]),
        np.array([ANALYSES.index(analysis)]),
    )


def _dense_plane(store: Path, cls):
    component = open_store(store).dense_component()
    return cls.open(component.arrays(mode="r+"), component.manifest.encoding)


def _patch_dense(store: Path, cls, rows, cols, values) -> None:
    """One Dense plane's cells overwritten: a state no writer produces (`plane_edits`)."""
    component = open_store(store).dense_component()
    group, encoding = component.arrays(mode="r+"), component.manifest.encoding
    plane_edits.patch(group, encoding, cls, rows, cols, values)


def _imputed(store: Path):
    return open_store(store).dense_component().arrays(mode="r+")["imputed"]


def _overflow(store: Path):
    return open_store(store).arrays(mode="r+")["ragged"]


def _shared_row(store: Path, position: int) -> int:
    axis = VariantAxis(store)
    try:
        record = axis.by_identifier(_alid(position))
        assert record is not None, f"fixture must hold {_alid(position)}"
        return int(record.variant_index)
    finally:
        axis.close()


def _overflow_position(store: Path, position: int, analysis: str) -> int:
    shared = _shared_row(store, position)
    group = _overflow(store)
    column = ANALYSES.index(analysis)
    lo, hi = (int(v) for v in group["offsets"][column : column + 2])
    hits = np.flatnonzero(np.asarray(group["variant_index"][lo:hi]) == shared)
    assert len(hits) == 1, f"fixture's Overflow must hold {_alid(position)} in {analysis}"
    return lo + int(hits[0])


def _counter(verdict: dict, failure: str) -> int:
    section, name = failure.split(".")
    if section == "crossovers":
        return verdict["crossovers"]["totals"][name]
    component = verdict["components"][section]
    return {**component["totals"], **component.get("all_analyses", {})}[name]


# --- seam 1: a completed pair with crossovers passes ------------------------


def test_a_completed_hybrid_with_crossovers_passes_with_hand_counted_totals(
    tmp_path, _pair_seed
):
    observed, completed = _pair_seed
    # Fixture first: completion extends the Dense axis, moves the crossovers out of
    # the Overflow, and imputes trait_c's missing cells.
    panel = sorted([*PANEL_POSITIONS, PANEL_ONLY_POSITION, *CROSSOVER_POSITIONS])
    assert _dense_alids(observed) == [_alid(p) for p in PANEL_POSITIONS]
    assert _dense_alids(completed) == [_alid(p) for p in panel]
    assert int(_overflow(observed)["offsets"][-1]) == N_OVERFLOW
    assert int(_overflow(completed)["offsets"][-1]) == N_OVERFLOW - N_CROSSOVERS
    flags = np.asarray(_imputed(completed)[:])
    for position in (11_000, 12_000):
        row, col = _dense_cell(completed, position, "trait_c")
        assert flags[row[0], col[0]] == 1, "completion must impute trait_c's missing cells"
    out = tmp_path / "verdict.json"

    result = _run(observed, completed, out)

    assert result.exit_code == 0, result.output
    verdict = _verdict(result, out)
    assert verdict["passed"] is True and verdict["failures"] == []
    assert verdict["layout"] == "hybrid" and verdict["seed"] == 7
    assert verdict["analyses"] == {"n_parent": 3, "n_child": 3, "identical": True}
    dense = verdict["components"]["dense"]
    assert (dense["axis"]["n_parent"], dense["axis"]["n_child"]) == (12, 12 + N_INSERTED)
    assert dense["bands_checked"] == 6  # fewer chunk-rows than --n-random: all of them
    assert {k: v for k, v in dense["totals"].items() if v} == {
        "cells_compared": N_PANEL * N_ANALYSES,
        "parent_observed": N_DENSE_OBSERVED,
        "inserted_rows": N_INSERTED,
        "missing_now_imputed": N_IMPUTED,
        "crossover_cells": N_CROSSOVERS,
    }
    overflow = verdict["components"]["overflow"]
    assert overflow["n_parent_associations"] == N_OVERFLOW
    assert overflow["n_child_associations"] == N_OVERFLOW - N_CROSSOVERS
    assert overflow["axis"]["n_parent"] == 18 and overflow["axis"]["n_child"] == 19
    assert overflow["analyses"] == [0, 1, 2]  # three Analyses, fewer than --n-random: all
    assert {k: v for k, v in overflow["totals"].items() if v} == {
        "parent_associations": N_OVERFLOW,
        "crossovers": N_CROSSOVERS,
        "child_associations": N_OVERFLOW - N_CROSSOVERS,
    }
    assert overflow["all_analyses"] == dict.fromkeys(
        (
            "observed_in_both", "imputed_cells", "analyses_count_mismatch",
            "associations_on_dropped_rows",
        ),
        0,
    )
    assert overflow["axis"]["parent_rows_unmapped"] == 0
    assert overflow["axis"]["dropped_alids"] == []
    crossovers = verdict["crossovers"]
    assert (crossovers["n"], crossovers["rows"]) == (N_CROSSOVERS, N_CROSSOVER_ROWS)
    assert not any(crossovers["totals"].values())


def _lookup(store: Path, position: int, analysis: str) -> dict[str, np.ndarray]:
    found = query_store(store).lookup([_alid(position)], [analysis])
    assert list(found["association_status"]) == ["observed"]
    return {plane: found[plane] for plane in ("z", "se", "eaf")}


# --- seam 2: negative controls ----------------------------------------------


def _change_a_dense_observation(store: Path) -> None:
    rows, cols = _dense_cell(store, 3000, "trait_b")
    plane = _dense_plane(store, DenseZPlane)
    _patch_dense(store, DenseZPlane, rows, cols, plane.points(rows, cols) + 1.0)


def _mark_an_overflow_association_imputed(store: Path) -> None:
    group = _overflow(store)
    flags = group.create_array(
        "imputed", shape=group["z"].shape, dtype="uint8", fill_value=0
    )
    flags[_overflow_position(store, 105_000, "trait_c")] = 1
    assert "imputed" in open_store(store).arrays(mode="r")["ragged"]


def _alter_a_crossover(store: Path) -> None:
    rows, cols = _dense_cell(store, 101_000, "trait_b")
    plane = _dense_plane(store, DenseZPlane)
    _patch_dense(store, DenseZPlane, rows, cols, plane.points(rows, cols) * 1.5)


def _failed_verdict(observed: Path, completed: Path, out: Path, *extra: str) -> dict:
    """Run the CLI on a pair that must fail, and the verdict it still wrote."""
    result = _run(observed, completed, out, *extra)
    assert result.exit_code == 1, result.output
    verdict = _verdict(result, out)
    assert verdict["passed"] is False
    return verdict


@pytest.mark.parametrize(
    ("perturb", "failure"),
    [
        (_mark_an_overflow_association_imputed, "overflow.imputed_cells"),
        (_alter_a_crossover, "crossovers.z_mismatch"),
    ],
    ids=lambda value: getattr(value, "__name__", value),
)
def test_a_perturbed_completed_hybrid_fails_on_the_right_counter(
    tmp_path, pair, perturb, failure
):
    observed, completed = pair
    perturb(completed)

    verdict = _failed_verdict(observed, completed, tmp_path / "verdict.json")

    assert failure in verdict["failures"]
    assert _counter(verdict, failure) == 1


# --- a part that was not compared is unchecked, not zero (issue #375) ------


def _rename_an_alid(store: Path, component: str, alid: bytes, replacement: bytes) -> None:
    """Give one row of an axis of `store` a nearby position's ALID, which no other Store holds.

    `component` is `""` for the shared axis or `"dense"` for the Dense Component's. The
    caller moves a position by one base (`1:3000:A:G` -> `1:3001:A:G`), so that row
    cannot be mapped. The new key sorts between the same neighbours as the old one, so
    the index stays searchable and only that one row's identity moves.
    """
    as_0_2_3(store)  # the fixed-width pair, a 0.2 release's, is the one corrupted
    path = store / component / "variant_alid_bytes.npy"
    alids = np.load(path)
    at = int(np.flatnonzero(alids == alid)[0])
    assert len(replacement) <= alids.dtype.itemsize
    alids[at] = replacement
    assert np.all(alids[:-1] < alids[1:]), "the renamed key must keep the index sorted"
    np.save(path, alids)


def test_an_unmappable_axis_leaves_every_part_unchecked(tmp_path, pair):
    """A part the axes cannot line up is unchecked in all three of a Hybrid verdict's parts.

    One source Dense row is given an ALID the completed axis does not hold, so the Dense
    axis cannot be mapped and no part of the pair is compared -- and the Z the Dense
    sample would have counted is planted in it. A counter reading 0 would claim a clean
    census of cells nobody read (issue #375).
    """
    observed, completed = pair
    _change_a_dense_observation(completed)
    assert not np.array_equal(
        _lookup(observed, 3000, "trait_b")["z"], _lookup(completed, 3000, "trait_b")["z"]
    ), "fixture must hold a Z the Dense sample would count"
    _rename_an_alid(observed, "dense", b"1:3000:A:G", b"1:3001:A:G")

    verdict = _failed_verdict(observed, completed, tmp_path / "verdict.json")

    assert verdict["failures"] == ["dense.parent_rows_unmapped"]
    assert verdict["components"]["dense"]["axis"]["parent_rows_unmapped"] == 1
    dense = verdict["components"]["dense"]
    assert dense["bands_checked"] == 0
    assert dense["bands_by_stratum"] == {
        "random": None, "chrom_edge": None, "final_partial": None,
        "writer_band_boundary": None,
    }
    assert dense["totals"]["z_mismatch"] is None
    assert all(value is None for value in dense["totals"].values()), dense["totals"]
    assert dense["max_abs_diff"] == {"z": None, "se": None, "eaf": None}
    overflow = verdict["components"]["overflow"]
    assert overflow["analyses_checked"] == 0
    assert all(value is None for value in overflow["totals"].values()), overflow["totals"]
    assert all(value is None for value in overflow["all_analyses"].values())
    assert overflow["max_abs_diff"] == {"z": None, "se": None, "eaf": None}
    crossovers = verdict["crossovers"]
    assert (crossovers["n"], crossovers["rows"]) == (None, None)
    assert all(value is None for value in crossovers["totals"].values()), crossovers["totals"]
    assert crossovers["max_abs_diff"] == {"z": None, "se": None, "eaf": None}
    assert crossovers["reencoding_max_abs_diff"] == {"z": None, "se": None, "eaf": None}


# --- a shared row no association sits on may be dropped (stores#478) ---------


def test_a_dropped_shared_row_an_association_sits_on_fails(tmp_path, pair):
    """A shared row left out of the completed axis must hold no source association.

    1:100000 is observed by trait_a and trait_b, so dropping it loses two associations.
    """
    observed, completed = pair
    _rename_an_alid(observed, "", b"1:100000:A:G", b"1:100001:A:G")

    verdict = _failed_verdict(observed, completed, tmp_path / "verdict.json")

    assert "overflow.associations_on_dropped_rows" in verdict["failures"]
    assert _counter(verdict, "overflow.associations_on_dropped_rows") == 2
    assert verdict["components"]["overflow"]["axis"]["dropped_alids"] == ["1:100001:A:G"]


# --- an infinite value is a value (issue #337) ------------------------------


# --- a crossover with only one of Z and SE, and one that is infinite --------

# 101,000 in trait_a is a crossover: the panel extends the Dense axis by it, so completion
# folds the Overflow association into the Dense Component and the Dense part sets the cell
# aside. The paired-marker rule is then the crossover check's to enforce (spec §15).
CROSSOVER_CELL = (101_000, "trait_a")


# --- a non-canonical missing marker (spec §15, issue #373) ------------------
#
# A float16 NaN other than `np.nan`'s 0x7e00 is an invalid state, not a missing one, and
# each part of a Hybrid pair reads cells of its own: the Dense Component (its own counters,
# `dense.`), the Overflow's associations (`overflow.`) and a crossover cell, which the Dense
# part sets aside for the crossover check (`crossovers.`).


def test_a_non_canonical_z_in_a_completed_crossover_fails(tmp_path, pair):
    """The Dense part withholds a crossover cell, so only the crossover check can see it.

    A crossover is an observed Dense cell, so its SE is a value: the marker that is
    wrong here is Z's payload alone, and the cell is `NON_CANONICAL` rather than
    `PARTIAL` because `states()` decides the payload last (spec §15).
    """
    observed, completed = pair
    group = float_plane_z(completed / "dense", DENSE_Z_GROUP)
    rows, cols = _dense_cell(completed, *CROSSOVER_CELL)
    cell = (int(rows[0]), int(cols[0]))
    assert not np.isnan(np.asarray(group["z"][cell], np.float32)), "the fixture's crossover"
    plant_payload_nan(group, cell)

    verdict = _failed_verdict(observed, completed, tmp_path / "verdict.json")

    assert verdict["crossovers"]["totals"]["non_canonical_marker"] == 1
    assert "crossovers.non_canonical_marker" in verdict["failures"]
    assert verdict["components"]["dense"]["totals"]["non_canonical_marker"] == 0


# --- seam 3: refusals --------------------------------------------------------


# --- seam 4: the sample ------------------------------------------------------




def test_a_crossover_set_aside_takes_its_score_with_its_z_and_se(monkeypatch) -> None:
    """Spec §20.4 sets a crossover on an inserted row aside for the crossover check. Its score goes
    with its Z and SE: a present crossover with code 233 is the crossover check's
    (`crossovers.observed_marked_imputed`), not a code on a missing cell for the Dense check
    (`imputed_mask_invalid`). Built on the view, to place the crossover on an inserted row; the
    end-to-end case on `complete-hybrid`'s output is `test_cpra_hybrid`'s
    `_a_scored_crossover_is_named_end_to_end`."""
    from opengwasdb.encoding.r2_pred import R2_NONE, imputed_from_codes
    from opengwasdb.validation.observed_view import _Cells, _invalid_codes, _Planes
    from opengwasdb.validation.observed_view_hybrid import _CrossoversSetAside

    z = np.array([[1.0, 2.0], [3.0, np.nan]], dtype=np.float32)
    codes = np.array([[R2_NONE, R2_NONE], [233, R2_NONE]], dtype=np.uint8)  # (1, 0) the crossover
    held = _Cells(z, z.copy(), z.copy(), imputed_from_codes(codes), codes.copy())
    assert _invalid_codes(_Cells(z, z.copy(), z.copy(), None, codes)) == 0  # present: not invalid
    monkeypatch.setattr(_Planes, "read", lambda self, r0, r1: held)
    aside = object.__new__(_CrossoversSetAside)
    aside._rows, aside._cols, aside.set_aside = np.array([1]), np.array([0]), 0
    seen = aside.read(0, 2)
    assert np.isnan(seen.z[1, 0]) and seen.codes[1, 0] == R2_NONE and seen.flags[1, 0] == 0
    assert _invalid_codes(seen) == 0, "the set-aside crossover is not a malformed mask"
    assert aside.set_aside == 1
