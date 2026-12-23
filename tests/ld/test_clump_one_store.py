"""#538: clumping reads Y and MT from the ancestry's one Genotype Store (ADR 0113).

A Genotype Store of 0.3.0 reads each chromosome from its own sample mask, with its own n and
t_far, so the ancestry's one Store, given as its `--ld-store`, clumps its Analyses' Y and MT rows
too, each at its chromosome's t_far. `--ld-store-y` and `--ld-store-mt` stay for LD Stores and
older Genotype Stores.

The fixture, at k = 0 (seam 4):

- an **X fileset**: chr22's records relabelled X, the first 150 moved into PAR1, every male's
  calls hemizygous (`test_build_ploidy.x_calls`);
- the **Y and MT filesets** of `test_genotype_one_store`, each with its Effective Keep beside it
  (Y: the 386 males of a psam that also lists the 385 females, with Y calls planted; MT: 616 of
  the 771);
- the **separate Stores** of today's R2 build: X alone (the main Store), Y alone from its males,
  MT alone from its keep;
- the **one Store** of the three filesets, built with the panel's keep;
- a **Hybrid** 0.4.0 Store Release of two EUR Analyses, each with 40 hits on PAR1, non-PAR X, Y
  and MT, every |z| distinct.

Clumped against the one Store, the Hybrid's Clumps, `lead` and `r`, equal its Clumps against the
separate Stores, row for row; the separate Stores are the independent source. And separate Stores
of format 0.2.0, as the interim EUR Stores are, still read, validate and clump the same (seam 5).
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import build_fixtures as fx
import numpy as np
import panel_genome
import pytest
import testdata
from clump_stores import set_ancestry
from cpra_hybrid_cases import _HEADER, _VCF, _row
from ogquery.ld.query.ldstore import open as open_ld_store
from pass2_fixtures import write_vcf
from store_copies import private_sidecar_copy
from test_build_ploidy import PAR1_FROM, chr22, write, x_calls
from test_clump_mt import _haploid_dbsnp, _ok
from test_genotype_one_store import filesets, keys

import opengwasdb.ld
from opengwasdb.clumps import ClumpRefusal, clump_store, read_clumps
from opengwasdb.ld.build import build_genotypes
from opengwasdb.store import open_store
from opengwasdb.validation import validate_store
from opengwasdb.validation.rules.clumps import RULES
from opengwasdb.variants.ploidy import X_PARS

ANCESTRY = "EUR"
HITS = 40
PAR_RECORDS = 150
#: PAR1's last X position (GRCh38), the ploidy zones' owner's.
X_PAR1_STOP = X_PARS[0][1]


def x_positions() -> np.ndarray[Any, Any]:
    """chr22's positions, the first `PAR_RECORDS` moved into PAR1, 1 kb apart."""
    positions = testdata.variants().pos[chr22()].copy()
    positions[:PAR_RECORDS] = PAR1_FROM + np.arange(PAR_RECORDS) * 1_000
    return positions


# Each Store is a fixture of its own, built when a test first needs it, so no one test's setup
# carries every build (CONTRIBUTING.md, Test tiers: an LD test fits in 5 s).


@pytest.fixture(scope="module")
def made(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """The X, Y and MT filesets, the Byte Genome every build shares (a Store Release joins every
    store it is clumped against on one sequence digest), and the directory they are built in."""
    root = tmp_path_factory.mktemp("clump_one_store")
    x = write(root / "x", "X", x_calls(), positions=x_positions())
    made = filesets(root)
    placed = panel_genome.records((x, made["y"], made["mt"]))
    held = {chrom for chrom, _, _ in placed}
    primary = (*map(str, range(1, 23)), "X", "Y", "MT")
    other = [(chrom, 1, "A") for chrom in primary if chrom not in held]
    genome = panel_genome.write_genome(root / "genome.bytes", [*placed, *other])
    return {**made, "x": x, "root": root, "byte_genome": genome}


def _built(made: dict[str, Path], name: str, *pgens: Path, keep: Path | None = None) -> Path:
    out = made["root"] / name
    extra = {} if keep is None else {"keep": keep}
    build_genotypes(fx.inputs(pgens[0], pgen=pgens, byte_genome=made["byte_genome"], **extra), out)
    return out


@pytest.fixture(scope="module")
def one(made: dict[str, Path]) -> Path:
    """The one Store of X, Y and MT, with the panel's keep."""
    return _built(made, "one", made["x"], made["y"], made["mt"])


@pytest.fixture(scope="module")
def separate(made: dict[str, Path]) -> dict[str, Path]:
    """Today's separate Stores: X alone (the main Store), Y alone and MT alone from their keeps."""
    root = made["root"]
    return {
        "main": _built(made, "main", made["x"]),
        "y": _built(made, "y_store", made["y"], keep=root / "y.keep"),
        "mt": _built(made, "mt_store", made["mt"], keep=root / "mt.keep"),
    }


def _hits(one: Path) -> list[tuple[str, int, str, str]]:
    """40 hits on PAR1, non-PAR X, Y and MT, from the one Store, whose variants on each are the
    separate Stores' (`test_genotype_one_store`)."""
    x = keys(one, "X")
    par = [k for k in x if int(k.split(":")[1]) <= X_PAR1_STOP][:HITS]
    non_par = [k for k in x if int(k.split(":")[1]) > X_PAR1_STOP][:HITS]
    picked = [*par, *non_par, *keys(one, "Y")[:HITS], *keys(one, "MT")[:HITS]]
    assert len(picked) == 4 * HITS, "the fixture holds 40 hits of each kind"
    return [(c, int(p), r, a) for c, p, r, a in (k.split(":") for k in picked)]


@pytest.fixture(scope="module")
def release(
    made: dict[str, Path], one: Path, tmp_path_factory: pytest.TempPathFactory
) -> Path:
    """The Hybrid of the module docstring, Observed-Only, unclumped."""
    root = tmp_path_factory.mktemp("one_store_hybrid")
    genome = made["byte_genome"]
    rows = _hits(one)
    dbsnp = _haploid_dbsnp(root / "dbsnp", genome, ":".join(map(str, rows[0])))
    manifest = root / "source.tsv"
    manifest.write_text(_HEADER + "".join(
        _row(name, write_vcf(root / f"{name}.vcf", [
            (chrom, pos, ref, alt, 40.0 - 0.1 * (i if name == "a" else len(rows) - i), 1.0, 0.3)
            for i, (chrom, pos, ref, alt) in enumerate(rows)
        ]), _VCF)
        for name in ("a", "b")
    ), encoding="utf-8")
    references = ["--byte-genome", str(genome), "--dbsnp", str(dbsnp)]
    axis = root / "axis.tsv.gz"
    observed = root / "observed"
    _ok("extract-variant-reference", str(manifest), "--output-path", str(axis), *references)
    _ok("build-hybrid", str(manifest), str(observed), *references, "--variant-reference",
        str(axis), "--store-id", "one-store-clumps", "--release-id", "one-store-observed",
        "--admission-record", str(root / "admission"))
    set_ancestry(observed, {"a": ANCESTRY, "b": ANCESTRY})
    return observed


def _clumped(release: Path, to: Path, *stores: dict[str, Path]) -> list[Any]:
    """`release` copied to `to` and clumped against `stores` (LD, Y, MT), its Clumps read back."""
    copy = Path(shutil.copytree(release, to))
    clump_store(copy, *stores)
    return [c.clumps for c in read_clumps(open_store(copy))]


def _chromosomes(release: Path) -> list[np.ndarray[Any, Any]]:
    """Each component's tier rows' chromosomes, in its row order."""
    from opengwasdb.clumps import Tiers, ancestries, tier_components

    opened = open_store(release)
    tiers = Tiers.read(opened, tier_components(opened, len(ancestries(opened))))
    return [tiers.identity.chromosome[rows] for rows in tiers.identity_rows]


def _same_clumps(one: list[Any], other: list[Any]) -> None:
    assert len(one) == len(other) and one
    for mine, theirs in zip(one, other, strict=True):
        assert mine is not None and theirs is not None
        np.testing.assert_array_equal(mine.lead, theirs.lead)
        np.testing.assert_array_equal(mine.r, theirs.r)


# The fixtures are asserted meaningful first, one stage a test, so each stage's build is its own
# test's setup and no one setup carries them all (CONTRIBUTING.md, Test tiers: 5 s).


def test_the_fixture_s_filesets_hold_par1_and_non_par_x_beside_y_and_mt(
    made: dict[str, Path],
) -> None:
    positions = x_positions()
    assert (positions <= X_PAR1_STOP).sum() == PAR_RECORDS and (positions > X_PAR1_STOP).any()
    assert {"x", "y", "mt", "byte_genome"} <= set(made)


def test_the_one_store_holds_x_whole_and_y_and_mt_on_their_masks(one: Path) -> None:
    with open_ld_store(one) as ld:
        held = ld.provenance["chromosomes"]
    assert {name: held[name]["n"] for name in held} == {"X": 771, "Y": 386, "MT": 616}


def test_the_hybrid_is_two_analyses_of_the_one_store_s_ancestry(release: Path) -> None:
    from opengwasdb.clumps import ancestries

    assert ancestries(open_store(release)) == [ANCESTRY, ANCESTRY]


def test_the_one_store_is_recorded_for_y_and_mt_at_their_own_n_and_t_far(
    one: Path, release: Path, tmp_path: Path
) -> None:
    copy = Path(shutil.copytree(release, tmp_path / "one"))
    run = clump_store(copy, {ANCESTRY: one})
    with open_ld_store(one) as ld:
        held = ld.provenance["chromosomes"]
    for key, name in (("ld_stores_y", "Y"), ("ld_stores_mt", "MT")):
        entry = getattr(run, key)[ANCESTRY]
        assert entry["location"] == str(one)
        assert (entry["n"], entry["t_far"], entry["r2"]) == (
            held[name]["n"], held[name]["t_far"], held[name]["t_far"])
    assert run.ld_stores[ANCESTRY]["n"] == 771
    result = validate_store(copy, rules=[rule.name for rule in RULES],
                            ld_stores={ANCESTRY: one})
    assert result.ok, [f.as_dict() for f in result.findings]
    assert "clumps.reclump" not in result.skipped, "the re-clump ran, with the one Store alone"


def test_the_hybrid_clumps_against_the_one_store_as_against_the_separate_stores(
    one: Path, separate: dict[str, Path], release: Path, tmp_path: Path
) -> None:
    apart = _clumped(release, tmp_path / "separate", {ANCESTRY: separate["main"]},
                     {ANCESTRY: separate["y"]}, {ANCESTRY: separate["mt"]})
    together = _clumped(release, tmp_path / "one", {ANCESTRY: one})
    # Meaningful: every hit is clumped, and on each chromosome some hit is a member of another's
    # clump, its r not the +r_scale a lead's is (§18.1).
    chromosome = np.concatenate(_chromosomes(release))
    lead = np.concatenate([c.lead for c in apart])
    r = np.concatenate([c.r for c in apart])
    assert (lead >= 0).all(), "no hit is absent"
    for name in ("X", "Y", "MT"):
        on = chromosome == name
        assert on.sum() == (4 if name == "X" else 2) * HITS, f"both Analyses' {name} hits"
        assert (r[on] != fx.R_SCALE).any(), f"some {name} hit is a member, not a lead"
    _same_clumps(together, apart)


def test_another_y_store_beside_a_store_holding_y_is_refused(
    one: Path, separate: dict[str, Path], release: Path, tmp_path: Path
) -> None:
    copy = Path(shutil.copytree(release, tmp_path / "both"))
    with pytest.raises(ClumpRefusal, match="holds Y under its own sample mask"):
        clump_store(copy, {ANCESTRY: one}, {ANCESTRY: separate["y"]})
    assert not (copy / "dense" / "data.zarr" / "top_hits" / "p_5e_08" / "clumps").exists()
    # The same Store given again, as a splice re-gives a recorded store, is the one it holds.
    clump_store(copy, {ANCESTRY: one}, {ANCESTRY: one})


# ── the one Store as the Y and MT Store beside another LD Store (stores#601) ───────────────
# EUR's LD Store is Pan-UKB, which holds neither Y nor MT; its Y and MT rows clump against the
# HGDP+1kGP EUR Genotype Store, which holds every chromosome (owner, 7 Dec 2026), and codes r at
# another scale (511, Pan-UKB 2047).


def _at_scale(store: Path, to: Path, scale: int) -> Path:
    """`store`, a Genotype Store, coding r at `scale`: it computes r per query, so its scale is
    a choice of how finely it codes it, as an LD Store's at build."""
    copy, root, record = private_sidecar_copy(store, to)
    record["encoding"] = {**record["encoding"], "r_scale": scale}
    root.attrs["genotype_store"] = record
    return copy


def test_a_store_holding_y_and_mt_among_others_is_their_store_beside_another_ld_store(
    one: Path, separate: dict[str, Path], release: Path, tmp_path: Path
) -> None:
    apart = _clumped(release, tmp_path / "separate", {ANCESTRY: separate["main"]},
                     {ANCESTRY: separate["y"]}, {ANCESTRY: separate["mt"]})
    beside = _clumped(release, tmp_path / "beside", {ANCESTRY: separate["main"]},
                      {ANCESTRY: one}, {ANCESTRY: one})
    _same_clumps(beside, apart)
    copy = tmp_path / "beside"
    result = validate_store(copy, rules=[rule.name for rule in RULES],
                            ld_stores={ANCESTRY: separate["main"]},
                            ld_stores_y={ANCESTRY: one}, ld_stores_mt={ANCESTRY: one})
    assert result.ok, [f.as_dict() for f in result.findings]
    assert "clumps.reclump" not in result.skipped


def test_y_and_mt_rows_are_coded_at_their_ld_store_s_scale_rounded_away_from_zero(
    one: Path, separate: dict[str, Path], release: Path, tmp_path: Path
) -> None:
    fine = 2047
    main = _at_scale(separate["main"], tmp_path / "main", fine)
    with open_ld_store(main) as ld:
        assert ld.provenance["encoding"]["r_scale"] == fine, "the main Store codes at 2047"
    apart = _clumped(release, tmp_path / "separate", {ANCESTRY: separate["main"]},
                     {ANCESTRY: separate["y"]}, {ANCESTRY: separate["mt"]})
    copy = tmp_path / "fine"
    run_clumps = _clumped(release, copy, {ANCESTRY: main}, {ANCESTRY: one}, {ANCESTRY: one})
    chromosome = np.concatenate(_chromosomes(release))
    haploid = np.isin(chromosome, ["Y", "MT"])
    lead = np.concatenate([c.lead for c in run_clumps])
    r = np.concatenate([c.r for c in run_clumps]).astype(np.int64)
    was = np.concatenate([c.r for c in apart]).astype(np.int64)
    np.testing.assert_array_equal(lead[haploid], np.concatenate([c.lead for c in apart])[haploid])
    member = haploid & (was != fx.R_SCALE)
    assert member.any(), "some Y or MT hit is a member"
    # A lead is +2047; a member's code is its 511 code's r rounded away from zero at 2047.
    assert (r[haploid & (was == fx.R_SCALE)] == fine).all()
    expected = np.sign(was[member]) * np.ceil(np.abs(was[member]) / fx.R_SCALE * fine - 1e-9)
    np.testing.assert_array_equal(r[member], expected.astype(np.int64))
    result = validate_store(copy, rules=[rule.name for rule in RULES],
                            ld_stores={ANCESTRY: main},
                            ld_stores_y={ANCESTRY: one}, ld_stores_mt={ANCESTRY: one})
    assert result.ok, [f.as_dict() for f in result.findings]
    assert "clumps.reclump" not in result.skipped


# ── seam 5: Genotype Stores of 0.2.0, as the interim EUR main, Y and MT Stores are ──────────


def as_0_2_0(store: Path, to: Path) -> Path:
    """`store`, a 0.3.0 Genotype Store of one sample axis, as a 0.2.0 Store of the same data:
    0.2.0 is 0.3.0 without `sample_masks`, `chromosomes` and each fileset's `mask`, its arrays
    byte for byte the same when the one mask is the whole axis."""
    copy, root, record = private_sidecar_copy(store, to)
    assert len(record["sample_masks"]) == 1, "a store of one sample axis"
    record["format_version"] = "0.2.0"
    del record["sample_masks"], record["chromosomes"]
    for fileset in record["filesets"]:
        del fileset["mask"]
    root.attrs["genotype_store"] = record
    return copy


def test_genotype_stores_of_0_2_0_still_read_validate_and_clump(
    separate: dict[str, Path], release: Path, tmp_path: Path
) -> None:
    stores = separate
    old = {name: as_0_2_0(stores[name], tmp_path / name) for name in ("main", "y", "mt")}
    for name, store in old.items():
        assert json.loads((store / "zarr.json").read_text())["attributes"]["genotype_store"][
            "format_version"] == "0.2.0"
        assert not any(opengwasdb.ld.validate(store).values()), f"the 0.2.0 {name} validates"
    y = keys(stores["y"], "Y")[:50]
    with open_ld_store(old["y"]) as was, open_ld_store(stores["y"]) as now:
        np.testing.assert_array_equal(was.matrix(y).r, now.matrix(y).r)
    separate = _clumped(release, tmp_path / "separate", {ANCESTRY: stores["main"]},
                        {ANCESTRY: stores["y"]}, {ANCESTRY: stores["mt"]})
    older = _clumped(release, tmp_path / "older", {ANCESTRY: old["main"]},
                     {ANCESTRY: old["y"]}, {ANCESTRY: old["mt"]})
    _same_clumps(older, separate)
