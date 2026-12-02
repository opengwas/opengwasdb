"""#538: one Genotype Store per ancestry holds the autosomes, X, Y and MT, each chromosome read from
its own sample mask, with its own n and t_far (ADR 0113, superseding ADR 0109 decisions 5 and 14
for Genotype Stores).

The fixture is the interim layout and the one-Store layout of the same inputs, at k = 10:

- the **main Store**: the Test Panel (chr21, chr22), every one of its 771 samples;
- a **Y fileset**: chr22's records relabelled Y, every sample hemizygous (`test_build_ploidy`).
  Its psam holds the 385 females too, with Y calls planted, as a fileset holding them would; its
  conversion kept the 386 males, written beside it as `y.keep`, as `haploid.convert` writes it;
- an **MT fileset**: chr22's records relabelled MT, its conversion keeping the panel less every
  fifth sample (616 of 771: indexes 0, 5, ..., 770 go, playing the samples with no chrM call),
  in `mt.keep`;
- the **separate Y and MT Stores** today's R2 build makes: each fileset alone, built with its
  effective keep and the main Store's borrowed PC Check (ADR 0109, D5);
- the **one Store**: the three filesets together, built with the panel's keep.

LD on Y and MT read from the one Store must equal, code for code and NaN for NaN, LD computed
without the code under test: `oracle_units`' least squares on the design (the base branch's
adjustment) over each Effective Keep's samples. The separate Stores are built by the code under
test, so they are not the control: they and the one Store could agree while both differed from a
build before #538 (review 538b).
"""

from __future__ import annotations

import importlib
import os
import shutil
from pathlib import Path
from typing import Any

import build_fixtures as fx
import numpy as np
import numpy.typing as npt
import panel_genome
import pytest
import test_build_ploidy as ploidy
import test_mask_covariates as oracle
import testdata
from ogquery.genome import ByteGenome
from ogquery.ld.format import InputError
from ogquery.ld.query.ldstore import open as open_ld_store
from store_copies import private_sidecar_copy
from test_build_borrowed_pc_check import record

import opengwasdb.ld
from opengwasdb.ld.build import build_genotypes, haploid
from opengwasdb.ld.build.haploid import _write_keep
from opengwasdb.ld.build.inputs import Samples, psam_column, psam_iids, read_keep
from opengwasdb.ld.format import FAR_BP, NEAR_BP, REncoding, t_far

K = 10


def mt_covered() -> list[str]:
    """MT's effective keep: the panel's keep less every fifth sample."""
    kept = read_keep(testdata.panel().keep, fx.PANEL_ID)
    return [iid for i, iid in enumerate(kept) if i % 5]


def uncovered() -> npt.NDArray[np.int64]:
    """The psam columns of the samples MT's conversion left out, every fifth: they have no chrM
    call, so their MT calls are missing, as a sample's with no call at all are."""
    covered = set(mt_covered())
    return np.array(
        [i for i, iid in enumerate(psam_iids(testdata.panel().psam, fx.PANEL_ID))
         if iid not in covered],
        dtype=np.int64,
    )


def filesets(root: Path) -> dict[str, Path]:
    """The Y and MT filesets of the module docstring, each with its effective keep beside it."""
    calls = ploidy.hemizygous(fx.hard_calls()[ploidy.chr22()], np.ones(ploidy.N, dtype=np.bool_))
    y = ploidy.write(root / "y", "Y", calls)
    shutil.copyfile(ploidy.males_keep(root), root / "y.keep")
    mt_calls = calls.copy()
    mt_calls[:, uncovered()] = haploid._MISSING
    mt = ploidy.write(root / "mt", "MT", mt_calls, positions=ploidy.mt_positions())
    covered = mt_covered()
    _write_keep(root / "mt.keep", covered)
    ploidy.converted(mt, Samples(tuple(covered)).sha256())
    return {"y": y, "mt": mt}


# Each Store is a fixture of its own, built when a test first needs it, so no one test's setup
# carries every build (CONTRIBUTING.md, Test tiers: an LD test fits in 5 s).


@pytest.fixture(scope="module")
def made(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """The Y and MT filesets, and the directory every Store of the module is built in."""
    root = tmp_path_factory.mktemp("one-store")
    return {**filesets(root), "root": root}


@pytest.fixture(scope="module")
def genome(made: dict[str, Path]) -> Path:
    """One Byte Genome for every build, as the real ones share GRCh38's: a Store Release joins
    every store it is clumped against on one sequence digest."""
    return panel_genome.genome_for((testdata.panel().pgen, made["y"], made["mt"]))


@pytest.fixture(scope="module")
def main(made: dict[str, Path], genome: Path) -> Path:
    """The main Store: the Test Panel alone, at k = 10."""
    out = made["root"] / "main"
    build_genotypes(fx.inputs(testdata.panel().pgen, K, byte_genome=genome), out)
    return out


@pytest.fixture(scope="module")
def one(made: dict[str, Path], genome: Path) -> Path:
    """The one Store: the Test Panel, Y and MT, with the panel's keep."""
    out = made["root"] / "one"
    pgens = (testdata.panel().pgen, made["y"], made["mt"])
    build_genotypes(fx.inputs(testdata.panel().pgen, K, pgen=pgens, byte_genome=genome), out)
    return out


def _alone(made: dict[str, Path], genome: Path, main: Path, name: str) -> Path:
    """`name`'s fileset built alone with its Effective Keep, borrowing the main Store's PC Check:
    today's separate Y or MT Store (ADR 0109, D5)."""
    out = made["root"] / f"{name}_store"
    build_genotypes(
        fx.inputs(made[name], K, keep=made["root"] / f"{name}.keep", pc_check_from=main,
                  byte_genome=genome),
        out,
    )
    return out


@pytest.fixture(scope="module")
def y_store(made: dict[str, Path], genome: Path, main: Path) -> Path:
    return _alone(made, genome, main, "y")


@pytest.fixture(scope="module")
def mt_store(made: dict[str, Path], genome: Path, main: Path) -> Path:
    return _alone(made, genome, main, "mt")


def keys(store: Path, chrom: str) -> list[str]:
    """The CPRAs `store` holds on `chrom`, in its order."""
    with open_ld_store(store) as ld:
        found: list[str] = ld.variants_in(chrom, 0, 1 << 40).keys.tolist()
    return found


def matrix(store: Path, alids: list[str]) -> np.ndarray[Any, Any]:
    with open_ld_store(store) as ld:
        found: np.ndarray[Any, Any] = ld.matrix(alids).r
    return found


def test_the_autosomes_of_the_one_store_equal_the_main_store_s(main: Path, one: Path) -> None:
    """The autosomes keep every sample, so adding Y and MT changes none of their r."""
    alids = keys(main, "22")[:300]
    np.testing.assert_array_equal(matrix(one, alids), matrix(main, alids))


def test_the_fixture_s_masks_are_not_the_whole_axis(
    main: Path, y_store: Path, mt_store: Path
) -> None:
    """Y and MT each hold fewer samples than the main Store, so their n, basis and t_far differ
    from the axis's, and Y holds pairs beyond near_bp, where only t_far keeps a pair."""
    held = {"main": main, "y": y_store, "mt": mt_store}
    n = {name: record(store)["panel"]["n"] for name, store in held.items()}
    assert n == {"main": 771, "y": int(ploidy.MALES.sum()), "mt": len(mt_covered())}
    assert len({record(store)["t_far"] for store in held.values()}) == 3
    positions = [int(k.split(":")[1]) for k in keys(y_store, "Y")]
    assert max(positions) - min(positions) > NEAR_BP


def _haploid(
    chrom: str,
) -> tuple[npt.NDArray[np.int8], npt.NDArray[np.bool_], npt.NDArray[np.int64]]:
    """`chrom`'s fileset as `filesets` writes it, from the fixture alone: its calls (hemizygous,
    coded 0/2), the psam columns of its Effective Keep (Y: the males; MT: the samples with a chrM
    call) and its records' positions."""
    calls = ploidy.hemizygous(fx.hard_calls()[ploidy.chr22()], np.ones(ploidy.N, dtype=np.bool_))
    if chrom == "Y":
        return calls, ploidy.MALES, testdata.variants().pos[ploidy.chr22()]
    covered = set(mt_covered())
    psam = psam_iids(testdata.panel().psam, fx.PANEL_ID)
    return calls, np.array([iid in covered for iid in psam]), ploidy.mt_positions()


def _expected_keys(chrom: str, genome: Path) -> list[str]:
    """The keys the one Store must hold on `chrom`, from its fileset's pvar records and the
    filters alone, never from the Store under test (review 538c): a record whose REF is the Byte
    Genome's at its span, keyed as its pvar spells it, whose minor allele is carried by at least
    `mac_min_haploid` of its Effective Keep's samples (one copy each)."""
    calls, kept, positions = _haploid(chrom)
    carriers = (calls[:, kept] > 0).sum(axis=1)
    mac = np.minimum(carriers, int(kept.sum()) - carriers)
    floor = fx.inputs(testdata.panel().pgen, K).mac_min_haploid
    text = fx.pvar_lines()
    found = []
    with ByteGenome.open(genome) as bases:
        for row, position, count in zip(ploidy.chr22(), positions, mac, strict=True):
            ref, alt = text[1 + int(row)].split("\t")[3:5]
            at = int(position) - 1
            if count >= floor and bases.fetch(chrom, at, at + len(ref)) == ref:
                found.append(f"{chrom}:{int(position)}:{ref}:{alt}")
    return found


def _oracle_codes(chrom: str, alids: list[str], covariates: list[str]) -> npt.NDArray[np.float64]:
    """The codes the one Store must give on `chrom`, by an independent path: the fileset's calls
    as `filesets` writes them, over its Effective Keep's samples (psam order, the axis's), with
    the intercept and the main Store's chosen PCs over those samples regressed out by
    `test_mask_covariates.oracle_units` (least squares on the design, no QR), r signed
    for ALT and quantised. A pair is NaN past far_bp, or past near_bp with a code below the far
    floor of t_far(n, k) (`ld.format.t_far`, the format's one definition). Keys are matched to
    pvar records by position and alleles, so no row map of the Store under test is read."""
    calls, kept, positions = _haploid(chrom)
    psam = psam_iids(testdata.panel().psam, fx.PANEL_ID)
    text = fx.pvar_lines()
    at = {
        (int(position), *text[1 + int(row)].split("\t")[3:5]): i
        for i, (row, position) in enumerate(zip(ploidy.chr22(), positions, strict=True))
    }
    rows = np.array([at[(int(p), r, a)] for _, p, r, a in (key.split(":") for key in alids)])
    pcs = testdata.pcs()
    by_iid = {iid: i for i, iid in enumerate(pcs.iids)}
    columns = [pcs.names.index(name) for name in covariates]
    values = pcs.values[[by_iid[iid] for iid in np.array(psam)[kept]]][:, columns]
    dosages = calls[rows][:, kept].astype(np.float64)
    unit = oracle.oracle_units(dosages, values)
    enc = REncoding(fx.R_SCALE)
    codes = enc.quantise(np.clip(unit @ unit.T, -1, 1)).astype(np.float64)
    floor = enc.far_code_floor(t_far(int(kept.sum()), len(covariates)))
    apart = np.abs(positions[rows][:, None] - positions[rows][None, :])
    codes[(apart > FAR_BP) | ((apart > NEAR_BP) & (np.abs(codes) < floor))] = np.nan
    return codes


@pytest.mark.parametrize("chrom", ["Y", "MT"])
def test_ld_on_y_and_mt_from_the_one_store_equals_an_independent_oracle(
    main: Path, one: Path, genome: Path, chrom: str
) -> None:
    """LD on Y and MT read from the one Store equals, code for code and NaN for NaN, LD computed
    without the code under test (`_oracle_codes`), so the one Store and a standalone Store built
    by the same code cannot agree while both differ from a build before #538 (review 538b). The
    keys are the oracle's too (`_expected_keys`): a variant the Store dropped fails (review
    538c)."""
    alids = _expected_keys(chrom, genome)
    assert len(alids) > 500, "most of the 593 records pass"
    assert keys(one, chrom) == alids
    covariates = record(main)["adjustment"]["covariates"]
    assert len(covariates) == K, "the PCs are the main Store's chosen ten"
    expected = _oracle_codes(chrom, alids, covariates)
    held = ~np.isnan(expected)
    assert (np.abs(expected[held]) < fx.R_SCALE).any(), "r is not all ±1"
    if chrom == "Y":  # MT spans 6 kb; Y's chr22 positions span 34 Mb, past near_bp
        assert (~held).any(), "some far pairs on Y are below Y's t_far"
    found = REncoding(fx.R_SCALE)
    actual = matrix(one, alids)
    np.testing.assert_array_equal(np.isnan(actual), ~held)
    np.testing.assert_array_equal(found.quantise(actual[held]), expected[held])


# ── seam 2: a sample outside a chromosome's mask is never read as a genotype ────────────────


def _psam_sexes(pgen: Path) -> list[str]:
    """The SEX of each of `pgen`'s psam samples, in its order, by the build's own psam readers."""
    psam = pgen.with_suffix(".psam")
    sexes = psam_column(psam, "SEX", fx.PANEL_ID)
    assert sexes is not None
    return [sexes[iid] for iid in psam_iids(psam, fx.PANEL_ID)]


def test_the_y_fileset_holds_females_with_y_calls(made: dict[str, Path]) -> None:
    """The planted rows: the Y pgen's psam lists the 385 females, and their Y calls are not all
    REF, so a female read as a genotype would move r (and a build would refuse her on Y)."""
    pgen = made["y"]
    females = np.flatnonzero(np.array(_psam_sexes(pgen)) == "2")
    assert len(females) == 385
    calls = ploidy.hemizygous(fx.hard_calls()[ploidy.chr22()], np.ones(ploidy.N, dtype=np.bool_))
    assert (calls[:, females] != 0).any()


def test_y_is_read_for_its_males_alone(made: dict[str, Path], one: Path) -> None:
    """The one Store's Y fileset selects the 386 males of its psam, no female, and its mask is
    the males on the axis (seam 2)."""
    held = record(one)
    y = next(f for f in held["filesets"] if f["pgen"]["path"].endswith("y.pgen"))
    sexes = _psam_sexes(made["y"])
    assert len(y["subset"]) == 386
    assert {sexes[i] for i in y["subset"]} == {"1"}, "no female is selected on Y"
    mask = held["sample_masks"][y["mask"]]
    assert mask["n"] == 386 and held["chromosomes"]["Y"]["females"] == 0


@pytest.mark.parametrize("reader", ["validate", "open"])
def test_a_y_selection_holding_a_female_is_refused(
    made: dict[str, Path], one: Path, tmp_path: Path, reader: str
) -> None:
    """The Y fileset's selection edited to read a female in place of a male, the count kept:
    validation names the fileset's mask, and ogquery refuses the Store at open (seam 2)."""
    copy, root, held = private_sidecar_copy(one, tmp_path)
    y = next(f for f in held["filesets"] if f["pgen"]["path"].endswith("y.pgen"))
    sexes = _psam_sexes(made["y"])
    female = next(i for i, sex in enumerate(sexes) if sex == "2")
    y["subset"] = sorted([*y["subset"][1:], female])
    root.attrs["genotype_store"] = held
    if reader == "validate":
        findings = opengwasdb.ld.validate(copy)
        assert any("never read as a genotype" in f.message for f in findings["genotypes.masks"])
    else:
        with pytest.raises(opengwasdb.ld.InputError, match="y.psam.*mask"):
            open_ld_store(copy)


def test_a_partial_x_fileset_is_refused_before_its_variants_are_filtered(
    tmp_path: Path,
) -> None:
    """ADR 0113, decision 3: X keeps every sample. An X fileset converted for MT's 616 of the 771
    kept samples, whose every variant is monomorphic, so the MAC filter drops them all: judged
    by the chromosomes that survive filtering, the build wrote a Store without X and no word of
    it. Judged by the fileset's own chromosomes, before a call is decoded, it is refused."""
    calls = np.zeros_like(fx.hard_calls()[ploidy.chr22()])
    assert not calls.any(), "every X variant is monomorphic, so filtering drops it"
    x = ploidy.write(tmp_path / "x", "X", calls)
    covered = mt_covered()
    _write_keep(tmp_path / "x.keep", covered)
    ploidy.converted(x, Samples(tuple(covered)).sha256(), "X")
    pgens = (testdata.panel().pgen, x)
    with pytest.raises(opengwasdb.ld.InputError, match=r"x\.pgen is read for 616 of the 771.*X"):
        build_genotypes(fx.inputs(testdata.panel().pgen, pgen=pgens), tmp_path / "store")


def _read_for(record: dict[str, Any], stem: str, columns: list[int]) -> None:
    """`stem`'s fileset rewritten, consistently, to read the psam `columns` (ascending), which
    are the axis's positions too (every fileset here lists the Test Panel's samples in its
    order): its subset, its mask's positions, its mask's digest and its recorded conversion's
    Effective Keep all agree, so only the source can tell what was read."""
    fileset = next(f for f in record["filesets"] if f["pgen"]["path"].endswith(f"{stem}.pgen"))
    iids = psam_iids(testdata.panel().psam, fx.PANEL_ID)
    mask = record["sample_masks"][fileset["mask"]]
    assert len(columns) == mask["n"] and fileset["order"] is None
    fileset["subset"], mask["samples"] = list(columns), list(columns)
    mask["samples_sha256"] = Samples(tuple(iids[i] for i in columns)).sha256()
    conversions = record["variant_filters"]["ploidy"]["conversions"]
    conversions[f"{stem}.pgen"]["samples_sha256"] = mask["samples_sha256"]


def test_a_y_mask_consistently_rewritten_to_a_female_fails_validation(
    made: dict[str, Path], one: Path, tmp_path: Path
) -> None:
    """The review's tampering: Y's subset, mask positions and digest rewritten together to read a
    female in place of a male, Y's recorded females left at 0. Every record agrees with every
    other, so validation holds Y's mask to the source psams' males: it names the female."""
    copy, root, held = private_sidecar_copy(one, tmp_path)
    sexes = _psam_sexes(made["y"])
    female = next(i for i, sex in enumerate(sexes) if sex == "2")
    y = next(f for f in held["filesets"] if f["pgen"]["path"].endswith("y.pgen"))
    _read_for(held, "y", sorted([*y["subset"][1:], female]))
    assert held["chromosomes"]["Y"]["females"] == 0, "the record still says no female"
    root.attrs["genotype_store"] = held
    findings = opengwasdb.ld.validate(copy)["genotypes.masks"]
    named = psam_iids(testdata.panel().psam, fx.PANEL_ID)[female]
    assert any("not give as male" in f.message and named in f.message for f in findings), findings


def test_an_mt_mask_consistently_rewritten_to_a_sample_with_no_chrm_call_fails_validation(
    one: Path, tmp_path: Path
) -> None:
    """MT's subset, mask positions and digest rewritten together to read a sample its conversion
    left out (no chrM call) in place of one it kept: validation reads MT's calls for its mask and
    names the sample with none."""
    copy, root, held = private_sidecar_copy(one, tmp_path)
    mt = next(f for f in held["filesets"] if f["pgen"]["path"].endswith("mt.pgen"))
    left_out = int(uncovered()[1])
    assert left_out not in mt["subset"]
    _read_for(held, "mt", sorted([*mt["subset"][1:], left_out]))
    root.attrs["genotype_store"] = held
    findings = opengwasdb.ld.validate(copy)["genotypes.masks"]
    assert any("no chrM call" in f.message for f in findings), findings


def test_an_axis_permuted_by_the_fileset_that_sets_it_fails_validation(
    one: Path, tmp_path: Path
) -> None:
    """The main fileset, which sets the axis, reads two samples swapped (both outside Y's and MT's
    masks, so neither mask moves and every digest, a set's, agrees). Checked against itself the
    axis passed; validation holds it to the psam's own order (ADR 0113, decision 1)."""
    copy, root, held = private_sidecar_copy(one, tmp_path)
    main = held["filesets"][0]
    assert held["sample_masks"][main["mask"]]["n"] == held["panel"]["n"] and main["order"] is None
    masked = {i for m in held["sample_masks"] if m["n"] < held["panel"]["n"] for i in m["samples"]}
    a, b = [i for i in range(held["panel"]["n"]) if i not in masked][:2]
    order = list(range(held["panel"]["n"]))
    order[a], order[b] = b, a
    main["order"] = order
    root.attrs["genotype_store"] = held
    findings = opengwasdb.ld.validate(copy)["genotypes.masks"]
    assert any("psam's own order" in f.message for f in findings), findings


@pytest.mark.parametrize("chrom", ["Y", "MT"])
def test_an_effective_keep_holding_a_sample_outside_its_chromosome_is_refused_at_build(
    made: dict[str, Path], tmp_path: Path, chrom: str
) -> None:
    """Y's Effective Keep given a female in place of a male, or MT's a sample with no chrM call
    in place of one with calls, its conversion record rehashed to match: the build refuses it.
    Y is judged by the psams' SEX before a call is decoded, naming the keep; MT by its calls,
    since a sample with no chrM call has none (build-inputs §7)."""
    stem = chrom.lower()
    iids = psam_iids(testdata.panel().psam, fx.PANEL_ID)
    kept = read_keep(made["root"] / f"{stem}.keep", fx.PANEL_ID)
    if chrom == "Y":
        sexes = _psam_sexes(made["y"])
        outside = next(iid for iid, sex in zip(iids, sexes, strict=True) if sex == "2")
        refusal = r"males only, and y\.pgen's Effective Keep, y\.keep, holds 1 female"
    else:
        outside = iids[int(uncovered()[1])]
        refusal = r"missing genotype"
    assert outside not in kept
    pgen = tmp_path / f"{stem}.pgen"
    for ext in ("pgen", "pvar", "psam"):
        shutil.copyfile(made[stem].with_suffix(f".{ext}"), pgen.with_suffix(f".{ext}"))
    swapped = [outside, *kept[1:]]
    _write_keep(tmp_path / f"{stem}.keep", swapped)
    ploidy.converted(pgen, Samples(tuple(swapped)).sha256(), chrom)
    with pytest.raises(opengwasdb.ld.InputError, match=refusal):
        build_genotypes(
            fx.inputs(testdata.panel().pgen, pgen=(testdata.panel().pgen, pgen)),
            tmp_path / "store",
        )


def test_a_full_axis_y_fileset_beside_females_is_refused_before_a_call_is_decoded(
    made: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Y fileset converted for the panel's whole keep, males and females, is read for the
    whole sample axis, no mask: the build judges its sexes by the psams' SEX before decoding,
    as it does a masked one's, never first in the variant pass (#538, review 538b)."""
    pgen = tmp_path / "y.pgen"
    for ext in ("pgen", "pvar", "psam"):
        shutil.copyfile(made["y"].with_suffix(f".{ext}"), pgen.with_suffix(f".{ext}"))
    kept = read_keep(testdata.panel().keep, fx.PANEL_ID)
    ploidy.converted(pgen, Samples(tuple(kept)).sha256(), "Y")
    assert "2" in {_psam_sexes(pgen)[i] for i in range(len(kept))}, "the keep holds females"

    def decoded(*_: object, **__: object) -> None:
        raise AssertionError("a call was decoded before Y's sexes were judged")

    build_module = importlib.import_module("opengwasdb.ld.build")
    monkeypatch.setattr(build_module, "masked_variant_set", decoded)
    with pytest.raises(opengwasdb.ld.InputError, match=r"Y is built from males only.*female"):
        build_genotypes(
            fx.inputs(testdata.panel().pgen, pgen=(testdata.panel().pgen, pgen)),
            tmp_path / "store",
        )


def _mt_fileset(held: dict[str, Any]) -> dict[str, Any]:
    return next(f for f in held["filesets"] if f["pgen"]["path"].endswith("mt.pgen"))


@pytest.mark.parametrize("tampered", ["fileset", "fileset and chromosome", "chromosome n"])
def test_a_mask_reference_or_count_that_is_not_a_whole_number_in_range_fails_validation(
    one: Path, tmp_path: Path, tampered: str
) -> None:
    """MT's mask is the last, so a reference of −1, read by Python indexing, is MT's own and
    agrees with everything; Y's n of 386.5, read by `int()`, is its mask's 386. Each is a
    finding, by ogquery's one check of a mask index and a count (`mask_index`, `whole_number`)."""
    copy, root, held = private_sidecar_copy(one, tmp_path)
    assert _mt_fileset(held)["mask"] == len(held["sample_masks"]) - 1, "MT's mask is the last"
    if tampered == "chromosome n":
        held["chromosomes"]["Y"]["n"] += 0.5
    else:
        _mt_fileset(held)["mask"] = -1
        if tampered != "fileset":
            held["chromosomes"]["MT"]["mask"] = -1
    root.attrs["genotype_store"] = held
    findings = opengwasdb.ld.validate(copy)["genotypes.masks"]
    assert any("not a whole number" in f.message for f in findings), findings


def test_a_mask_that_is_not_its_recorded_conversion_s_effective_keep_fails_validation(
    one: Path, tmp_path: Path
) -> None:
    """ADR 0113, decision 2: a Y or MT mask is its conversion's Effective Keep. The Store records
    each conversion (`variant_filters.ploidy.conversions`); one whose samples are not the mask's
    is a mask read for samples its conversion's rule was not counted over, and a finding."""
    copy, root, held = private_sidecar_copy(one, tmp_path)
    mask = held["sample_masks"][_mt_fileset(held)["mask"]]
    recorded = held["variant_filters"]["ploidy"]["conversions"]["mt.pgen"]
    assert recorded["samples_sha256"] == mask["samples_sha256"], "they agree as built"
    recorded["samples_sha256"] = "0" * 64
    root.attrs["genotype_store"] = held
    findings = opengwasdb.ld.validate(copy)["genotypes.masks"]
    assert any("Effective Keep" in f.message and "mt.pgen" in f.message for f in findings), (
        findings
    )


def _constant_on_males(tmp_path: Path, column: int) -> Path:
    """The Test Panel's PC File with PC `column` set to 0.5 for every male: constant on Y's mask,
    varying over the whole axis through the females."""
    males = {iid for iid, m in zip(psam_iids(testdata.panel().psam, fx.PANEL_ID), ploidy.MALES,
                                   strict=True) if m}
    lines = testdata.panel().pcs.read_text().splitlines()
    out = [lines[0]]
    for line in lines[1:]:
        cells = line.split("\t")
        if cells[0] in males:
            cells[column] = "0.5"
        out.append("\t".join(cells))
    written = tmp_path / "pcs.eigenvec"
    written.write_text("\n".join(out) + "\n")
    return written


def test_a_pc_constant_on_y_s_males_refuses_the_build_naming_the_mask_and_the_pc(
    made: dict[str, Path], genome: Path, tmp_path: Path
) -> None:
    """ADR 0113, decision 4: the PCs the PC Check chose are regressed out of every chromosome,
    over its mask. PC1 constant on Y's males leaves Y's basis short of full rank, so the build is
    refused, naming y.pgen, its Effective Keep and PC1, never built with PC1 dropped from Y or
    given a direction set by rounding."""
    pcs = _constant_on_males(tmp_path, 1)
    pgens = (testdata.panel().pgen, made["y"], made["mt"])
    with pytest.raises(InputError) as refused:
        build_genotypes(
            fx.inputs(testdata.panel().pgen, K, pgen=pgens, pcs=pcs, byte_genome=genome),
            tmp_path / "store",
        )
    message = str(refused.value)
    assert "y.pgen" in message and "y.keep" in message, message
    assert "not of full rank" in message and "PC1 add" in message, message


# ── seam 3: each chromosome's n and t_far, recorded and validated ──────────────────────────────


def test_each_chromosome_records_its_n_and_t_far(one: Path) -> None:
    """Hand-worked: t_far = max(0.001, 20.84 / (n − k − 1)) at k = 10 (ld-store §3), so
    20.84 / 760 for the 771 samples of 21 and 22, 20.84 / 375 for Y's 386 males and
    20.84 / 605 for MT's 616 samples."""
    held = record(one)
    assert held["format_version"] == "0.3.0"
    found = {name: (c["n"], c["t_far"]) for name, c in held["chromosomes"].items()}
    assert found == {
        "21": (771, 20.84 / 760),
        "22": (771, 20.84 / 760),
        "Y": (386, 20.84 / 375),
        "MT": (616, 20.84 / 605),
    }
    assert held["t_far"] == 20.84 / 760 and held["panel"]["n"] == 771
    assert not any(opengwasdb.ld.validate(one).values())


@pytest.mark.parametrize("field", ["n", "t_far"])
def test_a_tampered_chromosome_n_or_t_far_fails_validation(
    one: Path, tmp_path: Path, field: str
) -> None:
    copy, root, held = private_sidecar_copy(one, tmp_path)
    held["chromosomes"]["Y"][field] += 1 if field == "n" else 0.01
    root.attrs["genotype_store"] = held
    findings = opengwasdb.ld.validate(copy)
    assert findings["genotypes.masks"], f"a Y {field} its mask does not give is refused"


@pytest.mark.parametrize(
    ("field", "value"),
    [("males", 385.5), ("females", False), ("far_code_floor", 0.5)],
)
def test_a_chromosome_s_sexes_and_floor_are_whole_numbers_at_validation(
    one: Path, tmp_path: Path, field: str, value: Any
) -> None:
    """Y's 386 males as 385.5, its 0 females as false, its far floor 0.5 above its own: read by
    `int()` or passed through, each agreed with the record (review 538b round 2). Each is a
    finding, by ogquery's `whole_number`."""
    copy, root, held = private_sidecar_copy(one, tmp_path)
    y = held["chromosomes"]["Y"]
    assert (y["males"], y["females"]) == (int(ploidy.MALES.sum()), 0)
    y[field] = y[field] + value if field == "far_code_floor" else value
    root.attrs["genotype_store"] = held
    findings = opengwasdb.ld.validate(copy)["genotypes.masks"]
    assert any("not a whole number" in f.message and field in f.message for f in findings), (
        findings
    )


@pytest.mark.parametrize("chrom", ["Y", "MT"])
def test_a_standalone_y_or_mt_store_without_its_recorded_conversion_fails_validation(
    tmp_path: Path, chrom: str, request: pytest.FixtureRequest
) -> None:
    """ADR 0113, decision 2: every Y and MT fileset's samples are its conversion's Effective
    Keep, so every one needs its recorded conversion, a Store of Y or MT alone (one mask, the
    whole axis) too (review 538b round 2)."""
    store: Path = request.getfixturevalue(f"{chrom.lower()}_store")
    copy, root, held = private_sidecar_copy(store, tmp_path)
    assert len(held["sample_masks"]) == 1, "the standalone Store's one mask is its whole axis"
    conversions = held["variant_filters"]["ploidy"]["conversions"]
    pgen = f"{chrom.lower()}.pgen"
    assert pgen in conversions
    del conversions[pgen]
    root.attrs["genotype_store"] = held
    findings = opengwasdb.ld.validate(copy)["genotypes.masks"]
    assert any(pgen in f.message and "conversion" in f.message for f in findings), findings


@pytest.fixture(scope="module")
def xy_store(made: dict[str, Path]) -> Path:
    """The Test Panel, an X fileset with its drop record (one site dropped) and the Y fileset, as
    one Store."""
    x = ploidy.write(made["root"] / "x", "X", ploidy.x_calls())
    axis = Samples(tuple(read_keep(testdata.panel().keep, fx.PANEL_ID))).sha256()
    ploidy.x_converted(x, axis, [("X:3000000:A:G", ["M1"])])
    out = made["root"] / "xy_store"
    pgens = (testdata.panel().pgen, x, made["y"])
    build_genotypes(fx.inputs(testdata.panel().pgen, K, pgen=pgens), out)
    return out


def test_a_one_store_build_records_x_s_drops_and_y_s_conversion_each_over_its_own_samples(
    xy_store: Path,
) -> None:
    """#548's X drop record and this ticket's masks in one build: X is read from the whole axis,
    so its drop record is counted over the keep; Y from its males, so its conversion is counted
    over its Effective Keep. Each is held to its own fileset's samples, and both reach
    `ploidy.conversions`; the Store validates."""
    axis = Samples(tuple(read_keep(testdata.panel().keep, fx.PANEL_ID))).sha256()
    out = xy_store
    held = record(out)
    conversions = held["variant_filters"]["ploidy"]["conversions"]
    assert set(conversions) == {"x.pgen", "y.pgen"}, conversions
    assert conversions["x.pgen"]["chromosome"] == "X" and conversions["x.pgen"]["dropped"] == 1
    assert conversions["x.pgen"]["samples_sha256"] == axis
    y_mask = held["sample_masks"][held["chromosomes"]["Y"]["mask"]]
    assert conversions["y.pgen"]["samples_sha256"] == y_mask["samples_sha256"] != axis
    assert held["chromosomes"]["X"]["n"] == 771 and held["chromosomes"]["Y"]["n"] == 386
    assert not any(opengwasdb.ld.validate(out).values())


@pytest.mark.parametrize("pgen", ["x.pgen", "y.pgen"])
def test_a_conversion_record_cut_to_its_chromosome_and_digest_fails_validation(
    xy_store: Path, tmp_path: Path, pgen: str
) -> None:
    """A conversion record is validated whole (review 538c round 2): X's or Y's cut to its
    chromosome and samples digest, its counts (and X's drop count and sites digest) gone, is not a
    record of how the fileset was converted (`ld.format.conversion_typed`)."""
    copy, root, held = private_sidecar_copy(xy_store, tmp_path)
    conversions = held["variant_filters"]["ploidy"]["conversions"]
    whole = conversions[pgen]
    assert len(whole) > 2, whole
    conversions[pgen] = {key: whole[key] for key in ("chromosome", "samples_sha256")}
    root.attrs["genotype_store"] = held
    findings = opengwasdb.ld.validate(copy)["genotypes.masks"]
    assert any(pgen in f.message and "record" in f.message for f in findings), findings


def _emptied_mt(tmp_path: Path) -> Path:
    """An MT fileset read for every kept sample, converted for the panel's keep, whose every
    variant is monomorphic and so falls below the haploid MAC floor."""
    calls = np.zeros((len(ploidy.chr22()), ploidy.N), dtype=np.int8)
    mt = ploidy.write(tmp_path / "mt", "MT", calls, positions=ploidy.mt_positions())
    ploidy.converted(mt, Samples(tuple(read_keep(testdata.panel().keep, fx.PANEL_ID))).sha256())
    return mt


def test_a_full_axis_mt_fileset_whose_variants_all_filtered_out_still_needs_its_conversion(
    made: dict[str, Path], genome: Path, tmp_path: Path
) -> None:
    """A fileset's conversion is required for what its pvar holds, not for the rows that survived
    the filters (review 538c): beside Y, an MT fileset read for every kept sample whose every
    variant is filtered out keeps no row, and deleting its conversion must still fail."""
    mt = _emptied_mt(tmp_path)
    out = tmp_path / "built"
    pgens = (testdata.panel().pgen, made["y"], mt)
    build_genotypes(fx.inputs(testdata.panel().pgen, 0, pgen=pgens, byte_genome=genome), out)
    built = record(out)
    assert "Y" in built["chromosomes"] and "MT" not in built["chromosomes"], built["chromosomes"]
    assert "mt.pgen" in built["variant_filters"]["ploidy"]["conversions"]
    assert opengwasdb.ld.validate(out)["genotypes.masks"] == []
    copy, root, held = private_sidecar_copy(out, tmp_path)
    del held["variant_filters"]["ploidy"]["conversions"]["mt.pgen"]
    root.attrs["genotype_store"] = held
    findings = opengwasdb.ld.validate(copy)["genotypes.masks"]
    assert any("mt.pgen" in f.message and "conversion" in f.message for f in findings), findings


def test_a_converted_fileset_with_no_x_y_or_mt_left_is_refused(tmp_path: Path) -> None:
    """With no X, Y or MT left, a Store records no ploidy (ld-store §7), so an emptied MT
    fileset's conversion would reach no record while the Store pinned the fileset: refused."""
    mt = _emptied_mt(tmp_path)
    inputs = fx.inputs(testdata.panel().pgen, 0, pgen=(testdata.panel().pgen, mt))
    with pytest.raises(InputError, match=r"mt\.pgen holds MT.*no variant"):
        build_genotypes(inputs, tmp_path / "built")


@pytest.mark.parametrize(
    ("field", "value"),
    [("subset", -771), ("subset", 771), ("subset", 0.0), ("order", [1, 0, 0]), ("order", [-1])],
)
def test_a_fileset_s_subset_or_order_index_outside_its_range_fails_validation_and_open(
    one: Path, tmp_path: Path, field: str, value: Any
) -> None:
    """A fileset's subset and order are whole numbers within its psam's samples and its subset's
    positions, judged before any is used (review 538c round 2): −771 read Python's last-but-771
    IID in validation, and the reader's uint32 cast raised OverflowError. Validation and the
    reader's open both refuse it, naming the fileset."""
    copy, root, held = private_sidecar_copy(one, tmp_path)
    y = next(f for f in held["filesets"] if f["pgen"]["path"].endswith("y.pgen"))
    assert y["subset"][0] == 0 and y["samples"] == 771
    if field == "subset":
        y["subset"][0] = value
    else:
        y["order"] = [*value, *range(len(value), len(y["subset"]))]
    root.attrs["genotype_store"] = held
    findings = opengwasdb.ld.validate(copy)["genotypes.masks"]
    assert any("y.pgen" in f.message and field in f.message for f in findings), findings
    with pytest.raises(InputError, match=rf"y\.pgen.*{field}"):
        with open_ld_store(copy):
            pass


@pytest.mark.parametrize("label", ["22", "X"])
def test_a_restricted_fileset_holding_an_autosome_or_x_fails_validation(
    one: Path, tmp_path: Path, label: str
) -> None:
    """A fileset read for fewer samples than the axis holds Y or MT alone, by every label its
    pvar names, filtered out or not (ADR 0113 decision 3; review 538c round 2): Y's 386-sample
    fileset with one record relabelled 22, or X, is refused by name. Its pvar is pinned, so the
    edit also fails `genotypes.inputs`; this is `genotypes.masks`' own finding."""
    copy, root, held = private_sidecar_copy(one, tmp_path)
    y = next(f for f in held["filesets"] if f["pgen"]["path"].endswith("y.pgen"))
    assert held["sample_masks"][y["mask"]]["n"] == 386 < held["panel"]["n"]
    pvar = (copy / y["pvar"]["path"]).resolve()
    lines = pvar.read_text().splitlines()
    assert lines[1].startswith("Y\t")
    lines[1] = label + lines[1][1:]
    edited = tmp_path / "y.pvar"
    edited.write_text("\n".join(lines) + "\n")
    y["pvar"]["path"] = os.path.relpath(edited, copy)
    root.attrs["genotype_store"] = held
    findings = opengwasdb.ld.validate(copy)["genotypes.masks"]
    assert any("y.pgen" in f.message and label in f.message for f in findings), findings


@pytest.mark.parametrize("swap", ["relabelled MT", "an X drop record"])
def test_a_y_conversion_for_another_chromosome_fails_validation(
    one: Path, tmp_path: Path, swap: str
) -> None:
    """A Y fileset's conversion must be Y's: relabelled as MT's, or swapped for an X drop
    record bearing the same digest, it is another chromosome's record (review 538c)."""
    copy, root, held = private_sidecar_copy(one, tmp_path)
    conversions = held["variant_filters"]["ploidy"]["conversions"]
    made = conversions["y.pgen"]
    assert made["chromosome"] == "Y"
    if swap == "relabelled MT":
        made["chromosome"] = "MT"
    else:
        conversions["y.pgen"] = {"chromosome": "X", "rule": "x", "dropped": 0,
                                 "sites_sha256": "0" * 64,
                                 "samples_sha256": made["samples_sha256"]}
    root.attrs["genotype_store"] = held
    findings = opengwasdb.ld.validate(copy)["genotypes.masks"]
    assert any("y.pgen" in f.message and "chromosome" in f.message for f in findings), findings


@pytest.mark.parametrize(
    ("chrom", "field", "value"),
    [("Y", "males", None), ("Y", "males", 1), ("MT", "females", None), ("MT", "males", 303)],
)
def test_a_mask_s_sex_counts_are_its_samples_by_the_psams(
    one: Path, tmp_path: Path, chrom: str, field: str, value: Any
) -> None:
    """A chromosome's males and females are its mask's, by the psams' SEX (review 538c): Y's
    386 known males recorded as null or 1, or MT's 302 males and 314 females as 303 or null,
    fail; null is only for a mask holding a sample of unknown sex."""
    copy, root, held = private_sidecar_copy(one, tmp_path)
    counts = {c: (v["males"], v["females"]) for c, v in held["chromosomes"].items()}
    assert counts["Y"] == (int(ploidy.MALES.sum()), 0)
    assert counts["MT"] == (302, 314), "MT's mask: the samples with a chrM call, sexes known"
    held["chromosomes"][chrom][field] = value
    root.attrs["genotype_store"] = held
    findings = opengwasdb.ld.validate(copy)["genotypes.masks"]
    assert any("males" in f.message and f"chromosome {chrom}" in f.message
               for f in findings), findings
