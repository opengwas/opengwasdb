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

LD on Y and MT read from the one Store must equal LD read from the separate Stores, code for code
and NaN for NaN. The separate Stores are the independent source: their path (a fileset built
alone, with its own keep) is today's.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import build_fixtures as fx
import numpy as np
import panel_genome
import pytest
import test_build_ploidy as ploidy
import testdata
from ogquery.ld.query.kind import open_kind
from ogquery.ld.query.ldstore import open as open_ld_store
from store_copies import private_sidecar_copy

import opengwasdb.ld
from opengwasdb.ld.build import build_genotypes
from opengwasdb.ld.build.inputs import Samples, read_keep

#: The module builds five Stores once, two with a k = 10 PC Check: about 3.5 s alone, inside its
#: first test, and past ogld's 5 s under a loaded node.
pytestmark = pytest.mark.timeout(30)

K = 10
NEAR_BP = 3_000_000


def _write_keep(path: Path, iids: list[str]) -> Path:
    path.write_text("#IID\n" + "".join(f"{iid}\n" for iid in iids))
    return path


def mt_covered() -> list[str]:
    """MT's effective keep: the panel's keep less every fifth sample."""
    kept = read_keep(testdata.panel().keep, fx.PANEL_ID)
    return [iid for i, iid in enumerate(kept) if i % 5]


def filesets(root: Path) -> dict[str, Path]:
    """The Y and MT filesets of the module docstring, each with its effective keep beside it."""
    calls = ploidy.hemizygous(fx.hard_calls()[ploidy.chr22()], np.ones(ploidy.N, dtype=np.bool_))
    y = ploidy.write(root / "y", "Y", calls)
    shutil.copyfile(ploidy.males_keep(root), root / "y.keep")
    mt = ploidy.write(root / "mt", "MT", calls, positions=ploidy.mt_positions())
    covered = mt_covered()
    _write_keep(root / "mt.keep", covered)
    ploidy.converted(mt, Samples(tuple(covered)).sha256())
    return {"y": y, "mt": mt}


@pytest.fixture(scope="module")
def stores(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    root = tmp_path_factory.mktemp("one-store")
    made = filesets(root)
    pgens = (testdata.panel().pgen, made["y"], made["mt"])
    # One Byte Genome for every build, as the real ones share GRCh38's: a Store Release joins
    # every store it is clumped against on one sequence digest.
    genome = panel_genome.genome_for(pgens)
    main = root / "main"
    build_genotypes(fx.inputs(testdata.panel().pgen, K, byte_genome=genome), main)
    for name in ("y", "mt"):
        build_genotypes(
            fx.inputs(made[name], K, keep=root / f"{name}.keep", pc_check_from=main,
                      byte_genome=genome),
            root / f"{name}_store",
        )
    build_genotypes(fx.inputs(testdata.panel().pgen, K, pgen=pgens, byte_genome=genome),
                    root / "one")
    return {"main": main, "y": root / "y_store", "mt": root / "mt_store", "one": root / "one"}


def record(store: Path) -> dict[str, Any]:
    found = open_kind(store).record()
    assert isinstance(found, dict)
    return found


def keys(store: Path, chrom: str) -> list[str]:
    """The CPRAs `store` holds on `chrom`, in its order."""
    with open_ld_store(store) as ld:
        found: list[str] = ld.variants_in(chrom, 0, 1 << 40).keys.tolist()
    return found


def matrix(store: Path, alids: list[str]) -> np.ndarray[Any, Any]:
    with open_ld_store(store) as ld:
        found: np.ndarray[Any, Any] = ld.matrix(alids).r
    return found


def test_the_fixture_s_masks_are_not_the_whole_axis(stores: dict[str, Path]) -> None:
    """Y and MT each hold fewer samples than the main Store, so their n, basis and t_far differ
    from the axis's, and Y holds pairs beyond near_bp, where only t_far keeps a pair."""
    n = {name: record(stores[name])["panel"]["n"] for name in ("main", "y", "mt")}
    assert n == {"main": 771, "y": int(ploidy.MALES.sum()), "mt": len(mt_covered())}
    assert len({record(stores[name])["t_far"] for name in ("main", "y", "mt")}) == 3
    positions = [int(k.split(":")[1]) for k in keys(stores["y"], "Y")]
    assert max(positions) - min(positions) > NEAR_BP


@pytest.mark.parametrize("chrom", ["Y", "MT"])
def test_ld_on_y_and_mt_from_the_one_store_equals_the_separate_store_s(
    stores: dict[str, Path], chrom: str
) -> None:
    separate = stores[chrom.lower()]
    alids = keys(separate, chrom)
    assert len(alids) > 100
    assert keys(stores["one"], chrom) == alids, "the one Store keeps the same variants"
    expected = matrix(separate, alids)
    assert (np.abs(expected[~np.isnan(expected)]) < 1).any(), "r is not all ±1"
    if chrom == "Y":  # MT spans 6 kb; Y's chr22 positions span 34 Mb, past near_bp
        assert np.isnan(expected).any(), "some far pairs on Y are below Y's t_far"
    np.testing.assert_array_equal(matrix(stores["one"], alids), expected)


def test_the_autosomes_of_the_one_store_equal_the_main_store_s(stores: dict[str, Path]) -> None:
    """The autosomes keep every sample, so adding Y and MT changes none of their r."""
    alids = keys(stores["main"], "22")[:300]
    np.testing.assert_array_equal(matrix(stores["one"], alids), matrix(stores["main"], alids))


# ── seam 2: a sample outside a chromosome's mask is never read as a genotype ────────────────


def _psam_sexes(pgen: Path) -> list[str]:
    return [line.split()[1] for line in pgen.with_suffix(".psam").read_text().splitlines()[1:]]


def test_the_y_fileset_holds_females_with_y_calls(stores: dict[str, Path]) -> None:
    """The planted rows: the Y pgen's psam lists the 385 females, and their Y calls are not all
    REF, so a female read as a genotype would move r (and a build would refuse her on Y)."""
    pgen = stores["one"].parent / "y.pgen"
    females = np.flatnonzero(np.array(_psam_sexes(pgen)) == "2")
    assert len(females) == 385
    calls = ploidy.hemizygous(fx.hard_calls()[ploidy.chr22()], np.ones(ploidy.N, dtype=np.bool_))
    assert (calls[:, females] != 0).any()


def test_y_is_read_for_its_males_alone(stores: dict[str, Path]) -> None:
    """The one Store's Y fileset selects the 386 males of its psam, no female, and its mask is
    the males on the axis (seam 2)."""
    held = record(stores["one"])
    y = next(f for f in held["filesets"] if f["pgen"]["path"].endswith("y.pgen"))
    sexes = _psam_sexes(stores["one"].parent / "y.pgen")
    assert len(y["subset"]) == 386
    assert {sexes[i] for i in y["subset"]} == {"1"}, "no female is selected on Y"
    mask = held["sample_masks"][y["mask"]]
    assert mask["n"] == 386 and held["chromosomes"]["Y"]["females"] == 0


@pytest.mark.parametrize("reader", ["validate", "open"])
def test_a_y_selection_holding_a_female_is_refused(
    stores: dict[str, Path], tmp_path: Path, reader: str
) -> None:
    """The Y fileset's selection edited to read a female in place of a male, the count kept:
    validation names the fileset's mask, and ogquery refuses the Store at open (seam 2)."""
    copy, root, held = private_sidecar_copy(stores["one"], tmp_path)
    y = next(f for f in held["filesets"] if f["pgen"]["path"].endswith("y.pgen"))
    sexes = _psam_sexes(stores["one"].parent / "y.pgen")
    female = next(i for i, sex in enumerate(sexes) if sex == "2")
    y["subset"] = sorted([*y["subset"][1:], female])
    root.attrs["genotype_store"] = held
    if reader == "validate":
        findings = opengwasdb.ld.validate(copy)
        assert any("never read as a genotype" in f.message for f in findings["genotypes.masks"])
    else:
        with pytest.raises(opengwasdb.ld.InputError, match="y.psam.*mask"):
            open_ld_store(copy)


# ── seam 3: each chromosome's n and t_far, recorded and validated ──────────────────────────────


def test_each_chromosome_records_its_n_and_t_far(stores: dict[str, Path]) -> None:
    """Hand-worked: t_far = max(0.001, 20.84 / (n − k − 1)) at k = 10 (ld-store §3), so
    20.84 / 760 for the 771 samples of 21 and 22, 20.84 / 375 for Y's 386 males and
    20.84 / 605 for MT's 616 samples."""
    held = record(stores["one"])
    assert held["format_version"] == "0.3.0"
    found = {name: (c["n"], c["t_far"]) for name, c in held["chromosomes"].items()}
    assert found == {
        "21": (771, 20.84 / 760),
        "22": (771, 20.84 / 760),
        "Y": (386, 20.84 / 375),
        "MT": (616, 20.84 / 605),
    }
    assert held["t_far"] == 20.84 / 760 and held["panel"]["n"] == 771
    assert not any(opengwasdb.ld.validate(stores["one"]).values())


@pytest.mark.parametrize("field", ["n", "t_far"])
def test_a_tampered_chromosome_n_or_t_far_fails_validation(
    stores: dict[str, Path], tmp_path: Path, field: str
) -> None:
    copy, root, held = private_sidecar_copy(stores["one"], tmp_path)
    held["chromosomes"]["Y"][field] += 1 if field == "n" else 0.01
    root.attrs["genotype_store"] = held
    findings = opengwasdb.ld.validate(copy)
    assert findings["genotypes.masks"], f"a Y {field} its mask does not give is refused"
