"""#519 / ADR 0109: an LD Store build of X (non-PAR and PARs), Y and MT, with their ploidy.

The genotypes are the Test Panel's chr22 calls, relabelled and edited per chromosome kind; each
test's expected allele counts are worked by hand from the genotypes it writes, not computed the
way the builder computes them. Sex is the psam's SEX column (1 male, 2 female): the even psam
indexes are male, so 386 of the 771 samples are male and 385 female.

Male non-PAR X genotypes are coded 0/2 (owner ruling D1): a male carrying ALT reads dosage 2 and
counts one ALT allele; Y and MT are haploid in everyone who has them.
"""

from __future__ import annotations

import importlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import build_fixtures as fx
import numpy as np
import numpy.typing as npt
import pytest
import testdata
from ogquery.ld.store import CpraVariants, StoreReader, VariantRows

import opengwasdb.ld
from opengwasdb.ld.build import alleles
from opengwasdb.ld.build.inputs import Samples, read_keep
from opengwasdb.variants.ploidy import Zone

variant_set = importlib.import_module("opengwasdb.ld.build.variant_set")

N = 771
MALES = np.arange(N) % 2 == 0
#: Positions inside GRCh38's PAR1 on X (10,001-2,781,479), and in MT (1-16,569).
PAR1_FROM = 100_000
MT_FROM = 100


def chr22() -> npt.NDArray[np.int64]:
    return np.flatnonzero(testdata.variants().chrom == "22").astype(np.int64)


def hemizygous(calls: npt.NDArray[np.int8], who: npt.NDArray[np.bool_]) -> npt.NDArray[np.int8]:
    """`calls` with the samples `who` made hemizygous: any ALT reads 2 (one allele, coded 0/2)."""
    out = calls.copy()
    out[:, who] = np.where(calls[:, who] > 0, 2, 0)
    return out


def write(
    prefix: Path,
    chrom: str,
    calls: npt.NDArray[np.int8],
    *,
    positions: npt.NDArray[np.int64] | None = None,
    sex: list[str] | None = None,
) -> Path:
    """A fileset of the chr22 records relabelled `chrom` (at `positions` when given), with
    genotypes `calls` and the psam's SEX column `sex` (default: even indexes male)."""
    rows = chr22()
    text = fx.pvar_lines()
    lines = [text[0]]
    for i, row in enumerate(rows):
        fields = text[1 + int(row)].split("\t")
        pos = fields[1] if positions is None else str(int(positions[i]))
        lines.append("\t".join([chrom, pos, f"{chrom}:{pos}:{fields[3]}:{fields[4]}", *fields[3:]]))
    pgen = fx.write_fileset(prefix, rows, genotypes=calls, lines=lines)
    psam = testdata.panel().psam.read_text().splitlines()
    codes = sex or ["1" if male else "2" for male in MALES]
    out = [psam[0]] + [f"{line.split()[0]}\t{codes[i]}" for i, line in enumerate(psam[1:])]
    prefix.with_name(prefix.name + ".psam").write_text("\n".join(out) + "\n")
    if chrom in ("Y", "MT"):
        converted(pgen, default_samples(chrom), chrom)
    return pgen


def default_samples(chrom: str) -> str:
    """The `samples_sha256` of the keep a Y (the males, `males_keep`) or MT (the panel's keep)
    fileset is built with in these tests, which its conversion record names."""
    if chrom == "Y":
        iids = [line.split()[0] for line in testdata.panel().psam.read_text().splitlines()[1:]]
        return Samples(tuple(i for i, m in zip(iids, MALES, strict=True) if m)).sha256()
    return Samples(tuple(read_keep(testdata.panel().keep, fx.PANEL_ID))).sha256()


def x_calls() -> npt.NDArray[np.int8]:
    """chr22's calls with every male hemizygous, and record 0 the worked example: 10 males
    carry ALT (dosage 2), 20 females are heterozygous, everyone else REF."""
    calls = hemizygous(fx.hard_calls()[chr22()], MALES)
    calls[0] = 0
    calls[0, np.flatnonzero(MALES)[:10]] = 2
    calls[0, np.flatnonzero(~MALES)[:20]] = 1
    return calls


def alt_frequency(store: Path, prefix: str) -> float:
    """The ALT frequency the store records for the one variant whose CPRA starts so: a build
    keys by CPRA and records ALT's frequency (LD Store 0.3.0; #462)."""
    v = table(store)
    assert isinstance(v, CpraVariants)
    at = [i for i, key in enumerate(v.cpra.tolist()) if key.startswith(prefix)]
    assert len(at) == 1, f"one variant at {prefix}, found {len(at)}"
    return float(v.alt_frequency[at[0]])


def table(store: Path) -> VariantRows:
    """The store's whole variant table, through the store layer's reader."""
    reader = StoreReader.open(store)
    return reader.variants(np.arange(reader.provenance["n_variants"], dtype=np.int64))


# ------------------------------------------------------------------------------ X outside the PARs


def test_a_male_heterozygous_call_outside_the_pars_is_refused(tmp_path: Path) -> None:
    calls = x_calls()
    male = int(np.flatnonzero(MALES)[3])
    calls[5, male] = 1
    pgen = write(tmp_path / "x", "X", calls)
    iid = testdata.panel().psam.read_text().splitlines()[1 + male].split()[0]
    with pytest.raises(opengwasdb.ld.InputError, match="hemizygous") as refused:
        opengwasdb.ld.build(fx.inputs(pgen), tmp_path / "store")
    assert iid in str(refused.value)


@pytest.mark.parametrize("unknown", ["0"])
def test_x_without_every_sample_s_sex_is_refused(tmp_path: Path, unknown: str) -> None:
    sex = ["1" if male else "2" for male in MALES]
    sex[7] = unknown
    pgen = write(tmp_path / "x", "X", x_calls(), sex=sex)
    with pytest.raises(opengwasdb.ld.InputError, match="sex"):
        opengwasdb.ld.build(fx.inputs(pgen), tmp_path / "store")


# ------------------------------------------------------------------------------ the PARs


@pytest.mark.parametrize("label", ["25"])
def test_a_par_or_plink_xy_label_is_refused_because_par_is_kept_on_x(
    tmp_path: Path, label: str
) -> None:
    pgen = write(tmp_path / "xy", label, fx.hard_calls()[chr22()])
    with pytest.raises(opengwasdb.ld.InputError, match="kept on X"):
        opengwasdb.ld.build(fx.inputs(pgen), tmp_path / "store")


# ------------------------------------------------------------------------------ MT and Y


def mt_positions() -> npt.NDArray[np.int64]:
    return MT_FROM + np.arange(len(chr22())) * 10


def mt_fileset(tmp_path: Path, sex: list[str] | None = None) -> Path:
    calls = hemizygous(fx.hard_calls()[chr22()], np.ones(N, dtype=np.bool_))
    return write(tmp_path / "mt", "MT", calls, positions=mt_positions(), sex=sex)


#: A conversion record as `haploid.convert` writes it, its counts literals (EUR MT's, #519).
CONVERSION: dict[str, Any] = {
    "chromosome": "MT",
    "rule": "owner rulings on #519",
    "mac_min": 10,
    "site_missing_max": None,
    "male_missing_max": None,
    "records": 5746,
    "not_passing": 0,
    "below_mac_across_all_samples": 0,
    "universe": 5746,
    "site_cut": 0,
    "male_cut": 0,
    "uncovered": 151,
    "incomplete": 897,
    "below_mac": 4755,
    "variants": 94,
    "samples": 771,
    "keep_sha256": "7ddb3a9dbedf5b1fec838b5a4394e17d09fce9f0d973861836d11a405b495437",
}


def converted(pgen: Path, samples_sha256: str, chromosome: str = "MT") -> dict[str, Any]:
    """`pgen`'s conversion record, as `haploid.convert` writes it beside the fileset."""
    record = {**CONVERSION, "chromosome": chromosome, "samples_sha256": samples_sha256}
    pgen.with_suffix(".conversion.json").write_text(json.dumps({"provenance": record}))
    return record


def test_a_fileset_converted_for_other_samples_than_the_build_s_is_refused(tmp_path: Path) -> None:
    pgen = mt_fileset(tmp_path)
    converted(pgen, "0" * 64)
    with pytest.raises(opengwasdb.ld.InputError, match="not the build's; build it with its"):
        opengwasdb.ld.build(fx.inputs(pgen), tmp_path / "store")


@pytest.mark.parametrize("chrom", ["MT"])
def test_a_y_or_mt_fileset_without_its_conversion_record_is_refused_naming_it(
    tmp_path: Path, chrom: str
) -> None:
    """A Y or MT fileset made any way but `opengwasdb ld convert` has no record of the owner's
    rule or its drops, so it is refused rather than built with none (#519 spec review, item 1)."""
    calls = hemizygous(fx.hard_calls()[chr22()], np.ones(N, dtype=np.bool_))
    positions = mt_positions() if chrom == "MT" else None
    pgen = write(tmp_path / "h", chrom, calls, positions=positions)
    pgen.with_suffix(".conversion.json").unlink(missing_ok=True)
    keep = males_keep(tmp_path) if chrom == "Y" else testdata.panel().keep
    with pytest.raises(opengwasdb.ld.InputError, match=r"h\.pgen holds .* no h\.conversion\.json"):
        opengwasdb.ld.build(fx.inputs(pgen, keep=keep), tmp_path / "store")


def males_keep(tmp_path: Path) -> Path:
    iids = [line.split()[0] for line in testdata.panel().psam.read_text().splitlines()[1:]]
    keep = tmp_path / "males.keep"
    keep.write_text("#IID\n" + "".join(f"{iid}\n" for iid, m in zip(iids, MALES, strict=True) if m))
    return keep


def test_y_with_a_female_kept_is_refused(tmp_path: Path) -> None:
    calls = hemizygous(fx.hard_calls()[chr22()], np.ones(N, dtype=np.bool_))
    pgen = write(tmp_path / "y", "Y", calls)
    with pytest.raises(opengwasdb.ld.InputError, match="males only"):
        opengwasdb.ld.build(fx.inputs(pgen), tmp_path / "store")


def test_a_y_record_in_a_y_par_is_refused(tmp_path: Path) -> None:
    calls = hemizygous(fx.hard_calls()[chr22()], np.ones(N, dtype=np.bool_))
    positions = PAR1_FROM + np.arange(len(chr22())) * 50
    pgen = write(tmp_path / "y", "Y", calls, positions=positions)
    with pytest.raises(opengwasdb.ld.InputError, match="kept on X"):
        opengwasdb.ld.build(fx.inputs(pgen, keep=males_keep(tmp_path)), tmp_path / "store")


def test_each_zone_s_allele_total_is_its_copies() -> None:
    """Worked by hand for 2 males and 3 females, one record per zone, the same calls in each:
    the total is 2 x 5 = 10 alleles on an autosome, 1 + 1 + 2 + 2 + 2 = 8 on non-PAR X, and 5
    copies on Y and MT (which diploid arithmetic would count as 10)."""
    male = np.array([True, True, False, False, False])
    sexes = alleles.Sexes(("m1", "m2", "f1", "f2", "f3"), male, np.ones(5, dtype=np.bool_))
    g = np.tile(np.array([2.0, 0.0, 2.0, 0.0, 0.0]), (4, 1))
    zone = np.array([Zone.DIPLOID, Zone.X_HEMIZYGOUS, Zone.Y_MALE, Zone.MT], dtype=np.int8)
    alt, total = alleles.counts(zone, g, sexes, ["a", "x", "y", "mt"], fx.PANEL_ID)
    assert total.tolist() == [10.0, 8.0, 5.0, 5.0]
    assert alt.tolist() == [4.0, 3.0, 2.0, 2.0]


def test_a_missing_dosage_is_left_out_of_the_alt_count_and_the_allele_total() -> None:
    """Worked by hand for males m1, m2 and females f1, f2 on non-PAR X (X:5,000,000 and
    X:6,000,000) and in PAR1 (X:100,000), one sample of each sex missing per record (NaN):

    - X:5 Mb: m1 2 (one ALT of one copy), m2 missing, f1 1, f2 missing: ALT 1 + 1 = 2 of
      1 + 2 = 3 copies. Counting the missing as REF would give 2 of 6.
    - X:6 Mb: m1 missing, m2 0, f1 missing, f2 2: ALT 0 + 2 = 2 of 1 + 2 = 3.
    - PAR1, diploid in everyone: m1 1, m2 missing, f1 2, f2 0: ALT 3 of 2 + 2 + 2 = 6."""
    male = np.array([True, True, False, False])
    sexes = alleles.Sexes(("m1", "m2", "f1", "f2"), male, np.ones(4, dtype=np.bool_))
    nan = np.nan
    g = np.array([[2.0, nan, 1.0, nan], [nan, 0.0, nan, 2.0], [1.0, nan, 2.0, 0.0]])
    zone = np.array([Zone.X_HEMIZYGOUS, Zone.X_HEMIZYGOUS, Zone.DIPLOID], dtype=np.int8)
    alt, total = alleles.counts(zone, g, sexes, ["x5", "x6", "par1"], fx.PANEL_ID)
    assert alt.tolist() == [2.0, 2.0, 3.0]
    assert total.tolist() == [3.0, 3.0, 6.0]


def test_two_psams_that_give_a_sample_different_sexes_are_refused(tmp_path: Path) -> None:
    """One psam says m2 is male (1), another female (2): one is wrong and a build cannot say
    which. A psam that does not know (0) disagrees with neither (review H1)."""
    one, other, blank = tmp_path / "a.psam", tmp_path / "b.psam", tmp_path / "c.psam"
    one.write_text("#IID\tSEX\nm1\t1\nm2\t1\n")
    blank.write_text("#IID\tSEX\nm1\t0\nm2\t0\n")
    other.write_text("#IID\tSEX\nm1\t1\nm2\t2\n")
    agreed = alleles.sexes([one, blank], ("m1", "m2"), fx.PANEL_ID)
    assert agreed.male.tolist() == [True, True] and agreed.known.all()
    with pytest.raises(opengwasdb.ld.InputError, match="sample m2 is SEX 1 in one psam and 2"):
        alleles.sexes([one, other], ("m1", "m2"), fx.PANEL_ID)


# ------------------------------------------------------------------------------ the PC Check


Edit = Callable[[dict[str, Any]], object]


def _rewrite_provenance(store: Path, edit: Edit) -> None:
    import json

    doc = store / "zarr.json"
    meta = json.loads(doc.read_text())
    edit(meta["attributes"]["ld_store"])
    doc.write_text(json.dumps(meta))


@pytest.mark.parametrize(
    ("edit", "says"),
    [
        (lambda p: p["variant_filters"].update(autosomes_only=True), "autosomes_only is false"),
        (lambda p: p["variant_filters"].pop("ploidy"), "records how it counted"),
        (lambda p: p["variant_filters"]["ploidy"].update(male_x_coding="0/1"), "0/2"),
        (lambda p: p["variant_filters"]["ploidy"].update(males="386"), "males"),
    ],
)
def test_an_x_store_s_ploidy_record_is_held_to_what_it_holds(
    tmp_path: Path,
    edit: Edit,
    says: str,
) -> None:
    pgen = write(tmp_path / "x", "X", x_calls())
    opengwasdb.ld.build(fx.inputs(pgen), tmp_path / "store")
    assert not ploidy_findings(tmp_path / "store"), "the build passes the rule"
    _rewrite_provenance(tmp_path / "store", edit)
    found = ploidy_findings(tmp_path / "store")
    assert any(says in f"{f.where}: {f.message}" for f in found), found


def ploidy_findings(store: Path) -> list[opengwasdb.ld.Finding]:
    import zarr

    from opengwasdb.ld.store.validation import validate_group

    root = zarr.open_group(store, mode="r")
    return validate_group(root, root.attrs["ld_store"], ["provenance.ploidy"])["provenance.ploidy"]
