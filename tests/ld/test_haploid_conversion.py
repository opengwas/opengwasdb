"""`opengwasdb.ld.build.haploid` and `opengwasdb ld convert` (#519, ADR 0109 decisions 12-13).

The owner's rules, as the orchestrator's clarification orders them. Y: the keep file's males;
universe = PASS records with MAC >= 10 (minor haploid count) across all of them; drop sites
missing in > 5% of them; then drop males missing > 2% of the remaining sites; then complete
variants only and MAC >= 10 over the males kept. MT: the keep file less the samples with no chrM
call; complete variants only and MAC >= 10.

The Y fixture has 24 males, m01-m24. Every expected count is worked by hand below; with 24 males
a site is cut at 2 missing calls (2/24 = 8.3% > 5%; 1/24 = 4.2% is kept), and with 51 sites
remaining a male is cut at 2 missing (2/51 = 3.9% > 2%; 1/51 = 2.0% is kept).

plink2 is a fake, in Python, that writes real pgens with pgenlib: it imports a plain-text VCF
(the sample filter, `--update-sex`, `--set-invalid-haploid-missing`) and subsets a fileset by
`--extract` and `--keep`. It applies no `--geno` or `--mac` of its own, except that `$FAKE_DROP`
names a variant it leaves out, to stand for a plink2 that disagrees with the rule.
"""

from __future__ import annotations

import json
import stat
import sys
import time
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest
from ogquery.ld.format import InputError

from opengwasdb.ld import cli
from opengwasdb.ld.build import alleles, haploid
from opengwasdb.ld.build.conversion import Plink2, ToolFailed

PANEL = "EUR"
MALES = [f"m{i:02d}" for i in range(1, 25)]
REF, ALT, NA = 0, 2, haploid._MISSING
Y_FROM = 3_000_000  # outside Y's PARs


def base() -> list[int]:
    """The usual Y site: REF in m01-m12, ALT in m13-m24: MAC 12."""
    return [REF] * 12 + [ALT] * 12


def with_missing(row: list[int], *males: str) -> list[int]:
    out = list(row)
    for m in males:
        out[MALES.index(m)] = NA
    return out


def y_sites() -> list[tuple[str, str, list[int]]]:
    """(ID, FILTER, calls over m01-m24), in position order.

    - `lowq`: FILTER LowQual: never in the universe.
    - `rare`: ALT in m24 alone, MAC 1: below the universe's MAC.
    - `bad1`-`bad3`: m01 and m02 missing, 2 of 24: site cut. MAC over the called: REF 10, ALT 12.
    - `good01`: m03 missing (1 of 24, kept by the site cut); incomplete after the male cut.
    - `good02`, `good03`: m04 missing; m04 misses 2 of the 51 remaining sites, so is cut, and
      both are then complete (REF 11, ALT 12).
    - `good04`-`good50`: complete.
    - `edge`: ALT in m04 and m16-m24 (10), REF in 14: MAC 10, in the universe; with m04 cut,
      ALT 9: below the MAC floor. Diploid arithmetic would count 18 ALT alleles and keep it.
    """
    edge = [REF] * 24
    for m in ["m04", *MALES[15:]]:
        edge[MALES.index(m)] = ALT
    rare = [REF] * 23 + [ALT]
    sites = [("lowq", "LowQual", base()), ("rare", "PASS", rare)]
    sites += [(f"bad{i}", "PASS", with_missing(base(), "m01", "m02")) for i in (1, 2, 3)]
    sites += [("good01", "PASS", with_missing(base(), "m03"))]
    sites += [(f"good{i:02d}", "PASS", with_missing(base(), "m04")) for i in (2, 3)]
    sites += [(f"good{i:02d}", "PASS", base()) for i in range(4, 51)]
    return [*sites, ("edge", "PASS", edge)]


def y_calls() -> haploid._Calls:
    sites = y_sites()
    return haploid._Calls(
        ids=[s[0] for s in sites],
        positions=Y_FROM + 100 * np.arange(len(sites), dtype=np.int64),
        filters=[s[1] for s in sites],
        iids=tuple(MALES),
        g=np.array([s[2] for s in sites], dtype=np.int8),
    )


def all_male(iids: tuple[str, ...]) -> alleles.Sexes:
    return alleles.Sexes(iids, np.ones(len(iids), np.bool_), np.ones(len(iids), np.bool_))


def named(calls: haploid._Calls, mask: npt.NDArray[np.bool_]) -> list[str]:
    return [calls.ids[i] for i in np.flatnonzero(mask)]


GOOD_KEPT = [f"good{i:02d}" for i in range(2, 51)]


def test_the_fixture_is_what_its_docstring_says() -> None:
    calls = y_calls()
    assert calls.g.shape == (56, 24)
    missing = (calls.g == NA).sum(axis=1)
    assert dict(zip(calls.ids, missing.tolist(), strict=True))["bad1"] == 2
    assert int((calls.g[calls.ids.index("edge")] == ALT).sum()) == 10


# ------------------------------------------------------------------------------ the Y rule


def test_y_cuts_sites_first_then_males_then_incomplete_then_mac() -> None:
    calls = y_calls()
    cuts = haploid._y_cuts(calls, all_male(calls.iids), PANEL)
    assert named(calls, ~cuts.passing) == ["lowq"]
    assert named(calls, cuts.passing & ~cuts.universe) == ["rare"]
    assert named(calls, cuts.site_cut) == ["bad1", "bad2", "bad3"]
    assert [calls.iids[i] for i in np.flatnonzero(cuts.male_cut)] == ["m04"]
    assert named(calls, cuts.incomplete) == ["good01"]
    assert named(calls, cuts.below_mac) == ["edge"]
    assert named(calls, cuts.kept) == GOOD_KEPT
    assert int(cuts.samples.sum()) == 23


def test_the_order_matters_males_first_would_cut_m01_and_m02() -> None:
    """Over all 54 universe sites, m01 and m02 miss 3 (5.6% > 2%) and would be cut first, which
    is what plink2's --mind before --geno does. The site cut first removes bad1-bad3, and over
    the 51 left they miss none, so they stay."""
    calls = y_calls()
    universe = 54
    assert 3 * 100 > 2 * universe, "males first: m01 and m02 would be cut"
    cuts = haploid._y_cuts(calls, all_male(calls.iids), PANEL)
    kept = [calls.iids[i] for i in np.flatnonzero(cuts.samples)]
    assert "m01" in kept and "m02" in kept and "m04" not in kept


def test_the_cuts_take_strictly_more_than_5_and_2_percent() -> None:
    """40 males, REF in m01-m20 and ALT in m21-m40 at every site (MAC 20):

    - `two`: m01 and m02 missing, 2/40 = 5% exactly: not cut, and incomplete in the end;
    - `three`: m01-m03 missing, 7.5%: site cut;
    - `full01`-`full49`: complete, except m05 missing at `full01` and `full02`.

    50 sites remain. m01 and m02 miss 1 of them, 2% exactly, and stay; m05 misses 2, 4%, and is
    cut, so `full01` and `full02` end complete. Kept: `full01`-`full49`."""
    males = [f"m{i:02d}" for i in range(1, 41)]

    def row(*missing: str) -> list[int]:
        out = [REF] * 20 + [ALT] * 20
        for m in missing:
            out[males.index(m)] = NA
        return out

    sites = [("two", row("m01", "m02")), ("three", row("m01", "m02", "m03"))]
    sites += [("full01", row("m05")), ("full02", row("m05"))]
    sites += [(f"full{i:02d}", row()) for i in range(3, 50)]
    calls = haploid._Calls(
        ids=[s[0] for s in sites],
        positions=Y_FROM + 100 * np.arange(len(sites), dtype=np.int64),
        filters=["PASS"] * len(sites),
        iids=tuple(males),
        g=np.array([s[1] for s in sites], dtype=np.int8),
    )
    cuts = haploid._y_cuts(calls, all_male(calls.iids), PANEL)
    assert named(calls, cuts.site_cut) == ["three"]
    assert [calls.iids[i] for i in np.flatnonzero(cuts.male_cut)] == ["m05"]
    assert named(calls, cuts.incomplete) == ["two"]
    assert named(calls, cuts.kept) == [f"full{i:02d}" for i in range(1, 50)]


def test_y_refuses_a_female_among_its_samples() -> None:
    calls = y_calls()
    sexes = all_male(calls.iids)
    sexes.male[5] = False
    with pytest.raises(InputError, match="males only"):
        haploid._y_cuts(calls, sexes, PANEL)


# ------------------------------------------------------------------------------ the fake plink2

FAKE = Path(__file__).with_name("fake_plink2_haploid.py")


TOKENS = {REF: "0", ALT: "1", NA: "."}


def write_vcf(
    path: Path, chrom: str, samples: list[str], sites: list[tuple[str, str, list[str]]]
) -> None:
    lines = [
        "##fileformat=VCFv4.2",
        "\t".join(
            ["#CHROM", "POS", "ID", "REF", "ALT", "QUAL", "FILTER", "INFO", "FORMAT", *samples]
        ),
    ]
    for k, (_, filt, calls) in enumerate(sites):
        pos = (Y_FROM if chrom == "chrY" else 100) + 100 * k
        lines.append("\t".join([chrom, str(pos), ".", "A", "G", ".", filt, ".", "GT", *calls]))
    path.write_text("\n".join(lines) + "\n")


@pytest.fixture
def plink2(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Plink2:
    fake = tmp_path / "plink2"
    fake.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{FAKE}" "$@"\n')
    fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("FAKE_ARGV", str(tmp_path / "argv"))
    return Plink2(fake, 2, 1000)


def argv(tmp_path: Path) -> list[list[str]]:
    return [json.loads(line) for line in (tmp_path / "argv").read_text().splitlines()]


@pytest.fixture
def y_job(tmp_path: Path) -> haploid.Job:
    """The Y fixture as a VCF, with two females (f1, f2) in the keep file and the VCF, and one
    male call of good01 heterozygous (m03's), which `--set-invalid-haploid-missing` makes the
    missing call the docstring of `y_sites` puts there."""
    samples = [*MALES, "f1", "f2"]
    sites = []
    for name, filt, calls in y_sites():
        tokens = [TOKENS[c] for c in calls] + [".", "."]
        if name == "good01":
            tokens[MALES.index("m03")] = "0/1"
        sites.append((name, filt, tokens))
    write_vcf(tmp_path / "chrY.vcf", "chrY", samples, sites)
    (tmp_path / "EUR.keep").write_text("#IID\n" + "".join(f"{s}\n" for s in samples))
    sex = "".join(f"{m}\t1\n" for m in MALES) + "f1\t2\nf2\t2\n"
    (tmp_path / "sex.tsv").write_text("#IID\tSEX\n" + sex)
    return haploid.Job(
        "Y",
        tmp_path / "chrY.vcf",
        tmp_path / "EUR.keep",
        tmp_path / "out" / "chrY",
        PANEL,
        tmp_path / "sex.tsv",
    )


def ids_of(job: haploid.Job, suffix: str) -> list[str]:
    return [line.split("\t")[2] for line in Path(f"{job.out}{suffix}").read_text().splitlines()[1:]]


def y_position_id(name: str) -> str:
    k = [s[0] for s in y_sites()].index(name)
    return f"chrY:{Y_FROM + 100 * k}:A:G"


def test_y_converts_the_males_by_the_rule_and_records_every_drop(
    tmp_path: Path, plink2: Plink2, y_job: haploid.Job
) -> None:
    record = haploid.convert(y_job, plink2)
    first, final = argv(tmp_path)
    assert "--set-invalid-haploid-missing" in first
    assert first[first.index("--update-sex") + 1] == str(tmp_path / "sex.tsv")
    assert Path(first[first.index("--keep") + 1]).name == "chrY.all.keep"
    assert final[final.index("--geno") + 1] == "0" and final[final.index("--mac") + 1] == "10"
    assert ids_of(y_job, ".pvar") == [y_position_id(n) for n in GOOD_KEPT]
    psam = Path(f"{y_job.out}.psam").read_text().splitlines()[1:]
    assert [line.split("\t")[0] for line in psam] == [m for m in MALES if m != "m04"]
    assert record["records"] == 56 and record["not_passing"] == 1
    assert record["below_mac_across_all_samples"] == 1 and record["universe"] == 54
    assert record["site_cut"] == {
        "variants": 3,
        "ids": [y_position_id(f"bad{i}") for i in (1, 2, 3)],
    }
    assert record["male_cut"] == {"males": 1, "iids": ["m04"]}
    assert record["incomplete"] == {"variants": 1, "ids": [y_position_id("good01")]}
    assert record["below_mac"] == {"variants": 1, "ids": [y_position_id("edge")]}
    kept = record["kept"]
    assert kept["variants"] == 49 and kept["samples"] == 23
    assert (tmp_path / "out" / "chrY.keep").read_text() == "#IID\n" + "".join(
        f"{m}\n" for m in MALES if m != "m04"
    )
    on_disk = json.loads((tmp_path / "out" / "chrY.conversion.json").read_text())
    assert on_disk == record
    assert not (tmp_path / "out" / "chrY.all.pgen").exists()


def test_a_conversion_with_a_matching_stamp_is_not_run_again(
    tmp_path: Path, plink2: Plink2, y_job: haploid.Job
) -> None:
    first = haploid.convert(y_job, plink2)
    assert haploid.convert(y_job, plink2) == first
    assert len(argv(tmp_path)) == 2


def _rewrite(path: Path, old: str, new: str) -> None:
    text = path.read_text()
    assert old in text, f"{path.name} must hold {old!r} for the change to be one"
    path.write_text(text.replace(old, new, 1))


#: One change per stamped input of a Y conversion, none of which changes what the rule keeps
#: (except MAC 11, which `--mac` also carries): each must force a re-conversion, never reuse.
Y_CHANGES: dict[str, Callable[[Path, pytest.MonkeyPatch], None]] = {
    "keep": lambda d, _: _rewrite(d / "EUR.keep", "f2\n", ""),
    "sex file": lambda d, _: _rewrite(d / "sex.tsv", "f1\t2\nf2\t2", "f2\t2\nf1\t2"),
    "source": lambda d, _: _rewrite(
        d / "chrY.vcf", "##fileformat=VCFv4.2", "##fileformat=VCFv4.2\n##x"
    ),
    "site cut": lambda _, m: m.setattr(haploid, "_SITE_MISSING_MAX", Fraction(6, 100)),
    "male cut": lambda _, m: m.setattr(haploid, "_MALE_MISSING_MAX", Fraction(3, 100)),
    "MAC floor": lambda _, m: m.setattr(haploid, "_MAC_MIN", 11),
    "cut order": lambda _, m: m.setattr(
        haploid, "_Y_ORDER", ("universe", "male_cut", "site_cut", "complete")
    ),
    "rule": lambda _, m: m.setattr(haploid, "_Y_RULE", "another ruling"),
    "engine version": lambda _, m: m.setattr(haploid, "__version__", "0.0.0+other"),
    "plink2 version": lambda _, m: m.setenv("FAKE_VERSION", "PLINK v2.1 fake"),
}


@pytest.mark.parametrize("change", list(Y_CHANGES))
def test_a_conversion_is_run_again_when_a_stamped_input_changes(
    tmp_path: Path,
    plink2: Plink2,
    y_job: haploid.Job,
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    """S1 of the #519 standards review: the stamp holds every input the fileset depends on, the
    rule's parameters and the engine's version among them, so none is reused stale."""
    haploid.convert(y_job, plink2)
    assert len(argv(tmp_path)) == 2
    Y_CHANGES[change](tmp_path, monkeypatch)
    haploid.convert(y_job, plink2)
    assert len(argv(tmp_path)) == 4, f"a changed {change} reused the stale fileset"


def test_an_mt_conversion_is_run_again_when_its_calls_counts_change(
    tmp_path: Path, plink2: Plink2
) -> None:
    """MT's first keep is the keep file less the calls' `samples_without_any_call`: a sample
    newly uncovered there changes the fileset, though the keep file and calls are the same."""
    job = mt_job(tmp_path)
    haploid.convert(job, plink2)
    counts = tmp_path / "chrM.vcf.counts.json"
    counts.write_text(json.dumps({"samples_without_any_call": ["s25", "x9", "x8"]}))
    haploid.convert(job, plink2)
    assert len(argv(tmp_path)) == 4


def test_a_plink2_that_keeps_other_variants_than_the_rule_stops_the_conversion(
    plink2: Plink2, y_job: haploid.Job, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_DROP", y_position_id("good07"))
    with pytest.raises(ToolFailed, match="plink2 kept 48 Y variants where the rule kept 49"):
        haploid.convert(y_job, plink2)
    assert not Path(f"{y_job.out}.stamp.json").exists()


# ------------------------------------------------------------------------------ MT

MT_SAMPLES = [f"s{i:02d}" for i in range(1, 26)]


def mt_job(tmp_path: Path) -> haploid.Job:
    """25 samples; s25 has no chrM call (`samples_without_any_call`, with `x9`, a sample not
    in the keep). Over s01-s24:

    - `full1`, `full2`: REF in s01-s12, ALT in s13-s24, s25 missing: complete over the
      effective keep, MAC 12. Over the whole keep they would be incomplete.
    - `gap`: s01 missing too: incomplete.
    - `low`: ALT in s16-s24 (9): MAC 9, below the floor."""

    def calls(alt_from: int, missing: tuple[int, ...] = ()) -> list[str]:
        out = ["1" if i >= alt_from else "0" for i in range(1, 25)] + ["."]
        for i in missing:
            out[i - 1] = "."
        return out

    sites = [
        ("full1", ".", calls(13)),
        ("gap", ".", calls(13, (1,))),
        ("full2", ".", calls(13)),
        ("low", ".", calls(16)),
    ]
    write_vcf(tmp_path / "chrM.vcf", "chrM", MT_SAMPLES, sites)
    counts = {"samples_without_any_call": ["s25", "x9"]}
    (tmp_path / "chrM.vcf.counts.json").write_text(json.dumps(counts))
    (tmp_path / "EUR.keep").write_text("#IID\n" + "".join(f"{s}\n" for s in MT_SAMPLES))
    return haploid.Job(
        "MT", tmp_path / "chrM.vcf", tmp_path / "EUR.keep", tmp_path / "chrMT", PANEL
    )


def test_mt_leaves_out_the_samples_with_no_chrm_call_and_counts_them(
    tmp_path: Path, plink2: Plink2
) -> None:
    job = mt_job(tmp_path)
    record = haploid.convert(job, plink2)
    first, _ = argv(tmp_path)
    assert "--update-sex" not in first and "--set-invalid-haploid-missing" not in first
    assert (tmp_path / "chrMT.all.keep").exists() is False
    assert record["uncovered"] == {"samples": 1, "iids": ["s25"]}
    assert record["kept"]["samples"] == 24
    assert (tmp_path / "chrMT.keep").read_text().split()[1:] == MT_SAMPLES[:24]
    assert ids_of(job, ".pvar") == ["chrM:100:A:G", "chrM:300:A:G"]
    assert record["incomplete"]["ids"] == ["chrM:200:A:G"]
    assert record["below_mac"]["ids"] == ["chrM:400:A:G"]


def test_mt_without_its_calls_counts_is_refused(tmp_path: Path, plink2: Plink2) -> None:
    job = mt_job(tmp_path)
    (tmp_path / "chrM.vcf.counts.json").unlink()
    with pytest.raises(InputError, match="counts.json does not exist"):
        haploid.convert(job, plink2)


def test_an_mt_conversion_of_rewritten_identical_calls_reuses_its_fileset(
    tmp_path: Path, plink2: Plink2, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`mt-calls` run again on the same dense VCF, 100 s later, writes the same calls, so the
    second `ld convert MT` reuses the first fileset (#519, opengwasdb-stores review)."""
    from test_mt_calls import dense_fixture

    from opengwasdb.ld.build import mt_calls

    dense = dense_fixture(tmp_path / "dense.vcf.gz")
    calls = tmp_path / "chrM.hardcalls.vcf.gz"
    (tmp_path / "EUR.keep").write_text("#IID\n" + "".join(f"{s}\n" for s in MT_SAMPLES))
    job = haploid.Job("MT", calls, tmp_path / "EUR.keep", tmp_path / "chrMT", PANEL)
    mt_calls.write_mt_calls(dense, calls)
    assert haploid.convert(job, plink2)["kept"]["variants"] == 2
    assert len(argv(tmp_path)) == 2
    now = time.time() + 100
    monkeypatch.setattr(time, "time", lambda: now)
    mt_calls.write_mt_calls(dense, calls)
    haploid.convert(job, plink2)
    assert len(argv(tmp_path)) == 2, "the second conversion ran plink2 again"


# ------------------------------------------------------------------------------ the subcommand


def convert_argv(job: haploid.Job, plink2: Plink2) -> list[str]:
    out = [
        "convert",
        job.chromosome,
        "--source",
        str(job.source),
        "--keep",
        str(job.keep),
        "--out",
        str(job.out),
        "--panel",
        PANEL,
        "--plink2",
        str(plink2.binary),
    ]
    return [*out, "--sex", str(job.sex)] if job.sex is not None else out


def test_the_subcommand_converts_and_prints_the_counts(
    plink2: Plink2, y_job: haploid.Job, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(convert_argv(y_job, plink2)) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["male_cut"] == {"males": 1} and printed["kept"]["variants"] == 49


def test_the_subcommand_refuses_a_kept_male_of_unknown_sex(
    tmp_path: Path, plink2: Plink2, y_job: haploid.Job, capsys: pytest.CaptureFixture[str]
) -> None:
    sex = (tmp_path / "sex.tsv").read_text().replace("m07\t1", "m07\t0")
    (tmp_path / "sex.tsv").write_text(sex)
    assert cli.main(convert_argv(y_job, plink2)) == 2
    assert "needs every kept sample's sex" in capsys.readouterr().err
    assert not (tmp_path / "argv").exists(), "refused before plink2 runs"


def test_the_subcommand_refuses_a_missing_sex_file(
    tmp_path: Path, plink2: Plink2, y_job: haploid.Job, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "sex.tsv").unlink()
    assert cli.main(convert_argv(y_job, plink2)) == 2
    assert "sex.tsv does not exist" in capsys.readouterr().err


def test_the_subcommand_refuses_y_without_a_sex_file(
    plink2: Plink2, y_job: haploid.Job, capsys: pytest.CaptureFixture[str]
) -> None:
    job = haploid.Job("Y", y_job.source, y_job.keep, y_job.out, PANEL)
    assert cli.main(convert_argv(job, plink2)) == 2
    assert "Y needs the sex file" in capsys.readouterr().err


# ------------------------------------------------------------------- the source's checksum


def test_a_source_whose_complete_marker_is_not_adr_0088_s_json_is_hashed(tmp_path: Path) -> None:
    """gnomAD's chrY VCF has a text `.complete` (`gnomAD-v3.1.2;GRCh38;indexed`), not ADR 0088's
    JSON with a crc32c: its checksum is then the file's own SHA-256, never a read error."""
    from opengwasdb.ld.build.conversion import source_checksum

    vcf = tmp_path / "chrY.vcf.bgz"
    vcf.write_bytes(b"abc")
    Path(f"{vcf}.complete").write_text("gnomAD-v3.1.2;GRCh38;indexed\n")
    abc = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    assert source_checksum(vcf) == f"sha256:{abc}"
    Path(f"{vcf}.complete").write_text('{"crc32c": "AAAAAA=="}')
    assert source_checksum(vcf) == "crc32c:AAAAAA=="


def test_the_subcommand_refuses_a_plink2_that_is_not_there(
    tmp_path: Path, plink2: Plink2, y_job: haploid.Job, capsys: pytest.CaptureFixture[str]
) -> None:
    """Through the CLI's refusal (exit 2, naming the path), never an uncaught
    FileNotFoundError (#519 standards review, nit)."""
    missing = Plink2(tmp_path / "no-plink2", 1, 1000)
    assert cli.main(convert_argv(y_job, missing)) == 2
    assert f"--plink2 {tmp_path / 'no-plink2'} is not an executable file" in capsys.readouterr().err
