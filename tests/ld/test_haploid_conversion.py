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
from pathlib import Path

import numpy as np
import pytest
from ld_script_modules import SCRIPTS, load_script
from ogquery.ld.format import InputError

from opengwasdb.ld import cli
from opengwasdb.ld.build import haploid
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


def test_the_fixture_is_what_its_docstring_says() -> None:
    calls = y_calls()
    assert calls.g.shape == (56, 24)
    missing = (calls.g == NA).sum(axis=1)
    assert dict(zip(calls.ids, missing.tolist(), strict=True))["bad1"] == 2
    assert int((calls.g[calls.ids.index("edge")] == ALT).sum()) == 10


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


def y_position_id(name: str) -> str:
    k = [s[0] for s in y_sites()].index(name)
    return f"chrY:{Y_FROM + 100 * k}:A:G"


def _rewrite(path: Path, old: str, new: str) -> None:
    text = path.read_text()
    assert old in text, f"{path.name} must hold {old!r} for the change to be one"
    path.write_text(text.replace(old, new, 1))


#: One change per stamped input of a Y conversion, none of which changes what the rule keeps
#: (except MAC 11, which `--mac` also carries): each must force a re-conversion, never reuse.


def test_a_conversion_is_run_again_when_a_stamped_input_changes(
    tmp_path: Path, plink2: Plink2, y_job: haploid.Job
) -> None:
    """S1 of the #519 standards review: the stamp holds every input the fileset depends on, so a
    changed source is never reused stale."""
    haploid.convert(y_job, plink2)
    assert len(argv(tmp_path)) == 2
    _rewrite(tmp_path / "chrY.vcf", "##fileformat=VCFv4.2", "##fileformat=VCFv4.2\n##x")
    haploid.convert(y_job, plink2)
    assert len(argv(tmp_path)) == 4, "a changed source reused the stale fileset"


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


# ------------------------------------------------------------------

# `scripts/ld/build_hgdp1kgp.py` (ogld#7): when a conversion counts as current, and every way the
# conversion stops rather than go on. plink2 is a fake script that writes small filesets, or fails
# in one chosen way (`FAKE_PLINK2`). The build from these filesets is opengwas/opengwasdb-stores'
# (`tools/ld-stores/`, opengwasdb-stores#541), and its tests are there.


if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
recipe = load_script("build_hgdp1kgp")

FAKE_PLINK2 = """#!/bin/sh
# argv goes to $FAKE_ARGV; $FAKE_PLINK2 is ok, short (a sample missing), swap (another sample),
# nopgen (exit 0 without the pgen) or fail (exit 3 after the psam and pvar, as a disk-full would).
if [ "$1" = "--version" ]; then echo "PLINK fake $FAKE_VERSION"; exit 0; fi
echo "$@" >> "$FAKE_ARGV"
all=" $* "
while [ $# -gt 0 ]; do
  case "$1" in
    --keep) keep=$2;; --out) out=$2;; --pfile) keep=$2.psam;; --exclude) exclude=$2;;
  esac
  shift
done
ids=$(tail -n +2 "$keep" | cut -f1)
[ "$FAKE_PLINK2" = short ] && ids=$(echo "$ids" | head -n -1)
[ "$FAKE_PLINK2" = swap ] && ids=$(echo "$ids" | head -n -1; echo other)
printf '#IID\\tSEX\\n' > "$out.psam"
echo "$ids" | while read -r i; do printf '%s\\tNA\\n' "$i" >> "$out.psam"; done
printf '#CHROM\\tPOS\\tID\\tREF\\tALT\\tFILTER\\nX\\t100\\tX:100:A:G\\tA\\tG\\t.\\n' > "$out.pvar"
# X's middle commands are checked, not just run: --missing needs a pfile and variant-only and writes
# one row per pvar record (none at all for emptymiss); --merge-par needs its --exclude file.
case "$all" in *" --missing "*)
  case "$all" in *" --pfile "*" variant-only "*) ;; *) echo "bad --missing" >&2; exit 7;; esac
  printf '#CHROM\\tID\\tMISSING_CT\\tOBS_CT\\tF_MISS\\n' > "$out.vmiss"
  [ "$FAKE_PLINK2" = emptymiss ] || printf 'X\\tX:100:A:G\\t0\\t3\\t0\\n' >> "$out.vmiss";;
esac
# --rm-dup, as plink2 does it when no ID repeats: it says so and writes no list.
case "$all" in *" --rm-dup exclude-mismatch list "*)
  echo "Note: Skipping --rm-dup since no duplicate IDs are present.";;
esac
case "$all" in *" --merge-par "*)
  [ -f "$exclude" ] || { echo "merge-par without its --exclude file" >&2; exit 8; };;
esac
[ "$FAKE_PLINK2" = fail ] && exit 3
[ "$FAKE_PLINK2" = nopgen ] && exit 0
echo pgen > "$out.pgen"
"""


def script(path: Path, text: str) -> Path:
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


@pytest.fixture
def world(tmp_path, monkeypatch):
    """Roots under tmp_path, a keep file of three samples, a source BCF and the fake plink2."""
    for variable, name in (
        ("OPENGWASDB_LD_PGEN_V2", "pgen"),
        ("OPENGWASDB_LD_PHASED_V2", "bcf"),
        ("OPENGWASDB_LD_KEEP", "keep"),
        ("OPENGWASDB_LD_SCRATCH", "scratch"),
        ("OPENGWASDB_LD_STORES", "stores"),
        ("OPENGWASDB_LD_PCS", "pcs"),
    ):
        (tmp_path / name).mkdir()
        monkeypatch.setenv(variable, str(tmp_path / name))
    (tmp_path / "keep" / "AFR.keep").write_text("#IID\na\nb\nc\n")
    (tmp_path / "bcf" / recipe.BCF.format(chrom=22)).write_text("bcf")
    monkeypatch.setenv("FAKE_ARGV", str(tmp_path / "argv"))
    monkeypatch.setenv("FAKE_VERSION", "1")
    monkeypatch.setenv("FAKE_PLINK2", "ok")
    return script(tmp_path / "plink2", FAKE_PLINK2)


def convert(plink2: Path) -> str:
    return recipe.convert_one(plink2, "AFR", 22, 4, 1000)


def test_a_conversion_that_failed_leaves_no_stamp_and_is_not_skipped_after(
    world, tmp_path, monkeypatch
):
    """plink2 wrote the psam and pvar and not the pgen, and its log would say `End time`."""
    monkeypatch.setenv("FAKE_PLINK2", "fail")
    with pytest.raises(ToolFailed, match="failed"):
        convert(world)
    assert not Path(f"{recipe.prefix('AFR', 22)}.stamp.json").exists()
    monkeypatch.setenv("FAKE_PLINK2", "ok")
    assert "converted" in convert(world)
    assert Path(f"{recipe.prefix('AFR', 22)}.pgen").exists()


# ------------------------------------------------------------------------- X (#519, ADR 0109)

FAKE_BCFTOOLS = """#!/bin/sh
# `concat -Ob -o OUT IN...`: records argv in $FAKE_BCFTOOLS_ARGV and writes OUT from the inputs.
echo "$@" >> "$FAKE_BCFTOOLS_ARGV"
shift; shift; shift; out=$1; shift
cat "$@" > "$out"
"""


@pytest.fixture
def x_world(world, tmp_path, monkeypatch):
    """`world`, plus phased v2's three X BCFs, the sex file and a fake bcftools."""
    for name in recipe.X_BCFS:
        (tmp_path / "bcf" / name).write_text(name)
    (tmp_path / "keep" / "sex.tsv").write_text("#IID\tSEX\na\t1\nb\t2\nc\t1\n")
    monkeypatch.setenv("OPENGWASDB_LD_BCFTOOLS", str(script(tmp_path / "bcftools", FAKE_BCFTOOLS)))
    monkeypatch.setenv("FAKE_BCFTOOLS_ARGV", str(tmp_path / "bcftools-argv"))
    return world


def test_x_is_converted_again_when_the_sex_file_changes(x_world, tmp_path):
    recipe.convert_one(x_world, "AFR", "X", 4, 1000)
    assert "skipped" in recipe.convert_one(x_world, "AFR", "X", 4, 1000)
    (tmp_path / "keep" / "sex.tsv").write_text("#IID\tSEX\na\t2\nb\t2\nc\t1\n")
    assert "converted" in recipe.convert_one(x_world, "AFR", "X", 4, 1000)


def test_x_is_converted_from_par1_non_par_and_par2_concatenated_with_sex(x_world, tmp_path):
    assert "converted, 3 samples" in recipe.convert_one(x_world, "AFR", "X", 4, 1000)
    concat = (tmp_path / "bcftools-argv").read_text().split()
    sources = [str(tmp_path / "bcf" / name) for name in recipe.X_BCFS]
    assert concat[:3] == ["concat", "-Ob", "-o"] and concat[4:] == sources
    assert recipe.X_BCFS[0].startswith("hgdp1kgp_chrX_par1")
    assert recipe.X_BCFS[2].startswith("hgdp1kgp_chrX_par2")
    calls = [line.split() for line in (tmp_path / "argv").read_text().splitlines()]
    first, haploid, merge = calls[0], calls[1], calls[-1]
    assert [c[c.index("--out") + 1].rsplit(".", 1)[-1] for c in calls[2:4]] == ["miss", "miss"]
    assert all("--missing" in c and "variant-only" in c for c in calls[2:4])
    assert len(calls) == 5, "the two --missing counts that find a male's heterozygote sit between"
    assert "--exclude" in merge, "the last step leaves out the sites found"
    at = first.index("--update-sex")
    assert first[at + 1] == str(tmp_path / "keep" / "sex.tsv")
    assert first[first.index("--split-par") + 1] == "hg38"
    assert first[first.index("--rm-dup") :][:3] == ["--rm-dup", "exclude-mismatch", "list"]
    assert "--set-invalid-haploid-missing" in haploid and "--merge-par" in merge
    assert merge[merge.index("--out") + 1] == str(recipe.prefix("AFR", "X"))
    assert not Path(concat[3]).exists(), "the concatenation is removed once converted"
    stamp = json.loads(Path(f"{recipe.prefix('AFR', 'X')}.stamp.json").read_text())
    assert stamp["source"].count(";") == 2 and "sex" in stamp
    assert "--merge-par" in stamp["then"], "the stamp holds every step"


def test_an_x_fileset_stamped_by_the_steps_before_the_het_site_rule_is_converted_again(
    x_world, tmp_path
):
    """Owner ruling 1 Dec 2026: the stamp of an X conversion made by the old three steps, whose
    last was a bare `--merge-par`, is no longer today's, so the fileset is made again."""
    out = recipe.prefix("AFR", "X")
    recipe.convert_one(x_world, "AFR", "X", 4, 1000)
    stamp = json.loads(Path(f"{out}.stamp.json").read_text())
    old_last = f"--pfile {out}.x2 --merge-par --make-pgen pvar-cols=filter --out {out}"
    assert stamp["then"].endswith(" ; " + old_last) is False, "today's last step excludes sites"
    stamp["then"] = stamp["then"].rsplit(" ; ", 1)[0] + " ; " + old_last
    Path(f"{out}.stamp.json").write_text(json.dumps(stamp))
    assert "converted" in recipe.convert_one(x_world, "AFR", "X", 4, 1000)


def test_two_header_only_missing_reports_are_not_zero_drops(x_world, monkeypatch):
    """A `--missing` report that covers none of the fileset's variants says nothing: refused."""
    monkeypatch.setenv("FAKE_PLINK2", "emptymiss")
    with pytest.raises(ToolFailed, match="covers 0 of 1"):
        recipe.convert_one(x_world, "AFR", "X", 4, 1000)
    assert not Path(f"{recipe.prefix('AFR', 'X')}.stamp.json").exists()


def test_a_current_stamp_does_not_skip_an_x_conversion_without_its_drop_record(x_world):
    """The record is part of what X's conversion makes: a fileset whose stamp is current but whose
    drop record is gone, or lacks `samples_sha256` (the first implementation's), is made again."""
    recipe.convert_one(x_world, "AFR", "X", 4, 1000)
    assert "skipped" in recipe.convert_one(x_world, "AFR", "X", 4, 1000)
    record = Path(f"{recipe.prefix('AFR', 'X')}.x-male-het.json")
    whole = record.read_text()
    record.unlink()
    assert "converted" in recipe.convert_one(x_world, "AFR", "X", 4, 1000)
    old = json.loads(whole)
    del old["samples_sha256"]
    record.write_text(json.dumps(old))
    assert "converted" in recipe.convert_one(x_world, "AFR", "X", 4, 1000)
    assert "samples_sha256" in json.loads(record.read_text())
