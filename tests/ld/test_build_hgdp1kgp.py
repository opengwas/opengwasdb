"""`scripts/ld/build_hgdp1kgp.py` (ogld#7): when a conversion counts as current, and every way the
conversion stops rather than go on. plink2 is a fake script that writes small filesets, or fails in
one chosen way (`FAKE_PLINK2`). The build from these filesets is opengwas/opengwasdb-stores'
(`tools/ld-stores/`, opengwasdb-stores#541), and its tests are there."""

from __future__ import annotations

import importlib
import json
import stat
import sys
from pathlib import Path

import pytest
from ld_script_modules import SCRIPTS, load_script

from opengwasdb.ld.build import conversion
from opengwasdb.ld.build.conversion import ToolFailed
from opengwasdb.ld.cli import ld_app

if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
recipe = load_script("build_hgdp1kgp")

FAKE = """#!/bin/sh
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
    return script(tmp_path / "plink2", FAKE)


def runs(tmp_path: Path) -> int:
    argv = tmp_path / "argv"
    return len(argv.read_text().splitlines()) if argv.exists() else 0


def convert(plink2: Path) -> str:
    return recipe.convert_one(plink2, "AFR", 22, 4, 1000)


def test_a_conversion_is_the_owners_command_and_is_stamped(world, tmp_path):
    assert "converted, 3 samples" in convert(world)
    out = recipe.prefix("AFR", 22)
    expected = conversion.conversion_args(
        tmp_path / "bcf" / recipe.BCF.format(chrom=22), tmp_path / "keep" / "AFR.keep", out
    )
    given = (tmp_path / "argv").read_text().split()
    assert given == [*expected, "--threads", "4", "--memory", "1000"]
    stamp = json.loads(Path(f"{out}.stamp.json").read_text())
    assert stamp["command"] == " ".join(expected)


def test_a_fileset_with_a_matching_stamp_is_not_converted_again(world, tmp_path):
    convert(world)
    assert "skipped" in convert(world)
    assert runs(tmp_path) == 1


@pytest.mark.parametrize("change", ["keep", "plink2", "source", "file"])
def test_a_fileset_whose_inputs_changed_is_converted_again(world, tmp_path, monkeypatch, change):
    convert(world)
    if change == "keep":
        (tmp_path / "keep" / "AFR.keep").write_text("#IID\na\nb\n")
    elif change == "plink2":
        monkeypatch.setenv("FAKE_VERSION", "2")
    elif change == "source":
        (tmp_path / "bcf" / recipe.BCF.format(chrom=22)).write_text("another bcf")
    else:
        Path(f"{recipe.prefix('AFR', 22)}.pgen").unlink()
    assert "converted" in convert(world)
    assert runs(tmp_path) == 2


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


def test_a_failed_reconversion_removes_the_stamp_of_the_one_it_replaces(world, monkeypatch):
    convert(world)
    monkeypatch.setenv("FAKE_VERSION", "2")
    monkeypatch.setenv("FAKE_PLINK2", "fail")
    with pytest.raises(ToolFailed):
        convert(world)
    monkeypatch.setenv("FAKE_VERSION", "1")
    assert not Path(f"{recipe.prefix('AFR', 22)}.stamp.json").exists()


def test_a_conversion_with_fewer_samples_than_the_keep_file_stops(world, monkeypatch):
    monkeypatch.setenv("FAKE_PLINK2", "short")
    with pytest.raises(SystemExit, match="converted 2 samples; the keep file has 3"):
        convert(world)
    assert not Path(f"{recipe.prefix('AFR', 22)}.stamp.json").exists()


def test_a_conversion_with_other_samples_of_the_same_count_stops(world, monkeypatch):
    monkeypatch.setenv("FAKE_PLINK2", "swap")
    with pytest.raises(SystemExit, match="not the keep file's"):
        convert(world)


def test_a_conversion_that_exits_zero_without_a_pgen_stops(world, monkeypatch):
    monkeypatch.setenv("FAKE_PLINK2", "nopgen")
    with pytest.raises(SystemExit, match=r"exited 0 but .*chr22\.pgen is missing"):
        convert(world)
    assert not Path(f"{recipe.prefix('AFR', 22)}.stamp.json").exists()


def test_a_missing_source_bcf_stops(world, tmp_path):
    (tmp_path / "bcf" / recipe.BCF.format(chrom=22)).unlink()
    with pytest.raises(SystemExit, match="missing"):
        convert(world)


def test_the_keep_file_needs_its_header(tmp_path):
    keep = tmp_path / "x.keep"
    keep.write_text("a\nb\n")
    with pytest.raises(SystemExit, match="#IID"):
        recipe.keep_iids(keep)


def _parsed(argv):
    """What the `opengwasdb ld` parser makes of `argv` (a command and its options), without
    running the command."""
    import typer.main

    group = typer.main.get_command(ld_app)
    with group.make_context("ld", list(argv), resilient_parsing=False) as context:
        name, command, rest = group.resolve_command(context, list(argv))
        with command.make_context(name, rest, parent=context) as inner:
            return dict(inner.params)


def test_the_layout_benchmarks_build_command_is_one_the_cli_accepts(world, tmp_path):
    """`scripts/ld/bench/build_layouts.py` keeps the published EUR store's build of chr22."""
    if str(SCRIPTS / "bench") not in sys.path:
        sys.path.insert(0, str(SCRIPTS / "bench"))
    build_layouts = importlib.import_module("build_layouts")
    args = _parsed(build_layouts.build_command(tmp_path / "s.store", 8))
    assert args["pgen"] == (f"{recipe.prefix('EUR', 22)}.pgen",)
    assert args["keep"] == str(recipe.keep_file("EUR"))
    assert (args["r_scale"], args["k"], args["t_partner"], args["threads"]) == (511, 10, 0.01, 8)
    assert (args["panel_id"], args["ancestry"]) == ("hgdp1kgp-v2-EUR", "EUR")


def test_the_arguments_dedupe_panels_and_refuse_an_unknown_one():
    assert recipe.parse(["convert", "--panel", "EAS", "--panel", "EAS"]).panel == ["EAS"]
    with pytest.raises(SystemExit):
        recipe.parse(["convert", "--panel", "XYZ"])
    with pytest.raises(SystemExit):
        recipe.parse(["build", "--panel", "AFR"])  # the build moved to opengwasdb-stores


@pytest.mark.parametrize("jobs", [0, 9])
def test_conversions_are_capped_at_eight(jobs):
    with pytest.raises(SystemExit, match="--jobs"):
        recipe.convert(["AFR"], jobs, 4, 16000)


def test_a_failed_conversion_cancels_the_ones_not_yet_started():
    started = []

    def convert_one(panel: str) -> str:
        started.append(panel)
        raise SystemExit(f"{panel} failed")

    with pytest.raises(SystemExit, match="AFR failed"):
        recipe.run_all(["AFR", "EUR", "EAS"], convert_one, 1)
    assert started == ["AFR"]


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
    assert "--set-invalid-haploid-missing" in haploid and "--merge-par" in merge
    assert merge[merge.index("--out") + 1] == str(recipe.prefix("AFR", "X"))
    assert not Path(concat[3]).exists(), "the concatenation is removed once converted"
    stamp = json.loads(Path(f"{recipe.prefix('AFR', 'X')}.stamp.json").read_text())
    assert stamp["source"].count(";") == 2 and "sex" in stamp
    assert "--merge-par" in stamp["then"], "the stamp holds every step"


def test_x_is_converted_again_when_the_sex_file_changes(x_world, tmp_path):
    recipe.convert_one(x_world, "AFR", "X", 4, 1000)
    assert "skipped" in recipe.convert_one(x_world, "AFR", "X", 4, 1000)
    (tmp_path / "keep" / "sex.tsv").write_text("#IID\tSEX\na\t2\nb\t2\nc\t1\n")
    assert "converted" in recipe.convert_one(x_world, "AFR", "X", 4, 1000)


def test_x_without_its_sex_file_stops(x_world, tmp_path):
    (tmp_path / "keep" / "sex.tsv").unlink()
    with pytest.raises(SystemExit, match="sex"):
        recipe.convert_one(x_world, "AFR", "X", 4, 1000)


def test_x_is_one_of_the_chromosomes_converted():
    assert recipe.CHROMS[-1] == "X" and len(recipe.CHROMS) == 23


def test_y_and_mt_are_converted_by_the_package_s_rule(world, tmp_path, monkeypatch):
    """Y and MT go to `opengwasdb.ld.build.haploid.convert` (#519): Y from the chrY VCF with the
    sex file, MT from the hard calls without one, each from the panel's keep file."""
    monkeypatch.setenv("OPENGWASDB_LD_REFERENCE", str(tmp_path / "reference"))
    (tmp_path / "keep" / "sex.tsv").write_text("#IID\tSEX\na\t1\nb\t2\nc\t1\n")
    jobs = []

    def converted(job, plink2):
        jobs.append((job, plink2))
        return {"kept": {"samples": 2, "variants": 5}}

    monkeypatch.setattr(recipe.haploid, "convert", converted)
    assert recipe.convert_one(world, "AFR", "Y", 4, 1000) == "AFR chrY: 2 samples, 5 variants kept"
    recipe.convert_one(world, "AFR", "MT", 4, 1000)
    (y, plink2), (mt, _) = jobs
    assert y.source == tmp_path / "reference" / recipe.Y_VCF
    assert y.sex == tmp_path / "keep" / "sex.tsv" and mt.sex is None
    assert mt.source == tmp_path / "reference" / recipe.MT_CALLS
    assert y.keep == mt.keep == tmp_path / "keep" / "AFR.keep"
    assert y.out == recipe.prefix("AFR", "Y") and plink2.threads == 4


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
    with pytest.raises(conversion.ToolFailed, match="covers 0 of 1"):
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
