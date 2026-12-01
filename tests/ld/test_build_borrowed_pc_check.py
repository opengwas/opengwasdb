"""#519 round 2, owner ruling of 29 November 2026 (ADR 0109, D5): a build of Y or MT alone is
PC-adjusted by the autosomal PCs, and records the ancestry's main Store's passed PC Check in place
of running one, since it has no autosomal window to scan.

The main Store is the Test Panel built at k = 10 (chr21 and chr22). The Y and MT filesets are its
chr22 records relabelled, as `test_build_ploidy` makes them; the Y build keeps the males alone, so
its PC File is read for other samples than the main Store's, as a real Y Store's is.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import build_fixtures as fx
import numpy as np
import pytest
import test_build_ploidy as ploidy
import testdata
import zarr
from ogquery.ld.query.kind import open_kind

import opengwasdb.ld
from opengwasdb.ld.build import build_genotypes
from opengwasdb.ld.format import provenance_sha256
from opengwasdb.ld.query.validation import validate_at

K = 10


@pytest.fixture(scope="module")
def main_store(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The ancestry's main Store: the Test Panel at k = 10, its PC Check passed."""
    built = fx.test_panel_build(K, tmp_path_factory)[1]
    adjustment: Any = open_kind(built).record()
    assert adjustment["adjustment"]["pc_check"]["windows"] > 0, "the main Store ran its check"
    assert adjustment["adjustment"]["k"] == K, "the check kept the 10 PCs the build asked for"
    return built


@pytest.fixture(scope="module")
def main_genotype_store(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The main Store as a Genotype Store, as the real EUR main Store is."""
    out = tmp_path_factory.mktemp("main-genotypes") / "store"
    build_genotypes(fx.inputs(testdata.panel().pgen, K), out)
    return out


def y_fileset(where: Path) -> tuple[Path, Path]:
    """A Y fileset of the chr22 records, every male hemizygous, and the males' keep."""
    calls = ploidy.hemizygous(fx.hard_calls()[ploidy.chr22()], np.ones(ploidy.N, dtype=np.bool_))
    return ploidy.write(where / "y", "Y", calls), ploidy.males_keep(where)


def borrowing(where: Path, main: Path, **overrides: Any) -> opengwasdb.ld.BuildInputs:
    pgen, keep = y_fileset(where)
    k = overrides.pop("k", K)
    return fx.inputs(pgen, k, keep=keep, pc_check_from=main, **overrides)


def record(store: Path) -> dict[str, Any]:
    found = open_kind(store).record()
    assert isinstance(found, dict)
    return found


def test_without_a_borrowed_check_a_y_build_at_k_10_is_refused(tmp_path: Path) -> None:
    """The defect the ruling answers: Y alone has no autosomal window (exit 2 on real EUR Y)."""
    pgen, keep = y_fileset(tmp_path)
    with pytest.raises(opengwasdb.ld.InputError, match="found no 4 Mb window"):
        opengwasdb.ld.build(fx.inputs(pgen, K, keep=keep), tmp_path / "store")


@pytest.mark.parametrize("main_kind", ["ld_store", "genotype_store"])
def test_a_y_build_records_the_main_store_s_check_and_regresses_its_pcs(
    tmp_path: Path, main_store: Path, main_genotype_store: Path, main_kind: str
) -> None:
    main = main_store if main_kind == "ld_store" else main_genotype_store
    made = opengwasdb.ld.build(borrowing(tmp_path, main), tmp_path / "store")
    theirs = record(main)
    adjustment: Any = made["adjustment"]
    assert adjustment["covariates"] == theirs["adjustment"]["covariates"]
    assert adjustment["k"] == K and adjustment["k_target"] == K
    assert adjustment["pc_file"] == theirs["adjustment"]["pc_file"]
    assert adjustment["pc_check"] == theirs["adjustment"]["pc_check"], "the check, not a new one"
    assert adjustment["pc_check_from"] == {
        "kind": main_kind,
        "panel_id": theirs["panel"]["id"],
        "ancestry": "EUR",
        "samples_sha256": theirs["panel"]["samples_sha256"],
        "format_version": theirs["format_version"],
        "provenance_sha256": provenance_sha256(theirs),
    }
    assert made["panel"]["n"] == 386, "the Y Store's own samples: the males"
    assert made["t_far"] > record(main)["t_far"], "t_far at its own n and the borrowed k"
    assert not any(validate_at(tmp_path / "store").values()), "ld validate passes"


def test_the_borrowed_pcs_change_r_as_the_main_store_s_do(
    tmp_path: Path, main_store: Path
) -> None:
    """The Y Store is adjusted, not merely labelled: its r differs from an unadjusted Y build's."""
    opengwasdb.ld.build(borrowing(tmp_path, main_store), tmp_path / "adjusted")
    (tmp_path / "plain").mkdir()
    pgen, keep = y_fileset(tmp_path / "plain")
    opengwasdb.ld.build(fx.inputs(pgen, 0, keep=keep), tmp_path / "plain" / "store")
    adjusted = fx.store_arrays(tmp_path / "adjusted")["near/Y/r"]
    plain = fx.store_arrays(tmp_path / "plain" / "store")["near/Y/r"]
    assert adjusted.shape == plain.shape
    assert not np.array_equal(adjusted, plain)


def test_a_genotype_store_of_y_borrows_the_check_too(tmp_path: Path, main_store: Path) -> None:
    made = build_genotypes(borrowing(tmp_path, main_store), tmp_path / "sidecar")
    adjustment: Any = made["adjustment"]
    assert adjustment["pc_check_from"]["provenance_sha256"] == provenance_sha256(
        record(main_store)
    )
    assert not any(validate_at(tmp_path / "sidecar").values())
    doc = tmp_path / "sidecar" / "zarr.json"
    meta = json.loads(doc.read_text())
    meta["attributes"]["genotype_store"]["adjustment"]["pc_check_from"]["kind"] = "vcf"
    doc.write_text(json.dumps(meta))
    found = validate_at(tmp_path / "sidecar")["genotypes.provenance"]
    assert [f for f in found if "adjustment.pc_check_from.kind" in f.message], found


def test_an_mt_build_borrows_the_check(tmp_path: Path, main_store: Path) -> None:
    pgen = ploidy.mt_fileset(tmp_path)
    made = opengwasdb.ld.build(fx.inputs(pgen, K, pc_check_from=main_store), tmp_path / "store")
    adjustment: Any = made["adjustment"]
    assert adjustment["k"] == K and adjustment["pc_check_from"]["kind"] == "ld_store"


# ------------------------------------------------------------------------------ refusals


def _other_pcs(where: Path) -> Path:
    """The Test Panel's PC File with one value changed: another file, by its SHA-256."""
    lines = testdata.panel().pcs.read_text().splitlines()
    fields = lines[1].split("\t")
    fields[1] = str(float(fields[1]) + 1e-6)
    out = where / "other.eigenvec"
    out.write_text("\n".join([lines[0], "\t".join(fields), *lines[2:]]) + "\n")
    return out


@pytest.mark.parametrize(
    ("overrides", "field"),
    [
        ({"k": 9}, "adjustment.k_target"),
        ({"k_min": 4}, "adjustment.k_min"),
        ({"ancestry": "AFR"}, "panel.ancestry"),
    ],
)
def test_a_borrowed_check_whose_settings_differ_is_refused_naming_the_field(
    tmp_path: Path, main_store: Path, overrides: dict[str, Any], field: str
) -> None:
    with pytest.raises(opengwasdb.ld.InputError, match=field.replace(".", r"\.")):
        opengwasdb.ld.build(borrowing(tmp_path, main_store, **overrides), tmp_path / "store")
    assert not (tmp_path / "store").exists()


def test_a_borrowed_check_of_another_pc_file_is_refused_naming_its_sha256(
    tmp_path: Path, main_store: Path
) -> None:
    other = _other_pcs(tmp_path)
    with pytest.raises(opengwasdb.ld.InputError, match=r"adjustment\.pc_file\.sha256"):
        opengwasdb.ld.build(borrowing(tmp_path, main_store, pcs=other), tmp_path / "store")


def test_a_store_with_no_pc_check_lends_none(
    tmp_path: Path, tmp_path_factory: pytest.TempPathFactory
) -> None:
    unadjusted = fx.test_panel_build(0, tmp_path_factory)[1]
    with pytest.raises(opengwasdb.ld.InputError, match="ran no PC Check"):
        opengwasdb.ld.build(borrowing(tmp_path, unadjusted), tmp_path / "store")


Edit = Callable[[dict[str, Any]], object]


def _edited_copy(store: Path, where: Path, edit: Edit) -> Path:
    copy = where / "main-copy"
    shutil.copytree(store, copy)
    doc = copy / "zarr.json"
    meta = json.loads(doc.read_text())
    edit(meta["attributes"]["ld_store"])
    doc.write_text(json.dumps(meta))
    return copy


def _all_local(provenance: dict[str, Any]) -> None:
    for entry in provenance["adjustment"]["pc_check"]["scan"]:
        entry["local"] = True


def test_a_check_that_did_not_pass_is_refused(tmp_path: Path, main_store: Path) -> None:
    """A record whose scan keeps fewer PCs than its k_min is no passed check."""
    failed = _edited_copy(main_store, tmp_path, _all_local)
    with pytest.raises(opengwasdb.ld.InputError, match="did not pass"):
        opengwasdb.ld.build(borrowing(tmp_path, failed), tmp_path / "store")


def _kept_four(provenance: dict[str, Any]) -> None:
    """A check that kept PC1-PC4 alone, recording them as its covariates: sound but for k_min."""
    for entry in provenance["adjustment"]["pc_check"]["scan"]:
        entry["local"] = entry["pc"] not in ("PC1", "PC2", "PC3", "PC4")
    provenance["adjustment"]["covariates"] = ["PC1", "PC2", "PC3", "PC4"]
    provenance["adjustment"]["k"] = 4


def test_a_check_that_kept_fewer_than_k_min_is_refused_on_k_min(
    tmp_path: Path, main_store: Path
) -> None:
    """Its covariates are the first kept, so only k_min can refuse it (review round 2, B5)."""
    short = _edited_copy(main_store, tmp_path, _kept_four)
    with pytest.raises(opengwasdb.ld.InputError, match="keeps 4 PCs, fewer than the minimum 5"):
        opengwasdb.ld.build(borrowing(tmp_path, short), tmp_path / "store")


def test_a_check_whose_covariates_are_not_its_kept_pcs_is_refused(
    tmp_path: Path, main_store: Path
) -> None:
    def reorder(provenance: dict[str, Any]) -> None:
        provenance["adjustment"]["covariates"].reverse()

    edited = _edited_copy(main_store, tmp_path, reorder)
    with pytest.raises(opengwasdb.ld.InputError, match="did not pass"):
        opengwasdb.ld.build(borrowing(tmp_path, edited), tmp_path / "store")


def test_a_borrowed_check_is_not_lent_again(tmp_path: Path, main_store: Path) -> None:
    """A Y Store's check is the main Store's: a build borrows it from the Store that ran it."""
    (tmp_path / "first").mkdir()
    (tmp_path / "second").mkdir()
    opengwasdb.ld.build(borrowing(tmp_path / "first", main_store), tmp_path / "y-store")
    with pytest.raises(opengwasdb.ld.InputError, match="itself borrowed"):
        opengwasdb.ld.build(borrowing(tmp_path / "second", tmp_path / "y-store"), tmp_path / "s")


def test_a_build_holding_an_autosome_may_not_borrow(tmp_path: Path, main_store: Path) -> None:
    pgen = fx.write_fileset(tmp_path / "chr22", ploidy.chr22())
    inputs = fx.inputs(pgen, K, pc_check_from=main_store)
    with pytest.raises(opengwasdb.ld.InputError, match="the build holds 22; a PC Check is bor"):
        opengwasdb.ld.build(inputs, tmp_path / "store")
    assert not (tmp_path / "store").exists()


def test_a_build_of_x_alone_may_not_borrow(tmp_path: Path, main_store: Path) -> None:
    """The ruling names Y and MT alone (spec review round 2, b): X runs its own check."""
    pgen = ploidy.write(tmp_path / "x", "X", ploidy.x_calls())
    inputs = fx.inputs(pgen, K, pc_check_from=main_store)
    with pytest.raises(opengwasdb.ld.InputError, match="holds X; a PC Check is borrowed only by"):
        opengwasdb.ld.build(inputs, tmp_path / "store")


def test_borrowing_needs_pcs(tmp_path: Path, main_store: Path) -> None:
    pgen, keep = y_fileset(tmp_path)
    with pytest.raises(opengwasdb.ld.InputError, match="k = 0 regresses out no PCs"):
        fx.inputs(pgen, 0, keep=keep, pc_check_from=main_store)


# ------------------------------------------------------------------------------ validate


@pytest.fixture(scope="module")
def borrowed_store(tmp_path_factory: pytest.TempPathFactory, main_store: Path) -> Path:
    where = tmp_path_factory.mktemp("borrowed")
    opengwasdb.ld.build(borrowing(where, main_store), where / "store")
    return where / "store"


@pytest.mark.parametrize(
    ("edit", "where"),
    [
        (
            lambda p: p["adjustment"]["pc_check_from"].update(provenance_sha256=5),
            "adjustment.pc_check_from.provenance_sha256",
        ),
        (
            lambda p: p["adjustment"]["pc_check_from"].pop("panel_id"),
            "adjustment.pc_check_from.panel_id",
        ),
        (
            lambda p: p["adjustment"]["pc_check_from"].update(kind="vcf"),
            "adjustment.pc_check_from.kind",
        ),
        (lambda p: p["adjustment"].update(pc_check_from=[]), "adjustment.pc_check_from"),
        (lambda p: p["adjustment"].update(pc_check=None), "adjustment.pc_check"),
        (lambda p: p["adjustment"].update(pc_file=None), "adjustment.pc_file"),
    ],
)
def test_validate_holds_a_borrowed_check_s_record_to_its_shape(
    tmp_path: Path, borrowed_store: Path, edit: Edit, where: str
) -> None:
    assert not any(validate_at(borrowed_store).values()), "the build passes"
    broken = _edited_copy(borrowed_store, tmp_path, edit)
    root = zarr.open_group(broken, mode="r")
    from opengwasdb.ld.store.validation import validate_group

    found = validate_group(root, root.attrs["ld_store"], ["provenance.complete"])
    assert where in [f.where for f in found["provenance.complete"]], found


def test_the_cli_takes_pc_check_from(
    tmp_path: Path, main_store: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from opengwasdb.ld import cli

    pgen, keep = y_fileset(tmp_path)
    panel = testdata.panel()
    argv = ["build", str(tmp_path / "store"), "--pgen", str(pgen), "--keep", str(keep)]
    argv += ["--panel-id", fx.PANEL_ID, "--ancestry", "EUR", "--genotype-source", "Test Panel"]
    argv += ["--k", str(K), "--pcs", str(panel.pcs), "--pc-source", "Test Panel PCs"]
    argv += ["--info-min", "none", "--r-scale", str(fx.R_SCALE), "--t-partner", str(fx.T_PARTNER)]
    argv += ["--pc-check-from", str(main_store), "--byte-genome", str(fx.inputs(pgen).byte_genome)]
    assert cli.main(argv) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["adjustment"]["pc_check_from"]["panel_id"] == fx.PANEL_ID
