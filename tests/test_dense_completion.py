"""Integration tests for Dense reference completion (ADR 0022, ADR 0023)."""

from __future__ import annotations

import gzip
import json
import logging
import os
import random
import re
from dataclasses import replace
from pathlib import Path
from shutil import copytree

import numpy as np
import panel_identity_checks as checks
import pytest
from completion_releases import assert_same_release
from dense_sources import build_dense_fixture, write_dense_manifest
from format_0_2_3 import follow_stamp
from ld_blocks import compress_indel_reference, write_ld_block

import opengwasdb.completion.ld_panel as ld_panel_module
from benchmarks.compare_top_hits import compare_top_hits
from opengwasdb.completion import fill_shards
from opengwasdb.completion.checkpoint import CHECKPOINT_FORMAT, checkpoint_dir_for
from opengwasdb.completion.impute import ld_pca
from opengwasdb.completion.ld_panel import (
    LdPanelNotFoundError,
    PanelSource,
    canonical_panel_alid,
    load_block,
    load_ld_eigenvectors,
    snp_position,
)
from opengwasdb.completion.options import CompletionOptions
from opengwasdb.encoding import StoreCodec
from opengwasdb.layouts.dense import complete as complete_module
from opengwasdb.layouts.dense.complete import (
    complete_dense_store,
    resume_dense_completion,
)
from opengwasdb.model.analyses import write_analyses
from opengwasdb.model.ld_panel_files import (
    PanelInputUnavailable,
    bound_panel_inputs,
    scan_panel_inputs,
)
from opengwasdb.store.open import OpenGWASDBStore, open_store
from opengwasdb.store_reader.alid import parse_canonical_alid
from opengwasdb.store_reader.analyses import read_analyses
from opengwasdb.store_reader.encoding.planes import DenseZPlane
from opengwasdb.validation.validate import validate_store
from opengwasdb.variants.axis import VariantAxis


def assert_a_resume_refuses_an_older_checkpoint(dst: Path, resume) -> None:
    """Rewrite the one block checkpoint an interrupted completion of ``dst``
    left as an older package wrote it, and require ``resume`` to refuse it,
    naming the directory and both ways out, and discarding nothing: first as
    format 4, which keyed each fill by a 64-byte ALID (#599), and format 3, whose fills
    carry no r2_pred code (#557), naming each format; then without its format mark, as a
    package before endpoint ownership wrote every one."""
    checkpoint_dir = checkpoint_dir_for(dst)
    (written,) = (checkpoint_dir / "blocks").glob("*.npz")
    with np.load(written, allow_pickle=False) as checkpoint:
        arrays = {name: checkpoint[name] for name in checkpoint.files if name != "format"}
    assert "f_r2" in arrays and "f_local" in arrays  # fixture first: written at format 5
    unmarked = _keyed_by_alid(arrays)
    format_4 = unmarked | {"format": np.array([4], dtype=np.int32)}
    format_3 = {name: values for name, values in unmarked.items() if name != "f_r2"}
    format_3["format"] = np.array([3], dtype=np.int32)
    for older, reason in (
        (format_4, r"format 4\).*block row"), (format_3, r"format 3\).*r2_pred code"),
        (unmarked, ""),
    ):
        with open(written, "wb") as fh:
            np.savez(fh, **older)
        with pytest.raises(
            ValueError,
            match=rf"{re.escape(str(checkpoint_dir))}.*{reason}.*delete it.*--overwrite",
        ):
            resume(checkpoint_dir)
        assert written.exists() and not dst.exists()
    with np.load(written, allow_pickle=False) as rewritten:
        assert "format" not in rewritten.files and "f_alid" in rewritten.files


def _keyed_by_alid(arrays: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """A format-5 checkpoint's arrays as format 4 held them: each fill's ALID in place of its
    block row, and no block keys."""
    keys = arrays["b_alid"]
    older = {k: v for k, v in arrays.items() if not k.startswith("b_") and k != "f_local"}
    older["f_alid"] = keys[arrays["f_local"]]
    older["f_long_at"] = np.empty(0, dtype=np.int64)
    older["f_long_alid"] = np.empty(0, dtype="S1")
    return older


def _crash_on_the_second_block(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the second LD block's completion raise, leaving a checkpoint.

    The first block finishes, so the checkpoint holds exactly one, which is the
    state both a resume test and the CLI's `complete-dense-resume` need.
    """
    calls = {"n": 0}
    real_run_block = complete_module._run_block

    def flaky_run_block(task):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("simulated crash")
        return real_run_block(task)

    monkeypatch.setattr(complete_module, "_run_block", flaky_run_block)


SOURCE_HEADER = "\t".join(
    [
        "analysis_id", "phenotype_id", "phenotype_label", "analysis_label",
        "chromosome", "position", "effect_allele", "other_allele",
        "z", "se", "rsid", "stored_effect_scale",
    ]
)

# a1 observes 4 of the 5 chr1 block positions (900000/950000/1000000/1100000), leaving
# 1050000 as a genuine imputation target — enough points for poly_rescale's quality fit.
# a2 observes only chr1:1,000,000 → its block vector has 1 obs point → never imputed.
# chr1:1,200,000 A/G — observed by a1 only; OFF-PANEL (not in any LD block) → a2's
#                       n_missing_off_panel picks this up.
SOURCE_ROWS = [
    "a1\tp1\tHeight\tHeight primary\t1\t900000\tA\tG\t1.0\t0.15\trs0\tsd",
    "a1\tp1\tHeight\tHeight primary\t1\t950000\tA\tC\t1.8\t0.15\trs0b\tsd",
    "a1\tp1\tHeight\tHeight primary\t1\t1000000\tA\tG\t2.0\t0.15\trs1\tsd",
    "a2\tp2\tDisease\tDisease primary\t1\t1000000\tA\tG\t6.0\t0.20\trs1\tlog_or",
    "a1\tp1\tHeight\tHeight primary\t1\t1100000\tA\tC\t3.0\t0.20\trs2\tsd",
    "a1\tp1\tHeight\tHeight primary\t1\t1200000\tA\tG\t1.5\t0.30\trs3\tsd",
]


def _make_ld_panel(tmp_path: Path) -> Path:
    """Two blocks: chr1 (mixes observed + one new panel SNP) and chr2 (pure panel-only)."""
    root = tmp_path / "ld_panel"
    write_ld_block(
        root / "EUR" / "1", "900000-1300000",
        [
            ("1:900000:A:G", 0.35, 900_000),     # observed by a1
            ("1:950000:A:C", 0.32, 950_000),     # observed by a1
            ("1:1000000:A:G", 0.30, 1_000_000),  # observed by a1, a2
            ("1:1050000:C:T", 0.40, 1_050_000),  # new — imputation target
            ("1:1100000:A:C", 0.45, 1_100_000),  # observed by a1
        ],
        seed=0,
    )
    write_ld_block(
        root / "EUR" / "2", "1-500000",
        [
            ("2:100000:A:G", 0.20, 100_000),  # new — not observed by anyone
            ("2:200000:C:G", 0.25, 200_000),  # new — not observed by anyone
        ],
        seed=1,
    )
    return root


@pytest.fixture
def source_path(tmp_path: Path) -> Path:
    path = tmp_path / "associations.tsv"
    path.write_text(SOURCE_HEADER + "\n" + "\n".join(SOURCE_ROWS) + "\n", encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def _observed_store_seed(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("dense-completion-observed")
    source = root / "associations.tsv"
    source.write_text(SOURCE_HEADER + "\n" + "\n".join(SOURCE_ROWS) + "\n", encoding="utf-8")
    out = root / "obs.opengwasdb"
    build_dense_fixture(
        [source], out,
        store_id="test", release_id="obs-v1", reference_assembly="GRCh38",
    )
    return out


@pytest.fixture
def observed_store(tmp_path: Path, _observed_store_seed: Path) -> Path:
    destination = tmp_path / "obs.opengwasdb"
    copytree(_observed_store_seed, destination)
    return destination


@pytest.fixture(scope="module")
def _ld_panel_seed(tmp_path_factory: pytest.TempPathFactory) -> Path:
    panel_root = tmp_path_factory.mktemp("dense-completion-panel")
    return _make_ld_panel(panel_root)


@pytest.fixture
def ld_panel(tmp_path: Path, _ld_panel_seed: Path) -> Path:
    destination = tmp_path / "ld_panel"
    copytree(_ld_panel_seed, destination)
    return destination


@pytest.fixture(scope="module")
def _dense_completed_store_seed(
    tmp_path_factory: pytest.TempPathFactory,
    _observed_store_seed: Path,
    _ld_panel_seed: Path,
) -> Path:
    root = tmp_path_factory.mktemp("dense-completion-completed")
    observed = copytree(_observed_store_seed, root / "obs.opengwasdb")
    panel = copytree(_ld_panel_seed, root / "ld_panel")
    dst = root / "comp.opengwasdb"
    complete_dense_store(
        observed, dst, PanelSource(panel, ancestry="EUR"),
        CompletionOptions(min_cor=0.0, release_id="comp-v1"),
    )
    return dst


@pytest.fixture
def completed_store(tmp_path: Path, _dense_completed_store_seed: Path) -> Path:
    return copytree(_dense_completed_store_seed, tmp_path / "comp.opengwasdb")


class TestCompletionFiles:
    def test_the_completed_release_records_what_it_did(
        self, tmp_path, completed_store, observed_store
    ):
        """The completion's own record: a valid release, its state and coverage (the
        source's, not re-decided: #298), the unified Analysis schema carried forward
        (ADR 0034), each Analysis's missing total, no off-panel cell imputed, and no
        checkpoint or work directory left behind."""
        assert validate_store(completed_store).ok
        source = json.loads((observed_store / "manifest.json").read_text())
        completed = json.loads((completed_store / "manifest.json").read_text())
        assert completed["completion_state"] == "reference_completed"
        assert "completion" in completed["provenance"]
        assert source["association_coverage"] == "gwas"
        assert completed["association_coverage"] == source["association_coverage"]

        table = read_analyses(completed_store / "analyses.tsv")
        assert "phenotype_id" not in table.fieldnames
        assert "phenotype_label" not in table.fieldnames
        rows = {r["analysis_id"]: r for r in table.rows}
        assert rows["a1"]["analysis_label"] == "Height primary"
        # a1 observed the off-panel chr1:1200000 variant; a2 never did.
        assert [rows[a]["completion_n_missing_total"] for a in ("a1", "a2")] == ["0", "1"]

        root = open_store(completed_store).arrays(mode="r")
        assert not np.any(root["imputed"][:][root["on_panel"][:] == 0, :] == 1)
        # Work directories are unique per invocation (`.{name}.tmp.{pid}.{token}`).
        assert not (tmp_path / f".{completed_store.name}.checkpoint").exists()
        assert list(tmp_path.glob(f".{completed_store.name}.tmp*")) == []

    def test_refuses_a_source_whose_coverage_is_not_gwas(
        self, tmp_path, observed_store, ld_panel
    ):
        """Dense reference completion is defined over a `gwas` source (#298).

        A Dense build can only write `gwas`, but the precondition is checked
        against the manifest the command is given rather than assumed, so a
        hand-edited or foreign release is refused before an hour of imputation.
        """
        import json

        manifest_path = observed_store / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["association_coverage"] = "cis"
        manifest_path.write_text(json.dumps(manifest))

        with pytest.raises(ValueError, match="association_coverage=cis"):
            complete_dense_store(
                observed_store, tmp_path / "comp.opengwasdb", PanelSource(ld_panel),
                CompletionOptions(min_cor=0.0),
            )


    def test_overwrite_raises_without_flag(
        self, tmp_path, observed_store, ld_panel, completed_store
    ):
        with pytest.raises(FileExistsError):
            complete_dense_store(
                observed_store, completed_store, PanelSource(ld_panel),
                CompletionOptions(min_cor=0.0),
            )

    def test_a_start_interrupted_before_its_parameters_leaves_no_checkpoint_in_the_way(
        self, tmp_path, observed_store, ld_panel, monkeypatch
    ):
        """A completion claims its checkpoint with its parameters in it, or not at all (#569
        fix round 1): one interrupted before its `build_params.json` is written, a full disk
        here, leaves nothing a fresh start is refused by. A bare `blocks/` left there refused
        the fresh start, and no resume could read it. A claim whose rename fails for any reason
        but another claim's checkpoint in its place, a permission here, raises as itself, never
        as that contention (#569 fix round 2), and leaves nothing either."""
        import errno

        from opengwasdb.completion import checkpoint

        dst = tmp_path / "interrupted.opengwasdb"
        rename = Path.rename

        def full(*_args, **_kwargs):
            raise OSError(errno.ENOSPC, "No space left on device")

        def denied(self, target):
            if Path(target).name == f".{dst.name}.checkpoint":
                raise OSError(errno.EACCES, "Permission denied", str(target))
            return rename(self, target)

        for owner, name, failing, raised in (
            (checkpoint, "write_atomically", full, OSError),
            (Path, "rename", denied, PermissionError),
        ):
            with monkeypatch.context() as patch:
                patch.setattr(owner, name, failing)
                with pytest.raises(raised) as interrupted:
                    complete_dense_store(
                        observed_store, dst, PanelSource(ld_panel), CompletionOptions(min_cor=0.0)
                    )
            assert not isinstance(interrupted.value, FileExistsError), interrupted.value
            assert list(tmp_path.glob(f".{dst.name}.checkpoint*")) == [], name
        complete_dense_store(
            observed_store, dst, PanelSource(ld_panel), CompletionOptions(min_cor=0.0)
        )
        assert dst.exists()

    def test_ld_dir_already_holding_the_ancestry_directory_raises(
        self, tmp_path, observed_store, ld_panel
    ):
        """See the matching Ragged test: passing ``ld_panel/EUR`` as ``ld_dir``
        resolves every chromosome to a nonexistent ``ld_panel/EUR/EUR/{chr}``
        and must refuse up front rather than complete to "0 imputed"."""
        dst = tmp_path / "should_not_exist.opengwasdb"
        with pytest.raises(LdPanelNotFoundError):
            complete_dense_store(
                observed_store, dst, PanelSource(ld_panel / "EUR", ancestry="EUR"),
                CompletionOptions(min_cor=0.0),
            )
        assert not dst.exists()


class TestValidation:


    def test_an_imputed_cell_with_an_infinite_se_is_warned_not_failed(self, completed_store):
        # An infinite value is a value (spec §15, ADR 0070): an imputed cell with a
        # present Z and SE = +inf is a valid imputed association, so the band pass
        # warns about the infinity (#337) instead of reading it as a missing SE.
        # The fixture imputed nothing, so one present on-panel cell is flagged; the
        # completion-count rules that flag disagrees with are not what this test is
        # about. Stamped 0.2.2: from
        # 0.2.3 a release holds no SE above 65,504, and one that does fails (#338).
        manifest_path = completed_store / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest_path.write_text(json.dumps({**manifest, "format_version": "0.2.2"}))
        follow_stamp(completed_store)
        root = open_store(completed_store).arrays(mode="r+")
        on_panel_rows = np.where(root["on_panel"][:] == 1)[0]
        se = root["se"][:]
        present = np.argwhere(~np.isnan(se[on_panel_rows]))
        assert len(present) > 0  # the fixture must hold a present on-panel cell
        r, c = int(on_panel_rows[present[0][0]]), int(present[0][1])
        imputed = root["imputed"][:]
        imputed[r, c] = 1
        root["imputed"][:] = imputed
        se[r, c] = np.inf
        root["se"][:] = se

        result = validate_store(completed_store)

        assert not any("NaN se values" in e for e in result.errors), result.errors
        assert any("infinite se" in w for w in result.warnings), result.warnings


class TestSourceFidelity:
    """validate_store(source=...) cross-checks store values against the source.

    The observed store is same-assembly (GRCh38 in, GRCh38 store), so the join
    goes through the canonical-ALID path with no liftover — no bcftools needed.
    """


    def test_fidelity_reports_unmatched_analysis_and_variant(
        self, observed_store, source_path, tmp_path
    ):
        # A wrong source must fail loudly, naming both unmatched kinds: an Analysis
        # the store does not hold and a variant row it does not carry. A check that
        # quietly matched nothing would look exactly like "no association".
        manifest = write_dense_manifest(source_path)
        assert validate_store(observed_store, source=manifest).ok, validate_store(
            observed_store, source=manifest
        ).errors
        wrong = tmp_path / "wrong-source.tsv"
        wrong.write_text(
            SOURCE_HEADER
            + "\n"
            + "a1\tp1\tHeight\tHeight primary\t1\t999999\tA\tG\t1.0\t0.15\trsX\tsd\n"
            + "a3\tp3\tOther\tOther primary\t1\t1000000\tA\tG\t1.0\t0.15\trsY\tsd\n",
            encoding="utf-8",
        )

        result = validate_store(observed_store, source=write_dense_manifest(wrong))

        assert not result.ok
        assert any(
            "none of 2 sampled source associations could be matched to a store cell" in e
            for e in result.errors
        ), result.errors
        assert any("(1 variants, 1 analyses unmatched)" in e for e in result.errors)
        assert any(
            "check source_assembly / that this is the right source" in e for e in result.errors
        )

    def test_fidelity_reports_source_with_no_readable_associations(self, observed_store, tmp_path):
        # A header-only source yields no associations; the check must say so rather
        # than treating an unreadable source as a store that agrees with nothing.
        named = tmp_path / "named-source.tsv"
        named.write_text(
            SOURCE_HEADER + "\n"
            + "a1\tp1\tHeight\tHeight primary\t1\t900000\tA\tG\t1.0\t0.15\trsX\tsd\n",
            encoding="utf-8",
        )
        manifest = write_dense_manifest(named)
        (manifest.parent / "a1.tsv").write_text(
            "chromosome\tposition\teffect_allele\tother_allele\tz\tse\n", encoding="utf-8"
        )

        result = validate_store(observed_store, source=manifest)

        assert not result.ok
        assert any(
            "source-fidelity: no associations could be read from the source" in e
            for e in result.errors
        ), result.errors

    def test_fidelity_reports_associations_the_store_dropped(self, observed_store, tmp_path):
        # The a1 cells are all below every top-hit cutoff, so nulling the four the
        # source file names leaves internal validation green and the fidelity check
        # reachable -- the silent "dropped associations" failure only the check can
        # see. The fifth stays: an Analysis with no association at all fails
        # `associations.every_analysis` (#613).
        cells = [
            ("1:900000:A:G", 1.0, 0.15), ("1:950000:A:C", 1.8, 0.15),
            ("1:1000000:A:G", 2.0, 0.15), ("1:1100000:A:C", 3.0, 0.20),
        ]
        src = tmp_path / "a1-observed.tsv"
        lines = []
        for alid, z_src, se_src in cells:
            chrom, pos, a1, a2 = alid.split(":")
            lines.append(
                f"a1\tp1\tHeight\tHeight primary\t{chrom}\t{pos}\t{a1}\t{a2}"
                f"\t{z_src}\t{se_src}\trsX\tsd"
            )
        src.write_text(SOURCE_HEADER + "\n" + "\n".join(lines) + "\n", encoding="utf-8")
        manifest = write_dense_manifest(src)
        assert validate_store(observed_store, source=manifest).ok  # matches before the drop

        va = VariantAxis(observed_store)
        row_by_alid = {}
        try:
            for alid, _z_src, _se_src in cells:
                rec = va.by_identifier(alid)
                assert rec is not None, f"fixture must hold {alid}"
                row_by_alid[alid] = rec.variant_index
        finally:
            va.close()
        a1_col = next(
            int(row["analysis_index"])
            for row in read_analyses(observed_store / "analyses.tsv").rows
            if row["analysis_id"] == "a1"
        )
        assert len(row_by_alid) == 4  # fixture sanity

        codec = StoreCodec(open_store(observed_store).manifest.encoding)
        root = open_store(observed_store).arrays(mode="a")
        z = root["z"][:]
        se = root["se"][:]
        assert se.dtype.kind == "f"  # fixture sanity: NaN marks missing on float planes
        missing_z = int(codec.encode_z(np.array([np.nan]))[0])
        for _alid, row in row_by_alid.items():
            assert z[row, a1_col] != missing_z  # fixture sanity: cell is present
            z[row, a1_col] = missing_z
            se[row, a1_col] = np.nan
        root["z"][:] = z
        root["se"][:] = se

        assert validate_store(observed_store).ok
        result = validate_store(observed_store, source=manifest)
        assert not result.ok
        assert any(
            "source-fidelity: matched 4 source associations but the store held no "
            "finite value at any of those cells (possible dropped associations)" in e
            for e in result.errors
        ), result.errors


def _complete_until_the_crash(monkeypatch, observed_store, dst, ld_panel):
    """Complete, with the second block made to crash: the checkpoint it leaves."""
    _crash_on_the_second_block(monkeypatch)
    with pytest.raises(RuntimeError, match="simulated crash"):
        complete_dense_store(
            observed_store, dst, PanelSource(ld_panel), CompletionOptions(min_cor=0.0)
        )


def test_dense_retries_native_tabix_iterator_io(tmp_path, observed_store, ld_panel, monkeypatch):
    from opengwasdb.completion import ld_panel as panel_module

    panel = ld_panel
    ancestry = panel / "EUR"
    write_ld_block(
        ancestry / "2", "1-500000", [("2:100000:A:AA", 0.2, 100_000)], write_npz=True,
    )
    plain = ancestry / "indel_reference.tsv"
    rng = random.Random(517)
    # Put the indexed row beyond the data HTSlib buffers during open.
    comments = "".join(f"#{rng.randbytes(96).hex()}\n" for _ in range(2000))
    plain.write_text(comments + "2\t100000\tA\tAA\tA\tsettled_agree\n")
    compress_indel_reference(plain)
    table = plain.with_suffix(".tsv.gz")
    dst = tmp_path / "published"
    dst.mkdir()
    previous = dst / "previous"
    previous.write_bytes(b"previous destination")
    checkpoint = checkpoint_dir_for(dst)
    expected_marker = f"bound-inputs-v1:{scan_panel_inputs(panel, 'EUR').version}\n"
    _stub_fits(monkeypatch)

    with monkeypatch.context() as patch:
        _crash_on_the_second_block(patch)
        with pytest.raises(RuntimeError, match="simulated crash"):
            complete_dense_store(
                observed_store, dst, PanelSource(ld_panel),
                CompletionOptions(min_cor=0.0, overwrite=True),
            )
    [fill] = (checkpoint / "blocks").glob("*.npz")
    saved_fill = fill.read_bytes()
    with np.load(fill) as record:
        assert record["f_local"].size > 0

    panel_module._indel_references.clear()
    try:
        with monkeypatch.context() as patch:
            patch.setattr(panel_module.pysam, "TabixFile", _unseekable_tabix_handle(table))
            with pytest.raises((PanelInputUnavailable, ValueError)) as raised:
                resume_dense_completion(checkpoint)
    finally:
        panel_module._indel_references.clear()
    assert isinstance(raised.value, PanelInputUnavailable), raised.value
    assert raised.value.errno is None and raised.value.filename == str(table)
    assert str(raised.value.__cause__) == "iteration failed (error code -2)"
    assert fill.read_bytes() == saved_fill
    assert (checkpoint / "panel-read-version").read_text() == expected_marker
    assert previous.read_bytes() == b"previous destination"

    run_block = complete_module._run_block

    def run_pending(task):
        assert task.checkpoint_path != fill, "resume must reuse the saved fill"
        run_block(task)

    monkeypatch.setattr(complete_module, "_run_block", run_pending)
    resume_dense_completion(checkpoint)
    assert not checkpoint.exists()
    assert int(open_store(dst).arrays(mode="r")["imputed"][:].sum()) == 1



class _Openings:
    """What each LD pass of a completion opened of its source in this process (#593): its
    releases (`open_store`), grid readers, variant axes and how many of those it closed,
    and the blocks whose checkpoints it wrote here. A forked worker's are its own,
    uncounted; the pool's `_run_block` is left alone, which it pickles by name."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.passes: list[dict] = []
        self.active = False
        pending, store, checkpoint = (complete_module._complete_pending_blocks,
                                      complete_module.open_store,
                                      complete_module.write_block_checkpoint)
        reader_open = complete_module.DenseGridReader.open.__func__
        real_axis = OpenGWASDBStore.variant_axis

        def counted(key: str, value: object = 1) -> None:
            if self.active:
                current = self.passes[-1]
                current[key] = current[key] + [value] if key == "readers" else current[key] + 1

        def a_pass(*args, **kwargs):
            self.passes.append({"stores": 0, "readers": [], "axes": 0, "closed": 0, "blocks": 0})
            self.active = True
            try:
                return pending(*args, **kwargs)
            finally:
                self.active = False

        def opening(*args, **kwargs):
            counted("stores")
            return store(*args, **kwargs)

        def reader(cls, *args, **kwargs):
            opened = reader_open(cls, *args, **kwargs)
            counted("readers", opened)
            return opened

        def axis(release, *args, **kwargs):
            opened = real_axis(release, *args, **kwargs)
            if self.active:
                counted("axes")
                close = opened.close

                def closing() -> None:
                    counted("closed")
                    close()

                opened.close = closing
            return opened

        def block(*args, **kwargs):
            counted("blocks")
            return checkpoint(*args, **kwargs)

        monkeypatch.setattr(complete_module, "_complete_pending_blocks", a_pass)
        monkeypatch.setattr(complete_module, "open_store", opening)
        monkeypatch.setattr(complete_module.DenseGridReader, "open", classmethod(reader))
        monkeypatch.setattr(OpenGWASDBStore, "variant_axis", axis)
        monkeypatch.setattr(complete_module, "write_block_checkpoint", block)

    def counts(self) -> list[tuple[int, int, int, int, int]]:
        """Each pass's (stores, readers, axes, axes closed, blocks)."""
        return [(c["stores"], len(c["readers"]), c["axes"], c["closed"], c["blocks"])
                for c in self.passes]


def _complete(store: Path, dst: Path, panel: Path, n_workers: int = 1):
    return complete_dense_store(
        store, dst, PanelSource(panel, ancestry="EUR"),
        CompletionOptions(min_cor=0.0, n_workers=n_workers),
    )


def test_an_inline_ld_pass_opens_its_source_once(observed_store, ld_panel, tmp_path, monkeypatch):
    """One process running every LD block in turn opens the source's release, its arrays
    and its grid reader once for them all (#593 measured the reopening at 9 to 11 s of 84 s
    over 48 blocks); each block still opens and closes the variant axis it matches its rows
    on, so the pages its search touches are released with it. Each pass opens its own, and
    at two workers each forked block opens its own, as before: the parent opens nothing."""
    openings = _Openings(monkeypatch)
    one = _complete(observed_store, tmp_path / "one.opengwasdb", ld_panel)
    _complete(observed_store, tmp_path / "again.opengwasdb", ld_panel)
    two = _complete(observed_store, tmp_path / "two.opengwasdb", ld_panel, n_workers=2)
    (stores, readers, axes, closed, blocks), second, forked = openings.counts()
    assert blocks >= 2 and one.n_missing_imputation_failed > 0, "fixture: several blocks fit"
    assert (stores, readers, axes, closed) == (1, 1, blocks, blocks)
    assert second == (1, 1, blocks, blocks, blocks)
    assert openings.passes[0]["readers"][0] is not openings.passes[1]["readers"][0]
    assert forked == (0, 0, 0, 0, 0)
    assert_same_release(tmp_path / "one.opengwasdb", tmp_path / "again.opengwasdb")
    assert_same_release(tmp_path / "one.opengwasdb", tmp_path / "two.opengwasdb")
    assert (one.n_imputed, one.n_missing_imputation_failed) == (
        two.n_imputed, two.n_missing_imputation_failed)


def test_a_pass_with_no_pending_block_opens_nothing(
    observed_store, ld_panel, tmp_path, monkeypatch
):
    """A resumed completion whose every block is checkpointed opens no source for them."""
    dst = tmp_path / "resumed.opengwasdb"
    stream = complete_module._stream_completed_arrays

    def crash(*args, **kwargs):
        raise RuntimeError("after the LD pass")

    with monkeypatch.context() as patch:
        patch.setattr(complete_module, "_stream_completed_arrays", crash)
        with pytest.raises(RuntimeError, match="after the LD pass"):
            _complete(observed_store, dst, ld_panel)
    assert complete_module._stream_completed_arrays is stream
    openings = _Openings(monkeypatch)
    resume_dense_completion(checkpoint_dir_for(dst))
    assert openings.counts() == [(0, 0, 0, 0, 0)]
    assert_same_release(dst, _complete(observed_store, tmp_path / "whole.opengwasdb", ld_panel)
                        .output_path)


def test_a_block_s_error_leaves_its_pass_s_axes_closed(
    observed_store, ld_panel, tmp_path, monkeypatch
):
    """A block whose read fails raises its own error, and leaves no axis open."""
    openings = _Openings(monkeypatch)
    inspect = complete_module.DenseGridReader.inspect
    calls = [0]

    def failing(reader, *args, **kwargs):
        calls[0] += 1
        if calls[0] == 2:
            raise OSError(5, "the second block's read failed")
        return inspect(reader, *args, **kwargs)

    monkeypatch.setattr(complete_module.DenseGridReader, "inspect", failing)
    with pytest.raises(OSError, match="the second block's read failed"):
        _complete(observed_store, tmp_path / "failed.opengwasdb", ld_panel)
    [(stores, readers, axes, closed, _)] = openings.counts()
    # The failing block opened and closed its axis too.
    assert (stores, readers, calls[0]) == (1, 1, 2) and axes == closed >= 2, (axes, closed)


def test_a_task_of_another_source_is_refused(observed_store, tmp_path):
    """A pass's opening reads its own source alone: a task naming another is refused."""
    opened = complete_module._OpenedSource.open(observed_store)
    task = complete_module._BlockTask(
        tsv_path=tmp_path / "block.tsv", source_path=tmp_path / "other.opengwasdb",
        min_cor=0.0, thresh=0.9, checkpoint_path=tmp_path / "block.npz", placement=None,
        source=opened,
    )
    with pytest.raises(ValueError, match="other.opengwasdb.*opened for"):
        complete_module._make_reader(task)(None, [])


def _unseekable_tabix_handle(table: Path):
    from opengwasdb.completion import ld_panel as panel_module

    native_tabix = panel_module.pysam.TabixFile

    def table_fds() -> set[int]:
        return {
            int(fd.name) for fd in Path("/proc/self/fd").iterdir()
            if fd.is_symlink() and Path(os.readlink(fd)) == table
        }

    def open_then_break_seek(path: str, *, index: str):
        assert Path(os.readlink(path)) == table
        before = table_fds()
        tabix = native_tabix(path, index=index)
        assert tabix.contigs == ["2"]
        [native_fd] = table_fds() - before
        read_end, write_end = os.pipe()
        os.close(write_end)
        try:
            os.dup2(read_end, native_fd)
        finally:
            os.close(read_end)
        return tabix

    return open_then_break_seek


def _record_each_block(panel: Path) -> list[Path]:
    """Each block's ``<block>.provenance.json``, as a real panel keyed on read holds them
    (HGDP+1kGP's `n_individuals`): read by a 0.4.0 completion only. Returns them."""
    records = []
    for table in sorted(panel.glob("EUR/*/*.tsv")):
        record = table.with_suffix(".provenance.json")
        record.write_text(json.dumps({"n_individuals": 771}), encoding="utf-8")
        records.append(record)
    return records


def _resume_through_the_cli(checkpoint: Path) -> None:
    from typer.testing import CliRunner

    from opengwasdb.cli.main import app

    result = CliRunner().invoke(app, ["complete-dense-resume", str(checkpoint)])
    assert result.exit_code == 0, (result.output, result.exception)
    assert "LD panel changed" not in result.output


class TestZeroThreeInventory:
    """A 0.3 completion reads no block's provenance, so its bound inventory, and the version
    its checkpoint records, are what they were before 0.4.0 read them (#558, fix round 2)."""

    def test_a_resume_takes_the_in_progress_marker_the_base_code_wrote(
        self, tmp_path, observed_store, ld_panel, monkeypatch
    ):
        """The marker of a run hard-stopped under the base code: its version is that of the
        panel's inventory without the records, which the base code never listed."""
        base = scan_panel_inputs(ld_panel.resolve(), "EUR").version  # before any record
        assert _record_each_block(ld_panel)
        dst = tmp_path / "resumed.opengwasdb"
        _complete_until_the_crash(monkeypatch, observed_store, dst, ld_panel)
        checkpoint = checkpoint_dir_for(dst)
        (checkpoint / "panel-read-version").write_text(f"bound-inputs-v1:{base}\n")
        monkeypatch.undo()
        _resume_through_the_cli(checkpoint)
        assert dst.exists() and not checkpoint.exists()

    def test_an_edited_record_does_not_invalidate_a_0_3_checkpoint(
        self, tmp_path, observed_store, ld_panel, monkeypatch
    ):
        records = _record_each_block(ld_panel)
        reading = f"bound-inputs-v1:{scan_panel_inputs(ld_panel.resolve(), 'EUR').version}\n"
        dst = tmp_path / "resumed.opengwasdb"
        _complete_until_the_crash(monkeypatch, observed_store, dst, ld_panel)
        checkpoint = checkpoint_dir_for(dst)
        (checkpoint / "panel-read-version").write_text(reading)  # stopped hard, mid-read
        records[0].write_text(json.dumps({"n_individuals": 600}), encoding="utf-8")
        monkeypatch.undo()
        _resume_through_the_cli(checkpoint)
        assert dst.exists() and not checkpoint.exists()


class TestResume:
    def test_cli_complete_dense_and_its_resume_report_the_coverage(
        self, tmp_path, observed_store, ld_panel, monkeypatch
    ):
        """Both completion commands print the coverage the completed release
        carries (#294, #298): the source's, since completion never re-decides it.
        """
        import json

        from typer.testing import CliRunner

        from opengwasdb.cli.main import app

        dst = tmp_path / "cli-completed.opengwasdb"
        runner = CliRunner()
        completed = runner.invoke(
            app,
            [
                "complete-dense", str(observed_store), str(dst),
                "--ld-panel", str(ld_panel), "--min-cor", "0.0",
            ],
        )
        assert completed.exit_code == 0, completed.output
        payload = json.loads(completed.output.strip().splitlines()[-1])
        assert payload["association_coverage"] == "gwas"
        # A 0.3 completion's summary is as it was: no floor, so no key (#565 fix round 2).
        assert "n_below_floor" not in payload
        assert json.loads((dst / "manifest.json").read_text())[
            "association_coverage"
        ] == "gwas"

        # The resume path reports the same field from the release it finished.
        resumed_dst = tmp_path / "cli-resumed.opengwasdb"
        _crash_on_the_second_block(monkeypatch)
        with pytest.raises(RuntimeError, match="simulated crash"):
            complete_dense_store(
                observed_store, resumed_dst, PanelSource(ld_panel, ancestry="EUR"),
                CompletionOptions(min_cor=0.0),
            )
        monkeypatch.undo()

        resumed = runner.invoke(
            app, ["complete-dense-resume", str(checkpoint_dir_for(resumed_dst))]
        )
        assert resumed.exit_code == 0, resumed.output
        resumed_payload = json.loads(resumed.output.strip().splitlines()[-1])
        assert resumed_payload["association_coverage"] == "gwas"
        assert "n_below_floor" not in resumed_payload

    def test_resume_completes_after_simulated_crash(
        self, tmp_path, observed_store, ld_panel, monkeypatch
    ):
        dst = tmp_path / "resumed.opengwasdb"
        _complete_until_the_crash(monkeypatch, observed_store, dst, ld_panel)

        checkpoint_dir = checkpoint_dir_for(dst)
        assert checkpoint_dir.exists()
        assert not dst.exists()
        assert list(dst.parent.glob(f".{dst.name}.tmp*")) == []
        checkpointed = list((checkpoint_dir / "blocks").glob("*.npz"))
        assert len(checkpointed) == 1  # exactly one block finished before the crash
        with np.load(checkpointed[0], allow_pickle=False) as saved:
            assert saved["format"].item() == CHECKPOINT_FORMAT == 5
            # A 0.3 checkpoint counts no target below an observed MAF floor and records
            # none (#565). Since #599 a fill names its block row, and the block's keys are
            # held once: 17 bytes a fill, where a 64-byte ALID made it 77.
            assert set(saved.files) == {
                "format", "block_id", "q_ai", "q_pearson", "q_nimp", "q_nmiss",
                "b_alid", "b_long_at", "b_long_alid",
                "f_local", "f_ai", "f_z", "f_se", "f_r2",
            }
            assert len(saved["b_alid"]) > 0  # the block's keys, once
            assert sum(saved[f].dtype.itemsize for f in (
                "f_local", "f_ai", "f_z", "f_se", "f_r2")) == 17
        # The panel-read marker an older package left, still active.
        legacy = scan_panel_inputs(Path(ld_panel).resolve(), "EUR", legacy=True).legacy_version
        assert legacy is not None
        (checkpoint_dir / "panel-read-version").write_text(legacy + "\n", encoding="utf-8")

        monkeypatch.undo()
        result = resume_dense_completion(checkpoint_dir)
        assert dst.exists()
        assert not checkpoint_dir.exists()
        assert result.n_variants > 0

        assert validate_store(dst).ok

    def test_a_resume_refuses_a_block_checkpoint_an_older_package_wrote(
        self, tmp_path, observed_store, ld_panel, monkeypatch
    ):
        """Before endpoint ownership (ADR 0072) a block filled and counted the
        variant at its end that the next block owns, and its checkpoint says
        nothing of which rule wrote it. Resumed beside the next block's, both
        fills would reach one cell, so the resume refuses the directory,
        naming it and the two ways out, and discards nothing."""
        dst = tmp_path / "resumed.opengwasdb"
        _complete_until_the_crash(monkeypatch, observed_store, dst, ld_panel)
        monkeypatch.undo()

        assert_a_resume_refuses_an_older_checkpoint(dst, resume_dense_completion)


class TestParallel:
    def test_two_workers_matches_serial(
        self, tmp_path, observed_store, ld_panel, caplog, monkeypatch
    ):
        from opengwasdb.encoding import banding

        # Several scan bands make the requested pool meaningful even on this tiny grid.
        monkeypatch.setattr(banding, "DECODED_BAND_BYTES", 2 * 2 * banding.BYTES_PER_CELL)
        caplog.set_level(logging.INFO, logger="opengwasdb.layouts.dense.top_hits")
        caplog.clear()
        serial_dst = tmp_path / "serial.opengwasdb"
        serial = complete_dense_store(
            observed_store, serial_dst, PanelSource(ld_panel, ancestry="EUR"),
            CompletionOptions(min_cor=0.0, n_workers=1),
        )
        parallel_dst = tmp_path / "parallel.opengwasdb"
        parallel = complete_dense_store(
            observed_store, parallel_dst, PanelSource(ld_panel, ancestry="EUR"),
            CompletionOptions(min_cor=0.0, n_workers=2),
        )
        assert parallel.n_variants == serial.n_variants
        assert parallel.n_imputed == serial.n_imputed
        assert parallel.n_missing_off_panel == serial.n_missing_off_panel
        assert parallel.n_missing_imputation_failed == serial.n_missing_imputation_failed
        assert_same_release(serial_dst, parallel_dst)
        top_hits = compare_top_hits(serial_dst, parallel_dst)
        assert top_hits["identical"], top_hits
        assert all(tier["hits"] > 0 for tier in top_hits["tiers"].values())
        assert validate_store(parallel_dst).ok
        plans = [r.message for r in caplog.records if "Top-hit index: scanning" in r.message]
        assert len(plans) == 2
        assert "n_workers=1, 2 rows per band" in plans[0]
        assert "n_workers=2, 2 rows per band" in plans[1]

    def test_a_band_outcome_out_of_place_is_refused(
        self, tmp_path, observed_store, ld_panel, monkeypatch
    ):
        """The parent takes each band's counts and table runs where the pool hands
        them over (#321), so one that names another band is refused, not filed under it."""
        real = complete_module._complete_band

        def mislabelled(plan, band):
            return replace(real(plan, band), band=band + 1)

        monkeypatch.setattr(complete_module, "_complete_band", mislabelled)
        with pytest.raises(RuntimeError, match="band 1 arrived where band 0 belongs"):
            complete_dense_store(
                observed_store, tmp_path / "refused.opengwasdb",
                PanelSource(ld_panel, ancestry="EUR"), CompletionOptions(min_cor=0.0),
            )


# ── the completed-band writer seam ─────────────────────────────────────────
#
# `_write_completed_bands` raises rather than re-filter when a fill shard disagrees
# with the ancestry-match filter. The pipeline can never produce that disagreement,
# so it is driven with a hand-built destination and a fill shard written directly.


class TestCompletedBandWriter:

    def _write_fill_shard(self, shard_dir: Path, records: np.ndarray) -> None:
        with open(fill_shards.fill_shard_path(shard_dir, 0), "wb") as fh:
            records.tofile(fh)

    def _call_writer(
        self,
        tmp_path: Path,
        src: Path,
        n_variants: int,
        on_panel: np.ndarray,
        out_to_src: np.ndarray,
        records: np.ndarray,
        impute_mask: np.ndarray | None,
    ) -> None:
        """Build a staged completed-zarr target, write one fill shard for the
        single band every small store maps to, and run the writer."""
        source = open_store(src)
        encoding = source.manifest.encoding
        src_root = source.arrays(mode="r")
        n_analyses = int(src_root["z"].shape[1])
        dst = tmp_path / "band_writer_target.opengwasdb"
        with OpenGWASDBStore.staging(dst, overwrite=True) as staged:
            effective = complete_module._create_completed_zarr(
                staged,
                n_variants,
                n_analyses,
                on_panel,
                complete_module.DEFAULT_CHUNK_SHAPE,
                complete_module.DEFAULT_DTYPE,
                encoding,
                src_has_eaf=False,
                eaf_reference=None,
            )
            shard_dir = tmp_path / "fill_shards"
            shard_dir.mkdir(exist_ok=True)
            self._write_fill_shard(shard_dir, records)
            complete_module._write_completed_bands(
                staged,
                src_root,
                out_to_src,
                on_panel,
                shard_dir,
                effective,
                n_variants,
                n_analyses,
                encoding,
                encoding,
                impute_mask=impute_mask,
            )


    def test_fill_shard_with_a_masked_out_analysis_raises(
        self, tmp_path, observed_store
    ):
        """A shard record for an analysis the ancestry-match filter excluded
        raises rather than being silently re-filtered at the write.
        """
        n_variants = 3
        on_panel = np.ones(n_variants, dtype=bool)
        out_to_src = np.arange(n_variants, dtype=np.int64)
        records = np.zeros(1, dtype=fill_shards.FILL_RECORD_DTYPE)
        records["row"] = [0]
        records["ai"] = [1]  # analysis 1 is masked out below
        records["z"] = [5.0]
        records["se"] = [0.10]

        with pytest.raises(ValueError, match="ancestry-match filter"):
            self._call_writer(
                tmp_path, observed_store, n_variants, on_panel, out_to_src,
                records, impute_mask=np.array([True, False]),
            )


class TestPanelArtifacts:
    """Which block artifacts the panel loader requires (ADR 0031, spec §13.1).

    Completion consumes eigenvectors only, so a block is loadable when it can
    produce them by either route. Requiring the LD matrix would make
    eigendecomposition-only panels silently empty rather than failing loudly.
    """

    @staticmethod
    def _block(tmp_path: Path, name: str, **kwargs) -> Path:
        write_ld_block(
            tmp_path / "panel" / "EUR" / "1", name,
            [
                ("1:900000:A:G", 0.35, 900_000),
                ("1:950000:A:C", 0.32, 950_000),
                ("1:1000000:A:G", 0.30, 1_000_000),
                ("1:1050000:C:T", 0.40, 1_050_000),
            ],
            **kwargs,
        )
        return tmp_path / "panel" / "EUR" / "1" / f"{name}.tsv"


    def test_guarded_invalid_zip_falls_back_to_matrix(self, tmp_path):
        tsv = self._block(tmp_path, "blk", write_matrix=True, write_npz=True)
        archive = tsv.with_suffix(".ldeig.npz")
        archive.unlink()
        block = load_block(tsv)
        assert block is not None and block.ld_path is not None
        expected_values, expected_vectors = load_ld_eigenvectors(block)
        archive.write_bytes(b"PK\x03\x04")  # a short archive
        with bound_panel_inputs(scan_panel_inputs(tmp_path / "panel", "EUR")):
            block = load_block(tsv)
            assert block is not None and block.ldeig_npz_path == archive
            values, vectors = load_ld_eigenvectors(block)
        np.testing.assert_array_equal(values, expected_values)
        np.testing.assert_array_equal(vectors, expected_vectors)


    @staticmethod
    def _matrix_only(tmp_path: Path, text: str, variants: int = 2):
        """A block with no eigendecomposition whose gzipped LD matrix file is ``text``."""
        block_dir = tmp_path / "panel" / "EUR" / "1"
        snps = [("1:900000:A:G", 0.35, 900_000), ("1:950000:A:C", 0.32, 950_000)]
        write_ld_block(block_dir, "blk", snps[:variants], write_matrix=True, write_npz=False)
        with gzip.open(block_dir / "blk.unphased.vcor1.gz", "wt") as matrix:
            matrix.write(text)
        block = load_block(block_dir / "blk.tsv")
        assert block is not None and block.ld_path is not None and block.ldeig_npz_path is None
        return block

    @pytest.fixture(params=["loadtxt first", "read_csv"])
    def route(self, request, monkeypatch) -> tuple[bool, list[bool]]:
        """Each way `_read_ld_matrix` reads, whichever pandas is installed: `np.loadtxt` first
        (before pandas 3.1), or `read_csv` alone (from 3.1). Returns which, and, per fast read
        tried, whether `np.loadtxt` read the matrix."""
        loadtxt_first = request.param == "loadtxt first"
        monkeypatch.setattr(ld_panel_module, "_loadtxt_reads_faster", lambda _: loadtxt_first)
        fast_reads: list[bool] = []
        loadtxt_matrix = ld_panel_module._loadtxt_matrix

        def recorded(*args, **kwargs):
            full = loadtxt_matrix(*args, **kwargs)
            fast_reads.append(full is not None)
            return full

        monkeypatch.setattr(ld_panel_module, "_loadtxt_matrix", recorded)
        return loadtxt_first, fast_reads

    def test_a_matrix_is_read_as_python_reads_its_numbers(self, tmp_path, route):
        """A matrix-only block's eigensystem is the one of the numbers its file spells,
        whatever pandas' default float parser does, by either read.

        The default parser of pandas 2.2 to 3.0 reads `0.79999999999999989` one ULP low, and
        that alone moves the first component's share of this 2x2 block below 0.9, so a second
        component was kept; 3.1's reads it as Python's `float` does and keeps one.
        """
        cell = "0.79999999999999989"
        block = self._matrix_only(tmp_path, f"1\t{cell}\n{cell}\t1\n")
        def pair(r: float) -> np.ndarray:
            return np.array([[1.0, r], [r, 1.0]])
        spelt = pair(float(cell))
        one_ulp_low = pair(np.nextafter(float(cell), 0.0))
        assert len(ld_pca(spelt, 0.9)[0]) == 1 and len(ld_pca(one_ulp_low, 0.9)[0]) == 2, (
            "the fixture's component count turns on the cell's last bit"
        )

        values, vectors = load_ld_eigenvectors(block, 0.9)

        expected_values, expected_vectors = ld_pca(spelt, 0.9)
        np.testing.assert_array_equal(values, expected_values)
        np.testing.assert_array_equal(vectors, expected_vectors)
        loadtxt_first, fast_reads = route
        assert fast_reads == ([True] if loadtxt_first else []), "np.loadtxt read it"

    @pytest.mark.parametrize(
        ("text", "variants", "read", "fast"),
        [
            pytest.param("1\t0.5\n0.5\t1\n", 2, [[1.0, 0.5], [0.5, 1.0]], True, id="gzip"),
            pytest.param("1\n", 1, [[1.0]], True, id="1x1 stays 2-D"),
            pytest.param("", 2, RuntimeError, False, id="empty file"),
            pytest.param("1\tNA\nNA\t1\n", 2, ValueError, False, id="NA is NaN"),
            pytest.param("1\tnan\nnan\t1\n", 2, ValueError, False, id="nan is NaN"),
            pytest.param("1\t\n0.5\t1\n", 2, ValueError, False, id="blank is NaN"),
            pytest.param("1\t0.5\n0.5\n", 2, ValueError, False, id="short row padded with NaN"),
            pytest.param("1\t0.5\n0.5\t1\t2\n", 2, RuntimeError, False, id="long row refused"),
            pytest.param("1\tx\nx\t1\n", 2, RuntimeError, False, id="non-numeric refused"),
            pytest.param("# LD\n1\t0.5\n0.5\t1\n", 2, RuntimeError, False, id="comment refused"),
            pytest.param('1\t"0.5"\n"0.5"\t1\n', 2, [[1.0, 0.5], [0.5, 1.0]], False, id="quoted"),
        ],
    )
    def test_a_matrix_file_reads_as_it_always_did(
        self, tmp_path, route, text, variants, read, fast
    ):
        """What a matrix file gives is what `read_csv` always gave it (#579): its matrix, a
        `RuntimeError` naming the file it cannot read, or the NaN it reads for a missing
        cell, which the eigendecomposition refuses with `ValueError`. `np.loadtxt` reads only
        what it reads the same way; the rest falls back."""
        block = self._matrix_only(tmp_path, text, variants)
        if isinstance(read, list):
            values, vectors = load_ld_eigenvectors(block, 0.9)
            expected_values, expected_vectors = ld_pca(np.array(read), 0.9)
            np.testing.assert_array_equal(values, expected_values)
            np.testing.assert_array_equal(vectors, expected_vectors)
            assert vectors.ndim == 2
        else:
            match = "Cannot load LD matrix" if read is RuntimeError else "infs or NaNs"
            with pytest.raises(read, match=match):
                load_ld_eigenvectors(block, 0.9)
        loadtxt_first, fast_reads = route
        assert fast_reads == ([fast] if loadtxt_first else []), "which read gave the answer"

    @pytest.mark.parametrize("table", [True, False], ids=["table", "no_table"])
    def test_a_block_with_no_ld_file_is_no_block(self, tmp_path, table):
        """Neither an eigendecomposition nor an LD matrix: a block keyed on read is None, as
        before the native header probe, whether or not its table is there."""
        tsv = self._block(tmp_path, "blk", write_matrix=False, write_npz=False)
        assert tsv.exists() and [path.name for path in tsv.parent.iterdir()] == ["blk.tsv"]
        if not table:
            tsv.unlink()
        assert load_block(tsv) is None

    def test_under_resolved_block_warns_and_returns_stored(self, tmp_path, caplog):
        """A stored component count too small for the requested variance must be
        surfaced — silently returning fewer components degrades imputation with no
        signal (spec §13.1)."""
        tsv = self._block(tmp_path, "blk", write_matrix=False, write_npz=True, npz_k=1)
        block = load_block(tsv)
        with caplog.at_level("WARNING"):
            vals, vecs = load_ld_eigenvectors(block, thresh=0.99)
        assert vecs.shape[1] == 1
        assert "under-resolved" in caplog.text
        assert block.block_id in caplog.text


def test_panel_ids_normalise_to_canonical_alids_in_either_convention():
    """A panel entry in the opposite allele order resolves to the same variant, or
    imputed effect directions would silently invert."""
    assert canonical_panel_alid("chr22:17238320_A_G") == "22:17238320:A:G"
    assert canonical_panel_alid("22:17238320_G_A") == canonical_panel_alid("22:17238320:A:G")
    assert canonical_panel_alid("rs12345") is None
    assert canonical_panel_alid("") is None
    assert snp_position("22:17238320_A_G") == snp_position("22:17238320:A:G") == 17238320
    assert snp_position("rs12345") == -1


# AR(1)-correlated block (rho=0.9): unlike the iid-random matrix _write_ld_block
# uses elsewhere, its leading eigenvectors are smooth basis functions, so a smooth
# z profile projects onto a handful of components and elastic-net can actually
# recover a held-out point. SOURCE_ROWS above never gives ElasticNetCV enough
# signal to fit anything but zero, so proof that a completion produces genuine
# imputed cells needs its own fixture.
_SIGNAL_N = 12
_SIGNAL_MISSING_IDX = 6  # left out of the observed source rows; the imputation target
_SIGNAL_POSITIONS = [100_000 * (i + 1) for i in range(_SIGNAL_N)]
_SIGNAL_Z_TRUE = np.sin(np.linspace(0, 3, _SIGNAL_N)) * 5 + np.arange(_SIGNAL_N) * 0.1


def _write_signal_source(root: Path) -> Path:
    """One analysis, one AR(1) block, every position observed except the target."""
    rows = [SOURCE_HEADER]
    for i, (pos, z) in enumerate(zip(_SIGNAL_POSITIONS, _SIGNAL_Z_TRUE, strict=True)):
        if i == _SIGNAL_MISSING_IDX:
            continue
        rows.append(
            f"a1\tp1\tHeight\tHeight primary\t1\t{pos}\tA\tG\t{z:.6f}\t0.2\trs{i}\tsd"
        )
    path = root / "signal_associations.tsv"
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


def write_signal_panel(root: Path) -> Path:
    """Write the AR(1) eigendecomposition-only panel at `root`.

    One block covering every `_SIGNAL_POSITIONS` variant, with genuine AR(1)
    LD structure so elastic-net can actually recover a held-out position.  A
    plain helper rather than a fixture body so the Indexed Variant Subset
    suite (#266) can build the identical panel without a cross-module fixture
    import.
    """
    snps = [
        (f"1:{pos}:A:G", 0.3, pos) for pos in _SIGNAL_POSITIONS
    ]
    block_dir = root / "EUR" / "1"
    block_dir.mkdir(parents=True, exist_ok=True)
    tsv_lines = ["CHR\tSNP\tOA\tEA\tEAF\tBP"]
    for alid, eaf, bp in snps:
        chrom, _pos, a1, a2 = alid.split(":")
        tsv_lines.append(f"{chrom}\t{alid}\t{a2}\t{a1}\t{eaf}\t{bp}")
    (block_dir / "100000-1200000.tsv").write_text("\n".join(tsv_lines) + "\n")

    idx = np.arange(_SIGNAL_N)
    ld = 0.9 ** np.abs(idx[:, None] - idx[None, :])
    vals, vecs = np.linalg.eigh(ld)
    vals, vecs = vals[::-1], vecs[:, ::-1]
    np.savez_compressed(block_dir / "100000-1200000.ldeig.npz", values=vals, vectors=vecs)
    return root


# ── The declaration and the arrays are two accounts of the same cells ────────
#
# `analyses.tsv` says how many cells an Analysis gained; `data.zarr/imputed`
# holds them. Nothing made the two agree, and the ancestry-match filter made
# them disagree in a way no query would show: the excluded Analysis reads
# observed-only and its metadata claimed otherwise (ADR 0028, ADR 0037 §4).
#
# These use the signal fixtures because the small `completed_store` imputes
# nothing at all -- against it every rule below is vacuously satisfied.


@pytest.fixture(scope="module")
def _imputing_completed_seed(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("dense-completion-imputing")
    observed = root / "signal_obs.opengwasdb"
    build_dense_fixture(
        [_write_signal_source(root)], observed,
        store_id="test", release_id="obs-v1", reference_assembly="GRCh38",
    )
    dst = root / "signal_declared.opengwasdb"
    complete_dense_store(
        observed, dst, PanelSource(write_signal_panel(root / "signal_panel"), ancestry="EUR"),
        CompletionOptions(min_cor=0.0, release_id="comp-signal-v1"),
    )
    assert open_store(dst).arrays(mode="r")["imputed"][:].sum() > 0, (
        "nothing was imputed, so nothing below is under test"
    )
    assert int(read_analyses(dst / "analyses.tsv").rows[0]["completion_n_imputed_total"]) > 0
    return dst


@pytest.fixture
def imputing_completed_store(tmp_path: Path, _imputing_completed_seed: Path) -> Path:
    """A completed store that actually gained cells, and says so (a private copy).

    Not a *valid* store: its source carries EAF with no orientation evidence,
    so `validate_store` objects for an unrelated reason. The tests below
    therefore assert on the presence of their own error rather than on
    `result.ok`, and check it is absent first.
    """
    return copytree(_imputing_completed_seed, tmp_path / "signal_declared.opengwasdb")


def _rewrite_analyses(store: Path, **columns: str) -> None:
    """Overwrite `columns` on the first Analysis row of a store."""
    table = read_analyses(store / "analyses.tsv")
    table.rows[0].update(columns)
    write_analyses(store / "analyses.tsv", table)


def _matching(store: Path, *fragments: str) -> list[str]:
    return [
        e for e in validate_store(store).errors if all(f in e for f in fragments)
    ]


def test_validator_rejects_imputed_cells_declared_but_not_held(imputing_completed_store: Path):
    """A count of imputed cells the arrays do not contain."""
    fragments = ("declares completion_n_imputed_total", "no imputed=1 cell")
    assert not _matching(imputing_completed_store, *fragments)

    arrays = open_store(imputing_completed_store).arrays(mode="a")
    band = arrays["imputed"][:, :]
    band[:, 0] = 0
    arrays["imputed"][:, :] = band

    assert _matching(imputing_completed_store, *fragments)


def test_the_exact_rule_alone_fails_a_total_that_is_not_the_masks(
    imputing_completed_store: Path,
):
    """Run on its own (`rules=`), `completion.imputed_total` fails a total one
    above what the mask holds (#362): it needs no other rule to catch the
    difference."""
    imputed = open_store(imputing_completed_store).arrays(mode="r")["imputed"][:, 0]
    masked = int((imputed == 1).sum())
    assert masked >= 1  # fixture first: the Analysis holds imputed cells
    rule = {"completion.imputed_total"}
    clean = validate_store(imputing_completed_store, rules=rule)
    assert clean.failed() == set(), clean.errors

    _rewrite_analyses(imputing_completed_store, completion_n_imputed_total=str(masked + 1))

    result = validate_store(imputing_completed_store, rules=rule)
    assert result.failed() == rule
    (message,) = result.of("completion.imputed_total")
    assert f"declares completion_n_imputed_total={masked + 1}" in str(message)
    assert f"marks {masked} imputed=1 cell(s)" in str(message)
    assert "1 more than" in str(message)


def test_a_completed_release_without_a_total_column_fails_once(
    imputing_completed_store: Path,
):
    """A total the table does not carry is a total nobody declared, not a zero: validation
    says so, once (#362)."""
    from opengwasdb.store_reader.analyses import AnalysesTable

    column = "completion_n_imputed_total"
    before = validate_store(imputing_completed_store).failed()  # the fixture's own failures
    table = read_analyses(imputing_completed_store / "analyses.tsv")
    kept = tuple(f for f in table.fieldnames if f != column)
    write_analyses(
        imputing_completed_store / "analyses.tsv",
        AnalysesTable(kept, tuple({k: row[k] for k in kept} for row in table.rows)),
    )

    result = validate_store(imputing_completed_store)

    named = [e for e in result.errors if f"missing {column} " in e]
    assert result.failed() - before == {"completion.n_missing_column"}, result.errors
    assert len(named) == 1, result.errors


def test_a_missing_total_is_not_excused_by_a_source_se_loss_elsewhere(completed_store: Path):
    """The Dense missing total is exactly the off-panel cells held: a1's recorded SE loss of
    one cannot hide a2's one off-panel missing cell going undeclared (#362)."""
    table = read_analyses(completed_store / "analyses.tsv")
    assert table.rows[1]["completion_n_missing_total"] == "1"  # fixture first
    table.rows[1]["completion_n_missing_total"] = "0"
    table.rows[1]["n_missing_se_out_of_range"] = "1"
    write_analyses(completed_store / "analyses.tsv", table)

    result = validate_store(completed_store, rules={"completion.missing_total"})

    assert result.failed() == {"completion.missing_total"}


def test_validator_rejects_a_completion_count_without_a_completion(
    imputing_completed_store: Path,
):
    """`completed_against` blank and a nonzero count: not completed, yet counted.

    Read from `analyses.tsv` alone, so it holds for Ragged and Hybrid too,
    where there is no dense `imputed` matrix to compare against.
    """
    assert not _matching(imputing_completed_store, "completed_against is blank")

    _rewrite_analyses(imputing_completed_store, completed_against="")

    assert _matching(imputing_completed_store, "completed_against is blank")


# ── a variant two LD blocks hold (ADR 0072) ────────────────────────────────

#: What each stubbed block imputes for every candidate, by its size: the two
#: fills the review found completion storing one of.
_FILL_BY_BLOCK_SIZE = {5: 2.949039, 4: 2.949039, 3: 1.767842}

#: chr1 cut at 1,050,000, which both blocks hold, as the panels completion
#: reads hold each shared endpoint (their blocks were cut with an inclusive end).
_ENDING_AT = [
    ("1:900000:A:G", 0.35, 900_000),
    ("1:950000:A:C", 0.32, 950_000),
    ("1:1000000:A:G", 0.30, 1_000_000),
    ("1:1050000:C:T", 0.40, 1_050_000),
]
_STARTING_AT = [
    ("1:1050000:C:T", 0.40, 1_050_000),
    ("1:1100000:A:C", 0.45, 1_100_000),
    ("1:1200000:A:G", 0.30, 1_200_000),
]


def _stub_fits(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every block's fit pass and impute each candidate its block's value."""
    from opengwasdb.completion import block

    def fit(z_dense, eigenvectors, eigenvalues, *, min_cor):
        return np.full(len(z_dense), _FILL_BY_BLOCK_SIZE[len(z_dense)]), 0.9

    monkeypatch.setattr(block, "impute_z_block", fit)


def _boundary_panel(root: Path, ending: str, starting: str) -> Path:
    write_ld_block(root / "EUR" / "1", ending, _ENDING_AT, seed=0)
    write_ld_block(root / "EUR" / "1", starting, _STARTING_AT, seed=1)
    return root


def _cell(store: Path, alid: str, analysis: int) -> tuple[float, int]:
    """One cell's decoded z and imputed flag."""
    axis = VariantAxis(store)
    try:
        row = axis.by_alid(parse_canonical_alid(alid)).variant_index
    finally:
        axis.close()
    opened = open_store(store)
    root = opened.arrays(mode="r")
    z = DenseZPlane.open(root, opened.manifest.encoding).rows(np.array([row]))[0, analysis]
    return float(z), int(root["imputed"][row, analysis])


def _quality(store: Path) -> dict[tuple[int, str], tuple[int, int]]:
    """`completion_quality`'s (n_imputed, n_missing), by (Analysis, block)."""
    import sqlite3

    with sqlite3.connect(str(store / "index.sqlite")) as conn:
        return {
            (int(a), str(b)): (int(i), int(m))
            for a, b, i, m in conn.execute(
                "SELECT analysis_index, block_id, n_imputed, n_missing FROM completion_quality"
            )
        }


def test_a_shared_endpoint_is_filled_by_the_block_that_starts_there_and_counted_once(
    tmp_path: Path, observed_store: Path, monkeypatch: pytest.MonkeyPatch
):
    """Blocks are half-open (ADR 0072): 1,050,000 belongs to the block that
    starts there, which alone fills it. The block that ends there neither
    fills nor counts it, so a1's one imputed cell is counted once."""
    _stub_fits(monkeypatch)
    panel = _boundary_panel(tmp_path / "panel", "900000-1050000", "1050000-1200000")
    dst = tmp_path / "comp.opengwasdb"
    # Fixture first: a1 is missing at the endpoint, and each block can fill it.
    assert "1:1050000:C:T" not in {v.alid for v in VariantAxis(observed_store).all()}
    assert {len(_ENDING_AT), len(_STARTING_AT)} <= set(_FILL_BY_BLOCK_SIZE)

    result = complete_dense_store(
        observed_store, dst, PanelSource(panel, ancestry="EUR"),
        CompletionOptions(min_cor=0.0, release_id="comp-v1"),
    )

    z, imputed = _cell(dst, "1:1050000:C:T", 0)
    assert imputed == 1
    assert z == pytest.approx(_FILL_BY_BLOCK_SIZE[len(_STARTING_AT)], abs=1e-3)
    imputed_by_block = {b: i for (a, b), (i, _missing) in _quality(dst).items() if a == 0}
    assert imputed_by_block == {"1/900000-1050000": 0, "1/1050000-1200000": 1}
    assert result.n_imputed == 1
    a1 = next(r for r in read_analyses(dst / "analyses.tsv").rows if r["analysis_id"] == "a1")
    assert a1["completion_n_imputed_total"] == "1"


#: An indel at the shared endpoint that the panel declares no reference for, in both
#: blocks: no ALID names it (ADR 0079), so it is never a cell of the Store.
_UNNAMED_AT_END = ("1:1050000:A:AT", 0.2, 1_050_000)


def test_a_panel_row_no_alid_names_is_counted_by_no_block(
    tmp_path: Path, observed_store: Path, monkeypatch: pytest.MonkeyPatch
):
    """`completion_quality` counts only cells the Store holds (the owner's ruling of 11
    Nov 2026, ADR 0039). An unnamed indel at the shared endpoint is in both blocks, and
    ceding by ALID cannot reach it, so each block once counted it missing. Neither does
    now: the counts are those of the same completion without it, and each quality row
    counts exactly the cells its block owns, the named endpoint left to the block that
    starts there (ADR 0072)."""
    from completion_counts import assert_dense_counts_are_cells

    _stub_fits(monkeypatch)
    plain = _boundary_panel(tmp_path / "plain", "900000-1050000", "1050000-1200000")
    unnamed = tmp_path / "unnamed"
    write_ld_block(unnamed / "EUR" / "1", "900000-1050000", [*_ENDING_AT, _UNNAMED_AT_END])
    write_ld_block(
        unnamed / "EUR" / "1", "1050000-1200000", [_UNNAMED_AT_END, *_STARTING_AT], seed=1
    )
    counts = {}
    for name, panel in (("plain", plain), ("unnamed", unnamed)):
        dst = tmp_path / f"{name}.opengwasdb"
        complete_dense_store(
            observed_store, dst, PanelSource(panel),
            CompletionOptions(min_cor=0.0, release_id="comp-v1"),
        )
        counts[name] = _quality(dst)
        assert_dense_counts_are_cells(dst, panel)
        record = open_store(dst).manifest.provenance["completion"]
        unplaced = record["panel_indels"]["unplaced"]["no_reference"]
        assert unplaced == (2 if name == "unnamed" else 0), (name, record["panel_indels"])

    assert counts["plain"], "the completion records no quality row"
    assert counts["unnamed"] == counts["plain"]


def _completion_record(store: Path) -> dict:
    return open_store(store).manifest.provenance["completion"]


class TestLdPanelIdentity:
    """A completion records the panel it read, not a constant (#327), and a resume against
    another panel, even one table of it edited, is refused by the panel's digest."""

    def test_a_resume_against_an_edited_table_with_no_matrix_refuses(
        self, tmp_path, observed_store, ld_panel, monkeypatch
    ):
        def complete(dst, panel, name=None):
            return complete_dense_store(
                observed_store, dst, PanelSource(panel, ancestry="EUR", name=name),
                CompletionOptions(min_cor=0.0),
            ).output_path

        interrupt = checks.interrupting(complete, complete_module, monkeypatch)
        checks.check_a_resume_against_an_edited_table_with_no_matrix_refuses(
            interrupt, resume_dense_completion, tmp_path, ld_panel
        )

    def test_the_cli_refuses_a_blank_panel_name(self, tmp_path, observed_store, ld_panel):
        from typer.testing import CliRunner

        from opengwasdb.cli.main import app

        refused = CliRunner().invoke(
            app,
            ["complete-dense", str(observed_store), str(tmp_path / "x.opengwasdb"),
             "--ld-panel", str(ld_panel), "--ld-panel-id", " "],
        )
        assert refused.exit_code == 2
        assert "empty" in refused.output
        assert not (tmp_path / "x.opengwasdb").exists()


class TestLdPanelProvenanceRule:
    """`completion.ld_panel` and `completion.ld_panel_unrecorded` (spec §20.0)."""

    @staticmethod
    def _rewrite(store: Path, change) -> None:
        path = store / "manifest.json"
        manifest = json.loads(path.read_text())
        change(manifest["provenance"]["completion"])
        path.write_text(json.dumps(manifest))

    @staticmethod
    def _said(store: Path, rule: str) -> dict[str, list[str]]:
        result = validate_store(store)
        return {
            "errors": [e for e in result.errors if rule in e or "ld_panel" in e],
            "warnings": [w for w in result.warnings if "ld_panel" in w],
        }


    def test_a_missing_field_is_an_error(self, completed_store):
        self._rewrite(completed_store, lambda c: c.pop("ld_panel_digest"))
        said = self._said(completed_store, "completion.ld_panel")
        assert any("records no ld_panel_digest" in e for e in said["errors"]), said

    def test_an_id_its_digest_does_not_derive_is_an_error(self, completed_store):
        assert _completion_record(completed_store)["ld_panel_id_source"] == "digest"
        self._rewrite(completed_store, lambda c: c.update(ld_panel_id="sha256:0123456789abcdef"))
        said = self._said(completed_store, "completion.ld_panel")
        assert any("is not the id its digest derives" in e for e in said["errors"]), said

    def test_a_completion_written_before_the_fields_is_a_warning_only(self, completed_store):
        """What a completion before #327 records: `ld_panel_id` alone, the constant."""

        def as_before(completion):
            for key in [k for k in completion if k.startswith("ld_panel_")]:
                del completion[key]
            completion["ld_panel_id"] = "eur-hg38-gpm"

        self._rewrite(completed_store, as_before)
        result = validate_store(completed_store)
        assert any("none of the LD panel fields" in w for w in result.warnings), result.warnings
        assert not [e for e in result.errors if "ld_panel" in e], result.errors
