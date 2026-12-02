"""Integration tests for Dense reference completion (ADR 0022, ADR 0023)."""

from __future__ import annotations

import gzip
import json
import logging
import os
import random
import re
import struct
from pathlib import Path
from shutil import copytree
from zipfile import ZipFile

import numpy as np
import panel_identity_checks as checks
import pytest
from completion_counts import declared_and_masked
from completion_releases import assert_same_release
from dense_sources import build_dense_fixture, write_dense_manifest
from format_0_2_3 import follow_stamp
from ld_blocks import compress_indel_reference, write_ld_block

from benchmarks.compare_top_hits import compare_top_hits
from opengwasdb.admission import NotAdmitted
from opengwasdb.completion import fill_shards
from opengwasdb.completion.checkpoint import checkpoint_dir_for, start_checkpoint
from opengwasdb.completion.ld_panel import (
    BlockPlacement,
    LdPanelNotFoundError,
    PanelSource,
    SharedEndpoint,
    canonical_panel_alid,
    list_all_blocks,
    load_block,
    load_ld_eigenvectors,
    shared_endpoints,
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
from opengwasdb.query import query_store
from opengwasdb.store.arrays import compressor, create_array
from opengwasdb.store.open import OpenGWASDBStore, open_store
from opengwasdb.store_reader.alid import parse_canonical_alid
from opengwasdb.store_reader.analyses import read_analyses
from opengwasdb.store_reader.associations import Cells, InvalidAssociations
from opengwasdb.store_reader.encoding.plan import Z_MISSING, StoreEncoding
from opengwasdb.store_reader.encoding.planes import DenseSePlane, DenseZPlane
from opengwasdb.store_reader.layout import ArrayRole
from opengwasdb.validation.validate import validate_store
from opengwasdb.variants.axis import VariantAxis


def assert_a_resume_refuses_an_older_checkpoint(dst: Path, resume) -> None:
    """Rewrite the one block checkpoint an interrupted completion of ``dst``
    left without its format mark, as a package before endpoint ownership wrote
    every one, and require ``resume`` to refuse it, naming the directory and
    both ways out, and discarding nothing."""
    checkpoint_dir = checkpoint_dir_for(dst)
    (written,) = (checkpoint_dir / "blocks").glob("*.npz")
    with np.load(written, allow_pickle=False) as checkpoint:
        arrays = {name: checkpoint[name] for name in checkpoint.files if name != "format"}
    with open(written, "wb") as fh:
        np.savez(fh, **arrays)
    with np.load(written, allow_pickle=False) as rewritten:
        assert "format" not in rewritten.files and "f_alid" in rewritten.files

    with pytest.raises(
        ValueError, match=rf"{re.escape(str(checkpoint_dir))}.*delete it.*--overwrite"
    ):
        resume(checkpoint_dir)
    assert written.exists() and not dst.exists()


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


def _assert_stores_identical(dst_a: Path, dst_b: Path) -> None:
    """Assert two completed stores hold byte-identical z/se/imputed arrays.

    The parity guarantee for completion is stronger than matching cell counts:
    the imputed z/se *values* (and the imputed/on_panel masks) must match too.
    z/se are stored float16, so exact equality (NaN-aware) is the right check.
    """
    root_a = open_store(dst_a).arrays(mode="r")
    root_b = open_store(dst_b).arrays(mode="r")
    for name in ("z", "se"):
        arr_a = root_a[name][:]
        arr_b = root_b[name][:]
        assert arr_a.shape == arr_b.shape, f"{name} shape differs"
        assert np.array_equal(arr_a, arr_b, equal_nan=True), f"{name} values differ"
    for name in ("imputed", "on_panel"):
        assert np.array_equal(root_a[name][:], root_b[name][:]), f"{name} mask differs"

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
    def test_creates_store_directory(self, completed_store):
        assert completed_store.exists()
        assert (completed_store / "manifest.json").exists()
        assert (completed_store / "variants.tsv.gz").exists()
        assert (completed_store / "index.sqlite").exists()

    def test_no_leftover_checkpoint_or_work_dir(self, tmp_path, completed_store):
        assert not (tmp_path / f".{completed_store.name}.checkpoint").exists()
        # Work directories are unique per invocation (`.{name}.tmp.{pid}.{token}`),
        # so assert none remain rather than checking one fixed name.
        assert list(tmp_path.glob(f".{completed_store.name}.tmp*")) == []

    def test_manifest_completion_state(self, completed_store):
        import json
        m = json.loads((completed_store / "manifest.json").read_text())
        assert m["completion_state"] == "reference_completed"
        assert "completion" in m["provenance"]

    def test_completion_keeps_its_source_association_coverage(
        self, completed_store, observed_store
    ):
        import json
        source = json.loads((observed_store / "manifest.json").read_text())
        completed = json.loads((completed_store / "manifest.json").read_text())
        # A completion writes imputed cells into its source's matrix; it does
        # not change how much of the source's association set the release
        # retains, so the coverage is the source's, not re-decided (#298).
        assert source["association_coverage"] == "gwas"
        assert completed["association_coverage"] == source["association_coverage"]

    def test_variant_table_larger_than_source(self, completed_store, observed_store):
        from opengwasdb.variants.axis import VariantAxis
        obs_ax = VariantAxis(observed_store)
        comp_ax = VariantAxis(completed_store)
        # +2 (chr1 new panel SNP, off-panel chr1:1200000 already in source) +2 (chr2 new panel SNPs)
        assert comp_ax.n_variants == obs_ax.n_variants + 3
        obs_ax.close()
        comp_ax.close()

    def test_imputed_and_on_panel_arrays_present(self, completed_store):
        root = open_store(completed_store).arrays(mode="r")
        assert "imputed" in root
        assert "on_panel" in root
        assert root["imputed"].shape == root["z"].shape
        assert root["on_panel"].shape[0] == root["z"].shape[0]

    def test_off_panel_variant_never_imputed(self, completed_store):
        root = open_store(completed_store).arrays(mode="r")
        on_panel = root["on_panel"][:]
        imputed = root["imputed"][:]
        assert not np.any(imputed[on_panel == 0, :] == 1)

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

    def test_completion_quality_table_exists(self, completed_store):
        import sqlite3
        conn = sqlite3.connect(str(completed_store / "index.sqlite"))
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        conn.close()
        assert "completion_quality" in tables

    def test_analyses_tsv_carries_forward_analysis_label_with_no_phenotype_columns(
        self, completed_store
    ):
        # ADR 0034/issue #68: completion must carry the unified schema
        # forward (no phenotype_id/phenotype_label), refreshing only the
        # completion-rollup and Top-Hit Count columns.
        from opengwasdb.store_reader.analyses import read_analyses

        table = read_analyses(completed_store / "analyses.tsv")
        assert "phenotype_id" not in table.fieldnames
        assert "phenotype_label" not in table.fieldnames
        rows = {r["analysis_id"]: r for r in table.rows}
        assert rows["a1"]["analysis_label"] == "Height primary"
        assert rows["a2"]["analysis_label"] == "Disease primary"

    def test_analyses_tsv_has_completion_n_missing_total(self, completed_store):
        from opengwasdb.store_reader.analyses import read_analyses

        rows = {
            r["analysis_id"]: int(r["completion_n_missing_total"])
            for r in read_analyses(completed_store / "analyses.tsv").rows
        }
        # a1 observed the off-panel chr1:1200000 variant; a2 never did.
        assert rows["a1"] == 0
        assert rows["a2"] == 1

    def test_analyses_tsv_hit_counts_match_the_completed_stores_own_index(self, completed_store):
        # Completion changes z/se via imputation, so persisted Top-Hit Counts
        # (ADR 0032) must reflect *this* store's post-completion top-hit
        # index, not be carried forward (or double-counted) from the
        # pre-completion source's counts.
        from opengwasdb.store_reader.analyses import read_analyses
        from opengwasdb.top_hits import read_top_hit_counts

        rows = sorted(
            read_analyses(completed_store / "analyses.tsv").rows,
            key=lambda r: int(r["analysis_index"]),
        )
        expected = read_top_hit_counts(completed_store, len(rows))
        for column, values in expected.items():
            assert [int(r[column]) for r in rows] == values

    def test_completion_overwrites_stale_pre_completion_counts(
        self, tmp_path, observed_store, ld_panel
    ):
        """A source analyses.tsv carrying obviously stale pre-completion
        counts must not survive into the completed store, and must not be
        added onto -- completion recomputes each Top-Hit Count from the
        completed store's own top-hit index (ADR 0032), which is the mirror
        of the Ragged overwrite test for the same seam."""
        from opengwasdb.top_hits import read_top_hit_counts

        analyses_path = observed_store / "analyses.tsv"
        table = read_analyses(analyses_path)
        stale_rows = [
            {**row, "n_hits_5e8": "999", "n_hits_5e6": "999", "n_hits_5e4": "999"}
            for row in table.rows
        ]
        write_analyses(
            analyses_path, type(table)(fieldnames=table.fieldnames, rows=tuple(stale_rows))
        )

        dst = tmp_path / "comp_stale.opengwasdb"
        complete_dense_store(
            observed_store, dst, PanelSource(ld_panel, ancestry="EUR"),
            CompletionOptions(min_cor=0.0, release_id="comp-stale"),
        )

        dst_rows = sorted(
            read_analyses(dst / "analyses.tsv").rows,
            key=lambda r: int(r["analysis_index"]),
        )
        expected = read_top_hit_counts(dst, len(dst_rows))
        # 999 is absent (not retained) AND the values equal a fresh
        # recomputation (not 999 + fresh, which retention would produce).
        for column in ("n_hits_5e8", "n_hits_5e6", "n_hits_5e4"):
            assert [r[column] for r in dst_rows] != ["999"] * len(dst_rows)
            assert [int(r[column]) for r in dst_rows] == expected[column]

    def test_overwrite_raises_without_flag(
        self, tmp_path, observed_store, ld_panel, completed_store
    ):
        with pytest.raises(FileExistsError):
            complete_dense_store(
                observed_store, completed_store, PanelSource(ld_panel),
                CompletionOptions(min_cor=0.0),
            )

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

    def test_stray_file_fails_validation(self, completed_store):
        # Issue #80: the closed-envelope check applies to Reference-Completed
        # releases too -- Reference Completion adds no new top-level entry,
        # so the same allowed set governs both Observed-Only and
        # Reference-Completed Dense releases.
        (completed_store / "traits.tsv.gz").write_bytes(b"stray")

        result = validate_store(completed_store)

        assert not result.ok
        assert any(
            "unexpected store entry" in error and "traits.tsv.gz" in error
            for error in result.errors
        )


class TestValidation:
    def test_valid_completed_store_passes(self, completed_store):
        result = validate_store(completed_store)
        assert result.ok, result.errors

    def test_a_completed_manifest_records_the_chunk_shape_the_arrays_have(
        self, tmp_path, source_path, ld_panel
    ):
        """Completion writes the grid at the default chunk, not at the source's
        build-wide hint, so its manifest must record what it wrote.

        Before #245 it inherited the source's `provenance.dense.chunk_shape`, so
        a completed release whose source used a different hint described arrays
        it did not hold -- the silent failure class the recorded-layout rule
        now catches.
        """
        import json

        from dense_sources import build_dense_fixture

        observed = tmp_path / "obs-small-chunk.opengwasdb"
        build_dense_fixture(
        [source_path],
            observed,
            store_id="test",
            release_id="obs-small",
            reference_assembly="GRCh38",
            chunk_shape=(2, 2),
        )
        source_manifest = json.loads((observed / "manifest.json").read_text())
        assert source_manifest["provenance"]["dense"]["chunk_shape"] == [2, 2]

        completed = tmp_path / "comp-small-chunk.opengwasdb"
        complete_dense_store(
            observed, completed, PanelSource(ld_panel, ancestry="EUR"),
            CompletionOptions(min_cor=0.0),
        )
        manifest = json.loads((completed / "manifest.json").read_text())
        root = open_store(completed).arrays(mode="r")

        assert manifest["provenance"]["dense"]["chunk_shape"] == list(root["z"].chunks)
        assert validate_store(completed).ok

    def test_observed_store_still_passes(self, observed_store):
        result = validate_store(observed_store)
        assert result.ok, result.errors

    def test_corrupt_off_panel_imputed_fails(self, completed_store):
        root = open_store(completed_store).arrays(mode="r+")
        on_panel = root["on_panel"][:]
        off_panel_rows = np.where(on_panel == 0)[0]
        assert len(off_panel_rows) > 0
        imputed = root["imputed"][:]
        imputed[off_panel_rows[0], 0] = 1
        root["imputed"][:] = imputed
        result = validate_store(completed_store)
        assert not result.ok
        assert any(
            "off-panel (on_panel=0) rows have imputed=1 cells" in e for e in result.errors
        ), result.errors

    def test_corrupt_imputed_binary_value_fails(self, completed_store):
        # The 0/1 imputed mask is a flag, not a bitmap: a 2 in it means the
        # store cannot tell observed from imputed and must be refused even
        # though the cell it sits in is otherwise well-formed.
        root = open_store(completed_store).arrays(mode="r+")
        on_panel = root["on_panel"][:]
        on_panel_rows = np.where(on_panel == 1)[0]
        assert len(on_panel_rows) > 0
        r = int(on_panel_rows[0])
        imputed = root["imputed"][:]
        zero_cols = np.where(imputed[r] == 0)[0]
        assert len(zero_cols) > 0  # the fixture must have a cell to corrupt
        imputed[r, int(zero_cols[0])] = 2
        root["imputed"][:] = imputed

        result = validate_store(completed_store)

        assert not result.ok
        assert any(
            "imputed contains values other than 0 and 1" in e for e in result.errors
        ), result.errors

    def test_corrupt_imputed_nan_se_fails(self, completed_store):
        # An imputed=1 cell whose se is NaN must be caught by the streamed
        # finite-check band pass (issue 045): imputed cells are complete, and a
        # NaN standard error there is a plausible-looking hole. On-panel so the
        # finite check is isolated from the off-panel-never-imputed check.
        root = open_store(completed_store).arrays(mode="r+")
        on_panel = root["on_panel"][:]
        on_panel_rows = np.where(on_panel == 1)[0]
        assert len(on_panel_rows) > 0
        r, c = int(on_panel_rows[0]), 0
        imputed = root["imputed"][:]
        imputed[r, c] = 1
        root["imputed"][:] = imputed
        se = root["se"][:]
        se[r, c] = float("nan")
        root["se"][:] = se

        result = validate_store(completed_store)

        assert not result.ok
        assert any(
            "imputed=1 cells have NaN se values" in e for e in result.errors
        ), result.errors

    def test_an_imputed_cell_with_an_infinite_se_is_warned_not_failed(self, completed_store):
        # An infinite value is a value (spec §15, ADR 0070): an imputed cell with a
        # present Z and SE = +inf is a valid imputed association, so the band pass
        # warns about the infinity (#337) instead of reading it as a missing SE.
        # The fixture imputed nothing, so one present on-panel cell is flagged, as
        # `test_corrupt_imputed_nan_se_fails` does; the completion-count rules that
        # flag disagrees with are not what this test is about. Stamped 0.2.2: from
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

    def test_corrupt_eaf_reference_length_fails(self, completed_store):
        # issue #113's shape for a Reference-Completed release with no plane:
        # every imputed cell reads eaf_reference, so a short one hands some
        # cells a neighbouring variant's panel frequency. Rewrite the array
        # (not just resize it, which would leave an over-wide chunk and trip
        # the chunking rule first).
        root = open_store(completed_store).arrays(mode="a")
        n = root["eaf_reference"].shape[0]
        assert n > 1  # the fixture really has a per-variant reference to shrink
        values = root["eaf_reference"][: n - 1]
        dtype = root["eaf_reference"].dtype
        del root["eaf_reference"]
        create_array(
            root,
            "eaf_reference",
            ArrayRole.PER_VARIANT,
            data=np.asarray(values, dtype=dtype),
            compressor=compressor(),
            inner_chunk=(1,),
        )

        result = validate_store(completed_store)

        assert not result.ok
        assert any(
            "eaf_reference has" in e and "entries but the variant axis" in e
            for e in result.errors
        ), result.errors

    def test_corrupt_imputed_nan_z_fails(self, completed_store):
        # An imputed=1 cell whose z is NaN must be caught by the streamed
        # finite-check band pass (issue 045), not just a full-matrix load. Mark
        # an on-panel cell imputed with a NaN z (on-panel so it isolates the
        # finite check from the off-panel-never-imputed check).
        root = open_store(completed_store).arrays(mode="r+")
        on_panel = root["on_panel"][:]
        on_panel_rows = np.where(on_panel == 1)[0]
        assert len(on_panel_rows) > 0
        r, c = int(on_panel_rows[0]), 0
        imputed = root["imputed"][:]
        imputed[r, c] = 1
        root["imputed"][:] = imputed
        # "Missing" is whatever this store's declared encoding marks it with
        # (spec §15) -- NaN for a float plane, the reserved sentinel for a
        # fixed-point one -- so write it through the codec rather than assuming.
        from opengwasdb.encoding import StoreCodec

        codec = StoreCodec(open_store(completed_store).manifest.encoding)
        z = root["z"][:]
        z[r, c] = codec.encode_z(np.array([np.nan]))[0]
        root["z"][:] = z
        result = validate_store(completed_store)
        assert not result.ok
        assert any("missing z" in e for e in result.errors), result.errors

    def test_corrupt_top_hit_imputed_index_fails(self, completed_store):
        from opengwasdb.store_reader.top_hits import threshold_key

        root = open_store(completed_store).arrays(mode="r+")
        group = root[f"top_hits/{threshold_key(5e-4)}"]
        assert "imputed" in group
        values = group["imputed"][:]
        assert len(values) > 0
        values[0] = 1 - values[0]
        group["imputed"][:] = values

        result = validate_store(completed_store)
        assert not result.ok
        assert any("imputed value inconsistent" in e for e in result.errors), result.errors


class TestSourceFidelity:
    """validate_store(source=...) cross-checks store values against the source.

    The observed store is same-assembly (GRCh38 in, GRCh38 store), so the join
    goes through the canonical-ALID path with no liftover — no bcftools needed.
    """

    def test_fidelity_passes_against_source(self, observed_store, source_path):
        result = validate_store(observed_store, source=write_dense_manifest(source_path))
        assert result.ok, result.errors

    def test_fidelity_detects_sign_flip(self, observed_store, source_path):
        # Flip the sign of one observed, below-threshold cell: internal validation
        # still passes (|z| and the top-hit index are untouched), so only the
        # source-fidelity check can catch it.
        res = query_store(observed_store).lookup(["1:1000000:A:G"], ["a1"])
        assert len(res["z"]) == 1
        row, col = int(res["variant_index"][0]), int(res["analysis_index"][0])

        root = open_store(observed_store).arrays(mode="r+")
        z = root["z"][:]
        z[row, col] = -z[row, col]
        root["z"][:] = z

        assert validate_store(observed_store).ok  # internal checks still pass
        result = validate_store(observed_store, source=write_dense_manifest(source_path))
        assert not result.ok
        assert any("source-fidelity" in e for e in result.errors), result.errors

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
        # The five a1 cells are all below every top-hit cutoff, so nulling them
        # leaves internal validation green and the fidelity check reachable --
        # the silent "dropped associations" failure only the check can see.
        cells = [
            ("1:900000:A:G", 1.0, 0.15), ("1:950000:A:C", 1.8, 0.15),
            ("1:1000000:A:G", 2.0, 0.15), ("1:1100000:A:C", 3.0, 0.20),
            ("1:1200000:A:G", 1.5, 0.30),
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
        assert len(row_by_alid) == 5  # fixture sanity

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
            "source-fidelity: matched 5 source associations but the store held no "
            "finite value at any of those cells (possible dropped associations)" in e
            for e in result.errors
        ), result.errors


class TestQuery:
    def test_analysis_a1_includes_imputed_by_default(self, completed_store):
        q = query_store(completed_store)
        result = q.analysis("a1")
        assert "association_status" in result
        statuses = set(result["association_status"].tolist())
        assert "observed" in statuses
        q.close()

    def test_analysis_observed_only_excludes_imputed(self, completed_store):
        q = query_store(completed_store)
        all_result = q.analysis("a1")
        obs_result = q.analysis("a1", observed_only=True)
        assert len(obs_result["z"]) <= len(all_result["z"])
        assert "imputed" not in set(obs_result["association_status"].tolist())
        q.close()

    def test_association_status_field_always_present(self, completed_store):
        q = query_store(completed_store)
        result = q.analysis("a1")
        assert len(result["association_status"]) == len(result["z"])
        q.close()

    def test_observed_store_has_status_observed_only(self, observed_store):
        q = query_store(observed_store)
        result = q.analysis("a1")
        assert set(result["association_status"].tolist()).issubset({"observed"})
        q.close()

    def test_top_hits_observed_only(self, completed_store):
        q = query_store(completed_store)
        # the loosest stored tier: a Dense release answers a stored tier only (#483)
        # (this fixture holds no imputed hit at a stored tier; the golden fixtures do)
        result = q.top_hits(threshold=5e-4, observed_only=True)
        assert len(result["z"]) and "imputed" not in set(result["association_status"].tolist())
        q.close()

    def test_analysis_top_hits_match_global_subset_and_use_indexed_status(self, completed_store):
        q = query_store(completed_store)
        global_result = q.top_hits(threshold=5e-4)
        expected = global_result["analysis_index"] == 0

        def fail_imputed_pairs(*_args: object) -> None:
            raise AssertionError("selected top hits must use indexed imputed flags")

        q._grid.inspect = fail_imputed_pairs
        selected = q.top_hits(analysis_id="a1", threshold=5e-4)
        observed = q.top_hits(analysis_id="a1", threshold=5e-4, observed_only=True)

        for name in ("variant_index", "analysis_index", "z", "se", "association_status"):
            np.testing.assert_array_equal(selected[name], global_result[name][expected])
        assert "imputed" not in set(observed["association_status"].tolist())
        q.close()

    def test_top_hit_index_stores_imputed_flags(self, completed_store):
        from opengwasdb.store_reader.top_hits import threshold_key

        root = open_store(completed_store).arrays(mode="r")
        group = root[f"top_hits/{threshold_key(5e-4)}"]
        assert "imputed" in group

        rows = group["variant_index"][:].astype(np.int64)
        cols = group["analysis_index"][:].astype(np.int64)
        indexed = group["imputed"][:].astype(np.uint8)
        gathered = root["imputed"].vindex[rows, cols].astype(np.uint8)
        np.testing.assert_array_equal(indexed, gathered)

    def test_context_manager(self, completed_store):
        with query_store(completed_store) as q:
            assert q.analyses_table()

    def test_top_hits_uses_indexed_imputed_flags(self, completed_store):
        q = query_store(completed_store)

        def fail_imputed_pairs(*_args: object) -> None:
            raise AssertionError("top_hits should read indexed imputed flags")

        q._grid.inspect = fail_imputed_pairs
        result = q.top_hits(threshold=5e-4)
        assert len(result["association_status"]) == len(result["z"])
        q.close()

    def test_top_hits_uses_indexed_reference_frequency(self, completed_store):
        q = query_store(completed_store)
        expected = q.top_hits(threshold=5e-4)["eaf"]

        def fail_eaf_pairs(*_args: object, **_kwargs: object) -> None:
            raise AssertionError("top_hits should read indexed frequencies")

        q._grid.inspect = fail_eaf_pairs
        result = q.top_hits(threshold=5e-4)
        np.testing.assert_array_equal(result["eaf"], expected)
        q.close()

    def test_top_hits_does_not_open_frequency_plane(self, completed_store, monkeypatch):
        from opengwasdb.store_reader.encoding.planes import DenseEafPlane

        def fail_open(*_args: object, **_kwargs: object) -> None:
            raise AssertionError("top_hits must not open the frequency plane")

        monkeypatch.setattr(DenseEafPlane, "open", fail_open)
        with query_store(completed_store) as q:
            result = q.top_hits(threshold=5e-4)
        assert len(result["eaf"]) > 0

    def test_range_phewas_reads_imputed_status_as_block(self, completed_store):
        root = open_store(completed_store).arrays(mode="r+")
        imputed = root["imputed"][:]
        imputed[0, 0] = 1
        root["imputed"][:] = imputed

        q = query_store(completed_store)

        def fail_imputed_pairs(*_args: object, **_kwargs: object) -> None:
            raise AssertionError("range_phewas should read imputed flags as a block")

        q._grid._eaf.read_points = fail_imputed_pairs
        result = q.range_phewas("1", 900_000, 1_100_000)
        assert len(result["association_status"]) == len(result["z"])
        assert "imputed" in set(result["association_status"].tolist())
        q.close()

    def test_top_hits_falls_back_without_indexed_imputed_flags(self, completed_store):
        from opengwasdb.store_reader.top_hits import threshold_key

        q = query_store(completed_store)
        indexed = q.top_hits(threshold=5e-4)
        q.close()

        root = open_store(completed_store).arrays(mode="r+")
        del root[f"top_hits/{threshold_key(5e-4)}"]["imputed"]

        q = query_store(completed_store)
        fallback = q.top_hits(threshold=5e-4)
        q.close()

        for name in ("variant_index", "analysis_index", "z", "se", "association_status"):
            np.testing.assert_array_equal(indexed[name], fallback[name])

    def test_top_hits_falls_back_without_indexed_frequency(self, completed_store):
        from opengwasdb.store_reader.top_hits import threshold_key

        q = query_store(completed_store)
        indexed = q.top_hits(threshold=5e-4)
        q.close()

        root = open_store(completed_store).arrays(mode="r+")
        del root[f"top_hits/{threshold_key(5e-4)}"]["eaf"]

        q = query_store(completed_store)
        fallback = q.top_hits(threshold=5e-4)
        q.close()
        np.testing.assert_array_equal(indexed["eaf"], fallback["eaf"])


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
        assert record["f_alid"].size > 0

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

    @pytest.mark.parametrize("old_marker", ["absent", "active"])
    def test_resume_completes_after_simulated_crash(
        self, tmp_path, observed_store, ld_panel, monkeypatch, old_marker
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
            assert saved["format"].item() == 3
        marker = checkpoint_dir / "panel-read-version"
        if old_marker == "absent":
            marker.unlink()
        else:
            legacy = scan_panel_inputs(Path(ld_panel).resolve(), "EUR", legacy=True).legacy_version
            assert legacy is not None
            marker.write_text(legacy + "\n", encoding="utf-8")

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

    def test_resume_with_no_checkpointed_block_matches_fresh_run(
        self, tmp_path, observed_store, ld_panel, monkeypatch
    ):
        """Crash before the first block finishes: nothing is checkpointed, so a
        resumed run must schedule every block afresh rather than assume a
        checkpoint the crash never wrote."""
        fresh_dst = tmp_path / "fresh_first.opengwasdb"
        fresh = complete_dense_store(
            observed_store, fresh_dst, PanelSource(ld_panel, ancestry="EUR"),
            CompletionOptions(min_cor=0.0),
        )

        dst = tmp_path / "crashed_first.opengwasdb"
        calls = {"n": 0}
        real_run_block = complete_module._run_block

        def crash_first_run_block(task):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("simulated crash before any checkpoint")
            return real_run_block(task)

        monkeypatch.setattr(complete_module, "_run_block", crash_first_run_block)
        with pytest.raises(RuntimeError, match="simulated crash before any checkpoint"):
            complete_dense_store(
                observed_store, dst, PanelSource(ld_panel, ancestry="EUR"),
                CompletionOptions(min_cor=0.0),
            )
        monkeypatch.undo()

        checkpoint_dir = checkpoint_dir_for(dst)
        assert checkpoint_dir.exists()
        assert not dst.exists()
        assert list((checkpoint_dir / "blocks").glob("*.npz")) == [], (
            "crash before any block finished must leave no checkpoint to resume from"
        )

        resumed = resume_dense_completion(checkpoint_dir)
        assert resumed.n_variants == fresh.n_variants
        assert resumed.n_imputed == fresh.n_imputed
        assert resumed.n_missing_off_panel == fresh.n_missing_off_panel
        assert resumed.n_missing_imputation_failed == fresh.n_missing_imputation_failed
        _assert_stores_identical(dst, fresh_dst)

    def test_resume_matches_fresh_run(self, tmp_path, observed_store, ld_panel):
        fresh_dst = tmp_path / "fresh.opengwasdb"
        fresh = complete_dense_store(
            observed_store, fresh_dst, PanelSource(ld_panel, ancestry="EUR"),
            CompletionOptions(min_cor=0.0),
        )

        resumable_dst = tmp_path / "resumable.opengwasdb"
        checkpoint_dir = checkpoint_dir_for(resumable_dst)
        (checkpoint_dir / "blocks").mkdir(parents=True)
        start_checkpoint(
            checkpoint_dir,
            {
                "source_path": str(Path(observed_store).resolve()),
                "dest_path": str(resumable_dst.resolve()),
                "ld_dir": str(Path(ld_panel).resolve()),
                "ancestry": "EUR", "min_cor": 0.0, "thresh": 0.9, "release_id": None,
            },
            PanelSource(ld_panel),
            genome=None,
        )
        resumed = resume_dense_completion(checkpoint_dir)

        assert resumed.n_variants == fresh.n_variants
        assert resumed.n_imputed == fresh.n_imputed
        assert resumed.n_missing_off_panel == fresh.n_missing_off_panel
        assert resumed.n_missing_imputation_failed == fresh.n_missing_imputation_failed
        _assert_stores_identical(resumable_dst, fresh_dst)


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
        _assert_stores_identical(parallel_dst, serial_dst)
        assert_same_release(serial_dst, parallel_dst)
        top_hits = compare_top_hits(serial_dst, parallel_dst)
        assert top_hits["identical"], top_hits
        assert all(tier["hits"] > 0 for tier in top_hits["tiers"].values())
        assert validate_store(parallel_dst).ok
        plans = [r.message for r in caplog.records if "Top-hit index: scanning" in r.message]
        assert len(plans) == 2
        assert "n_workers=1, 2 rows per band" in plans[0]
        assert "n_workers=2, 2 rows per band" in plans[1]


# ── the completed-band writer seam ─────────────────────────────────────────
#
# `_write_completed_bands` reports cells in three buckets -- imputed,
# still-missing off-panel, still-missing on-panel (imputation failed) -- and
# raises rather than re-filter when a fill shard disagrees with the
# ancestry-match filter. The pipeline can never produce that disagreement (the
# shards are filtered with the same mask that reaches the writer), so the two
# guarantees are driven here with a hand-built destination: the completed-zarr
# skeleton, a crafted out_to_src/on_panel map, and fill shards written
# directly in the writer's record format.


class TestCompletedBandWriter:
    """Exact counters and error semantics of the dense band writer."""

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
    ) -> tuple[Path, StoreEncoding, int, tuple[np.ndarray, int, int, np.ndarray]]:
        """Build a staged completed-zarr target, write one fill shard for the
        single band every small store maps to, run the writer, and return
        ``(dst, encoding, n_analyses, counters)`` where counters are the
        writer's ``(n_missing_off_panel, n_missing_imputation_failed,
        total_imputed, se_out_of_range)``. The destination is left staged (committed by the
        context manager), so the returned ``dst`` holds ``data.zarr`` ready
        to open.
        """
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
            counters = complete_module._write_completed_bands(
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
        return dst, encoding, n_analyses, (
            counters.n_missing_off_panel,
            counters.n_missing_imputation_failed,
            counters.total_imputed,
            counters.se_out_of_range,
        )

    def test_exact_counters_and_cell_accounting(self, tmp_path, signal_observed_store):
        """The writer fills only cells the source left missing, never overwrites
        an observed cell, and counts every outcome exactly once.

        The signal fixture observes 11 of the 12 union positions (position 6,
        700000, is observed by nobody), so the destination carries 12 real
        rows plus two crafted ones: row 12 is a dst-only off-panel variant
        (never imputable), row 13 a dst-only on-panel variant. Fills target
        rows 6 and 13; a third fill aimed at already-observed row 0 must be
        ignored.
        """
        import zarr

        n_variants = 14
        out_to_src = np.full(n_variants, -1, dtype=np.int64)
        for i in range(12):
            if i == _SIGNAL_MISSING_IDX:
                continue
            out_to_src[i] = i if i < _SIGNAL_MISSING_IDX else i - 1
        on_panel = np.ones(n_variants, dtype=bool)
        on_panel[12] = False

        records = np.zeros(3, dtype=fill_shards.FILL_RECORD_DTYPE)
        records["row"] = [6, 13, 0]
        records["ai"] = [0, 0, 0]
        records["z"] = [7.5, -2.5, 0.25]
        records["se"] = [0.11, 0.22, 0.30]

        dst, encoding, n_analyses, (miss_off, miss_failed, n_imputed, _) = self._call_writer(
            tmp_path, signal_observed_store, n_variants, on_panel, out_to_src,
            records, impute_mask=None,
        )

        # The counts the writer returns partition the unobserved cells.
        assert miss_off.tolist() == [1]  # row 12, off-panel
        assert miss_failed == 0
        assert n_imputed == 2  # rows 6 and 13; row 0 already observed

        root = zarr.open_group(str(dst / "data.zarr"), mode="r")
        z = DenseZPlane.open(root, encoding).band(0, n_variants)
        se = DenseSePlane.open(root, encoding).band(0, n_variants)
        np.testing.assert_allclose(z[6, 0], 7.5)
        np.testing.assert_allclose(z[13, 0], -2.5)
        assert np.isnan(z[12, 0])
        # The row-0 fill record landed on an already-observed cell: ignored.
        assert not np.isnan(z[0, 0])
        np.testing.assert_allclose(z[0, 0], _SIGNAL_Z_TRUE[0], atol=1e-3)
        np.testing.assert_allclose(se[6, 0], 0.11, rtol=1e-2)
        np.testing.assert_allclose(se[13, 0], 0.22, rtol=1e-2)
        imputed = root["imputed"][:]
        assert int(imputed.sum()) == 2
        assert imputed[6, 0] == 1 and imputed[13, 0] == 1
        assert imputed[12, 0] == 0  # off-panel cells are never imputed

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


    def _fill_one_missing_cell(self, tmp_path, store, z: float, se: float):
        """Fill the signal fixture's one cell nobody observed (row 6, Analysis 0)."""
        n_variants = 12
        out_to_src = np.full(n_variants, -1, dtype=np.int64)
        observed = [i for i in range(n_variants) if i != _SIGNAL_MISSING_IDX]
        out_to_src[observed] = np.arange(len(observed))
        records = np.zeros(1, dtype=fill_shards.FILL_RECORD_DTYPE)
        records["row"], records["ai"], records["z"], records["se"] = [6], [0], [z], [se]
        return self._call_writer(
            tmp_path, store, n_variants, np.ones(n_variants, dtype=bool), out_to_src,
            records, impute_mask=None,
        )

    def test_a_fill_admission_would_not_admit_is_refused(self, tmp_path, signal_observed_store):
        """A fill with a Z and no SE would be stored as a half-missing pair (spec §15).

        Each band is judged whole before any plane holds it, so the write
        refuses with Association Admission's rule rather than storing it.
        """
        from opengwasdb.admission.cells import NotAdmitted

        with pytest.raises(NotAdmitted, match=r"complete-dense, rows 0 to 12: .*one of z and SE"):
            self._fill_one_missing_cell(tmp_path, signal_observed_store, 5.0, np.nan)

    def test_an_se_above_float16s_range_is_counted_for_its_analysis(
        self, tmp_path, signal_observed_store
    ):
        *_, (_, _, n_imputed, se_out_of_range) = self._fill_one_missing_cell(
            tmp_path, signal_observed_store, 5.0, 70_000.0
        )
        assert n_imputed == 1
        assert se_out_of_range.tolist() == [1]


class TestCompletedStoreCounters:
    """The counters `complete_dense_store` reports and the arrays it wrote are
    one account of the same cells: every cell the source never observed is
    imputed, or still missing -- off-panel (per Analysis) or on-panel
    (imputation failed). The completed store fixture imputes nothing, so the
    interesting buckets here are the missing ones."""

    def test_arrays_reconcile_analyses_tsv_and_provenance(self, completed_store):
        import json

        manifest = json.loads((completed_store / "manifest.json").read_text())
        completion = manifest["provenance"]["completion"]
        encoding = open_store(completed_store).manifest.encoding
        root = open_store(completed_store).arrays(mode="r")
        missing = StoreCodec(encoding).missing_mask(root["z"][:])
        on_panel = root["on_panel"][:].astype(bool)
        n_analyses = int(missing.shape[1])

        table = read_analyses(completed_store / "analyses.tsv")
        by_index = {int(r["analysis_index"]): r for r in table.rows}
        off_panel_missing = missing[~on_panel, :].sum(axis=0)
        for col in range(n_analyses):
            declared = int(by_index[col]["completion_n_missing_total"])
            assert int(off_panel_missing[col]) == declared, f"analysis column {col}"
        assert int(off_panel_missing.sum()) == int(completion["n_missing_off_panel"])
        assert int(missing[on_panel, :].sum()) == int(completion["n_missing_imputation_failed"])
        assert int(root["imputed"][:].sum()) == int(completion["n_imputed"])
        # The off-panel rows of this fixture are real (chr1:1200000 observed
        # by a1 only), so the check above is not vacuous: a2 must owe one.
        assert int(off_panel_missing.sum()) >= 1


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

    def test_loads_with_eigendecomposition_only(self, tmp_path):
        tsv = self._block(tmp_path, "blk", write_matrix=False, write_npz=True)
        block = load_block(tsv)
        assert block is not None
        assert block.ld_path is None
        vals, vecs = load_ld_eigenvectors(block, thresh=0.9)
        assert vecs.shape[0] == 4
        assert vecs.shape[1] >= 1

    def test_loads_with_matrix_only(self, tmp_path):
        tsv = self._block(tmp_path, "blk", write_matrix=True, write_npz=False)
        block = load_block(tsv)
        assert block is not None
        assert block.ldeig_npz_path is None
        vals, vecs = load_ld_eigenvectors(block, thresh=0.9)
        assert vecs.shape[0] == 4

    def test_loads_with_both(self, tmp_path):
        tsv = self._block(tmp_path, "blk", write_matrix=True, write_npz=True)
        block = load_block(tsv)
        assert block is not None
        assert block.ld_path is not None and block.ldeig_npz_path is not None

    @pytest.mark.parametrize("tail", [b"", bytes(22)], ids=["short", "invalid"])
    def test_guarded_invalid_zip_falls_back_to_matrix(self, tmp_path, tail):
        tsv = self._block(tmp_path, "blk", write_matrix=True, write_npz=True)
        archive = tsv.with_suffix(".ldeig.npz")
        archive.unlink()
        block = load_block(tsv)
        assert block is not None and block.ld_path is not None
        expected_values, expected_vectors = load_ld_eigenvectors(block)
        archive.write_bytes(b"PK\x03\x04" + tail)
        with bound_panel_inputs(scan_panel_inputs(tmp_path / "panel", "EUR")):
            block = load_block(tsv)
            assert block is not None and block.ldeig_npz_path == archive
            values, vectors = load_ld_eigenvectors(block)
        np.testing.assert_array_equal(values, expected_values)
        np.testing.assert_array_equal(vectors, expected_vectors)

    def test_guarded_negative_zip_member_seek_falls_back_to_matrix(self, tmp_path):
        panel = tmp_path / "panel"
        tsv = panel / "EUR" / "1" / "100000-100001.tsv"
        tsv.parent.mkdir(parents=True)
        tsv.write_text("CHR\tSNP\tOA\tEA\tEAF\tBP\tREF\n1\t1:100000:A:G\tA\tG\t0.2\t100000\tA\n")
        matrix = tsv.with_suffix(".unphased.vcor1.gz")
        with gzip.open(matrix, "wt") as output:
            output.write("1\n")
        archive = tsv.with_suffix(".ldeig.npz")
        np.savez(archive, values=np.array([1.0]), vectors=np.array([[1.0]]))
        content = bytearray(archive.read_bytes())
        directory_offset = content.rindex(b"PK\x05\x06") + 16
        (offset,) = struct.unpack_from("<I", content, directory_offset)
        struct.pack_into("<I", content, directory_offset, offset + 8)
        archive.write_bytes(content)
        with ZipFile(archive) as broken:
            assert broken.getinfo("values.npy").header_offset == -8

        with bound_panel_inputs(scan_panel_inputs(panel, "EUR")):
            block = load_block(tsv)
            assert block is not None and block.ld_path == matrix and block.ldeig_npz_path == archive
            values, vectors = load_ld_eigenvectors(block, 0.99)
        np.testing.assert_array_equal(values, [1.0])
        np.testing.assert_array_equal(np.abs(vectors), [[1.0]])

    def test_skips_when_neither_present(self, tmp_path):
        tsv = self._block(tmp_path, "blk", write_matrix=False, write_npz=False)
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

    def test_sufficient_components_do_not_warn(self, tmp_path, caplog):
        tsv = self._block(tmp_path, "blk", write_matrix=False, write_npz=True)
        block = load_block(tsv)
        with caplog.at_level("WARNING"):
            load_ld_eigenvectors(block, thresh=0.9)
        assert "under-resolved" not in caplog.text


class TestPanelIdentifiers:
    """Panel SNP ids normalise to canonical store ALIDs regardless of convention."""

    def test_legacy_underscore_form(self):
        assert canonical_panel_alid("22:17238320_A_G") == "22:17238320:A:G"

    def test_canonical_form_passes_through(self):
        assert canonical_panel_alid("22:17238320:A:G") == "22:17238320:A:G"

    def test_chr_prefix_stripped(self):
        assert canonical_panel_alid("chr22:17238320_A_G") == "22:17238320:A:G"

    def test_orientation_canonicalised(self):
        """A panel entry recorded in the opposite allele order must resolve to the
        same variant, or imputed effect directions would silently invert."""
        assert canonical_panel_alid("22:17238320_G_A") == canonical_panel_alid(
            "22:17238320_A_G"
        )

    def test_unparseable_returns_none(self):
        assert canonical_panel_alid("rs12345") is None
        assert canonical_panel_alid("") is None

    def test_position_from_either_form(self):
        assert snp_position("22:17238320_A_G") == 17238320
        assert snp_position("22:17238320:A:G") == 17238320
        assert snp_position("rs12345") == -1


class TestPanelFormatIndependence:
    """Completion must not depend on how a panel stores LD or names its variants.

    The production EUR panel uses legacy ``chr:pos_ref_alt`` ids and ships LD
    matrices; panels built under ADR 0031 use canonical ALIDs and ship only
    eigendecompositions. Both must yield the same store — otherwise the storage
    contract silently changes results.
    """

    @staticmethod
    def _panel(root: Path, **kwargs) -> Path:
        write_ld_block(
            root / "EUR" / "1", "900000-1300000",
            [
                ("1:900000:A:G", 0.35, 900_000),
                ("1:950000:A:C", 0.32, 950_000),
                ("1:1000000:A:G", 0.30, 1_000_000),
                ("1:1050000:C:T", 0.40, 1_050_000),
                ("1:1100000:A:C", 0.45, 1_100_000),
            ],
            seed=0, **kwargs,
        )
        write_ld_block(
            root / "EUR" / "2", "1-500000",
            [
                ("2:100000:A:G", 0.20, 100_000),
                ("2:200000:C:G", 0.25, 200_000),
            ],
            seed=1, **kwargs,
        )
        return root

    def test_eigendecomposition_only_matches_matrix_panel(
        self, tmp_path, observed_store, completed_store
    ):
        """npz-only, legacy-id panel produces a store identical to the canonical
        matrix-backed fixture — same variants, same imputed/missing counts, same
        arrays."""
        root = self._panel(
            tmp_path / "legacy_panel",
            write_matrix=False, write_npz=True, snp_id_style="legacy",
        )
        dst = tmp_path / "legacy.opengwasdb"
        result = complete_dense_store(
            observed_store, dst, PanelSource(root, ancestry="EUR"),
            CompletionOptions(min_cor=0.0, release_id="comp-v1"),
        )
        assert validate_store(dst).ok
        assert result.n_variants == 8
        _assert_stores_identical(dst, completed_store)


# AR(1)-correlated block (rho=0.9): unlike the iid-random matrix _write_ld_block
# uses elsewhere, its leading eigenvectors are smooth basis functions, so a smooth
# z profile projects onto a handful of components and elastic-net can actually
# recover a held-out point. SOURCE_ROWS above never gives ElasticNetCV enough
# signal to fit anything but zero, so TestPanelFormatIndependence's byte-identical
# check is silently comparing two all-missing outputs — real proof that
# eigendecomposition-only panels still produce genuine imputed cells needs its
# own fixture.
_SIGNAL_N = 12
_SIGNAL_MISSING_IDX = 6  # left out of the observed source rows; the imputation target
_SIGNAL_POSITIONS = [100_000 * (i + 1) for i in range(_SIGNAL_N)]
_SIGNAL_Z_TRUE = np.sin(np.linspace(0, 3, _SIGNAL_N)) * 5 + np.arange(_SIGNAL_N) * 0.1


@pytest.fixture
def signal_source_path(tmp_path: Path) -> Path:
    """One analysis, one AR(1) block, every position observed except the target."""
    rows = [SOURCE_HEADER]
    for i, (pos, z) in enumerate(zip(_SIGNAL_POSITIONS, _SIGNAL_Z_TRUE, strict=True)):
        if i == _SIGNAL_MISSING_IDX:
            continue
        rows.append(
            f"a1\tp1\tHeight\tHeight primary\t1\t{pos}\tA\tG\t{z:.6f}\t0.2\trs{i}\tsd"
        )
    path = tmp_path / "signal_associations.tsv"
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


@pytest.fixture
def signal_observed_store(tmp_path: Path, signal_source_path: Path) -> Path:
    out = tmp_path / "signal_obs.opengwasdb"
    build_dense_fixture(
        [signal_source_path], out,
        store_id="test", release_id="obs-v1", reference_assembly="GRCh38",
    )
    return out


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


@pytest.fixture
def signal_panel_npz_only(tmp_path: Path) -> Path:
    """A single eigendecomposition-only block (no .unphased.vcor1.gz at all)
    covering every position in `signal_source_path`, with genuine AR(1) LD
    structure so imputation of the held-out position actually succeeds."""
    return write_signal_panel(tmp_path / "signal_panel")


class TestEigendecompositionOnlyPanelImputesRealCells:
    """opengwasdb#10: a panel shipping only .ldeig.npz must complete end to end
    and actually impute the held-out position, not merely match a fixture whose
    own imputation happens to fail identically on both sides."""

    def test_completes_with_imputed_cells(
        self, tmp_path, signal_observed_store, signal_panel_npz_only
    ):
        for chrom_dir in (signal_panel_npz_only / "EUR").iterdir():
            for f in chrom_dir.iterdir():
                assert not f.name.endswith(".unphased.vcor1.gz"), (
                    "fixture must not write LD matrices — that's the point of this test"
                )

        dst = tmp_path / "signal_comp.opengwasdb"
        complete_dense_store(
            signal_observed_store, dst, PanelSource(signal_panel_npz_only, ancestry="EUR"),
            CompletionOptions(min_cor=0.0, release_id="comp-signal-v1"),
        )

        root = open_store(dst).arrays(mode="r")
        assert root["imputed"][:].sum() > 0

    def test_a_worker_that_reads_a_block_otherwise_than_the_plan_stops_the_completion(
        self, tmp_path, signal_observed_store, signal_panel_npz_only, monkeypatch
    ):
        """The union axis and the completion record come from the plan's read of
        the panel, and each block is read again where it is completed. A read that
        names a row the plan's named differently stops the completion rather than
        fill a panel the record does not describe."""
        from dataclasses import replace

        from block_rereads import reread_with

        from opengwasdb.completion.ld_panel import PanelReadMismatchError

        reread_with(monkeypatch, lambda block: replace(block, alids=[None, *block.alids[1:]]))
        with pytest.raises(PanelReadMismatchError, match=r"names \d+ of \d+ rows"):
            complete_dense_store(
                signal_observed_store,
                tmp_path / "comp.opengwasdb",
                PanelSource(signal_panel_npz_only, ancestry="EUR"),
                CompletionOptions(min_cor=0.0, release_id="comp-signal-v1"),
            )


# ── The declaration and the arrays are two accounts of the same cells ────────
#
# `analyses.tsv` says how many cells an Analysis gained; `data.zarr/imputed`
# holds them. Nothing made the two agree, and the ancestry-match filter made
# them disagree in a way no query would show: the excluded Analysis reads
# observed-only and its metadata claimed otherwise (ADR 0028, ADR 0037 §4).
#
# These use the signal fixtures because the small `completed_store` imputes
# nothing at all -- against it every rule below is vacuously satisfied.


@pytest.fixture
def imputing_completed_store(
    tmp_path: Path, signal_observed_store: Path, signal_panel_npz_only: Path
) -> Path:
    """A completed store that actually gained cells, and says so.

    Not a *valid* store: its source carries EAF with no orientation evidence,
    so `validate_store` objects for an unrelated reason. The tests below
    therefore assert on the presence of their own error rather than on
    `result.ok`, and check it is absent first.
    """
    dst = tmp_path / "signal_declared.opengwasdb"
    complete_dense_store(
        signal_observed_store, dst, PanelSource(signal_panel_npz_only, ancestry="EUR"),
        CompletionOptions(min_cor=0.0, release_id="comp-signal-v1"),
    )
    assert open_store(dst).arrays(mode="r")["imputed"][:].sum() > 0, (
        "nothing was imputed, so nothing below is under test"
    )
    assert int(read_analyses(dst / "analyses.tsv").rows[0]["completion_n_imputed_total"]) > 0
    return dst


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


def test_validator_rejects_imputed_cells_held_but_not_declared(imputing_completed_store: Path):
    """The same disagreement the other way round: cells nothing accounts for."""
    fragment = "imputed cells its metadata does not account for"
    assert not _matching(imputing_completed_store, fragment)

    _rewrite_analyses(imputing_completed_store, completion_n_imputed_total="0")

    assert _matching(imputing_completed_store, fragment)


@pytest.mark.parametrize(
    ("declare", "phrase"),
    [(lambda masked: masked + 1, "1 more than"), (lambda masked: 0, "fewer than")],
    ids=["one-more", "zero"],
)
def test_the_exact_rule_alone_fails_a_total_that_is_not_the_masks(
    imputing_completed_store: Path, declare, phrase: str
):
    """Run on its own (`rules=`), `completion.imputed_total` fails a total one
    above or zero against what the mask holds (#362): it needs no
    other rule to catch the difference."""
    imputed = open_store(imputing_completed_store).arrays(mode="r")["imputed"][:, 0]
    masked = int((imputed == 1).sum())
    assert masked >= 1  # fixture first: the Analysis holds imputed cells
    rule = {"completion.imputed_total"}
    clean = validate_store(imputing_completed_store, rules=rule)
    assert clean.failed() == set(), clean.errors

    _rewrite_analyses(
        imputing_completed_store, completion_n_imputed_total=str(declare(masked))
    )

    result = validate_store(imputing_completed_store, rules=rule)
    assert result.failed() == rule
    (message,) = result.of("completion.imputed_total")
    assert f"declares completion_n_imputed_total={declare(masked)}" in str(message)
    assert f"marks {masked} imputed=1 cell(s)" in str(message) and phrase in str(message)


@pytest.mark.parametrize(
    "value", ["", "-1", "x", "1.5", "007"],
    ids=["blank", "negative", "text", "float", "leading-zero"],
)
@pytest.mark.parametrize(
    ("rule", "column"),
    [("completion.imputed_total", "completion_n_imputed_total"),
     ("completion.missing_total", "completion_n_missing_total")],
)
def test_an_exact_total_rule_alone_fails_a_value_it_cannot_read(
    imputing_completed_store: Path, rule: str, column: str, value: str
):
    """A blank is not a zero and a negative is no count: the rule says which, on its own
    (#362)."""
    assert validate_store(imputing_completed_store, rules={rule}).failed() == set()  # clean first
    _rewrite_analyses(imputing_completed_store, **{column: value})

    result = validate_store(imputing_completed_store, rules={rule})

    assert result.failed() == {rule}
    assert any(
        f"{column}={value!r}" in str(m) and "not a non-negative integer" in str(m)
        for m in result.of(rule)
    ), result.errors


@pytest.mark.parametrize("column", ["completion_n_imputed_total", "completion_n_missing_total"])
def test_a_completed_release_without_a_total_column_fails_once(
    imputing_completed_store: Path, column: str
):
    """A total the table does not carry is a total nobody declared, not a zero: validation
    says so, once, whichever total it is (#362)."""
    from opengwasdb.store_reader.analyses import AnalysesTable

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


def test_the_missing_rule_alone_fails_a_missing_total_that_is_not_the_releases(
    completed_store: Path,
):
    """Dense declares the cells it holds no value at off the panel: a2 observes nothing at
    the one off-panel variant. Declaring one more than the release holds there fails the
    exact missing-total rule on its own (#362)."""
    rule = {"completion.missing_total"}
    rows = read_analyses(completed_store / "analyses.tsv").rows
    held = int(rows[1]["completion_n_missing_total"])
    assert held == 1  # fixture first: a2's one off-panel missing cell
    clean = validate_store(completed_store, rules=rule)
    assert clean.failed() == set(), clean.errors

    table = read_analyses(completed_store / "analyses.tsv")
    table.rows[1]["completion_n_missing_total"] = str(held + 1)
    write_analyses(completed_store / "analyses.tsv", table)

    result = validate_store(completed_store, rules=rule)
    assert result.failed() == rule
    (message,) = result.of("completion.missing_total")
    assert f"declares completion_n_missing_total={held + 1}" in str(message)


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


class TestUnionAxisPhase:
    """The axis-union phase (`_build_union_axis`, ADR 0022) is one call that
    produces the merged variant axis and the maps every later phase reads it
    through. These tests exercise the seam directly so a regression in the
    union cannot hide behind a full completion run."""

    def test_union_axis_adds_only_new_panel_variants(
        self, tmp_path, observed_store, ld_panel
    ):
        import sqlite3

        from opengwasdb.store.open import OpenGWASDBStore

        dst = tmp_path / "axis_only.opengwasdb"
        with OpenGWASDBStore.staging(dst, overwrite=True) as staged:
            axis = complete_module._build_union_axis(
                Path(observed_store), staged, ld_panel, "EUR", None,
            )

            # The fixture's ground truth: 5 observed variants on chr1, the
            # panel adds chr1:1050000 and two chr2 variants (ADR 0022's union).
            assert axis.n_analyses == 2
            assert axis.n_variants == 8, "fixture must add exactly 3 panel variants"
            assert axis.n_variants_new == 3
            assert [v.alid for v in axis.merged_variants] == [
                "1:900000:A:G", "1:950000:A:C", "1:1000000:A:G", "1:1050000:C:T",
                "1:1100000:A:C", "1:1200000:A:G", "2:100000:A:G", "2:200000:C:G",
            ]

            # on_panel marks the seven panel ALIDs; chr1:1200000 is observed
            # but off-panel, and must be the only unmarked row.
            off_panel = [
                v.alid
                for v, flag in zip(axis.merged_variants, axis.on_panel, strict=True)
                if not flag
            ]
            assert off_panel == ["1:1200000:A:G"]
            assert int(axis.on_panel.sum()) == 7

            # out_to_src: the five observed rows keep their source indices;
            # the three panel-only rows are the -1 sentinel.
            assert sorted(axis.out_to_src[axis.out_to_src >= 0].tolist()) == [0, 1, 2, 3, 4]
            assert int((axis.out_to_src < 0).sum()) == 3
            assert len(axis.tsv_paths) == 2  # one chr1 block + one chr2 block

            # The phase has already persisted the axis: variants.tsv.gz and an
            # index.sqlite holding the completion-quality table and, from 0.3.0,
            # nothing else (ADR 0102, #471).
            assert (staged.path / "variants.tsv.gz").exists()
            conn = sqlite3.connect(str(staged.path / "index.sqlite"))
            tables = {
                r[0]
                for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
            }
            conn.close()
            assert tables == {"completion_quality"}


class TestReaderSeam:
    """The run_block reader seam (`_make_reader`) resolves each canonical ALID
    to its observed-source row. Regression tests that directly exercise the
    seam so an index-mapping slip cannot hide behind a full completion run."""

    def test_make_reader_keeps_absent_rows_nan_never_sentinels(
        self, observed_store
    ):
        """None, an unparsable ALID, and an ALID the source lacks must stay
        unmatched (NaN in every analysis); a present ALID must resolve to its
        own row. A sentinel row 0 for absence would decode real values here."""
        axis = VariantAxis(observed_store)
        try:
            assert axis.n_variants >= 2, "fixture must hold enough variants"
            present = axis.by_index(axis.n_variants - 1, expect_space=axis.index_space)
            assert present is not None
        finally:
            axis.close()

        alids = [present.alid, None, "9:99999999:C:T"]  # last: absent from source

        task = complete_module._BlockTask(
            tsv_path=observed_store / "unused.tsv",
            source_path=observed_store,
            min_cor=0.0,
            thresh=1e-5,
            checkpoint_path=observed_store / "unused-checkpoint",
            placement=BlockPlacement(len(alids), 2, 0, "unused: no block is read"),
        )
        analysis_range, read = complete_module._make_reader(task)(None, alids)
        n_analyses = len(analysis_range)
        assert n_analyses >= 1

        store = open_store(observed_store)
        root = store.arrays(mode="r")
        encoding = store.manifest.encoding
        src_z = DenseZPlane.open(root, encoding).rows(
            np.asarray([present.variant_index])
        )[0]
        src_se = DenseSePlane.open(root, encoding).rows(
            np.asarray([present.variant_index])
        )[0]
        for ai in range(n_analyses):
            z_col, se_col = read(ai)
            assert z_col.shape == (3,) and se_col.shape == (3,)
            # matched row carries the source's own decoded value…
            np.testing.assert_array_equal(z_col[0], src_z[ai])
            np.testing.assert_array_equal(se_col[0], src_se[ai])
            # …while the None and source-absent rows stay NaN, not row 0.
            assert not np.isfinite(z_col[1]).any()
            assert not np.isfinite(se_col[1]).any()
            assert not np.isfinite(z_col[2]).any()
            assert not np.isfinite(se_col[2]).any()


@pytest.mark.parametrize("plane", ["se", "z"])
def test_a_source_cell_with_one_of_z_and_se_missing_is_refused(
    tmp_path: Path,
    observed_store: Path,
    ld_panel: Path,
    plane: str,
):
    """Spec §15 forbids a half-missing pair. Completing one would pair an imputed
    value with an observed one, so completion refuses the source instead: the
    Association Reader's presence rule refuses the cell as the source is read
    (ADR 0070). The source's first present cell loses one of its two values."""
    import zarr

    group = zarr.open_group(observed_store / "data.zarr", mode="r+")
    encoding = open_store(observed_store).manifest.encoding
    z = DenseZPlane.open(group, encoding).band(0, int(group["z"].shape[0]))
    row, analysis = (int(axis[0]) for axis in np.nonzero(np.isfinite(z)))
    # Fixture first: an int16 Z plane and a float16 SE plane, and the cell present in both.
    assert group["z"].dtype == np.int16 and group["se"].dtype == np.float16
    assert np.isfinite(np.asarray(group["se"][row, analysis], dtype=np.float32))
    if plane == "se":
        group["se"][row, analysis] = np.float16(np.nan)
    else:
        group["z"][row, analysis] = Z_MISSING

    with pytest.raises(
        InvalidAssociations,
        match=rf"source's Dense grid: 1 .*\(partial 1\); first: \(variant {row}, "
        rf"analysis {analysis}: partial\)",
    ):
        complete_dense_store(
            observed_store, tmp_path / "comp.opengwasdb", PanelSource(ld_panel, ancestry="EUR"),
            CompletionOptions(min_cor=0.0, release_id="comp-v1"),
        )
    assert not (tmp_path / "comp.opengwasdb").exists()


def _seed_unjudged(zb, sb, eb, source, valid, rows):
    """Seed band rows from the source as completion does, judging none of its cells."""
    if len(valid):
        cells = source.inspect(Cells.variants(rows), expect_spaces=source.spaces)
        zb[valid, :] = cells.z.reshape(len(rows), -1)
        sb[valid, :] = cells.se.reshape(len(rows), -1)
        if eb is not None:
            eb[valid, :] = cells.eaf.reshape(len(rows), -1)


@pytest.mark.parametrize(
    ("judged_by", "refusal", "where"),
    [
        ("the source read", InvalidAssociations, r"source's Dense grid: 1 .*non_canonical 1"),
        (
            "the writer",
            NotAdmitted,
            "complete-dense, rows.*missing marker other than the canonical NaN",
        ),
    ],
)
def test_a_source_marker_other_than_the_canonical_nan_is_refused(
    tmp_path: Path,
    observed_store: Path,
    ld_panel: Path,
    monkeypatch: pytest.MonkeyPatch,
    judged_by: str,
    refusal: type[ValueError],
    where: str,
):
    """Spec §15 forbids a missing marker other than `np.nan`'s NaN (ADR 0070).

    a2 is missing at chr1:900,000 in both planes, and no LD block fills it: a2
    has one observation, too few to impute from. Its SE marker is planted as
    the `float16` NaN 0x7e01. Read as missing, the cell's payload was carried
    into the completed `float16` plane, which `validate` then failed. The source
    read refuses the cell, and the writer's own check refuses it when nothing
    has judged it before.
    """
    import zarr

    group = zarr.open_group(observed_store / "data.zarr", mode="r+")
    encoding = open_store(observed_store).manifest.encoding
    row, a2 = 0, 1
    # Fixture first: a float16 SE plane, and a2 missing at row 0 in both planes.
    assert group["se"].dtype == np.float16
    axis = VariantAxis(observed_store)
    assert axis.by_index(row, expect_space=axis.index_space).alid == "1:900000:A:G"
    assert np.isnan(DenseZPlane.open(group, encoding).rows(np.array([row]))[0, a2])
    assert np.isnan(DenseSePlane.open(group, encoding).rows(np.array([row]))[0, a2])
    group["se"][row, a2] = np.array([0x7E01], np.uint16).view(np.float16)[0]
    assert int(np.asarray(group["se"][row, a2]).view(np.uint16)) == 0x7E01
    if judged_by == "the writer":
        monkeypatch.setattr(complete_module, "_seed_paired_bands", _seed_unjudged)

    with pytest.raises(refusal, match=where):
        complete_dense_store(
            observed_store, tmp_path / "comp.opengwasdb", PanelSource(ld_panel, ancestry="EUR"),
            CompletionOptions(min_cor=0.0, release_id="comp-v1"),
        )
    assert not (tmp_path / "comp.opengwasdb").exists()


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


def _imputed_by_block(store: Path, analysis: int) -> dict[str, int]:
    import sqlite3

    with sqlite3.connect(str(store / "index.sqlite")) as conn:
        return dict(
            conn.execute(
                "SELECT block_id, n_imputed FROM completion_quality WHERE analysis_index = ?",
                (analysis,),
            )
        )


def test_shared_endpoints_name_the_block_that_starts_there(tmp_path: Path):
    panel = _boundary_panel(tmp_path, "900000-1050000", "1050000-1200000")
    write_ld_block(panel / "EUR" / "2", "1-500000", [("2:100000:A:G", 0.2, 100_000)])

    endpoints = shared_endpoints(
        list_all_blocks(panel, "EUR", "1") + list_all_blocks(panel, "EUR", "2")
    )

    assert endpoints == {
        "1/900000-1050000": SharedEndpoint("1/1050000-1200000", frozenset({"1:1050000:C:T"}))
    }


def test_a_block_neither_fills_nor_counts_what_it_cedes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """The kernel both layouts run: a block leaves a ceded variant to the next
    block, for the Analyses it cedes it for, and counts it neither filled nor
    missing there. Its observation still informs the fit."""
    from opengwasdb.completion.block import run_block

    _stub_fits(monkeypatch)
    panel = _boundary_panel(tmp_path, "900000-1050000", "1050000-1200000")
    observed = {"1:900000:A:G": 1.0, "1:950000:A:C": 1.8, "1:1000000:A:G": 2.0}

    def make_reader(block, alids):
        z = np.array([observed.get(a, np.nan) for a in alids])
        return [0, 1], lambda analysis: (z, np.where(np.isnan(z), np.nan, 0.15))

    tsv = panel / "EUR" / "1" / "900000-1050000.tsv"
    endpoint = frozenset({"1:1050000:C:T"})
    result = run_block(
        tsv, 0.9, 0.0, None, make_reader,
        ceded=lambda analysis: endpoint if analysis == 0 else frozenset(),
    )

    assert [(result.alids[f["local_index"]], f["analysis_index"]) for f in result.fills] == [
        ("1:1050000:C:T", 1)
    ]
    assert [(q.analysis_index, q.n_imputed, q.n_missing) for q in result.quality_rows] == [
        (0, 0, 0),
        (1, 1, 0),
    ]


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
    assert _imputed_by_block(dst, 0) == {"1/900000-1050000": 0, "1/1050000-1200000": 1}
    assert result.n_imputed == 1
    a1 = next(r for r in read_analyses(dst / "analyses.tsv").rows if r["analysis_id"] == "a1")
    assert a1["completion_n_imputed_total"] == "1"


#: An indel at the shared endpoint that the panel declares no reference for, in both
#: blocks: no ALID names it (ADR 0079), so it is never a cell of the Store.
_UNNAMED_AT_END = ("1:1050000:A:AT", 0.2, 1_050_000)


def _quality(store: Path) -> dict[tuple[int, str], tuple[int, int]]:
    import sqlite3

    with sqlite3.connect(str(store / "index.sqlite")) as conn:
        return {
            (int(a), str(b)): (int(i), int(m))
            for a, b, i, m in conn.execute(
                "SELECT analysis_index, block_id, n_imputed, n_missing FROM completion_quality"
            )
        }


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


def test_a_shared_endpoint_does_not_depend_on_block_order(
    tmp_path: Path, observed_store: Path, monkeypatch: pytest.MonkeyPatch
):
    """The same two blocks, named so their checkpoints sort the other way
    round, complete to the same cells."""
    _stub_fits(monkeypatch)
    stores = []
    for ending in ("900000-1050000", "0900000-1050000"):
        panel = _boundary_panel(tmp_path / ending / "panel", ending, "1050000-1200000")
        dst = tmp_path / ending / "comp.opengwasdb"
        complete_dense_store(
            observed_store, dst, PanelSource(panel),
            CompletionOptions(min_cor=0.0, release_id="comp-v1"),
        )
        stores.append(dst)
    # Fixture first: the two names sort on either side of the starting block's.
    assert sorted(["900000-1050000", "1050000-1200000"])[0] == "1050000-1200000"
    assert sorted(["0900000-1050000", "1050000-1200000"])[0] == "0900000-1050000"

    _assert_stores_identical(*stores)


def test_two_overlapping_blocks_filling_one_cell_leave_it_missing_and_log_both(
    tmp_path: Path,
    observed_store: Path,
    ld_panel: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    """The review's reproduction: a second block overlaps the fixture's chr1
    block, and both fill a1 at 1:1050000:C:T, with z 2.949039 and 1.767842.
    1,050,000 is no endpoint of either, so no block owns it, and the fills
    disagree: Association Admission's duplicate rule (D5) keeps neither, and
    the log names both (D8). Completion used to store the last."""
    import logging

    _stub_fits(monkeypatch)
    overlapping = [
        ("1:1000000:A:G", 0.30, 1_000_000),
        ("1:1050000:C:T", 0.40, 1_050_000),
        ("1:1100000:A:C", 0.45, 1_100_000),
    ]
    write_ld_block(ld_panel / "EUR" / "1", "1000000-1100000", overlapping, seed=2)
    # Fixture first: both blocks hold the cell's variant, at no shared endpoint.
    blocks = list_all_blocks(ld_panel, "EUR", "1")
    assert [len(b.snp_ids) for b in blocks] == [3, 5]
    assert all("1:1050000:C:T" in b.snp_ids for b in blocks)
    assert shared_endpoints(blocks) == {}
    caplog.set_level(logging.WARNING, logger="opengwasdb.layouts.dense.complete")
    dst = tmp_path / "comp.opengwasdb"

    complete_dense_store(
        observed_store, dst, PanelSource(ld_panel, ancestry="EUR"),
        CompletionOptions(min_cor=0.0, release_id="comp-v1"),
    )

    z, imputed = _cell(dst, "1:1050000:C:T", 0)
    assert np.isnan(z) and imputed == 0
    dropped = [
        record.getMessage()
        for record in caplog.records
        if "dropped fill 1:1050000:C:T" in record.getMessage()
    ]
    assert len(dropped) == 2 and all(m.endswith("duplicate_conflicting") for m in dropped)
    assert sorted(round(float(m.split("z=")[1].split(",")[0]), 6) for m in dropped) == [
        1.767842,
        2.949039,
    ]


@pytest.mark.parametrize("agree", [False, True], ids=["conflicting-fills", "agreeing-fills"])
def test_a_cell_two_overlapping_blocks_fill_is_counted_as_the_mask_holds_it(
    tmp_path: Path,
    observed_store: Path,
    ld_panel: Path,
    monkeypatch: pytest.MonkeyPatch,
    agree: bool,
):
    """Two blocks both fill a1 at 1:1050000:C:T, which is no endpoint of either.
    Different blocks fill it differently (the cell is cleared); a second copy of
    the same block fills it alike (the cell is kept, once). Either way the
    declared imputed total is the mask's count, not the blocks' sum (#362)."""
    _stub_fits(monkeypatch)
    if agree:  # the fixture's own block under another name: the same fill, same SE
        variants = [
            ("1:900000:A:G", 0.35, 900_000), ("1:950000:A:C", 0.32, 950_000),
            ("1:1000000:A:G", 0.30, 1_000_000), ("1:1050000:C:T", 0.40, 1_050_000),
            ("1:1100000:A:C", 0.45, 1_100_000),
        ]
        write_ld_block(ld_panel / "EUR" / "1", "900000-1300001", variants, seed=0)
    else:
        variants = [
            ("1:1000000:A:G", 0.30, 1_000_000), ("1:1050000:C:T", 0.40, 1_050_000),
            ("1:1100000:A:C", 0.45, 1_100_000),
        ]
        write_ld_block(ld_panel / "EUR" / "1", "1000000-1100000", variants, seed=2)
    blocks = list_all_blocks(ld_panel, "EUR", "1")
    assert [len(b.snp_ids) for b in blocks] == [len(variants), 5]  # fixture first
    assert shared_endpoints(blocks) == {}
    dst = tmp_path / "comp.opengwasdb"

    complete_dense_store(
        observed_store, dst, PanelSource(ld_panel, ancestry="EUR"),
        CompletionOptions(min_cor=0.0, release_id="comp-v1"),
    )

    assert _cell(dst, "1:1050000:C:T", 0)[1] == int(agree)  # meaningful before compared
    declared, masked = declared_and_masked(dst / "analyses.tsv", dst)
    assert masked == [int(agree), 0]
    assert declared == masked


def test_a_candidate_with_no_usable_se_is_not_a_fill(monkeypatch: pytest.MonkeyPatch):
    """A panel frequency of 0 gives a candidate no SE: it is not stored as a
    fill, and it is counted missing, as every candidate Admission would not
    store is. The imputation itself is stubbed, so only that rule decides."""
    from opengwasdb.completion import block

    imputed = np.array([2.0, 1.5, 0.8, 0.6])
    monkeypatch.setattr(block, "impute_z_block", lambda *args, **kwargs: (imputed, 0.9))
    z = np.array([2.0, 1.5, np.nan, np.nan])
    se = np.array([0.1, 0.12, np.nan, np.nan])
    eaf = np.array([0.3, 0.4, 0.2, 0.0])

    result = block.complete_block_for_analysis(
        z, se, eaf, np.arange(4) * 1000, np.eye(4), np.ones(4),
        min_cor=0.0, region_cap_bp=None,
    )

    assert result.pearson_r == 0.9
    assert [fill[0] for fill in result.fills] == [2]
    assert result.n_missing == 1



def _completion_record(store: Path) -> dict:
    return open_store(store).manifest.provenance["completion"]


class TestLdPanelIdentity(checks.PanelIdentityTests):
    """A completion records the panel it read, not a constant (#327)."""

    @pytest.fixture
    def ways(self, observed_store, monkeypatch):
        """The three callables `panel_identity_checks` runs a Dense completion through."""

        def complete(dst, panel, name=None):
            return complete_dense_store(
                observed_store, dst, PanelSource(panel, ancestry="EUR", name=name),
                CompletionOptions(min_cor=0.0),
            ).output_path

        interrupt = checks.interrupting(complete, complete_module, monkeypatch)
        return complete, interrupt, resume_dense_completion

    def test_the_cli_records_the_path_as_typed(
        self, tmp_path, observed_store, ld_panel, monkeypatch
    ):
        from typer.testing import CliRunner

        from opengwasdb.cli.main import app

        monkeypatch.chdir(ld_panel.parent)
        typed = f"./{ld_panel.name}/"
        dst = tmp_path / "typed.opengwasdb"
        done = CliRunner().invoke(
            app,
            ["complete-dense", str(observed_store), str(dst), "--ld-panel", typed,
             "--min-cor", "0.0"],
        )
        assert done.exit_code == 0, done.output
        assert _completion_record(dst)["ld_panel_path"] == typed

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


class TestCompletionRecordMerge:
    def test_a_source_completion_record_is_merged_not_replaced(
        self, tmp_path, observed_store, ld_panel
    ):
        path = observed_store / "manifest.json"
        manifest = json.loads(path.read_text())
        manifest["provenance"]["completion"] = {"carried_from_source": 1}
        path.write_text(json.dumps(manifest))
        result = complete_dense_store(
            observed_store, tmp_path / "a.opengwasdb", PanelSource(ld_panel, ancestry="EUR"),
            CompletionOptions(min_cor=0.0),
        )
        record = _completion_record(result.output_path)
        assert record["carried_from_source"] == 1
        assert record["ld_panel_digest"]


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

    def test_a_completion_that_records_its_panel_passes_clean(self, completed_store):
        assert _completion_record(completed_store)["ld_panel_digest"]
        assert self._said(completed_store, "completion.ld_panel") == {"errors": [], "warnings": []}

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
