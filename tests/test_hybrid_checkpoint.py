"""Phase-granularity checkpoint and resume for the Hybrid build (issue #227).

**The byte-identity contract these tests prove.** A resumed build's store
decodes exactly as an uninterrupted build's does: every zarr array (dtype,
shape, values, NaN-aware), the same encodings, and the same `manifest.json` and
`analyses.tsv` apart from `created_at`. Compressed chunk *bytes* are not the
oracle: Blosc produces different-but-equivalent streams for identical input in
different processes (#230/#231), so the comparison is on what the store decodes
to -- `assert_hybrid_stores_match`, which is also what the Hybrid suite's own
serial-versus-parallel comparisons use.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from store_assertions import assert_hybrid_stores_match
from test_hybrid_build import (
    _hybrid_manifest,
    _write_reference_artifact,
)

from opengwasdb.layouts.hybrid import build as hybrid_build
from opengwasdb.layouts.hybrid.build import build_hybrid_from_vcf_manifest, resume_hybrid_build
from opengwasdb.layouts.hybrid.checkpoint import (
    CHECKPOINT_FORMAT_VERSION,
    checkpoint_dir_for,
)
from opengwasdb.validation import validate_store


def _fixture(tmp_path: Path) -> tuple[Path, Path]:
    """The manifest and panel-only reference this module's builds share.

    A panel-only reference is the interesting shape: the off-panel variant is
    unknown until Pass 2, so the fold has real work to record.
    """
    manifest = _hybrid_manifest(tmp_path)
    return manifest, _write_reference_artifact(tmp_path, manifest, panel_only=True)


def _build(manifest: Path, reference: Path, store: Path, **overrides: object):
    """Build one store from the fixture, with whatever flags a test needs."""
    return build_hybrid_from_vcf_manifest(
        manifest, store, variant_reference=reference, store_id="s", release_id="r", **overrides
    )


def _crashing_fit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the joint SE fit fail, the phase OGS-00011 died in (#226).

    Injected *after* the Overflow frequency plane has been written, so a
    partially written ragged group exists when the resume starts -- the state a
    real failure leaves.
    """

    def _explode(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("simulated crash in the joint SE fit")

    monkeypatch.setattr(hybrid_build, "_fit_joint_se", _explode)


def _failed_checkpointed_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, name: str = "resumed.opengwasdb"
) -> Path:
    """Build the fixture with --checkpoint until the joint SE fit fails.

    Returns the store path the failed run never published, with the injected
    failure undone so the caller can resume the real build.
    """
    manifest, reference = _fixture(tmp_path)
    store = tmp_path / name
    _crashing_fit(monkeypatch)
    with pytest.raises(RuntimeError, match="simulated crash in the joint SE fit"):
        _build(manifest, reference, store, checkpoint=True)
    monkeypatch.undo()
    return store


def _cli_args(manifest: Path, reference: Path, store: Path, *extra: str) -> list[str]:
    """The `build-hybrid` command line this module's CLI tests use."""
    return [
        "build-hybrid", str(manifest), str(store),
        "--variant-reference", str(reference), "--admission-record", f"{store}.admission",
        *extra,
    ]


def _dir_bytes(path: Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def _assert_manifests_match(before: Path, after: Path) -> None:
    """Both manifests equal apart from `created_at`, as byte-identity defines.

    `assert_hybrid_stores_match` covers every decoded array, the variant
    tables and `analyses.tsv` but deliberately skips the manifests, whose
    `created_at` always differs. This is the other half of the contract, and
    the same comparison the real-data evidence's `verify_227.py` makes.
    """
    for name in ("manifest.json", "dense/manifest.json"):
        one = json.loads((before / name).read_text(encoding="utf-8"))
        two = json.loads((after / name).read_text(encoding="utf-8"))
        one.pop("created_at", None)
        two.pop("created_at", None)
        assert one == two, name


@pytest.fixture(scope="module")
def plain_build(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, Path]:
    """The fixture's inputs and the store an uninterrupted build makes of them, which
    every resumed or checkpointed build here must match. Read it, never write it."""
    root = tmp_path_factory.mktemp("plain")
    manifest, reference = _fixture(root)
    plain = root / "plain.opengwasdb"
    _build(manifest, reference, plain)
    return manifest, reference, plain


class TestCheckpointedBuild:
    def test_checkpointed_build_matches_uninterrupted_and_clears_up(
        self, tmp_path, plain_build
    ):
        """A build with --checkpoint that succeeds is the same store, and leaves
        no checkpoint behind: the retained state is removed once it has been
        published."""
        manifest, reference, plain = plain_build

        checked = tmp_path / "checked.opengwasdb"
        _build(manifest, reference, checked, checkpoint=True)

        assert not checkpoint_dir_for(checked).exists()
        assert list(plain.parent.glob(f".{plain.name}.hybridspill.*")) == []
        assert list(tmp_path.glob(f".{checked.name}.hybridspill.*")) == []
        assert_hybrid_stores_match(plain, checked)
        _assert_manifests_match(plain, checked)


    def test_partial_pass2_resumes_from_scratch_and_matches(
        self, tmp_path, monkeypatch, plain_build
    ):
        """A crash inside Pass 2 leaves no phase recorded, so the resume routes
        every study again -- over a spill directory whose partial plates it must
        not read as if a study had been routed already."""
        manifest, reference, plain = plain_build

        store = tmp_path / "pass2.opengwasdb"
        calls = {"n": 0}
        real_column = hybrid_build._resolve_column_hybrid

        def _crash_second_study(*args: object, **kwargs: object):
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("simulated crash during Pass 2")
            return real_column(*args, **kwargs)

        monkeypatch.setattr(hybrid_build, "_resolve_column_hybrid", _crash_second_study)
        with pytest.raises(RuntimeError, match="simulated crash during Pass 2"):
            _build(manifest, reference, store, checkpoint=True, n_workers=1)
        monkeypatch.undo()

        checkpoint_dir = checkpoint_dir_for(store)
        assert not (checkpoint_dir / "pass2.done").exists()
        resume_hybrid_build(checkpoint_dir)
        assert validate_store(store).ok
        assert_hybrid_stores_match(plain, store)
        _assert_manifests_match(plain, store)


class TestRefusals:
    def _failed_build(self, tmp_path, monkeypatch) -> Path:
        return _failed_checkpointed_build(tmp_path, monkeypatch, name="refused.opengwasdb")

    def test_absent_build_params_is_refused(self, tmp_path, monkeypatch):
        store = self._failed_build(tmp_path, monkeypatch)
        checkpoint_dir = checkpoint_dir_for(store)
        (checkpoint_dir / "build_params.json").unlink()

        with pytest.raises(FileNotFoundError, match="build_params.json is absent"):
            resume_hybrid_build(checkpoint_dir)

    def test_missing_format_version_is_refused(self, tmp_path, monkeypatch):
        store = self._failed_build(tmp_path, monkeypatch)
        checkpoint_dir = checkpoint_dir_for(store)
        path = checkpoint_dir / "build_params.json"
        params = json.loads(path.read_text(encoding="utf-8"))
        del params["format_version"]
        path.write_text(json.dumps(params), encoding="utf-8")

        with pytest.raises(ValueError, match="records no format version"):
            resume_hybrid_build(checkpoint_dir)


    def test_an_older_format_checkpoint_is_refused(self, tmp_path, monkeypatch):
        """An older record is refused, never reinterpreted.

        Format 1 (opengwasdb#331) was written before a declared MAF floor dropped
        the rows it could not judge, so its spills can hold the monomorphic and
        blank-frequency associations that flooded a common-variant Store. Format 2
        (opengwasdb#357) records its Pass 2 counts in a shape that predates
        Association Admission's reasons. Format 4 records no count of what Pass 2
        left out for an SE above float16's range (opengwasdb#338). Format 5 records
        no lift-collision identities (opengwasdb#325). Format 6 records no lift into
        a GRCh38 gap (opengwasdb#410, #261). Formats 6 and 7, past the fold under a
        reference that names rsids, record the names that reference left blank,
        unharvested, and null conflict counts (opengwasdb#258). A resume must refuse
        each outright.
        """
        store = self._failed_build(tmp_path, monkeypatch)
        checkpoint_dir = checkpoint_dir_for(store)
        # Fixture first: a real checkpoint with real spills is what an older
        # record is; refusing an empty directory would prove nothing.
        assert _dir_bytes(checkpoint_dir / "spill") > 0

        path = checkpoint_dir / "build_params.json"
        params = json.loads(path.read_text(encoding="utf-8"))
        assert params["format_version"] == CHECKPOINT_FORMAT_VERSION
        for older in range(1, CHECKPOINT_FORMAT_VERSION):
            params["format_version"] = older
            path.write_text(json.dumps(params), encoding="utf-8")

            with pytest.raises(ValueError, match=f"records format version {older}"):
                resume_hybrid_build(checkpoint_dir)
            assert not store.exists(), "a refused resume publishes nothing"

    def test_a_recorded_axis_without_its_lifted_away_keys_is_refused(self, tmp_path):
        """A current-format checkpoint always writes the keys a lift placed where no
        Store row can be, an empty file when none; a missing one is a torn record,
        and reading it as empty would publish uncounted alt-contig ALIDs (#376)."""
        from opengwasdb.layouts.hybrid.build import _recorded_lifted_away
        from opengwasdb.layouts.hybrid.checkpoint import CheckpointState

        state = CheckpointState(path=tmp_path, params={}, completed=())
        with pytest.raises(ValueError, match="axis_lifted_away.tsv.*Start the build again"):
            _recorded_lifted_away(state)
        (tmp_path / "axis_lifted_away.tsv").write_text("", encoding="utf-8")
        assert _recorded_lifted_away(state) == {}

    def test_a_recorded_lifted_away_key_keeps_its_reason(self, tmp_path):
        """Each key is read back with the reason its rows are counted under (#410): a key
        with no reason is refused, since the record could not say why it was dropped."""
        from opengwasdb.layouts.hybrid.build import _recorded_lifted_away
        from opengwasdb.layouts.hybrid.checkpoint import CheckpointState

        state = CheckpointState(path=tmp_path, params={}, completed=())
        path = tmp_path / "axis_lifted_away.tsv"
        path.write_text("1:5:A:G\tin_assembly_gap\n5:9:C:T\tlift_off_primary\n", encoding="utf-8")
        assert _recorded_lifted_away(state) == {
            "1:5:A:G": "in_assembly_gap", "5:9:C:T": "lift_off_primary",
        }
        path.write_text("1:5:A:G\n", encoding="utf-8")
        with pytest.raises(ValueError, match="not a key and a reason"):
            _recorded_lifted_away(state)

    def test_torn_phase_record_is_refused(self, tmp_path, monkeypatch):
        """A marker set with a gap cannot come from a build this code ran."""
        store = self._failed_build(tmp_path, monkeypatch)
        (checkpoint_dir_for(store) / "pass2.done").unlink()

        with pytest.raises(ValueError, match="torn phase record"):
            resume_hybrid_build(checkpoint_dir_for(store))


    def test_a_changed_input_is_refused(self, tmp_path, monkeypatch):
        """The build is a build of these inputs: an edited reference invalidates
        every value the checkpoint measured."""
        store = self._failed_build(tmp_path, monkeypatch)
        manifest, reference = _fixture(tmp_path)
        reference.touch()

        with pytest.raises(ValueError, match="has changed since"):
            resume_hybrid_build(checkpoint_dir_for(store))

        with pytest.raises(ValueError, match="inputs"):
            build_hybrid_from_vcf_manifest(
                manifest, store, variant_reference=reference, store_id="s", release_id="r",
                resume=True,
            )

    def test_a_missing_plate_is_refused(self, tmp_path, monkeypatch):
        store = self._failed_build(tmp_path, monkeypatch)
        (checkpoint_dir_for(store) / "spill" / "0.ovf.npz").unlink()

        with pytest.raises(ValueError, match="missing or has a truncated"):
            resume_hybrid_build(checkpoint_dir_for(store))


    def test_a_checkpoint_without_a_staged_release_is_refused(self, tmp_path, monkeypatch):
        store = self._failed_build(tmp_path, monkeypatch)
        checkpoint_dir = checkpoint_dir_for(store)
        shutil.rmtree(checkpoint_dir / "staged")

        with pytest.raises(FileNotFoundError, match="no staged release"):
            resume_hybrid_build(checkpoint_dir)


    def test_a_plain_build_refuses_an_existing_checkpoint(self, tmp_path, monkeypatch):
        """A build for that destination is either the resume of the checkpoint
        beside it or an explicit `--overwrite`: doing neither would orphan the
        only copy of a released build's Dense Component. Without a checkpoint
        directory this check says nothing (every other test here covers that)."""
        store = self._failed_build(tmp_path, monkeypatch)
        manifest, reference = _fixture(tmp_path)

        with pytest.raises(FileExistsError) as refused:
            _build(manifest, reference, store)
        assert "resume_hybrid_build" in str(refused.value)
        assert "--overwrite" in str(refused.value)
        assert checkpoint_dir_for(store).exists()

        assert _build(manifest, reference, store, overwrite=True).n_overflow == 1
        assert not checkpoint_dir_for(store).exists()


class TestCli:

    def test_cli_resume_may_change_n_workers(self, tmp_path, monkeypatch, plain_build):
        """`--resume` compares the parameters it is given, and `--n-workers` is
        the one it must let through: the resumed run spreads the phases it
        re-enters across two workers and still writes the same store."""
        from typer.testing import CliRunner

        from opengwasdb.cli.main import app

        manifest, reference, plain = plain_build

        store = tmp_path / "cli.opengwasdb"
        args = _cli_args(manifest, reference, store, "--store-id", "s", "--release-id", "r")

        _crashing_fit(monkeypatch)
        crashed = CliRunner().invoke(app, [*args, "--checkpoint", "--n-workers", "1"])
        assert crashed.exit_code != 0, crashed.output
        monkeypatch.undo()

        resumed = CliRunner().invoke(app, [*args, "--resume", "--n-workers", "2"])
        assert resumed.exit_code == 0, resumed.output
        assert validate_store(store).ok
        assert_hybrid_stores_match(plain, store)
        _assert_manifests_match(plain, store)


