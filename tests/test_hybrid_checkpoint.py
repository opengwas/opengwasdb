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
import os
import shutil
from pathlib import Path
from typing import Any

import pytest
from eaf_fixtures import dense_manifest, frequencies, panel_alids, reference_table
from store_assertions import assert_hybrid_stores_match
from test_eaf_orientation_build import _PANEL_SOURCE, _evidence, _one_study_four_times
from test_hybrid_build import (
    _hybrid_manifest,
    _write_reference_artifact,
)

import opengwasdb.readers.ssf_strand as ssf_strand
from opengwasdb.completion.hybrid_checkpoint import (
    Finalisation,
    FinalisationRefused,
    RunLock,
    recover_staging,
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
    written = tmp_path / "panel-only.variant-ref.tsv.gz"
    if written.exists():
        # Written once: a second write differs in its gzip header, and a build records
        # the digest of the reference it read (`build_inputs`, ADR 0112 §3).
        return manifest, written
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
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, name: str = "resumed.opengwasdb",
    inputs: tuple[Path, Path] | None = None,
) -> Path:
    """Build the fixture with --checkpoint until the joint SE fit fails.

    Returns the store path the failed run never published, with the injected
    failure undone so the caller can resume the real build.
    """
    manifest, reference = inputs if inputs is not None else _fixture(tmp_path)
    store = tmp_path / name
    _crashing_fit(monkeypatch)
    with pytest.raises(RuntimeError, match="simulated crash in the joint SE fit"):
        _build(manifest, reference, store, checkpoint=True)
    monkeypatch.undo()
    return store



def _dir_bytes(path: Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())



def _assert_manifests_match(
    before: Path, after: Path, *, inputs: dict[str, tuple[Any, Any]] | None = None
) -> None:
    """Both manifests equal apart from `created_at`, as byte-identity defines, and
    apart from the `build_inputs` keys `inputs` names, each as the two builds were given.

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
        for key, (first, second) in (inputs or {}).items():
            if "build_inputs" in one.get("provenance", {}):
                assert (one["provenance"]["build_inputs"].pop(key),
                        two["provenance"]["build_inputs"].pop(key)) == (first, second), key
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
        shared: list[bool] = []
        monkeypatch.setattr(
            hybrid_build, "_resolve_column_hybrid",
            lambda *args, **kwargs: shared.append(ssf_strand._KEPT is not None)
            or real_column(*args, **kwargs))
        resume_hybrid_build(checkpoint_dir)
        assert shared and all(shared), "a resumed build settles each file once too (ADR 0127)"
        assert validate_store(store).ok
        assert_hybrid_stores_match(plain, store)
        _assert_manifests_match(plain, store)


    def test_a_resume_keeps_which_analyses_hold_the_panels_frequencies(
        self, tmp_path, monkeypatch
    ):
        """The orientation evidence a resume restores from its checkpoint still says which
        Analyses' frequencies are the LD panel's (ADR 0123): a resumed release otherwise
        kept `eaf_source=reference_panel` in `analyses.tsv` and lost the marker from its
        provenance."""
        freqs = frequencies(seed=3)
        sources = _one_study_four_times(tmp_path, freqs)
        manifest = dense_manifest(tmp_path / "build.tsv", sources, _PANEL_SOURCE)
        settings = dict(
            reference_panel=panel_alids(tmp_path / "panel.txt", freqs), store_id="s",
            release_id="r", eaf_reference=reference_table(tmp_path / "reference.tsv", freqs),
        )
        plain = tmp_path / "plain.opengwasdb"
        build_hybrid_from_vcf_manifest(manifest, plain, **settings)
        assert [e.get("eaf_source") for e in _evidence(plain).values()] == [
            None, *_PANEL_SOURCE.values()], "fixture: the uninterrupted build marks them"

        def _fail(*_args: object, **_kwargs: object) -> None:
            raise RuntimeError("simulated crash after the plan")

        store = tmp_path / "resumed.opengwasdb"
        monkeypatch.setattr(hybrid_build, "_dense_bands_phase", _fail)
        with pytest.raises(RuntimeError, match="simulated crash after the plan"):
            build_hybrid_from_vcf_manifest(manifest, store, checkpoint=True, **settings)
        monkeypatch.undo()
        checkpoint_dir = checkpoint_dir_for(store)
        assert (checkpoint_dir / "orientation.done").exists(), "fixture: evidence recorded"

        resume_hybrid_build(checkpoint_dir)

        assert validate_store(store).ok
        assert_hybrid_stores_match(plain, store)
        _assert_manifests_match(plain, store)

    def test_an_older_checkpoints_evidence_holds_no_panel_frequencies(self):
        """A checkpoint written before ADR 0123 records no `panel_frequencies`: none of its
        Analyses was marked, so each restores as the study's own frequencies."""
        payload = {
            "method": "reference_panel", "reference_id": "ref", "reference_checksum": "c",
            "n_reference_variants": 900, "n_sites": 900, "min_overlap": 500,
            "min_variance": 0.001,
            "evidence": [{"analysis_id": "a", "outcome": "passed", "n_overlap": 900,
                          "r": "0.99", "stores_eaf": True, "note": ""}],
        }

        (evidence,) = hybrid_build._report_from_payload(payload).evidence

        assert evidence.panel_frequencies is False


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
        unharvested, and null conflict counts (opengwasdb#258). Format 9's Admission
        parts have no `lift_reference_changed` count and dropped what `admission/18`
        keeps (opengwasdb#540). Format 10's spills lack the rows its harmoniser placed
        nowhere that `admission/18` keeps where dbSNP confirms them, and its parts have no
        `hm_unplaced_verified` count (opengwasdb#542). Format 11's hold the lifted rows whose
        rsid dbSNP places far away, which `admission/18` now drops as `lift_rsid_disagrees`
        (opengwasdb#543). A resume must refuse each outright.
        """
        store = self._failed_build(tmp_path, monkeypatch)
        checkpoint_dir = checkpoint_dir_for(store)
        # Fixture first: a real checkpoint with real spills is what an older
        # record is; refusing an empty directory would prove nothing.
        assert _dir_bytes(checkpoint_dir / "spill") > 0

        path = checkpoint_dir / "build_params.json"
        params = json.loads(path.read_text(encoding="utf-8"))
        assert params["format_version"] == CHECKPOINT_FORMAT_VERSION
        assert CHECKPOINT_FORMAT_VERSION > 11  # formats 9, 10 and 11 are among the older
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


# ── The Hybrid completion's finalisation record (#594, `completion.hybrid_checkpoint`) ──
# Its rules on files alone; the completion's interruptions are `test_cpra_hybrid_resume`'s,
# `test_cpra_hybrid_bands`' and `test_cpra_hybrid_finalisation`'s. The
# Hybrid build's checkpoint above and the completion's record are separate contracts.


def _begun(tmp_path: Path) -> tuple[Finalisation, Path]:
    """A record begun over a staged release holding a Dense manifest and a band shard."""
    checkpoint, work = tmp_path / "checkpoint", tmp_path / ".dst.tmp.1"
    checkpoint.mkdir()
    (work / "dense").mkdir(parents=True)
    (work / "dense" / "manifest.json").write_text("{}")
    (work / "dense" / "shard").write_bytes(b"\0" * 8)
    fin = Finalisation(checkpoint, work, RunLock(checkpoint))
    fin.claimed()
    fin.begin({"package": "x"}, {})
    return fin, work


def test_a_unit_that_changes_a_file_it_does_not_declare_is_refused(tmp_path: Path) -> None:
    """A unit may change only the files it declares (`Stage.modifies`) and remove only under
    its prefixes (`Stage.removes`): its replay could put nothing else back. Changing another,
    or removing one, fails the run before the unit is recorded done."""
    fin, work = _begun(tmp_path)
    fin.enter("dense_bands")
    fin.complete("dense_bands")
    fin.enter("dense_records")
    (work / "dense" / "shard").write_bytes(b"\1" * 9)
    with pytest.raises(RuntimeError, match="dense_records rewrote dense/shard undeclared"):
        fin.complete("dense_records")
    assert fin.done("dense_records") is None
    (work / "dense" / "shard").unlink()
    with pytest.raises(RuntimeError, match="dense_records removed dense/shard undeclared"):
        fin.complete("dense_records")
    fin.lock.release()


def test_a_resume_past_the_side_tables_reads_back_only_its_bands_counts(tmp_path: Path) -> None:
    """Once the side tables are written (``dense_bands`` done), a resume needs of each band's
    record only its counts: the fields it is told it has no use for -- the band's side-table
    entries, megabytes a band at scale -- are neither read nor kept, and the bytes it reads
    back count only what it read (#594 review). The band's files are still held to the
    record: a shard truncated since is refused by name."""
    import numpy as np

    from opengwasdb.completion.hybrid_checkpoint import BandRecords

    fin, work = _begun(tmp_path)
    fin.enter("dense_bands")
    entries = np.random.default_rng(0).random(1 << 17)  # 1 MiB of side-table entries
    fin.bands().write(0, {"counts": np.arange(4), "table": entries},
                      [work / "dense" / "shard"], work)
    fin.complete("dense_bands")
    fin.lock.release()
    record = fin.bands().path(0)
    assert record.stat().st_size > entries.nbytes, "fixture: the entries dominate the record"

    resumed = Finalisation(fin.checkpoint, work, RunLock(fin.checkpoint))
    resumed.claimed()
    with resumed.retained():
        recorded = resumed.enter_bands(1, unread={"table"})
    assert sorted(recorded[0]) == sorted(["counts", BandRecords.FILES, BandRecords.BAND])
    assert recorded[0]["counts"].tolist() == [0, 1, 2, 3]
    markers = sum((fin.dir / f"{s}.json").stat().st_size for s in ("dense_merge", "dense_bands"))
    assert resumed.ledger.reread_bytes - markers < entries.nbytes // 8
    resumed.lock.release()

    (work / "dense" / "shard").write_bytes(b"\0" * 4)
    again = Finalisation(fin.checkpoint, work, RunLock(fin.checkpoint))
    again.claimed()
    with pytest.raises(FinalisationRefused, match="dense/shard, which a finished unit wrote"):
        with again.retained():
            again.enter_bands(1, unread={"table"})
    again.lock.release()

def test_nothing_is_recorded_once_the_package_is_not_the_code_this_process_loaded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A process's code is what its package's files held as it loaded the finalisation's
    writer. With one of them switched since -- its size the same, an editable checkout moved
    to another revision -- a finalisation is neither opened, begun, nor any unit of it
    recorded, nor its release published: what the process wrote is not what its files say,
    nor what a record bound to their digest would claim (#594 review). Put back as it was,
    the run goes on. Nor is the code's digest read from them."""
    from opengwasdb.completion import hybrid_checkpoint as hc

    package = tmp_path / "package"
    package.mkdir()
    writer = package / "writer.py"
    writer.write_text("A = 1\n")
    monkeypatch.setattr(hc, "_PACKAGE", package)
    monkeypatch.setattr(hc, "_LOADED", hc._package_listing())
    assert list(hc._LOADED) == ["writer.py"], "fixture: the package loaded"
    # Bytecode a first run writes, as a fresh checkout's does (CI's), is not the code: the
    # process is still the one that loaded it, and the digest a resume binds to is the same.
    digest = hc.implementation.__wrapped__()
    (package / "__pycache__").mkdir()
    (package / "__pycache__" / "writer.cpython-312.pyc").write_bytes(b"\0" * 16)
    (package / "__pycache__" / "writer.f-1.py312.nbi").write_bytes(b"\0" * 16)  # a JIT's
    (package / "stray.pyc").write_bytes(b"\0" * 16)
    hc.require_loaded()
    assert hc.implementation.__wrapped__() == digest
    loaded = writer.stat()
    fin, work = _begun(tmp_path)
    fin.enter("dense_bands")
    writer.write_text("A = 2\n")
    switched = "is not the code this process loaded: writer.py is now 6 bytes"
    with pytest.raises(hc.ImplementationChanged, match=switched):
        fin.complete("dense_bands")
    assert fin.done("dense_bands") is None and not (fin.dir / "dense_bands.json").exists()
    with pytest.raises(hc.ImplementationChanged, match=switched):
        fin.publishing()
    assert not (fin.dir / hc._PUBLISHING).exists()
    writer.write_text("A = 1\n")
    os.utime(writer, ns=(loaded.st_atime_ns, loaded.st_mtime_ns))
    fin.complete("dense_bands")
    assert fin.done("dense_bands") == {}
    fin.lock.release()

    writer.write_text("A = 2\n")
    other = tmp_path / "other"
    other.mkdir()
    first = Finalisation(other, work, RunLock(other))
    with pytest.raises(hc.ImplementationChanged, match=switched):
        first.begin({"package": "x"}, {})
    assert not first.dir.exists()
    # Nor is the code's digest taken from files that are not the code running.
    monkeypatch.setattr(hc, "implementation", hc.implementation.__wrapped__)
    with pytest.raises(hc.ImplementationChanged, match=switched):
        hc.implementation()
    resumed = Finalisation(fin.checkpoint, work, RunLock(fin.checkpoint))
    resumed.claimed()
    with pytest.raises(hc.ImplementationChanged, match=switched), resumed.retained():
        pass
    assert (fin.checkpoint / hc.STAGED_DIR / "dense" / "shard").is_file(), "handed back"
    resumed.lock.release()


def test_a_checkpoint_without_a_begun_record_resumes_from_its_blocks(tmp_path: Path) -> None:
    """A run killed before its record was written leaves markers and a staged release no
    resume can trust: the resume removes both and starts the finalisation again; a #569
    checkpoint, which holds neither, resumes from its blocks as it did. A second run on a
    checkpoint is refused while the first holds it."""
    checkpoint = tmp_path / "checkpoint"
    (checkpoint / "finalisation").mkdir(parents=True)
    (checkpoint / "finalisation" / "dense_merge.json").write_text("{}")
    (checkpoint / "staged").mkdir()
    lock = RunLock(checkpoint)
    assert recover_staging(checkpoint, tmp_path / "dst", lock) is None
    assert sorted(p.name for p in checkpoint.iterdir()) == []
    with pytest.raises(FileExistsError, match="Another complete-hybrid"):
        RunLock(checkpoint).acquire()
    lock.release()
    assert recover_staging(checkpoint, tmp_path / "dst", RunLock(checkpoint)) is None


def test_a_run_lock_outlives_its_checkpoint_and_is_the_file_beside_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The lock a run holds for its destination is a file beside the checkpoint (#594
    review): removing the checkpoint does not let a second run in, its holder removes it as
    it lets go, and a run that opened it just as its last holder removed it locks the file
    there now -- gone, or made again by another run -- not the one removed."""
    import fcntl

    from opengwasdb.completion import hybrid_checkpoint

    checkpoint = tmp_path / ".dst.checkpoint"
    checkpoint.mkdir()
    lock = RunLock(checkpoint)
    lock.acquire()
    shutil.rmtree(checkpoint)
    with pytest.raises(FileExistsError, match="Another complete-hybrid"):
        RunLock(checkpoint).acquire()
    other = RunLock(tmp_path / ".other.checkpoint")  # another destination, not held
    other.acquire()
    other.release()
    lock.release()
    path = hybrid_checkpoint.lock_path(checkpoint)
    assert not path.exists()

    real = fcntl.flock
    for made_again in (False, True):
        replaced: list[int] = []

        def let_go_meanwhile(
            fd: int, op: int, replaced: list[int] = replaced, made_again: bool = made_again,
        ) -> None:
            if not replaced:
                replaced.append(1)
                path.unlink()  # its last holder lets go between this run's open and lock,
                if made_again:  # and another run opens the path, making the file again
                    path.touch()
            real(fd, op)

        monkeypatch.setattr(hybrid_checkpoint.fcntl, "flock", let_go_meanwhile)
        late = RunLock(checkpoint)
        late.acquire()
        assert replaced and late.fd is not None
        assert os.fstat(late.fd).st_ino == path.stat().st_ino, "the file there now"
        monkeypatch.undo()
        with pytest.raises(FileExistsError, match="Another complete-hybrid"):
            RunLock(checkpoint).acquire()
        late.release()

    # A process forked while the lock was held -- a worker a run could not join, its second
    # Ctrl-C cutting the wait short -- holds it too: its holder letting go leaves the file,
    # so no run takes the destination while that process can still write; once it exits,
    # the next run does, and removes the file as it lets go.
    import multiprocessing

    lock = RunLock(checkpoint)
    lock.acquire()
    done_r, done_w = os.pipe()
    child = multiprocessing.get_context("fork").Process(
        target=os.read, args=(done_r, 1))  # holds the inherited lock until told to go
    child.start()
    try:
        lock.release()
        assert path.exists(), "the file a living process holds is kept"
        with pytest.raises(FileExistsError, match="Another complete-hybrid"):
            RunLock(checkpoint).acquire()
    finally:
        os.write(done_w, b"x")
        child.join(30)
        os.close(done_r)
        os.close(done_w)
    assert child.exitcode == 0
    after = RunLock(checkpoint)
    after.acquire()
    after.release()
    assert not path.exists()
