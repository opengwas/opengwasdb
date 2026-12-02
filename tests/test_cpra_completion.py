"""Reference Completion of a 0.4.0 source writes 0.4.0 (#517; store-format §2, §13 "Completing
a 0.4.0 release", §21.4).

The builders' study (`tests/test_cpra_builds.py`, on the genome `tests/cpra_genome.py`
describes) is built at 0.4.0 and completed against a one-block panel worked by hand. The fit is
replaced by a projection on the block's first eigenvector, so every imputed value below is
arithmetic on the panel, never what the completion computed:

- The block's LD is all ones, so its one eigenvector is ``s / sqrt(6)``, ``s`` each row's sign
  once it is placed for ALT: ``-1`` for a row whose `EA` is its CPRA's REF (negated), ``+1``
  otherwise. Projecting the observed z on it imputes ``s_i * sum(s_j z_j) / n_observed``.
- Analysis ``a`` observes three panel rows: ``1:100003:T:C`` (z 5, `EA` C = ALT, s +1),
  ``1:100011:C:T`` (z -2, `EA` C = REF, s -1) and the deletion the panel spells
  ``1:100005:A:AA`` with REF ``AA``, which is the source's ``1:100004:CA:C`` (z 2, `EA` A = ALT,
  s +1). So ``sum(s_j z_j) / 3 = (5 + 2 + 2) / 3 = 3``.
- It imputes ``1:100016:A:G`` (`EA` A = REF at 100016, s -1): z = -3, its EAF the complement of
  the panel's 0.2, 0.8; and ``1:100021:A:G`` (`EA` G = ALT): z = +3, EAF 0.2.
- Unflipped, ``1:100011:C:T`` would add -2, not +2, and every imputed |z| would be 5/3.
- SE is the scalar-N model: every panel frequency here is 0.2 or 0.8, so
  ``2 p (1 - p) = 0.32`` throughout and an imputed SE is the median observed SE, 0.1.
- ``1:100022:A:G`` has neither allele the genome's base (C): no CPRA, counted
  ``allele_not_reference`` (owner's ruling, 28 Nov 2026), never complemented.
"""

from __future__ import annotations

import errno
import json
import multiprocessing
import os
import resource
import shutil
import threading
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from ogquery.cpra_query import RsidAliasWarning
from ogquery.genome import ByteGenome, ByteGenomeMismatch, sidecar_path
from ogquery.release import open_release

from opengwasdb.completion.checkpoint import (
    CPRA_CHECKPOINT_FORMAT,
    PREPARED_PANEL_DIR,
    checkpoint_dir_for,
)
from opengwasdb.completion.genome import (
    ByteGenomeNotTheSources,
    ByteGenomeRequired,
    OlderSourceRefused,
    completion_genome,
)
from opengwasdb.completion.ld_panel import (
    PanelSource,
    load_block,
    load_ld_eigenvectors,
    panel_digest,
    panel_input_files,
)
from opengwasdb.completion.options import CompletionOptions
from opengwasdb.layouts.dense.complete import complete_dense_store, resume_dense_completion
from opengwasdb.layouts.ragged.complete import complete_ragged_store, resume_ragged_completion
from opengwasdb.model.ld_panel_files import (
    PanelInputChanged,
    PanelInputUnavailable,
    bound_panel_inputs,
    scan_panel_inputs,
)
from opengwasdb.store.open import open_store
from opengwasdb.validation.validate import validate_store
from opengwasdb.variants.dbsnp import MERGED_RSID, DbsnpError
from tests.cpra_genome import contig
from tests.dbsnp_writer_fixtures import dbsnp_writer_table, primary_genome, study_dbsnp
from tests.ld_blocks import compress_indel_reference
from tests.test_cpra_builds import _EXPECTED, _HG19_ROWS, build_study
from tests.test_validation_cpra import _unaligned_indel, _wrong_ref, messages

pytestmark = pytest.mark.filterwarnings("ignore::ogquery.format.MixedCpraNormalForms")

#: The panel block: (SNP, BP, EA, EAF, REF), the REF cell empty where the block declares none.
_PANEL = [
    ("1:100003:C:T", 100_003, "C", 0.8, ""),  # genome T: CPRA 1:100003:T:C, EA = ALT
    ("1:100005:A:AA", 100_005, "A", 0.2, "AA"),  # the source's 1:100004:CA:C, EA = ALT
    ("1:100011:C:T", 100_011, "C", 0.8, ""),  # genome C: EA = REF, flipped
    ("1:100016:A:G", 100_016, "A", 0.2, ""),  # genome A: EA = REF, flipped; imputed
    ("1:100021:A:G", 100_021, "G", 0.2, ""),  # genome A: EA = ALT; imputed
    ("1:100022:A:G", 100_022, "A", 0.2, ""),  # genome C: neither allele, no CPRA
]
_BLOCK = "100003-100022"

#: Each imputed cell of Analysis a, (z, SE, EAF), worked in the module docstring.
_IMPUTED = {"1:100016:A:G": (-3.0, 0.1, 0.8), "1:100021:A:G": (3.0, 0.1, 0.2)}
#: The source's cells, which completion carries unchanged, worked in `test_cpra_builds`.
_OBSERVED = _EXPECTED


def write_panel(root: Path) -> Path:
    _write_panel_block(root, _BLOCK, _PANEL)
    return root


def _write_panel_block(
    root: Path, name: str, rows: list[tuple[str, int, str, float | str, str]],
    *, with_ref: bool = True,
) -> None:
    block_dir = root / "EUR" / "1"
    block_dir.mkdir(parents=True, exist_ok=True)
    lines = ["CHR\tSNP\tOA\tEA\tEAF\tBP" + ("\tREF" if with_ref else "")]
    for snp, bp, ea, eaf, ref in rows:
        a, b = snp.split(":")[2:]
        line = f"1\t{snp}\t{b if ea == a else a}\t{ea}\t{eaf}\t{bp}"
        lines.append(line + (f"\t{ref}" if with_ref else ""))
    (block_dir / f"{name}.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    values, vectors = np.linalg.eigh(np.ones((len(rows), len(rows))))
    np.savez_compressed(
        block_dir / f"{name}.ldeig", values=values[::-1], vectors=vectors[:, ::-1]
    )


def _project_on_the_first_eigenvector(monkeypatch: pytest.MonkeyPatch) -> None:
    """The fit, replaced by the projection the module docstring works by hand."""
    from opengwasdb.completion import block

    def fit(z, eigenvectors, eigenvalues, *, min_cor):
        v = eigenvectors[:, 0]
        seen = np.isfinite(z)
        return v * (v[seen] @ z[seen]) / (v[seen] @ v[seen]), 0.9

    monkeypatch.setattr(block, "impute_z_block", fit)


@pytest.fixture(scope="module")
def genome(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return primary_genome(tmp_path_factory.mktemp("genome") / "grch38.bytes")


@pytest.fixture(scope="module")
def source(genome: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    return build_study(tmp_path_factory.mktemp("study"), genome)


@pytest.fixture
def panel(tmp_path: Path) -> Path:
    return write_panel(tmp_path / "panel")


def _complete(source: Path, dst: Path, panel: Path, genome: Path | None, **kw: Any) -> Any:
    sequence = _manifest(source)["provenance"].get("reference_sequence")
    table = None if sequence is None else study_dbsnp(Path(sequence["path"]))
    return complete_dense_store(
        source, dst, PanelSource(str(panel), "EUR"), byte_genome=genome, dbsnp=table, **kw
    )


@pytest.fixture
def completed(
    source: Path, panel: Path, genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Path:
    _project_on_the_first_eigenvector(monkeypatch)
    _complete(source, tmp_path / "completed.opengwasdb", panel, genome)
    return tmp_path / "completed.opengwasdb"


def _cells(store: Path) -> dict[str, tuple[str, float, float, float, int]]:
    """Every (CPRA, Analysis) cell the release holds, read through ogquery's 0.4.0 reader, with
    its imputed flag from the release's mask."""
    release = open_release(store)
    axis = release.variant_axis(aliases=False)
    assert axis.keys_are_cpra
    rows = np.arange(axis.n_variants, dtype=np.int64)
    cpras = list(axis.identity_by_indices(rows, expect_space=axis.index_space)["cpra"])
    root = open_store(store).arrays(mode="r")
    imputed = root["imputed"][:] if "imputed" in root else np.zeros((len(cpras), 2), "u1")
    out: dict[str, tuple[str, float, float, float, int]] = {}
    with release.query() as q:
        ids = [row["analysis_id"] for row in q.analyses_table().values()]
        found = q.lookup(cpras, ids)
        for k in range(found.count):
            row, analysis = int(found["variant_index"][k]), int(found["analysis_index"][k])
            assert cpras[row] not in out, f"{cpras[row]} has one cell in this study"
            out[cpras[row]] = (
                ids[analysis], float(found["z"][k]), float(found["se"][k]),
                float(found["eaf"][k]), int(imputed[row, analysis]),
            )
    return out


def _manifest(store: Path) -> dict[str, Any]:
    return dict(json.loads((store / "manifest.json").read_text(encoding="utf-8")))


def test_the_fixture_plants_what_it_names(source: Path) -> None:
    manifest = _manifest(source)
    assert manifest["format_version"] == "0.4.0"
    assert sorted(_cells(source)) == sorted(_OBSERVED)
    # The panel's deletion is spelt otherwise than the source's, and its flipped rows are there.
    assert "1:100005:A:AA" in {snp for snp, *_ in _PANEL}
    assert "1:100004:CA:C" in _OBSERVED
    assert [ea for snp, _bp, ea, *_ in _PANEL if snp in ("1:100011:C:T", "1:100016:A:G")] == [
        "C", "A"
    ]
    assert contig()[100_011 - 1] == "C" and contig()[100_016 - 1] == "A"
    assert contig()[100_022 - 1] == "C"


def test_a_0_4_0_source_completes_to_0_4_0_with_alt_signed_values(completed: Path) -> None:
    cells = _cells(completed)
    assert sorted(cells) == sorted([*_OBSERVED, *_IMPUTED])
    for cpra, (z, se, eaf) in _IMPUTED.items():
        analysis, got_z, got_se, got_eaf, flag = cells[cpra]
        assert (analysis, flag) == ("a", 1), cpra
        assert got_z == pytest.approx(z, abs=2e-3), cpra
        assert got_se == pytest.approx(se, abs=1e-3), cpra
        assert got_eaf == pytest.approx(eaf, abs=1e-3), cpra
    for cpra, (analysis, z, eaf) in _OBSERVED.items():
        assert cells[cpra][0] == analysis and cells[cpra][4] == 0, cpra
        assert cells[cpra][1] == pytest.approx(z, abs=1e-3), cpra
        assert cells[cpra][3] == pytest.approx(eaf, abs=1e-3), cpra


def test_a_panel_indel_respelt_is_the_sources_variant_not_imputed_beside_it(
    completed: Path,
) -> None:
    rows = [line.split("\t") for line in _table(completed)[1:]]
    assert [row[5] for row in rows if row[0] == "1" and len(row[3]) != len(row[4])] == [
        "1:100004:CA:C"
    ]
    # carried as the source observed it, with its `source_cpra`
    assert [row[7] for row in rows if row[5] == "1:100004:CA:C"] == ["1:100004:CA:C"]
    # A row the panel added has no source locus, but dbSNP can name it.
    assert [row[7] for row in rows if row[5] in _IMPUTED] == [".", "."]
    names = {row[5]: row[6] for row in rows}
    assert names["1:100003:T:C"] == "rs10"
    assert names["1:100011:C:T"] == "rs12"  # rs12 and rs13: the lowest names it
    assert names["1:100016:A:G"] == "rs16"
    assert names["1:100021:A:G"] == "."


def _table(store: Path) -> list[str]:
    import gzip

    with gzip.open(store / "variants.tsv.gz", "rt") as handle:
        return handle.read().splitlines()


def test_the_completed_manifest_keeps_the_sources_declarations(
    source: Path, completed: Path
) -> None:
    got, src = _manifest(completed), _manifest(source)
    assert got["format_version"] == "0.4.0"
    assert got["completion_state"] == "reference_completed"
    assert got["cpra_normal_form"] == src["cpra_normal_form"]
    assert got["provenance"]["reference_sequence"] == src["provenance"]["reference_sequence"]
    assert got["provenance"]["admission"] == src["provenance"]["admission"]
    completion = got["provenance"]["completion"]
    assert completion["n_variants_new"] == 2
    assert completion["panel_snvs_unplaced"] == {
        "no_effect_allele": 0, "effect_allele_not_an_allele": 0, "identity_invalid": 0,
        "reference_not_an_allele": 0, "allele_not_reference": 1, "ref_mismatch": 0,
        "off_sequence": 0,
    }
    assert completion["panel_indels"]["n_indels"] == completion["panel_indels"]["n_placed"] == 1
    assert completion["panel_indels"]["unplaced"]["reference_not_an_allele"] == 0


def test_the_completed_release_passes_full_validation_and_reads_new_alias(
    source: Path, completed: Path, genome: Path,
) -> None:
    result = validate_store(completed, byte_genome=genome, dbsnp=study_dbsnp(genome))
    assert not result.failed(), result.errors
    assert "variant_table.rsid_dbsnp" not in result.skipped
    observed, finished = [_manifest(store)["provenance"]["dbsnp"] for store in (source, completed)]
    assert observed["variants"] == {"named": 3, "absent": 3, "disputed": 1}
    assert finished["variants"] == {"named": 4, "absent": 4, "disputed": 1}
    assert (observed["aliases"], finished["aliases"]) == (2, 3)
    with open_release(completed).query() as query:
        with pytest.warns(RsidAliasWarning, match="identifier=rs116 rsid=rs16"):
            named = query.variants(["rs116"])
        assert [(row["cpra"], row["rsid"]) for row in named.values()] == [
            ("1:100016:A:G", "rs16")
        ]
        assert query.lookup(["1:100016:A:G"], ["a"])["z"].tolist() == pytest.approx(
            [-3.0], abs=2e-3,
        )


@pytest.mark.parametrize(
    ("corrupt", "rule", "message"),
    [
        (_wrong_ref, "variant_table.ref_alt", "has REF 'G', but the sequence carries 'T'"),
        (_unaligned_indel, "variant_table.indel_left_aligned", "normalises to 1:100004:CA:C"),
    ],
)
def test_validate_finds_an_independent_axis_corruption_after_completion(
    completed: Path, genome: Path, corrupt, rule: str, message: str
) -> None:
    corrupt(completed)
    [finding] = messages(validate_store(completed, byte_genome=genome), rule)
    assert message in finding


def test_a_resumed_0_4_0_completion_verifies_its_genome_again_and_writes_the_same(
    source: Path, panel: Path, genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from opengwasdb.completion import checkpoint

    _project_on_the_first_eigenvector(monkeypatch)
    dst = tmp_path / "resumed.opengwasdb"
    original = checkpoint.write_block_checkpoint

    def crash(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("crash after the axis")

    monkeypatch.setattr("opengwasdb.layouts.dense.complete.write_block_checkpoint", crash)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(RuntimeError, match="crash after the axis"):
        _complete(source, dst, panel.relative_to(tmp_path), genome)
    params = json.loads(
        (checkpoint.checkpoint_dir_for(dst) / "build_params.json").read_text(encoding="utf-8")
    )
    assert params["byte_genome"] == str(genome.resolve())
    assert params["checkpoint_format"] == CPRA_CHECKPOINT_FORMAT
    expected_digest = _manifest(source)["cpra_normal_form"]["sequence"]["digest"]
    assert params["byte_genome_digest"] == expected_digest
    assert params["source_identity"]["release_id"] == _manifest(source)["release_id"]
    _assert_old_checkpoint_refused(checkpoint.checkpoint_dir_for(dst), params)
    monkeypatch.setattr("opengwasdb.layouts.dense.complete.write_block_checkpoint", original)
    monkeypatch.chdir(tmp_path.parent)
    resume_dense_completion(checkpoint.checkpoint_dir_for(dst))
    cells = _cells(dst)
    assert {k for k, v in cells.items() if v[4]} == set(_IMPUTED)
    for cpra, (z, se, eaf) in _IMPUTED.items():
        assert cells[cpra][1:4] == pytest.approx((z, se, eaf), abs=2e-3), cpra
    assert _manifest(dst)["format_version"] == "0.4.0"


def _assert_old_checkpoint_refused(checkpoint: Path, params: dict[str, Any]) -> None:
    path = checkpoint / "build_params.json"
    original = path.read_bytes()
    path.write_text(json.dumps({**params, "checkpoint_format": 4}))
    before = _checkpoint_bytes(checkpoint)
    with pytest.raises(ValueError, match="current CPRA checkpoint format"):
        resume_dense_completion(checkpoint)
    assert _checkpoint_bytes(checkpoint) == before
    path.write_bytes(original)


def test_a_0_4_0_source_without_a_byte_genome_is_refused_before_anything_is_written(
    source: Path, panel: Path, tmp_path: Path
) -> None:
    dst = tmp_path / "none.opengwasdb"
    with pytest.raises(ByteGenomeRequired, match="--byte-genome"):
        _complete(source, dst, panel, None)
    assert not dst.exists() and not (tmp_path / ".none.opengwasdb.checkpoint").exists()


def _different_genome(path: Path) -> Path:
    return primary_genome(path, changed=True)


def _bad_genome(kind: str, genome: Path, tmp_path: Path) -> tuple[Path | None, type[Exception]]:
    if kind == "missing":
        return None, ByteGenomeRequired
    other = _different_genome(tmp_path / "other.bytes")
    if kind == "mismatch":
        return other, ByteGenomeNotTheSources
    other.write_bytes(genome.read_bytes())
    return other, ByteGenomeMismatch


def _old_destination(dst: Path) -> Path:
    dst.mkdir()
    (dst / "previous-release").write_bytes(b"published")
    return dst


def _saved_params(dst: Path, **params: Any) -> Path:
    checkpoint = checkpoint_dir_for(dst)
    checkpoint.mkdir()
    path = checkpoint / "build_params.json"
    path.write_text(json.dumps({"dest_path": str(dst), **params}) + "\n")
    return path


@pytest.mark.parametrize("kind", ["missing", "invalid", "mismatch"])
def test_overwrite_refuses_bad_genome_before_discarding_previous_work(
    kind: str, source: Path, panel: Path, genome: Path, tmp_path: Path
) -> None:
    dst = _old_destination(tmp_path / "overwrite")
    params = _saved_params(dst, saved="previous checkpoint")
    before = params.read_bytes()
    bad, error = _bad_genome(kind, genome, tmp_path)
    with pytest.raises(error) as refused:
        _complete(source, dst, panel, bad, options=CompletionOptions(overwrite=True))
    assert params.read_bytes() == before
    assert (dst / "previous-release").read_bytes() == b"published"
    if kind == "mismatch":
        assert bad is not None
        with ByteGenome.open(bad) as opened:
            assert opened.digest() in str(refused.value)
        assert _manifest(source)["cpra_normal_form"]["sequence"]["digest"] in str(refused.value)


@pytest.mark.parametrize("kind", ["missing", "invalid", "mismatch"])
def test_dense_resume_verifies_genome_before_repairing_panel_identity(
    kind: str, source: Path, panel: Path, genome: Path, tmp_path: Path
) -> None:
    dst = _old_destination(tmp_path / "resume")
    bad, error = _bad_genome(kind, genome, tmp_path)
    params = _saved_params(
        dst, source_path=str(source), ld_dir=str(panel), ancestry="EUR",
        byte_genome=None if bad is None else str(bad),
    )
    before = params.read_bytes()
    with pytest.raises(error):
        resume_dense_completion(params.parent)
    assert params.read_bytes() == before
    assert (dst / "previous-release").read_bytes() == b"published"


@pytest.mark.parametrize("replace_genome", [False, True])
def test_dense_resume_refuses_a_replacement_source_at_the_same_paths(
    replace_genome: bool, source: Path, panel: Path, tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _project_on_the_first_eigenvector(monkeypatch)
    dst = _old_destination(tmp_path / "resume")
    source_copy = tmp_path / "source"
    shutil.copytree(source, source_copy)
    local_genome = primary_genome(tmp_path / "genome.bytes")
    with monkeypatch.context() as patch:
        def stop_before_publish(*args: Any, **kwargs: Any) -> None:
            raise RuntimeError("stop after block checkpoints")

        patch.setattr(
            "opengwasdb.layouts.dense.complete._stream_completed_arrays", stop_before_publish
        )
        with pytest.raises(RuntimeError, match="stop after block checkpoints"):
            _complete(
                source_copy, dst, panel, local_genome, options=CompletionOptions(overwrite=True)
            )

    checkpoint = checkpoint_dir_for(dst)
    params = (checkpoint / "build_params.json").read_bytes()
    [block] = (checkpoint / "blocks").glob("*.npz")
    fills = block.read_bytes()
    if replace_genome:
        new_genome = _different_genome(tmp_path / "replacement.bytes")
        new_genome.replace(local_genome)
        sidecar_path(new_genome).replace(sidecar_path(local_genome))
        replacement = build_study(tmp_path / "replacement", local_genome)
        shutil.rmtree(source_copy)
        shutil.copytree(replacement, source_copy)
    else:
        manifest = _manifest(source_copy)
        manifest["release_id"] += "-replacement"
        (source_copy / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="checkpoint.*(source|genome)"):
        resume_dense_completion(checkpoint)
    assert (checkpoint / "build_params.json").read_bytes() == params
    assert block.read_bytes() == fills
    assert (dst / "previous-release").read_bytes() == b"published"


@pytest.mark.parametrize("with_genome", [False, True])
def test_ragged_resume_refuses_an_unbound_cpra_checkpoint(
    with_genome: bool, source: Path, panel: Path, genome: Path, tmp_path: Path
) -> None:
    dst = _old_destination(tmp_path / "ragged-resume")
    params = _saved_params(
        dst, source_path=str(source), ld_dir=str(panel), ancestry="EUR",
        byte_genome=str(genome) if with_genome else None,
    )
    before = params.read_bytes()
    failure = ValueError if with_genome else ByteGenomeRequired
    message = "current CPRA checkpoint format" if with_genome else "--byte-genome"
    with pytest.raises(failure, match=message):
        resume_ragged_completion(params.parent)
    assert params.read_bytes() == before
    assert (dst / "previous-release").read_bytes() == b"published"


def test_a_second_completion_cannot_close_the_first_completions_mapping(
    source: Path, genome: Path
) -> None:
    manifest = open_store(source).manifest
    with completion_genome(manifest, genome, source="first") as first:
        assert first is not None
        with completion_genome(manifest, genome, source="second") as second:
            assert second is not None and second.handle is not first.handle
        assert first.handle.fetch("1", 100_002, 100_003) == "T"


def test_failed_genome_verification_closes_the_mapping(
    source: Path, genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    invalid, _ = _bad_genome("invalid", genome, tmp_path)
    assert invalid is not None
    with ByteGenome.open(invalid) as opened:
        assert opened.fetch("1", 100_002, 100_003) == "T"
        monkeypatch.setattr(ByteGenome, "open", staticmethod(lambda path: opened))
        with (
            pytest.raises(ByteGenomeMismatch) as failed,
            completion_genome(open_store(source).manifest, invalid, source="source"),
        ):
            pytest.fail("verification accepted bytes written for another sidecar")
        assert failed.value.__traceback__ is not None
        with pytest.raises(ValueError, match="byte genome is closed"):
            opened.fetch("1", 100_002, 100_003)


def test_fresh_completion_hashes_the_resolved_panel_even_if_the_link_moves(
    source: Path, panel: Path, genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from opengwasdb.layouts.dense import complete

    other = tmp_path / "other-panel"
    _write_panel_block(other, _BLOCK, _PANEL[:-1])
    expected = panel_digest(panel, "EUR")
    assert panel_digest(other, "EUR") != expected
    link = tmp_path / "ld-panel"
    link.symlink_to(panel, target_is_directory=True)
    check = complete.check_panel_has_chromosomes

    def retarget(ld_dir, ancestry):
        link.unlink()
        link.symlink_to(other, target_is_directory=True)
        check(ld_dir, ancestry)

    monkeypatch.setattr(complete, "check_panel_has_chromosomes", retarget)
    monkeypatch.chdir(tmp_path)
    _project_on_the_first_eigenvector(monkeypatch)
    dst = tmp_path / "linked"
    panel_source = PanelSource("./ld-panel/", "EUR")
    complete_dense_store(source, dst, panel_source, byte_genome=genome, dbsnp=study_dbsnp(genome))
    provenance = _manifest(dst)["provenance"]["completion"]
    assert provenance["panel_snvs_unplaced"]["allele_not_reference"] == 1
    assert provenance["ld_panel_path"] == "./ld-panel/"
    assert provenance["ld_panel_digest"] == expected


@pytest.mark.parametrize(
    "entry", ["ancestry-link", "chromosome-link", "ancestry-directory", "chained-link"],
)
def test_dense_resume_refuses_artifacts_from_a_panel_replaced_after_hashing(
    entry: str, source: Path, panel: Path, genome: Path, tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from opengwasdb.layouts.dense import complete

    other = tmp_path / "replacement"
    _write_panel_block(other, _BLOCK, _PANEL[:-1])
    target = panel / "EUR"
    replacement = other / "EUR"
    if entry == "chromosome-link":
        target, replacement = target / "1", replacement / "1"
    original = tmp_path / "original"
    linked = entry != "ancestry-directory"
    if linked:
        target.rename(original)
        if entry == "chained-link":
            alias = tmp_path / "ancestry-alias"
            target.symlink_to(alias, target_is_directory=True)
            target = alias
        target.symlink_to(original, target_is_directory=True)
    expected = panel_digest(panel, "EUR")
    assert panel_digest(other, "EUR") != expected
    saved_entry = tmp_path / "saved-panel-entry"
    build_axis = complete._build_union_axis

    def swap_after_hash(*args: Any, **kwargs: Any):
        target.rename(saved_entry)
        if linked:
            target.symlink_to(replacement, target_is_directory=True)
        else:
            replacement.rename(target)
        return build_axis(*args, **kwargs)

    def restore() -> None:
        if linked:
            target.unlink()
        else:
            target.rename(replacement)
        saved_entry.rename(target)

    def stop_before_publish(*args: Any, **kwargs: Any) -> None:
        if entry == "chained-link":
            restore()
        raise RuntimeError("interrupted after writing fills")

    _project_on_the_first_eigenvector(monkeypatch)
    dst = _old_destination(tmp_path / "panel-changed")
    checkpoint = checkpoint_dir_for(dst)
    with monkeypatch.context() as patch:
        patch.setattr(complete, "_build_union_axis", swap_after_hash)
        patch.setattr(complete, "_stream_completed_arrays", stop_before_publish)
        with pytest.raises((RuntimeError, ValueError), match="interrupted|LD panel changed"):
            _complete(source, dst, panel, genome, options=CompletionOptions(overwrite=True))
    assert json.loads((checkpoint / "build_params.json").read_text())["ld_panel_digest"] == expected
    if saved_entry.exists() or saved_entry.is_symlink():
        restore()
    assert panel_digest(panel, "EUR") == expected
    before = _checkpoint_bytes(checkpoint)
    with pytest.raises(ValueError, match="LD panel changed"):
        resume_dense_completion(checkpoint)
    assert _checkpoint_bytes(checkpoint) == before
    assert (dst / "previous-release").read_bytes() == b"published"


@pytest.mark.parametrize("linked_entry", ["EUR", "1"])
@pytest.mark.parametrize("resume", [False, True])
def test_dense_refuses_a_restored_intermediate_panel_directory(
    linked_entry: str, resume: bool, source: Path, panel: Path, genome: Path, tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from opengwasdb.layouts.dense import complete

    other = tmp_path / "other"
    _write_panel_block(other, _BLOCK, _PANEL[:-1])
    link = panel / "EUR" if linked_entry == "EUR" else panel / "EUR" / "1"
    other_entry = other / link.relative_to(panel)
    replacement = tmp_path / "replacement"
    replacement.mkdir()
    other_entry.rename(replacement / linked_entry)
    current = tmp_path / "panels" / "current"
    current.mkdir(parents=True)
    link.rename(current / linked_entry)
    link.symlink_to(current / linked_entry, target_is_directory=True)
    digest = panel_digest(panel, "EUR")
    saved = current.with_name("saved")
    dst = _old_destination(tmp_path / "published")
    checkpoint = checkpoint_dir_for(dst)
    before = _checkpoint_bytes(dst)
    _project_on_the_first_eigenvector(monkeypatch)

    def run():
        return _complete(source, dst, panel, genome, options=CompletionOptions(overwrite=True))

    build_axis = complete._build_union_axis
    stream = complete._stream_completed_arrays

    def swap(*args: Any, **kwargs: Any):
        current.rename(saved)
        replacement.rename(current)
        return build_axis(*args, **kwargs)

    def finish_reads(*args: Any, **kwargs: Any):
        assert list((checkpoint / "blocks").glob("*.npz"))
        [prepared] = (checkpoint / PREPARED_PANEL_DIR).glob("*/*.npz")
        with np.load(prepared, allow_pickle=False) as snapshot:
            assert len(json.loads(snapshot["keys"].item())) == len(_PANEL) - 1
        result = stream(*args, **kwargs)
        restore()
        return result

    def restore() -> None:
        current.rename(replacement)
        saved.rename(current)

    if resume:
        with monkeypatch.context() as patch:
            def stop_before_reads(*args: Any, **kwargs: Any) -> None:
                raise RuntimeError("interrupted before planning")

            patch.setattr(complete, "_build_union_axis", stop_before_reads)
            with pytest.raises(RuntimeError, match="interrupted before planning"):
                run()
    with monkeypatch.context() as patch:
        patch.setattr(complete, "_build_union_axis", swap)
        patch.setattr(complete, "_stream_completed_arrays", finish_reads)
        try:
            with pytest.raises(ValueError, match="LD panel changed"):
                resume_dense_completion(checkpoint) if resume else run()
        finally:
            if saved.exists():
                restore()
    assert panel_digest(panel, "EUR") == digest
    assert _checkpoint_bytes(dst) == before
    artifacts = _checkpoint_bytes(checkpoint)
    with pytest.raises(ValueError, match="LD panel changed"):
        resume_dense_completion(checkpoint)
    assert _checkpoint_bytes(checkpoint) == artifacts
    assert _checkpoint_bytes(dst) == before


def test_dense_worker_rejects_a_matrix_opened_from_the_replacement_directory(
    source: Path, panel: Path, genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from opengwasdb.layouts.dense import complete

    current = tmp_path / "current"
    chrom = panel / "EUR" / "1"
    current.mkdir()
    chrom.rename(current / "1")
    chrom.symlink_to(current / "1", target_is_directory=True)
    replacement = tmp_path / "replacement"
    shutil.copytree(current, replacement)
    matrix = replacement / "1" / f"{_BLOCK}.ldeig.npz"
    assert matrix.read_bytes() == (chrom / matrix.name).read_bytes()
    saved = tmp_path / "original"
    complete_blocks = complete._complete_pending_blocks

    def swap_during_worker_reads(*args: Any, **kwargs: Any):
        current.rename(saved)
        replacement.rename(current)
        try:
            return complete_blocks(*args, **kwargs)
        finally:
            current.rename(replacement)
            saved.rename(current)

    _project_on_the_first_eigenvector(monkeypatch)
    monkeypatch.setattr(complete, "_complete_pending_blocks", swap_during_worker_reads)
    dst = _old_destination(tmp_path / "published")
    before = _checkpoint_bytes(dst)
    with pytest.raises(ValueError, match=r"LD panel changed at .*\.ldeig\.npz"):
        _complete(
            source, dst, panel, genome, options=CompletionOptions(overwrite=True, n_workers=2),
        )
    checkpoint = checkpoint_dir_for(dst)
    assert list((checkpoint / PREPARED_PANEL_DIR).glob("*/*.npz"))
    assert not list((checkpoint / "blocks").glob("*.npz"))
    assert _checkpoint_bytes(dst) == before


@pytest.mark.parametrize("with_fills", [False, True])
def test_dense_refuses_pre_guard_format_five_artifacts(
    with_fills: bool, source: Path, panel: Path, genome: Path, tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from opengwasdb.layouts.dense import complete

    other = tmp_path / "replacement"
    replacement_eaf = 0.4
    alt = ("1:100021:A:G", 100_021, "G", replacement_eaf, "")
    _write_panel_block(other, _BLOCK, [*_PANEL[:4], alt, _PANEL[-1]])
    digest = panel_digest(panel, "EUR")
    assert panel_digest(other, "EUR") != digest
    dst = _old_destination(tmp_path / "published")
    checkpoint = checkpoint_dir_for(dst)
    before = _checkpoint_bytes(dst)
    _project_on_the_first_eigenvector(monkeypatch)
    saved = tmp_path / "original"
    build_axis = complete._build_union_axis

    def swap(*args: Any, **kwargs: Any):
        panel.rename(saved)
        other.rename(panel)
        return build_axis(*args, **kwargs)

    def interrupt(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("pre-guard interruption")

    with monkeypatch.context() as patch:
        patch.setattr(complete, "bound_panel_inputs", lambda inputs: nullcontext(), raising=False)
        patch.setattr(
            complete, "protect_panel_reads", lambda *args, **kwargs: nullcontext(), raising=False,
        )
        patch.setattr(complete, "_build_union_axis", swap)
        stop_at = "_stream_completed_arrays" if with_fills else "write_block_checkpoint"
        patch.setattr(complete, stop_at, interrupt)
        with pytest.raises(RuntimeError, match="pre-guard interruption"):
            _complete(source, dst, panel, genome, options=CompletionOptions(overwrite=True))
    panel.rename(other)
    saved.rename(panel)
    params = json.loads((checkpoint / "build_params.json").read_text())
    assert params["checkpoint_format"] == 5
    assert params["ld_panel_digest"] == panel_digest(panel, "EUR") == digest
    assert not (checkpoint / "panel-read-version").exists()
    [prepared] = (checkpoint / PREPARED_PANEL_DIR).glob("*/*.npz")
    with np.load(prepared, allow_pickle=False) as snapshot:
        assert snapshot["oriented_eaf"][4] == pytest.approx(replacement_eaf)
    assert bool(list((checkpoint / "blocks").glob("*.npz"))) == with_fills
    artifacts = _checkpoint_bytes(checkpoint)
    with pytest.raises(ValueError, match="guard attestation"):
        resume_dense_completion(checkpoint)
    assert _checkpoint_bytes(checkpoint) == artifacts
    assert _checkpoint_bytes(dst) == before


@pytest.mark.parametrize("with_digest", [False, True])
def test_an_empty_pre_guard_checkpoint_can_resume(
    with_digest: bool, source: Path, panel: Path, genome: Path, tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from opengwasdb.layouts.dense import complete

    dst = tmp_path / "empty"
    checkpoint = checkpoint_dir_for(dst)
    _project_on_the_first_eigenvector(monkeypatch)

    def interrupt(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("stopped after writing parameters")

    with monkeypatch.context() as patch:
        patch.setattr(complete, "_run_completion", interrupt)
        with pytest.raises(RuntimeError, match="stopped after writing parameters"):
            _complete(source, dst, panel, genome)
    params_path = checkpoint / "build_params.json"
    params = json.loads(params_path.read_text())
    assert params["checkpoint_format"] == 5
    assert set(_checkpoint_bytes(checkpoint)) == {Path("build_params.json"), Path("blocks")}
    if not with_digest:
        del params["ld_panel_digest"]
        params_path.write_text(json.dumps(params))
    resume_dense_completion(checkpoint)
    assert not checkpoint.exists()
    assert {cpra for cpra, cell in _cells(dst).items() if cell[4]} == set(_IMPUTED)


@pytest.mark.parametrize("change_panel", ["stable", "file", "move-and-restore"])
def test_dense_resume_checks_the_marker_left_by_an_abrupt_exit(
    change_panel: str, source: Path, panel: Path, genome: Path, tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from opengwasdb.layouts.dense import complete

    _project_on_the_first_eigenvector(monkeypatch)
    dst = _old_destination(tmp_path / "interrupted")
    before = _checkpoint_bytes(dst)
    checkpoint = checkpoint_dir_for(dst)

    def terminate(*args: Any, **kwargs: Any) -> None:
        os._exit(73)

    with monkeypatch.context() as patch:
        patch.setattr(complete, "_stream_completed_arrays", terminate)
        child = multiprocessing.get_context("fork").Process(
            target=_complete, args=(source, dst, panel, genome),
            kwargs={"options": CompletionOptions(overwrite=True)},
        )
        child.start()
        child.join(timeout=20)
        if child.is_alive():
            child.kill()
            child.join()
        assert child.exitcode == 73
    assert _checkpoint_bytes(dst) == before
    assert list((checkpoint / PREPARED_PANEL_DIR).glob("*/*.npz"))
    assert list((checkpoint / "blocks").glob("*.npz"))
    marker = (checkpoint / "panel-read-version").read_text().strip()
    assert marker.startswith("bound-inputs-v1:") and len(marker.split(":")[1]) == 64
    if change_panel != "stable":
        digest = panel_digest(panel, "EUR")
        chrom = panel / "EUR" / "1"
        moved = tmp_path / "moved-chromosome"
        if change_panel == "file":
            table = chrom / f"{_BLOCK}.tsv"
            replacement = tmp_path / "identical.tsv"
            replacement.write_bytes(table.read_bytes())
            replacement.replace(table)
            assert panel_digest(panel, "EUR") == digest
        else:
            chrom.rename(moved)
        artifacts = _checkpoint_bytes(checkpoint)
        try:
            with pytest.raises(ValueError, match="LD panel changed"):
                resume_dense_completion(checkpoint)
        finally:
            if moved.exists():
                moved.rename(chrom)
        if change_panel == "move-and-restore":
            assert panel_digest(panel, "EUR") == digest
            assert marker == "bound-inputs-v1:" + scan_panel_inputs(panel, "EUR").version
        with pytest.raises(ValueError, match="LD panel changed"):
            resume_dense_completion(checkpoint)
        artifacts[Path("panel-read-version")] = b"changed\n"
        assert _checkpoint_bytes(checkpoint) == artifacts
        assert _checkpoint_bytes(dst) == before
    else:
        _resume_without_recomputing_fills(checkpoint, dst, monkeypatch)


def _resume_without_recomputing_fills(
    checkpoint: Path, dst: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from opengwasdb.layouts.dense import complete

    def unexpected_block(*args: Any, **kwargs: Any) -> None:
        pytest.fail("resume discarded a guarded fill")

    monkeypatch.setattr(complete, "_run_block", unexpected_block)
    resume_dense_completion(checkpoint)
    assert not checkpoint.exists()
    assert {cpra for cpra, cell in _cells(dst).items() if cell[4]} == set(_IMPUTED)


def test_dense_resume_preserves_a_late_hash_change(
    source: Path, panel: Path, genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from opengwasdb.layouts.dense import complete

    _project_on_the_first_eigenvector(monkeypatch)
    dst = _old_destination(tmp_path / "published")
    before = _checkpoint_bytes(dst)
    checkpoint = checkpoint_dir_for(dst)

    def stop_after_fill(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("stopped after writing fills")

    with monkeypatch.context() as patch:
        patch.setattr(complete, "_stream_completed_arrays", stop_after_fill)
        with pytest.raises(RuntimeError, match="stopped after writing fills"):
            _complete(source, dst, panel, genome, options=CompletionOptions(overwrite=True))
    artifacts = _checkpoint_bytes(checkpoint)
    assert artifacts[Path("panel-read-version")] == b"bound-inputs-v1:verified\n"
    assert list((checkpoint / "blocks").glob("*.npz"))
    assert list((checkpoint / PREPARED_PANEL_DIR).glob("*/*.npz"))

    inputs = scan_panel_inputs(panel, "EUR")
    [table, archive] = panel_input_files(panel, "EUR")
    replacement = shutil.copytree(archive.parent, tmp_path / "replacement")
    attempts: list[Path] = []
    with monkeypatch.context() as patch:
        _fail_two_resume_hash_opens(patch, table, archive, replacement, attempts)
        with pytest.raises(PanelInputChanged, match=archive.name):
            resume_dense_completion(checkpoint)
    assert sorted(attempts) == sorted([table, archive])
    assert scan_panel_inputs(panel, "EUR").version == inputs.version
    with pytest.raises(PanelInputChanged, match="LD panel changed"):
        resume_dense_completion(checkpoint)
    artifacts[Path("panel-read-version")] = b"changed\n"
    assert _checkpoint_bytes(checkpoint) == artifacts
    assert _checkpoint_bytes(dst) == before


def _fail_two_resume_hash_opens(
    patch: pytest.MonkeyPatch, table: Path, archive: Path, replacement: Path,
    attempts: list[Path],
) -> None:
    first_started = threading.Event()
    second_started = threading.Event()
    first: list[threading.Thread] = []
    original_open = os.open
    chrom = archive.parent
    saved = replacement.with_name("original")

    def open_panel(path: Path, *args: Any, **kwargs: Any) -> int:
        if path == table:
            attempts.append(path)
            first.append(threading.current_thread())
            first_started.set()
            assert second_started.wait(10)
            raise OSError(errno.EMFILE, os.strerror(errno.EMFILE), str(path))
        if path == archive:
            attempts.append(path)
            second_started.set()
            assert first_started.wait(10)
            first[0].join(10)
            assert not first[0].is_alive(), "the transient error must arrive first"
            chrom.rename(saved)
            replacement.rename(chrom)
            try:
                return original_open(path, *args, **kwargs)
            finally:
                chrom.rename(replacement)
                saved.rename(chrom)
        return original_open(path, *args, **kwargs)

    patch.setattr(os, "open", open_panel)


def test_dense_guard_ignores_writes_outside_the_panel_inventory(
    source: Path, panel: Path, genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from opengwasdb.layouts.dense import complete

    current = tmp_path / "panels" / "current"
    current.mkdir(parents=True)
    chrom = panel / "EUR" / "1"
    chrom.rename(current / "1")
    chrom.symlink_to(current / "1", target_is_directory=True)
    digest = panel_digest(panel, "EUR")
    build_axis = complete._build_union_axis

    def write_unrelated_files(*args: Any, **kwargs: Any):
        (chrom / "run.log").write_bytes(b"new log")
        (current / "notes.txt").write_bytes(b"outside the chromosome")
        (panel / "AFR").mkdir()
        (tmp_path / "other-run").mkdir()
        return build_axis(*args, **kwargs)

    monkeypatch.setattr(complete, "_build_union_axis", write_unrelated_files)
    _project_on_the_first_eigenvector(monkeypatch)
    dst = tmp_path / "completed"
    _complete(source, dst, panel, genome)
    assert _manifest(dst)["provenance"]["completion"]["ld_panel_digest"] == digest
    assert {cpra for cpra, cell in _cells(dst).items() if cell[4]} == set(_IMPUTED)


@pytest.fixture
def interrupted_dense_paths(tmp_path: Path) -> tuple[Path, Path, Path]:
    dst = _old_destination(tmp_path / "published")
    checkpoint = checkpoint_dir_for(dst)
    return dst, checkpoint, checkpoint / "blocks" / f"1__{_BLOCK}.npz"


@pytest.mark.parametrize(("failure", "workers"), [("open", 1), ("open", 2), ("scan", 1)])
def test_dense_retries_inconclusive_panel_io_after_a_fill(
    failure: str, workers: int, source: Path, panel: Path, genome: Path,
    interrupted_dense_paths: tuple[Path, Path, Path], monkeypatch: pytest.MonkeyPatch,
) -> None:
    from opengwasdb.layouts.dense import complete

    second = "100023-100024"
    _write_panel_block(panel, second, [("1:100023:A:G", 100_023, "G", 0.2, "")])
    matrix = panel / "EUR" / "1" / f"{second}.ldeig.npz"
    dst, checkpoint, saved_fill = interrupted_dense_paths
    old = _checkpoint_bytes(dst)
    _project_on_the_first_eigenvector(monkeypatch)
    with monkeypatch.context() as patch:
        _inject_panel_io_failure(patch, matrix, saved_fill, failure)
        with pytest.raises(OSError) as interrupted:
            _complete(source, dst, panel, genome, options=CompletionOptions(
                overwrite=True, n_workers=workers,
            ))
    assert interrupted.value.errno == errno.EMFILE
    assert _checkpoint_bytes(dst) == old
    marker = (checkpoint / "panel-read-version").read_text().strip()
    assert marker.startswith("bound-inputs-v1:") and len(marker.split(":")[1]) == 64
    assert saved_fill.stat().st_size > 0
    run_block = complete._run_block

    def pending_block(task: Any) -> None:
        assert task.checkpoint_path != saved_fill, "resume recomputed a saved fill"
        run_block(task)

    monkeypatch.setattr(complete, "_run_block", pending_block)
    resume_dense_completion(checkpoint)
    assert not checkpoint.exists()
    assert {cpra for cpra, cell in _cells(dst).items() if cell[4]} == set(_IMPUTED)


def _inject_panel_io_failure(
    patch: pytest.MonkeyPatch, matrix: Path, saved_fill: Path, failure: str,
) -> None:
    from opengwasdb.layouts.dense import complete

    parent = os.getpid()
    filled = multiprocessing.get_context("fork").Event()
    write = complete.write_block_checkpoint

    def save_fill(path: Path, *args: Any, **kwargs: Any) -> None:
        write(path, *args, **kwargs)
        if path == saved_fill:
            filled.set()

    def fail_after_fill(path: Path) -> None:
        if path != matrix:
            return
        if os.getpid() != parent:
            assert filled.wait(10), "the first worker failed to save its fill"
        if filled.is_set():
            raise OSError(errno.EMFILE, os.strerror(errno.EMFILE), str(path))

    original_open = os.open
    original_lstat = Path.lstat

    def open_matrix(path: Any, *args: Any, **kwargs: Any) -> int:
        fail_after_fill(path)
        return original_open(path, *args, **kwargs)

    def lstat_matrix(path: Path) -> os.stat_result:
        fail_after_fill(path)
        return original_lstat(path)

    patch.setattr(complete, "write_block_checkpoint", save_fill)
    if failure == "open":
        patch.setattr(os, "open", open_matrix)
    else:
        patch.setattr(Path, "lstat", lstat_matrix)


@pytest.mark.parametrize("interrupt", [False, True], ids=["worker-error", "parent-interrupt"])
def test_dense_retries_a_settled_worker_io_error(
    interrupt: bool, source: Path, panel: Path, genome: Path,
    interrupted_dense_paths: tuple[Path, Path, Path], monkeypatch: pytest.MonkeyPatch,
) -> None:
    from opengwasdb.layouts.dense import complete

    second = "100023-100024"
    _write_panel_block(panel, second, [("1:100023:A:G", 100_023, "G", 0.2, "")])
    table = panel / "EUR" / "1" / f"{second}.tsv"
    matrix = table.with_suffix(".ldeig.npz")
    expected_marker = f"bound-inputs-v1:{scan_panel_inputs(panel, 'EUR').version}\n"
    dst, checkpoint, saved_fill = interrupted_dense_paths
    old = _checkpoint_bytes(dst)
    _project_on_the_first_eigenvector(monkeypatch)
    with monkeypatch.context() as patch:
        observed = _settle_worker_io_after_first_error(patch, saved_fill, matrix, interrupt)
        with pytest.raises((RuntimeError, KeyboardInterrupt, PanelInputUnavailable)) as raised:
            _complete(source, dst, panel, genome, options=CompletionOptions(
                overwrite=True, n_workers=2,
            ))
    [later] = observed
    assert isinstance(later, PanelInputUnavailable)
    assert later.errno == errno.EIO and later.filename == str(matrix)
    assert raised.value is later
    assert (checkpoint / "panel-read-version").read_text() == expected_marker
    assert _checkpoint_bytes(dst) == old
    with np.load(saved_fill) as record:
        assert record["f_z"].size == len(_IMPUTED)
    run_block = complete._run_block

    def retry_pending_block(task: Any) -> None:
        assert task.tsv_path == table
        run_block(task)

    monkeypatch.setattr(complete, "_run_block", retry_pending_block)
    resume_dense_completion(checkpoint)
    assert not checkpoint.exists()
    assert {cpra for cpra, cell in _cells(dst).items() if cell[4]} == set(_IMPUTED)


def _settle_worker_io_after_first_error(
    patch: pytest.MonkeyPatch, saved_fill: Path, matrix: Path, interrupt: bool,
) -> list[BaseException | None]:
    from opengwasdb.completion import parallel
    from opengwasdb.layouts.dense import complete

    fork = multiprocessing.get_context("fork")
    second_started, joining = fork.Event(), fork.Event()
    observed: list[BaseException | None] = []
    write = complete.write_block_checkpoint
    original_open = os.open
    shutdown = ProcessPoolExecutor.shutdown
    parent = os.getpid()

    def save_then_fail(path: Path, *args: Any, **kwargs: Any) -> None:
        assert path == saved_fill and os.getpid() != parent
        assert second_started.wait(10), "the second worker must already be running"
        write(path, *args, **kwargs)
        raise RuntimeError("first worker failed after saving its fill")

    def open_matrix(path: Any, *args: Any, **kwargs: Any) -> int:
        if path == matrix and os.getpid() != parent:
            second_started.set()
            assert joining.wait(10), "parent did not start shutdown after the first failure"
            raise OSError(errno.EIO, os.strerror(errno.EIO), str(path))
        return original_open(path, *args, **kwargs)

    def first_error_then_io(futures):
        first, second = futures
        second.add_done_callback(lambda future: observed.append(future.exception()))
        if interrupt:
            assert isinstance(first.exception(timeout=10), RuntimeError)
            raise KeyboardInterrupt("completion interrupted")
        yield from futures

    def release_worker_at_shutdown(pool, *args, **kwargs):
        joining.set()
        return shutdown(pool, *args, **kwargs)

    patch.setattr(complete, "write_block_checkpoint", save_then_fail)
    patch.setattr(os, "open", open_matrix)
    patch.setattr(parallel, "as_completed", first_error_then_io)
    patch.setattr(ProcessPoolExecutor, "shutdown", release_worker_at_shutdown)
    return observed


@pytest.mark.parametrize("operation", ["read", "seek", "tell"])
def test_dense_retries_eio_at_the_npz_zip_end_record(
    source: Path, panel: Path, genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    operation: str,
) -> None:
    from opengwasdb.completion import ld_panel
    from opengwasdb.layouts.dense import complete

    second = "100023-100024"
    _write_panel_block(panel, second, [("1:100023:A:G", 100_023, "G", 0.2, "")])
    table = panel / "EUR" / "1" / f"{second}.tsv"
    archive = table.with_suffix(".ldeig.npz")
    # #566's one-eigenpair NPZ has its ZIP end-of-central-directory record at offset 506.
    np.savez(archive, values=np.array([1.0]), vectors=np.array([[1.0]]))
    assert archive.read_bytes()[506:510] == b"PK\x05\x06"
    with bound_panel_inputs(scan_panel_inputs(panel, "EUR")):
        block = load_block(table)
        assert block is not None and block.ld_path is None
        values, vectors = load_ld_eigenvectors(block, 0.99)
    np.testing.assert_array_equal(values, [1.0])
    np.testing.assert_array_equal(vectors, [[1.0]])

    dst = _old_destination(tmp_path / "published")
    old = _checkpoint_bytes(dst)
    checkpoint = checkpoint_dir_for(dst)
    first_fill = checkpoint / "blocks" / f"1__{_BLOCK}.npz"
    failed_fill = checkpoint / "blocks" / f"1__{second}.npz"
    _project_on_the_first_eigenvector(monkeypatch)
    with monkeypatch.context() as patch:
        patch.setattr(ld_panel, "open", _fail_zip_end_io(archive, first_fill, operation),
                      raising=False)
        with pytest.raises(PanelInputUnavailable) as interrupted:
            _complete(source, dst, panel, genome, options=CompletionOptions(overwrite=True))
    assert interrupted.value.errno == errno.EIO
    assert interrupted.value.filename == str(archive)
    assert _checkpoint_bytes(dst) == old
    assert first_fill.stat().st_size > 0 and not failed_fill.exists()
    assert len(list((checkpoint / PREPARED_PANEL_DIR).glob("*/*.npz"))) == 2
    assert (checkpoint / "panel-read-version").read_text().strip() == (
        "bound-inputs-v1:" + scan_panel_inputs(panel, "EUR").version
    )

    run_block = complete._run_block

    def retry_failed_block(task: Any) -> None:
        assert task.checkpoint_path == failed_fill
        run_block(task)
        with np.load(failed_fill) as fill:
            np.testing.assert_array_equal(fill["q_ai"], [0, 1])

    monkeypatch.setattr(complete, "_run_block", retry_failed_block)
    resume_dense_completion(checkpoint)
    assert not checkpoint.exists()
    assert {cpra for cpra, cell in _cells(dst).items() if cell[4]} == set(_IMPUTED)


def _fail_zip_end_io(archive: Path, first_fill: Path, operation: str):
    def open_npz(path: Path, *args: Any, **kwargs: Any):
        handle = open(path, *args, **kwargs)
        if path == archive:
            io = getattr(handle, operation)
            at_end_record = {"read": (22,), "seek": (-22, os.SEEK_END), "tell": ()}
            position = {"read": 506, "seek": 528, "tell": 528}

            def fail_at_end_record(*args: int):
                if args == at_end_record[operation] and handle_position() == position[operation]:
                    assert first_fill.stat().st_size > 0
                    raise OSError(errno.EIO, os.strerror(errno.EIO))
                return io(*args)

            handle_position = handle.tell
            setattr(handle, operation, fail_at_end_record)
        return handle

    return open_npz


def test_dense_retries_a_native_tabix_reopen_without_errno(
    source: Path, panel: Path, genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from opengwasdb.completion import ld_panel
    from opengwasdb.layouts.dense import complete

    _write_panel_block(panel, _BLOCK, _PANEL, with_ref=False)
    _write_indel_evidence(panel / "EUR", "AA", "settled_agree")
    _project_on_the_first_eigenvector(monkeypatch)
    dst = _old_destination(tmp_path / "published")
    old = _checkpoint_bytes(dst)
    checkpoint = checkpoint_dir_for(dst)
    def interrupt_after_fill(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("interrupted after fill")

    with monkeypatch.context() as patch:
        patch.setattr(complete, "_stream_completed_arrays", interrupt_after_fill)
        with pytest.raises(RuntimeError, match="interrupted after fill"):
            _complete(source, dst, panel, genome, options=CompletionOptions(overwrite=True))
    artifacts = _checkpoint_bytes(checkpoint)
    assert list((checkpoint / "blocks").glob("*.npz"))
    assert list((checkpoint / PREPARED_PANEL_DIR).glob("*/*.npz"))

    table = panel / "EUR" / "indel_reference.tsv.gz"
    with monkeypatch.context() as patch:
        patch.setattr(ld_panel.pysam, "TabixFile", _exhaust_tabix_descriptors(table))
        with pytest.raises(PanelInputUnavailable) as interrupted:
            resume_dense_completion(checkpoint)
    assert interrupted.value.errno is None
    assert interrupted.value.filename == str(table)
    assert str(interrupted.value.__cause__).startswith("could not open file")
    artifacts[Path("panel-read-version")] = (
        "bound-inputs-v1:" + scan_panel_inputs(panel, "EUR").version + "\n"
    ).encode()
    assert _checkpoint_bytes(checkpoint) == artifacts
    assert _checkpoint_bytes(dst) == old

    _resume_without_recomputing_fills(checkpoint, dst, monkeypatch)


def _exhaust_tabix_descriptors(table: Path):
    from opengwasdb.completion import ld_panel

    native_tabix = ld_panel.pysam.TabixFile

    def reopen(path: str, *, index: str):
        assert Path(path).parent == Path(index).parent == Path("/proc/self/fd")
        assert Path(os.readlink(path)) == table
        assert Path(os.readlink(index)) == table.with_suffix(".gz.tbi")
        free_fd = os.open(os.devnull, os.O_RDONLY)
        os.close(free_fd)
        limits = resource.getrlimit(resource.RLIMIT_NOFILE)
        resource.setrlimit(resource.RLIMIT_NOFILE, (free_fd, limits[1]))
        try:
            return native_tabix(path, index=index)
        finally:
            resource.setrlimit(resource.RLIMIT_NOFILE, limits)

    return reopen


def test_a_second_completion_reads_replaced_indel_evidence(
    source: Path, panel: Path, genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _project_on_the_first_eigenvector(monkeypatch)
    _write_panel_block(panel, _BLOCK, _PANEL, with_ref=False)
    published = panel / "EUR"
    _write_indel_evidence(published, "AA", "settled_agree")
    first = tmp_path / "first"
    _complete(source, first, panel, genome)
    first_record = _manifest(first)["provenance"]["completion"]
    assert first_record["panel_indels"]["n_placed"] == 1
    [old_table] = first_record["panel_indels"]["tables"]

    replacement = tmp_path / "replacement"
    replacement.mkdir()
    _write_indel_evidence(replacement, ".", "no_evidence")
    for file in replacement.iterdir():
        file.replace(published / file.name)
    second = tmp_path / "second"
    _complete(source, second, panel, genome)
    second_record = _manifest(second)["provenance"]["completion"]
    assert second_record["ld_panel_digest"] != first_record["ld_panel_digest"]
    [new_table] = second_record["panel_indels"]["tables"]
    assert new_table["sha256"] != old_table["sha256"]
    assert second_record["panel_indels"]["n_placed"] == 0
    assert second_record["panel_indels"]["unplaced"]["no_reference"] == 1


def _write_indel_evidence(directory: Path, ref: str, outcome: str) -> None:
    plain = directory / "indel_reference.tsv"
    plain.write_text(f"1\t100005\tA\tAA\t{ref}\t{outcome}\n")
    compress_indel_reference(plain)


@pytest.mark.parametrize(("alt", "ref"), [(0.2, 0.8), ("0.0000000001", "0.9999999999")])
def test_shared_cpras_keep_only_unambiguous_alt_frequencies(
    alt: float | str, ref: float | str, source: Path, panel: Path, genome: Path,
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Both copies of 100021 imply the same ALT EAF in the input text.
    # At 100016 the first block implies ALT EAF 0.8 and this one 0.6.
    _write_panel_block(panel, _BLOCK, [
        (snp, bp, ea, alt if bp == 100_021 else eaf, reference)
        for snp, bp, ea, eaf, reference in _PANEL
    ])
    _write_panel_block(panel, "100016-100021", [
        ("1:100016:A:G", 100_016, "G", 0.6, ""),
        ("1:100021:A:G", 100_021, "A", ref, ""),
    ])
    _project_on_the_first_eigenvector(monkeypatch)
    dst = tmp_path / "shared"
    _complete(source, dst, panel, genome, options=CompletionOptions(n_workers=2))
    cells = _cells(dst)
    assert cells["1:100021:A:G"][3:] == (float(np.float32(alt)), 1)
    assert cells["1:100016:A:G"][4] == 1
    assert np.isnan(cells["1:100016:A:G"][3])


@pytest.mark.parametrize("with_fills", [False, True])
def test_missing_panel_digest_refuses_recovery_of_prepared_or_completed_blocks(
    with_fills: bool, source: Path, panel: Path, genome: Path, tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _project_on_the_first_eigenvector(monkeypatch)
    dst = _old_destination(tmp_path / "recover")
    checkpoint = checkpoint_dir_for(dst)
    stop_at = "_stream_completed_arrays" if with_fills else "write_block_checkpoint"

    def interrupt(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("interrupted completion")

    with monkeypatch.context() as patch:
        patch.setattr(f"opengwasdb.layouts.dense.complete.{stop_at}", interrupt)
        with pytest.raises(RuntimeError, match="interrupted completion"):
            _complete(source, dst, panel, genome, options=CompletionOptions(overwrite=True))
    assert list((checkpoint / PREPARED_PANEL_DIR).glob("*/*.npz"))
    assert bool(list((checkpoint / "blocks").glob("*.npz"))) == with_fills
    path = checkpoint / "build_params.json"
    params = json.loads(path.read_text())
    del params["ld_panel_digest"]
    path.write_text(json.dumps(params))
    before = _checkpoint_bytes(checkpoint)
    with pytest.raises(ValueError, match="records no digest"):
        resume_dense_completion(checkpoint)
    assert _checkpoint_bytes(checkpoint) == before
    assert (dst / "previous-release").read_bytes() == b"published"


def _checkpoint_bytes(directory: Path) -> dict[Path, bytes | None]:
    return {
        path.relative_to(directory): path.read_bytes() if path.is_file() else None
        for path in directory.rglob("*")
    }


@pytest.mark.parametrize("changed", [False, True])
def test_dense_completion_refuses_incompatible_dbsnp_before_changing_destination(
    changed: bool, source: Path, genome: Path, panel: Path, tmp_path: Path,
) -> None:
    dst = _old_destination(tmp_path / "dense")
    checkpoint = _saved_params(dst, note="previous checkpoint").parent
    before = _checkpoint_bytes(checkpoint), _checkpoint_bytes(dst)
    table = dbsnp_writer_table(tmp_path / "other-dbsnp", genome, alias=999) if changed else None
    with pytest.raises(DbsnpError, match="merged SHA-256" if changed else "requires --dbsnp"):
        complete_dense_store(
            source, dst, PanelSource(str(panel), "EUR"), CompletionOptions(overwrite=True),
            byte_genome=genome, dbsnp=table,
        )

    assert (_checkpoint_bytes(checkpoint), _checkpoint_bytes(dst)) == before


def test_dense_resume_pins_the_consumed_dbsnp_arrays(
    source: Path, genome: Path, panel: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    dst = _old_destination(tmp_path / "resume-dbsnp")
    _project_on_the_first_eigenvector(monkeypatch)
    table = dbsnp_writer_table(tmp_path / "dbsnp", genome)
    with monkeypatch.context() as patch:
        def interrupt(*args: Any, **kwargs: Any) -> None:
            raise RuntimeError("stop after completed blocks")

        patch.setattr("opengwasdb.layouts.dense.complete._stream_completed_arrays", interrupt)
        with pytest.raises(RuntimeError, match="stop after completed blocks"):
            complete_dense_store(
                source, dst, PanelSource(str(panel), "EUR"), CompletionOptions(overwrite=True),
                byte_genome=genome, dbsnp=table,
            )
    checkpoint = checkpoint_dir_for(dst)
    params = checkpoint / "build_params.json"
    current_params = params.read_bytes()
    document = json.loads(current_params)
    assert document["dbsnp"] == str(table) and document["dbsnp_inputs"]
    assert list((checkpoint / "blocks").glob("*.npz"))
    previous = _checkpoint_bytes(dst)

    # A pre-Stage-B checkpoint omitted both dbSNP fields. Its completed blocks
    # must stay available to inspect, but cannot seed a 0.4.0 published Store.
    del document["dbsnp"], document["dbsnp_inputs"]
    params.write_text(json.dumps(document))
    before = _checkpoint_bytes(checkpoint)
    with pytest.raises(DbsnpError, match="requires --dbsnp"):
        resume_dense_completion(checkpoint)
    assert _checkpoint_bytes(checkpoint) == before and _checkpoint_bytes(dst) == previous
    params.write_bytes(current_params)

    # #536: the table is identified by its size, mtime and the SHA-256 derivation recorded.
    # A moved mtime is refused, naming the file.
    aliases = table / MERGED_RSID
    original = aliases.read_bytes()
    stat = aliases.stat()
    os.utime(aliases, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    before = _checkpoint_bytes(checkpoint)
    with pytest.raises(DbsnpError, match=f"{MERGED_RSID} mtime_ns"):
        resume_dense_completion(checkpoint)
    assert _checkpoint_bytes(checkpoint) == before and _checkpoint_bytes(dst) == previous

    # A different table at the same path, every receipt of it consistent (size, mtime and
    # SHA-256 re-recorded): the checkpoint pinned the other table's SHA-256.
    import hashlib

    altered = np.load(aliases)
    assert altered[-1] == 116
    altered[-1] += 1
    np.save(aliases, altered)
    assert len(aliases.read_bytes()) == len(original)
    receipt_path = table / "provenance.json"
    receipt_bytes, receipt_stat = receipt_path.read_bytes(), receipt_path.stat()
    receipt = json.loads(receipt_bytes)
    receipt["outputs"][MERGED_RSID].update(
        sha256=hashlib.sha256(aliases.read_bytes()).hexdigest(),
        mtime_ns=aliases.stat().st_mtime_ns,
    )
    receipt_path.write_text(json.dumps(receipt))
    before = _checkpoint_bytes(checkpoint)
    changed = rf"dbSNP files changed: dbsnp/{MERGED_RSID}, dbsnp/provenance\.json"
    with pytest.raises(DbsnpError, match=changed):
        resume_dense_completion(checkpoint)
    assert _checkpoint_bytes(checkpoint) == before and _checkpoint_bytes(dst) == previous

    aliases.write_bytes(original)
    os.utime(aliases, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    receipt_path.write_bytes(receipt_bytes)
    os.utime(receipt_path, ns=(receipt_stat.st_atime_ns, receipt_stat.st_mtime_ns))
    resume_dense_completion(checkpoint)
    assert not checkpoint.exists()
    assert validate_store(dst, byte_genome=genome, dbsnp=table).ok


def test_the_panel_settles_each_row_once_across_worker_reads_and_resume(
    source: Path, panel: Path, genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from opengwasdb.completion import ld_panel

    _project_on_the_first_eigenvector(monkeypatch)
    log = tmp_path / "settled"
    settle = ld_panel.to_cpra

    def record(*args: Any, **kwargs: Any) -> Any:
        with log.open("a") as handle:
            handle.write(f"{args[1]}\n")
        return settle(*args, **kwargs)

    monkeypatch.setattr(ld_panel, "to_cpra", record)
    dst = tmp_path / "settled-release"
    with monkeypatch.context() as patch:
        def interrupt(*args: Any, **kwargs: Any) -> None:
            raise RuntimeError("interrupted before writing a block")

        patch.setattr("opengwasdb.layouts.dense.complete.write_block_checkpoint", interrupt)
        with pytest.raises(RuntimeError, match="interrupted before writing a block"):
            _complete(source, dst, panel, genome, options=CompletionOptions(n_workers=2))
    resume_dense_completion(checkpoint_dir_for(dst), n_workers=2)
    assert sorted(map(int, log.read_text().splitlines())) == sorted(bp for _, bp, *_ in _PANEL)
    assert {cpra for cpra, cell in _cells(dst).items() if cell[4]} == set(_IMPUTED)


def test_a_0_3_source_under_a_0_4_completion_is_refused_by_its_format_version(
    genome: Path, panel: Path, tmp_path: Path
) -> None:
    older = build_study(tmp_path / "older", None, hg19_rows=_HG19_ROWS[1:])
    assert _manifest(older)["format_version"] == "0.3.0"
    dst = tmp_path / "older.opengwasdb"
    with pytest.raises(OlderSourceRefused, match=r"'0\.3\.0'.*[Rr]ebuild it at 0\.4\.0"):
        _complete(older, dst, panel, genome)
    assert not dst.exists()


def test_ragged_completion_requires_reference_inputs_of_the_right_series(
    source: Path, genome: Path, panel: Path, tmp_path: Path
) -> None:
    older = build_study(tmp_path / "older", None, hg19_rows=_HG19_ROWS[1:])
    panel_source = PanelSource(str(panel), "EUR")
    dst = _old_destination(tmp_path / "x")
    saved = _saved_params(dst, saved="previous checkpoint")
    before = saved.read_bytes()
    overwrite = CompletionOptions(overwrite=True)
    with pytest.raises(OlderSourceRefused):
        complete_ragged_store(older, dst, panel_source, overwrite, byte_genome=genome)
    with pytest.raises(ByteGenomeRequired):
        complete_ragged_store(source, dst, panel_source, overwrite, byte_genome=None)
    with pytest.raises(DbsnpError, match="Ragged requires --dbsnp PATH"):
        complete_ragged_store(source, dst, panel_source, overwrite, byte_genome=genome)
    assert saved.read_bytes() == before
    assert (dst / "previous-release").read_bytes() == b"published"


def test_the_cli_takes_byte_genome(
    source: Path, panel: Path, genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    from opengwasdb.cli.main import app

    _project_on_the_first_eigenvector(monkeypatch)
    dst = tmp_path / "cli.opengwasdb"
    refused = CliRunner().invoke(
        app, ["complete-dense", str(source), str(dst), "--ld-panel", str(panel)]
    )
    assert refused.exit_code != 0 and isinstance(refused.exception, ByteGenomeRequired)
    done = CliRunner().invoke(
        app,
        [
            "complete-dense", str(source), str(dst), "--ld-panel", str(panel),
            "--byte-genome", str(genome), "--dbsnp", str(study_dbsnp(genome)),
        ],
    )
    assert done.exit_code == 0, done.output
    assert _manifest(dst)["format_version"] == "0.4.0"
    assert {k for k, v in _cells(dst).items() if v[4]} == set(_IMPUTED)
    shutil.rmtree(dst)
