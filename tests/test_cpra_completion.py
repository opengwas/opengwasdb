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

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from ogquery.genome import write_byte_genome
from ogquery.release import open_release

from opengwasdb.completion.genome import (
    ByteGenomeNotTheSources,
    ByteGenomeRequired,
    CpraCompletionNotBuilt,
    OlderSourceRefused,
)
from opengwasdb.completion.ld_panel import PanelSource
from opengwasdb.layouts.dense.complete import complete_dense_store, resume_dense_completion
from opengwasdb.layouts.hybrid.complete import complete_hybrid_store
from opengwasdb.layouts.ragged.complete import complete_ragged_store
from opengwasdb.store.open import open_store
from opengwasdb.validation.rule import Severity
from opengwasdb.validation.validate import validate_store
from tests.cpra_genome import contig, write_genome
from tests.test_cpra_builds import _HG19_ROWS, build_study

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
#: The source's cells, which completion carries unchanged (`test_cpra_builds._EXPECTED`).
_OBSERVED = {
    "1:100003:T:C": ("a", 5.0, 0.2),
    "1:100004:CA:C": ("a", 2.0, 0.3),
    "1:100011:C:T": ("a", -2.0, 0.7),
    "1:100013:C:T": ("a", 2.0, 0.1),
    "3:100004:CA:C": ("b", 2.0, 0.6),
    "3:100009:G:A": ("b", 3.0, 0.5),
}


def write_panel(root: Path) -> Path:
    block_dir = root / "EUR" / "1"
    block_dir.mkdir(parents=True)
    lines = ["CHR\tSNP\tOA\tEA\tEAF\tBP\tREF"]
    for snp, bp, ea, eaf, ref in _PANEL:
        a, b = snp.split(":")[2:]
        lines.append(f"1\t{snp}\t{b if ea == a else a}\t{ea}\t{eaf}\t{bp}\t{ref}")
    (block_dir / f"{_BLOCK}.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    values, vectors = np.linalg.eigh(np.ones((len(_PANEL), len(_PANEL))))
    np.savez_compressed(
        block_dir / f"{_BLOCK}.ldeig", values=values[::-1], vectors=vectors[:, ::-1]
    )
    return root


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
    return write_genome(tmp_path_factory.mktemp("genome") / "grch38.bytes")


@pytest.fixture(scope="module")
def source(genome: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    return build_study(tmp_path_factory.mktemp("study"), genome)


@pytest.fixture
def panel(tmp_path: Path) -> Path:
    return write_panel(tmp_path / "panel")


def _complete(source: Path, dst: Path, panel: Path, genome: Path | None, **kw: Any) -> Any:
    return complete_dense_store(
        source, dst, PanelSource(str(panel), "EUR"), byte_genome=genome, **kw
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
    # a row the panel added has no `source_cpra`, and no row names an rsid of its own
    assert [row[7] for row in rows if row[5] in _IMPUTED] == [".", "."]
    assert {row[6] for row in rows} == {"."}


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


def test_the_completed_release_passes_validate_with_the_byte_genome_but_the_rsid_rules(
    completed: Path, genome: Path
) -> None:
    result = validate_store(completed, byte_genome=genome)
    # The builders write no dbSNP rsid index until #524 stage B; the spec fails its absence.
    assert result.failed() == {
        "manifest.dbsnp", "variant_table.rsid_integer_index", "variant_table.rsid_alias_index",
    }
    # The genome's rules ran on it, not skipped: the REFs and the indel are the genome's.
    for rule in ("variant_table.ref_alt", "variant_table.indel_left_aligned"):
        assert rule in {f.rule for f in result.findings} or _ran(result, rule), rule
        assert not [f for f in result.of(rule) if f.severity is Severity.SKIP], rule


def _ran(result: Any, rule: str) -> bool:
    """A rule that passed records nothing; one asked and skipped records a skip."""
    return not result.of(rule)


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
    with pytest.raises(RuntimeError, match="crash after the axis"):
        _complete(source, dst, panel, genome)
    params = json.loads(
        (checkpoint.checkpoint_dir_for(dst) / "build_params.json").read_text(encoding="utf-8")
    )
    assert params["byte_genome"] == str(genome.resolve())
    monkeypatch.setattr("opengwasdb.layouts.dense.complete.write_block_checkpoint", original)
    resume_dense_completion(checkpoint.checkpoint_dir_for(dst))
    cells = _cells(dst)
    assert {k for k, v in cells.items() if v[4]} == set(_IMPUTED)
    for cpra, (z, se, eaf) in _IMPUTED.items():
        assert cells[cpra][1:4] == pytest.approx((z, se, eaf), abs=2e-3), cpra
    assert _manifest(dst)["format_version"] == "0.4.0"


def test_a_0_4_0_source_without_a_byte_genome_is_refused_before_anything_is_written(
    source: Path, panel: Path, tmp_path: Path
) -> None:
    dst = tmp_path / "none.opengwasdb"
    with pytest.raises(ByteGenomeRequired, match="--byte-genome"):
        _complete(source, dst, panel, None)
    assert not dst.exists() and not (tmp_path / ".none.opengwasdb.checkpoint").exists()


def test_a_byte_genome_of_another_sequence_is_refused_naming_both_digests(
    source: Path, panel: Path, tmp_path: Path
) -> None:
    bases = contig()
    other = write_byte_genome(
        tmp_path / "other.bytes",
        [("1", [bases[:-1] + "A" if bases[-1] != "A" else bases[:-1] + "C"]), ("3", [bases])],
        assembly="GRCh38",
        provenance={},
    )
    from ogquery.genome import ByteGenome

    with ByteGenome.open(other) as opened:
        other_digest = opened.digest()
    wanted = _manifest(source)["cpra_normal_form"]["sequence"]["digest"]
    assert other_digest != wanted
    dst = tmp_path / "other.opengwasdb"
    with pytest.raises(ByteGenomeNotTheSources) as refused:
        _complete(source, dst, panel, other)
    assert other_digest in str(refused.value) and wanted in str(refused.value)
    assert not dst.exists()


def test_a_0_3_source_under_a_0_4_completion_is_refused_by_its_format_version(
    genome: Path, panel: Path, tmp_path: Path
) -> None:
    older = build_study(tmp_path / "older", None, hg19_rows=_HG19_ROWS[1:])
    assert _manifest(older)["format_version"] == "0.3.0"
    dst = tmp_path / "older.opengwasdb"
    with pytest.raises(OlderSourceRefused, match=r"'0\.3\.0'.*[Rr]ebuild it at 0\.4\.0"):
        _complete(older, dst, panel, genome)
    assert not dst.exists()


def test_ragged_and_hybrid_refuse_the_byte_genome_for_a_0_3_source_and_any_0_4_0_source(
    source: Path, genome: Path, panel: Path, tmp_path: Path
) -> None:
    older = build_study(tmp_path / "older", None, hg19_rows=_HG19_ROWS[1:])
    panel_source = PanelSource(str(panel), "EUR")
    for complete in (complete_ragged_store, complete_hybrid_store):
        with pytest.raises(OlderSourceRefused):
            complete(older, tmp_path / "x", panel_source, byte_genome=genome)
        with pytest.raises(ByteGenomeRequired):
            complete(source, tmp_path / "x", panel_source, byte_genome=None)
        with pytest.raises(CpraCompletionNotBuilt, match="0.4.0 Dense release only"):
            complete(source, tmp_path / "x", panel_source, byte_genome=genome)
    assert not (tmp_path / "x").exists()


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
            "--byte-genome", str(genome),
        ],
    )
    assert done.exit_code == 0, done.output
    assert _manifest(dst)["format_version"] == "0.4.0"
    assert {k for k, v in _cells(dst).items() if v[4]} == set(_IMPUTED)
    shutil.rmtree(dst)
