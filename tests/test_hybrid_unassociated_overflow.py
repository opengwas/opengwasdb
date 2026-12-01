"""An off-reference variant with no usable association is on neither Hybrid axis (#257).

The owner's ruling (27 Nov 2026): a variant off the Dense Component's axis whose
every source row is unusable -- `SE=0`, a blank effect -- holds no association, so it
is on no Hybrid build's shared axis. The two-pass build (`--reference-panel`) finds it
in Pass 1's union, so it drops it after Pass 2 and counts the drop; the single-pass
build (`--variant-reference`) never discovers it. Both write the same Store.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest
from admission_helpers import record_analyses
from store_assertions import assert_hybrid_stores_match

from opengwasdb.admission import admission_record_for
from opengwasdb.layouts.hybrid import overflow_spills
from opengwasdb.layouts.hybrid.build import (
    HybridBuildResult,
    build_hybrid_from_vcf_manifest,
    resume_hybrid_build,
)
from opengwasdb.layouts.hybrid.checkpoint import checkpoint_dir_for

PANEL = "1:100000:A:G"
#: Off the panel, every row of it unusable: SE 0 in one Analysis, no effect in the other.
UNUSABLE = "1:2000000:C:T"
#: Off the panel and usable, after UNUSABLE in genomic order: its Variant Index moves.
USABLE = "1:3000000:A:G"

_HEADER = (
    "##fileformat=VCFv4.2\n"
    '##FORMAT=<ID=ES,Number=A,Type=Float,Description="Effect size">\n'
    '##FORMAT=<ID=SE,Number=A,Type=Float,Description="Standard error">\n'
    '##FORMAT=<ID=AF,Number=A,Type=Float,Description="Alternate allele frequency">\n'
    "##SAMPLE=<ID=STUDY1,StudyType=Continuous>\n"
    "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tSTUDY1\n"
)


def _row(position: int, rsid: str, ref: str, alt: str, cell: str) -> str:
    return f"1\t{position}\t{rsid}\t{ref}\t{alt}\t.\tPASS\t.\tES:SE\t{cell}\n"


def _manifest(tmp_path: Path, sources: dict[str, list[str]]) -> Path:
    lines = [
        "trait_id\tfile_path\ttrait_name\tn\tstored_effect_scale"
        "\toriginal_sd_method\toriginal_sd\tsource_assembly"
    ]
    for trait_id, rows in sources.items():
        vcf = tmp_path / f"{trait_id}.vcf"
        vcf.write_text(_HEADER + "".join(rows), encoding="utf-8")
        lines.append(f"{trait_id}\t{vcf}\t{trait_id}\t1000\tsd\tdeclared_standardised\t\thg38")
    manifest = tmp_path / "manifest.tsv"
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return manifest


def _sources(
    *, second_name: str = "rsUNUSABLE", second_cell: str = ".:0.2", second_case: bool = False
) -> dict[str, list[str]]:
    """Two Analyses. Each holds the panel variant; UNUSABLE is named in both and
    unusable in both; USABLE is usable in the first."""
    return {
        "a": [
            _row(100_000, "rsPANEL", "A", "G", "2.0:0.5"),
            _row(2_000_000, "rsUNUSABLE", "C", "T", "1.0:0.0"),
            _row(3_000_000, "rsUSABLE", "A", "G", "0.9:0.3"),
        ],
        "b": [
            _row(100_000, "rsPANEL", "A", "G", "1.0:0.5"),
            _row(2_000_000, second_name, *(("c", "t") if second_case else ("C", "T")),
                 second_cell),
        ],
    }


def _panel(tmp_path: Path) -> Path:
    panel = tmp_path / "panel.txt"
    panel.write_text(f"{PANEL}\n", encoding="utf-8")
    return panel


def _build(
    manifest: Path, store: Path, panel: Path, *, two_pass: bool, **options: object
) -> HybridBuildResult:
    axis = {"reference_panel": panel} if two_pass else {"variant_reference": panel}
    return build_hybrid_from_vcf_manifest(
        manifest, store, store_id="s", release_id="r", **axis, **options
    )


def _axis(store: Path) -> dict[str, str]:
    with gzip.open(store / "variants.tsv.gz", "rt", encoding="utf-8") as handle:
        rows = [line.rstrip("\n").split("\t") for line in handle if not line.startswith("#")]
    return {row[5]: ("" if row[6] == "." else row[6]) for row in rows}


def _fold_sources() -> dict[str, list[str]]:
    """Three Analyses, two of them spelling UNUSABLE both ways with different effects,
    so a single-pass build's fold drops both rows and leaves it unheld."""
    conflicted = [
        _row(100_000, "rsPANEL", "A", "G", "2.0:0.5"),
        _row(2_000_000, "rsUNUSABLE", "C", "T", "1.0:0.2"),
        _row(2_000_000, "rsUNUSABLE", "T", "C", "1.0:0.2"),
        _row(3_000_000, "rsUSABLE", "A", "G", "0.9:0.3"),
    ]
    return {
        "a": conflicted,
        "b": [_row(100_000, "rsPANEL", "A", "G", "1.0:0.5"),
              _row(3_000_000, "rsUSABLE", "A", "G", "0.5:0.2")],
        "c": conflicted,
    }


def _interrupt_after_a_mark(stage: str):
    """Interrupt the first column ``stage`` marks, after its mark and before its
    remapped spill is moved over the old one: the window a resume must finish."""

    def interrupt(patch: pytest.MonkeyPatch) -> None:
        real = overflow_spills.mark_column

        def _crash(marker_dir, col: int) -> None:
            real(marker_dir, col)
            if marker_dir is not None and marker_dir.name == stage:
                raise RuntimeError(f"interrupted after marking {stage} column {col}")

        patch.setattr(overflow_spills, "mark_column", _crash)

    return interrupt


@pytest.mark.parametrize(
    ("two_pass", "interrupt", "unmoved"),
    [
        (True, _interrupt_after_a_mark("unassociated"), True),
        (False, _interrupt_after_a_mark("unassociated"), True),
    ],
    ids=["two-pass-mid-drop", "single-pass-mid-drop"],
)
def test_a_resumed_build_drops_the_variant_once(
    tmp_path, monkeypatch, two_pass, interrupt, unmoved
):
    """A checkpointed build interrupted in the drop, after a column's spill is marked
    rewritten and before it is moved, resumes to the Store and the count an
    uninterrupted build makes: a marked column is moved, never rewritten again, and
    the count survives the resume."""
    sources = _fold_sources() if not two_pass else {**_sources(), "c": _sources()["a"]}
    manifest = _manifest(tmp_path, sources)
    panel = _panel(tmp_path)
    whole = tmp_path / "whole.opengwasdb"
    expected = _build(manifest, whole, panel, two_pass=two_pass, n_workers=1)
    assert expected.n_off_panel_without_association == 1, "fixture: the build drops one"
    store = tmp_path / "resumed.opengwasdb"

    with monkeypatch.context() as patch:
        interrupt(patch)
        with pytest.raises(RuntimeError, match="interrupted"):
            _build(manifest, store, panel, two_pass=two_pass, checkpoint=True, n_workers=1)
    checkpoint = checkpoint_dir_for(store)
    spills = checkpoint / "spill"
    staged = [col for col in range(len(sources))
              if overflow_spills.staged_overflow_spill(spills, col).exists()]
    assert bool(staged) == unmoved, "fixture: the interruption left a marked spill unmoved"

    resumed = resume_hybrid_build(checkpoint)

    assert _axis(store) == {PANEL: "rsPANEL", USABLE: "rsUSABLE"}
    assert_hybrid_stores_match(whole, store)
    assert resumed.n_off_panel_without_association == 1
    summary = json.loads((admission_record_for(store) / "admission.json").read_text())
    assert summary["analyses"] == record_analyses(whole)
