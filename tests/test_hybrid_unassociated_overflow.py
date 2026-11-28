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
from opengwasdb.layouts.hybrid import build as hybrid_build
from opengwasdb.layouts.hybrid import overflow_spills
from opengwasdb.layouts.hybrid.build import (
    HybridBuildResult,
    build_hybrid_from_vcf_manifest,
    resume_hybrid_build,
)
from opengwasdb.layouts.hybrid.checkpoint import checkpoint_dir_for
from opengwasdb.validation import validate_store
from opengwasdb.validation.rule import Severity
from opengwasdb.variants.rsid import RsidConflictPolicy

#: The rule holding a Hybrid's Overflow to variants with a stored association.
OVERFLOW_ASSOCIATED = "hybrid.overflow_associated"

PANEL = "1:100000:A:G"
#: Off the panel, every row of it unusable: SE 0 in one Analysis, no effect in the other.
UNUSABLE = "1:2000000:C:T"
#: Off the panel and usable, after UNUSABLE in genomic order: its Variant Index moves.
USABLE = "1:3000000:A:G"
#: A Variant Reference row no source observes, between the two.
UNOBSERVED = "1:2500000:A:G"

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


def _counts(result: HybridBuildResult) -> tuple[int, int, int, int]:
    return (result.n_variants, result.n_panel, result.n_off_panel, result.n_overflow)


def _ledger(store: Path) -> list[str]:
    path = admission_record_for(store) / "unassociated_variants.tsv"
    return path.read_text(encoding="utf-8").splitlines() if path.exists() else []


def test_both_builds_leave_an_unusable_off_reference_variant_off_the_axis(tmp_path):
    """The ticket's reproduction, with a usable Overflow variant after it so the drop
    moves a Variant Index. Before #257 the two-pass Store held `UNUSABLE ->
    rsUNUSABLE` with no association."""
    sources = _sources()
    assert "1.0:0.0" in sources["a"][1] and ".:0.2" in sources["b"][1], (
        "fixture: every row of UNUSABLE is unusable"
    )
    manifest = _manifest(tmp_path, sources)
    panel = _panel(tmp_path)
    two_pass, single_pass = tmp_path / "two.opengwasdb", tmp_path / "single.opengwasdb"

    two = _build(manifest, two_pass, panel, two_pass=True)
    single = _build(manifest, single_pass, panel, two_pass=False)

    expected = {PANEL: "rsPANEL", USABLE: "rsUSABLE"}
    assert _axis(two_pass) == expected
    assert _axis(single_pass) == expected
    assert _counts(two) == _counts(single) == (2, 1, 1, 1)
    assert record_analyses(two_pass) == record_analyses(single_pass)
    assert validate_store(two_pass).ok
    assert_hybrid_stores_match(two_pass, single_pass)
    # The two-pass build found the variant in its union and dropped it; the
    # single-pass build never routed it, so has nothing to count.
    assert (two.n_off_panel_without_association, single.n_off_panel_without_association) == (
        1, 0
    )
    assert _ledger(two_pass) == ["alid", UNUSABLE]
    assert _ledger(single_pass) == []


def test_a_variant_its_sources_name_two_ways_is_not_counted_once_dropped(tmp_path):
    """`rsid_conflicts.n_variants` counts the stored variants a disputed key reaches.
    UNUSABLE is disputed and is not stored, so neither build counts it."""
    # A dispute is between spellings of one Routing Key (#306), so the second
    # Analysis spells it in lower case; a row with no effect names nothing to Pass
    # 1's harvest, and one with SE 0 does.
    manifest = _manifest(
        tmp_path, _sources(second_name="rsOTHER", second_cell="0.5:0", second_case=True)
    )
    panel = _panel(tmp_path)
    drop = {"on_rsid_conflict": RsidConflictPolicy.DROP}

    two = _build(manifest, tmp_path / "two.opengwasdb", panel, two_pass=True, **drop)
    single = _build(manifest, tmp_path / "single.opengwasdb", panel, two_pass=False, **drop)

    assert two.rsid_conflicts.n_keys == single.rsid_conflicts.n_keys == 1, (
        "fixture: UNUSABLE is named two ways"
    )
    assert two.rsid_conflicts.n_variants == single.rsid_conflicts.n_variants == 0


def test_a_fold_that_drops_every_row_of_a_variant_drops_the_variant(tmp_path):
    """One Analysis spells an off-reference variant in both allele orders with
    different effects: the single-pass build's fold meets the two rows and drops both,
    as the two-pass build's Pass 2 does, so the variant is on neither axis."""
    sources = {
        "a": [
            _row(100_000, "rsPANEL", "A", "G", "2.0:0.5"),
            _row(2_000_000, "rsUNUSABLE", "C", "T", "1.0:0.2"),
            _row(2_000_000, "rsUNUSABLE", "T", "C", "1.0:0.2"),
            _row(3_000_000, "rsUSABLE", "A", "G", "0.9:0.3"),
        ],
    }
    manifest = _manifest(tmp_path, sources)
    panel = _panel(tmp_path)
    two_pass, single_pass = tmp_path / "two.opengwasdb", tmp_path / "single.opengwasdb"

    two = _build(manifest, two_pass, panel, two_pass=True)
    single = _build(manifest, single_pass, panel, two_pass=False)

    dropped = [analysis["dropped"] for analysis in record_analyses(single_pass)]
    assert dropped == [{"duplicate_conflicting": 2}], "fixture: the fold met both rows"
    assert _axis(two_pass) == _axis(single_pass) == {PANEL: "rsPANEL", USABLE: "rsUSABLE"}
    assert _counts(two) == _counts(single)
    assert_hybrid_stores_match(two_pass, single_pass)
    assert single.n_off_panel_without_association == 1
    assert _ledger(single_pass) == ["alid", UNUSABLE]


def test_a_reference_narrowed_by_a_panel_drops_its_unobserved_rows(tmp_path):
    """`--variant-reference` with a `--reference-panel` that narrows it: the reference's
    rows off the panel go to the Overflow axis, and one no Analysis observes holds no
    association there, so it is dropped (#257). The Store is then the one the two-pass
    build makes from the same sources and panel."""
    reference = tmp_path / "reference.txt"
    reference.write_text(f"{PANEL}\n{UNOBSERVED}\n", encoding="utf-8")
    sources = _sources()
    assert not any("\t2500000\t" in row for rows in sources.values() for row in rows), (
        "fixture: no source observes UNOBSERVED"
    )
    manifest = _manifest(tmp_path, sources)
    panel = _panel(tmp_path)
    two_pass, narrowed = tmp_path / "two.opengwasdb", tmp_path / "narrowed.opengwasdb"

    two = _build(manifest, two_pass, panel, two_pass=True)
    single = build_hybrid_from_vcf_manifest(
        manifest, narrowed, store_id="s", release_id="r",
        variant_reference=reference, reference_panel=panel,
    )

    assert _axis(narrowed) == _axis(two_pass) == {PANEL: "rsPANEL", USABLE: "rsUSABLE"}
    assert _counts(single) == _counts(two)
    assert single.n_off_panel_without_association == 1
    assert _ledger(narrowed) == ["alid", UNOBSERVED]
    assert_hybrid_stores_match(two_pass, narrowed)


def test_validate_warns_of_an_overflow_variant_with_no_association(tmp_path, monkeypatch):
    """A release built before #257 -- the drop skipped -- holds UNUSABLE on its axis with
    no association. It validates, with a warning that counts it; the release the
    build now writes carries no such warning."""
    manifest = _manifest(tmp_path, _sources())
    panel = _panel(tmp_path)
    before, now = tmp_path / "before.opengwasdb", tmp_path / "now.opengwasdb"
    with monkeypatch.context() as patch:
        patch.setattr(
            hybrid_build, "_drop_unassociated", lambda prepared, *_args, **_kw: prepared
        )
        _build(manifest, before, panel, two_pass=True)
    assert UNUSABLE in _axis(before), "fixture: the release holds the variant"
    _build(manifest, now, panel, two_pass=True)

    held, current = validate_store(before), validate_store(now)

    assert held.ok, held.errors
    (warning,) = held.of(OVERFLOW_ASSOCIATED)
    assert warning.severity is Severity.WARNING
    assert "1 variant" in warning.message
    # Judged and passed: no warning, and no skip.
    assert current.ok
    assert current.of(OVERFLOW_ASSOCIATED) == []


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


def _interrupt_orientation(patch: pytest.MonkeyPatch) -> None:
    def _crash(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("interrupted after the fold")

    patch.setattr(hybrid_build, "_verify_eaf_orientation", _crash)


@pytest.mark.parametrize(
    ("two_pass", "interrupt", "unmoved"),
    [
        (True, _interrupt_after_a_mark("unassociated"), True),
        (True, _interrupt_orientation, False),
        (False, _interrupt_after_a_mark("fold"), True),
        (False, _interrupt_after_a_mark("unassociated"), True),
        (False, _interrupt_orientation, False),
    ],
    ids=["two-pass-mid-drop", "two-pass-after-the-fold", "single-pass-mid-fold",
         "single-pass-mid-drop", "single-pass-after-the-fold"],
)
def test_a_resumed_build_drops_the_variant_once(
    tmp_path, monkeypatch, two_pass, interrupt, unmoved
):
    """A checkpointed build interrupted after a column's spill is marked rewritten and
    before it is moved -- in the fold or in the drop -- or after the fold is recorded,
    resumes to the Store and the count an uninterrupted build makes: a marked column is
    moved, never rewritten again, and the count survives the resume."""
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
