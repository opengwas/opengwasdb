"""A Hybrid build's Pass 2 and fold, by the spills they write.

Each build in `hybrid_pass2_fixtures` meets the cases the key join has to keep:
Overflow routing, off-reference routing, a site spelt in two cases, and
duplicate rows judged as Admission judges them (ADR 0072, D5). An off-panel
variant no Overflow spill holds a row of leaves the axis (#257).
"""

from __future__ import annotations

from pathlib import Path

import hybrid_pass2_fixtures as fixtures
import pytest
from extraction_fixtures import extract_from_manifest
from pass2_fixtures import _manifest

from opengwasdb.admission import admission_record_for
from opengwasdb.layouts.hybrid import build as hybrid_build
from opengwasdb.variants.reference import read_variant_reference, write_variant_reference


@pytest.fixture(scope="module")
def builds(tmp_path_factory) -> dict[str, tuple[Path, fixtures.Spills]]:
    root = tmp_path_factory.mktemp("hybrid-pass2")
    built = {}
    for which in ("two_pass", "single_pass_panel"):
        with pytest.MonkeyPatch.context() as patch, fixtures.captured_spills(patch) as spills:
            built[which] = (fixtures.build(root / which, which), spills)
    return built


def _length(spills: fixtures.Spills, stage: str, col: int) -> int:
    arrays = spills[stage][col]
    return len(arrays[next(iter(arrays))])


# ── the fixtures hold their cases ────────────────────────────────────────────


def test_two_pass_sends_every_indel_to_the_overflow_and_nothing_off_reference(builds):
    _, spills = builds["two_pass"]
    assert [_length(spills, "overflow", col) for col in (0, 1)] == [5, 5]
    assert [_length(spills, "dense", col) for col in (0, 1)] == [5, 2]
    assert [_length(spills, "off_reference", col) for col in (0, 1)] == [0, 0]
    assert spills["folded"] == {}


def test_a_panel_narrowed_reference_drops_its_row_no_overflow_association_holds(builds):
    """`--variant-reference` with a `--reference-panel` narrowing it: `3:8000:A:G` is a
    reference row off the panel whose Overflow spills hold no row of it after the fold,
    so it leaves the axis and the record names it (#257). The spills are those of
    `0055dd6`, which left it on the axis."""
    store, _ = builds["single_pass_panel"]
    reference = read_variant_reference(store.parent / "alpha.variant-ref.tsv.gz")
    assert "3:8000:A:G" in reference.alids, "fixture: the reference lists the variant"
    assert "3:8000:A:G" not in fixtures.axis(store)
    ledger = admission_record_for(store) / "unassociated_variants.tsv"
    assert ledger.read_text(encoding="utf-8").split() == ["alid", "3:8000:A:G"]


# ── the spills are the ones written at 0055dd6 ───────────────────────────────


# ── a refusal a route table makes reaches the Hybrid build unchanged ─────────


def test_a_reference_sending_one_routing_key_two_ways_refuses_the_hybrid_build(tmp_path):
    """Two spellings of one site are one Routing Key (ADR 0075), so a Variant
    Reference sending them to different variants is refused, and no Store is
    left."""
    manifest = _manifest(tmp_path, ["alpha"])
    reference = tmp_path / "ambiguous.variant-ref.tsv.gz"
    extract_from_manifest(manifest, reference)
    ambiguous = tmp_path / "ambiguous-spelling.variant-ref.tsv.gz"
    write_variant_reference(
        ambiguous,
        ["3:1000:A:G", "3:2000:A:G"],
        {("3", 1000, "a", "g"): "3:1000:A:G", ("3", 1000, "A", "G"): "3:2000:A:G"},
        reoriented=(),
    )
    store = tmp_path / "refused.opengwasdb"

    with pytest.raises(ValueError, match="conflicting variants after case folding") as refused:
        hybrid_build.build_hybrid_from_vcf_manifest(
            manifest, store, variant_reference=ambiguous, store_id="s", release_id="r",
        )
    assert "'3:1000:A:G'" in str(refused.value) or "3:1000:" in str(refused.value)
    assert not store.exists()
