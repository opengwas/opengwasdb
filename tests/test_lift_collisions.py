"""Builders drop the sources of a lift collision, count each row, and record each (#325);
a plain-ALID Variant Reference lifts an hg19 source's rows (#260); a lift that lands where
GRCh38 has no sequence drops the row and counts it (#410).

A collision's statistics must never reach the ALID: whichever source's row was read
last would own it, and its rsid would name the other. The routing-level cases are in
`test_variant_routing.py`; these run Dense, Hybrid and Ragged SSF builds through the
real chain (`liftover_fixtures`), whose arithmetic is worked in its docstring.

A plain list names hg38 ALIDs and nothing else, so a single-pass build cannot read an
hg19 row's place from it: the row is lifted in Pass 2 by the lift the two-pass build
uses, and the list then decides which ALIDs exist. The oracle is the two-pass build of
the same manifest, built beside the single-pass one and compared cell for cell; the
chain's arithmetic, worked in `liftover_fixtures.write_reverse_collision_chain`, fixes
the literal expectations.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
from admission_helpers import lift_collision_ledger, record_analyses
from lift_collision_fixtures import CLEAN, LEDGER, ROWS, named_row
from liftover_fixtures import (
    vcf_manifest,
    vcf_row,
    write_collision_chain,
    write_reverse_collision_chain,
)
from residual_fixtures import write_gwas_vcf_with_eaf
from test_lift_off_primary import _alids, _logged, _ssf_build, _ssf_row

from opengwasdb.admission import admission_record_for
from opengwasdb.layouts.dense.build_vcf import build_dense_from_vcf_manifest
from opengwasdb.layouts.hybrid.build import build_hybrid_from_vcf_manifest
from opengwasdb.query import query_store
from opengwasdb.variants.reference import write_variant_reference


def _vcfs(tmp_path: Path):
    return {
        name: write_gwas_vcf_with_eaf(tmp_path / f"{name}.vcf", ROWS) for name in ("a", "b")
    }


def _check_record(store: Path, *, stage: str | None = None, ledger=LEDGER):
    analyses = record_analyses(store)
    assert analyses, "fixture: the record names Analyses to judge"
    for index, analysis in enumerate(analyses):
        assert analysis["dropped"] == {"lift_collision": 2}
        assert (analysis["examined"], analysis["admitted"]) == (3, 1)
        assert _logged(store, index, stage) == [
            "1:501:A:G\tlift_collision", "1:1001:A:G\tlift_collision"
        ]
    assert lift_collision_ledger(store)[0] == "target_alid\tsource_key\trsid"
    assert sorted(lift_collision_ledger(store)[1:]) == sorted(ledger)


def test_ragged_ssf_drops_both_sources_and_counts_them_as_collisions(tmp_path):
    chain = write_collision_chain(tmp_path / "forward.chain")
    rows = [
        _ssf_row("1", 501, "A", "G", "rs_first"),
        _ssf_row("1", 1_001, "A", "G", "rs_second"),
        _ssf_row("1", 1_501, "C", "T", "rs_clean"),
    ]
    store = _ssf_build(tmp_path, [("a", "GRCh37", rows)], chain_file=chain)

    assert _alids(store) == {CLEAN}
    (analysis,) = record_analyses(store)
    assert analysis["dropped"] == {"lift_collision": 2}
    assert (analysis["examined"], analysis["admitted"]) == (3, 1)
    assert sorted(_logged(store, 0)) == [
        "1:1001:A:G\tlift_collision", "1:501:A:G\tlift_collision"
    ]
    lift = json.loads((store / "manifest.json").read_text(encoding="utf-8"))["provenance"]["lift"]
    assert (lift["n_lifted"], lift["n_unmapped"]) == (3, 0), "collided sites are not unmapped"
    assert sorted(lift_collision_ledger(store)[1:]) == sorted(LEDGER)


def _hybrid_fold(tmp_path: Path, **options) -> Path:
    """A Hybrid build against an artifact that routes hg19 1501 to 6001 and names it,
    so 501 and 1001 are off-reference: the fold places them, or drops them."""
    from opengwasdb.layouts.hybrid.build import build_hybrid_from_vcf_manifest
    from opengwasdb.variants.reference import write_variant_reference

    chain = write_collision_chain(tmp_path / "forward.chain")
    reference = tmp_path / "axis.variant-ref.tsv.gz"
    write_variant_reference(
        reference, [CLEAN], {("1", 1_501, "C", "T"): CLEAN}, {CLEAN: "rs_clean"},
        reoriented=(),
    )
    store = tmp_path / "hybrid.opengwasdb"
    build_hybrid_from_vcf_manifest(
        vcf_manifest(tmp_path, _vcfs(tmp_path), assembly="hg19"), store,
        store_id="h", release_id="v1", chain_file=chain, variant_reference=reference, **options,
    )
    return store


def _pass_2_misses_the_collisions(patch: pytest.MonkeyPatch) -> None:
    """Make Pass 2 spill the rows the harvest found colliding, so the fold meets them.

    Every Variant Reference is harvested (#258), so Pass 2 drops them by key and no
    build reaches the fold's own collision resolution; this is the one way to test
    that guard and what it records."""
    from opengwasdb.layouts.hybrid import build as hybrid_build

    real = hybrid_build._resolve_column_hybrid

    def _unguarded(table, row, gate, axes, folds, off_primary, _lift_collided, **kwargs):
        return real(table, row, gate, axes, folds, off_primary, frozenset(), **kwargs)

    patch.setattr(hybrid_build, "_resolve_column_hybrid", _unguarded)


def test_a_fold_interrupted_after_its_axis_is_recorded_resumes_with_the_ledger(
    tmp_path, monkeypatch
):
    """The axis is resumable once recorded; the identities of what the fold dropped must
    be recorded with it, or a resumed fold counts the drops and never names them. The
    fold itself is interrupted, and the ledger is deleted, so nothing written before can
    stand in for what the resume restores. The fold names each source by the rsid the
    harvest found, though the reference names rsids of its own (#258; #325's review)."""
    from opengwasdb.layouts.hybrid import build as hybrid_build
    from opengwasdb.layouts.hybrid.build import resume_hybrid_build
    from opengwasdb.layouts.hybrid.checkpoint import checkpoint_dir_for

    def _interrupted(col: int) -> int:
        raise RuntimeError("interrupted in the fold")

    with monkeypatch.context() as patch:
        _pass_2_misses_the_collisions(patch)
        patch.setattr(hybrid_build, "_fold_column", _interrupted)
        with pytest.raises(RuntimeError, match="interrupted in the fold"):
            _hybrid_fold(tmp_path, checkpoint=True)
    store = tmp_path / "hybrid.opengwasdb"
    checkpoint = checkpoint_dir_for(store)
    assert (checkpoint / "axis.npz").exists(), "fixture: the axis was recorded"
    (admission_record_for(store) / "lift_collisions.tsv").unlink()

    resume_hybrid_build(checkpoint)

    _check_record(store, stage="fold")


# ── a plain-ALID Variant Reference (#260) ──────────────────────────────────

# The reverse-collision chain: hg19 chr1 [1, 1000] lifts forward to p + 5000, and
# [1001, 2000] lifts onto the reverse strand at 6502 - p, alleles complemented. Each
# row's z is ES/SE = 10 * ES for its ALT allele; stored, it is signed for the ALID's
# first allele, so a row whose (projected) ALT is that allele keeps its sign.
#: hg19 rows of one source, each with the hg38 ALID the chain gives it (None: dropped).
HG19_ROWS = (
    # 501 and 1001 both reach 1:5501:A:G (1001 T>C complemented): a collision.
    (named_row(501, "A", "G", "rs501", es=0.11), None),
    (named_row(1_001, "T", "C", "rs1001", es=0.12), None),
    # 601 lifts forward to 5601; the list also holds 1:601:C:T, the identity trap.
    (named_row(601, "C", "T", "rs601", es=0.13), "1:5601:C:T"),
    # 1501 lifts reverse to 5001, re-oriented.
    (named_row(1_501, "C", "T", "rs1501", es=0.14), "1:5001:A:G"),
    # Off the list: 701 forward, and 1201 reverse (G>T complemented to C>A).
    (named_row(701, "G", "A", "rs701", es=0.15), "1:5701:A:G"),
    (named_row(1_201, "G", "T", "rs1201", es=0.16), "1:5301:A:C"),
    # Outside every chain block: the lift fails (1 of 7 hg19 sites, 14%).
    (named_row(50_001, "A", "G", "rs_unlifted", es=0.17), None),
)
#: The plain list: hg38 ALIDs only. 1:501:A:G and 1:601:C:T are hg19 coordinates of
#: rows that must never land on them; 1:5501:A:G is the collided ALID.
PLAIN_LIST = (
    "1:501:A:G", "1:601:C:T", "1:1501:C:T", "1:5001:A:G", "1:5501:A:G", "1:5601:C:T",
    "1:9001:A:C",
)
#: Below the fixture's 1-in-7 failure rate, so the failure is counted, not refused.
THRESHOLD = 0.2


def _hg19_vcf(tmp_path: Path) -> Path:
    return write_gwas_vcf_with_eaf(tmp_path / "b.vcf", [row for row, _ in HG19_ROWS])


def _plain_list(tmp_path: Path, alids=PLAIN_LIST) -> Path:
    path = tmp_path / "panel_alids.txt"
    path.write_text("".join(f"{alid}\n" for alid in alids), encoding="utf-8")
    return path


def _analysis_ids(store: Path) -> list[str]:
    lines = (store / "analyses.tsv").read_text(encoding="utf-8").splitlines()
    column = lines[0].split("\t").index("analysis_id")
    return [line.split("\t")[column] for line in lines[1:]]


def _cells(store: Path) -> tuple[dict[str, str], dict[tuple[str, str], tuple[float, ...]]]:
    """Each stored ALID's rsid, and every stored association by (ALID, Analysis)."""
    with query_store(store) as query:
        table = query.variants_table()
        rsids = {row["alid"]: row["rsid"] or "" for row in table.values()}
        alids = [row["alid"] for row in table.values()]
        cells: dict[tuple[str, str], tuple[float, ...]] = {}
        for analysis in _analysis_ids(store):
            found = query.lookup(alids, [analysis])
            for index, z, se, eaf in zip(
                found.variant_index, found.z, found.se, found.eaf, strict=True
            ):
                if not math.isnan(float(z)):
                    cells[(table[int(index)]["alid"], analysis)] = (
                        round(float(z), 4), round(float(se), 4), round(float(eaf), 4)
                    )
    return rsids, cells


def _assert_fixture_meaningful(two_pass_cells: dict, listed: set[str]) -> None:
    """The two-pass oracle stores what the chain arithmetic says, so it can judge."""
    stored = {alid for alid, _ in two_pass_cells}
    assert "1:5601:C:T" in stored & listed, "a lifted row on the list"
    assert {"1:5701:A:G", "1:5301:A:C"} <= stored - listed, "lifted rows off the list"
    assert not {"1:501:A:G", "1:601:C:T", "1:5501:A:G"} & stored, "trap ALIDs stay empty"


def _dense_build(tmp_path: Path, vcfs: dict[str, Path], assembly, *, plain: bool) -> Path:
    """A Dense build of ``vcfs``: single-pass against the plain list, or two-pass."""
    chain = write_reverse_collision_chain(tmp_path / "reverse.chain")
    store = tmp_path / ("single.opengwasdb" if plain else "two.opengwasdb")
    build_dense_from_vcf_manifest(
        vcf_manifest(tmp_path, vcfs, assembly=assembly), store, store_id="s",
        release_id="r", chain_file=chain, liftover_failure_threshold=THRESHOLD,
        variant_reference=_plain_list(tmp_path) if plain else None,
    )
    return store


def _assert_dense_matches_on_the_list(two_pass: Path, single_pass: Path) -> None:
    """Dense keeps the list's ALIDs, so the single-pass store is the two-pass store
    restricted to them: every association and rsid on the same ALID."""
    listed = set(PLAIN_LIST)
    two_rsids, two_cells = _cells(two_pass)
    one_rsids, one_cells = _cells(single_pass)
    _assert_fixture_meaningful(two_cells, listed)
    assert set(one_rsids) == listed
    assert one_cells == {key: cell for key, cell in two_cells.items() if key[0] in listed}
    assert one_rsids == {alid: two_rsids.get(alid, "") for alid in listed}


def test_dense_plain_list_stores_what_the_two_pass_build_stores(tmp_path):
    """An hg19 source lifts in Pass 2 against the supplied list, and stores what the
    two-pass build stores on the list's ALIDs."""
    vcfs = {"b": _hg19_vcf(tmp_path)}
    two_pass = _dense_build(tmp_path, vcfs, "hg19", plain=False)
    single_pass = _dense_build(tmp_path, vcfs, "hg19", plain=True)
    _assert_dense_matches_on_the_list(two_pass, single_pass)
    rsids, cells = _cells(single_pass)
    assert ("1:601:C:T", "b") not in cells, "hg19 601 is not stored at its own coordinate"
    assert cells[("1:5601:C:T", "b")][0] == pytest.approx(-1.3, abs=0.01)
    assert cells[("1:5001:A:G", "b")][0] == pytest.approx(1.4, abs=0.01), "re-oriented"
    assert rsids["1:5001:A:G"] == "rs1501"


def _collision_rows() -> list[str]:
    return [
        named_row(501, "A", "G", "rs_first"),
        named_row(1_001, "A", "G", "rs_second"),
        named_row(1_501, "C", "T", "rs_clean"),
    ]


def _collision_build(tmp_path: Path, **options) -> Path:
    """A Hybrid build of Analyses a and b, each holding the collision rows."""
    chain = write_collision_chain(tmp_path / "forward.chain")
    rows = _collision_rows()
    vcfs = {name: write_gwas_vcf_with_eaf(tmp_path / f"{name}.vcf", rows) for name in ("a", "b")}
    store = tmp_path / "store.opengwasdb"
    build_hybrid_from_vcf_manifest(
        vcf_manifest(tmp_path, vcfs, assembly="hg19"), store, store_id="s", release_id="r",
        chain_file=chain, **options,
    )
    return store


def _frozen_artifact(tmp_path: Path, rsid_by_alid: dict[str, str]) -> Path:
    """An artifact extracted before #325: hg19 501 and 1001 both route to 1:5501:A:G."""
    artifact = tmp_path / "frozen.variant-ref.tsv.gz"
    write_variant_reference(
        artifact,
        ["1:5501:A:G", "1:6001:C:T"],
        {
            ("1", 501, "A", "G"): "1:5501:A:G",
            ("1", 1_001, "A", "G"): "1:5501:A:G",
            ("1", 1_501, "C", "T"): "1:6001:C:T",
        },
        rsid_by_alid,
        reoriented=(),
    )
    return artifact


def _assert_only_the_clean_row_is_stored(store: Path, lift_collision: int) -> list:
    """Each Analysis stores 6001 alone and counts ``lift_collision`` rows; returns them."""
    _rsids, cells = _cells(store)
    assert set(cells) == {("1:6001:C:T", "a"), ("1:6001:C:T", "b")}
    analyses = record_analyses(store)
    assert len(analyses) == 2, "fixture: the record names both Analyses"
    for analysis in analyses:
        assert analysis["dropped"]["lift_collision"] == lift_collision
    return analyses


def test_a_frozen_artifact_routing_two_loci_to_one_alid_drops_both(tmp_path):
    """An artifact extracted before #325 routes hg19 501 and 1001 to 1:5501:A:G: both
    sources are dropped and recorded, and the ALID holds no association."""
    artifact = _frozen_artifact(tmp_path, {"1:5501:A:G": "rs_first", "1:6001:C:T": "rs_clean"})
    store = _collision_build(tmp_path, variant_reference=artifact)
    for analysis in _assert_only_the_clean_row_is_stored(store, 2):
        assert analysis["dropped"] == {"lift_collision": 2}
    ledger = sorted(line.rsplit("\t", 1)[0] for line in lift_collision_ledger(store)[1:])
    assert ledger == sorted(line.rsplit("\t", 1)[0] for line in LEDGER)


# ── a lift outside the sequence (#410) ─────────────────────────────────────
#
# Admission judges a GRCh38 row's own position; a lifted row reaches it at its source
# coordinate, so the judgement of where its lift landed is the lift's (`split_lifted`).
# A row lifted into an assembly gap (a run of two or more `N`) is `in_assembly_gap`, and
# one lifted past its contig's last base is `past_contig_end`. The chain is built here:
# hg19 chr1 lands in chr1's leading gap (1-10,000); hg19 chr2:1-2 in the 2 bp gap at
# chr1:121,757,967-121,757,968, and chr2:3 on the base after it, which has sequence;
# hg19 chr3 past chr1's last base, 248,956,422. The test reads the committed gap table.

_TARGET_SIZE = 249_000_000

#: Source sites as ``(hg19 contig, position, REF, ALT)``, and where the chain puts them.
LEADING_GAP = ("1", 500, "G", "A")  # -> 1:4500, in 1-10,000
TWO_BP_GAP = ("2", 1, "G", "A")  # -> 1:121757967, in 121,757,967-121,757,968
PAST_END = ("3", 600, "G", "A")  # -> 1:248956600, past 248,956,422
CONTROL = ("2", 3, "G", "A")  # -> 1:121757969, which has sequence
CONTROL_ALID = "1:121757969:A:G"


def _chain(path: Path) -> Path:
    """Three forward blocks, all onto GRCh38 chr1, at the offsets the sites name."""
    blocks = [("chr1", 4_000), ("chr2", 121_757_966), ("chr3", 248_956_000)]
    path.write_text(
        "".join(
            f"chain 1000 {source} 1000 + 0 1000 chr1 {_TARGET_SIZE} + {start} {start + 1000} "
            f"{i}\n1000\n\n"
            for i, (source, start) in enumerate(blocks, start=1)
        ),
        encoding="utf-8",
    )
    return path


@pytest.fixture()
def chain(tmp_path: Path) -> Path:
    return _chain(tmp_path / "outside.chain")


def _rows() -> list[str]:
    return [vcf_row(*site) for site in (LEADING_GAP, TWO_BP_GAP, CONTROL, PAST_END)]


@pytest.mark.assembly_gaps
def test_extraction_leaves_out_a_lift_outside_the_sequence(tmp_path, chain, caplog):
    import logging

    from extraction_fixtures import extract_from_manifest

    from opengwasdb.variants.reference import read_variant_reference

    manifest = vcf_manifest(tmp_path, {"a": write_gwas_vcf_with_eaf(tmp_path / "e.vcf", _rows())})
    artifact = tmp_path / "ref.variant-ref.tsv.gz"
    caplog.set_level(logging.WARNING)
    extract_from_manifest(manifest, artifact, chain_file=chain, liftover_failure_threshold=0.0)
    reference = read_variant_reference(artifact)
    assert list(reference.alids) == [CONTROL_ALID]
    assert set(reference.source_lookup) == {CONTROL}
    assert "3 source key(s) lifted where no Store row can be" in caplog.text
    assert "(in_assembly_gap: 2, past_contig_end: 1)" in caplog.text


