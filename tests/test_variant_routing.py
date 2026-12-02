"""Variant Routing at its interface: `route_variants`, `RoutedNames`, `RouteTable`.

Every source is a `FakeReader`, opened through `route_variants`' reader seam,
and every lift goes through a chain whose strands are known by construction
(`liftover_fixtures`), so no Store is built and no fixture VCF is parsed.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace

import numpy as np
import pytest
from liftover_fixtures import (
    write_collision_chain,
    write_identity_collision_chain,
    write_two_strand_chain,
)

from opengwasdb.model.enums import StoredEffectScale
from opengwasdb.readers.fake import FakeReader
from opengwasdb.readers.interface import ReaderAssociation, SourceVariant
from opengwasdb.readers.registry import SourceSpec
from opengwasdb.variants.reference import VariantReference
from opengwasdb.variants.routing import (
    FromReference,
    LiftedUnion,
    RouteTable,
    place_sites,
    route_variants,
)
from opengwasdb.variants.routing import lift as lift_module
from opengwasdb.variants.routing.lift import (
    DroppedSource,
    LiftDrops,
)
from opengwasdb.variants.rsid import RsidConflictPolicy

#: The fake sources of the running test, by path. Forked Pass 1 workers
#: inherit it, so the reader factory below works at any worker count.
_SOURCES: dict[str, FakeReader] = {}

Site = tuple[str, int, str, str]


@pytest.fixture(autouse=True)
def _fresh_sources() -> Iterator[None]:
    _SOURCES.clear()
    yield
    _SOURCES.clear()


def _fake_reader(spec: SourceSpec) -> FakeReader:
    return _SOURCES[spec.path]


def _source(
    name: str, assembly: str, variants: list[tuple[str, int, str, str, str]]
) -> SourceSpec:
    """A fake source naming ``variants`` as ``(chrom, pos, ref, alt, rsid)``."""
    _SOURCES[name] = FakeReader(
        variants=[SourceVariant(*variant) for variant in variants]
    )
    return SourceSpec(name, name, "fake", assembly, StoredEffectScale.SD)


def _association(site: Site, z: float, *, eaf: float | None = None) -> ReaderAssociation:
    chrom, pos, ref, alt = site
    return ReaderAssociation(
        chrom, pos, ref, alt, z, 0.1, StoredEffectScale.SD, eaf=eaf,
    )


def _route(sources, authority, **kwargs):
    return route_variants(sources, authority, readers=_fake_reader, **kwargs)


def _reference(source_lookup: dict[Site, str]) -> VariantReference:
    """A reference that names no rsids, routing exactly ``source_lookup``."""
    alids = sorted(set(source_lookup.values()))
    return VariantReference(
        alids, source_lookup, {}, explicit_source_keys=True, reoriented=frozenset()
    )


# ── route_variants and RoutedNames ───────────────────────────────────────────


def test_the_first_source_to_name_a_site_names_its_variant():
    """First named wins, in source order -- not rsid order, and not whichever
    worker finished first (issues #109, #192, #398)."""
    n_workers = 2
    first = _source("a", "hg38", [("1", 100, "A", "G", ""), ("1", 200, "C", "T", "rsZ")])
    second = _source("b", "hg38", [("1", 100, "A", "G", "rs9"), ("1", 200, "C", "T", "rsA")])
    third = _source("c", "hg38", [("1", 100, "A", "G", "rs1"), ("2", 50, "G", "A", "")])

    routing = _route(
        [first, second, third], LiftedUnion(), n_workers=n_workers
    )

    assert routing.alids == ["1:100:A:G", "1:200:C:T", "2:50:A:G"]
    assert routing.names.rsid_by_alid == {"1:100:A:G": "rs9", "1:200:C:T": "rsZ"}
    assert not routing.names.pending


def _named_reference() -> VariantReference:
    """An artifact routing 1:100 and 1:200, and naming only 1:100: rsREF."""
    return VariantReference(
        ["1:100:A:G", "1:200:C:T"],
        {("1", 100, "A", "G"): "1:100:A:G", ("1", 200, "C", "T"): "1:200:C:T"},
        {"1:100:A:G": "rsREF"},
        True,
        frozenset(),
    )


def test_drop_under_a_named_reference_keeps_its_name_and_unnames_the_rest():
    """Under ``drop`` a variant the sources name two ways is unnamed, unless the
    reference names it: then the reference's name is stored, and no variant is
    counted as left unnamed (#258). Here the disputed variant is one the
    reference leaves unnamed, so it is unnamed and counted."""
    disputed, expected, n_variants = "1:200", {"1:100:A:G": "rsREF"}, 1
    chrom, pos = disputed.split(":")
    other = "1:200" if disputed == "1:100" else "1:100"
    alleles = {"1:100": ("A", "G"), "1:200": ("C", "T")}
    # Two spellings of one Routing Key: one site's names are first-named per source.
    rows_a = [(chrom, int(pos), *alleles[disputed], "rsONE")]
    rows_b = [(chrom, int(pos), *(a.lower() for a in alleles[disputed]), "rsTWO")]
    o_chrom, o_pos = other.split(":")
    rows_a.append((o_chrom, int(o_pos), *alleles[other], "rsAGREED"))
    sources = [_source("a", "hg38", rows_a), _source("b", "hg38", rows_b)]

    routing = _route(
        sources, FromReference(_named_reference()), on_rsid_conflict=RsidConflictPolicy.DROP
    )
    names = routing.names.finish()

    assert names.rsid_by_alid == expected
    assert (names.conflicts.n_keys, names.conflicts.n_variants) == (1, n_variants)


def test_finish_gives_a_variant_the_globally_first_name(tmp_path):
    """A name the fold routes, earlier in ``(rank, site)`` order, beats a
    reference-routed one that comes later (issue #255)."""
    first = _source("a", "hg38", [("1", 100, "A", "G", "rsFOLDED")])
    second = _source("b", "hg38", [("1", 100, "G", "A", "rsREFERENCED")])
    reference = _reference({("1", 100, "G", "A"): "1:100:A:G"})

    routing = _route([first, second], FromReference(reference))

    # Before the fold only the reference-routed name is known.
    assert routing.names.rsid_by_alid == {"1:100:A:G": "rsREFERENCED"}
    with pytest.raises(ValueError, match="pending"):
        routing.names.require_written(tmp_path, ["1:100:A:G"])
    folded = routing.names.finish(lambda key: "1:100:A:G" if key == "1:100:A:G" else None)
    assert folded.rsid_by_alid == {"1:100:A:G": "rsFOLDED"}
    with pytest.raises(ValueError, match="already final"):
        folded.finish()


COLLIDED = "1:5501:A:G"


def test_a_folds_collisions_are_named_as_the_harvest_named_them():
    """A Hybrid fold's spill keeps a site upper-cased (#360), so its drops take the
    harvest's spelling and hg19 rsid for the same Routing Key at the same ALID: a named
    spelling first, else the one there is. A site the harvest's lift never met there is
    refused, not recorded under the fold's spelling."""
    harvest = LiftDrops(
        (
            DroppedSource(COLLIDED, "1:501:a:g", ""),
            DroppedSource(COLLIDED, "1:501:A:G", "rs_first"),
            DroppedSource(COLLIDED, "1:1001:a:g", ""),
        )
    )
    found = harvest.found_by({COLLIDED: (("1", 501, "A", "G"), ("1", 1_001, "A", "G"))})
    assert found.sources == (
        DroppedSource(COLLIDED, "1:501:A:G", "rs_first"),
        DroppedSource(COLLIDED, "1:1001:a:g", ""),
    )
    assert found.spelled == ("1:501:A:G", "1:1001:A:G"), "rows are found by the fold's keys"
    with pytest.raises(ValueError, match="1:2001:A:G .* harvest's own lift did not"):
        harvest.found_by({COLLIDED: (("1", 2_001, "A", "G"),)})
    with pytest.raises(ValueError, match="1:501:A:G as a lift collision at 1:9:A:G"):
        harvest.found_by({"1:9:A:G": (("1", 501, "A", "G"),)})


def test_place_sites_refuses_a_lifted_group_that_still_collides(tmp_path, monkeypatch):
    """`place_sites` holds its lifted group to the guard (#325): were the drop to miss a
    collision, the placement is refused, never returned with two loci on one ALID."""
    chain = write_collision_chain(tmp_path / "forward.chain")
    sites = [("1", 501, "A", "G"), ("1", 1_001, "A", "G")]
    # Fixture first: the two loci collide, and the real drop removes both.
    assert place_sites({"hg19": sites}, chain_file=chain, failure_threshold=1.0).alid == {}
    monkeypatch.setattr(lift_module, "drop_lift_collisions", lambda lookup, reoriented: {})

    with pytest.raises(ValueError, match=r"place_sites: 1 ALID\(s\) .*1:5501:A:G"):
        place_sites({"hg19": sites}, chain_file=chain, failure_threshold=1.0)


def _identity_reference(alids: list[str], rsid_by_alid: dict[str, str]) -> VariantReference:
    """A reference with no source keys, as a Store Variant Table reads (#260)."""
    lookup = {(c, int(p), a, b): alid for alid in alids for c, p, a, b in [alid.split(":")]}
    lookup |= {(c, int(p), b, a): alid for alid in alids for c, p, a, b in [alid.split(":")]}
    return VariantReference(alids, lookup, rsid_by_alid, False, frozenset())


def test_a_reference_with_no_source_keys_routes_grch38_sources_by_identity():
    """With no hg19 source nothing is lifted: the reference routes by identity, and its
    sources are read only to say which of its ALIDs one observed, the only ones that
    carry a source_alid (#261), and for the names the harvest fills (#258)."""
    reference = _identity_reference(["1:100:A:G", "1:200:C:T"], {})
    # The source spells 1:100 the other way round and in lower case: its Routing Key
    # still reaches the ALID, as Pass 2 matches it.
    source = _source("a", "hg38", [("1", 100, "g", "a", "rsSOURCE")])
    routing = _route([source], FromReference(reference))

    assert not routing.placed_every_site
    assert routing.names.rsid_by_alid == {"1:100:A:G": "rsSOURCE"}
    assert routing.source_alids() == {"1:100:A:G": "1:100:A:G"}, "1:200 was observed by none"
    assert routing.reached_alids == {"1:100:A:G", "1:200:C:T"}, "both are on the axis"
    assert routing.observed_alids == {"1:100:A:G"}


def test_a_reference_with_no_source_keys_refuses_a_source_of_another_assembly():
    """Neither identity nor the hg19 lift places a source declared hg18 (#260)."""
    reference = _identity_reference(["1:100:A:G"], {})
    source = _source("a", "hg18", [("1", 100, "A", "G", "")])
    with pytest.raises(ValueError, match="'hg18'"):
        _route([source], FromReference(reference))


def test_an_artifact_key_at_its_own_locus_is_lifted_where_the_chain_keeps_it(tmp_path):
    """A mixed manifest's artifact routes hg19 501 (lifted to 5501) and 1:5501:A:G to
    1:5501:A:G. The artifact cannot say which assembly spelled the second key. Where the
    chain leaves hg19 5501 at 5501, it is a second lifted locus and both are dropped;
    where the chain places hg19 5501 elsewhere, it is a GRCh38 key and both route. This
    is the first case."""
    write_chain, dropped = write_identity_collision_chain, ["1:501:A:G", "1:5501:A:G"]
    lookup = {
        ("1", 501, "A", "G"): "1:5501:A:G",
        ("1", 5_501, "A", "G"): "1:5501:A:G",
        ("1", 9_001, "A", "C"): "1:9001:A:C",
    }
    reference = replace(_reference(lookup), rsid_by_alid={"1:9001:A:C": "rs9001"})
    hg19 = _source("b", "hg19", [("1", 501, "A", "G", ""), ("1", 5_501, "A", "G", "")])
    hg38 = _source("a", "hg38", [("1", 9_001, "A", "C", "")])

    # The harvest's lift may fail hg19 5501, which only the reference routes.
    authority = FromReference(reference, write_chain(tmp_path / "c"), failure_threshold=1.0)
    routing = _route([hg38, hg19], authority)

    assert sorted(routing.lift_drops.keys) == dropped
    routed = {"1:9001:A:C"} | (set() if dropped else {"1:5501:A:G"})
    assert set(routing.source_alids()) == routed


# ── RouteTable ───────────────────────────────────────────────────────────────


def _hg38_routing(sites: list[Site]):
    return _route(
        [_source("a", "hg38", [(*site, "") for site in sites])],
        LiftedUnion(),
    )


def _indel_association(site: Site, z: float) -> ReaderAssociation:
    chrom, pos, ref, alt = site
    return ReaderAssociation(
        chrom, pos, ref, alt, z, 0.1, StoredEffectScale.SD
    )


#: BMI_IRN (FinnGen r13) at 1:827587: an insertion and a deletion of one repeat.
#: A sorted ALID spelt both `1:827587:G:GGGGCC`; written reference first they
#: are two variants (ADR 0079).
INSERTION: Site = ("1", 827587, "G", "GGGGCC")
DELETION: Site = ("1", 827587, "GGGGCC", "G")


def test_an_insertion_and_a_deletion_at_one_position_reach_two_places():
    """Each keeps its own row: neither is a duplicate of the other, so no row is
    dropped, and the deletion's statistics never land under the insertion's ALID
    (#382: a build that kept the later row stored BMI_IRN's deletions so)."""
    routing = _hg38_routing([INSERTION, DELETION])
    assert routing.alids == ["1:827587:G:GGGGCC", "1:827587:GGGGCC:G"]
    stream = [_indel_association(INSERTION, 1.5), _indel_association(DELETION, -0.5)]

    placed = routing.table([routing.alids]).route_column(stream).placed[0]

    z_by_alid = dict(
        zip([routing.alids[i] for i in placed.index.tolist()], placed.z.tolist(), strict=True)
    )
    assert z_by_alid == {"1:827587:G:GGGGCC": 1.5, "1:827587:GGGGCC:G": -0.5}
    assert placed.conflicting.tolist() == []
    assert (placed.dropped.tolist(), placed.collapsed) == ([], 0)


def test_unmatched_duplicates_that_disagree_are_named_and_all_rows_kept():
    """Two off-reference associations for one key with different statistics
    are a conflict, reported by key as a placed index's would be; rows that
    agree are not. Every row still comes back, in stream order, for the
    caller's own last-wins (the reviewer's probe)."""
    table = RouteTable.build({}, (), [[]], keep_unmatched=True)
    stream = [
        _association(("1", 200, "A", "G"), 1.0),
        _association(("1", 300, "C", "T"), 4.0),
        _association(("1", 200, "A", "G"), 2.0),
        _association(("1", 300, "C", "T"), 4.0),
    ]

    column = table.route_column(stream)

    assert column.unmatched.conflicting == ["1:200:A:G"]
    assert column.unmatched.keys == ["1:200:A:G", "1:300:C:T", "1:200:A:G", "1:300:C:T"]
    assert column.unmatched.z.tolist() == [1.0, 4.0, 2.0, 4.0]
    assert column.n_unmatched == 4


def test_long_alleles_are_routed_by_their_whole_key():
    """A 300-byte allele is matched by its whole key, beside short ones, and a
    key the table does not hold is never snapped to a neighbour."""
    long_alt = "A" * 300
    sites = [("1", 10, "A", "G"), ("1", 10, "A", long_alt), ("2", 5, "C", "T")]
    routing = _hg38_routing(sites)
    table = routing.table([routing.alids])
    stream = [_association(site, float(i)) for i, site in enumerate(sites)]
    stream.append(_association(("1", 10, "A", "A" * 299), 9.0))

    column = table.route_column(stream)

    placed = column.placed[0]
    routed = dict(zip([routing.alids[i] for i in placed.index], placed.z.tolist(), strict=True))
    assert routed == {"1:10:A:G": 0.0, f"1:10:A:{long_alt}": 1.0, "2:5:C:T": 2.0}
    assert column.n_unmatched == 1
    with pytest.raises(ValueError, match="consumed"):
        routing.table([routing.alids])


def test_an_admit_decision_that_is_not_a_boolean_array_is_refused():
    """A decision is kept only when it says so: a NaN, a number or a list is
    not a boolean mask, and coercing it would keep a row nobody admitted."""
    mask = np.ones(1)
    routing = _hg38_routing([("1", 100, "A", "G")])
    table = routing.table([routing.alids])
    with pytest.raises(TypeError, match="boolean array"):
        table.route_column([_association(("1", 100, "A", "G"), 1.0)], admit=lambda batch: mask)


def test_an_admit_mask_of_the_wrong_length_is_refused():
    routing = _hg38_routing([("1", 100, "A", "G")])
    table = routing.table([routing.alids])
    with pytest.raises(ValueError, match="mask of shape"):
        table.route_column(
            [_association(("1", 100, "A", "G"), 1.0)], admit=lambda batch: np.ones(2, bool)
        )


# ── place_sites ──────────────────────────────────────────────────────────────


def test_place_sites_judges_the_lift_on_the_hg19_group_alone(tmp_path):
    """Two hg19 sites, one failing, are 50% failed however many hg38 sites
    ride along; an assembly the lift does not know is refused."""
    from opengwasdb.build.liftover import LiftoverFailureError

    chain = write_two_strand_chain(tmp_path / "strands.chain")
    hg38 = [("5", position, "G", "A") for position in range(1, 101)]
    with pytest.raises(LiftoverFailureError):
        place_sites(
            {"hg38": hg38, "hg19": [("3", 1_000, "G", "A"), ("9", 5, "A", "G")]},
            chain_file=chain,
            failure_threshold=0.1,
        )
    with pytest.raises(ValueError, match="unhandled source_assembly"):
        place_sites({"hg18": [("3", 1_000, "G", "A")]})


def test_place_sites_refuses_a_tuple_given_under_both_assemblies(tmp_path):
    """One string under hg19 and hg38 is two loci with two places; keeping
    either would lose the other in silence, so it is refused, named."""
    chain = write_two_strand_chain(tmp_path / "strands.chain")
    shared = ("3", 1_000, "G", "A")
    with pytest.raises(ValueError, match=r"both hg38 and hg19.*'3', 1000, 'G', 'A'"):
        place_sites({"hg38": [shared], "hg19": [shared, ("3", 2_000, "C", "T")]}, chain_file=chain)


# ── extract_variant_reference ────────────────────────────────────────────────


