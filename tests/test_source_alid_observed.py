"""A row no source observed records no source coordinate: its `source_alid` is `.` (#261).

A plain reference (an ALID list, a Store Variant Table) names hg38 ALIDs and no source
keys, so a single-pass build routes a GRCh38 row by identity. It used to take the
reference itself as the source of every ALID it listed, observed or not, and wrote each
unobserved row's own ALID as its `source_alid`, as if a source had supplied it. A build
now checks every `source_alid` against the coordinates its sources supplied
(`require_observed_provenance`) and refuses one no source supplied.

The sources observe 1:1000:A:G (spelt `g`/`a`, the other way round and in lower case:
its Routing Key reaches the ALID all the same) and 1:3000:C:T. The list also holds
1:2000:A:C and 1:4000:G:T, which no source observes.
"""

from __future__ import annotations

import gzip
from pathlib import Path

import pytest
from liftover_fixtures import vcf_manifest, vcf_row
from residual_fixtures import write_gwas_vcf_with_eaf

from opengwasdb.layouts.dense.build_vcf import build_dense_from_vcf_manifest
from opengwasdb.layouts.hybrid.build import build_hybrid_from_vcf_manifest
from opengwasdb.variants.routing import (
    VariantRouting,
    route,
)
from opengwasdb.variants.routing.keys import note_origin, source_alid

OBSERVED = ("1:1000:A:G", "1:3000:C:T")
UNOBSERVED = ("1:2000:A:C", "1:4000:G:T")
PANEL = tuple(sorted(OBSERVED + UNOBSERVED, key=lambda alid: int(alid.split(":")[1])))


def _vcfs(tmp_path: Path) -> dict[str, Path]:
    return {
        "a": write_gwas_vcf_with_eaf(
            tmp_path / "a.vcf", [vcf_row("1", 1_000, "g", "a"), vcf_row("1", 3_000, "C", "T")]
        ),
        "b": write_gwas_vcf_with_eaf(tmp_path / "b.vcf", [vcf_row("1", 3_000, "T", "C", 0.3)]),
    }


def _plain_list(tmp_path: Path) -> Path:
    path = tmp_path / "panel_alids.txt"
    path.write_text("".join(f"{alid}\n" for alid in PANEL), encoding="utf-8")
    return path


def _variant_table(tmp_path: Path) -> Path:
    """A Store Variant Table naming an rsid for every ALID, observed or not."""
    path = tmp_path / "variants.tsv.gz"
    header = (
        "#chromosome\tposition\tvariant_index\teffect_allele\tother_allele\talid\trsid"
        "\tsource_alid\n"
    )
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        fh.write(header)
        for i, alid in enumerate(PANEL):
            chrom, pos, a1, a2 = alid.split(":")
            fh.write(f"{chrom}\t{pos}\t{i}\t{a1}\t{a2}\t{alid}\trs{pos}\t.\n")
    return path


_BUILDERS = {"dense": build_dense_from_vcf_manifest, "hybrid": build_hybrid_from_vcf_manifest}


def _plain_build(tmp_path: Path, builder: str, reference=_plain_list) -> None:
    _BUILDERS[builder](
        vcf_manifest(tmp_path, _vcfs(tmp_path), assembly="hg38"),
        tmp_path / "s.opengwasdb", store_id="s", release_id="r",
        variant_reference=reference(tmp_path),
    )


def _identity_provenance(self: VariantRouting) -> dict[str, str | None]:
    """`source_alids` as it was before #261: every site of the routing's map, so a plain
    reference's identity of every listed ALID."""
    by_alid: dict[str, str | None] = {}
    for site, alid in self._sites().items():
        note_origin(by_alid, alid, source_alid(site))
    return by_alid


#: What the guard says of the first unobserved row, and how many there are.
_FABRICATED = r"2 ALID\(s\) would record a source_alid that no source supplied \(first: 1:2000:A:C"


@pytest.mark.parametrize("builder", ["dense"])
def test_a_build_refuses_provenance_read_from_the_routing_map(tmp_path, monkeypatch, builder):
    """Put the pre-#261 `source_alids` back and the build refuses, naming the first
    fabricated ALID."""
    monkeypatch.setattr(VariantRouting, "source_alids", _identity_provenance)
    with pytest.raises(ValueError, match=_FABRICATED):
        _plain_build(tmp_path, builder)


@pytest.mark.parametrize("reference", [_variant_table], ids=["table"])
@pytest.mark.parametrize("builder", ["dense"])
def test_a_build_refuses_when_the_observation_record_itself_regresses(
    tmp_path, monkeypatch, builder, reference
):
    """The rule is checked against the coordinates the sources supplied, recorded from
    the sites Pass 1 read, never from the routing's record of what was observed: make
    that record the reference's identity, as the bug did, and the build still refuses."""
    monkeypatch.setattr(
        route, "_observed_by", lambda reference, sites: dict(reference.source_lookup)
    )
    with pytest.raises(ValueError, match=_FABRICATED):
        _plain_build(tmp_path, builder, reference)


@pytest.mark.parametrize("builder", ["dense"])
def test_a_plain_reference_with_no_observation_record_is_refused(tmp_path, monkeypatch, builder):
    """A plain reference whose routing records nothing observed would fall back to its
    identity map: refused before anything is routed."""
    monkeypatch.setattr(route, "_observed_by", lambda reference, sites: None)
    with pytest.raises(ValueError, match="must say which ones a source observed"):
        _plain_build(tmp_path, builder)


