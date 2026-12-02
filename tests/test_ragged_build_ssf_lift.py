"""`build-ragged-ssf` lifts a source that declares a build other than GRCh38 (#386).

A Ragged SSF Store is one build, GRCh38. A GRCh37 source is oriented in its own
build and lifted through the routing's `place_sites`, whose reverse-strand
blocks re-orient its statistics; the fixtures' chains are `liftover_fixtures`',
so the strand of every block is known by construction.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

import pytest
from liftover_fixtures import (
    STRAND_CHAIN_SIZE,
    STRAND_ROWS,
    write_two_strand_chain,
)
from stored_rows import stored_rows

from opengwasdb.admission import admission_record_for
from opengwasdb.variants.axis import VariantAxis
from tests.ssf_builds import build_ragged_from_ssf

_HEADER = [
    "chromosome", "base_pair_location", "effect_allele", "other_allele", "beta",
    "standard_error", "effect_allele_frequency", "rsid",
]

#: `STRAND_ROWS` as GWAS-SSF rows on hg19: the VCF's ALT is the effect allele,
#: with beta 0.2, SE 0.1 and frequency 0.2, so each is z = 2 on its own allele.
_GRCH37_ROWS = [
    {
        "chromosome": chrom, "base_pair_location": pos, "effect_allele": alt,
        "other_allele": ref, "beta": 0.2, "standard_error": 0.1,
        "effect_allele_frequency": 0.2, "rsid": f"rs{i}",
    }
    for i, (_name, chrom, pos, ref, alt, _alid, _z, _eaf) in enumerate(STRAND_ROWS, start=1)
]

#: The same three studies as a GRCh38 source reports them, derived by hand from
#: the two-strand chain: chr2 mirrors a position `p` to `size - p + 1` and
#: complements both alleles (the effect allele stays the same study's, now
#: spelled on the other strand), chr3 is the identity.
_GRCH38_ROWS = [
    {**row, **moved}
    for row, moved in zip(
        _GRCH37_ROWS,
        [
            {"base_pair_location": STRAND_CHAIN_SIZE - 1_000 + 1,
             "effect_allele": "T", "other_allele": "C"},
            {"base_pair_location": STRAND_CHAIN_SIZE - 2_000 + 1,
             "effect_allele": "T", "other_allele": "A"},
            {},
        ],
        strict=True,
    )
]


def _write_source(path: Path, rows: list[dict]) -> None:
    """`_HEADER`, then any further column a row names (a harmoniser's `hm_code`)."""
    header = _HEADER + sorted({column for row in rows for column in row} - set(_HEADER))
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        fh.write("\t".join(header) + "\n")
        for row in rows:
            fh.write("\t".join(str(row.get(col, "")) for col in header) + "\n")


def _inputs(
    tmp_path: Path, analyses: list[tuple[str, str, list[dict]]]
) -> tuple[Path, Path]:
    """A manifest and source directory for ``(analysis_id, build, rows)`` analyses."""
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    lines = ["analysis_index\tanalysis_id\tfiltered_file\tsource_genome_build"]
    for index, (analysis_id, build, rows) in enumerate(analyses):
        _write_source(source_dir / f"{analysis_id}.tsv.gz", rows)
        lines.append(f"{index}\t{analysis_id}\t{analysis_id}.tsv.gz\t{build}")
    manifest = tmp_path / "manifest.tsv"
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return manifest, source_dir


def _build(tmp_path: Path, analyses, name: str = "out", **options) -> Path:
    manifest, source_dir = _stage(tmp_path, name, analyses)
    out = tmp_path / f"{name}.opengwasdb"
    build_ragged_from_ssf(
        manifest, source_dir, out, store_id="t", release_id="v1",
        association_coverage="cis_and_signals", allow_unverified_eaf=True, **options,
    )
    return out


def _stage(tmp_path: Path, name: str, analyses) -> tuple[Path, Path]:
    directory = tmp_path / name
    directory.mkdir()
    return _inputs(directory, analyses)


def _cells(store: Path, analysis: int) -> dict[str, tuple[float, float, float, str]]:
    """Each stored ALID's ``(z, se, eaf, rsid)`` for one Analysis."""
    rsid = {v.variant_index: (v.alid, v.rsid) for v in VariantAxis(store).all()}
    rows = stored_rows(store, analysis)
    return {
        rsid[int(i)][0]: (float(z), float(se), float(eaf), rsid[int(i)][1])
        for i, z, se, eaf in zip(rows.variant_index, rows.z, rows.se, rows.eaf, strict=True)
    }


@pytest.fixture()
def chain(tmp_path: Path) -> Path:
    return write_two_strand_chain(tmp_path / "two-strand.chain")


def _admission(store: Path) -> list[dict[str, Any]]:
    record = admission_record_for(store)
    return json.loads((record / "admission.json").read_text(encoding="utf-8"))["analyses"]


def test_a_grch37_source_stores_the_cells_of_its_grch38_equivalent(tmp_path, chain):
    lifted = _build(tmp_path, [("a", "GRCh37", _GRCH37_ROWS)], "lifted", chain_file=chain)
    direct = _build(tmp_path, [("a", "GRCh38", _GRCH38_ROWS)], "direct")
    assert _cells(lifted, 0) == _cells(direct, 0)
    assert len(_cells(lifted, 0)) == 3


def test_a_chain_file_that_does_not_exist_is_refused(tmp_path):
    manifest, source_dir = _stage(tmp_path, "in", [("old", "GRCh37", _GRCH37_ROWS)])
    with pytest.raises(FileNotFoundError, match="analysis 'old'.*not-there.chain"):
        build_ragged_from_ssf(
            manifest, source_dir, tmp_path / "out.opengwasdb", store_id="t", release_id="v1",
            association_coverage="cis_and_signals", chain_file=tmp_path / "not-there.chain",
        )


def test_a_build_the_lift_cannot_read_is_refused_naming_its_analysis(tmp_path, chain):
    manifest, source_dir = _stage(tmp_path, "in", [("old", "hg18", _GRCH37_ROWS)])
    with pytest.raises(ValueError, match="Unknown genome build 'hg18'"):
        build_ragged_from_ssf(
            manifest, source_dir, tmp_path / "out.opengwasdb", store_id="t", release_id="v1",
            association_coverage="cis_and_signals", chain_file=chain,
        )


def test_a_wholly_unmapped_lift_is_refused_naming_each_analysis(tmp_path, chain):
    rows = [{**_GRCH37_ROWS[2], "chromosome": "4"}, {**_GRCH37_ROWS[0], "chromosome": "5"}]
    manifest, source_dir = _stage(tmp_path, "in", [("a", "GRCh37", rows)])
    with pytest.raises(
        ValueError, match=r"placed no variant.*analysis 'a': 2 lift_unmapped, 0 lift_ambiguous"
    ):
        build_ragged_from_ssf(
            manifest, source_dir, tmp_path / "out.opengwasdb", store_id="t", release_id="v1",
            association_coverage="cis_and_signals", chain_file=chain,
            liftover_failure_threshold=1.0,
        )
    assert _admission(tmp_path / "out.opengwasdb")[0]["dropped"] == {"lift_unmapped": 2}


# ── Trait positions are lifted with the variants (issue #433) ─────────────────


def _with_trait_positions(manifest: Path, positions: dict[str, tuple[str, int]]) -> None:
    """Append `trait_chr`/`trait_bp` columns to a manifest `_inputs` wrote."""
    lines = manifest.read_text(encoding="utf-8").splitlines()
    out = [f"{lines[0]}\ttrait_chr\ttrait_bp"]
    for line in lines[1:]:
        chrom, bp = positions[line.split("\t")[1]]
        out.append(f"{line}\t{chrom}\t{bp}")
    manifest.write_text("\n".join(out) + "\n", encoding="utf-8")


def _trait_build(tmp_path, analyses, positions, **options) -> Path:
    manifest, source_dir = _stage(tmp_path, "in", analyses)
    _with_trait_positions(manifest, positions)
    out = tmp_path / "out.opengwasdb"
    build_ragged_from_ssf(
        manifest, source_dir, out, store_id="t", release_id="v1",
        association_coverage="cis_and_signals", allow_unverified_eaf=True, **options,
    )
    return out


def _stored_trait_positions(store: Path) -> dict[str, tuple[str, str]]:
    from opengwasdb.model.analyses import read_analysis_records

    return {
        a.analysis_id: (a.trait_chr, a.trait_bp)
        for a in read_analysis_records(store / "analyses.tsv")
    }


def test_a_grch37_trait_position_is_lifted_and_a_grch38_one_is_kept(tmp_path, chain):
    """The chain mirrors chr2, so a GRCh37 Trait at 2:1000 is recorded at
    2:SIZE-1000+1; a GRCh38 analysis's declared position is the Store's already."""
    store = _trait_build(
        tmp_path,
        [("old", "GRCh37", _GRCH37_ROWS), ("new", "GRCh38", _GRCH38_ROWS)],
        {"old": ("2", 1_000), "new": ("2", 1_000)},
        chain_file=chain,
    )
    assert _stored_trait_positions(store) == {
        "old": ("2", str(STRAND_CHAIN_SIZE - 1_000 + 1)),
        "new": ("2", "1000"),
    }
    lift = json.loads((store / "manifest.json").read_text(encoding="utf-8"))["provenance"]["lift"]
    assert "trait_positions" not in lift


def test_an_unliftable_trait_position_is_blank_counted_and_named(tmp_path, chain):
    """chr4 has no chain: that Analysis keeps its rows but gets no Trait position."""
    store = _trait_build(
        tmp_path,
        [("ok", "GRCh37", _GRCH37_ROWS), ("lost", "GRCh37", _GRCH37_ROWS)],
        {"ok": ("3", 1_000), "lost": ("4", 1_000)},
        chain_file=chain, liftover_failure_threshold=0.5,
    )
    assert _stored_trait_positions(store) == {"ok": ("3", "1000"), "lost": ("", "")}
    named = admission_record_for(store) / "trait_positions_unlifted.tsv"
    assert named.read_text(encoding="utf-8") == "analysis_id\nlost\n"


