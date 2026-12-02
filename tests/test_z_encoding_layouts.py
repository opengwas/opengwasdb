"""Fixed-point `z` end to end, on the Dense and Hybrid layouts (#114).

The acceptance criteria of ADR 0037 §1 are about stores, not arithmetic: a
z-score put in by a builder has to come back out of a query to within 0.001,
including the ones too large for the plane to hold, and the store has to say so
in its manifest and validate against it.

`ukb-b`'s largest association is |z| = 137.5 (HERC2/OCA2), so it is the value
used throughout: under `float16` its p-value was wrong by a factor of 5,400 in
the worst case, and an earlier draft of this issue would have failed the build
outright.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import zarr
from dense_sources import build_dense_fixture
from store_assertions import replace_exception_table

from opengwasdb.layouts.hybrid.build import build_hybrid_from_vcf_manifest
from opengwasdb.query import query_store
from opengwasdb.store.open import open_store
from opengwasdb.store_reader.encoding.codec import Z_OVERFLOW_INDEX, Z_OVERFLOW_VALUE
from opengwasdb.store_reader.encoding.plan import (
    UnsupportedEncoding,
)
from opengwasdb.validation import validate_store

# The FADS1/FADS2 pilot hit, the largest |z| in `ukb-b`, one just inside the
# representable range, and one ordinary value.
BIG_Z = 137.5
FADS_Z = 47.8
NEAR_EDGE_Z = 31.5
ORDINARY_Z = 2.0

ROUND_TRIP_TOL = 0.001


# ── Dense ───────────────────────────────────────────────────────────────────

_SOURCE_HEADER = "\t".join([
    "analysis_id", "phenotype_id", "phenotype_label", "analysis_label",
    "chromosome", "position", "effect_allele", "other_allele",
    "z", "se", "rsid", "stored_effect_scale",
])


@pytest.fixture(scope="module")
def dense_built(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The Dense fixture, built once. Never written to: tests take `dense_store`."""
    tmp_path = tmp_path_factory.mktemp("z_dense")
    rows = [
        f"a1\tp1\tHeight\tHeight primary\t1\t100\tA\tG\t{ORDINARY_Z}\t0.1\trs1\tsd",
        f"a1\tp1\tHeight\tHeight primary\t1\t200\tA\tG\t{BIG_Z}\t0.0015\trs2\tsd",
        f"a1\tp1\tHeight\tHeight primary\t1\t300\tA\tG\t{-FADS_Z}\t0.01\trs3\tsd",
        f"a1\tp1\tHeight\tHeight primary\t1\t400\tA\tG\t{NEAR_EDGE_Z}\t0.02\trs4\tsd",
        # a2 leaves 1:200 and 1:300 empty, so the grid carries missing cells.
        f"a2\tp2\tDisease\tDisease primary\t1\t100\tA\tG\t{-ORDINARY_Z}\t0.2\trs1\tlog_or",
        f"a2\tp2\tDisease\tDisease primary\t1\t400\tA\tG\t{-BIG_Z}\t0.003\trs4\tlog_or",
    ]
    source = tmp_path / "associations.tsv"
    source.write_text(_SOURCE_HEADER + "\n" + "\n".join(rows) + "\n", encoding="utf-8")
    out = tmp_path / "dense.opengwasdb"
    build_dense_fixture(
        [source], out, store_id="enc", release_id="v1", reference_assembly="GRCh38"
    )
    return out


@pytest.fixture
def dense_store(dense_built: Path, tmp_path: Path) -> Path:
    """A private copy of the Dense fixture, for a test to damage."""
    return Path(shutil.copytree(dense_built, tmp_path / "dense.opengwasdb"))


def _dense_by_position(store: Path) -> dict[tuple[int, str], float]:
    query = query_store(store)
    try:
        variants = query.variants_table()
        analyses = query.analyses_table()
        result = query.analysis("a1")
        other = query.analysis("a2")
    finally:
        query.close()
    out: dict[tuple[int, str], float] = {}
    for res in (result, other):
        for vi, ai, z in zip(res["variant_index"], res["analysis_index"], res["z"], strict=True):
            key = (variants[int(vi)]["position"], analyses[int(ai)]["analysis_id"])
            out[key] = float(z)
    return out


def test_dense_z_round_trips_including_out_of_range_values(dense_store):
    z_by_cell = _dense_by_position(dense_store)
    assert z_by_cell[(100, "a1")] == pytest.approx(ORDINARY_Z, abs=ROUND_TRIP_TOL)
    assert z_by_cell[(200, "a1")] == pytest.approx(BIG_Z, abs=ROUND_TRIP_TOL)
    assert z_by_cell[(300, "a1")] == pytest.approx(-FADS_Z, abs=ROUND_TRIP_TOL)
    assert z_by_cell[(400, "a1")] == pytest.approx(NEAR_EDGE_Z, abs=ROUND_TRIP_TOL)
    assert z_by_cell[(400, "a2")] == pytest.approx(-BIG_Z, abs=ROUND_TRIP_TOL)


def test_a_z_plane_that_contradicts_the_manifest_is_rejected(dense_store):
    manifest_path = dense_store / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["encoding"]["z"] = {"kind": "float16"}
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    result = validate_store(dense_store)
    assert result.failed() == {"encoding.dtypes", "encoding.z"}, result.errors
    assert any("dtype int16" in error for error in result.errors), result.errors


def test_an_overflow_table_that_lost_a_cell_is_rejected(dense_store):
    """The lost value would be the *largest* |z| in the store -- the one thing
    that must never read as something plausible instead."""
    root = zarr.open_group(str(dense_store / "data.zarr"), mode="a", zarr_format=3)
    replace_exception_table(root, Z_OVERFLOW_INDEX, Z_OVERFLOW_VALUE)

    result = validate_store(dense_store)
    assert not result.ok
    assert any("no entry in the overflow table" in error for error in result.errors), result.errors


def test_a_1_0_release_with_no_encoding_block_is_refused(dense_store):
    """The dangerous direction: falling back to the legacy plan here would
    decode the `int16` plane as `float16` and return z-scores a thousand times
    too large, which is a plausible number and therefore the worst outcome."""
    manifest_path = dense_store / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    del manifest["encoding"]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(UnsupportedEncoding, match="no `encoding` block"):
        open_store(dense_store)
    result = validate_store(dense_store)
    assert not result.ok


# ── Hybrid ──────────────────────────────────────────────────────────────────
#
# Both of a Hybrid release's components are written under one plan, so the
# test that matters is that an off-panel (Ragged Overflow) association and an
# on-panel (Dense Component) one come back equally accurate.

_HG38_ON_PANEL = "1:100000:A:G"


@pytest.fixture
def hybrid_store(tmp_path: Path) -> Path:
    vcf = tmp_path / "trait_a.vcf"
    vcf.write_text(
        "##fileformat=VCFv4.2\n"
        '##FORMAT=<ID=ES,Number=A,Type=Float,Description="Effect size">\n'
        '##FORMAT=<ID=SE,Number=A,Type=Float,Description="Standard error">\n'
        '##FORMAT=<ID=EZ,Number=A,Type=Float,Description="Z-score">\n'
        "##SAMPLE=<ID=STUDY1,StudyType=Continuous>\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tSTUDY1\n"
        # Both rows report against ALT, which is not the canonical A1 (the
        # lexicographically smaller allele, ADR 0004), so both are stored with
        # the sign flipped -- hence the negated expectations below.
        # on-panel (Dense Component), out of range: ES/SE = 137.5
        f"1\t100000\t.\tA\tG\t.\tPASS\t.\tES:SE\t{BIG_Z * 0.002}:0.002\n"
        # off-panel (Ragged Overflow), out of range: ES/SE = -47.8
        f"1\t1000000\t.\tC\tT\t.\tPASS\t.\tES:SE\t{-FADS_Z * 0.01}:0.01\n",
        encoding="utf-8",
    )
    manifest = tmp_path / "manifest.tsv"
    manifest.write_text(
        "trait_id\tfile_path\ttrait_name\tn\tstored_effect_scale"
        "\toriginal_sd_method\toriginal_sd\n"
        f"trait_a\t{vcf}\tTrait A\t1000\tsd\tdeclared_standardised\t\n",
        encoding="utf-8",
    )
    panel = tmp_path / "panel.txt"
    panel.write_text(f"{_HG38_ON_PANEL}\n", encoding="utf-8")

    out = tmp_path / "hybrid.opengwasdb"
    build_hybrid_from_vcf_manifest(
        manifest, out, reference_panel=panel, store_id="enc-hybrid", release_id="v1",
        allow_unverified_eaf=True,
    )
    return out


def test_hybrid_components_declaring_different_plans_are_rejected(hybrid_store):
    """The two components partition one Analysis's associations, so a result
    assembled from both is only coherent if they were encoded the same way --
    and each carries its own manifest, so nothing else couples them.

    The fixture is first asserted meaningful: each component round-trips a z the
    int16 plane cannot hold, under the one plan both declare."""
    with query_store(hybrid_store) as query:
        result = query.analysis("trait_a")
        variants = query.variants_table()
    z_by_alid = {
        variants[int(vi)]["alid"]: float(z)
        for vi, z in zip(result["variant_index"], result["z"], strict=True)
    }
    assert z_by_alid[_HG38_ON_PANEL] == pytest.approx(-BIG_Z, abs=ROUND_TRIP_TOL)
    assert z_by_alid["1:1064620:C:T"] == pytest.approx(FADS_Z, abs=ROUND_TRIP_TOL)
    assert validate_store(hybrid_store).ok

    component_manifest = hybrid_store / "dense" / "manifest.json"
    manifest = json.loads(component_manifest.read_text())
    manifest["encoding"]["z"]["scale"] = 512
    component_manifest.write_text(json.dumps(manifest), encoding="utf-8")

    result = validate_store(hybrid_store)
    assert not result.ok
    assert any("different statistic encodings" in error for error in result.errors), result.errors
