from __future__ import annotations

import json
import math
import os
import shutil
from pathlib import Path

import numpy as np
import pytest
from dense_sources import build_dense_from_records
from format_0_2_3 import as_0_2_3
from residual_fixtures import model_se

from opengwasdb.layouts.dense.build import NormalisedAssociation
from opengwasdb.layouts.dense.rho import build_dense_rho
from opengwasdb.model.analyses import write_analyses
from opengwasdb.store.arrays import compressor, create_array
from opengwasdb.store.open import open_store
from opengwasdb.store_reader.analyses import read_analyses
from opengwasdb.store_reader.encoding.codec import SeExceptionTable, se_float16
from opengwasdb.store_reader.layout import ArrayRole
from opengwasdb.validation import Severity, validate_store
from opengwasdb.validation.rules.side_tables import (
    FLOAT16_EXACT_MINIMUM,
    FLOAT16_EXACT_SHARE,
)
from opengwasdb.variants import CanonicalVariant


def test_a_release_stamped_newer_than_this_build_writes_is_told_to_upgrade(
    dense_store_path, caplog
):
    """A 0.2.4 release is a later package's format: its stamp rule is that package's.
    `validate` reads it with the newer-remainder warning, and `manifest.format_stamp`
    warns that the package must be upgraded instead of judging the stamp -- never that
    the stamp is wrong: re-stamped 0.2.3 as such an error would say, it is a release
    this build completes, whatever 0.2.4 changed. A warning, not a skip, because the
    text report prints warnings and not skips."""
    import logging

    from region_tables import edit_manifest

    store = dense_store_path
    assert validate_store(store).ok, "the fixture must validate before it is restamped"
    edit_manifest(store, lambda manifest: {**manifest, "format_version": "0.2.4"})

    with caplog.at_level(logging.WARNING):
        result = validate_store(store)

    assert result.ok, result.errors
    assert "newer compatible version" in caplog.text, caplog.text
    said = result.of("manifest.format_stamp")
    assert said, "the stamp rule recorded nothing, so the release reads as judged"
    for finding in said:
        assert finding.severity is Severity.WARNING, finding
        assert "Upgrade opengwasdb" in finding.message, finding
        assert "do not re-stamp" in finding.message, finding
        assert "but a release carrying" not in finding.message, finding


def test_a_release_without_its_data_directory_reports_it_rather_than_raising(dense_store_path):
    """`top_hits.arrays` asks whether there is an index by opening `data.zarr`; that is
    not asked once the envelope rule has found `data.zarr` missing."""
    shutil.rmtree(dense_store_path / "data.zarr")

    result = validate_store(dense_store_path)

    assert result.failed() == {"envelope.required"}
    assert result.errors == ["missing data.zarr"]


def test_validator_rejects_misshaped_z_plane(dense_store_path):
    # The z/se/eaf planes are parallel (n_variants, n_analyses) matrices; a
    # release whose z plane does not span the variant axis cannot be read
    # against that axis, and the guard must say so before any band is decoded.
    root = open_store(dense_store_path).arrays(mode="a")
    n_variants, n_analyses = root["z"].shape
    root["z"].resize((n_variants - 1, n_analyses))

    result = validate_store(dense_store_path)

    assert not result.ok
    assert any(
        f"z shape ({n_variants - 1}, {n_analyses}) does not match" in e
        for e in result.errors
    ), result.errors


def test_validator_rejects_inconsistent_top_hit_index(dense_store_path):
    root = open_store(dense_store_path).arrays(mode="a")
    root["top_hits"]["p_5e_08"]["z"][0] = 0.0

    result = validate_store(dense_store_path)

    # A tier z of 0 disagrees with the plane, and clears no threshold (#471).
    assert result.failed() == {"top_hits.z", "top_hits.threshold"}
    assert sorted(result.errors) == [
        "top-hit index p_5e_08 contains z value inconsistent with z array",
        "top-hit index p_5e_08 holds 1 row(s) whose z does not clear its threshold",
    ]


def test_a_bad_variant_offset_and_a_bad_top_hit_tier_are_both_reported(dense_store_path):
    # Issue #55's acceptance case: two independent defects in one release. The
    # Top-Hit Index was checked only when nothing else had failed, so the offset
    # error hid the tier's. Offsets are the 0.2 series' (#469).
    as_0_2_3(dense_store_path)
    offsets_path = dense_store_path / "variant_offsets.npy"
    offsets = np.load(offsets_path)
    offsets[1] = offsets[0]
    np.save(offsets_path, offsets)
    root = open_store(dense_store_path).arrays(mode="a")
    root["top_hits"]["p_5e_08"]["z"][0] = 0.0

    result = validate_store(dense_store_path)

    # The 0.2.3 form stores the tier's abs_z and p_value (#471), which no longer match z.
    assert result.failed() == {
        "variant_table.representatives",
        "top_hits.z",
        "top_hits.threshold",
        "top_hits.abs_z",
    }


def test_validator_rejects_invalid_top_hit_offsets(dense_store_path):
    root = open_store(dense_store_path).arrays(mode="r+")
    offsets = root["top_hits/p_5e_08/analysis_offsets"][:]
    offsets[-1] -= 1
    root["top_hits/p_5e_08/analysis_offsets"][:] = offsets

    result = validate_store(dense_store_path)

    assert result.failed() == {"top_hits.structure"}
    assert any("invalid analysis offsets" in error for error in result.errors)


def test_the_zarr_format_rule_reports_nodes_in_name_order(
    dense_store_path, monkeypatch: pytest.MonkeyPatch
):
    """A walk of the array tree is sorted, so the two nodes come out in one order.

    The rule reads the filesystem rather than zarr, and a directory listing's order
    is the filesystem's: a half-converted release used to name its nodes in whichever
    order the walk reached them (#378 review 2).
    """
    for name in ("z", "se"):
        (dense_store_path / "data.zarr" / name / ".zarray").write_text("{}", encoding="utf-8")
    walked = os.walk
    monkeypatch.setattr(
        os,
        "walk",
        lambda top, *a, **k: reversed(sorted(walked(top, *a, **k), key=lambda node: node[0])),
    )

    result = validate_store(dense_store_path)

    assert result.failed() == {"zarr.format"}
    assert result.errors == [
        f"data.zarr/{node}: Zarr v2 metadata ['.zarray'] under format_version 0.3.0; a "
        "0.3.0 release is Zarr v3, and a half-converted release is invalid (issue #245)"
        for node in ("se", "z")
    ]


def test_validator_rejects_bad_variant_offset(dense_store_path):
    as_0_2_3(dense_store_path)  # a 0.3.0 release has no offsets (#469)
    offsets_path = dense_store_path / "variant_offsets.npy"
    offsets = np.load(offsets_path)
    offsets[1] = offsets[0]
    np.save(offsets_path, offsets)

    result = validate_store(dense_store_path)

    assert result.failed() == {"variant_table.representatives"}
    assert any("variant offset for row 1" in error for error in result.errors)


def test_validator_rejects_leftover_sqlite_analyses_table(dense_store_path):
    # ADR 0030/issue #22: analyses.tsv is the sole source of truth for
    # Analytical Metadata; a store carrying a leftover SQLite `analyses`
    # table (store-format spec §20) is invalid even though nothing else
    # about it is malformed. A 0.2.3 release: an Observed-Only 0.3.0 one has
    # no index.sqlite to carry it (#471).
    as_0_2_3(dense_store_path)
    connection = open_store(dense_store_path).index_connection()
    try:
        connection.execute("CREATE TABLE analyses (analysis_index INTEGER PRIMARY KEY)")
        connection.commit()
    finally:
        connection.close()

    result = validate_store(dense_store_path)

    assert result.failed() == {"sqlite.analyses_table"}


def test_validator_rejects_missing_ragged_csr_array(ragged_store_path):
    # The Ragged validator's CSR-structure seam must not turn a missing
    # parallel array into a decode crash in a later seam.
    result = validate_store(ragged_store_path)
    assert result.ok, result.errors
    ragged = open_store(ragged_store_path).arrays(mode="a")["ragged"]
    assert "se" in ragged and ragged["se"].shape[0] == int(ragged["offsets"][-1])  # fixture sanity
    del ragged["se"]

    result = validate_store(ragged_store_path)

    assert result.failed() == {"csr.arrays"}
    assert "missing data.zarr/ragged/se" in result.errors


def _replace_ragged_z(store_path: object, values: np.ndarray) -> None:
    """Rewrite a Ragged release's `z` sequence through the seam.

    Through the seam, so the replacement is a shard-valid 0.2.0 array and the
    error under test is the structural one rather than the format rule the
    corruption would otherwise trip (#247).
    """
    ragged = open_store(store_path).arrays(mode="a")["ragged"]
    del ragged["z"]
    create_array(
        ragged, "z", ArrayRole.ASSOCIATION_SEQUENCE, data=values, compressor=compressor()
    )


def test_validator_rejects_ragged_csr_array_length_mismatch(ragged_store_path):
    # A parallel array shorter than `offsets` implies is a structural error
    # that must be reported, not read as the store silently losing rows.
    ragged = open_store(ragged_store_path).arrays(mode="r")["ragged"]
    n_assoc = int(ragged["offsets"][-1])
    assert n_assoc > 1  # fixture sanity: the truncation must actually shorten z
    assert ragged["z"].shape[0] == n_assoc
    z = np.asarray(ragged["z"][:])
    _replace_ragged_z(ragged_store_path, z[:-1])

    result = validate_store(ragged_store_path)

    assert not result.ok
    assert any(
        "data.zarr/ragged/z has" in error and "entries but offsets imply" in error
        for error in result.errors
    )


def test_validator_rejects_ragged_csr_array_outside_declared_plan(ragged_store_path):
    # The manifest's encoding is the contract (issue #119): an array whose
    # dtype disagrees with it must be reported as such, and later seams must
    # not try to decode values under a plan the structure already contradicted.
    ragged = open_store(ragged_store_path).arrays(mode="r")["ragged"]
    assert str(ragged["z"].dtype) == "int16"  # fixture sanity
    z = np.asarray(ragged["z"][:]).astype(np.float32)
    _replace_ragged_z(ragged_store_path, z)

    result = validate_store(ragged_store_path)

    assert result.failed() == {"encoding.dtypes"}
    assert any(
        "data.zarr/ragged/z has dtype float32 but the manifest declares int16_fixed"
        in error
        for error in result.errors
    )


def test_validator_rejects_negative_ragged_se(ragged_store_path):
    # Same rule as the Dense band pass: a decoded negative finite se is a
    # wrong answer a query would serve unchanged, so it is a hard error.
    ragged = open_store(ragged_store_path).arrays(mode="r")["ragged"]
    assert np.all(np.asarray(ragged["se"][:]) > 0)  # fixture sanity
    ragged = open_store(ragged_store_path).arrays(mode="a")["ragged"]
    ragged["se"][0] = np.float16(-0.1)

    result = validate_store(ragged_store_path)

    assert not result.ok
    assert "se contains negative finite values" in result.errors


def _infinite_se_warnings(result) -> list[str]:
    return [warning for warning in result.warnings if "infinite se" in warning]


def test_a_0_2_3_release_holding_an_infinite_se_fails(dense_store_path):
    """From format 0.2.3 an association whose SE is above 65,504 is not stored (issue
    #338), so a release holding one is invalid, not merely reported as before.

    Mutation that makes this fail: keep the old warning for a 0.2.3 release.
    """
    assert open_store(dense_store_path).manifest.format_version == "0.3.0"  # fixture sanity
    root = open_store(dense_store_path).arrays(mode="a")
    root["se"][0, 0] = float("inf")

    result = validate_store(dense_store_path)

    assert result.failed() == {"associations.se_out_of_range"}, result.errors
    assert _infinite_se_warnings(result) == []
    (message,) = result.errors
    assert "1 cell(s) of data.zarr/se hold an SE above 65,504" in message and "'a1'" in message


def test_validator_rejects_ragged_analyses_row_count_mismatch(ragged_store_path):
    # analyses.tsv is the sole source of truth for Analytical Metadata, so a
    # row count that disagrees with the CSR offsets is a store whose metadata
    # no longer describes its arrays (ADR 0030, spec §11/§20).
    result = validate_store(ragged_store_path)
    assert result.ok, result.errors
    analyses_path = ragged_store_path / "analyses.tsv"
    table = read_analyses(analyses_path)
    assert len(table.rows) == 1  # fixture sanity: dropping it must change the count
    write_analyses(analyses_path, type(table)(fieldnames=table.fieldnames, rows=()))

    result = validate_store(ragged_store_path)

    assert not result.ok
    assert any(
        "analyses.tsv has 0 rows but" in error and "offsets imply 1" in error
        for error in result.errors
    )


def test_validator_rejects_duplicate_analysis_id(dense_store_path):
    # Issue #72: analysis_id uniqueness within analyses.tsv is enforced for
    # every layout, not just documented (store-format spec §7a).
    analyses_path = dense_store_path / "analyses.tsv"
    table = read_analyses(analyses_path)
    rows = list(table.rows)
    rows[1] = {**rows[1], "analysis_id": rows[0]["analysis_id"]}
    write_analyses(analyses_path, type(table)(fieldnames=table.fieldnames, rows=tuple(rows)))

    result = validate_store(dense_store_path)

    assert result.failed() == {"analyses.analysis_id"}


def test_validator_rejects_stray_file_in_dense_store(dense_store_path):
    # Issue #80: the closed envelope catches a file no build path writes --
    # this is the class of bug that let a stray Ragged traits.tsv.gz side-file
    # go unnoticed until a human spotted it (issues #69-#73 / PR #78).
    (dense_store_path / "traits.tsv.gz").write_bytes(b"stray")

    result = validate_store(dense_store_path)

    assert result.failed() == {"envelope.closed"}
    assert any(
        "unexpected store entry" in error and "traits.tsv.gz" in error
        for error in result.errors
    )


def test_validator_rejects_coverage_the_layout_cannot_carry(
    dense_store_path, hybrid_store_path
):
    # Issue #298: a Dense or Hybrid release has a cell for every (variant,
    # Analysis), so a coverage narrower than `gwas` would leave cells that are
    # indistinguishable from associations the source never reported. No builder
    # may write one, so a release that declares one is invalid rather than a
    # release whose missing cells mean something else.

    for store_path, layout in ((dense_store_path, "dense"), (hybrid_store_path, "hybrid")):
        manifest_path = store_path / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["association_coverage"] = "cis"
        manifest_path.write_text(json.dumps(manifest))

        result = validate_store(store_path)

        assert result.failed() == {"manifest.coverage"}, result.errors
        assert any(
            "cannot carry association_coverage=cis" in error
            and layout in error
            for error in result.errors
        ), result.errors


def test_validator_rejects_retired_gene_id_column(dense_store_path):
    # Issue #81/ADR 0035: a built store's analyses.tsv carrying the retired
    # gene_id/gene_name columns (superseded by analysis_label/
    # trait_ontology_id/trait_ontology_label) is invalid against the current
    # schema, the same way ADR 0034's phenotype_id/phenotype_label/trait_id
    # retirement already is.
    analyses_path = dense_store_path / "analyses.tsv"
    table = read_analyses(analyses_path)
    fieldnames = (*table.fieldnames, "gene_id")
    rows = tuple({**row, "gene_id": "ENSG00000000001"} for row in table.rows)
    write_analyses(analyses_path, type(table)(fieldnames=fieldnames, rows=rows))

    result = validate_store(dense_store_path)

    assert result.failed() == {"analyses.retired_columns"}
    assert any("retired column" in error and "gene_id" in error for error in result.errors)


def _give_every_analysis_an_invalid_effect_scale(store_path: Path) -> None:
    """An `analyses.tsv` defect no plane rule reads: the unrelated error beside another."""
    analyses_path = store_path / "analyses.tsv"
    table = read_analyses(analyses_path)
    for row in table.rows:
        row["stored_effect_scale"] = "kg"
    write_analyses(analyses_path, table)


def test_a_stray_file_no_longer_hides_an_invalid_vocabulary(dense_store_path):
    # Issue #55: a stray entry stopped every Dense check, so a release with two
    # independent defects reported one. Each rule now runs unless a rule it reads
    # after failed, and nothing reads a stray file.
    (dense_store_path / "traits.tsv.gz").write_bytes(b"stray")
    _give_every_analysis_an_invalid_effect_scale(dense_store_path)

    result = validate_store(dense_store_path)

    assert result.failed() == {"envelope.closed", "analyses.vocabularies"}


def test_a_z_overflow_table_defect_is_reported_beside_an_unrelated_error(dense_store_path):
    # Issue #55: the fixed-point z plan was checked only when no error of any kind
    # had been found before it, so an overflow table holding a non-finite exact
    # value hid behind any other defect. It needs only `z` and its plan.
    root = open_store(dense_store_path).arrays(mode="a")
    for name in ("z_overflow_index", "z_overflow_value"):
        if name in root:
            del root[name]
    create_array(
        root, "z_overflow_index", ArrayRole.EXCEPTION_TABLE,
        data=np.array([3, 5], dtype=np.int64), compressor=compressor(),
    )
    create_array(
        root, "z_overflow_value", ArrayRole.EXCEPTION_TABLE,
        data=np.array([np.nan, 41.0], dtype=np.float32), compressor=compressor(),
    )
    _give_every_analysis_an_invalid_effect_scale(dense_store_path)

    result = validate_store(dense_store_path)

    assert result.failed() == {"encoding.z", "analyses.vocabularies"}
    assert "data.zarr z overflow table contains non-finite values" in result.errors


def test_validator_rejects_invalid_original_sd_method(dense_store_path):
    analyses_path = dense_store_path / "analyses.tsv"
    table = read_analyses(analyses_path)
    for row in table.rows:
        if row["analysis_id"] == "a1":
            row["original_sd_method"] = "bogus_method"
    write_analyses(analyses_path, table)

    result = validate_store(dense_store_path)

    assert result.failed() == {"analyses.vocabularies"}
    assert any("invalid original_sd_method" in error for error in result.errors)


def _shaped_like_ogs_00006(store: Path, original_sd: str) -> str:
    """Give the store's first Analysis OGS-00006's published SD columns: a
    rescaling method, with `original_sd` as given (blank there). Returns its id."""
    analyses_path = store / "analyses.tsv"
    table = read_analyses(analyses_path)
    row = table.rows[0]
    row.update(
        original_effect_scale="sd",
        original_sd_method="estimated_from_source_maf",
        original_sd=original_sd,
    )
    write_analyses(analyses_path, table)
    return str(row["analysis_id"])


_ORIGINAL_SD_RECORDED = "analyses.original_sd_recorded"


def _names_it(result, analysis: str, original_sd: str) -> bool:
    return any(
        f"analysis {analysis!r} declares original_sd_method='estimated_from_source_maf'" in e
        and f"original_sd {original_sd!r}" in e
        for e in result.errors
    )


def test_a_release_shaped_like_ogs_00006_fails_only_for_its_blank_original_sd(
    ragged_store_path,
):
    """Issue #366: OGS-00006, -00024, -00025 and -00026 record
    `estimated_from_source_maf` with a blank `original_sd`, and hold their
    sources' SEs undivided. Nothing else in a Store shows it."""
    assert validate_store(ragged_store_path).ok, "the fixture must validate before it is edited"
    analysis = _shaped_like_ogs_00006(ragged_store_path, "")

    result = validate_store(ragged_store_path)

    assert result.failed() == {_ORIGINAL_SD_RECORDED}
    assert _names_it(result, analysis, ""), result.errors


def test_validator_rejects_analyses_tsv_missing_referenced_analysis_index(dense_store_path):
    # store-format spec §20: analyses.tsv must cover every analysis_index
    # referenced by the store's positional indexing -- a gap (here, a2's
    # index jumps from 1 to 2, leaving 1 uncovered) is the one relationship
    # SQLite cannot enforce as a foreign key, since analyses.tsv is a
    # separate file.
    analyses_path = dense_store_path / "analyses.tsv"
    table = read_analyses(analyses_path)
    for row in table.rows:
        if row["analysis_id"] == "a2":
            row["analysis_index"] = "2"
    write_analyses(analyses_path, table)

    result = validate_store(dense_store_path)

    assert "analyses.analysis_index" in result.failed()
    assert any(
        "analysis_index values are not exactly the range" in error for error in result.errors
    )


# ── Rho Matrix (issue 049) ────────────────────────────────────────────────────
# window_bp=1 keeps every variant (100/200/300bp spacing); z_thresh=10.0 makes
# every finite z "null" -- the fixture then has exactly one shared-null variant
# (rs1, the only row both a1 and a2 have data for) for the single a1/a2 pair.


def _build_fixture_rho(dense_store_path, min_nulls: int = 1) -> None:
    build_dense_rho(dense_store_path, window_bp=1, z_thresh=10.0, min_nulls=min_nulls, n_workers=1)


def test_validator_rejects_rho_wrong_packed_length(dense_store_path):
    _build_fixture_rho(dense_store_path)
    root = open_store(dense_store_path).arrays(mode="a")
    del root["rho"]["rho"]
    create_array(
        root["rho"],
        "rho",
        ArrayRole.RHO_ARRAY,
        data=np.array([0.1, 0.2], dtype="float16"),
        compressor=compressor(),
    )

    result = validate_store(dense_store_path)

    assert not result.ok
    assert any("rho array has" in error for error in result.errors)


def test_validator_rejects_rho_finite_with_insufficient_support(dense_store_path):
    _build_fixture_rho(dense_store_path)
    root = open_store(dense_store_path).arrays(mode="a")
    root["rho"]["n_null"][:] = 0  # below min_nulls=1, but rho stays finite

    result = validate_store(dense_store_path)

    assert not result.ok
    assert any("rho finiteness is inconsistent" in error for error in result.errors)


def test_validator_rejects_rho_missing_provenance_attr(dense_store_path):
    _build_fixture_rho(dense_store_path)
    root = open_store(dense_store_path).arrays(mode="a")
    del root["rho"].attrs["window_bp"]

    result = validate_store(dense_store_path)

    assert not result.ok
    assert any("missing provenance attrs" in error for error in result.errors)


# -- the SE exception table's precision (issue #355) -------------------------

#: A residual plan keeps at most 2% of an Analysis's cells as exceptions, so a
#: table the precision rule judges needs at least 50,000 cells in the Analysis.
ROUNDED_SE_VARIANTS = 60_000
ROUNDED_SE_EXCEPTIONS = 1_100


def _se_exception_records() -> list[NormalisedAssociation]:
    """One Analysis whose SE tracks its MAF, with a block the plan cannot code.

    The block's SE is `exp(2.2)` times the model's, so its residual sits beyond
    every candidate range and the build must store it exactly -- which is what
    makes the table's precision the thing under test.
    """
    frequencies = np.linspace(0.05, 0.95, ROUNDED_SE_VARIANTS, dtype=np.float64)
    records = []
    for row in range(ROUNDED_SE_VARIANTS):
        se = model_se(0, float(frequencies[row]), row)
        if row < ROUNDED_SE_EXCEPTIONS:
            se *= math.exp(2.2)
        records.append(
            NormalisedAssociation(
                analysis_id="a",
                variant=CanonicalVariant("1", row + 1, "A", "G"),
                z=1.0,
                se=se,
                eaf=float(frequencies[row]),
            )
        )
    return records


def _exception_values(store: Path) -> np.ndarray:
    """The store's SE exception values, asserted to be enough for the rule to judge."""
    values = np.asarray(
        open_store(store).arrays(mode="r")[SeExceptionTable.value_name][:], dtype=np.float32
    )
    assert len(values) >= FLOAT16_EXACT_MINIMUM, (
        f"the fixture must hold {FLOAT16_EXACT_MINIMUM} exceptions, not {len(values)}, "
        "or the precision rule has nothing to judge"
    )
    return values


def test_the_precision_rule_passes_an_exact_se_exception_table_and_fails_its_rounding(
    tmp_path: Path,
) -> None:
    """Issue #355: a build that held the source's `float32` is the shape the rule
    expects; a copy whose every entry is what a `float16` plane stores -- what a build
    before #355 wrote -- fails. One rounded exception reads exactly like a right one, so
    nothing per cell can find this; the table's share is 100% against the 2**-13 a
    source value is `float16`-exact by chance."""
    exact = tmp_path / "exact.opengwasdb"
    build_dense_from_records(
        _se_exception_records(), exact, store_id="s", release_id="r",
        reference_assembly="GRCh38", chunk_shape=(1000, 1),
    )
    values = _exception_values(exact)
    exact_share = float(np.count_nonzero(se_float16(values).astype(np.float32) == values)) / len(
        values
    )
    assert exact_share < FLOAT16_EXACT_SHARE, (
        f"the exact fixture's share is {exact_share:.2%}, which the rule would flag"
    )
    result = validate_store(exact)
    assert not [w for w in result.warnings if "float16 plane stores" in w]
    assert result.ok, result.errors

    rounded = Path(shutil.copytree(exact, tmp_path / "rounded.opengwasdb"))
    root = open_store(rounded).arrays(mode="r+")
    root[SeExceptionTable.value_name][:] = se_float16(values)
    assert open_store(rounded).manifest.format_version == "0.3.0"

    result = validate_store(rounded)

    assert result.failed() == {"side_tables.se_exceptions_rounded"}
    message = result.errors[0]
    assert f"{len(values)} of {len(values)} se exceptions" in message
    assert "float16 plane stores" in message
    assert "rebuild the release" in message


@pytest.mark.parametrize(
    ("format_version", "severity"),
    [("0.2.2", "error"), ("0.3.0", "error"), ("0.2.1", "warning"), ("0.2.0", "warning")],
)
def test_the_rounded_se_rule_fails_only_a_release_its_builders_make(format_version, severity):
    """The exact-SE fix is this package's, which writes 0.2.2. Package 0.9.0's 0.2.1 (a
    Ragged release carrying `regions.tsv`) predates it, so a rounded table there is
    reported, not failed (issues #355, #367)."""
    from dataclasses import replace
    from types import SimpleNamespace

    from opengwasdb.validation.rules.side_tables import RULES

    rule = next(r for r in RULES if r.name == "side_tables.se_exceptions_rounded")
    rule = replace(rule, run=lambda _target: iter(["rounded"]))
    target = SimpleNamespace(
        store=SimpleNamespace(manifest=SimpleNamespace(format_version=format_version)),
        label=".",
        converted_deviations=dict,  # not a converted release (#492)
    )
    (finding,) = rule.findings(target)
    assert finding.severity.value == severity




def test_a_hybrid_whose_outer_recording_disagrees_with_its_component_fails(hybrid_store_path):
    """`hybrid.recordings`: the outer manifest's record of the Dense Component's layout must
    agree with the component it nests. A stale `zarr_format` would describe arrays the
    release does not hold."""
    assert validate_store(hybrid_store_path).ok, "the fixture validates before the edit"
    path = hybrid_store_path / "manifest.json"
    data = json.loads(path.read_text())
    assert "zarr_format" in data["provenance"]["hybrid"], "the fixture records the layout"
    data["provenance"]["hybrid"]["zarr_format"] = 2
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    result = validate_store(hybrid_store_path)

    assert result.failed() == {"hybrid.recordings"}, result.errors
