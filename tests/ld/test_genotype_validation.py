"""Build/validate and corruption refusals at the public sidecar boundary (opengwas/ogld#91)."""

from pathlib import Path

import build_fixtures as made
import numpy as np
import pytest
import store_copies
import testdata
import zarr
from store_copies import private_sidecar_copy

import opengwasdb.ld
from opengwasdb.ld.cli import main
from opengwasdb.ld.format import REncoding


@pytest.mark.parametrize("fault", ["projection", "hash"])
def test_corrupted_sidecar_fails_validation(
    genotype_store: Path, tmp_path: Path, fault: str
) -> None:
    copy, root, record = private_sidecar_copy(genotype_store, tmp_path)
    if fault == "projection":
        array = np.load(copy / "genotypes/projection.npy", mmap_mode="r+")
        array[0, 0] += 1
        array.flush()
    elif fault == "hash":
        record["filesets"][0]["pgen"]["sha256"] = "0" * 64
    else:
        (copy / "genotypes/norm.npy").unlink()
    root.attrs["genotype_store"] = record
    assert main(["validate", str(copy)]) == 1
    findings = opengwasdb.ld.validate(copy)
    assert findings["genotypes.inputs" if fault == "hash" else "genotypes.arrays"]


def _copy(genotype_store: Path, tmp_path: Path) -> tuple[Path, zarr.Group, dict]:
    """A private copy whose pins point at the original inputs, its companion dropped."""
    return private_sidecar_copy(genotype_store, tmp_path)


def _rewrite(copy: Path, record: dict, name: str, change) -> None:
    """Change one array's contents and record the new file's hash, so later checks are reached."""
    from opengwasdb.ld.store import layout

    path = copy / "genotypes" / f"{name}.npy"
    array = np.load(path, mmap_mode="r+")
    change(array)
    array.flush()
    del array
    record["arrays"][name]["sha256"] = layout.file_sha256(path)


def _save(root: zarr.Group, record: dict) -> None:
    root.attrs["genotype_store"] = record


def test_a_sidecar_claiming_an_ld_store_is_refused(genotype_store: Path, tmp_path: Path) -> None:
    copy, root, _ = _copy(genotype_store, tmp_path)
    root.attrs["ld_store"] = {}
    findings = opengwasdb.ld.validate(copy)
    assert findings["genotypes.provenance"], "a root of both kinds is not a Genotype Store"


def test_an_unsupported_sidecar_version_is_refused(genotype_store: Path, tmp_path: Path) -> None:
    copy, root, record = _copy(genotype_store, tmp_path)
    record["format_version"] = "9.9.9"
    _save(root, record)
    findings = opengwasdb.ld.validate(copy)
    assert findings["genotypes.provenance"], "an unknown Genotype Store version is refused"


@pytest.mark.parametrize("key", ["adjustment"])
def test_a_provenance_key_of_the_wrong_type_is_refused(
    genotype_store: Path, tmp_path: Path, key: str
) -> None:
    copy, root, record = _copy(genotype_store, tmp_path)
    record[key] = 5
    _save(root, record)
    findings = opengwasdb.ld.validate(copy)
    assert findings["genotypes.provenance"], f"a numeric {key} is not a provenance record"


def test_a_sidecar_recording_no_fileset_is_refused(genotype_store: Path, tmp_path: Path) -> None:
    copy, root, record = _copy(genotype_store, tmp_path)
    record["filesets"] = []
    _save(root, record)
    findings = opengwasdb.ld.validate(copy)
    assert findings["genotypes.provenance"], "a sidecar without a fileset has no inputs"


def test_an_array_whose_shape_disagrees_with_n_is_refused(
    genotype_store: Path, tmp_path: Path
) -> None:
    copy, root, record = _copy(genotype_store, tmp_path)
    record["panel"]["n"] += 1
    _save(root, record)
    findings = opengwasdb.ld.validate(copy)
    assert findings["genotypes.arrays"], "the basis is not n × (k + 1) any more"


def test_a_basis_that_is_not_orthonormal_is_refused(genotype_store: Path, tmp_path: Path) -> None:
    copy, root, record = _copy(genotype_store, tmp_path)
    _rewrite(copy, record, "basis", lambda array: array.__setitem__((slice(None), 0), 0.0))
    _save(root, record)
    findings = opengwasdb.ld.validate(copy)
    assert findings["genotypes.arrays"], "a basis whose columns are not orthonormal is refused"


@pytest.mark.parametrize(
    ("name", "change", "message"),
    [
        ("norm", lambda array: array.__setitem__(0, np.inf), "nonfinite norm"),
        ("norm", lambda array: array.__setitem__(0, 0.0), "nonpositive residual norm"),
        ("sign", lambda array: array.__setitem__(0, 2.0), "A1 sign"),
        ("pgen_row", lambda array: array.__setitem__(0, -1), "pgen row"),
    ],
)
def test_a_bad_adjustment_value_is_refused(
    genotype_store: Path, tmp_path: Path, name: str, change, message: str
) -> None:
    copy, root, record = _copy(genotype_store, tmp_path)
    _rewrite(copy, record, name, change)
    _save(root, record)
    findings = opengwasdb.ld.validate(copy)
    assert findings["genotypes.arrays"], f"a bad {name} is refused"
    why = findings["genotypes.arrays"][0].message
    assert message in why, why


# ------------------------------------------------------------------

# Validation of an edited sidecar, a sidecar moved with its inputs, and a build without pgenlib
# (#91).
#
# The read refusals -- the kind dispatch, a changed or missing pgen, the threshold, region and
# score refusals -- are ogquery's (opengwas/ogquery#11), held in its own suite on its own copy of
# the Genotype Store.


@pytest.fixture
def private_sidecar(genotype_store: Path, tmp_path: Path) -> Path:
    copy, root, record = private_sidecar_copy(genotype_store, tmp_path)
    root.attrs["genotype_store"] = record
    return copy


def test_a_wrong_partner_floor_is_not_validated_as_an_old_ld_format(private_sidecar: Path) -> None:
    root = zarr.open_group(private_sidecar, mode="a")
    record = root.attrs["genotype_store"]
    record["partner_code_floor"] += 1
    root.attrs["genotype_store"] = record
    assert opengwasdb.ld.validate(private_sidecar)["genotypes.provenance"]


# ------------------------------------------------------------------

# The shared genotype arithmetic against the frozen builder and independent Test Store
# (opengwas/ogld#90).


def test_codes_equal_the_independently_built_test_store_for_every_stored_pair() -> None:
    from ogquery.ld.store import StoreReader

    from opengwasdb.ld.genotypes import covariates, prepare, r

    rows = np.flatnonzero(testdata.variants().passes_filters)
    calls = made.hard_calls()[rows].astype(np.float64)
    cov = covariates(list(testdata.pcs().names[:10]), testdata.pcs().values[:, :10], calls.shape[1])
    block = prepare(calls, cov, made.a1_signs()[rows] > 0)
    reader = StoreReader.open(store_copies.TEST_STORE)
    try:
        wanted = reader.rows_of(made.alids(rows))
        assert (wanted >= 0).all()
        stored = reader.pair_r(wanted)
        held = np.isfinite(stored) & np.triu(np.ones(stored.shape, dtype=bool), 1)
        assert held.sum() > 100_000
        enc = REncoding(store_copies.R_SCALE)
        np.testing.assert_array_equal(
            enc.quantise(r(block, block)[held]), enc.quantise(stored[held])
        )
    finally:
        reader.close()


def test_a_genotype_store_s_r_is_signed_for_alt_as_the_independent_reference_is(
    genotype_store: Path,
) -> None:
    """The Genotype Store writer's ALT sign (review 538c round 2, replacing #534's cut of the
    committed-store rebuild): r between the first passing Test Panel row, the Store's first
    autosomal variant, and its near partners has the sign and value of the Test Panel's
    reference r (`scripts/ld/test_panel/reference.py`, ALT-signed, independent of opengwasdb.ld),
    to the store's quantisation."""
    from ogquery.ld.query.ldstore import open as open_ld_store

    record = zarr.open_group(str(genotype_store), mode="r").attrs["genotype_store"]
    v, k = testdata.variants(), int(record["adjustment"]["k"])
    reference = testdata.reference_r(k)
    first = int(np.flatnonzero(v.passes_filters)[0])
    near = np.abs(v.pos[reference.row_j] - v.pos[first]) <= 3_000_000
    pairs = (reference.row_i == first) & near & (np.abs(reference.r) > 0.02)
    assert pairs.sum() >= 3 and (reference.r[pairs] < 0).any() and (reference.r[pairs] > 0).any()
    rows = [first, *reference.row_j[pairs].tolist()]
    keys = [f"{v.chrom[i]}:{v.pos[i]}:{v.ref[i]}:{v.alt[i]}" for i in rows]
    with open_ld_store(genotype_store) as store:
        assert store.variants_in("21", 0, 1 << 40).keys.tolist()[0] == keys[0], "the first row"
        found = np.asarray(store.matrix(keys).r)[0, 1:]
    expected = reference.r[pairs]
    assert (np.sign(found) == np.sign(expected)).all(), list(zip(found, expected, strict=True))
    np.testing.assert_allclose(found, expected, atol=1 / 511)
