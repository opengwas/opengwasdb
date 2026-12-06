"""A legacy A1-signed LD Store converted to a CPRA Store equals a source import (#532).

The fixture is the pilots' five variants on chromosome 1 (`reports/532-pilots.md`), plus one
row the legacy import lost, from one Pan-UKB-shaped source: a 6×6 residual covariance in
blocks of two rows (blocks 0: s0 s1, 1: s2 s3, 2: s4 s5), an identity chain, and a Byte Genome
in which the insertion at 102 normalises to 99:G:GA and the two at 3,000,011 and 8,000,011 move
one base left. The donor is that source imported the legacy way: sorted ALIDs, r signed for A1,
at the source's GRCh37 positions, far_bp 8,000,000 — the whole radius it keeps.

    source  s0 1:10 C>A   s1 1:100 A>C   s2 1:102 A>AA   s3 1:3000011 A>AA   s4 1:8000011 A>AA
            s5 1:200 G>T (not in the donor)
    donor   A1 = ALT for s0 only: s1…s4 are re-signed (their A1 is the CPRA's REF)
    target  s0@10  s2@99  s1@100  s5@200  s3@3000010  s4@8000010  (s1 and s2 trade places)

s0-s3 was 3,000,001 bp apart, a Far Bound (r 0.01, code 20, below the floor of 65), and is now
3,000,000, in the Near Band: the donor has no code, so the source supplies it. s0-s4 was
8,000,001, beyond the radius, and is now exactly 8,000,000: the source again. s1-s4 (r −0.02,
code −41) is a Bound that stays beyond the Near Band: nothing is stored, as the donor stored
nothing. Every pair of s5 is the source's. Every other pair is the donor's code, re-signed.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import struct
from dataclasses import replace
from pathlib import Path
from typing import Any

import lz4.block
import numpy as np
import pytest
import zarr
from ogquery.genome import ByteGenome, write_byte_genome
from ogquery.ld.store import StoreReader, Variants

from opengwasdb.ld.build.importing import converting, run
from opengwasdb.ld.build.importing.converting import (
    ConvertInputs,
    convert_panukb,
    plan_conversion,
    verified_parts,
)
from opengwasdb.ld.build.importing.matrix import correlation
from opengwasdb.ld.build.importing.run import ImportInputs, import_panukb, plan_panukb
from opengwasdb.ld.format import NEAR_BP, REncoding
from opengwasdb.ld.store.validation import ValidationFailed, validate
from opengwasdb.variants.sorted_spelling import sorted_identity

RADIUS = 8_000_000
SOURCE = [
    ("1", 10, "C", "A", 0.2),
    ("1", 100, "A", "C", 0.35),
    ("1", 102, "A", "AA", 0.6),
    ("1", 3_000_011, "A", "AA", 0.4),
    ("1", 8_000_011, "A", "AA", 0.8),
    ("1", 200, "G", "T", 0.3),
]
LEGACY = [0, 1, 2, 3, 4]  # s5 is the row the legacy import lost
R = np.array(
    [
        [1, 0.4, -0.25, 0.01, 0.07, 0.05],
        [0.4, 1, 0.21, 0.32, -0.02, -0.1],
        [-0.25, 0.21, 1, -0.15, 0.24, 0.12],
        [0.01, 0.32, -0.15, 1, 0.25, 0.3],
        [0.07, -0.02, 0.24, 0.25, 1, -0.02],
        [0.05, -0.1, 0.12, 0.3, -0.02, 1],
    ]
)
VARIANCE = np.array([4.0, 1.0, 2.25, 0.25, 9.0, 0.64])
BLOCK = 2


def hail_part(matrix: np.ndarray) -> bytes:
    """A dense block as Hail 0.2.64 writes it (`tests/ld/data/panukb/README.md`)."""
    rows, cols = matrix.shape
    raw = struct.pack("<iiB", rows, cols, 0) + np.asfortranarray(matrix, "<f8").tobytes("F")
    payload = lz4.block.compress(raw, store_size=False)
    return struct.pack("<ii", len(payload) + 4, len(raw)) + payload


def write_source(
    where: Path,
    variance: np.ndarray = VARIANCE,
    chromosomes: tuple[str, ...] = ("1",),
    rows: list[tuple[str, int, str, str, float]] = SOURCE,
    block: int = BLOCK,
) -> dict[str, Any]:
    """The source BlockMatrix, ledger, export, chain and Byte Genome; their paths. Each
    chromosome holds the six rows again, source rows 6c…6c + 5, blocks 3c…3c + 2 (at blocks
    of two); only blocks within one chromosome are allocated, as Pan-UKB's are."""
    where.mkdir(parents=True, exist_ok=True)
    parts = where / "parts"
    parts.mkdir()
    covariance = R * np.sqrt(np.outer(variance, variance))
    each = (len(R) + block - 1) // block
    n = each * len(chromosomes)
    names, filtered, ledger = [], [], []
    for row in range(n):
        for col in range(row, (row // each + 1) * each):
            name = f"part-{row}-{col}"
            r, c = row % each, col % each
            cells = covariance[r * block : (r + 1) * block, c * block : (c + 1) * block]
            (parts / name).write_bytes(hail_part(cells))
            data = (parts / name).read_bytes()
            names.append(name)
            filtered.append(row + col * n)
            ledger.append(
                {"name": name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
            )
    n_rows = len(R) * len(chromosomes)
    metadata = {"blockSize": block, "nRows": n_rows, "nCols": n_rows}
    metadata.update({"maybeFiltered": filtered, "partFiles": names})
    (where / "metadata.json").write_text(json.dumps(metadata))
    (where / "ledger.json").write_text(json.dumps(ledger))
    lines = [
        f'{chrom}:{p}\t["{ref}", "{alt}"]\t{af}\t{k * len(rows) + i}'
        for k, chrom in enumerate(chromosomes)
        for i, (_, p, ref, alt, af) in enumerate(rows)
    ]
    (where / "variants.tsv").write_text("locus\talleles\tAF\tidx\n" + "\n".join(lines) + "\n")
    length = 8_000_013
    (where / "identity.chain").write_text(
        "".join(
            f"chain 100 chr{c} {length} + 0 {length} chr{c} {length} + 0 {length} {k + 1}\n"
            f"{length}\n\n"
            for k, c in enumerate(chromosomes)
        )
    )
    genome = write_genome(where / "genome.bytes", chromosomes, fixture_bases(length))
    with ByteGenome.open(genome) as opened:
        digest = opened.digest()
    return {
        "where": where,
        "genome": genome,
        "digest": digest,
        "ledger": ledger,
        "variance": variance,
        "chromosomes": chromosomes,
    }


def fixture_bases(length: int) -> bytearray:
    """GRCh38 as the fixture's rows need it: G but where a row's REF lies."""
    bases = bytearray(b"G" * length)
    bases[9] = ord("C")
    bases[99:102] = b"AAA"
    bases[3_000_010] = ord("A")
    bases[8_000_010] = ord("A")
    return bases


def write_genome(path: Path, chromosomes: tuple[str, ...], bases: bytearray) -> Path:
    return write_byte_genome(
        path,
        [(c, [bases.decode()]) for c in chromosomes],
        assembly="GRCh38",
        provenance={"test": "convert"},
    )


def import_inputs(source: dict[str, Any], work: Path) -> ImportInputs:
    where = source["where"]
    return ImportInputs(
        metadata=where / "metadata.json",
        variants=where / "variants.tsv",
        chain=where / "identity.chain",
        byte_genome=source["genome"],
        work=work,
        ledger=where / "ledger.json",
        parts=where / "parts",
        far_target_bp=RADIUS,
    )


def write_donor(
    source: dict[str, Any],
    out: Path,
    bindings: Path,
    rows: list[tuple[str, int, str, str, float]] = SOURCE,
) -> None:
    """The legacy import of the five rows of each chromosome: sorted ALIDs at GRCh37
    positions, r for A1."""
    chromosomes = source["chromosomes"]
    identities = [
        sorted_identity(c, p, ref, alt) for c, p, ref, alt, _ in (rows[i] for i in LEGACY)
    ]
    sign = np.array([1 if row.a1_is_alt else -1 for row in identities])
    af = np.array([rows[i][4] for i in LEGACY])
    each = len(LEGACY)
    variants = Variants(
        np.repeat(np.array(chromosomes), each),
        np.tile([row.position for row in identities], len(chromosomes)),
        np.array([f"{c}{row.alid[1:]}" for c in chromosomes for row in identities]),
        np.tile([row.a1 for row in identities], len(chromosomes)),
        np.tile([row.a2 for row in identities], len(chromosomes)),
        np.tile(np.where(sign > 0, af, 1.0 - af), len(chromosomes)),
    )
    variance = source["variance"]
    covariance = R * np.sqrt(np.outer(variance, variance))
    legacy = covariance[np.ix_(LEGACY, LEGACY)]
    r = correlation(legacy, variance[LEGACY], variance[LEGACY], sign, sign)
    writer = run.StoreWriter.create(
        out,
        variants=variants,
        encoding=REncoding(run.PANUKB_SCALE),
        near_bp=NEAR_BP,
        far_bp=RADIUS,
        n=run.PANUKB_N,
        k=len(run.PANUKB_COVARIATES),
        t_partner=run.PANUKB_T_PARTNER,
    )
    bindings.mkdir(parents=True, exist_ok=True)
    for k, chrom in enumerate(chromosomes):
        writer.write(writer.cut(k * each, r))
        np.savez(
            bindings / f"{chrom}.binding.npz",
            source_row=np.array(LEGACY) + k * len(SOURCE),
            sign=sign,
            position=variants.position[:each],
        )
    writer.finish(legacy_sourced(source))


def legacy_sourced(source: dict[str, Any]) -> Any:
    """What a legacy import recorded: the import's provenance with no CPRA normal form."""
    inputs = import_inputs(source, source["where"] / "unused")
    plan = {
        "identity": {
            "inputs": {
                name: run.sha256(getattr(inputs, name))
                for name in ("metadata", "variants", "chain")
            },
            "byte_genome_digest": "0" * 64,
        },
        "chromosomes": {
            c: {"far_bp": RADIUS, "losses": {"liftover_displaced": 0}}
            for c in source["chromosomes"]
        },
    }
    hashes = {row["name"]: row["sha256"] for row in source["ledger"]}
    sourced = run._sourced(inputs, plan, hashes, {"duplicate_reversed_indel": 0}, 0.0)
    del sourced["cpra_normal_form"]
    # Nor any frequency basis (#539): a converted Store's is the importer's, not the donor's.
    description = json.loads(sourced["source"]["description"])
    description.pop("frequency", None)
    sourced["source"]["description"] = json.dumps(description, sort_keys=True)
    return sourced


@pytest.fixture(scope="module")
def fixture(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    root = tmp_path_factory.mktemp("convert")
    source = write_source(root / "source")
    write_donor(source, root / "donor.store", root / "bindings")
    with StoreReader.open(root / "donor.store") as donor:
        assert donor.provenance["format_version"] == "0.2.0"
        r = donor.pair_r(np.arange(5))
        assert np.isnan(r[0, 3]) and np.isnan(r[0, 4]), "s0-s3 a Bound, s0-s4 not measured"
    return {"root": root, "source": source}


def convert_inputs(fixture: dict[str, Any], work: Path, **changes: Any) -> ConvertInputs:
    root = fixture["root"]
    inputs = ConvertInputs(
        importing=import_inputs(fixture["source"], work),
        donor=root / "donor.store",
        bindings=root / "bindings",
        parts=(fixture["source"]["where"] / "parts",),
        far_bp=RADIUS,
        genome_digest=fixture["source"]["digest"],
    )
    return replace(inputs, **changes)


def converted_and_imported(fixture: dict[str, Any], **changes: Any) -> tuple[Path, Path]:
    """The converted Store and a source import of the same rows at the donor's radius: the
    import's own plan, its far_bp set to the donor's before the import resumes from it."""
    root = fixture["root"]
    converted = root / "converted.store"
    convert_panukb(convert_inputs(fixture, root / "convert-work", **changes), converted)
    inputs = import_inputs(fixture["source"], root / "import-work")
    plan = plan_panukb(inputs, root / "imported.store")
    assert plan["far_bp"] == 10_000_000, "the lift reaches the source band; the donor keeps less"
    saved = json.loads((inputs.work / "plan.json").read_text())
    saved["far_bp"] = RADIUS
    (inputs.work / "plan.json").write_text(json.dumps(saved))
    import_panukb(inputs, root / "imported.store")
    return converted, root / "imported.store"


@pytest.fixture(scope="module")
def stores(fixture: dict[str, Any]) -> tuple[Path, Path]:
    return converted_and_imported(fixture)


def files(root: Path) -> dict[str, str]:
    """Every file's SHA-256 but the provenance's, and the local ALID companion's manifest,
    whose directory is named by a digest over the provenance (ld-store §14): its keys and rows
    are compared under one name."""
    found = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path == root / "zarr.json" or path.name == "manifest.json":
            continue
        name = path.relative_to(root).parts
        if name[1].endswith("_mmap"):
            name = (*name[:2], *name[3:])
        found["/".join(name)] = hashlib.sha256(path.read_bytes()).hexdigest()
    return found


def test_the_converted_store_is_the_import_byte_for_byte(stores: tuple[Path, Path]) -> None:
    converted, imported = stores
    with StoreReader.open(converted) as reader:
        assert reader.variants(np.arange(6)).cpra.tolist() == [
            "1:10:C:A",
            "1:99:G:GA",
            "1:100:A:C",
            "1:200:G:T",
            "1:3000010:G:GA",
            "1:8000010:G:GA",
        ]
    assert files(converted) == files(imported)


def test_the_converted_store_keeps_the_donors_geometry(stores: tuple[Path, Path]) -> None:
    converted, imported = stores
    mine = StoreReader.open(converted).provenance
    theirs = StoreReader.open(imported).provenance
    for key in (
        "format_version",
        "encoding",
        "near_bp",
        "far_bp",
        "t_far",
        "far_code_floor",
        "counts",
        "n_variants",
        "cpra_normal_form",
        "variants_dropped",
        "panel",
    ):
        assert mine[key] == theirs[key], key
    assert (mine["far_bp"], mine["near_bp"], mine["encoding"]["r_scale"]) == (RADIUS, NEAR_BP, 2047)


def test_the_provenance_names_the_donor_and_the_parts_read(
    fixture: dict[str, Any], stores: tuple[Path, Path]
) -> None:
    converted, _ = stores
    record = StoreReader.open(converted).provenance
    description = json.loads(record["source"]["description"])
    donor = StoreReader.open(fixture["root"] / "donor.store").provenance
    from opengwasdb.ld.format import provenance_sha256

    assert description["converted_from"]["provenance_sha256"] == provenance_sha256(donor)
    assert record["source"]["sha256"]["converted_from"] == provenance_sha256(donor)
    chromosome = description["conversion"]["1"]
    assert chromosome["rows"] == {
        "target": 6,
        "shared": 5,
        "target_only": 1,
        "donor_only": 0,
        "a1_to_alt_flips": 4,
    }
    assert chromosome["crossing_pairs"]["old_outside_target_inside"] == 1
    assert chromosome["crossing_pairs"]["old_far_target_near"] == 1
    # s5's pairs reach every block; s0-s3 and s0-s4 add blocks (0, 1) and (0, 2).
    assert sorted(chromosome["parts"]) == sorted(
        f"part-{a}-{b}" for a, b in [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]
    )
    assert set(chromosome["parts"]) <= set(record["source"]["sha256"])


#: Pan-UKB's frequency basis (#539; owner, 2 December 2026): mean dosage / 2 over its n samples,
#: a male's non-PAR X coded 0/2, so it counts twice.
FREQUENCY = {
    "basis": "dosage_mean_over_2n",
    "n": 420_542,
    "url": "https://github.com/atgu/ukbb_pan_ancestry/blob/"
    "2dea609c1daf3db374f0fd95c7c99f0647a3df36/compute_ld_matrix.py#L217-L227",
    "commit": "2dea609c1daf3db374f0fd95c7c99f0647a3df36",
}


def description_of(store: Path) -> dict[str, Any]:
    return dict(json.loads(StoreReader.open(store).provenance["source"]["description"]))


def test_both_routes_record_pan_ukbs_frequency_basis(
    fixture: dict[str, Any], stores: tuple[Path, Path]
) -> None:
    assert "frequency" not in description_of(fixture["root"] / "donor.store"), "a legacy donor's"
    for store in stores:
        assert description_of(store)["frequency"] == FREQUENCY, store.name
        assert StoreReader.open(store).provenance["panel"]["n"] == FREQUENCY["n"]


def with_description(store: Path, out: Path, edit: Any) -> Path:
    """A copy of `store` whose provenance's `source.description` is edited by `edit`."""
    shutil.copytree(store, out)
    meta = json.loads((out / "zarr.json").read_text())
    record = meta["attributes"]["ld_store"]
    description = json.loads(record["source"]["description"])
    edit(description)
    record["source"]["description"] = json.dumps(description, sort_keys=True)
    (out / "zarr.json").write_text(json.dumps(meta))
    return out


#: Each way an ld_matrix Store's frequency basis is wrong, and what `provenance.complete` says.
UNBASED: dict[str, tuple[Any, str]] = {
    "none": (lambda d: d.pop("frequency", None), "records no frequency basis"),
    "another n": (lambda d: d["frequency"].update(n=420_541), "not panel.n 420,542"),
    "an unknown basis": (
        lambda d: d["frequency"].update(basis="alt_count_over_2n"),
        "'alt_count_over_2n' is not a frequency basis",
    ),
    "no commit": (lambda d: d["frequency"].update(commit="main"), "commit"),
}


@pytest.mark.parametrize("case", list(UNBASED))
def test_validation_refuses_an_import_without_its_frequency_basis(
    case: str, stores: tuple[Path, Path], tmp_path: Path
) -> None:
    from opengwasdb.ld import validate

    converted, _ = stores
    kept = validate(with_description(converted, tmp_path / "kept.store", lambda d: None))
    assert not kept["provenance.complete"], kept["provenance.complete"]
    edit, says = UNBASED[case]
    found = validate(with_description(converted, tmp_path / "edited.store", edit))
    messages = [f"{f.where}: {f.message}" for f in found["provenance.complete"]]
    assert any(says in message for message in messages), messages


#: The blocks a donor-rows-only conversion of the fixture reads: s0-s3's and s0-s4's, with
#: their endpoints' diagonals. The admit-all conversion also reads (1, 2), for s5's pairs.
DONOR_ROWS_BLOCKS = [(0, 0), (0, 1), (0, 2), (1, 1), (2, 2)]


def test_donor_rows_only_excludes_the_source_only_row_and_records_it(
    fixture: dict[str, Any], stores: tuple[Path, Path], tmp_path: Path
) -> None:
    out = tmp_path / "donor-rows.store"
    made = convert_panukb(convert_inputs(fixture, tmp_path / "work", donor_rows_only=True), out)
    kept = [0, 1, 2, 4, 5]  # the default conversion's rows but s5, 1:200:G:T
    with StoreReader.open(out) as mine, StoreReader.open(stores[0]) as every:
        assert mine.provenance["n_variants"] == 5
        assert mine.variants(np.arange(5)).cpra.tolist() == (
            every.variants(np.array(kept)).cpra.tolist()
        )
        assert "1:200:G:T" not in mine.variants(np.arange(5)).cpra.tolist()
        np.testing.assert_array_equal(mine.pair_r(np.arange(5)), every.pair_r(np.array(kept)))
    description = json.loads(made["source"]["description"])
    assert description["donor_rows_only"] == {
        "ruling": "2026-12-02",
        "rows_excluded": 1,
        "cpra_sha256": hashlib.sha256(b"1:200:G:T\n").hexdigest(),
    }
    chromosome = description["conversion"]["1"]
    assert chromosome["source_only_excluded"] == {
        "rows": 1,
        "cpra_sha256": hashlib.sha256(b"1:200:G:T\n").hexdigest(),
    }
    assert chromosome["rows"]["target_only"] == 0
    assert made["variants_dropped"]["source_only_excluded"] == 1
    # Only s0-s3 and s0-s4 are repaired, each read with its endpoints' diagonals; s5's pair
    # parts are not, and no diagonal QC runs (part-1-2 holds only s5's pairs, s2-s5 and s3-s5).
    assert chromosome["parts"] == [f"part-{a}-{b}" for a, b in DONOR_ROWS_BLOCKS]
    assert chromosome["diagonal_sha256"] == {}


def test_without_donor_rows_only_nothing_records_the_choice(stores: tuple[Path, Path]) -> None:
    record = StoreReader.open(stores[0]).provenance
    description = json.loads(record["source"]["description"])
    assert "donor_rows_only" not in description
    assert "source_only_excluded" not in description["conversion"]["1"]
    assert "source_only_excluded" not in record["variants_dropped"]


def test_resigning_flips_exactly_the_rows_whose_a1_is_ref(
    fixture: dict[str, Any], stores: tuple[Path, Path]
) -> None:
    converted, _ = stores
    donor = StoreReader.open(fixture["root"] / "donor.store")
    old = donor.variants(np.arange(5))
    sign = np.where(old.a1 == np.array([SOURCE[i][3] for i in LEGACY]), 1, -1)
    assert sign.tolist() == [1, -1, -1, -1, -1]
    new = StoreReader.open(converted)
    target_of_donor = [0, 2, 1, 4, 5]  # s0 s1 s2 s3 s4 in the converted Store
    encoding = REncoding(2047)
    before = encoding.quantise(np.nan_to_num(donor.pair_r(np.arange(5)), nan=0))
    after = encoding.quantise(np.nan_to_num(new.pair_r(np.array(target_of_donor)), nan=0))
    held = ~np.isnan(donor.pair_r(np.arange(5)))
    np.testing.assert_array_equal(after[held], (before * np.outer(sign, sign))[held])
    flipped = held & (np.outer(sign, sign) < 0) & (before != 0)
    # s0 against s1 and s2, both ways round; the donor held no code for s0-s3 or s0-s4.
    assert flipped.sum() == 2 * 2


def test_a_missing_source_part_is_refused_by_name_before_any_write(
    fixture: dict[str, Any], tmp_path: Path
) -> None:
    parts = tmp_path / "parts"
    shutil.copytree(fixture["source"]["where"] / "parts", parts)
    (parts / "part-0-2").unlink()  # s0-s4 enters the radius: the source must supply it
    work, out = tmp_path / "work", tmp_path / "out.store"
    with pytest.raises(ValueError, match="part-0-2: not on local disk"):
        convert_panukb(convert_inputs(fixture, work, parts=(parts,)), out)
    assert not out.exists()
    assert not list(work.glob("*.store"))


def test_a_donor_at_another_radius_is_refused_before_any_write(
    fixture: dict[str, Any], tmp_path: Path
) -> None:
    work, out = tmp_path / "work", tmp_path / "out.store"
    with pytest.raises(ValueError, match="radius 8,000,000 bp, not the 8,000,001"):
        convert_panukb(convert_inputs(fixture, work, far_bp=RADIUS + 1), out)
    assert not out.exists() and not (work / "plan.json").exists()


def test_a_donor_on_another_genome_is_refused_before_any_write(
    fixture: dict[str, Any], tmp_path: Path
) -> None:
    donor = tmp_path / "donor.store"
    shutil.copytree(fixture["root"] / "donor.store", donor)
    root = zarr.open_group(str(donor), mode="r+")
    record = dict(root.attrs["ld_store"])
    record["reference_assembly"] = "GRCh37"
    root.attrs["ld_store"] = record
    work, out = tmp_path / "work", tmp_path / "out.store"
    with pytest.raises(ValueError, match="genome GRCh37, not GRCh38"):
        convert_panukb(convert_inputs(fixture, work, donor=donor), out)
    assert not out.exists() and not (work / "plan.json").exists()


def test_a_binding_that_is_not_the_donors_is_refused(
    fixture: dict[str, Any], tmp_path: Path
) -> None:
    bindings = tmp_path / "bindings"
    shutil.copytree(fixture["root"] / "bindings", bindings)
    with np.load(bindings / "1.binding.npz") as saved:
        arrays = dict(saved)
    arrays["sign"][1] = -arrays["sign"][1]
    np.savez(bindings / "1.binding.npz", **arrays)
    work, out = tmp_path / "work", tmp_path / "out.store"
    with pytest.raises(ValueError, match="binding's sign differs from the donor's at donor row 1"):
        convert_panukb(convert_inputs(fixture, work, bindings=bindings), out)
    assert not out.exists() and not list(work.glob("*.store"))


def test_a_part_without_a_pin_or_with_other_bytes_is_refused(tmp_path: Path) -> None:
    (tmp_path / "part-a").write_bytes(b"abc")
    ledger = {"part-a": {"name": "part-a", "bytes": 3}}
    with pytest.raises(ValueError, match="part-a: no SHA-256 pin"):
        verified_parts({"part-a"}, (tmp_path,), ledger, {})
    with pytest.raises(ValueError, match="part-a: SHA-256 [0-9a-f]{64} differs from its pin"):
        verified_parts({"part-a"}, (tmp_path,), ledger, {"part-a": "0" * 64})
    with pytest.raises(ValueError, match="part-a: byte count differs from listing"):
        verified_parts({"part-a"}, (tmp_path,), {"part-a": {"bytes": 4}}, {"part-a": "0" * 64})
    good = hashlib.sha256(b"abc").hexdigest()
    assert verified_parts({"part-a"}, (tmp_path,), ledger, {"part-a": good}) == {
        "part-a": (tmp_path / "part-a", good)
    }


def test_a_target_only_row_without_variance_is_dropped_as_an_import_drops_it(
    tmp_path: Path,
) -> None:
    variance = VARIANCE.copy()
    variance[5] = 0.0  # s5's residual variance: not a correlation, so never a row
    source = write_source(tmp_path / "source", variance)
    write_donor(source, tmp_path / "donor.store", tmp_path / "bindings")
    converted, imported = converted_and_imported({"root": tmp_path, "source": source})
    assert files(converted) == files(imported)
    record = StoreReader.open(converted).provenance
    assert record["n_variants"] == 5
    assert record["variants_dropped"]["nonpositive_diagonal"] == 1


def command(fixture: dict[str, Any], out: Path, work: Path, *parts: Path) -> list[str]:
    """`opengwasdb ld convert-legacy` for the fixture, reading parts from `parts`."""
    where, root = fixture["source"]["where"], fixture["root"]
    args = [
        "convert-legacy",
        str(out),
        "--donor",
        str(root / "donor.store"),
        "--bindings",
        str(root / "bindings"),
        "--far-bp",
        str(RADIUS),
        "--metadata",
        str(where / "metadata.json"),
        "--variants",
        str(where / "variants.tsv"),
        "--chain",
        str(where / "identity.chain"),
        "--byte-genome",
        str(fixture["source"]["genome"]),
        "--byte-genome-digest",
        fixture["source"]["digest"],
        "--work",
        str(work),
        "--ledger",
        str(where / "ledger.json"),
        "--workers",
        "1",
    ]
    for folder in parts:
        args += ["--parts", str(folder)]
    return args


def exit_code(args: list[str]) -> int | str | None:
    """`main`'s exit code, a usage error's included."""
    from opengwasdb.ld.cli import main

    try:
        return main(args)
    except SystemExit as stopped:
        return stopped.code


def test_the_command_line_converts_as_the_function_does(
    fixture: dict[str, Any], stores: tuple[Path, Path], tmp_path: Path
) -> None:
    out = tmp_path / "cli.store"
    (tmp_path / "empty").mkdir()
    parts = (tmp_path / "empty", fixture["source"]["where"] / "parts")
    assert exit_code(command(fixture, out, tmp_path / "work", *parts)) == 0
    assert files(out) == files(stores[0])


def test_a_plan_only_run_names_the_parts_to_fetch_and_a_full_run_resumes_it(
    fixture: dict[str, Any],
    stores: tuple[Path, Path],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    staged = tmp_path / "staged"
    staged.mkdir()
    every = fixture["source"]["where"] / "parts"
    # Stage 1 holds s5's diagonal, which QC reads: part-2-2. Its pairs' parts come later.
    shutil.copy(every / "part-2-2", staged / "part-2-2")
    out, work = tmp_path / "out.store", tmp_path / "work"
    assert exit_code([*command(fixture, out, work, staged), "--plan-only"]) == 0
    printed = json.loads(capsys.readouterr().out)
    blocks = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2)]
    assert printed["missing"] == [f"part-{a}-{b}" for a, b in blocks]
    assert printed["parts"] == 6
    assert not out.exists() and not list(work.glob("*.store"))
    assert exit_code(command(fixture, out, work, staged, every)) == 0
    assert files(out) == files(stores[0])


def test_a_donor_rows_only_plan_needs_no_diagonal_and_is_not_an_admit_all_plan(
    fixture: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "empty").mkdir()
    out, work = tmp_path / "out.store", tmp_path / "work"
    chosen = [*command(fixture, out, work, tmp_path / "empty"), "--plan-only"]
    assert exit_code([*chosen, "--donor-rows-only"]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["missing"] == [f"part-{a}-{b}" for a, b in DONOR_ROWS_BLOCKS], "no part-1-2"
    plan = json.loads((work / "conversion.json").read_text())
    assert plan["identity"]["donor_rows_only"] == {"ruling": "2026-12-02"}
    assert exit_code(chosen) == 2, "the same work planned without the choice is refused"
    assert "pins different inputs" in capsys.readouterr().err


def test_chromosomes_written_on_worker_processes_hold_the_sources_r(tmp_path: Path) -> None:
    source = write_source(tmp_path / "source", chromosomes=("1", "2"))
    write_donor(source, tmp_path / "donor.store", tmp_path / "bindings")
    out = tmp_path / "out.store"
    fixture = {"root": tmp_path, "source": source}
    convert_panukb(convert_inputs(fixture, tmp_path / "work", workers=2), out)
    # What an import stores, from R itself: each chromosome's rows in target order (s0 s2 s1
    # s5 s3 s4), every pair within far_bp quantised, and a pair beyond near_bp kept only at
    # the far code floor (s1-s4 and s5-s4, r −0.02, are not).
    order = [0, 2, 1, 5, 3, 4]
    position = np.array([10, 99, 100, 200, 3_000_010, 8_000_010])
    with StoreReader.open(out) as reader:
        record = reader.provenance
        encoding = REncoding(record["encoding"]["r_scale"])
        expected = encoding.quantise(R[np.ix_(order, order)]).astype(float)
        beyond = np.abs(position[:, None] - position[None, :]) > NEAR_BP
        expected[beyond & (np.abs(expected) < record["far_code_floor"])] = np.nan
        assert np.isnan(expected).sum() == 4, "two pairs below the floor, both ways round"
        for k, chrom in enumerate(("1", "2")):
            rows = np.arange(6) + 6 * k
            cpra = reader.variants(rows).cpra.tolist()
            assert [c.split(":", 1)[0] for c in cpra] == [chrom] * 6
            r = reader.pair_r(rows)
            codes = np.where(np.isnan(r), np.nan, encoding.quantise(np.nan_to_num(r)))
            np.testing.assert_array_equal(codes, expected)


def test_a_chromosome_failing_on_its_worker_is_named_and_the_others_close(tmp_path: Path) -> None:
    # The 3 December run lost which chromosome failed, and why, and all four half-written
    # chromosomes with it (#532). Here chromosome 2's saved signs are damaged after planning.
    source = write_source(tmp_path / "source", chromosomes=("1", "2"))
    write_donor(source, tmp_path / "donor.store", tmp_path / "bindings")
    fixture = {"root": tmp_path, "source": source}
    inputs = convert_inputs(fixture, tmp_path / "work", workers=2)
    out = tmp_path / "out.store"
    plan_conversion(inputs, out)
    (tmp_path / "work" / "2.bound.npz").write_bytes(b"not an npz")
    with pytest.raises(Exception) as failed:
        convert_panukb(inputs, out)
    told = "\n".join([str(failed.value), *getattr(failed.value, "__notes__", [])])
    assert "chromosome 2" in told, told
    assert "chromosome 1" not in told, told
    assert run._closed(tmp_path / "work" / "1.converted.store") is not None, "1 closed"
    assert not out.exists()


@pytest.mark.parametrize("route", ["import", "convert"])
def test_a_genome_with_x_closes_each_chromosome_with_its_own_ploidy_and_joins(
    route: str, tmp_path: Path
) -> None:
    # The 3 December run's failure (#532): chromosome 4's own Store, an autosome, was finished
    # with the whole genome's variant_filters (autosomes_only false, an X ploidy record), and
    # `provenance.ploidy` refused it. Each chromosome's Store describes itself; the join, the
    # genome (ADR 0109; #519 R3).
    source = write_source(tmp_path / "source", chromosomes=("1", "X"))
    out, work = tmp_path / "out.store", tmp_path / "work"
    refused = None
    try:
        if route == "import":
            import_panukb(import_inputs(source, work), out)
        else:
            write_donor(source, tmp_path / "donor.store", tmp_path / "bindings")
            fixture = {"root": tmp_path, "source": source}
            convert_panukb(convert_inputs(fixture, work, workers=2), out)
    except ValidationFailed as failed:
        refused = failed
    assert refused is None, str(refused)
    store = "store" if route == "import" else "converted.store"
    autosome = run._closed(work / f"1.{store}")
    x = run._closed(work / f"X.{store}")
    assert autosome is not None and x is not None
    assert autosome["variant_filters"]["autosomes_only"] is True
    assert "ploidy" not in autosome["variant_filters"]
    assert x["variant_filters"]["autosomes_only"] is False
    assert x["variant_filters"]["ploidy"]["chromosomes"] == ["X"]
    with StoreReader.open(out) as reader:
        joined = reader.provenance["variant_filters"]
    assert joined == run.import_variant_filters(["1", "X"])
    assert not any(validate(out).values())


class Unpicklable(Exception):
    """An error rebuilt by its message alone, as `ValidationFailed` was: it cannot cross."""

    def __init__(self, findings: dict[str, int]) -> None:
        super().__init__(f"{len(findings)} findings")
        self.findings = findings


def test_a_worker_error_that_cannot_cross_arrives_as_its_type_message_and_traceback() -> None:
    try:
        raise Unpicklable({"near.rows": 1})
    except Unpicklable as raised:
        crossing = converting._crossable(raised)
    assert type(crossing) is not Unpicklable
    told = str(crossing)
    assert "Unpicklable: 1 findings" in told
    assert "raise Unpicklable" in told, "its traceback"
    same = ValueError("picklable already")
    assert converting._crossable(same) is same


def test_a_flipped_sign_on_a_moved_indel_at_frequency_one_half_is_refused(tmp_path: Path) -> None:
    rows = list(SOURCE)
    rows[2] = ("1", 102, "A", "AA", 0.5)  # moves to 99:G:GA; its A1 frequency fits either sign
    source = write_source(tmp_path / "source", rows=rows)
    write_donor(source, tmp_path / "donor.store", tmp_path / "bindings", rows=rows)
    binding = tmp_path / "bindings" / "1.binding.npz"
    with np.load(binding) as saved:
        arrays = dict(saved)
    assert arrays["sign"][2] == -1, "the donor's A1 for s2 is its REF"
    arrays["sign"][2] = 1
    np.savez(binding, **arrays)
    fixture = {"root": tmp_path, "source": source}
    work, out = tmp_path / "work", tmp_path / "out.store"
    with pytest.raises(ValueError, match="binding's sign differs from the donor's at donor row 2"):
        convert_panukb(convert_inputs(fixture, work), out)
    assert not out.exists() and not list(work.glob("*.store"))


def test_a_row_whose_alleles_form_its_cpra_in_neither_orientation_is_refused(
    tmp_path: Path,
) -> None:
    source = write_source(tmp_path / "source")
    legacy = list(SOURCE)
    legacy[3] = ("1", 3_000_011, "A", "AAA", 0.4)  # the donor holds another insertion there
    write_donor(source, tmp_path / "donor.store", tmp_path / "bindings", rows=legacy)
    fixture = {"root": tmp_path, "source": source}
    work, out = tmp_path / "work", tmp_path / "out.store"
    with pytest.raises(ValueError, match="form the CPRA 1:3000010:G:GA in neither orientation"):
        convert_panukb(convert_inputs(fixture, work), out)
    assert not out.exists() and not list(work.glob("*.store"))


def test_a_byte_genome_of_another_sequence_is_refused_before_any_write(
    fixture: dict[str, Any], tmp_path: Path
) -> None:
    bases = fixture_bases(8_000_013)
    bases[5_000_000] = ord("T")  # no row's REF: the lift alone cannot tell
    other = write_genome(tmp_path / "other.bytes", ("1",), bases)
    work, out = tmp_path / "work", tmp_path / "out.store"
    inputs = convert_inputs(fixture, work)
    inputs = replace(inputs, importing=replace(inputs.importing, byte_genome=other))
    with pytest.raises(ValueError, match="sequence digest [0-9a-f]{64}, not the pinned"):
        convert_panukb(inputs, out)
    assert not out.exists() and not (work / "plan.json").exists()


def test_a_bound_that_stays_beyond_the_near_band_reaches_the_writer_as_a_bound(
    fixture: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    blocks: list[Any] = []
    write_rows = run.write_rows

    def watched(destination: Path, table: Any, far_bp: int, threads: int, block: Any) -> Any:
        def seen(first: int, last: int, stop: int) -> Any:
            blocks.append(block(first, last, stop))
            return blocks[-1]

        return write_rows(destination, table, far_bp, threads, seen)

    monkeypatch.setattr(run, "write_rows", watched)
    convert_panukb(convert_inputs(fixture, tmp_path / "work"), tmp_path / "out.store")
    [rows] = blocks
    r = getattr(rows, "r", rows)
    # s1 (target row 2) and s4 (row 5): a Bound 7,999,910 bp apart, measured as no code.
    assert np.isnan(r[2, 5]), f"the Bound reached the writer as r = {r[2, 5]}"
    bound = rows.bound
    assert np.argwhere(bound).tolist() == [[2, 5]]
    upper = np.triu(np.ones(r.shape, dtype=bool), 1) & ~bound
    assert np.isfinite(r[upper]).all(), "every other pair is measured"


def test_the_diagonal_part_of_a_row_qc_drops_is_recorded(tmp_path: Path) -> None:
    variance = VARIANCE.copy()
    variance[5] = 0.0
    source = write_source(tmp_path / "source", variance, block=1)
    write_donor(source, tmp_path / "donor.store", tmp_path / "bindings")
    fixture = {"root": tmp_path, "source": source}
    out = tmp_path / "out.store"
    made = convert_panukb(convert_inputs(fixture, tmp_path / "work"), out)
    assert made["variants_dropped"]["nonpositive_diagonal"] == 1
    # s5 is block 5 alone: its diagonal is read only to drop it.
    description = json.loads(made["source"]["description"])
    assert "part-5-5" in description["conversion"]["1"]["parts"]
    assert "part-5-5" in made["source"]["sha256"]


def pinned_by_receipt(tmp_path: Path, part: str) -> tuple[dict[str, Any], Any]:
    """The fixture with `part` pinned by its cache receipt alone (no ledger or donor pin), and
    a function that replaces its bytes and receipt together, as a cache refresh would."""
    source = write_source(tmp_path / "source")
    write_donor(source, tmp_path / "donor.store", tmp_path / "bindings")
    where = source["where"]
    ledger = json.loads((where / "ledger.json").read_text())
    for row in ledger:
        if row["name"] == part:
            del row["sha256"]
    (where / "ledger.json").write_text(json.dumps(ledger))
    donor = zarr.open_group(str(tmp_path / "donor.store"), mode="r+")
    record = dict(donor.attrs["ld_store"])
    del record["source"]["sha256"][part]
    donor.attrs["ld_store"] = record

    def receipt(data: bytes) -> None:
        if (where / "parts" / part).exists():
            assert len(data) == (where / "parts" / part).stat().st_size, "the ledger's size"
        (where / "parts" / part).write_bytes(data)
        (where / "parts" / ".sha256").mkdir(exist_ok=True)
        digest = hashlib.sha256(data).hexdigest()
        (where / "parts" / ".sha256" / f"{part}.json").write_text(json.dumps({"sha256": digest}))

    receipt((where / "parts" / part).read_bytes())
    return {"root": tmp_path, "source": source}, receipt


def scaled_part(rows: slice, columns: slice) -> bytes:
    """A part of the fixture's covariance, every value doubled: other bytes, and the same size,
    since doubling keeps each value's mantissa."""
    return hail_part(2.0 * (R * np.sqrt(np.outer(VARIANCE, VARIANCE)))[rows, columns])


def test_a_closed_chromosome_from_replaced_part_bytes_is_refused_on_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture, receipt = pinned_by_receipt(tmp_path, "part-0-2")  # s0-s4 enters the radius
    inputs, out = convert_inputs(fixture, tmp_path / "work"), tmp_path / "out.store"

    def interrupted(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("interrupted before the join")

    monkeypatch.setattr(run.StoreWriter, "join", interrupted)
    with pytest.raises(RuntimeError, match="interrupted"):
        convert_panukb(inputs, out)
    monkeypatch.undo()
    assert run._closed(tmp_path / "work" / "1.converted.store") is not None
    receipt(scaled_part(slice(0, 2), slice(4, 6)))
    with pytest.raises(ValueError, match="part-0-2: SHA-256 differs from closed chromosome 1"):
        convert_panukb(inputs, out)
    assert not out.exists()


def test_a_diagonal_replaced_between_planning_and_writing_is_refused_on_resume(
    tmp_path: Path,
) -> None:
    # s5's diagonal (block 2) is read for its QC when the plan is made.
    fixture, receipt = pinned_by_receipt(tmp_path, "part-2-2")
    inputs, out = convert_inputs(fixture, tmp_path / "work"), tmp_path / "out.store"
    plan_conversion(inputs, out)
    saved = json.loads((tmp_path / "work" / "conversion.json").read_text())
    assert saved["chromosomes"]["1"]["losses"]["nonpositive_diagonal"] == 0, "s5 admitted"
    receipt(scaled_part(slice(4, 6), slice(4, 6)))
    with pytest.raises(ValueError, match="part-2-2: SHA-256 [0-9a-f]{64} is not the saved plan's"):
        convert_panukb(inputs, out)
    assert not out.exists() and not list((tmp_path / "work").glob("*.store"))


def test_a_saved_plan_with_a_reversed_repair_pair_is_refused(
    fixture: dict[str, Any], tmp_path: Path
) -> None:
    inputs, out = convert_inputs(fixture, tmp_path / "work"), tmp_path / "out.store"
    plan_conversion(inputs, out)
    path = tmp_path / "work" / "conversion.json"
    saved = json.loads(path.read_text())
    saved["chromosomes"]["1"]["source_pairs"].append([5, 4])
    path.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match=r"repair pair \[5, 4\]"):
        convert_panukb(inputs, out)
    assert not out.exists() and not list((tmp_path / "work").glob("*.store"))
