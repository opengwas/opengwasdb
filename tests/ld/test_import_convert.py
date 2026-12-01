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
from ogquery.genome import write_byte_genome
from ogquery.ld.store import StoreReader, Variants

from opengwasdb.ld.build.importing import run
from opengwasdb.ld.build.importing.converting import (
    ConvertInputs,
    convert_panukb,
    verified_parts,
)
from opengwasdb.ld.build.importing.matrix import correlation
from opengwasdb.ld.build.importing.run import ImportInputs, import_panukb, plan_panukb
from opengwasdb.ld.format import NEAR_BP, REncoding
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
    where: Path, variance: np.ndarray = VARIANCE, chromosomes: tuple[str, ...] = ("1",)
) -> dict[str, Any]:
    """The source BlockMatrix, ledger, export, chain and Byte Genome; their paths. Each
    chromosome holds the six rows again, source rows 6c…6c + 5, blocks 3c…3c + 2; only blocks
    within one chromosome are allocated, as Pan-UKB's are."""
    where.mkdir(parents=True, exist_ok=True)
    parts = where / "parts"
    parts.mkdir()
    covariance = R * np.sqrt(np.outer(variance, variance))
    each = (len(R) + BLOCK - 1) // BLOCK
    n = each * len(chromosomes)
    names, filtered, ledger = [], [], []
    for row in range(n):
        for col in range(row, (row // each + 1) * each):
            name = f"part-{row}-{col}"
            r, c = row % each, col % each
            block = covariance[r * BLOCK : (r + 1) * BLOCK, c * BLOCK : (c + 1) * BLOCK]
            (parts / name).write_bytes(hail_part(block))
            data = (parts / name).read_bytes()
            names.append(name)
            filtered.append(row + col * n)
            ledger.append(
                {"name": name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
            )
    rows = len(R) * len(chromosomes)
    metadata = {"blockSize": BLOCK, "nRows": rows, "nCols": rows}
    metadata.update({"maybeFiltered": filtered, "partFiles": names})
    (where / "metadata.json").write_text(json.dumps(metadata))
    (where / "ledger.json").write_text(json.dumps(ledger))
    lines = [
        f'{chrom}:{p}\t["{ref}", "{alt}"]\t{af}\t{k * len(SOURCE) + i}'
        for k, chrom in enumerate(chromosomes)
        for i, (_, p, ref, alt, af) in enumerate(SOURCE)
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
    bases = bytearray(b"G" * length)
    bases[9] = ord("C")
    bases[99:102] = b"AAA"
    bases[3_000_010] = ord("A")
    bases[8_000_010] = ord("A")
    genome = write_byte_genome(
        where / "genome.bytes",
        [(c, [bases.decode()]) for c in chromosomes],
        assembly="GRCh38",
        provenance={"test": "convert"},
    )
    return {
        "where": where,
        "genome": genome,
        "ledger": ledger,
        "variance": variance,
        "chromosomes": chromosomes,
    }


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


def write_donor(source: dict[str, Any], out: Path, bindings: Path) -> None:
    """The legacy import of the five rows of each chromosome: sorted ALIDs at GRCh37
    positions, r for A1."""
    chromosomes = source["chromosomes"]
    identities = [
        sorted_identity(c, p, ref, alt) for c, p, ref, alt, _ in (SOURCE[i] for i in LEGACY)
    ]
    sign = np.array([1 if row.a1_is_alt else -1 for row in identities])
    af = np.array([SOURCE[i][4] for i in LEGACY])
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
    with pytest.raises(ValueError, match="A1 frequency differs from the donor's at donor row 1"):
        convert_panukb(convert_inputs(fixture, work, bindings=bindings), out)
    assert not out.exists() and not list(work.glob("*.store"))


def test_a_part_without_a_pin_or_with_other_bytes_is_refused(tmp_path: Path) -> None:
    (tmp_path / "part-a").write_bytes(b"abc")
    ledger = {"part-a": {"name": "part-a", "bytes": 3}}
    with pytest.raises(ValueError, match="part-a: no SHA-256 pin"):
        verified_parts({"part-a"}, (tmp_path,), ledger, {})
    with pytest.raises(ValueError, match="part-a: .* has SHA-256"):
        verified_parts({"part-a"}, (tmp_path,), ledger, {"part-a": "0" * 64})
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


def test_the_command_line_converts_as_the_function_does(
    fixture: dict[str, Any], stores: tuple[Path, Path], tmp_path: Path
) -> None:
    from opengwasdb.ld.cli import main

    where, root = fixture["source"]["where"], fixture["root"]
    out = tmp_path / "cli.store"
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
        "--work",
        str(tmp_path / "work"),
        "--ledger",
        str(where / "ledger.json"),
        "--parts",
        str(tmp_path / "empty"),
        "--parts",
        str(where / "parts"),
        "--workers",
        "1",
    ]
    (tmp_path / "empty").mkdir()
    assert main(args) == 0
    assert files(out) == files(stores[0])


def test_chromosomes_written_on_worker_processes_are_the_import(tmp_path: Path) -> None:
    source = write_source(tmp_path / "source", chromosomes=("1", "2"))
    write_donor(source, tmp_path / "donor.store", tmp_path / "bindings")
    converted, imported = converted_and_imported({"root": tmp_path, "source": source}, workers=2)
    with StoreReader.open(converted) as reader:
        assert reader.provenance["n_variants"] == 12
    assert files(converted) == files(imported)
