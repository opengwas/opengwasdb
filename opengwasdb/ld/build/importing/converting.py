"""`opengwasdb ld convert`: a legacy Pan-UKB LD Store converted once to a CPRA Store (#532).

The rows are the importer's: `run._plan` lifts the same source export with the same chain and
Byte Genome, at the donor's radius, so a converted Store is a source import in identity. Then,
before any Store is written, each chromosome is planned (`_planned`): its donor binding is held
to the donor (`donor.bind`); a target-only row is admitted only on a positive finite source
diagonal (`matrix.diagonal_mask`, as an import admits it); the axes are compared
(`convert.compare_axes`); and every pair the donor cannot answer is named for the source, with
the parts it needs. Every such part must be on local disk with a SHA-256 pin it matches
(`verified_parts`): a missing or unpinned part is refused by name, never fetched and never
filled. Each chromosome is then written through `StoreWriter` from the donor's re-signed codes
and the source's correlations (`convert.Recoder`), and the chromosomes are joined, as an import
joins them. The donor is never written; its radius, Near Band and scale are kept, and the
provenance records its digest, each binding's and the parts used (ld-store §7)."""

from __future__ import annotations

import json
import multiprocessing
import shutil
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, cast

import numpy as np
from ogquery.ld.format import Provenance

from opengwasdb.ld.build.importing import run
from opengwasdb.ld.build.importing.convert import Axis, Recoder, Recoding, compare_axes, part_names
from opengwasdb.ld.build.importing.donor import BOUND, Binding, Donor, DonorChromosome, bind
from opengwasdb.ld.build.importing.download import atomic_json
from opengwasdb.ld.build.importing.lift import Lifted
from opengwasdb.ld.build.importing.matrix import IntArray, MatrixSource, diagonal_mask
from opengwasdb.ld.build.record import sha256
from opengwasdb.ld.format import NEAR_BP, Sourced, provenance_sha256
from opengwasdb.ld.store import StoreWriter
from opengwasdb.ld.store.joining import shared_problem, source_problem
from opengwasdb.variants.normalise import chromosome_rank


@dataclass(frozen=True)
class ConvertInputs:
    """A conversion's inputs: the import's own (`importing`: metadata, variants, chain, Byte
    Genome, ledger, work, threads), the donor Store, a directory of `<chrom>.binding.npz`
    (`donor.Binding`), the read-only directories holding verified source parts, and the radius
    the conversion keeps, which must be the donor's. `chromosomes` names the donor chromosomes
    converted; None converts every one."""

    importing: run.ImportInputs
    donor: Path
    bindings: Path
    parts: tuple[Path, ...]
    far_bp: int
    chromosomes: tuple[str, ...] | None = None
    #: Chromosomes written at once, each in its own process; every chromosome is independent.
    workers: int = 1


def convert_panukb(inputs: ConvertInputs, out: Path) -> Provenance:
    """Convert the donor into a new CPRA Store at `out`; refuse, before writing any Store, a
    donor that does not match the import, a binding that does not match the donor, and a
    source part that is not verified on local disk. Restarts at the first unclosed chromosome."""
    start = time.monotonic()
    importing = replace(inputs.importing, far_target_bp=inputs.far_bp)
    with run._owned_work(importing, out):
        donor = Donor(inputs.donor)
        _require_donor(inputs, donor)
        metadata = json.loads(importing.metadata.read_text())
        plan = run._plan(importing, out, metadata)
        _require_chromosomes(inputs, donor, plan)
        matrix = MatrixSource(Path("/nonexistent-parts"), metadata, cache_blocks=8)
        ledger = _ledger(importing)
        conversion = _conversion(inputs, importing, donor, plan, matrix, ledger)
        hashes = _verify(inputs, donor, matrix, ledger, conversion["parts"])
        paths, losses = _closed_chromosomes(inputs, importing, plan, conversion, matrix)
        return _publish(inputs, importing, out, plan, conversion, hashes, paths, losses, start)


# --- refusals before any write -------------------------------------------------------------


def _require_donor(inputs: ConvertInputs, donor: Donor) -> None:
    """The donor is a legacy 0.2.0 GRCh38 Store of this source matrix and chain, at the radius
    asked for, written as an import of Pan-UKB writes (`run._written`); refused otherwise."""
    record = donor.record
    if record.get("format_version") != "0.2.0":
        raise ValueError(
            f"{donor.path}: format {record.get('format_version')}; a conversion's donor is a "
            "legacy 0.2.0 Store, A1-signed (ADR 0111)"
        )
    if record.get("reference_assembly") != "GRCh38":
        raise ValueError(f"{donor.path}: genome {record.get('reference_assembly')}, not GRCh38")
    if record.get("far_bp") != inputs.far_bp:
        raise ValueError(
            f"{donor.path}: radius {record.get('far_bp'):,} bp, not the {inputs.far_bp:,} bp "
            "this conversion keeps"
        )
    expected = run._written(inputs.far_bp, list(donor.spans))
    sides = ("the donor", "the conversion")
    problem = shared_problem(record, expected, sides) or source_problem(record, expected, sides)
    if problem is not None:
        raise ValueError(f"{donor.path}: it disagrees with this conversion on {problem}")
    pins = record["source"]["sha256"]
    for name in ("metadata", "chain"):
        mine = sha256(getattr(inputs.importing, name))
        if pins.get(name) != mine:
            raise ValueError(
                f"{donor.path}: its source {name} is {pins.get(name)}, this conversion's {mine}"
            )


def _require_chromosomes(inputs: ConvertInputs, donor: Donor, plan: dict[str, Any]) -> None:
    wanted = set(inputs.chromosomes or donor.spans)
    if not wanted <= set(donor.spans):
        raise ValueError(f"{donor.path} lacks {sorted(wanted - set(donor.spans))}")
    if set(plan["chromosomes"]) != wanted:
        raise ValueError(
            f"the variant export plans {sorted(plan['chromosomes'])}, the conversion converts "
            f"{sorted(wanted)}"
        )
    for name, chrom in plan["chromosomes"].items():
        if chrom["far_bp"] < inputs.far_bp:
            raise ValueError(
                f"chromosome {name}: the lift reaches {chrom['far_bp']:,} bp, below the "
                f"donor's {inputs.far_bp:,}"
            )


def _ledger(importing: run.ImportInputs) -> dict[str, dict[str, Any]]:
    if importing.ledger is None:
        raise ValueError("a conversion reads parts by the ledger's sizes: give --ledger")
    return {row["name"]: row for row in json.loads(importing.ledger.read_text())}


def verified_parts(
    names: set[str],
    folders: tuple[Path, ...],
    ledger: dict[str, dict[str, Any]],
    pins: dict[str, str],
) -> dict[str, tuple[Path, str]]:
    """Each part's local path and SHA-256, held to every pin it has: the ledger's, the donor's
    historical one (`pins`) and a cache receipt beside it (`.sha256/<name>.json`). A part on no
    local folder, of the wrong size, with no pin, or whose bytes differ from a pin is refused,
    naming it: a conversion never fetches a part and never reads one it cannot verify."""
    found: dict[str, tuple[Path, str]] = {}
    for name in sorted(names):
        path = _local(name, folders, ledger)
        found[name] = (path, _pinned(name, path, pins.get(name), ledger[name].get("sha256")))
    return found


def _local(name: str, folders: tuple[Path, ...], ledger: dict[str, dict[str, Any]]) -> Path:
    """The first folder's copy of `name`, refused unless it is the ledger's size."""
    path = next((folder / name for folder in folders if (folder / name).is_file()), None)
    if path is None:
        raise ValueError(f"{name}: not on local disk in {[str(f) for f in folders]}")
    if name not in ledger or path.stat().st_size != int(ledger[name]["bytes"]):
        raise ValueError(f"{name}: {path} is not the ledger's size")
    return path


def _pinned(name: str, path: Path, *pins: str | None) -> str:
    """`path`'s SHA-256, refused unless it is every pin's: the given ones and its receipt's."""
    known = {pin for pin in (*pins, _receipt(path)) if pin}
    if not known:
        raise ValueError(f"{name}: no SHA-256 pin, so {path} cannot be verified")
    digest = sha256(path)
    if known != {digest}:
        raise ValueError(f"{name}: {path} has SHA-256 {digest}, pinned {sorted(known)}")
    return digest


def _receipt(path: Path) -> str | None:
    receipt = path.parent / ".sha256" / f"{path.name}.json"
    if not receipt.is_file():
        return None
    return cast(str | None, json.loads(receipt.read_text()).get("sha256"))


def _verify(
    inputs: ConvertInputs,
    donor: Donor,
    matrix: MatrixSource,
    ledger: dict[str, dict[str, Any]],
    names: list[str],
) -> dict[str, str]:
    """Verify `names` and point the source at them; return their digests."""
    found = verified_parts(set(names), inputs.parts, ledger, donor.record["source"]["sha256"])
    matrix.paths.update({name: path for name, (path, _) in found.items()})
    return {name: digest for name, (_, digest) in found.items()}


# --- the plan ------------------------------------------------------------------------------


def _conversion(
    inputs: ConvertInputs,
    importing: run.ImportInputs,
    donor: Donor,
    plan: dict[str, Any],
    matrix: MatrixSource,
    ledger: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Each chromosome's plan, saved as `work/conversion.json`, reused when its identity —
    the import's, the donor's and each binding's — is unchanged."""
    identity = {
        "import": plan["identity"],
        "donor": {"path": str(donor.path.resolve()), "provenance_sha256": _donor_digest(donor)},
        "bindings": {name: sha256(_binding_path(inputs, name)) for name in plan["chromosomes"]},
        "far_bp": inputs.far_bp,
    }
    path = importing.work / "conversion.json"
    if path.exists():
        saved = cast(dict[str, Any], json.loads(path.read_text()))
        if saved["identity"] != identity:
            raise ValueError("conversion work directory pins different inputs; use a new --work")
        return saved
    chromosomes = {
        name: _planned(inputs, importing, donor, name, matrix, ledger)
        for name in sorted(plan["chromosomes"], key=chromosome_rank)
    }
    parts = sorted({part for chrom in chromosomes.values() for part in chrom["parts"]})
    conversion = {"identity": identity, "chromosomes": chromosomes, "parts": parts}
    atomic_json(path, conversion)
    return conversion


def _donor_digest(donor: Donor) -> str:
    return provenance_sha256(donor.record)


def _binding_path(inputs: ConvertInputs, name: str) -> Path:
    return inputs.bindings / f"{name}.binding.npz"


def _planned(
    inputs: ConvertInputs,
    importing: run.ImportInputs,
    donor: Donor,
    name: str,
    matrix: MatrixSource,
    ledger: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """One chromosome: admit target-only rows on their diagonals, compare the axes, resolve
    each Far Pair entering the Near Band against the donor, and name the parts needed."""
    chromosome = donor.chromosome(name)
    binding = Binding.load(_binding_path(inputs, name))
    table = run.load_lifted(importing.work / f"{name}.lifted.npz")
    donor_row, _ = bind(chromosome, binding, table)
    keep, losses = _admitted(inputs, donor, table, donor_row, matrix, ledger)
    table = table.select(keep)
    run._save(importing.work / f"{name}.converted.npz", table)
    donor_row, sign = bind(chromosome, binding, table)
    compared = compare_axes(
        Axis(binding.source_row, binding.position),
        Axis(table.index, table.variants.position),
        near_bp=NEAR_BP,
        far_bp=inputs.far_bp,
        block_size=matrix.size,
    )
    planned = _source_pairs(chromosome, compared.crossings, donor_row)
    blocks = compared.blocks["source_only"] | _pair_blocks(table.index // matrix.size, planned)
    names, unallocated = part_names(matrix.parts, blocks)
    if unallocated:
        raise ValueError(f"chromosome {name}: needs unallocated source blocks {unallocated[:5]}")
    return {
        "rows": {
            "target": len(table),
            "shared": compared.shared,
            "target_only": len(compared.target_only),
            "donor_only": compared.donor_only,
            "a1_to_alt_flips": int(np.count_nonzero(sign < 0)),
        },
        "crossing_pairs": {key: len(pairs) for key, pairs in compared.crossings.items()},
        "source_pairs": planned.tolist(),
        "losses": losses,
        "parts": sorted(names),
    }


def _admitted(
    inputs: ConvertInputs,
    donor: Donor,
    table: Lifted,
    donor_row: IntArray,
    matrix: MatrixSource,
    ledger: dict[str, dict[str, Any]],
) -> tuple[np.ndarray, dict[str, int]]:
    """Shared rows passed the donor's own diagonal QC; a target-only row is admitted only on a
    positive finite source diagonal, read from a verified part, as an import admits it."""
    keep = np.ones(len(table), dtype=bool)
    only = np.flatnonzero(donor_row < 0)
    if not len(only):
        return keep, {"nonfinite_diagonal": 0, "nonpositive_diagonal": 0}
    blocks = {(int(b), int(b)) for b in np.unique(table.index[only] // matrix.size)}
    names, unallocated = part_names(matrix.parts, blocks)
    if unallocated:
        raise ValueError(f"target-only rows need unallocated diagonal blocks {unallocated}")
    _verify(inputs, donor, matrix, ledger, sorted(names))
    admitted, losses = diagonal_mask(matrix.diagonals(table.index[only]))
    keep[only] = admitted
    return keep, losses


def _source_pairs(
    chromosome: DonorChromosome, crossings: dict[str, IntArray], donor_row: IntArray
) -> IntArray:
    """The shared pairs the source must supply: every pair entering far_bp from outside it,
    and every Far Pair entering the Near Band that the donor holds as a Bound (no code)."""
    entering = crossings["old_far_target_near"]
    a, b = donor_row[entering[:, 0]], donor_row[entering[:, 1]]
    answered = chromosome.codes(np.minimum(a, b), np.maximum(a, b))
    pairs = np.concatenate(
        [crossings["old_outside_target_inside"], entering[answered.kind == BOUND]]
    )
    order = np.lexsort((pairs[:, 1], pairs[:, 0]))
    result: IntArray = pairs[order]
    return result


def _pair_blocks(blocks: IntArray, pairs: IntArray) -> set[tuple[int, int]]:
    found: set[tuple[int, int]] = set()
    for i, j in pairs:
        a, b = sorted((int(blocks[i]), int(blocks[j])))
        found.update({(a, b), (a, a), (b, b)})
    return found


# --- writing -------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Job:
    """One chromosome to write, as a worker process receives it: plain values, so the donor
    and the source are reopened there, the source's parts by their verified paths."""

    inputs: ConvertInputs
    importing: run.ImportInputs
    name: str
    plan: dict[str, Any]
    conversion: dict[str, Any]
    paths: dict[str, Path]
    destination: Path


def _closed_chromosomes(
    inputs: ConvertInputs,
    importing: run.ImportInputs,
    plan: dict[str, Any],
    conversion: dict[str, Any],
    matrix: MatrixSource,
) -> tuple[list[Path], Counter[str]]:
    """Write each unclosed chromosome, on `inputs.workers` processes, and return every
    chromosome's Store in rank order with the losses of all of them. A closed one is reused."""
    names = sorted(plan["chromosomes"], key=chromosome_rank)
    paths = [importing.work / f"{name}.converted.store" for name in names]
    jobs = []
    for name, destination in zip(names, paths, strict=True):
        if run._closed(destination) is None:
            if destination.exists():
                shutil.rmtree(destination)
            jobs.append(_Job(inputs, importing, name, plan, conversion, matrix.paths, destination))
    _run(jobs, inputs.workers)
    losses: Counter[str] = Counter()
    for name in names:
        losses.update(plan["chromosomes"][name]["losses"])
        losses.update(conversion["chromosomes"][name]["losses"])
    return paths, losses


def _run(jobs: list[_Job], workers: int) -> None:
    """Each job in this process, or on up to `workers` spawned ones (never forked: a forked
    zarr reader pool can hang)."""
    if workers > 1 and len(jobs) > 1:
        spawn = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(min(workers, len(jobs)), mp_context=spawn) as pool:
            list(pool.map(_write, jobs))
        return
    for job in jobs:
        _write(job)


def _write(job: _Job) -> Provenance:
    inputs, importing, name = job.inputs, job.importing, job.name
    chromosome = Donor(inputs.donor).chromosome(name)
    table = run.load_lifted(importing.work / f"{name}.converted.npz")
    donor_row, sign = bind(chromosome, Binding.load(_binding_path(inputs, name)), table)
    planned = np.asarray(job.conversion["chromosomes"][name]["source_pairs"], dtype=np.int64)
    matrix = MatrixSource(
        Path("/nonexistent-parts"), json.loads(importing.metadata.read_text()), cache_blocks=8
    )
    matrix.paths.update(job.paths)
    recoder = Recoder(
        Recoding(
            table.variants.position,
            table.index,
            donor_row,
            sign,
            chromosome,
            matrix,
            planned.reshape(-1, 2),
            run.PANUKB_SCALE,
            inputs.far_bp,
        )
    )
    writer = run.write_rows(job.destination, table, inputs.far_bp, importing.threads, recoder.block)
    sourced = _sourced(inputs, importing, job.plan, job.conversion, {}, Counter(), 0.0)
    return writer.finish(sourced, threads=importing.threads)


def _sourced(
    inputs: ConvertInputs,
    importing: run.ImportInputs,
    plan: dict[str, Any],
    conversion: dict[str, Any],
    hashes: dict[str, str],
    losses: Counter[str],
    elapsed: float,
) -> Sourced:
    """The import's provenance for these rows, with what the conversion adds: the donor it was
    converted from, each binding, what each chromosome reused and repaired, and the parts read
    (ld-store §7, a converted Store)."""
    sourced = run._sourced(importing, plan, hashes, dict(losses), elapsed)
    description = json.loads(sourced["source"]["description"])
    description["transformation"] += (
        "; converted from a legacy A1-signed Store: each shared pair's stored code multiplied "
        "by s_i × s_j (s = −1 where A1 was REF), every other pair from the source"
    )
    description["converted_from"] = {
        "path": str(inputs.donor.resolve()),
        "provenance_sha256": conversion["identity"]["donor"]["provenance_sha256"],
        "format_version": "0.2.0",
        "far_bp": inputs.far_bp,
        "bindings_sha256": conversion["identity"]["bindings"],
    }
    description["conversion"] = {
        name: {k: v for k, v in chrom.items() if k != "source_pairs"}
        for name, chrom in conversion["chromosomes"].items()
    }
    sourced["source"]["description"] = json.dumps(description, sort_keys=True)
    sourced["source"]["sha256"] = {
        **sourced["source"]["sha256"],
        "converted_from": conversion["identity"]["donor"]["provenance_sha256"],
    }
    return sourced


def _publish(
    inputs: ConvertInputs,
    importing: run.ImportInputs,
    out: Path,
    plan: dict[str, Any],
    conversion: dict[str, Any],
    hashes: dict[str, str],
    paths: list[Path],
    losses: Counter[str],
    start: float,
) -> Provenance:
    assembled = importing.work / "assembled.store"
    if assembled.exists():
        shutil.rmtree(assembled)
    sourced = _sourced(
        inputs, importing, plan, conversion, hashes, losses, time.monotonic() - start
    )
    made = StoreWriter.join(assembled, paths, sourced, threads=importing.threads)
    out.parent.mkdir(parents=True, exist_ok=True)
    assembled.rename(out)
    return made
