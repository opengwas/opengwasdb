"""`opengwasdb ld convert-legacy`: a legacy Pan-UKB LD Store converted once to a CPRA Store (#532).

The rows are the importer's: `run._plan` lifts the same source export with the same chain and
Byte Genome, at the donor's radius, so a converted Store is a source import in identity; the
Byte Genome must be the one the comparison pinned, by its sequence digest. Then, before any Store
is written, each chromosome is planned (`_planned`): its donor binding is held to the donor and
each shared row's sign is established from the donor's alleles (`donor.bind`); a target-only
row is admitted only on a positive finite source diagonal (`matrix.diagonal_mask`, as an
import admits it); the axes are compared
(`convert.compare_axes`); and every pair the donor cannot answer is named for the source, with
the parts it needs. Every such part must be on local disk with a SHA-256 pin it matches
(`verified_parts`): a missing or unpinned part is refused by name, never fetched and never
filled. Each chromosome is then written through `StoreWriter` from the donor's re-signed codes
and the source's correlations (`convert.Recoder`), and the chromosomes are joined, as an import
joins them. The donor is never written; its radius, Near Band and scale are kept, and the
provenance records its digest, each binding's and every part read, a diagonal read for a row
QC then drops included (ld-store §7). A rerun reuses a closed chromosome only if the parts it
records are the ones verified now, as an import's rerun does (`run._closed_chromosome`)."""

from __future__ import annotations

import hashlib
import json
import multiprocessing
import pickle
import shutil
import sys
import time
import traceback
from collections import Counter
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Final, cast

import numpy as np
from ogquery.genome import ByteGenome
from ogquery.ld.format import Provenance

from opengwasdb.ld.build import open_genome
from opengwasdb.ld.build.importing import run
from opengwasdb.ld.build.importing.convert import (
    Axis,
    Recoder,
    Recoding,
    compare_axes,
    pair_blocks,
    part_names,
    repair_pairs,
)
from opengwasdb.ld.build.importing.donor import (
    BOUND,
    Binding,
    Donor,
    DonorChromosome,
    bind,
)
from opengwasdb.ld.build.importing.download import atomic_json, verified_bytes
from opengwasdb.ld.build.importing.lift import Lifted
from opengwasdb.ld.build.importing.matrix import IntArray, MatrixSource, diagonal_mask
from opengwasdb.ld.build.record import sha256
from opengwasdb.ld.format import NEAR_BP, Sourced, provenance_sha256
from opengwasdb.ld.store.joining import shared_problem, source_problem
from opengwasdb.variants.normalise import chromosome_rank

#: The owner's ruling that a conversion keeps the donor's rows alone (2 December 2026, #532):
#: a row only the source holds is excluded, by `ConvertInputs.donor_rows_only`, and recorded.
DONOR_ROWS_ONLY_RULING: Final = "2026-12-02"


@dataclass(frozen=True)
class ConvertInputs:
    """A conversion's inputs: the import's own (`importing`: metadata, variants, chain, Byte
    Genome, ledger, work, threads), the donor Store, a directory of `<chrom>.binding.npz`
    (`donor.Binding`), the read-only directories holding verified source parts, and the radius
    the conversion keeps, which must be the donor's. `genome_digest` is the Byte Genome's
    sequence digest the comparison pinned: another GRCh38 sequence is refused. `chromosomes`
    names the donor chromosomes converted; None converts every one."""

    importing: run.ImportInputs
    donor: Path
    bindings: Path
    parts: tuple[Path, ...]
    far_bp: int
    genome_digest: str
    chromosomes: tuple[str, ...] | None = None
    #: Chromosomes written at once, each in its own process; every chromosome is independent.
    workers: int = 1
    #: Keep only the rows the donor holds: a row only the source holds is excluded, and
    #: recorded, never read (owner ruling, 2 December 2026; `DONOR_ROWS_ONLY_RULING`).
    donor_rows_only: bool = False


def convert_panukb(inputs: ConvertInputs, out: Path) -> Provenance:
    """Convert the donor into a new CPRA Store at `out`; refuse, before writing any Store, a
    donor that does not match the import, a binding that does not match the donor, and a
    source part that is not verified on local disk. Restarts at the first unclosed chromosome."""
    start = time.monotonic()
    importing = replace(inputs.importing, far_target_bp=inputs.far_bp)
    with run._owned_work(importing, out):
        donor = Donor(inputs.donor)
        plan, conversion, matrix = _planned_conversion(inputs, importing, out, donor)
        hashes = _verify(inputs, donor, matrix, _ledger(importing), conversion["parts"])
        paths, losses = _closed_chromosomes(inputs, importing, plan, conversion, matrix, hashes)
        sourced = _sourced(
            inputs, importing, plan, conversion, hashes, losses, time.monotonic() - start
        )
        return run.assembled(importing.work, out, paths, sourced, importing.threads)


def plan_conversion(inputs: ConvertInputs, out: Path) -> dict[str, Any]:
    """The conversion's plan alone: `work/conversion.json`, every refusal before it, and the
    diagonal QC of target-only rows, whose parts must already be verified on local disk. It
    names every part the conversion reads and those on no local folder (`missing`): what a
    staged fetch fetches next. `out` is never created; the same command without it resumes
    from the plan."""
    importing = replace(inputs.importing, far_target_bp=inputs.far_bp)
    with run._owned_work(importing, out):
        _, conversion, _ = _planned_conversion(inputs, importing, out, Donor(inputs.donor))
    missing = [
        part
        for part in conversion["parts"]
        if not any((folder / part).is_file() for folder in inputs.parts)
    ]
    return {
        "conversion": str(importing.work / "conversion.json"),
        "parts": len(conversion["parts"]),
        "missing": missing,
    }


def _planned_conversion(
    inputs: ConvertInputs, importing: run.ImportInputs, out: Path, donor: Donor
) -> tuple[dict[str, Any], dict[str, Any], MatrixSource]:
    """The import's plan at the donor's radius and the conversion's, after every refusal that
    precedes them, and the source they read."""
    _require_donor(inputs, donor)
    metadata = json.loads(importing.metadata.read_text())
    matrix = MatrixSource(Path("/nonexistent-parts"), metadata, cache_blocks=8)
    with open_genome(importing.byte_genome) as genome:
        _require_genome(inputs, genome)
        plan = run._plan(importing, out, metadata)
        _require_chromosomes(inputs, donor, plan)
        return plan, _conversion(inputs, importing, donor, plan, matrix, genome), matrix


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


def _require_genome(inputs: ConvertInputs, genome: ByteGenome) -> None:
    """The Byte Genome is the sequence the comparison pinned (ADR 0108 §3): its assembly name
    and sidecar alone do not make it so."""
    digest = genome.digest()
    if digest != inputs.genome_digest:
        raise ValueError(
            f"{inputs.importing.byte_genome}: Byte Genome sequence digest {digest}, not the "
            f"pinned {inputs.genome_digest}"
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
        path, row = _local(name, folders, ledger), ledger[name]
        found[name] = (
            path,
            _pinned(name, path, int(row["bytes"]), pins.get(name), row.get("sha256")),
        )
    return found


def _local(name: str, folders: tuple[Path, ...], ledger: dict[str, dict[str, Any]]) -> Path:
    """The first folder's copy of `name`, refused if no folder or no ledger row holds it."""
    path = next((folder / name for folder in folders if (folder / name).is_file()), None)
    if path is None:
        raise ValueError(f"{name}: not on local disk in {[str(f) for f in folders]}")
    if name not in ledger:
        raise ValueError(f"{name}: {path} is not in the ledger")
    return path


def _pinned(name: str, path: Path, size: int, *pins: str | None) -> str:
    """`path`'s SHA-256, refused unless it has a pin, is the ledger's `size` and is every pin's:
    the given ones and its receipt's (`download.verified_bytes`, as `Parts` verifies a part)."""
    known = {pin for pin in (*pins, _receipt(path)) if pin}
    if not known:
        raise ValueError(f"{name}: no SHA-256 pin, so {path} cannot be verified")
    return verified_bytes(path, size, known)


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
    genome: ByteGenome,
) -> dict[str, Any]:
    """Each chromosome's plan, saved as `work/conversion.json`, reused when its identity —
    the import's, the donor's and each binding's — is unchanged."""
    identity = {
        "import": plan["identity"],
        "donor": {
            "path": str(donor.path.resolve()),
            "provenance_sha256": provenance_sha256(donor.record),
        },
        "bindings": {name: sha256(_binding_path(inputs, name)) for name in plan["chromosomes"]},
        "far_bp": inputs.far_bp,
    }
    if inputs.donor_rows_only:
        identity["donor_rows_only"] = {"ruling": DONOR_ROWS_ONLY_RULING}
    path = importing.work / "conversion.json"
    planning = _Planning(inputs, importing, donor, matrix, _ledger(importing), genome)
    if path.exists():
        saved = cast(dict[str, Any], json.loads(path.read_text()))
        if saved["identity"] != identity:
            raise ValueError("conversion work directory pins different inputs; use a new --work")
        _require_saved(planning, saved)
        return saved
    chromosomes = {
        name: _planned(planning, name) for name in sorted(plan["chromosomes"], key=chromosome_rank)
    }
    parts = sorted({part for chrom in chromosomes.values() for part in chrom["parts"]})
    conversion = {"identity": identity, "chromosomes": chromosomes, "parts": parts}
    atomic_json(path, conversion)
    return conversion


def _require_saved(planning: _Planning, saved: dict[str, Any]) -> None:
    """A saved plan is reused only as it was made: each diagonal its QC read is verified again
    and must be the bytes it read then, and each repair pair is a pair of its rows. A part
    replaced since, its receipt with it, is refused by name, never re-read under the old plan."""
    for name, chromosome in saved["chromosomes"].items():
        read = chromosome["diagonal_sha256"]
        now = _verify(
            planning.inputs, planning.donor, planning.matrix, planning.ledger, sorted(read)
        )
        for part, digest in sorted(read.items()):
            if now[part] != digest:
                raise ValueError(
                    f"{part}: SHA-256 {now[part]} is not the saved plan's {digest}, which "
                    f"chromosome {name}'s diagonal QC read: use a new --work"
                )
        repair_pairs(name, chromosome["source_pairs"], chromosome["rows"]["target"])


def _binding_path(inputs: ConvertInputs, name: str) -> Path:
    return inputs.bindings / f"{name}.binding.npz"


@dataclass(frozen=True)
class _Planning:
    """What planning a chromosome reads: the inputs, the donor, the source and its ledger, and
    the Byte Genome every shared row's sign is established on."""

    inputs: ConvertInputs
    importing: run.ImportInputs
    donor: Donor
    matrix: MatrixSource
    ledger: dict[str, dict[str, Any]]
    genome: ByteGenome


def _planned(planning: _Planning, name: str) -> dict[str, Any]:
    """One chromosome: bind it and sign its shared rows, admit target-only rows on their
    diagonals, compare the axes, resolve each Far Pair entering the Near Band against the donor,
    and name every part read, the diagonals of rows QC drops included."""
    inputs, work, matrix = planning.inputs, planning.importing.work, planning.matrix
    chromosome = planning.donor.chromosome(name)
    binding = Binding.load(_binding_path(inputs, name))
    table = run.load_lifted(work / f"{name}.lifted.npz")
    donor_row, sign = bind(chromosome, binding, table, planning.genome)
    excluded = None
    if inputs.donor_rows_only:
        held = donor_row >= 0
        excluded = table.variants.cpra[~held].tolist()
        table, donor_row, sign = table.select(held), donor_row[held], sign[held]
    keep, losses, diagonals = _admitted(planning, table, donor_row)
    table, donor_row, sign = table.select(keep), donor_row[keep], sign[keep]
    run._save(work / f"{name}.converted.npz", table)
    np.savez(work / f"{name}.bound.npz", donor_row=donor_row, sign=sign)
    compared = compare_axes(
        Axis(binding.source_row, binding.position),
        Axis(table.index, table.variants.position),
        near_bp=NEAR_BP,
        far_bp=inputs.far_bp,
        block_size=matrix.size,
    )
    planned = source_pairs(chromosome, compared.crossings, donor_row)
    blocks = compared.blocks["source_only"] | pair_blocks(table.index // matrix.size, planned)
    names, unallocated = part_names(matrix.parts, blocks)
    if unallocated:
        raise ValueError(f"chromosome {name}: needs unallocated source blocks {unallocated[:5]}")
    planned_chromosome = {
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
        "diagonal_sha256": diagonals,
        "parts": sorted(names | set(diagonals)),
    }
    if excluded is not None:
        planned_chromosome.update(_excluded(excluded))
        losses["source_only_excluded"] = len(excluded)
    return planned_chromosome


def _excluded(cpras: list[str]) -> dict[str, Any]:
    """The rows only the source holds, excluded by `donor_rows_only`: their CPRAs, which the plan
    keeps and the provenance does not, and their count and digest, which it records."""
    return {
        "source_only_cpras": cpras,
        "source_only_excluded": {"rows": len(cpras), "cpra_sha256": _lines_sha256(cpras)},
    }


def _lines_sha256(lines: list[str]) -> str:
    """The SHA-256 of `lines`, one per line, each ended by a newline."""
    return hashlib.sha256("".join(f"{line}\n" for line in lines).encode()).hexdigest()


def _admitted(
    planning: _Planning, table: Lifted, donor_row: IntArray
) -> tuple[np.ndarray, dict[str, int], dict[str, str]]:
    """Shared rows passed the donor's own diagonal QC; a target-only row is admitted only on a
    positive finite source diagonal, read from a verified part, as an import admits it. Returns
    the rows kept, the losses, and each part read with its SHA-256, whether or not its rows
    are kept: the plan records them, and a resume holds the parts to them (`_require_saved`)."""
    keep = np.ones(len(table), dtype=bool)
    only = np.flatnonzero(donor_row < 0)
    if not len(only):
        return keep, {"nonfinite_diagonal": 0, "nonpositive_diagonal": 0}, {}
    matrix = planning.matrix
    blocks = {(int(b), int(b)) for b in np.unique(table.index[only] // matrix.size)}
    names, unallocated = part_names(matrix.parts, blocks)
    if unallocated:
        raise ValueError(f"target-only rows need unallocated diagonal blocks {unallocated}")
    read = _verify(planning.inputs, planning.donor, matrix, planning.ledger, sorted(names))
    admitted, losses = diagonal_mask(matrix.diagonals(table.index[only]))
    keep[only] = admitted
    return keep, losses, read


def source_pairs(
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


# --- writing -------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Job:
    """One chromosome to write, as a worker process receives it: plain values, so the donor
    and the source are reopened there, the source's parts by their verified paths, and the
    chromosome's parts' digests, which its provenance records."""

    inputs: ConvertInputs
    importing: run.ImportInputs
    name: str
    plan: dict[str, Any]
    conversion: dict[str, Any]
    paths: dict[str, Path]
    hashes: dict[str, str]
    destination: Path


def _closed_chromosomes(
    inputs: ConvertInputs,
    importing: run.ImportInputs,
    plan: dict[str, Any],
    conversion: dict[str, Any],
    matrix: MatrixSource,
    hashes: dict[str, str],
) -> tuple[list[Path], Counter[str]]:
    """Write each unclosed chromosome, on `inputs.workers` processes, and return every
    chromosome's Store in rank order with the losses of all of them. A closed one is reused
    only if it records the donor and the very parts verified now (`_require_closed`)."""
    names = sorted(plan["chromosomes"], key=chromosome_rank)
    paths = [importing.work / f"{name}.converted.store" for name in names]
    jobs = []
    for name, destination in zip(names, paths, strict=True):
        own = {part: hashes[part] for part in conversion["chromosomes"][name]["parts"]}
        closed = run._closed(destination)
        if closed is not None:
            _require_closed(name, closed, own, conversion)
            continue
        if destination.exists():
            shutil.rmtree(destination)
        jobs.append(_Job(inputs, importing, name, plan, conversion, matrix.paths, own, destination))
    _run(jobs, inputs.workers)
    losses: Counter[str] = Counter()
    for name in names:
        losses.update(_losses(plan, conversion, name))
    return paths, losses


def _require_closed(
    name: str, closed: Provenance, hashes: dict[str, str], conversion: dict[str, Any]
) -> None:
    """A closed chromosome records the donor and every part's SHA-256 as verified now; one
    written from other bytes is refused, never relabelled (`run._closed_chromosome`)."""
    recorded = closed["source"]["sha256"]
    donor = conversion["identity"]["donor"]["provenance_sha256"]
    if recorded.get("converted_from") != donor:
        raise ValueError(f"chromosome {name}: closed from another donor than {donor}")
    for part, digest in hashes.items():
        if recorded.get(part) != digest:
            raise ValueError(f"{part}: SHA-256 differs from closed chromosome {name}")


def _losses(plan: dict[str, Any], conversion: dict[str, Any], name: str) -> Counter[str]:
    """One chromosome's losses, the lift's and diagonal QC's, zero counts kept."""
    losses = Counter(plan["chromosomes"][name]["losses"])
    losses.update(conversion["chromosomes"][name]["losses"])
    return losses


def _run(jobs: list[_Job], workers: int) -> None:
    """Each job in this process, or on up to `workers` spawned ones (never forked: a forked
    zarr reader pool can hang). A chromosome that fails is named, with its error whole
    (`_crossable`). Once one fails no other is started; those running are let close, so a
    resume reuses them, and the first failure is raised when they have."""
    if workers <= 1 or len(jobs) <= 1:
        for job in jobs:
            _named(job.name, _write, job)
        return
    spawn = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(min(workers, len(jobs)), mp_context=spawn) as pool:
        running = {pool.submit(_write_crossing, job): job.name for job in jobs}
        failed = [error for error in _failures(running) if error is not None]
    _raise_first(failed)


def _raise_first(failed: list[Exception]) -> None:
    """The first failure, noting every later one, if any chromosome failed."""
    if not failed:
        return
    for later in failed[1:]:
        failed[0].add_note(f"and {later.__notes__[-1]}: {later}")
    raise failed[0]


def _failures(running: dict[Future[Provenance], str]) -> Iterator[Exception | None]:
    """Each job's error as it ends, named, or None; at the first, every job not started is
    cancelled, and it is told on stderr at once, as the others may run for hours."""
    for done in as_completed(running):
        error = None if done.cancelled() else done.exception()
        if error is None:
            yield None
            continue
        assert isinstance(error, Exception)
        error.add_note(f"chromosome {running[done]} failed on its worker")
        print(f"chromosome {running[done]} failed: {error}", file=sys.stderr, flush=True)
        for future in running:
            future.cancel()
        yield error


def _named(name: str, write: Callable[[_Job], Provenance], job: _Job) -> Provenance:
    try:
        return write(job)
    except Exception as error:
        error.add_note(f"chromosome {name} failed")
        raise


def _write_crossing(job: _Job) -> Provenance:
    """`_write` on a worker, its error made to cross to the parent whole."""
    try:
        return _write(job)
    except Exception as error:
        raise _crossable(error) from None


def _crossable(error: Exception) -> Exception:
    """`error` if it survives a pickle round trip, as a worker's error must reach the parent;
    otherwise a RuntimeError holding its type, message and traceback. An error that cannot be
    rebuilt breaks the pool and is lost (`BrokenProcessPool`), as the 3 December run lost a
    chromosome's `ValidationFailed` (#532)."""
    try:
        crossed = pickle.loads(pickle.dumps(error))
    except Exception:  # any failure to rebuild is the one guarded
        crossed = None
    if type(crossed) is type(error) and str(crossed) == str(error):
        return error
    told = "".join(traceback.format_exception(error))
    return RuntimeError(f"{type(error).__qualname__}: {error}\n{told}")


def _write(job: _Job) -> Provenance:
    inputs, importing, name = job.inputs, job.importing, job.name
    chromosome = Donor(inputs.donor).chromosome(name)
    table = run.load_lifted(importing.work / f"{name}.converted.npz")
    with np.load(importing.work / f"{name}.bound.npz") as bound:
        donor_row, sign = bound["donor_row"], bound["sign"]
    planned = repair_pairs(name, job.conversion["chromosomes"][name]["source_pairs"], len(table))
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
            planned,
            run.PANUKB_SCALE,
            inputs.far_bp,
        )
    )
    writer = run.write_rows(job.destination, table, inputs.far_bp, importing.threads, recoder.block)
    losses = _losses(job.plan, job.conversion, name)
    sourced = _sourced(inputs, importing, job.plan, job.conversion, job.hashes, losses, 0.0)
    return writer.finish(run.chromosome_sourced(sourced, name), threads=importing.threads)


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
        "by s_i × s_j (s = −1 where A1 was REF, from the donor's alleles), every other pair "
        "from the source"
    )
    description["converted_from"] = {
        "path": str(inputs.donor.resolve()),
        "provenance_sha256": conversion["identity"]["donor"]["provenance_sha256"],
        "format_version": "0.2.0",
        "far_bp": inputs.far_bp,
        "bindings_sha256": conversion["identity"]["bindings"],
    }
    description["conversion"] = {
        name: {k: v for k, v in chrom.items() if k not in _PLAN_ONLY}
        for name, chrom in conversion["chromosomes"].items()
    }
    if "donor_rows_only" in conversion["identity"]:
        description["donor_rows_only"] = _donor_rows_only(conversion)
    sourced["source"]["description"] = json.dumps(description, sort_keys=True)
    sourced["source"]["sha256"] = {
        **sourced["source"]["sha256"],
        "converted_from": conversion["identity"]["donor"]["provenance_sha256"],
    }
    return sourced


#: What a chromosome's plan holds and its provenance does not: the pairs repaired and the CPRAs
#: of the rows excluded, which the provenance records by count and digest.
_PLAN_ONLY: Final = ("source_pairs", "source_only_cpras")


def _donor_rows_only(conversion: dict[str, Any]) -> dict[str, Any]:
    """The choice to keep the donor's rows alone, as the provenance records it: the ruling, the
    rows excluded and the SHA-256 of their CPRAs, one per line in chromosome rank order."""
    chromosomes = sorted(conversion["chromosomes"], key=chromosome_rank)
    cpras = [c for n in chromosomes for c in conversion["chromosomes"][n]["source_only_cpras"]]
    return {
        "ruling": conversion["identity"]["donor_rows_only"]["ruling"],
        "rows_excluded": len(cpras),
        "cpra_sha256": _lines_sha256(cpras),
    }
