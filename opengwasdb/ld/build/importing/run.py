"""Chromosome-bounded, restartable Pan-UKB import through StoreWriter (ADR 0101).

With `join_onto`, an import is joined onto a published or joined Store, read only, into a new
Store that holds both (ADR 0109, #519 R3: Pan-UKB's X onto its published autosomes). The import
is written at that Store's far_bp, which each chromosome it adds must reach; its `variant_filters`
are reconciled over every chromosome held; and the Store's component files are hard-linked, never
written."""

from __future__ import annotations

import datetime
import fcntl
import json
import resource
import shutil
import time
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, cast

import numpy as np
import numpy.typing as npt
import zarr
from ogquery.genome import ByteGenome, sidecar_path
from ogquery.ld.format import Adjustment, Panel, Provenance, VariantFilters
from ogquery.ld.format.geometry import stop_within
from ogquery.ld.format.identity import LD_CPRA_SINCE, cpra_entry, stored_form
from ogquery.ld.store import CpraVariants

from opengwasdb.ld.build import open_genome
from opengwasdb.ld.build.importing.download import (
    BUCKET,
    Fetch,
    Parts,
    PinnedHttps,
    atomic_json,
    inventory,
)
from opengwasdb.ld.build.importing.lift import (
    Lifted,
    SourceVariant,
    drop_displaced,
    far_distance,
    lift_variants,
    variant_chromosomes,
)
from opengwasdb.ld.build.importing.matrix import (
    FloatArray,
    IntArray,
    MatrixSource,
    correlation,
    diagonal_mask,
)
from opengwasdb.ld.build.importing.policy import DISPLACED_CAP, FAR_TARGET_BP
from opengwasdb.ld.build.record import sha256
from opengwasdb.ld.format import (
    NEAR_BP,
    CpraNormalFormEntry,
    REncoding,
    Sourced,
    provenance_sha256,
    t_far,
)
from opengwasdb.ld.store import Cut, StoreWriter
from opengwasdb.ld.store.joining import shared_problem, source_problem
from opengwasdb.ld.store.layout import chromosomes_listed
from opengwasdb.variants.normalise import chromosome_rank
from opengwasdb.variants.ploidy import MALE_X_CODING, X_PARS
from opengwasdb.version import __version__

# The source policy, not an encoding default (owner opengwas/ogld#88; ADR 0101).
PANUKB_SCALE: Final = 2047
#: Pan-UKB EUR's panel and covariates, as every import of it records them (ADR 0101).
PANUKB_N: Final = 420542
PANUKB_PANEL: Final[Panel] = {
    "id": "Pan-UKB-EUR",
    "ancestry": "EUR",
    "n": PANUKB_N,
    "samples_sha256": None,
}
PANUKB_COVARIATES: Final = ["age", "sex", "age*sex", "age^2", "age^2*sex"] + [
    f"PC{i}" for i in range(1, 11)
]
PANUKB_T_PARTNER: Final = 0.001
#: How Pan-UKB computed each variant's frequency, as every import of it records it in
#: `source.description` (ld-store §7; #539; owner, 2 December 2026): mean dosage / 2 over its n
#: samples, a male's non-PAR X coded 0/2, so it counts twice. Its producer code, pinned by commit.
_PANUKB_FREQUENCY_COMMIT: Final = "2dea609c1daf3db374f0fd95c7c99f0647a3df36"
PANUKB_FREQUENCY: Final = {
    "basis": "dosage_mean_over_2n",
    "n": PANUKB_N,
    "url": "https://github.com/atgu/ukbb_pan_ancestry/blob/"
    f"{_PANUKB_FREQUENCY_COMMIT}/compute_ld_matrix.py#L217-L227",
    "commit": _PANUKB_FREQUENCY_COMMIT,
}


@dataclass(frozen=True)
class ImportInputs:
    metadata: Path
    variants: Path
    chain: Path
    #: The GRCh38 Byte Genome every lifted row's CPRA is formed against (ADR 0108 §7).
    byte_genome: Path
    work: Path
    ledger: Path | None = None
    parts: Path | None = None
    delete_parts: bool = False
    threads: int = 1
    download_workers: int = 8
    far_target_bp: int = FAR_TARGET_BP
    displaced_cap: int = DISPLACED_CAP
    #: A published or joined Store whose closed chromosomes this import is joined onto, read
    #: only, into a new Store at `out` (ADR 0109, #519 R3): Pan-UKB's X onto its autosomes.
    join_onto: Path | None = None


@dataclass(frozen=True)
class JoinedOnto:
    """The Store an import is joined onto: its path, record, chromosomes and identity."""

    path: Path
    record: dict[str, Any]
    chromosomes: list[str]
    provenance_sha256: str


def joined_onto(inputs: ImportInputs) -> JoinedOnto | None:
    """The Store `inputs.join_onto` names, opened read-only and judged before anything is
    planned, by the join's own rule (`joining.shared_problem`, `joining.source_problem`)
    against the record this import writes: one assembly, n, k, r_scale, covariates, encoding,
    distances, thresholds, panel, adjustment and source kind, and `variant_filters` that differ
    only as ruled. Each mismatch is refused naming the field and both values."""
    if inputs.join_onto is None:
        return None
    path = inputs.join_onto
    root = zarr.open_group(str(path), mode="r")
    record = root.attrs.get("ld_store")
    if not isinstance(record, dict):
        raise ValueError(f"{path}: not an LD Store, so nothing is joined onto it")
    table = root["variants"]
    assert isinstance(table, zarr.Group)
    chromosomes = [name for name, _, _ in chromosomes_listed(table.attrs["chromosomes"])]
    expected = _written(record.get("far_bp"), chromosomes)
    sides = ("the Store", "the import")
    problem = shared_problem(record, expected, sides) or source_problem(record, expected, sides)
    if problem is not None:
        raise ValueError(
            f"{path}: it disagrees with this import on {problem}; an import is joined only onto "
            "a Store it matches (ADR 0101)"
        )
    return JoinedOnto(path, dict(record), chromosomes, provenance_sha256(record))


def _written(far_bp: object, chromosomes: list[str]) -> dict[str, Any]:
    """What an import of Pan-UKB writes of what the join compares: its store's encoding, distances
    and thresholds at `far_bp`, and its provenance's panel, adjustment, assembly, source kind and
    `variant_filters` over `chromosomes`."""
    encoding = REncoding(PANUKB_SCALE)
    return {
        "reference_assembly": "GRCh38",
        "panel": PANUKB_PANEL.copy(),
        "adjustment": _adjustment(),
        "encoding": encoding.record(),
        "near_bp": NEAR_BP,
        "far_bp": far_bp,
        "t_far": t_far(PANUKB_N, len(PANUKB_COVARIATES)),
        "t_partner": PANUKB_T_PARTNER,
        "source": {"kind": "ld_matrix"},
        "variant_filters": import_variant_filters(chromosomes),
    }


def _adjustment() -> Adjustment:
    """Pan-UKB's covariates, as every import of it records them: an imported matrix's, with no
    target, minimum, PC File or PC Check (ld-store §7)."""
    return {
        "covariates": list(PANUKB_COVARIATES),
        "k": len(PANUKB_COVARIATES),
        "k_target": None,
        "k_min": None,
        "pc_file": None,
        "pc_check": None,
    }


def _save(path: Path, table: Lifted) -> None:
    temporary = path.with_suffix(".partial.npz")
    columns: dict[str, Any] = dict(table.variants.columns())
    np.savez(
        temporary,
        **columns,
        source_row=table.index,
        source_position=table.source_position,
        sign=table.sign,
        negative_strand=table.negative_strand,
    )
    temporary.replace(path)


def load_lifted(path: Path) -> Lifted:
    """Read the import's source-row mapping, also used by acceptance spot checks."""
    with np.load(path) as arrays:
        return Lifted(
            CpraVariants(
                *(
                    arrays[key]
                    for key in ("chrom", "position", "cpra", "ref", "alt", "alt_frequency")
                )
            ),
            arrays["source_row"],
            arrays["source_position"],
            arrays["sign"],
            arrays["negative_strand"],
        )


def _identity(
    inputs: ImportInputs, out: Path, genome: ByteGenome, onto: JoinedOnto | None
) -> dict[str, Any]:
    pins = {name: sha256(getattr(inputs, name)) for name in ("metadata", "variants", "chain")}
    # The Byte Genome is pinned by its sidecar, which records the data file's SHA-256, checked
    # against the bytes when it is opened (`open_genome`), and by its sequence digest, which the
    # store records in `cpra_normal_form` (ld-store §7).
    pins["byte_genome"] = sha256(sidecar_path(inputs.byte_genome))
    identity: dict[str, Any] = {
        "inputs": pins,
        "byte_genome_digest": genome.digest(),
        "ledger_sha256": sha256(inputs.ledger) if inputs.ledger else None,
        "out": str(out.resolve()),
        "far_target_bp": inputs.far_target_bp,
        "displaced_cap": inputs.displaced_cap,
        "schema": 3,
    }
    if onto is not None:
        # Only a joined import pins another Store.
        identity["join_onto"] = {
            "path": str(onto.path.resolve()),
            "provenance_sha256": onto.provenance_sha256,
        }
    return identity


def _saved_plan(plan_path: Path, identity: dict[str, Any]) -> dict[str, Any] | None:
    if not plan_path.exists():
        return None
    plan = cast(dict[str, Any], json.loads(plan_path.read_text()))
    if plan["identity"] != identity:
        raise ValueError("import work directory pins different inputs/output; use a new --work")
    return plan


def _checked_radius(name: str, table: Lifted) -> int:
    if not len(table):
        raise ValueError(f"chromosome {name}: no variants survive liftover")
    radius = far_distance(table.source_position, table.variants.position)
    if radius <= NEAR_BP:
        raise ValueError(f"chromosome {name}: liftover leaves holes in the Near Band")
    return radius


def lifted_chromosome(
    name: str,
    rows: list[SourceVariant],
    chain: Path,
    genome: ByteGenome,
    *,
    target: int,
    cap: int,
) -> tuple[Lifted, dict[str, int], int]:
    """One chromosome's rows as an import lifts them: the CPRA lift (`lift_variants`), its
    displaced segments dropped toward `target` (`drop_displaced`), and the complete radius it
    reaches (`far_distance`), refused if it leaves holes in the Near Band. An import's plan
    and every comparison of another axis with it lift through here."""
    table, losses = lift_variants(rows, chain, genome)
    table, losses["liftover_displaced"] = drop_displaced(name, table, target=target, cap=cap)
    return table, losses, _checked_radius(name, table)


def _parts_of(source: MatrixSource, indices: IntArray) -> list[str]:
    blocks = {int(index) // source.size for index in indices}
    return [part for (r, c), part in source.parts.items() if r in blocks and c in blocks]


def _plan_chromosome(
    inputs: ImportInputs,
    source: MatrixSource,
    name: str,
    rows: list[SourceVariant],
    genome: ByteGenome,
) -> dict[str, Any]:
    if any(row.index >= source.rows for row in rows):
        raise ValueError(f"chromosome {name}: TSV index exceeds BlockMatrix")
    table, losses, radius = lifted_chromosome(
        name, rows, inputs.chain, genome, target=inputs.far_target_bp, cap=inputs.displaced_cap
    )
    names = _parts_of(source, table.index)
    _save(inputs.work / f"{name}.lifted.npz", table)
    return {
        "parts": names,
        "losses": losses,
        "far_bp": radius,
        "source_variants": len(rows),
    }


def _plan_path(inputs: ImportInputs) -> Path:
    return inputs.work / "plan.json"


def _new_plan(
    inputs: ImportInputs,
    metadata: dict[str, Any],
    identity: dict[str, Any],
    genome: ByteGenome,
    onto: JoinedOnto | None,
) -> dict[str, Any]:
    source = MatrixSource(inputs.work, metadata)
    chromosomes: dict[str, Any] = {}
    for name, rows in variant_chromosomes(inputs.variants):
        if onto is not None and name in onto.chromosomes:
            raise ValueError(f"{onto.path} already holds {name}: an import adds chromosomes only")
        chromosomes[name] = _plan_chromosome(inputs, source, name, rows, genome)
    if not chromosomes:
        raise ValueError("variant TSV is empty")
    plan = {
        "identity": identity,
        "chromosomes": chromosomes,
        "far_bp": _far_bp(chromosomes, onto),
    }
    atomic_json(_plan_path(inputs), plan)
    return plan


def _far_bp(chromosomes: dict[str, Any], onto: JoinedOnto | None) -> int:
    """The store's far_bp: the least radius its chromosomes reach; joined onto a Store, that
    Store's, which every chromosome imported must reach (one far_bp per store, ld-store §7)."""
    if onto is None:
        return min(int(chrom["far_bp"]) for chrom in chromosomes.values())
    far = int(onto.record["far_bp"])
    for name, chrom in chromosomes.items():
        if chrom["far_bp"] < far:
            raise ValueError(
                f"chromosome {name}: liftover reaches {chrom['far_bp']:,} bp, below the far_bp "
                f"{far:,} of {onto.path}, which it is joined onto"
            )
    return far


def _plan(
    inputs: ImportInputs, out: Path, metadata: dict[str, Any], onto: JoinedOnto | None = None
) -> dict[str, Any]:
    # One verified mapping supplies both the plan identity and every chromosome's lift.
    with open_genome(inputs.byte_genome) as genome:
        if onto is not None:
            _require_joinable(onto, genome.digest())
        identity = _identity(inputs, out, genome, onto)
        saved = _saved_plan(_plan_path(inputs), identity)
        if saved is not None:
            return saved
        return _new_plan(inputs, metadata, identity, genome, onto)


def _require_joinable(onto: JoinedOnto, digest: str) -> None:
    """Refuse an incompatible target before planning chromosomes or fetching matrix parts."""
    actual = stored_form(onto.record, since=LD_CPRA_SINCE, location=str(onto.path))
    planned = stored_form(
        {
            "format_version": ".".join(map(str, LD_CPRA_SINCE)),
            "reference_assembly": "GRCh38",
            "cpra_normal_form": cpra_entry(digest),
        },
        since=LD_CPRA_SINCE,
        location="the import",
    )
    if actual != planned:
        raise ValueError(
            f"{onto.path}: it has the form {actual.describe()}, and the import has "
            f"{planned.describe()}: a store holds one form (ADR 0108 §9)"
        )


#: Why Pan-UKB's chrX LD is the 0/2 coding (ADR 0109): what its code does, not what its page says.
_PANUKB_X_EVIDENCE: Final = (
    "atgu/ukbb_pan_ancestry compute_ld_matrix.py L242-258 unions chrX's UKB v3 imputed BGEN "
    "dosages, in which males are diploid (Hail's import_bgen admits only ploidy 2), unchanged into "
    "the matrix, and regresses out sex, age, age2, age*sex, age2*sex and PC1-10; Pan-UKB's LD page "
    "(website/docs/ld.md L19) says males are coded 0/1, which no published code implements"
)


def chromosome_sourced(sourced: Sourced, name: str) -> Sourced:
    """`sourced` for chromosome `name`'s own Store, before a join: its `variant_filters` over
    that chromosome alone, as `provenance.ploidy` holds it and the join expects
    (`joining.source_problem`; ADR 0109; #519 R3). Over the whole plan, an autosome's Store of a
    genome with X claims X's ploidy and is refused, as chromosome 4's was on 3 December (#532).
    The joined Store records the genome's (`_sourced`)."""
    return {**sourced, "variant_filters": import_variant_filters([name])}


def import_variant_filters(chromosomes: list[str]) -> VariantFilters:
    """An import's `variant_filters`: Pan-UKB's own QC, and, when it holds X, the `ploidy`
    record `provenance.ploidy` holds it to (ld-store §7, ADR 0109). Pan-UKB publishes no sex
    split, so `males` and `females` are null; its MAC floor of 20 is every chromosome's."""
    filters: dict[str, object] = {
        "filter": ["PASS", "."],
        "mac_min": 20,
        "info_min": 0.8,
        "autosomes_only": "X" not in chromosomes,
    }
    if "X" in chromosomes:
        filters["ploidy"] = {
            "chromosomes": ["X"],
            "sex_source": "Pan-UKB: UKB sex, regressed out as a covariate; counts unpublished",
            "males": None,
            "females": None,
            "male_x_coding": MALE_X_CODING,
            "male_x_coding_evidence": _PANUKB_X_EVIDENCE,
            "x_pars_grch38": [list(par) for par in X_PARS],
            "mac_min_haploid": 20,
        }
    return cast(VariantFilters, filters)


def _sourced(
    inputs: ImportInputs,
    plan: dict[str, Any],
    hashes: dict[str, str],
    losses: dict[str, int],
    elapsed: float,
) -> Sourced:
    description = {
        "url": BUCKET + "ld_release/UKBB.EUR.ldadj.bm",
        "licence": "CC BY 4.0",
        "producer_commit": "ca9a04cd4c95ebcd6eb92b2096281508b8becf86",
        "transformation": "r_ij = C_ij / sqrt(C_ii * C_jj); signed for ALT, the source's ALT",
        "liftover_chain": str(inputs.chain),
        "far_bp_by_chromosome": {
            name: chrom["far_bp"] for name, chrom in plan["chromosomes"].items()
        },
        "far_target_bp": inputs.far_target_bp,
        "displaced_cap": inputs.displaced_cap,
        "displaced_by_chromosome": {
            name: chrom["losses"]["liftover_displaced"]
            for name, chrom in plan["chromosomes"].items()
        },
        "qc": "Pan-UKB published QC: MAC >= 20, INFO > 0.8; not reapplied",
        "frequency": dict(PANUKB_FREQUENCY),
    }
    return {
        "source": {
            "kind": "ld_matrix",
            "description": json.dumps(description, sort_keys=True),
            "sha256": {**plan["identity"]["inputs"], **hashes},
        },
        "panel": PANUKB_PANEL.copy(),
        "reference_assembly": "GRCh38",
        "variant_filters": import_variant_filters(list(plan["chromosomes"])),
        "variants_dropped": {
            "zero_variance": losses.get("nonpositive_diagonal", 0),
            **losses,
        },
        "adjustment": _adjustment(),
        "pc_diagnostic": None,
        "software": {"ogld": __version__, "numpy": np.__version__, "zarr": zarr.__version__},
        "build": {
            "created_at": datetime.datetime.now(datetime.UTC).isoformat(),
            "wall_seconds": elapsed,
            "peak_memory_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            "threads": inputs.threads,
        },
        "cpra_normal_form": cast(
            CpraNormalFormEntry, cpra_entry(plan["identity"]["byte_genome_digest"])
        ),
    }


def _onto_sourced(sourced: Sourced, plan: dict[str, Any], onto: JoinedOnto) -> Sourced:
    """The joined Store's provenance: the import's, with the Store it was joined onto merged in.

    `variant_filters` are over every chromosome held. The source's pins and description are that
    Store's, with the import's added: its per-chromosome radii and losses beside the others', and
    any pin or setting whose value differs from that Store's keyed `<key>:<chromosomes>`, so
    neither is lost. `joined_onto` names that Store, and its losses are added to the import's."""
    label = ",".join(plan["chromosomes"])
    theirs = onto.record["source"]
    own = json.loads(sourced["source"]["description"])
    description = _merged(json.loads(theirs["description"]), own, label)
    description["joined_onto"] = {
        "provenance_sha256": onto.provenance_sha256,
        "chromosomes": onto.chromosomes,
    }
    dropped = Counter(onto.record["variants_dropped"])
    dropped.update(sourced["variants_dropped"])
    return {
        **sourced,
        "source": {
            "kind": sourced["source"]["kind"],
            "description": json.dumps(description, sort_keys=True),
            "sha256": _merged(dict(theirs["sha256"]), dict(sourced["source"]["sha256"]), label),
        },
        "variant_filters": import_variant_filters([*onto.chromosomes, *plan["chromosomes"]]),
        "variants_dropped": dict(dropped),
    }


_BY_CHROMOSOME: Final = ("far_bp_by_chromosome", "displaced_by_chromosome")


def _merged(theirs: dict[str, Any], mine: dict[str, Any], label: str) -> dict[str, Any]:
    merged = dict(theirs)
    for key, value in mine.items():
        if key in _BY_CHROMOSOME:
            merged[key] = {**theirs.get(key, {}), **value}
        elif key in theirs and theirs[key] != value:
            merged[f"{key}:{label}"] = value
        else:
            merged[key] = value
    return merged


@dataclass(frozen=True)
class Rows:
    """A block of rows' r against their partners, as `write_rows` takes it (`StoreWriter.cut`'s
    `r`), and the pairs (`bound`, where given) that the Store they are converted from holds as
    a Bound: more than near_bp apart and below its far code floor, so it measured them as no
    stored code at all (CONTEXT, Bound). r claims no value there: it is NaN."""

    r: FloatArray
    bound: npt.NDArray[np.bool_] | None = None


def write_rows(
    destination: Path,
    table: Lifted,
    far_bp: int,
    threads: int,
    block: Callable[[int, int, int], Rows],
) -> StoreWriter:
    """One chromosome's rows written through `StoreWriter` at Pan-UKB's encoding, Near Band,
    n, k and Partner Threshold, and `far_bp`, 128 rows at a time: `block(first, last, stop)`
    gives rows first…last − 1's r against rows first…stop − 1, `stop` being the last row's far
    stop, and their Bounds (`Rows`, `_bounds_unstored`). The caller finishes the writer. An
    import and a conversion both write through it."""
    writer = StoreWriter.create(
        destination,
        variants=table.variants,
        encoding=REncoding(PANUKB_SCALE),
        near_bp=NEAR_BP,
        far_bp=far_bp,
        n=PANUKB_N,
        k=len(PANUKB_COVARIATES),
        t_partner=PANUKB_T_PARTNER,
        compress_workers=threads,
    )
    far_stops = stop_within(table.variants.position, writer.far_bp)
    for first in range(0, len(table), 128):
        last = min(first + 128, len(table))
        rows = block(first, last, int(far_stops[last - 1]))
        if rows.bound is None:
            writer.write(writer.cut(first, rows.r))
        else:
            writer.write(_bounds_unstored(writer, table.variants.position, first, rows))
    return writer


def _bounds_unstored(writer: StoreWriter, position: IntArray, first: int, rows: Rows) -> Cut:
    """A block's cut with its Bounds stored as nothing. The writer takes r alone, and stores
    nothing for a pair more than near_bp apart whose r is below its far code floor; so each
    Bound, which claims no r (NaN), is handed to `cut` as 0, the one r below every floor, and
    the cut is then held to have stored nothing for it. A Bound within near_bp, where every
    pair is stored, or one given an r, is refused."""
    assert rows.bound is not None
    t, c = np.nonzero(rows.bound)
    if np.any(~np.isnan(rows.r[t, c])):
        raise ValueError(f"rows from {first}: a pair marked a Bound is also given an r")
    lo, hi = first + t, first + c
    if np.any(position[hi] - position[lo] <= NEAR_BP):
        raise ValueError(f"rows from {first}: a pair within the Near Band is marked a Bound")
    cut = writer.cut(first, np.where(rows.bound, 0.0, rows.r))
    width = len(position)
    if np.isin(lo * width + hi, cut.lo.astype(np.int64) * width + cut.hi).any():
        raise ValueError(f"rows from {first}: the writer stored a pair marked a Bound")
    return cut


def _write(
    inputs: ImportInputs,
    name: str,
    plan: dict[str, Any],
    source: MatrixSource,
    parts: Parts,
    destination: Path,
    start: float,
) -> Provenance:
    table = load_lifted(inputs.work / f"{name}.lifted.npz")
    diagonal = source.diagonals(table.index)
    keep, diagonal_losses = diagonal_mask(diagonal)
    table, diagonal = table.select(keep), diagonal[keep]
    if not len(table):
        raise ValueError(f"chromosome {name}: no positive finite diagonals")
    _save(inputs.work / f"{name}.selected.npz", table)

    def block(first: int, last: int, stop: int) -> Rows:
        raw = source.covariance(table.index[first:last], table.index[first:stop])
        return Rows(
            correlation(
                raw,
                diagonal[first:last],
                diagonal[first:stop],
                table.sign[first:last],
                table.sign[first:stop],
            )
        )

    writer = write_rows(destination, table, plan["far_bp"], inputs.threads, block)
    losses = {**plan["chromosomes"][name]["losses"], **diagonal_losses}
    sourced = _sourced(inputs, plan, parts.hashes, losses, time.monotonic() - start)
    return writer.finish(chromosome_sourced(sourced, name), threads=inputs.threads)


def _closed(path: Path) -> Provenance | None:
    if not (path / "zarr.json").exists():
        return None
    root = zarr.open_group(str(path), mode="r")
    return cast(Provenance | None, root.attrs.get("ld_store"))


@contextmanager
def _owned_work(inputs: ImportInputs, out: Path) -> Iterator[None]:
    """Refuse bad counts and an existing `out`, then hold `work`'s lock: every run's prelude."""
    if inputs.threads < 1:
        raise ValueError("import threads must be positive")
    if inputs.download_workers < 1:
        raise ValueError("import download workers must be positive")
    if out.exists():
        raise FileExistsError(f"{out} exists: a store is never written over another")
    inputs.work.mkdir(parents=True, exist_ok=True)
    with (inputs.work / "lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as busy:
            raise ValueError(f"{inputs.work}: another import owns this work directory") from busy
        yield


def import_panukb(
    inputs: ImportInputs,
    out: Path,
    *,
    fetch: Fetch | None = None,
    on_chromosome: Callable[[str], None] | None = None,
) -> Provenance:
    """Import/restart at the first unclosed chromosome; never overwrite a published store.

    `work` and `out` must be on the same filesystem. Only downloaded cache parts can
    be deleted: a supplied `parts` directory and ledger are always read-only. The
    completion callback runs after close and optional deletion, making interruption observable.
    """
    with _owned_work(inputs, out):
        return _import(inputs, out, fetch or PinnedHttps(), on_chromosome)


def plan_panukb(inputs: ImportInputs, out: Path) -> dict[str, Any]:
    """The import's plan alone: `work/plan.json` and each `<chr>.lifted.npz`.

    The same prelude, identity and `_plan` as `import_panukb`, which stops here: no bucket
    listing, no download, and `out` is never created. A saved plan with the same identity is
    reused, so a later full import of the same command resumes from this one
    (opengwas/opengwasdb-stores#542).
    """
    with _owned_work(inputs, out):
        return _plan(inputs, out, json.loads(inputs.metadata.read_text()), joined_onto(inputs))


def _closed_chromosome(
    inputs: ImportInputs,
    name: str,
    plan: dict[str, Any],
    metadata: dict[str, Any],
    parts: Parts,
    destination: Path,
    start: float,
) -> Provenance:
    chromosome = plan["chromosomes"][name]
    closed = _closed(destination)
    if closed is None:
        if destination.exists():
            shutil.rmtree(destination)
        source = MatrixSource(parts.cache, metadata)
        ensured = parts.ensure_all(chromosome["parts"], inputs.download_workers)
        source.paths = dict(zip(chromosome["parts"], ensured, strict=True))
        closed = _write(inputs, name, plan, source, parts, destination, start)
        return closed
    parts.verify_closed(chromosome["parts"])
    for part in chromosome["parts"]:
        if closed["source"]["sha256"].get(part) != parts.hashes[part]:
            raise ValueError(f"{part}: SHA-256 differs from closed chromosome")
    return closed


def _publish(
    inputs: ImportInputs,
    out: Path,
    plan: dict[str, Any],
    parts: Parts,
    paths: list[Path],
    losses: Counter[str],
    start: float,
    onto: JoinedOnto | None,
) -> Provenance:
    sourced = _sourced(inputs, plan, parts.hashes, dict(losses), time.monotonic() - start)
    if onto is not None:
        sourced, paths = _onto_sourced(sourced, plan, onto), [onto.path, *paths]
    return assembled(inputs.work, out, paths, sourced, inputs.threads)


def assembled(
    work: Path, out: Path, paths: list[Path], sourced: Sourced, threads: int
) -> Provenance:
    """The closed chromosome Stores at `paths` joined in `work`, then renamed to `out`: an
    import and a conversion publish through it."""
    joined = work / "assembled.store"
    if joined.exists():
        shutil.rmtree(joined)
    made = StoreWriter.join(joined, paths, sourced, threads=threads)
    out.parent.mkdir(parents=True, exist_ok=True)
    joined.rename(out)
    return made


def _close_chromosomes_releasing_parts(
    inputs: ImportInputs,
    plan: dict[str, Any],
    metadata: dict[str, Any],
    parts: Parts,
    start: float,
    on_chromosome: Callable[[str], None] | None,
) -> tuple[list[Path], Counter[str], int]:
    paths: list[Path] = []
    losses: Counter[str] = Counter()
    remaining = Counter(part for chrom in plan["chromosomes"].values() for part in chrom["parts"])
    kept = 0
    for name in sorted(plan["chromosomes"], key=chromosome_rank):
        chromosome = plan["chromosomes"][name]
        destination = inputs.work / f"{name}.store"
        closed = _closed_chromosome(inputs, name, plan, metadata, parts, destination, start)
        paths.append(destination)
        losses.update(closed["variants_dropped"])
        remaining.subtract(chromosome["parts"])
        if inputs.delete_parts:
            kept += parts.delete([part for part in chromosome["parts"] if not remaining[part]])
        if on_chromosome is not None:
            on_chromosome(name)
    return paths, losses, kept


def _import(
    inputs: ImportInputs,
    out: Path,
    fetch: Fetch,
    on_chromosome: Callable[[str], None] | None,
) -> Provenance:
    start = time.monotonic()
    metadata = json.loads(inputs.metadata.read_text())
    onto = joined_onto(inputs)
    plan = _plan(inputs, out, metadata, onto)
    ledger = json.loads(inputs.ledger.read_text()) if inputs.ledger else inventory(fetch)
    cache = inputs.work / "parts"
    parts = Parts(cache, ledger, local=inputs.parts, fetch=fetch)
    paths, losses, kept = _close_chromosomes_releasing_parts(
        inputs, plan, metadata, parts, start, on_chromosome
    )
    made = _publish(inputs, out, plan, parts, paths, losses, start, onto)
    if kept:
        print(f"kept {kept} unowned {'part' if kept == 1 else 'parts'}")
    return made
