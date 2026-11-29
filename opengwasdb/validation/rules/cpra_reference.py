"""The rules that read a 0.4.0 release's rows against the reference sequence (spec §20.0a).

`variant_table.ref_alt` and `variant_table.indel_left_aligned` judge a sample of the rows
against the Byte Genome `validate --byte-genome PATH` names, at the sizes §20.0a sets. The
manifest carries the sequence digest, so without the option `validate` reads no reference
and both rules are recorded as not run, which is not a pass.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Final

import numpy as np
from ogquery.cpra import normalise_indel
from ogquery.genome import ByteGenome, ByteGenomeError

from opengwasdb.validation.rule import Check, Kind, Rule, Skip, Target
from opengwasdb.validation.rules.cpra_manifest import CPRA_NORMAL_FORM
from opengwasdb.validation.rules.cpra_table import INDEL_ROWS_KEY
from opengwasdb.validation.rules.release import REQUIRED
from opengwasdb.validation.rules.variants import is_0_4_0

log = logging.getLogger(__name__)

REF_ALT: Final = "variant_table.ref_alt"

#: The sample sizes spec §20.0a sets: every row of a release of up to this many, else this
#: many drawn with the run's fidelity seed.
SAMPLE_ROWS: Final = 1_000_000
SAMPLE_INDELS: Final = 100_000

#: Rows of the sample read and judged at a time.
_WINDOW: Final = 50_000
#: How many faults a message names; the count is always given.
_NAMED: Final = 3


def sample(population: np.ndarray, size: int, seed: int) -> np.ndarray:
    """`population` itself where it has at most `size` members, else `size` of them drawn
    without replacement with `seed`, in the order they hold: the draw never depends on how
    the rows are read."""
    if len(population) <= size:
        return population
    drawn = np.random.default_rng(seed).choice(len(population), size=size, replace=False)
    return population[np.sort(drawn)]


#: Why the sampled REF rules are not run without a Byte Genome: the manifest carries the
#: sequence digest, so `validate` reads no reference unless it is given one (spec §20.1).
NO_BYTE_GENOME: Final = "not run: validate was given no Byte Genome (--byte-genome PATH)"


def _genome_digest(target: Target) -> str | None:
    entry = target.store.manifest.cpra_normal_form_entry
    sequence = entry.get("sequence") if isinstance(entry, dict) else None
    digest = sequence.get("digest") if isinstance(sequence, dict) else None
    return digest if isinstance(digest, str) else None


def _open_matching(target: Target, path: Path) -> tuple[ByteGenome | None, list[str]]:
    """The Byte Genome at `path`, open, where its computed sequence digest is the
    release's; otherwise the faults, and the handle closed."""
    try:
        genome = ByteGenome.open(path)
    except (ByteGenomeError, OSError) as exc:
        return None, [f"the Byte Genome at {path} cannot be read: {exc}"]
    started = time.monotonic()
    computed = genome.digest()
    log.info("Byte Genome digest of %s read in %.1fs", path, time.monotonic() - started)
    recorded = _genome_digest(target)
    if computed == recorded:
        return genome, []
    genome.close()
    return None, [
        f"the Byte Genome at {path} has sequence digest {computed}, but the release's "
        f"cpra_normal_form.sequence.digest is {recorded}: its CPRAs were formed against "
        "another sequence"
    ]


def _identity(target: Target, rows: np.ndarray) -> dict[str, np.ndarray]:
    axis = target.variant_axis
    return axis.identity_by_indices(rows, expect_space=axis.index_space)


def _carried(genome: ByteGenome, chromosome: str, position: int, length: int) -> str | None:
    """The `length` bases the sequence carries from `position`, or None where it has none."""
    try:
        return genome.fetch(chromosome, position - 1, position - 1 + length)
    except ValueError:
        return None


def _ref_faults(genome: ByteGenome, rows: np.ndarray, identity: dict[str, np.ndarray]) -> list[str]:
    """Each sampled row whose REF is not what the sequence carries at its position."""
    faults = []
    for k in range(len(rows)):
        ref = str(identity["ref"][k])
        carried = _carried(
            genome, str(identity["chromosome"][k]), int(identity["position"][k]), len(ref)
        )
        if carried != ref:
            there = "no sequence" if carried is None else repr(carried)
            faults.append(
                f"row {int(rows[k])}: {identity['cpra'][k]} has REF {ref!r}, but the sequence "
                f"carries {there}"
            )
    return faults


def _judge(faults: list[str], n_judged: int, what: str) -> Iterator[str]:
    if faults:
        named = "; ".join(faults[:_NAMED])
        yield f"{len(faults)} of {n_judged} sampled row(s) {what}; first: {named}"


def _sampled_ref_faults(target: Target, genome: ByteGenome, rows: np.ndarray) -> list[str]:
    faults: list[str] = []
    for start in range(0, len(rows), _WINDOW):
        window = rows[start : start + _WINDOW]
        faults.extend(_ref_faults(genome, window, _identity(target, window)))
    return faults


def ref_alt(target: Target) -> Iterator[str]:
    """Each sampled row's REF is the bases the Byte Genome carries at its position, given
    a Byte Genome whose sequence digest is the release's."""
    path = target.options.byte_genome
    if path is None:
        raise Skip(NO_BYTE_GENOME)
    genome, faults = _open_matching(target, Path(path))
    yield from faults
    if genome is None:
        return
    with genome:
        everything = np.arange(target.variant_axis.n_variants, dtype=np.int64)
        rows = sample(everything, SAMPLE_ROWS, target.options.fidelity_seed)
        found = _sampled_ref_faults(target, genome, rows)
    log.info("%s: %d row(s) sampled of %d", REF_ALT, len(rows), len(everything))
    yield from _judge(found, len(rows), "have a REF the sequence does not carry at their position")


def _shifted(genome: ByteGenome, row: int, identity: dict[str, np.ndarray], k: int) -> str | None:
    """Why one indel row is not left-aligned, or None where `normalise_indel` keeps it."""
    chromosome, position = str(identity["chromosome"][k]), int(identity["position"][k])
    ref, alt = str(identity["ref"][k]), str(identity["alt"][k])
    try:
        moved = normalise_indel(chromosome, position, ref, alt, sequence=genome)
    except ValueError as exc:
        return f"row {row}: {identity['cpra'][k]} cannot be normalised: {exc}"
    if moved != (position, ref, alt):
        return (
            f"row {row}: {identity['cpra'][k]} normalises to "
            f"{chromosome}:{moved[0]}:{moved[1]}:{moved[2]}"
        )
    return None


def indel_left_aligned(target: Target) -> Iterator[str]:
    """`normalise_indel` returns each sampled indel row's CPRA unchanged: no indel can
    shift further left. Runs exactly when `variant_table.ref_alt` runs, after it."""
    path = target.options.byte_genome
    if path is None:
        raise Skip(NO_BYTE_GENOME)
    indels = target.recalled(INDEL_ROWS_KEY)
    if indels is None:
        raise Skip("not run: variant_table.cpra_shape did not list the release's indel rows")
    rows = sample(indels, SAMPLE_INDELS, target.options.fidelity_seed)
    faults: list[str] = []
    with ByteGenome.open(Path(path)) as genome:
        for start in range(0, len(rows), _WINDOW):
            window = rows[start : start + _WINDOW]
            identity = _identity(target, window)
            found = (_shifted(genome, int(r), identity, k) for k, r in enumerate(window))
            faults.extend(fault for fault in found if fault is not None)
    log.info(
        "variant_table.indel_left_aligned: %d indel row(s) sampled of %d", len(rows), len(indels)
    )
    yield from _judge(faults, len(rows), "are not left-aligned: an indel can shift further left")


def _own_0_4_0_table(target: Target) -> bool:
    return is_0_4_0(target) and not target.shares_variant_axis


RULES: tuple[Rule, ...] = (
    Check(
        name=REF_ALT,
        kinds=Kind.RELEASE,
        when=_own_0_4_0_table,
        after=(
            REQUIRED,
            CPRA_NORMAL_FORM,
            "variant_table.cpra_sidecar",
            "variant_table.cpra_shape",
        ),
        witnesses=(
            "ref_mismatch",
            "allele_not_reference",
            "indel_reference_mismatch",
            "lift_reference_mismatch",
        ),
        run=ref_alt,
    ),
    Check(
        name="variant_table.indel_left_aligned",
        kinds=Kind.RELEASE,
        when=_own_0_4_0_table,
        after=(REF_ALT,),
        run=indel_left_aligned,
    ),
)
