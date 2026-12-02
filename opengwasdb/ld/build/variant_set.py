"""The Variant Set: every record judged, filtered and identified (build-inputs §2, §6, §7).

One pass over every record of every fileset, in pgen order, block by block:

1. **Missing calls first.** A block's genotypes are read and its missing calls counted before
   anything else is judged, and they are counted over the whole input, so the refusal names
   their number, the first variant by ID and the panel (build-inputs §7). Once one is found the
   rest of the input is only counted.
2. **Record rules.** The autosomes, X, Y and MT (ADR 0109); any other label is refused, naming
   it, and a PAR label (`XY`, `PAR1`, `PAR2`, plink's numeric `25`) with it, since a PAR variant
   is kept on X; REF and ALT of A, C, G, T only; a chromosome in one fileset, contiguously.
3. **Filters**, in order, each dropped record counted under the first it fails: FILTER `PASS` or
   `.`; MAC ≥ `mac_min` (`mac_min_haploid` on Y and MT) counted over the kept samples' allele
   copies (`opengwasdb.ld.build.alleles`: a male outside X's PARs carries one); INFO > `info_min`
   when it is set; nonzero variance.
4. **Per chromosome:** each record's CPRA, formed by ogquery's `to_cpra` (SNVs in bulk by
   `to_cpra_snvs`) against the Byte Genome, with the pvar's REF declared the reference (ld-store
   §2, format 0.3.0; ADR 0108 §7, ADR 0111). A record whose REF the genome does not carry is
   dropped and counted as `ref_mismatch`, and one whose span leaves the genome's A/C/G/T as
   `off_sequence`. Two records with one CPRA are refused, naming them: no split of one site gives
   them, and there is no rule for which genotypes to keep. Then the engine's variant order.

The pgen counts ALT, and a CPRA's ALT is the record's ALT (REF is declared), so r computed from
the dosages is r for ALT as it stands, and the frequency is ALT's: nothing is negated.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Final, cast

import numpy as np
import numpy.typing as npt
from ogquery.cpra import (
    DECLARED_REF_CODES,
    CpraResult,
    CpraSnvs,
    CpraStatus,
    to_cpra,
    to_cpra_snvs,
)
from ogquery.ld.format import InputError

from opengwasdb.ld.build import alleles, pc_check
from opengwasdb.ld.build.inputs import Fileset, Records, records
from opengwasdb.ld.genotypes import Genotypes
from opengwasdb.store_reader.identity import (
    AUTOSOMES,
    VariantNormalisationError,
    normalise_chromosome,
)
from opengwasdb.variants.axis import alid_sort_key
from opengwasdb.variants.cpra import CpraGenome
from opengwasdb.variants.normalise import chromosome_rank
from opengwasdb.variants.ploidy import NON_AUTOSOMES, PloidyError, Zone, zones

PASSING_FILTERS: Final = ("PASS", ".")
#: Why a record forms no CPRA, by `to_cpra`'s status: its REF is not the genome's, or its span
#: leaves the genome's A, C, G, T. With REF declared, no other status arises.
CPRA_REASONS: Final = (CpraStatus.REF_MISMATCH.value, CpraStatus.OFF_SEQUENCE.value)
#: The reasons a record that passed the record rules is dropped, in the order they are judged.
REASONS: Final = ("filter", "mac", "info", "zero_variance", *CPRA_REASONS)
_ALLELE = re.compile(r"[ACGTacgt]+")
_ALLELES = re.compile(r"[ACGTacgt]+(?:\t[ACGTacgt]+)*")
_INFO_KEYS: Final = ("R2", "INFO")
#: The chromosomes a build holds (ADR 0109): the autosomes, X, Y and MT.
BUILT: Final = frozenset((*AUTOSOMES, *NON_AUTOSOMES))
#: Labels that name a pseudoautosomal region apart from X: plink's `XY` (numeric `25`) and
#: plink2's `--split-par` `PAR1`/`PAR2`. A PAR variant is kept on X (ADR 0109, D3).
_PAR_LABELS: Final = frozenset({"XY", "PAR1", "PAR2", "25", "chrXY", "chr25"})
_HAPLOID: Final = (int(Zone.Y_MALE), int(Zone.MT))


@dataclass(frozen=True)
class Settings:
    """What the pass applies: the panel it names, and the filters' settings."""

    panel: str
    mac_min: int
    info_min: float | None
    #: Scan each chromosome for the PC Check's windows (k > 0), on this many threads.
    scan: bool
    threads: int = 1
    #: The MAC floor on Y and MT, where every sample carries one copy (ADR 0109, D6).
    mac_min_haploid: int = 10
    #: The Byte Genome every CPRA is formed against (ADR 0108 §7): required, with no default.
    genome: CpraGenome = field(kw_only=True)


@dataclass(frozen=True)
class CpraIdentity:
    """A record's CPRA (ld-store §2, format 0.3.0): its chromosome, the CPRA's position, the
    CPRA, and its REF and ALT. The Variant Set is ordered by the CPRA."""

    chrom: str
    position: int
    cpra: str
    ref: str
    alt: str


@dataclass(frozen=True)
class Chromosome:
    """One chromosome's Variant Set, in the engine's order: where each variant is in its pgen,
    its CPRA, and ALT's frequency. `alt_sign` is +1 for every variant: the dosages count ALT,
    which is the allele r is signed for (ld-store §3), so the build negates nothing."""

    name: str
    fileset: int
    rows: npt.NDArray[np.int64]
    ids: list[str]
    oriented: list[CpraIdentity]
    alt_frequency: npt.NDArray[np.float64]
    position: npt.NDArray[np.int64] = field(init=False)
    alt_sign: npt.NDArray[np.bool_] = field(init=False)

    def __post_init__(self) -> None:
        position = np.array([o.position for o in self.oriented], dtype=np.int64)
        object.__setattr__(self, "position", position)
        object.__setattr__(self, "alt_sign", np.ones(len(self.oriented), dtype=np.bool_))

    def __len__(self) -> int:
        return len(self.rows)

    def without(self, drop: npt.NDArray[np.bool_]) -> Chromosome:
        """The chromosome without the variants `drop` marks."""
        keep = np.flatnonzero(~drop)
        return Chromosome(
            self.name,
            self.fileset,
            self.rows[keep],
            [self.ids[i] for i in keep],
            [self.oriented[i] for i in keep],
            self.alt_frequency[keep],
        )


@dataclass
class _Pending:
    """One chromosome's passing records while its fileset is read."""

    name: str
    fileset: int
    rows: list[npt.NDArray[np.int64]] = field(default_factory=list)
    ids: list[str] = field(default_factory=list)
    alleles: list[tuple[str, int, str, str]] = field(default_factory=list)
    alt_sum: list[npt.NDArray[np.float64]] = field(default_factory=list)
    #: Each kept record's allele total: the kept samples' copies (`alleles.counts`).
    total: list[npt.NDArray[np.float64]] = field(default_factory=list)
    #: Which kept records are common (`pc_check.common`), all the PC Check keeps of their
    #: genotypes: they are re-read per window (ogld#25), when the build scans.
    common: list[npt.NDArray[np.bool_]] = field(default_factory=list)


@dataclass
class Pass:
    """The pass's running state: what it found, and what it dropped."""

    settings: Settings
    dropped: dict[str, int] = field(default_factory=lambda: dict.fromkeys(REASONS, 0))
    missing_calls: int = 0
    first_missing: str = ""
    chromosomes: list[Chromosome] = field(default_factory=list)
    windows: dict[str, pc_check.Windows] = field(default_factory=dict)
    seen: set[str] = field(default_factory=set)
    #: The chromosomes each fileset holds, by its index, whether or not a variant of one survives.
    held: dict[int, set[str]] = field(default_factory=dict)
    pending: _Pending | None = None
    #: The fileset being read, open: the PC Check re-reads its windows' genotypes from it.
    reader: Genotypes | None = None
    #: The kept samples by IID, in the sample order, with their sex.
    sexes: alleles.Sexes = field(kw_only=True)

    @property
    def panel(self) -> str:
        return self.settings.panel

    @property
    def samples(self) -> int:
        """The kept samples' count."""
        return len(self.sexes.iids)


def variant_set(filesets: list[Fileset], settings: Settings, samples: alleles.Sexes) -> Pass:
    """Judge every record of `filesets` and return the Variant Set, chromosome by chromosome
    in the engine's order, with the counts of what was dropped. `samples` are the kept samples
    by IID, in the sample order, with their sex: X outside the PARs and Y count copies by it,
    and a refusal names a sample by its IID. Refuses a missing call, after counting them all."""
    return masked_variant_set(filesets, settings, samples, [samples] * len(filesets))


def masked_variant_set(
    filesets: list[Fileset],
    settings: Settings,
    samples: alleles.Sexes,
    masked: Sequence[alleles.Sexes],
) -> Pass:
    """`variant_set`, each fileset's records judged over its own samples, `masked` in
    `filesets`' order: a fileset read for a mask of the kept samples (`passes.Plan.masks`;
    #538, ADR 0113) counts copies and refuses over that mask alone."""
    state = Pass(settings, sexes=samples)
    for index, fileset in enumerate(filesets):
        state.sexes = masked[index]
        with Genotypes(fileset) as genotypes:
            state.reader = genotypes
            read = _read_fileset(state, index, fileset, genotypes)
            if read != genotypes.variant_count:
                raise InputError(
                    f"panel {state.panel}: {fileset.pvar.name} has {read} records but "
                    f"{fileset.pgen.name} has {genotypes.variant_count} variants"
                )
            if state.missing_calls:
                state.pending = None  # a missing call is refused before anything it would hide
            else:
                _close_pending(state)
            state.reader = None
    _refuse_missing_calls(state)
    if not state.chromosomes:
        raise InputError(f"panel {state.panel}: no variant passes the filters (build-inputs §6)")
    state.chromosomes.sort(key=lambda c: chromosome_rank(c.name))
    return state


def _read_fileset(state: Pass, index: int, fileset: Fileset, genotypes: Genotypes) -> int:
    """Judge one fileset's records, block by block; return how many it has."""
    read = 0
    info = state.settings.info_min is not None
    for block in records(fileset.pvar, state.panel, info):
        g = genotypes.range(block.first, block.first + len(block))
        read += len(block)
        if _count_missing(state, block, g) or state.missing_calls:
            continue
        for start, stop, pending in _runs(state, block):
            state.held.setdefault(index, set()).add(pending.name)
            _judge(state, index, block, g[start:stop], start, stop, pending)
    return read


def _count_missing(state: Pass, block: Records, g: npt.NDArray[np.float64]) -> int:
    """Count the block's missing calls into `state`; remember the first by ID."""
    # One pass finds the records with a missing call (−9); only those are counted cell by cell.
    holed = np.flatnonzero(g.min(axis=1) < 0)
    found = int((g[holed] < 0).sum())
    if found and not state.missing_calls:
        state.first_missing = block.ids[int(holed[0])]
    state.missing_calls += found
    return found


def _refuse_missing_calls(state: Pass) -> None:
    if state.missing_calls:
        raise InputError(
            f"panel {state.panel} has {state.missing_calls} missing genotype(s) among its kept "
            f"samples, the first in variant {state.first_missing}: a build refuses incomplete "
            "genotypes rather than impute them (build-inputs §7)"
        )


def chromosome_of(label: str, record: str, panel: str) -> str:
    """The engine's label of a record's chromosome: an autosome, X, Y or MT (build-inputs §2;
    ADR 0109). A PAR label is refused before the label is normalised: plink's numeric `25` is XY,
    which ADR 0052's alias table would otherwise read as MT."""
    if label in _PAR_LABELS:
        raise InputError(
            f"panel {panel}: record {record} is on chromosome {label}, a pseudoautosomal label; "
            "a PAR variant is kept on X with its X position (ADR 0109, D3): convert without "
            "plink2's --split-par, and with chromosome names, not plink's numeric codes"
        )
    try:
        name = normalise_chromosome(label)
    except VariantNormalisationError as refused:
        raise InputError(f"panel {panel}: record {record}: {refused}") from refused
    if name not in BUILT:
        raise InputError(
            f"panel {panel}: record {record} is on chromosome {label}; a build holds the "
            "autosomes, X, Y and MT only (build-inputs §2)"
        )
    return name


def _runs(state: Pass, block: Records) -> Iterator[tuple[int, int, _Pending]]:
    """The block's runs of one chromosome: (start, stop, the chromosome's pending records),
    each an autosome that no earlier fileset or run has held."""
    labels = block.chrom
    start = 0
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labels[i] != labels[start]:
            name = chromosome_of(labels[start], block.ids[start], state.panel)
            yield start, i, _enter(state, name)
            start = i


def _enter(state: Pass, name: str) -> _Pending:
    """Make `name` the chromosome being read, closing the one before; a chromosome met again
    after another is refused (build-inputs §2: one fileset, contiguous)."""
    if state.pending is not None and state.pending.name == name:
        return state.pending
    if name in state.seen:
        raise InputError(
            f"panel {state.panel}: chromosome {name} appears in two places; a chromosome's "
            "records must be one contiguous run of one fileset (build-inputs §2)"
        )
    _close_pending(state)
    if name == "Y":
        alleles.require_males(state.sexes, state.panel)
    state.seen.add(name)
    state.pending = _Pending(name, -1)
    return state.pending


def _judge(
    state: Pass,
    index: int,
    block: Records,
    run: npt.NDArray[np.float64],
    start: int,
    stop: int,
    pending: _Pending,
) -> None:
    """Apply the record rules and filters to the block's records start … stop − 1, whose
    genotypes are `run`, and keep those that pass in `pending`."""
    pending.fileset = index
    _check_alleles(block, start, stop, state.panel)
    passed, alt, total = _filters(state, block, run, start, stop, pending.name)
    picked = np.flatnonzero(passed)
    pending.rows.append(block.first + start + picked.astype(np.int64))
    for i in picked:
        at = start + int(i)
        pending.ids.append(block.ids[at])
        pending.alleles.append((pending.name, int(block.pos[at]), block.ref[at], block.alt[at]))
    pending.alt_sum.append(alt[picked])
    pending.total.append(total[picked])
    if _scans(state, pending.name):
        pending.common.append(pc_check.common(run[picked]))


def _scans(state: Pass, name: str) -> bool:
    """Whether the PC Check scans chromosome `name`: the autosomes only, since PCs stay
    autosomal (ADR 0109, D5)."""
    return state.settings.scan and name in AUTOSOMES


def _check_alleles(block: Records, start: int, stop: int, panel: str) -> None:
    """REF and ALT are A, C, G and T in either case (build-inputs §2); anything else, such as
    `*`, `N`, a symbolic allele or `.`, is refused naming the record."""
    if _ALLELES.fullmatch("\t".join(block.ref[start:stop] + block.alt[start:stop])):
        return  # every allele of the run is A, C, G and T: one match, not one per record
    for at in range(start, stop):
        if not (_ALLELE.fullmatch(block.ref[at]) and _ALLELE.fullmatch(block.alt[at])):
            raise InputError(
                f"panel {panel}: record {block.ids[at]} has REF {block.ref[at]!r} and ALT "
                f"{block.alt[at]!r}; alleles must be A, C, G and T (build-inputs §2)"
            )


def _zones(state: Pass, block: Records, start: int, stop: int, name: str) -> npt.NDArray[np.int8]:
    """Each record's ploidy zone; a record outside X's PARs needs every kept sample's sex."""
    try:
        found = zones(name, block.pos[start:stop])
    except PloidyError as refused:
        raise InputError(f"panel {state.panel}: record {block.ids[start]}…: {refused}") from refused
    if (found == Zone.X_HEMIZYGOUS).any():
        alleles.require_known(state.sexes, name, state.panel)
    return found


def _filters(
    state: Pass, block: Records, g: npt.NDArray[np.float64], start: int, stop: int, name: str
) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Which records pass filters 1–4, counting each dropped one under the first it fails; and
    each record's ALT allele count and allele total (`alleles.counts`)."""
    s = state.settings
    zone = _zones(state, block, start, stop, name)
    alt, total = alleles.counts(zone, g, state.sexes, block.ids[start:stop], s.panel)
    floor = np.where(np.isin(zone, _HAPLOID), s.mac_min_haploid, s.mac_min)
    tests: list[tuple[str, Callable[[], npt.NDArray[np.bool_]]]] = [
        ("filter", lambda: _filter_column(block, start, stop, s.panel)),
        ("mac", lambda: np.minimum(alt, total - alt) >= floor),
        ("info", lambda: _info(block, start, stop, s)),
        ("zero_variance", lambda: _varies(g, keep)),
    ]
    keep = np.ones(stop - start, dtype=np.bool_)
    for reason, test in tests:
        passed = test()
        state.dropped[reason] += int((keep & ~passed).sum())
        keep &= passed
    return keep, alt, total


def _varies(g: npt.NDArray[np.float64], keep: npt.NDArray[np.bool_]) -> npt.NDArray[np.bool_]:
    """Filter 4 on the records still kept (most fail MAC first): nonzero genotype variance."""
    varies = np.ones(len(g), dtype=np.bool_)
    kept = g[keep]
    varies[keep] = kept.max(axis=1) > kept.min(axis=1)
    return varies


def _filter_column(block: Records, start: int, stop: int, panel: str) -> npt.NDArray[np.bool_]:
    """Filter 1: FILTER is PASS or `.`. The column must be there, even when every value is `.`,
    so that "nothing to filter" is said by the file, not assumed (build-inputs §2)."""
    if block.filter is None:
        raise InputError(
            f"panel {panel}: the pvar has no FILTER column; convert with "
            "`--make-pgen pvar-cols=filter` (build-inputs §2, §3)"
        )
    return np.array([value in PASSING_FILTERS for value in block.filter[start:stop]])


def _info(block: Records, start: int, stop: int, s: Settings) -> npt.NDArray[np.bool_]:
    """Filter 3: INFO > `info_min`, from the pvar INFO subfield R2 (Minimac) or INFO (IMPUTE).
    With `info_min` set, a pvar without them is refused: a sequenced panel passes None."""
    if s.info_min is None:
        return np.ones(stop - start, dtype=np.bool_)
    if block.info is None:
        raise InputError(
            f"panel {s.panel}: info_min = {s.info_min} needs an INFO column with R2 or INFO, and "
            "the pvar has none; a sequenced panel sets info_min to None (build-inputs §6)"
        )
    scores = [_info_score(block.info[at], block.ids[at], s.panel) for at in range(start, stop)]
    return np.array(scores, dtype=np.float64) > s.info_min


def _info_score(info: str, record: str, panel: str) -> float:
    """A record's INFO score: its R2 or its INFO subfield, exactly one of them."""
    fields = dict(item.split("=", 1) for item in info.split(";") if "=" in item)
    found = [key for key in _INFO_KEYS if key in fields]
    if len(found) != 1:
        raise InputError(
            f"panel {panel}: record {record}'s INFO must hold one of R2 or INFO, not "
            f"{' and '.join(found) or 'neither'} (build-inputs §6)"
        )
    return _number(fields[found[0]], f"record {record}'s {found[0]}", panel)


def _number(text: str, what: str, panel: str) -> float:
    try:
        return float(text)
    except ValueError as bad:
        raise InputError(f"panel {panel}: {what} is not a number: {text!r}") from bad


def _close_pending(state: Pass) -> None:
    """Turn the chromosome being read into its Variant Set (each record's CPRA, one record per
    CPRA, the engine's order) and add it, with its PC Check windows when the build scans."""
    pending, state.pending = state.pending, None
    if pending is None or not pending.ids:
        return
    formed = _cpras(pending, state)
    kept = [i for i, o in enumerate(formed) if o is not None]
    _refuse_shared(pending, formed, kept, state.panel)
    identities = cast(list[CpraIdentity], formed)
    order = sorted(kept, key=lambda i: alid_sort_key(identities[i].cpra))
    found = _chromosome_of(pending, identities, order)
    state.chromosomes.append(found)
    if _scans(state, pending.name):
        _scan(state, pending, found, order)


def _cpras(pending: _Pending, state: Pass) -> list[CpraIdentity | None]:
    """Each pending record's CPRA, or None where it forms none, counted under its status (ld-store
    §2; ADR 0111). SNVs go to `to_cpra_snvs` at once; every other record to `to_cpra`, both with
    the pvar's REF declared, so the record's ALT is the CPRA's ALT."""
    genome = state.settings.genome
    out: list[CpraIdentity | None] = [None] * len(pending.alleles)
    snvs = [i for i, (_, _, ref, alt) in enumerate(pending.alleles) if len(ref) == len(alt) == 1]
    if snvs:
        answer = _snvs(pending, snvs, genome)
        for at, i in enumerate(snvs):
            out[i] = _identity(answer.result(at), state)
    rest = sorted(set(range(len(pending.alleles))) - set(snvs))
    for i in rest:
        chrom, position, ref, alt = pending.alleles[i]
        result = to_cpra(chrom, position, ref, alt, sequence=genome, declared_ref="a1")
        out[i] = _identity(result, state)
    return out


def _snvs(pending: _Pending, snvs: list[int], genome: CpraGenome) -> CpraSnvs:
    """`to_cpra_snvs`' answer for the pending records `snvs`, each REF declared."""
    pos = np.array([pending.alleles[i][1] for i in snvs], dtype=np.int64)
    refs = np.frombuffer("".join(pending.alleles[i][2] for i in snvs).encode(), np.uint8)
    alts = np.frombuffer("".join(pending.alleles[i][3] for i in snvs).encode(), np.uint8)
    declared = np.full(len(snvs), DECLARED_REF_CODES["a1"], dtype=np.int64)
    return to_cpra_snvs(pending.name, pos, refs, alts, declared, genome=genome)


def _identity(result: CpraResult, state: Pass) -> CpraIdentity | None:
    """A formed CPRA as the Variant Set holds it, or None, counted under the status, for one that
    did not form."""
    if result.status is not CpraStatus.OK:
        state.dropped[result.status.value] += 1
        return None
    assert result.cpra and result.chrom and result.pos and result.ref and result.alt
    if result.a1_is_alt:  # pragma: no cover - REF is declared as a1, so a1 is never ALT
        raise RuntimeError(f"{result.cpra}: the declared REF came back as ALT")
    return CpraIdentity(result.chrom, result.pos, result.cpra, result.ref, result.alt)


def _refuse_shared(
    pending: _Pending, formed: list[CpraIdentity | None], kept: list[int], panel: str
) -> None:
    """Refuse two records with one CPRA, naming them: an insertion and a deletion are two CPRAs,
    so only a duplicated record, or two spellings of one indel, can share one, and nothing says
    which genotypes are the variant's (build-inputs §6)."""
    seen: dict[str, int] = {}
    for i in kept:
        identity = formed[i]
        assert identity is not None
        if identity.cpra in seen:
            raise InputError(
                f"panel {panel}: records {pending.ids[seen[identity.cpra]]} and {pending.ids[i]} "
                f"are both {identity.cpra} once normalised against the Byte Genome; a Variant Set "
                "holds one record per CPRA (build-inputs §6)"
            )
        seen[identity.cpra] = i


def _scan(state: Pass, pending: _Pending, found: Chromosome, order: list[int]) -> None:
    """The PC Check's windows of the chromosome `found`, reading each window's genotypes from
    the open fileset when it is scanned, so no chromosome's genotypes are held (ogld#25)."""
    reader = state.reader
    if reader is None:  # pragma: no cover - the pass opens the fileset before it closes a run
        raise RuntimeError("the PC Check scans a chromosome while no fileset is open")
    common = np.concatenate(pending.common)[order]

    def read(rows: npt.NDArray[np.intp]) -> npt.NDArray[np.float32]:
        return reader.rows(found.rows[rows]).astype(np.float32)

    state.windows[found.name] = pc_check.stream_windows(
        found.name,
        found.position,
        common,
        read,
        state.samples,
        threads=state.settings.threads,
    )


def _chromosome_of(pending: _Pending, oriented: list[CpraIdentity], order: list[int]) -> Chromosome:
    """The records `order` picks, in that order, as a chromosome's Variant Set; ALT's frequency
    is over the kept samples' allele copies (ADR 0109)."""
    frequency = np.concatenate(pending.alt_sum)[order] / np.concatenate(pending.total)[order]
    return Chromosome(
        pending.name,
        pending.fileset,
        np.concatenate(pending.rows)[order].astype(np.int64),
        [pending.ids[i] for i in order],
        [oriented[i] for i in order],
        frequency,
    )
