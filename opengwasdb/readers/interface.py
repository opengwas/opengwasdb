"""The Source Reader interface (issues #19, #20, #21, #56).

`opengwasdb-stores` declares one `source_reader_capability` string per Source
Collection (ADR-0009, e.g. `"opengwasdb.gwas-vcf"`). This module defines the
interface that string resolves to (see `opengwasdb.readers.registry`): every
projection of a source the pipeline reads, each in the source's declared
assembly unless the reader was opened aligned to another:

- `stream_variants`, every variant, for a builder's union-variant pass;
- `stream_associations`, one association per row, for Variant Routing's Pass 2;
- `stream_batches`, the same associations as columns with each row's ALID,
  for a Ragged build;
- `stream_metric_chunks`, identity and statistics in blocks, for the resolver;
- `extract_at_sites`, A1 frequency and SE at requested sites, for ancestry
  assignment and phenotype-SD estimation.

Every reader presents them from its rows through `opengwasdb.readers.rows`, so
each is oriented to A1 by one rule. The interface is structural
(`typing.Protocol`), not an ABC: every reader and `FakeReader` satisfy it
without a shared base class.

A reader may also offer `stream_association_batches` (`BatchedReader`, issue
#318): its associations as `AssociationBatch` columns, parsed a block at a
time rather than built one association at a time. Pass 2 routes a reader's
batches when it offers them (`association_batches`), and its associations one
at a time otherwise. The per-row stream stays the reference: a reader's
batches hold exactly its associations, in order, bit for bit, and fill the
same `StreamTally`.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import numpy as np

from opengwasdb.model.enums import StoredEffectScale
from opengwasdb.model.imputation_score import (
    ImputationScoreDeclaration as ImputationScoreDeclaration,
)
from opengwasdb.model.imputation_score import ImputationScoreKind as ImputationScoreKind
from opengwasdb.stats import FrequencyTally
from opengwasdb.variants.normalise import IdentityFaults

if TYPE_CHECKING:
    from opengwasdb.readers.rows import MetricsChunk, ReaderBatch

#: A ``CHROM POS`` file of the sites an extraction asks for, or none.
RegionsFile = str | Path | None


class ImputationScoreStatus(StrEnum):
    """A score's validity, independently of whether an association has an effect.

    `USABLE` and `OUT_OF_RANGE` both carry a finite number (stores #176): the
    filter compares either against a threshold, so `OUT_OF_RANGE` is a recorded
    fact about where the number sits, not a reason to drop the row. `UNDECLARED`,
    `MISSING`, `MALFORMED` and `NONFINITE` carry no number and are retained.
    """

    UNDECLARED = "undeclared"
    USABLE = "usable"
    MISSING = "missing"
    MALFORMED = "malformed"
    NONFINITE = "nonfinite"
    OUT_OF_RANGE = "out_of_range"


@dataclass(frozen=True)
class ImputationScore:
    value: float | None = None
    status: ImputationScoreStatus = ImputationScoreStatus.UNDECLARED


def parse_imputation_score(value: str | None, *, declared: bool) -> ImputationScore:
    """Parse a declared score, without substituting a default (stores #176).

    Any finite number is a usable score, whatever its value: a score above 1 is
    usable and passes any threshold <= 1, and a negative score is usable and
    falls below any positive threshold. `OUT_OF_RANGE` therefore records the
    fact that a finite score lies outside [0, 1] -- nothing more; it is not a
    disposition that drops the row.
    """
    if not declared:
        return ImputationScore()
    if value is None or value.strip() in ("", ".", "NA", "#NA", "NaN", "nan", "None"):
        return ImputationScore(status=ImputationScoreStatus.MISSING)
    try:
        number = float(value)
    except ValueError:
        return ImputationScore(status=ImputationScoreStatus.MALFORMED)
    if not np.isfinite(number):
        return ImputationScore(status=ImputationScoreStatus.NONFINITE)
    if 0.0 <= number <= 1.0:
        return ImputationScore(number, ImputationScoreStatus.USABLE)
    return ImputationScore(number, ImputationScoreStatus.OUT_OF_RANGE)


class ReferenceAllele(StrEnum):
    """Whether a tabular source's `ref` column is the genome's reference allele.

    Declared, never inferred: a Column Map's allele convention says it (`REF`
    for a `ref_alt_effect_is_alt` map such as FinnGen's, `UNDECLARED` for one
    that names an effect allele and another that need not be the reference),
    and `tabular.declared_reference` turns it into the `DeclaredReference` the
    read places indels by. An indel's ALID is formed from the declaration when
    the row is read (ADR 0079), and one whose source declares none is dropped
    there. Every other reader applies its format's declaration as it reads a
    row, and no association or batch carries it (#318).
    """

    UNDECLARED = "undeclared"
    REF = "ref"


@dataclass(frozen=True)
class ReaderAssociation:
    """One source association's position, effect, and precision.

    `ref`/`alt` are the source's own allele labelling, case included, not
    reordered to canonical A1/A2 -- `z` is already sign-corrected to the ALID's
    A1 every reader in this package forms (`alid_alleles`: the two sorted, or an
    indel's reference allele, which is then `ref`), the two compared upper-cased
    (`opengwasdb.variants.normalise.identity_allele`, spec §4: a lower-case base
    is the same base). `z` is NaN for a source row that
    reports no effect: such a row is not an association, and Association
    Admission drops and logs it (`effect_missing`). `eaf` follows `z`: it is
    the frequency of the *stored* effect allele, so a reader that negated `z`
    also stores `1 - af` (ADR 0036). None where the source reports no usable
    frequency -- never fabricated, and never a substitute 0.5. There is no
    `analysis_id`: a source file may cover one Analysis (GWAS-VCF) or many (a
    multi-analysis tabular file), so identity assignment stays the caller's
    responsibility. `stored_effect_scale` is likewise never derived from the
    source file itself (issue #17): it is Analytical Metadata a reader
    receives from its caller (ultimately the build manifest, validated
    against issue #16's schema) and attaches to every association it yields.
    """

    chromosome: str
    position: int
    ref: str
    alt: str
    z: float
    se: float
    stored_effect_scale: StoredEffectScale
    eaf: float | None = None
    # Present only with an independent provider-backed declaration (#175).
    imputation_score: ImputationScore = ImputationScore()
    #: The row's own declaration (`SourceRow.declared`), which `batched` carries onto
    #: its batch; None where the reader says it of every row or not at all (#517).
    declared: bool | None = None
    #: A row its harmoniser placed nowhere (`hm_code` 14–16, #410), read at its raw
    #: position only for a build that checks it against dbSNP (`SourceRow.unplaced`, #542).
    unplaced: bool = False
    #: Such a row's own rsid (`SourceRow.rsid`), by which Pass 2 judges it; ``""`` where it
    #: carries none, and for every row that is not one (#542).
    unplaced_rsid: str = ""
    #: The row's own sample size (`SourceRow.n`), None where it reports none (ADR 0117).
    n: float | None = None

    def __post_init__(self) -> None:
        # An unusable `se` (NaN, not positive, not finite) is the source's, as
        # read: Association Admission drops and logs the row.
        if self.eaf is not None and not 0.0 <= self.eaf <= 1.0:
            raise ValueError(f"eaf must be in [0, 1], got {self.eaf!r}")


@dataclass(frozen=True)
class SourceVariant:
    """One variant a source names, with the source's own identifier for it.

    `chromosome`/`position`/`ref`/`alt` are the source's own labelling, same
    as `ReaderAssociation`. `rsid` is whatever identifier the source records
    for the row -- blank when it records none, never fabricated.

    A dataclass rather than the bare 4-tuple this used to be (issue #109):
    Dense and Hybrid builds discarded rsids entirely because the variant
    stream had nowhere to carry them, so every rsid lookup against those
    stores returned an empty result indistinguishable from "no association."
    Dedup by `site`, not by the whole record -- two rows for one variant may
    disagree on the identifier without being two different variants.
    """

    chromosome: str
    position: int
    ref: str
    alt: str
    rsid: str = ""
    #: Whether the source declares this row's `ref` the genome's reference (GWAS-VCF's
    #: REF, FinnGen's `ref`, a harmonised GWAS-SSF row's `hm_code`), False where it
    #: declares neither allele, and None where the reader has not said: a 0.4.0 build
    #: refuses such a site rather than assume either (spec §4.0; #517).
    declared: bool | None = None
    #: A row its harmoniser placed nowhere (`hm_code` 14–16, #410), which a reader yields
    #: only when asked to flag such rows rather than drop them (`flag_unplaced`): Pass 1
    #: notes it as its own sighting, outside the site union, settled once ordinary routing
    #: is final (`routing.unplaced`, #542).
    unplaced: bool = False

    @property
    def site(self) -> tuple[str, int, str, str]:
        """The variant's identity, independent of what the source calls it."""
        return (self.chromosome, self.position, self.ref, self.alt)


@dataclass(frozen=True)
class SiteMetrics:
    """A1-oriented allele frequency and standard error at one canonical site."""

    af: float
    se: float

    def __post_init__(self) -> None:
        if not 0.0 <= self.af <= 1.0:
            raise ValueError(f"af must be in [0, 1], got {self.af!r}")
        if self.se < 0:
            raise ValueError(f"se must be non-negative, got {self.se!r}")


@dataclass
class StreamTally:
    """What one Source Reader stream did to the rows it read, for Association
    Admission to record (issue #357): the rows it dropped because no ALID can
    spell their identity (#365), the reported frequencies it made absent (D7),
    and the indels a GWAS-SSF harmoniser code placed (#381)."""

    faults: IdentityFaults = field(default_factory=IdentityFaults)
    frequencies: FrequencyTally = field(default_factory=FrequencyTally)
    indel_rows_kept_by_hm_code: int = 0


class SourceReader(Protocol):
    """One Source Format's reader: every projection of one source."""

    def stream_associations(self, tally: StreamTally | None = None) -> Iterator[ReaderAssociation]:
        """Yield every association in the source, oriented per ReaderAssociation.

        A row whose identity is malformed (a missing chromosome, an allele
        outside A, C, G and T) is not yielded. ``tally``, given, names each
        such row, and counts the reported frequencies the stream made absent
        because they lie outside (0, 1) (issue #357: D7, #365).
        """
        ...

    @property
    def sample_size_column(self) -> str | None:
        """The source column each row's N is read from, as the source spells it (a
        GWAS-SSF's `n`, a Column Map's provider column, a GWAS-VCF's `SS`): what a Dense
        build's `provenance.sample_size` names. None where the reader reads no N: a format
        with no N column, a source without one, or an Analysis whose manifest says it is
        not a sample size (`sample_size_column_exclusion_reason`, ADR 0117)."""
        ...

    def stream_variants(self) -> Iterator[SourceVariant]:
        """Yield a `SourceVariant` for every biallelic variant in the source,
        independent of whether it carries a usable association.

        A superset of what :meth:`stream_associations` yields positions for --
        a record dropped there for an invalid/missing effect size or SE may
        still belong on a builder's union-variant axis (issue #20), so callers
        needing full variant coverage use this rather than filtering
        :meth:`stream_associations` themselves.
        """
        ...

    def stream_batches(self, tally: StreamTally | None = None) -> Iterator[ReaderBatch]:
        """`stream_associations`' rows as columns, in blocks, in the same order.

        The same z, SE and frequency on A1, with each row's ALID, its alleles
        as the source spells them, its place in the source and its rsid;
        ``tally`` as `stream_associations` fills it.
        """
        ...

    def stream_metric_chunks(self) -> Iterator[MetricsChunk]:
        """Every row naming a variant, with its statistics, a block at a time.

        The resolver's projection: a row is kept with whatever statistics it
        has, so ancestry assignment and phenotype-SD estimation each apply
        their own eligibility rule.
        """
        ...

    def extract_at_sites(
        self, alids: Iterable[str], *, region: str | None = None, regions_file: RegionsFile = None
    ) -> dict[str, SiteMetrics]:
        """Return `{canonical_alid: SiteMetrics}` for the requested sites found
        in the source. A requested alid absent from the result was not found
        or was dropped (palindromic, unparseable AF/SE, ...) -- callers must
        not assume every requested alid comes back.

        ``region`` restricts the extraction to one chromosome of the source, as
        the source names it. ``regions_file`` is a ``CHROM POS`` file of the
        requested sites' positions, built once by a caller extracting from many
        sources: a reader that can seek by position reads only those, and any
        other reads the whole source, with the same answer.
        """
        ...


@dataclass(frozen=True)
class AssociationBatch:
    """A block of one Source Reader's associations as columns, before routing.

    The columnar form of `ReaderAssociation`: the same rows, in the reader's
    order, each column as an association holds it. ``chromosome`` and
    ``position`` are the identity rule's; ``ref`` and ``alt`` are the source's
    own spelling, case included (ADR 0075); ``z`` and ``eaf`` are on A1;
    ``se`` is the reported one, possibly unusable. ``eaf`` and
    ``imputation_score`` are NaN where the association has none, and
    ``imputation_status`` is each score's status. Variant Routing's Pass 2
    routes one, and Association Admission judges it before any row is matched.

    Unlike a Ragged build's `ReaderBatch`, it names no ALID and no rsid: Pass 2
    matches a row by its Routing Key, so it never forms either. Every column
    is positionally parallel, and a ragged batch is refused.
    """

    chromosome: Sequence[str]
    position: Sequence[int]
    ref: Sequence[str]
    alt: Sequence[str]
    z: np.ndarray
    se: np.ndarray
    eaf: np.ndarray
    imputation_score: np.ndarray
    imputation_status: np.ndarray
    #: Each row's declaration (`SourceVariant.declared`): whether its source declares its
    #: `ref` the reference. None where the batch does not say, which a 0.4.0 build refuses
    #: for a row of a tuple routed per declaration (#517), and nothing else reads.
    declared: np.ndarray | None = None
    #: Each row's `ReaderAssociation.unplaced` (#542): None where no row is one, which is
    #: every batch of a reader not asked to flag them. Pass 2 keeps such a row only where
    #: it checks out against dbSNP (`RouteTable`), and drops it as `hm_unplaced` otherwise.
    unplaced: np.ndarray | None = None
    #: Each row's `ReaderAssociation.unplaced_rsid`, held exactly where ``unplaced`` is:
    #: Pass 2 judges each such row on its own rsid (#542).
    unplaced_rsid: Sequence[str] | None = None
    #: Each row's own sample size (`ReaderAssociation.n`), NaN where it reports none; None
    #: where no row of the batch reports one, which reads as every row missing (ADR 0117).
    n: np.ndarray | None = None

    def __post_init__(self) -> None:
        # One row filtered against another batch's mask either raises or, worse,
        # silently keeps the wrong rows, so a ragged batch is refused (stores #175).
        lengths = {len(values) for values in vars(self).values() if values is not None}
        if len(lengths) != 1:
            raise ValueError(
                f"association batch columns hold {sorted(lengths)} row(s); every "
                "column must hold the batch's rows"
            )

    def __len__(self) -> int:
        return len(self.z)

    def take(self, keep: np.ndarray) -> AssociationBatch:
        """The rows the boolean mask ``keep`` selects, in order.

        A column held as a list stays a list, so a batch built one association
        at a time keeps the Python values it was built from.
        """
        if bool(keep.all()):
            return self
        at = np.flatnonzero(keep)
        taken = {name: _taken(values, keep, at) for name, values in vars(self).items()}
        return replace(self, **taken)


def reader_declaration(reader: object) -> bool | None:
    """Whether ``reader``'s source declares every row's `ref` the genome's reference
    (`reference_declared`: GWAS-VCF's REF, FinnGen's `ref`, a Column Map's allele
    convention), False where it declares none of them, and None where it says so row by
    row or not at all: a 0.4.0 build then reads each row's own (`SourceVariant.declared`,
    `AssociationBatch.declared`) and refuses a row that says nothing (#517)."""
    declared = getattr(reader, "reference_declared", None)
    if declared is not None and not isinstance(declared, bool):
        raise TypeError(f"{type(reader).__name__}.reference_declared is {declared!r}, not a bool")
    return declared


class UndeclaredRows(ValueError):
    """A 0.4.0 build read a row whose reader says nothing of its declaration: each row is
    admitted or dropped under its own (spec §4.0, #517), never another source's."""


def reader_label(reader: object) -> str:
    """``reader`` as a refusal names it: its type, and its source where it holds one."""
    path = getattr(reader, "path", None)
    return type(reader).__name__ if path is None else f"{type(reader).__name__} ({path})"


def undeclared_rows(label: str, key: str) -> UndeclaredRows:
    """The refusal of a row ``label``'s reader gives no declaration (`UndeclaredRows`)."""
    return UndeclaredRows(
        f"{label} does not say whether {key}'s source declares its ref the reference; a "
        "0.4.0 build admits or drops each row under its own reader's declaration and "
        "never lends it another's (spec §4.0, #517)"
    )


def declared_batches(
    batches: Iterable[AssociationBatch], declared: bool | None, *, require: str | None = None
) -> Iterator[AssociationBatch]:
    """``batches``, each saying its rows' declaration: its own, else ``declared``, the
    reader's of every row (`reader_declaration`); None where neither says. ``require``,
    on a 0.4.0 build, names the reader, and a batch neither says is refused
    (`UndeclaredRows`)."""
    for batch in batches:
        if batch.declared is None and declared is not None:
            batch = replace(batch, declared=np.full(len(batch), declared, dtype=bool))
        yield batch if require is None else said_declarations(batch, require)


def said_declarations(batch: AssociationBatch, label: str) -> AssociationBatch:
    """``batch`` with each row's own declaration as a bool. A batch that says none, or a row
    whose entry is None or not a bool, is refused (`UndeclaredRows`), naming ``label``'s
    reader and the row: coercing it would read None as False, an undeclared source (#517)."""
    if batch.declared is None:
        if len(batch):
            raise undeclared_rows(label, _row_key(batch, 0))
        return batch
    values = np.asarray(batch.declared)
    if values.dtype == bool:
        return batch
    said = np.fromiter(
        (isinstance(value, bool | np.bool_) for value in values.tolist()), bool, len(values)
    )
    if not said.all():
        raise undeclared_rows(label, _row_key(batch, int(np.flatnonzero(~said)[0])))
    return replace(batch, declared=values.astype(bool))


def _row_key(batch: AssociationBatch, row: int) -> str:
    return f"{batch.chromosome[row]}:{batch.position[row]}:{batch.ref[row]}:{batch.alt[row]}"


def _taken(values: Any, keep: np.ndarray, at: np.ndarray) -> Any:
    if values is None:
        return None
    if isinstance(values, np.ndarray):
        return values[keep]
    return [values[index] for index in at.tolist()]


def batched(
    associations: Iterable[ReaderAssociation], *, rows: int, scores: bool = True
) -> Iterator[AssociationBatch]:
    """``associations`` as `AssociationBatch`es of up to ``rows`` rows, in order.

    How Pass 2 reads a reader that offers no batches of its own. Its columns
    are lists, filled one association at a time; ``scores=False`` leaves each
    association's imputation score uncollected and the batch carries every
    row's as undeclared, which saves Pass 2 about a fifth of its per-row time
    when the Analysis declared no score. Each row's own declaration
    (`ReaderAssociation.declared`) rides on its batch (`row_declarations`).
    """
    chroms: list[str] = []
    poss: list[int] = []
    refs: list[str] = []
    alts: list[str] = []
    zs: list[float] = []
    ses: list[float] = []
    eafs: list[float] = []
    values: list[float | None] = []
    statuses: list[ImputationScoreStatus] = []
    said: list[bool | None] = []
    unplaced: list[bool] = []
    rsids: list[str] = []
    sizes: list[float | None] = []
    for assoc in associations:
        said.append(assoc.declared)
        sizes.append(assoc.n)
        unplaced.append(assoc.unplaced)
        rsids.append(assoc.unplaced_rsid)
        chroms.append(assoc.chromosome)
        poss.append(assoc.position)
        refs.append(assoc.ref)
        alts.append(assoc.alt)
        zs.append(assoc.z)
        ses.append(assoc.se)
        eafs.append(math.nan if assoc.eaf is None else assoc.eaf)
        if scores:
            values.append(assoc.imputation_score.value)
            statuses.append(assoc.imputation_score.status)
        if len(zs) >= rows:
            batch = _listed(chroms, poss, refs, alts, (zs, ses, eafs), values, statuses)
            yield replace(
                batch, declared=row_declarations(said), n=row_sample_sizes(sizes),
                **unplaced_rows(unplaced, rsids),
            )
            chroms, poss, refs, alts, zs, ses, eafs = [], [], [], [], [], [], []
            values, statuses, said, unplaced, rsids, sizes = [], [], [], [], [], []
    if zs:
        batch = _listed(chroms, poss, refs, alts, (zs, ses, eafs), values, statuses)
        yield replace(
            batch, declared=row_declarations(said), n=row_sample_sizes(sizes),
            **unplaced_rows(unplaced, rsids),
        )


def unplaced_rows(flags: Sequence[bool], rsids: Sequence[str]) -> dict[str, Any]:
    """A batch's `AssociationBatch.unplaced` and ``unplaced_rsid`` from its rows' own:
    None where no row is one, else one entry a row (#542)."""
    if not any(flags):
        return {"unplaced": None, "unplaced_rsid": None}
    return {"unplaced": np.asarray(flags, dtype=bool), "unplaced_rsid": list(rsids)}


def row_sample_sizes(sizes: Sequence[float | None]) -> np.ndarray | None:
    """A batch's sample sizes from its rows' own: None where no row reports one, else one
    `float64` a row, NaN where the row reports none (ADR 0117). None and all-NaN read alike."""
    if all(size is None for size in sizes):
        return None
    return np.array([math.nan if size is None else size for size in sizes], dtype=np.float64)


def row_declarations(said: Sequence[bool | None]) -> np.ndarray | None:
    """A batch's declarations from its rows' own: None where no row says one (its reader
    says it of every row, or nothing), else one entry a row, a row that says nothing kept
    as None for `said_declarations` to refuse, never read as False (#517)."""
    if all(value is None for value in said):
        return None
    if all(isinstance(value, bool) for value in said):
        return np.asarray(said, dtype=bool)
    return np.asarray(said, dtype=object)


def _listed(
    chroms: list[str],
    poss: list[int],
    refs: list[str],
    alts: list[str],
    statistics: tuple[list[float], list[float], list[float]],
    values: list[float | None],
    statuses: list[ImputationScoreStatus],
) -> AssociationBatch:
    """One batch from its lists; with no statuses collected, every score undeclared."""
    zs, ses, eafs = statistics
    if statuses:
        score = np.asarray(values, dtype=np.float64)
        status = np.asarray(statuses, dtype=object)
    else:
        score = np.full(len(zs), np.nan)
        status = np.full(len(zs), ImputationScoreStatus.UNDECLARED, dtype=object)
    return AssociationBatch(
        chromosome=chroms,
        position=poss,
        ref=refs,
        alt=alts,
        z=np.asarray(zs, dtype=np.float64),
        se=np.asarray(ses, dtype=np.float64),
        eaf=np.asarray(eafs, dtype=np.float64),
        imputation_score=score,
        imputation_status=status,
    )


@runtime_checkable
class BatchedReader(Protocol):
    """A Source Reader that also reads its associations as columns (#318).

    `stream_association_batches` yields `stream_associations`' associations as
    `AssociationBatch`es: the same rows in the same order, bit for bit, with
    the same rows dropped and the same ``tally``. The per-row stream is the
    reference the batches are held to.
    """

    def stream_association_batches(
        self, tally: StreamTally | None = None
    ) -> Iterator[AssociationBatch]: ...


def association_batches(
    reader: SourceReader, tally: StreamTally
) -> Iterator[AssociationBatch] | None:
    """``reader``'s own association batches, or ``None`` for a reader that offers
    none, which Pass 2 reads one association at a time."""
    if isinstance(reader, BatchedReader):
        return reader.stream_association_batches(tally)
    return None


def site_metrics_arrays(sites: dict[str, SiteMetrics]) -> tuple[np.ndarray, np.ndarray]:
    """``(se, af)`` arrays from an :meth:`SourceReader.extract_at_sites` result.

    The shape :func:`opengwasdb.build.phenotype_sd.estimate_phenotype_sd` needs
    (issue #21) -- the one adapter between the reader interface and the
    estimator, so ancestry assignment (`{alid: af}`) and SD estimation
    (`se`/`af` arrays) share the same underlying extraction call rather than
    each reshaping it independently.
    """
    se = np.fromiter((m.se for m in sites.values()), dtype=np.float64, count=len(sites))
    af = np.fromiter((m.af for m in sites.values()), dtype=np.float64, count=len(sites))
    return se, af


def af_only(sites: dict[str, SiteMetrics]) -> dict[str, float]:
    """``{alid: af}`` from an :meth:`SourceReader.extract_at_sites` result --
    the shape :func:`opengwasdb.ancestry.mixture.assign_ancestry` needs.
    Ancestry assignment has no use for `se`, but the extraction it drives is
    the same combined AF+SE call SD estimation uses (issue #21)."""
    return {alid: metrics.af for alid, metrics in sites.items()}
