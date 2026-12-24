"""The rows every Source Reader reads, and the projections built from them.

Each Source Format's reader parses its source into rows -- a `SourceRow` per
association, oriented by `opengwasdb.variants.normalise` and carrying the
source's own effect allele's statistics -- and this module presents them:

- `stream_associations`, one `ReaderAssociation` per row, which Variant
  Routing's Pass 2 and phenotype-SD estimation read;
- `stream_batches`, the same associations as columns (`ReaderBatch`), which a
  Ragged build hands to Association Admission and stores;
- `stream_variants`, each row's variant and rsid;
- `metrics_chunks_from_rows`, the resolver's block form (`MetricsChunk`);
- `extract_at_sites`, A1 frequency and SE at requested sites.

Every one orients through `opengwasdb.readers.orientation`, so a flipped row's
z is negated and its frequency complemented in one place. A reader with a
faster path for one projection (a column-projected scan, a byte-level variant
loop) keeps it, held to these by parity tests.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Collection, Iterable, Iterator, KeysView, Sequence
from dataclasses import dataclass, field, replace
from typing import TypeVar, cast

import numpy as np
from numpy.typing import DTypeLike

from opengwasdb.model.enums import StoredEffectScale
from opengwasdb.readers.interface import (
    ImputationScore,
    ImputationScoreStatus,
    ReaderAssociation,
    SiteMetrics,
    SourceVariant,
    row_declarations,
    row_sample_sizes,
    undeclared_rows,
)
from opengwasdb.readers.orientation import a1_frequencies, is_palindromic, swap, swap_one
from opengwasdb.store_reader.alid import parse_canonical_alid
from opengwasdb.store_reader.identity import normalise_chromosome
from opengwasdb.variants.assembly_gaps import site_arrays

__all__ = [
    "DEFAULT_CHUNK_ROWS",
    "MetricsChunk",
    "ReaderBatch",
    "SourceRow",
    "TabularMetricsRow",
    "extract_at_sites",
    "metrics_chunks_from_rows",
    "stream_associations",
    "stream_batches",
    "stream_variants",
]


@dataclass(frozen=True)
class TabularMetricsRow:
    """One source row's variant identity and the statistics both pre-build
    annotation stages read (issue #207).

    The parent of :class:`SourceRow`, which adds the source's own identifiers
    for the row and the z it reports. The split is not cosmetic: the one-pass resolver
    reads a genome-wide file per Analysis and never looks at an rsid, so the
    metrics projection does not pay for the identifier columns or for decoding
    them -- and a row shape that could not name an rsid is not a row shape
    anything else should be handed.

    ``af_alt`` is the source's own frequency for its own effect allele -- not
    A1-oriented, which is why ``flipped`` travels beside it (ADR 0036). ``ref``
    and ``alt`` are the source's own labels, verbatim.
    """

    chromosome: str
    position: int
    ref: str
    alt: str
    alid: str
    flipped: bool
    af_alt: float | None
    beta: float | None
    se: float | None
    imputation_score: ImputationScore = ImputationScore()
    #: Which columns the row's own values came from (stores #176), carried here
    #: so the blocked projection built from `metrics_chunks_from_rows` reports
    #: the same provenance the projections themselves do.
    effect_from_odds_ratio_fallback: bool = False
    se_from_ci: bool = False
    se_from_p_value: bool = False
    #: The source's own two-sided p-value for the row, as the file wrote it:
    #: finite or `None`, with no range rule applied (a `0` and a `1.5` are both
    #: reported). The resolver compares it with the z-score a build would store
    #: (#345), so a reader that has no p-value reports `None`, never a stand-in.
    p_value: float | None = None


#: Rows per block. Peak memory is a block's ALID strings rather than the whole
#: source, so this is the knob that bounds a resolver worker's footprint: 50,000
#: costs about 23 MB against a genome-wide source where 1,000,000 costs 359 MB,
#: and measures fractionally *faster* for it (issue #209).
DEFAULT_CHUNK_ROWS = 50_000


#: Any row the presenters read: a metrics row or a full `SourceRow`.
RowT = TypeVar("RowT", bound="TabularMetricsRow")


@dataclass(frozen=True)
class MetricsChunk:
    """A block of projected source rows held as columns (issue #209).

    The column-oriented counterpart of :class:`TabularMetricsRow`: the same
    projection over many rows at once, so the resolver's per-row Python cost --
    a frozen dataclass, an f-string ALID and six parse calls for every row of a
    genome-wide file -- becomes a handful of array operations per block. Only
    rows naming a usable canonical variant are present, which is exactly the set
    `stream_projected_metrics` yields, in the same order.

    `palindromic` travels instead of the source's own `ref`/`alt` labels because
    deciding strand ambiguity is the only thing those labels are read for. It is
    computed from the *verbatim* labels, as `is_palindromic` is given them
    row-wise -- not from the normalised alleles, which differ for a
    whitespace-padded cell. Matching the row-wise answer matters more than
    matching the tidier one.

    Absent statistics are `NaN`, never `0.0`. Each of `af_alt`, `beta` and `se`
    carries the usability rule its row-wise `parse_*` counterpart applies, so a
    value present here is one the row-wise path would also have reported.
    """

    alid: np.ndarray
    flipped: np.ndarray
    palindromic: np.ndarray
    af_alt: np.ndarray
    beta: np.ndarray
    se: np.ndarray
    imputation_score: np.ndarray = field(default_factory=lambda: np.array([], dtype="float64"))
    imputation_score_status: np.ndarray = field(default_factory=lambda: np.array([], dtype=object))
    #: Which column each row's effect and standard error came from (stores
    #: #176), one flag per row: `effect_from_odds_ratio_fallback` is a row whose
    #: `beta` was unusable and whose `odds_ratio` supplied the effect, and
    #: `se_from_ci` / `se_from_p_value` are the two derived standard errors.
    #: They are what the resolver's build-eligible counts report, so they cover
    #: exactly the rows `beta`/`se` carry values for.
    effect_from_odds_ratio_fallback: np.ndarray = field(
        default_factory=lambda: np.array([], dtype=bool)
    )
    se_from_ci: np.ndarray = field(default_factory=lambda: np.array([], dtype=bool))
    se_from_p_value: np.ndarray = field(default_factory=lambda: np.array([], dtype=bool))
    #: The source's own p-value per row, `NaN` where the file has none or the
    #: cell is not a finite number; no range rule is applied here (#345).
    p_value: np.ndarray = field(default_factory=lambda: np.array([], dtype="float64"))

    def __post_init__(self) -> None:
        _fill_default_arrays(self)

    def __len__(self) -> int:
        return int(self.alid.shape[0])

    def a1_frequency(self) -> np.ndarray:
        """Each row's frequency of its canonical A1, NaN where it reports none."""
        return a1_frequencies(self.flipped, self.af_alt)


#: Every `MetricsChunk` array a reader may leave out entirely, with the value it
#: is filled with when absent. One list, so the default fill and the alignment
#: check cannot cover different sets of arrays.
_CHUNK_DEFAULTS: tuple[tuple[str, object, object], ...] = (
    ("imputation_score", math.nan, None),
    ("imputation_score_status", ImputationScoreStatus.UNDECLARED, object),
    ("effect_from_odds_ratio_fallback", False, bool),
    ("se_from_ci", False, bool),
    ("se_from_p_value", False, bool),
    ("p_value", math.nan, None),
)


def _fill_default_arrays(chunk: MetricsChunk) -> None:
    """Fill each absent `MetricsChunk` array with its own "nothing to report" value.

    A blocked reader built before a field existed leaves its array empty: the
    score arrays (#175) and the effect/precision provenance (stores #176). What
    fills them is an absence -- `NaN`, `UNDECLARED`, `False` -- never a
    plausible measurement, so a reader that had nothing to say cannot be read as
    having said something. Every array's length is checked here, because the
    accumulation downstream indexes them against `alid`.
    """
    size = len(chunk.alid)
    for name, fill, dtype in _CHUNK_DEFAULTS:
        array = getattr(chunk, name)
        if not array.size and size:
            array = np.full(size, fill, dtype=dtype)
            object.__setattr__(chunk, name, array)
        if len(array) != size:
            raise ValueError(f"{name} must align with MetricsChunk.alid")


def metrics_chunks_from_rows(
    rows: Iterable[TabularMetricsRow], *, chunk_rows: int = DEFAULT_CHUNK_ROWS
) -> Iterator[MetricsChunk]:
    """Block a row-wise projection, for a reader that has no blocked one.

    The resolver accumulates from :class:`MetricsChunk` and only that, so there
    is one accumulation to get right rather than a fast one and a slow one that
    can disagree. A reader that can only yield rows pays for the blocking and
    gets the same answer (issue #209).
    """
    batch: list[TabularMetricsRow] = []
    for row in rows:
        batch.append(row)
        if len(batch) >= chunk_rows:
            yield _chunk_of_rows(batch)
            batch = []
    if batch:
        yield _chunk_of_rows(batch)


def _score_chunk_arrays(rows: list[TabularMetricsRow]) -> tuple[np.ndarray, np.ndarray]:
    return (
        _row_array(rows, lambda row: _or_nan(row.imputation_score.value), "float64"),
        _row_array(rows, lambda row: row.imputation_score.status, object),
    )


def _row_array(
    rows: Sequence[RowT],
    value: Callable[[RowT], object],
    dtype: DTypeLike,
) -> np.ndarray:
    """One chunk array, from a row-wise projection's rows, in row order."""
    return np.array([value(row) for row in rows], dtype=dtype)


def _chunk_of_rows(rows: list[TabularMetricsRow]) -> MetricsChunk:
    scores, statuses = _score_chunk_arrays(rows)
    return MetricsChunk(
        alid=_row_array(rows, lambda row: row.alid, object),
        flipped=_row_array(rows, lambda row: row.flipped, bool),
        palindromic=_row_array(rows, lambda row: is_palindromic(row.ref, row.alt), bool),
        af_alt=_row_array(rows, lambda row: _or_nan(row.af_alt), "float64"),
        beta=_row_array(rows, lambda row: _or_nan(row.beta), "float64"),
        se=_row_array(rows, lambda row: _or_nan(row.se), "float64"),
        imputation_score=scores,
        imputation_score_status=statuses,
        # The row's own provenance travels with it, so a reader that can only
        # yield rows still reports the resolver's counts from the same values
        # the blocked projection would (stores #176).
        effect_from_odds_ratio_fallback=_row_array(
            rows, lambda row: row.effect_from_odds_ratio_fallback, bool
        ),
        se_from_ci=_row_array(rows, lambda row: row.se_from_ci, bool),
        se_from_p_value=_row_array(rows, lambda row: row.se_from_p_value, bool),
        p_value=_row_array(rows, lambda row: _or_nan(row.p_value), "float64"),
    )


def _or_nan(value: float | None) -> float:
    return math.nan if value is None else value


@dataclass(frozen=True)
class SourceRow(TabularMetricsRow):
    """One source row, as every Source Format's reader hands it to the presenters.

    :class:`TabularMetricsRow` plus what only some projections read:

    - ``rsid``, the source's own rs identifier for the row, blank when it records
      none, never fabricated;
    - ``z``, a z the source reports itself (GWAS-VCF's ``EZ``, or ``ES/SE`` where it
      reports no ``EZ``), so a stored z is the reported one rather than rebuilt as
      ``beta / se``. ``None`` where the source reports none, and the association's z
      is then ``beta / se``;
    - ``source_id``, the row's identifier as the source spells it, blank when the
      format names none.

    Its ``beta`` is the effect the row reports, an infinite one included, which
    gives the association an infinite z for Association Admission to drop (D4);
    the metrics projections read an infinite beta as absent.
    """

    rsid: str = ""
    z: float | None = None
    source_id: str = ""
    #: Whether the row's source declares its `ref` the reference, for a format that says
    #: so row by row (a harmonised GWAS-SSF row's `hm_code`, #517); None where the reader
    #: says it of every row (`interface.reader_declaration`) or not at all.
    declared: bool | None = None
    #: A row its harmoniser placed nowhere (`hm_code` 14–16, #410), yielded at its raw
    #: position only by a reader asked to flag such rows (#542); every other reader drops it.
    unplaced: bool = False
    #: The row's own sample size as its source reports it (any finite number), None where
    #: the row reports none or its source has no N column (ADR 0117). Never estimated.
    n: float | None = None


def _association_z(row: SourceRow) -> float:
    """The row's z in its own orientation: the reported one, else ``beta / se``.

    NaN where it has neither an effect nor a usable SE: such a row is not an
    association, and Association Admission drops and logs it.
    """
    if row.z is not None:
        return row.z
    if row.beta is None or row.se is None:
        return math.nan
    return row.beta / row.se


def stream_associations(
    rows: Iterable[SourceRow], stored_effect_scale: StoredEffectScale
) -> Iterator[ReaderAssociation]:
    """Each row as a `ReaderAssociation`, oriented to A1 by `swap_one`.

    A row with no usable SE has a NaN SE, and one with no effect a NaN z, for
    Association Admission to drop and log; a reader recovers an SE it can (a
    CI, a p) before this.
    """
    # Each association is built without its frozen ``__init__``: a Dense or
    # Hybrid build routes one per source row, and the ``__init__`` with its
    # frequency check is half of what the stream costs. The check cannot fail
    # here, since ``eaf`` is `parse_af`'s value, inside (0, 1), or its
    # complement, so one dictionary update gives the same value.
    new, set_dict = object.__new__, object.__setattr__
    for row in rows:
        reported = row.z
        if reported is None:
            beta, se = row.beta, row.se
            reported = math.nan if beta is None or se is None else beta / se
        z, eaf = swap_one(row.flipped, reported, row.af_alt)
        association = new(ReaderAssociation)
        set_dict(
            association,
            "__dict__",
            {
                "chromosome": row.chromosome,
                "position": row.position,
                "ref": row.ref,
                "alt": row.alt,
                "z": z,
                "se": math.nan if row.se is None else row.se,
                "stored_effect_scale": stored_effect_scale,
                "eaf": eaf,
                "imputation_score": row.imputation_score,
                "declared": row.declared,
                "unplaced": row.unplaced,
                "unplaced_rsid": row.rsid if row.unplaced else "",
                "n": row.n,
            },
        )
        yield association


def stream_variants(rows: Iterable[SourceRow]) -> Iterator[SourceVariant]:
    """Each row's variant, in the source's own labelling, with its rsid."""
    for row in rows:
        yield SourceVariant(
            chromosome=row.chromosome,
            position=row.position,
            ref=row.ref,
            alt=row.alt,
            rsid=row.rsid,
            unplaced=row.unplaced,
        )


def extract_at_sites(
    rows: Iterable[SourceRow], alids: Iterable[str], *, region: str | None = None
) -> dict[str, SiteMetrics]:
    """Each requested site's A1 frequency and SE, from the rows that report both.

    A palindromic pair is left out, since nothing puts its frequency on a
    strand; a later row wins a repeated ALID. ``region`` keeps only the rows
    on that chromosome.
    """
    wanted = alids if isinstance(alids, (set, frozenset, dict, KeysView)) else set(alids)
    if not wanted:
        return {}
    if region is not None:
        chromosome = normalise_chromosome(region)
        rows = (row for row in rows if row.chromosome == chromosome)
    return _sites(rows, wanted)


def _sites(rows: Iterable[SourceRow], wanted: Collection[str]) -> dict[str, SiteMetrics]:
    result: dict[str, SiteMetrics] = {}
    for row in rows:
        if row.alid not in wanted or row.af_alt is None or row.se is None:
            continue
        if is_palindromic(row.ref, row.alt):
            continue
        _z, af = swap_one(row.flipped, math.nan, row.af_alt)
        result[row.alid] = SiteMetrics(af=cast(float, af), se=row.se)
    return result


@dataclass(frozen=True)
class ReaderBatch:
    """A block of one Source Reader's associations as columns, oriented to A1.

    The columnar form of `stream_associations`: the same rows, in the same order,
    with the same z, SE and frequency, for a builder that judges and stores them
    a block at a time. Every array is positionally parallel.

    - ``alid``: each row's canonical ALID, in the reader's declared assembly. No
      caller forms it again.
    - ``source_row``: the row's place among the rows the reader yields, counted
      from 0, or for a BESD probe the `.esi` row its variant is on.
    - ``flipped``: whether the source's effect allele is A2, so `swap` put ``z``
      and ``eaf`` on A1. A lift that swaps A1 and A2 again re-orients by it.
    - ``z``, ``se``, ``eaf``: NaN where the source reports none; the SE is the
      reported one, possibly unusable, for Association Admission to judge.
    - ``imputation_score`` and ``imputation_status``: the declared score's parse,
      NaN and `UNDECLARED` where the Analysis declares none.
    - ``rsid``: the source's rs identifier for the row's variant, ``""`` where none.
    - ``ref`` and ``alt``: the row's alleles as the source spells them, in its
      order, as its association carries them (ADR 0075). The ALID upper-cases
      them; the rsid harvest compares the names a site's spellings carry, so it
      reads these (#379).
    - ``key_prefix``: how a dropped row is named in Admission's log: by ALID when
      empty, else ``key_prefix`` and its ``source_row`` (``esi:12``).
    - ``declared``: each row's own declaration, for a format whose rows say it one by
      one (`SourceRow.declared`, a harmonised GWAS-SSF file's `hm_code`, #517); None
      where its reader says it of every row (`interface.reader_declaration`).
    - ``n``: each row's own sample size (`SourceRow.n`), NaN where it reports none; None
      where no row of the batch reports one (`interface.row_sample_sizes`, ADR 0117).
    """

    alid: np.ndarray
    source_row: np.ndarray
    flipped: np.ndarray
    z: np.ndarray
    se: np.ndarray
    eaf: np.ndarray
    imputation_score: np.ndarray
    imputation_status: np.ndarray
    rsid: np.ndarray
    ref: np.ndarray
    alt: np.ndarray
    key_prefix: str = ""
    declared: np.ndarray | None = None
    n: np.ndarray | None = None

    def __post_init__(self) -> None:
        if not len(self.ref) == len(self.alt) == len(self.alid):
            raise ValueError("ref and alt must each hold one allele per row of the batch")
        if self.n is not None and len(self.n) != len(self.alid):
            raise ValueError("n must hold one sample size per row of the batch")

    def __len__(self) -> int:
        return int(self.alid.shape[0])

    def take(self, keep: np.ndarray) -> ReaderBatch:
        """The rows ``keep`` selects (a mask or positions), in order."""
        return replace(
            self,
            alid=self.alid[keep],
            source_row=self.source_row[keep],
            flipped=self.flipped[keep],
            z=self.z[keep],
            se=self.se[keep],
            eaf=self.eaf[keep],
            imputation_score=self.imputation_score[keep],
            imputation_status=self.imputation_status[keep],
            rsid=self.rsid[keep],
            ref=self.ref[keep],
            alt=self.alt[keep],
            declared=None if self.declared is None else self.declared[keep],
            n=None if self.n is None else self.n[keep],
        )

    def declarations(self, every_row: bool | None, label: str) -> np.ndarray:
        """Each row's declaration as a bool: its own (``declared``), else its reader's of
        every row (``every_row``). A row neither says is refused (`UndeclaredRows`),
        naming ``label``'s reader: it is never read as False (#517)."""
        if self.declared is None:
            if every_row is None:
                if len(self):
                    raise undeclared_rows(label, str(self.alid[0]))
                return np.zeros(0, dtype=bool)
            return np.full(len(self), every_row, dtype=bool)
        said = [isinstance(value, bool | np.bool_) for value in self.declared.tolist()]
        if not all(said):
            raise undeclared_rows(label, str(self.alid[said.index(False)]))
        return self.declared.astype(bool)

    def keys_at(self, positions: np.ndarray) -> list[str]:
        """The source keys Association Admission logs a dropped row by."""
        if self.key_prefix:
            return [f"{self.key_prefix}{int(row)}" for row in self.source_row[positions]]
        return [str(alid) for alid in self.alid[positions]]

    def sites(self) -> tuple[np.ndarray, np.ndarray]:
        """Each row's chromosome and position in the reader's declared assembly, read
        from its ALID (`parse_canonical_alid`): what Admission places a row by (#410)."""
        parsed = [parse_canonical_alid(str(alid)) for alid in self.alid]
        if any(site is None for site in parsed):
            raise ValueError(f"a reader batch holds an ALID that names no site: {self.alid[:3]}")
        return site_arrays(
            (site.chromosome for site in parsed if site), (site.position for site in parsed if site)
        )


def stream_batches(
    rows: Iterable[SourceRow], *, chunk_rows: int = DEFAULT_CHUNK_ROWS
) -> Iterator[ReaderBatch]:
    """`stream_associations`' rows, ``chunk_rows`` at a time, as `ReaderBatch`es.

    Each row's z and frequency are oriented by `swap`, the same rule
    `stream_associations` applies one row at a time.
    """
    block: list[SourceRow] = []
    start = 0
    for row in rows:
        block.append(row)
        if len(block) >= chunk_rows:
            yield _batch_of_rows(block, start)
            start += len(block)
            block = []
    if block:
        yield _batch_of_rows(block, start)


def _batch_of_rows(rows: list[SourceRow], start: int) -> ReaderBatch:
    n = len(rows)
    flipped = _row_array(rows, lambda row: row.flipped, bool)
    z, eaf = swap(
        flipped,
        _row_array(rows, _association_z, np.float64),
        _row_array(rows, lambda row: _or_nan(row.af_alt), np.float64),
    )
    return ReaderBatch(
        alid=_row_array(rows, lambda row: row.alid, object),
        source_row=np.arange(start, start + n, dtype=np.int64),
        flipped=flipped,
        z=z,
        se=_row_array(rows, lambda row: _or_nan(row.se), np.float64),
        eaf=eaf,
        imputation_score=_row_array(
            rows, lambda row: _or_nan(row.imputation_score.value), np.float64
        ),
        imputation_status=_row_array(rows, lambda row: row.imputation_score.status, object),
        rsid=_row_array(rows, lambda row: row.rsid, object),
        ref=_row_array(rows, lambda row: row.ref, object),
        alt=_row_array(rows, lambda row: row.alt, object),
        declared=row_declarations([row.declared for row in rows]),
        n=row_sample_sizes([row.n for row in rows]),
    )
