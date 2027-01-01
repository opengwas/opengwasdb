"""The Association Admission rule set: which of an Analysis's rows a Store admits.

One rule set, judged row by row and in a fixed precedence, so each dropped
row carries exactly one `Reason`. First the rules that decide whether a row is
an association a Store can hold at all, then the filters the Analysis declared:

0. a malformed identity, which no ALID can spell: a missing chromosome
   (`chromosome_missing`: an empty cell, `.`, `NA`), then an allele outside
   A, C, G and T (`allele_invalid`), then an indel whose source declares no
   reference allele (`indel_reference_undeclared`, or, for GWAS-SSF, a reason
   naming its layout: `indel_ssf_unharmonised`, `indel_ssf_hm_columns`,
   `indel_ssf_hm_code`), since an indel's ALID spells its reference first
   (ADR 0079). The Source Reader finds these as it
   forms the row's identity (`variants.normalise.MalformedIdentity`), drops
   the row and reports it, the same on every reader;
1. an unusable reported SE (`se_unusable`): missing, not positive, or not
   finite;
2. no effect (`effect_missing`): a usable SE beside a z the source gave no
   effect to compute;
3. a non-finite z (`z_nonfinite`): an infinite effect, or z, beside a usable
   SE;
4. the declared INFO filter (`info_below_threshold`): a usable score below a
   `FILTERED` threshold; equality passes;
5. the declared MAF filter, under a `FILTERED` policy: a row with no usable
   frequency (`maf_missing`), then a MAF below the threshold
   (`maf_below_threshold`); equality passes.

The declared filters judge, and count, only the rows the first rules admit:
those are the associations a Source Reader yielded, which is the population a
Store's `info_score` and `maf` provenance has always described.

MAF is `min(af, 1 - af)` for a finite `af` inside `[0, 1]`. A row whose `af` is
missing, non-finite or outside `[0, 1]` carries no frequency evidence, and a
common-variant Store cannot admit a row whose MAF it cannot read
(opengwasdb#331). Exactly `0.0` and `1.0` *are* frequencies here, a monomorphic
site of MAF 0, so a `FILTERED` policy drops them for the filter's reason. (The
reader's `parse_af` still stores no EAF for them, ADR 0036; whether a Store
holds a frequency is a different question from whether a filter admits a row.)

INFO comes before MAF: a row both filters would drop is counted under INFO. The
rows with no usable frequency are also counted on their own, whatever INFO
did, under any policy that reads the column (`DISABLED` and `FILTERED`), which
is the `maf_missing` a Store's provenance reports.

After the rules, a row is judged against the other rows that reach its place
on the Variant Index. Rows that agree on z and SE are one association and
collapse to the first (`duplicate_collapsed`); rows that disagree are all
dropped (`duplicate_conflicting`), since nothing says which is right. An
indel's ALID spells its reference allele first (ADR 0079), so an insertion and
a deletion at one position are two variants, never one place's rows. #357's
exception for such a pair (`duplicate_reversed_indel`) is retired: no build
drops a row for it, and the reason stays readable in a record written before
(#316). A row whose
variant no axis of the Store holds is dropped too (`off_axis`), where a build
has nowhere else to put it. A build that lifts a source onto the Store's
assembly drops the rows of a site its chain places nowhere (`lift_unmapped`),
and of a Routing Key that both a lifted source and a source already on the
Store's assembly declare (`lift_ambiguous`).

From `admission/17` (#517, spec §4.0) a build that forms CPRAs drops the rows of a
site that forms none, under the reason its CPRA owner (`opengwasdb.variants.cpra`)
names: `ref_mismatch`, `allele_not_reference`, `indel_reference_mismatch`,
`lift_reference_mismatch` or `contig_not_primary`. Routing counts them as it counts
a lift's drops, by the site's Routing Key. A lifted SNV whose declared REF GRCh38 does
not carry but whose other allele it does is not dropped: it is admitted with REF taken
from GRCh38, its statistics signed for the resulting ALT, and its rows are counted
(`lift_reference_changed`), not dropped: rule set `admission/18`, with the same reasons
(#540). An `admission/17` record has no such count, and reads back as unrecorded.
`admission/18` also keeps a GWAS Catalog row its harmoniser placed nowhere (`hm_code`
14–16) where its raw position forms a CPRA dbSNP names, under the rsid it carries
if it carries one, and counts it (`hm_unplaced_verified`, #542); the rest stay
`hm_unplaced`. A record written before #542 has no such count, and reads back as
unrecorded too. `admission/18` adds one reason, `lift_rsid_disagrees` (#543): a lifted
site whose source rsid dbSNP places 100 kb or more from where the lift put it, or only on
another chromosome, is dropped once its CPRA is settled. An
`admission/17` rule set holds every reason but that one.

A row dropped by a declared filter, or collapsed into its first, is counted
only; a row dropped for any other reason is also logged, by its source key,
because nothing but the source can say which rows those were.

A frequency is not a reason to drop a row. One the source reported outside
(0, 1) -- exactly 0 or 1, beyond the interval, or not finite -- is absent in the
Store, and counted (`eaf_made_absent`) over the rows the Source Reader read.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from enum import StrEnum
from typing import Any

import numpy as np

from opengwasdb.build.info_score_filter import (
    InfoScoreCounts,
    count_info_scores,
    retained_mask,
)
from opengwasdb.model.info_score_policy import InfoScorePolicy
from opengwasdb.model.maf_policy import MafPolicy, MafState
from opengwasdb.store_reader.identity import InvalidAllele, MissingChromosome
from opengwasdb.variants import assembly_gaps, cpra
from opengwasdb.variants.assembly_gaps import AssemblySequence
from opengwasdb.variants.normalise import (
    HmCodeIndel,
    HmColumnsIndel,
    HmUnplaced,
    LiftedOffPrimary,
    UndeclaredReference,
    UnharmonisedIndel,
)

__all__ = [
    "LOGGED",
    "AdmissionCounts",
    "AnalysisRules",
    "Reason",
    "SourceRows",
    "Verdict",
    "judge",
    "usable_frequencies",
]


class Reason(StrEnum):
    """Why Association Admission dropped a row: one per dropped row, in precedence order."""

    #: A row whose chromosome the source does not give (#365).
    CHROMOSOME_MISSING = MissingChromosome.reason
    #: A row with an allele outside the ALID alphabet (#365).
    ALLELE_INVALID = InvalidAllele.reason
    #: An indel whose source declares neither allele the genome's reference, so
    #: no ALID can spell it reference first (#381, ADR 0079).
    INDEL_REFERENCE_UNDECLARED = UndeclaredReference.reason
    #: The same, for each GWAS-SSF layout, so a record says which (#381): a file
    #: with no harmoniser columns; one that keeps harmonised alleles in `hm_*`
    #: columns, all of whose indels are dropped; and, in the layout whose main
    #: columns are harmonised, a row whose harmoniser code is not 10 or 11.
    INDEL_SSF_UNHARMONISED = UnharmonisedIndel.reason
    INDEL_SSF_HM_COLUMNS = HmColumnsIndel.reason
    INDEL_SSF_HM_CODE = HmCodeIndel.reason
    SE_UNUSABLE = "se_unusable"
    EFFECT_MISSING = "effect_missing"
    Z_NONFINITE = "z_nonfinite"
    INFO_BELOW_THRESHOLD = "info_below_threshold"
    MAF_MISSING = "maf_missing"
    MAF_BELOW_THRESHOLD = "maf_below_threshold"
    #: A row that agreed with an earlier row for its (variant, Analysis), whose
    #: association it is: not lost, so counted only.
    DUPLICATE_COLLAPSED = "duplicate_collapsed"
    #: Retired (#316): no rule drops a row for it. #357 dropped an indel row
    #: whose declared reference allele a sorted ALID spelt second, beside one
    #: spelling it first; an ALID spells an indel reference first since ADR
    #: 0079. The member keeps its place, because a reason's code is its
    #: position, and records written before name it.
    DUPLICATE_REVERSED_INDEL = "duplicate_reversed_indel"
    #: A row for a (variant, Analysis) whose rows disagree on z or SE.
    DUPLICATE_CONFLICTING = "duplicate_conflicting"
    #: A row whose variant no axis of the Store holds, so routing places it nowhere.
    OFF_AXIS = "off_axis"
    #: A row of a source lifted onto the Store's assembly whose site the chain
    #: places nowhere (#386).
    LIFT_UNMAPPED = "lift_unmapped"
    #: A row whose Routing Key a source on the Store's assembly and a lifted source
    #: both declare: two loci that share a string, so no row of it is placed (#386).
    LIFT_AMBIGUOUS = "lift_ambiguous"
    #: A row of a source lifted onto the Store's assembly whose site the chain
    #: places on an alt, random or unplaced contig: the Store holds the primary
    #: assembly's contigs only, so no row of it is placed (#376).
    LIFT_OFF_PRIMARY = LiftedOffPrimary.reason
    #: A row of a source lifted onto the Store's assembly whose site reaches an ALID
    #: that another source locus reaches too: no row of any of them is placed, since
    #: which one owns the ALID is not knowable and none may take its statistics (#325).
    LIFT_COLLISION = "lift_collision"
    #: A GWAS Catalog row its harmoniser placed nowhere: in the `hm_*` layout, an
    #: `hm_code` of 14 (required fields not known), 15 (no matching variant in the
    #: reference VCF) or 16 (several matching variants). Its main-column position is
    #: the submitter's, so it names no variant (#410). Appended, as every reason is:
    #: a reason's code is its position.
    HM_UNPLACED = HmUnplaced.reason
    #: A row of a source on the Store's assembly whose position is in an assembly
    #: gap, a run of two or more `N` where the assembly has no sequence (#410).
    IN_ASSEMBLY_GAP = assembly_gaps.IN_ASSEMBLY_GAP
    #: The same, past its contig's last base (#410). A lifted source's row is dropped
    #: under either reason where its lift lands there.
    PAST_CONTIG_END = assembly_gaps.PAST_CONTIG_END
    # `admission/17` (#517, spec §4.0): a site that forms no CPRA. Appended, in the
    # spec's order, since a reason's code is its position. The strings are the CPRA
    # owner's (`opengwasdb.variants.cpra`), which names each site's reason.
    #: SNVs and substitutions whose source declares a REF GRCh38 does not carry.
    REF_MISMATCH = cpra.REF_MISMATCH
    #: Alleles neither of which is GRCh38's base there, a span holding an `N` or leaving
    #: its contig: never complemented (ADR 0108 §4).
    ALLELE_NOT_REFERENCE = cpra.ALLELE_NOT_REFERENCE
    #: An indel whose declared REF GRCh38 does not carry (ADR 0108 §3).
    INDEL_REFERENCE_MISMATCH = cpra.INDEL_REFERENCE_MISMATCH
    #: A lifted site of any shape whose declared REF, projected, GRCh38 does not carry.
    LIFT_REFERENCE_MISMATCH = cpra.LIFT_REFERENCE_MISMATCH
    #: A GRCh38 source's site on a contig off the 25 primary ones (`chrUn_…`, alt, random).
    CONTIG_NOT_PRIMARY = cpra.CONTIG_NOT_PRIMARY
    #: A lifted site whose source rsid dbSNP places 100 kb or more from where the lift put
    #: it, or only on another chromosome (#543, spec §4.0): `admission/18`'s one reason of
    #: its own, appended, since a reason's code is its position.
    LIFT_RSID_DISAGREES = cpra.LIFT_RSID_DISAGREES


#: The reasons whose rows are logged by source key, not only counted. A declared
#: filter's drops are reproducible from the source and the policy, and logging
#: them would cost more than the Store they filter.
LOGGED: frozenset[Reason] = frozenset(
    {
        Reason.CHROMOSOME_MISSING,
        Reason.ALLELE_INVALID,
        Reason.INDEL_REFERENCE_UNDECLARED,
        Reason.INDEL_SSF_UNHARMONISED,
        Reason.INDEL_SSF_HM_COLUMNS,
        Reason.INDEL_SSF_HM_CODE,
        Reason.SE_UNUSABLE,
        Reason.EFFECT_MISSING,
        Reason.Z_NONFINITE,
        Reason.DUPLICATE_REVERSED_INDEL,
        Reason.DUPLICATE_CONFLICTING,
        Reason.OFF_AXIS,
        Reason.LIFT_UNMAPPED,
        Reason.LIFT_AMBIGUOUS,
        Reason.LIFT_OFF_PRIMARY,
        Reason.LIFT_COLLISION,
        Reason.HM_UNPLACED,
        Reason.IN_ASSEMBLY_GAP,
        Reason.PAST_CONTIG_END,
        Reason.REF_MISMATCH,
        Reason.ALLELE_NOT_REFERENCE,
        Reason.INDEL_REFERENCE_MISMATCH,
        Reason.LIFT_REFERENCE_MISMATCH,
        Reason.CONTIG_NOT_PRIMARY,
        Reason.LIFT_RSID_DISAGREES,
    }
)

#: A row's reason code: 0 is admitted, ``i + 1`` is ``_REASONS[i]``.
_REASONS: tuple[Reason, ...] = tuple(Reason)
_CODE = {reason: np.uint8(i + 1) for i, reason in enumerate(_REASONS)}
_LOGGED_CODES = np.array(sorted(int(_CODE[reason]) for reason in LOGGED), dtype=np.uint8)


@dataclass(frozen=True)
class AnalysisRules:
    """What one Analysis declared that Admission judges its rows by.

    ``sequence`` is the assembly its rows' positions are on, given where they are
    the Store's own: a row placed in one of its gaps or past a contig's end is
    dropped (#410). None judges no position: a lifted source's rows reach a gate at
    their source coordinates, which only routing places.
    """

    analysis_id: str
    info: InfoScorePolicy = field(default_factory=InfoScorePolicy)
    maf: MafPolicy = field(default_factory=MafPolicy)
    sequence: AssemblySequence | None = field(default=None, compare=False)

    def judging_positions_on(self, build: str) -> AnalysisRules:
        """These rules, judging each row's position where ``build`` is one with a gap
        table (`assembly_gaps.sequence_of`): GRCh38. Every builder calls it with the
        assembly its rows reach the gate on (#410); a lifted source's are its own."""
        return replace(self, sequence=assembly_gaps.sequence_of(build))


#: The source keys of the rows at some positions of one batch, for the log.
KeysAt = Callable[[np.ndarray], Sequence[str]]


@dataclass(frozen=True)
class SourceRows:
    """One batch of an Analysis's rows, before routing, in the reader's orientation.

    Every array is positionally parallel. ``eaf`` is NaN where the source
    reports none. ``imputation_score`` and ``imputation_status`` are what the
    declared score column parsed to, or ``None`` where no score was declared,
    which is every row `UNDECLARED`. ``se`` is the reported SE, before any
    standardisation, and ``z`` the row's z, NaN where the source reports no
    effect; either is ``None`` from a caller whose reader has already judged
    it. ``chromosome`` and ``position`` place each row, for an Analysis whose
    rules judge positions (`AnalysisRules.sequence`); ``sequence_codes`` stands in for
    them where the caller has already judged each row's site by those rules' own table
    (`AssemblySequence.reason_codes`): a BESD file set's sites are its `.esi`'s, judged
    once, never once an association (#644). ``keys_at`` names rows for
    the log; a batch that can drop a logged row must carry it.
    """

    eaf: np.ndarray
    imputation_score: np.ndarray | None = None
    imputation_status: np.ndarray | None = None
    se: np.ndarray | None = None
    z: np.ndarray | None = None
    keys_at: KeysAt | None = field(default=None, compare=False)
    chromosome: np.ndarray | None = field(default=None, compare=False)
    position: np.ndarray | None = field(default=None, compare=False)
    sequence_codes: np.ndarray | None = field(default=None, compare=False)

    def __post_init__(self) -> None:
        # One row judged against another row's statistics would keep the wrong
        # rows in silence, so a ragged batch is refused (stores #175).
        columns = (
            self.eaf, self.imputation_score, self.imputation_status, self.se, self.z,
            self.chromosome, self.position, self.sequence_codes,
        )
        lengths = {len(values) for values in columns if values is not None}
        if len(lengths) != 1:
            raise ValueError(
                f"source rows hold {sorted(lengths)} row(s) across their columns; every "
                "column must hold the batch's rows"
            )
        if (self.imputation_score is None) != (self.imputation_status is None):
            raise ValueError("a declared score needs both its values and their statuses")
        if (self.chromosome is None) != (self.position is None):
            raise ValueError("a placed row needs both its chromosome and its position")

    def __len__(self) -> int:
        return len(self.eaf)


def _either_unrecorded(a: int | None, b: int | None) -> int | None:
    """A sum of two counts, unrecorded where either is."""
    return None if a is None or b is None else a + b


def _recorded(value: Any) -> int | None:
    """A count a record may lack: an `admission/17` one has no `lift_reference_changed`,
    and none written before #542 has `hm_unplaced_verified`."""
    return None if value is None else int(value)


@dataclass(frozen=True)
class AdmissionCounts:
    """One Analysis's admission, over the rows it examined.

    ``dropped`` holds each reason's rows, one reason per row. ``info`` is the
    declared-score tally the Stores' provenance reports, over the rows the
    rules before the declared filters admitted. ``maf_missing`` counts every
    one of those rows with no usable frequency, whatever INFO did, unless the
    Analysis declared no MAF filter; it is not ``dropped[MAF_MISSING]``, which
    counts only the rows dropped for it. ``eaf_made_absent`` counts the reported
    frequencies outside (0, 1) the Store holds as absent, over every row read
    (D7); a row is never dropped for one. ``indel_rows_kept_by_hm_code`` counts
    the indel rows a GWAS-SSF harmoniser code of 10 or 11 placed, over every row
    read and before duplicates are resolved, beside the ``indel_ssf_*`` drops,
    so a record says what the rule took and what it left (#381).
    ``lift_reference_changed`` counts the rows admitted at a lifted SNV whose REF was
    taken from GRCh38, its source's other allele, re-signed (#540): rows of a source
    that declares its REF, routed to the site's CPRA, before duplicates are resolved,
    which is the population `lift_reference_mismatch` counted them in before. Two rows
    that conflict at one such CPRA count two and leave no stored cell. It is None where
    the count is unrecorded: an `admission/17` record has none, and is not read as 0.
    ``hm_unplaced_verified`` counts the rows admitted that a GWAS-SSF harmoniser placed
    nowhere (`hm_code` 14–16), whose raw position formed a CPRA dbSNP names under the
    rsid the row carries, if any (#542): routed to that CPRA, before duplicates are
    resolved, the population `hm_unplaced` counted them in before. It is None where the
    record was written before #542, and is not read as 0.
    """

    examined: int = 0
    admitted: int = 0
    dropped: Mapping[Reason, int] = field(default_factory=dict)
    info: InfoScoreCounts = field(default_factory=InfoScoreCounts)
    maf_missing: int = 0
    eaf_made_absent: int = 0
    indel_rows_kept_by_hm_code: int = 0
    lift_reference_changed: int | None = 0
    hm_unplaced_verified: int | None = 0

    def __add__(self, other: AdmissionCounts) -> AdmissionCounts:
        dropped = {
            reason: self.dropped.get(reason, 0) + other.dropped.get(reason, 0)
            for reason in _REASONS
            if reason in self.dropped or reason in other.dropped
        }
        return AdmissionCounts(
            examined=self.examined + other.examined,
            admitted=self.admitted + other.admitted,
            dropped=dropped,
            info=self.info + other.info,
            maf_missing=self.maf_missing + other.maf_missing,
            eaf_made_absent=self.eaf_made_absent + other.eaf_made_absent,
            indel_rows_kept_by_hm_code=(
                self.indel_rows_kept_by_hm_code + other.indel_rows_kept_by_hm_code
            ),
            lift_reference_changed=_either_unrecorded(
                self.lift_reference_changed, other.lift_reference_changed
            ),
            hm_unplaced_verified=_either_unrecorded(
                self.hm_unplaced_verified, other.hm_unplaced_verified
            ),
        )

    @property
    def maf_below_threshold(self) -> int:
        """The rows the MAF threshold dropped that INFO did not."""
        return self.dropped.get(Reason.MAF_BELOW_THRESHOLD, 0)

    def as_dict(self) -> dict[str, Any]:
        """A JSON-ready form, reasons in their declared order."""
        return {
            "examined": self.examined,
            "admitted": self.admitted,
            "dropped": {reason.value: n for reason, n in self._ordered_drops()},
            "info": asdict(self.info),
            "maf_missing": self.maf_missing,
            "eaf_made_absent": self.eaf_made_absent,
            "indel_rows_kept_by_hm_code": self.indel_rows_kept_by_hm_code,
            "lift_reference_changed": self.lift_reference_changed,
            "hm_unplaced_verified": self.hm_unplaced_verified,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AdmissionCounts:
        """Rebuild what `as_dict` wrote."""
        return cls(
            examined=int(data["examined"]),
            admitted=int(data["admitted"]),
            dropped={Reason(name): int(n) for name, n in data["dropped"].items()},
            info=InfoScoreCounts(**data["info"]),
            maf_missing=int(data["maf_missing"]),
            eaf_made_absent=int(data["eaf_made_absent"]),
            indel_rows_kept_by_hm_code=int(data["indel_rows_kept_by_hm_code"]),
            lift_reference_changed=_recorded(data.get("lift_reference_changed")),
            hm_unplaced_verified=_recorded(data.get("hm_unplaced_verified")),
        )

    def _ordered_drops(self) -> list[tuple[Reason, int]]:
        return [(reason, self.dropped[reason]) for reason in _REASONS if reason in self.dropped]


@dataclass(frozen=True)
class Verdict:
    """One batch judged: each row's reason code (0 admitted) and the batch's counts."""

    codes: np.ndarray
    counts: AdmissionCounts

    @property
    def keep(self) -> np.ndarray:
        keep: np.ndarray = self.codes == 0
        return keep

    def logged(self) -> tuple[np.ndarray, list[Reason]]:
        """The positions of the rows dropped for a logged reason, and each one's reason."""
        positions = np.flatnonzero(np.isin(self.codes, _LOGGED_CODES))
        return positions, [_REASONS[int(code) - 1] for code in self.codes[positions]]


def judge(rows: SourceRows, rules: AnalysisRules) -> Verdict:
    """Each row's reason, by the rule set's precedence, and what the batch counts.

    A row placed outside its assembly's sequence is dropped for that before any
    of its values is judged.
    """
    codes = _value_codes(rows)
    _judge_placement(codes, rows, rules)
    associations = np.flatnonzero(codes == 0)
    info = _judge_info(codes, rows, associations, rules.info)
    eaf = rows.eaf[associations]
    usable_frequency = usable_frequencies(eaf)
    if rules.maf.state is MafState.FILTERED:
        _judge_maf(codes, associations, eaf, usable_frequency, rules.maf)
    # A policy that declared no MAF filter records no MAF dispositions, exactly as
    # an undeclared INFO policy records none; `DISABLED` still reads the column.
    maf_missing = 0 if rules.maf.state is MafState.UNAVAILABLE else int(
        np.count_nonzero(~usable_frequency)
    )
    return Verdict(
        codes=codes,
        counts=AdmissionCounts(
            examined=len(rows),
            admitted=int(np.count_nonzero(codes == 0)),
            dropped=_tally(codes),
            info=info,
            maf_missing=maf_missing,
        ),
    )


def usable_frequencies(eaf: np.ndarray) -> np.ndarray:
    """Which of ``eaf`` are usable frequencies: finite and in [0, 1]. The one rule the
    declared MAF filter judges a row's frequency by, and Reference Completion an observed
    association's when it derives an Analysis's observed MAF floor (#565)."""
    usable: np.ndarray = np.isfinite(eaf) & (eaf >= 0.0) & (eaf <= 1.0)
    return usable


def minor_allele_frequencies(eaf: np.ndarray) -> np.ndarray:
    """``min(f, 1 - f)`` of each of ``eaf``, in its own dtype: the minor allele frequency the
    declared MAF filter judges a row by (`_judge_maf`), and Reference Completion an
    Analysis's observed MAF floor and a target's panel MAF (`store.observed_maf_floor`,
    #565), each at the precision it gives."""
    f = np.asarray(eaf)
    maf: np.ndarray = np.minimum(f, 1.0 - f)
    return maf


def _value_codes(rows: SourceRows) -> np.ndarray:
    """Each row's code from the rules that decide whether it is an association."""
    codes = np.zeros(len(rows), dtype=np.uint8)
    if rows.se is not None:
        with np.errstate(invalid="ignore"):
            codes[~(rows.se > 0) | ~np.isfinite(rows.se)] = _CODE[Reason.SE_UNUSABLE]
    if rows.z is not None:
        codes[(codes == 0) & np.isnan(rows.z)] = _CODE[Reason.EFFECT_MISSING]
        codes[(codes == 0) & np.isinf(rows.z)] = _CODE[Reason.Z_NONFINITE]
    return codes


def _judge_placement(codes: np.ndarray, rows: SourceRows, rules: AnalysisRules) -> None:
    """Mark the rows placed in an assembly gap or past their contig's end (#410), over
    whatever their values were judged: a row there names no variant."""
    sequence = rules.sequence
    if sequence is None or not len(rows):
        return
    found = rows.sequence_codes
    if found is None:
        if rows.chromosome is None or rows.position is None:
            raise ValueError(
                f"Analysis {rules.analysis_id}: its rules judge positions on "
                f"{sequence.assembly}, and a batch of its rows carries none"
            )
        found = sequence.reason_codes(rows.chromosome, np.asarray(rows.position, dtype=np.int64))
    codes[found == assembly_gaps.IN_GAP_CODE] = _CODE[Reason.IN_ASSEMBLY_GAP]
    codes[found == assembly_gaps.PAST_END_CODE] = _CODE[Reason.PAST_CONTIG_END]


def _judge_info(
    codes: np.ndarray, rows: SourceRows, associations: np.ndarray, policy: InfoScorePolicy
) -> InfoScoreCounts:
    """Mark the associations a declared INFO policy drops, and count their scores.

    With no score declared every row is `UNDECLARED`: none is dropped, and the
    tally is the associations, all retained.
    """
    if rows.imputation_score is None or rows.imputation_status is None:
        n = len(associations)
        return InfoScoreCounts(observed=n, retained=n)
    scores = rows.imputation_score[associations]
    statuses = rows.imputation_status[associations]
    codes[associations[~retained_mask(scores, statuses, policy)]] = _CODE[
        Reason.INFO_BELOW_THRESHOLD
    ]
    return count_info_scores(scores, statuses, policy)


def _judge_maf(
    codes: np.ndarray,
    associations: np.ndarray,
    eaf: np.ndarray,
    usable_frequency: np.ndarray,
    policy: MafPolicy,
) -> None:
    """Mark the associations a `FILTERED` MAF policy drops that INFO did not."""
    threshold = policy.maf_threshold
    assert threshold is not None, "a FILTERED MAF policy carries its threshold"
    open_rows = codes[associations] == 0
    # Unusable frequencies are dropped, not retained: retaining them let
    # monomorphic and blank-frequency rows bypass the filter entirely, which is
    # how rare variation flooded a common-variant Store.
    codes[associations[open_rows & ~usable_frequency]] = _CODE[Reason.MAF_MISSING]
    with np.errstate(invalid="ignore"):
        below = usable_frequency & (minor_allele_frequencies(eaf) < threshold)
    codes[associations[open_rows & below]] = _CODE[Reason.MAF_BELOW_THRESHOLD]


def _tally(codes: np.ndarray) -> dict[Reason, int]:
    """Each reason's rows in one batch, reasons with none left out."""
    counts = np.bincount(codes, minlength=len(_REASONS) + 1)
    return {reason: int(counts[i + 1]) for i, reason in enumerate(_REASONS) if counts[i + 1]}
