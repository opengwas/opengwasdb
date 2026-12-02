"""One Analysis's admission gate: judge each batch, keep the counts and the log.

A `Gate` is opened once per Analysis and fed its rows batch by batch. It
returns each batch's keep mask, adds what it judged to the Analysis's
`AdmissionCounts`, and keeps the source key and reason of every row it drops
for a logged reason, so the rows a caller keeps and the counts and log it
reports come from one judgement and cannot disagree (stores #176).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Iterable, Mapping, Sequence
from typing import Protocol

import numpy as np

from opengwasdb.admission.rules import (
    LOGGED,
    AdmissionCounts,
    AnalysisRules,
    Reason,
    SourceRows,
    judge,
)
from opengwasdb.readers.interface import StreamTally, undeclared_rows

__all__ = ["Gate", "RoutedBatch", "counting_gate"]


class UnmatchedRows(Protocol):
    """One Analysis's rows no axis holds (`Unmatched`): their Routing Keys, and the
    rows of some keys as their source spells them."""

    @property
    def keys(self) -> Sequence[str]: ...

    @property
    def declared(self) -> np.ndarray | None:
        """Each row's declaration, where its batch said it (#517)."""
        ...

    def raw_keys_of(self, wanted: Collection[str]) -> frozenset[str]: ...


class RoutedBatch(Protocol):
    """What Variant Routing's ``admit=`` hands a gate: one batch, before matching."""

    @property
    def chromosome(self) -> Sequence[str]: ...

    @property
    def position(self) -> Sequence[int]: ...

    @property
    def ref(self) -> Sequence[str]: ...

    @property
    def alt(self) -> Sequence[str]: ...

    @property
    def z(self) -> np.ndarray: ...

    @property
    def se(self) -> np.ndarray: ...

    @property
    def eaf(self) -> np.ndarray: ...

    @property
    def imputation_score(self) -> np.ndarray: ...

    @property
    def imputation_status(self) -> np.ndarray: ...


class Gate:
    """One Analysis's rows judged batch by batch, and what it dropped counted and logged."""

    def __init__(self, rules: AnalysisRules) -> None:
        self.rules = rules
        self._counts = AdmissionCounts()
        self._dropped: list[tuple[str, Reason]] = []
        self._lift_collided: set[str] = set()

    @property
    def counts(self) -> AdmissionCounts:
        """Everything this gate has judged so far."""
        return self._counts

    @property
    def reads_imputation_scores(self) -> bool:
        """Whether the Analysis declared a score, so its rows' scores are judged."""
        return self.rules.info.imputation_score_declaration is not None

    @property
    def dropped(self) -> list[tuple[str, Reason]]:
        """The logged drops so far, ``(source key, reason)``, in the order judged."""
        return list(self._dropped)

    def source_rows(self, rows: SourceRows) -> np.ndarray:
        """The rows of one batch Admission keeps; the rest are counted by reason."""
        verdict = judge(rows, self.rules)
        positions, reasons = verdict.logged()
        if len(positions):
            if rows.keys_at is None:
                raise ValueError(
                    f"Analysis {self.rules.analysis_id}: {len(positions)} row(s) were dropped "
                    "for a logged reason from a batch that names no source keys"
                )
            self._dropped.extend(zip(rows.keys_at(positions), reasons, strict=True))
        self._counts += verdict.counts
        return verdict.keep

    def unplaced(self, reason: Reason, keys: Sequence[str]) -> None:
        """Rows this gate admitted that were not placed, named by ``keys``.

        They leave ``admitted`` for ``reason``, and are logged when it is a
        logged reason: duplicates that disagree, and (D6) rows no axis holds.
        """
        if not keys:
            return
        self._counts += AdmissionCounts(admitted=-len(keys), dropped={reason: len(keys)})
        if reason in LOGGED:
            self._dropped.extend((key, reason) for key in keys)

    def unplaced_off_axis(
        self,
        keys: Sequence[str],
        lifted_away: Mapping[str, str],
        lift_collided: Collection[str] = (),
        *,
        lifted: bool | None = None,
    ) -> None:
        """Rows no axis holds, named by ``keys``: `off_axis`, except those whose key
        is in ``lifted_away``, which a lift placed where no Store row can be and are
        counted under the reason it gives: `lift_off_primary` off the primary assembly
        (#376), `in_assembly_gap` or `past_contig_end` where GRCh38 has no sequence
        (#410); and those in ``lift_collided``, a
        lifted site dropped because another source locus reached its ALID (#325). Those
        are `lift_collision` where this Analysis was ``lifted``, and otherwise
        `lift_ambiguous`: a row of a source already on the Store's assembly that spells
        a dropped lifted site's key. Whether it was lifted is never assumed."""
        if lift_collided and lifted is None:
            raise ValueError(
                "rows of a lift collision are counted by whether their Analysis was lifted"
            )
        if not (lifted_away or lift_collided):
            self.unplaced(Reason.OFF_AXIS, keys)
            return
        held = _by_reason(
            keys,
            lifted_away,
            lift_collided if lifted else (),
            () if lifted else lift_collided,
        )
        for reason, found in held.items():
            self.unplaced(reason, found)

    def unplaced_unmatched(
        self,
        unmatched: UnmatchedRows,
        lifted_away: Mapping[str, str],
        lift_collided: Collection[str],
        *,
        lifted: bool,
        cpra_drops: Mapping[tuple[str, bool], str] | None = None,
    ) -> None:
        """The unmatched rows of one Analysis, dropped (`unplaced_off_axis`). A
        `lift_collision` row is also named as its source spells it
        (``chrom:pos:ref:alt``), which the build's collision ledger lists.

        ``cpra_drops``, on a 0.4.0 build, is the routing's `drops_by_declaration`: a row
        whose site forms no CPRA under its own declaration is dropped under that
        declaration's reason (spec §4.0, #517), before anything else is judged."""
        keys = unmatched.keys
        if cpra_drops:
            keys = self._unformed(unmatched, cpra_drops)
        self.unplaced_off_axis(keys, lifted_away, lift_collided, lifted=lifted)
        if lifted:
            self._lift_collided |= unmatched.raw_keys_of(lift_collided)

    def _unformed(
        self, unmatched: UnmatchedRows, cpra_drops: Mapping[tuple[str, bool], str]
    ) -> list[str]:
        """Drop each row ``cpra_drops`` names under its own declaration's reason; return the
        keys of the rest. A row whose batch did not say its declaration is refused: it
        never takes another declaration's reason (#517)."""
        declared = unmatched.declared
        if declared is None:
            if len(unmatched.keys):
                raise undeclared_rows("this Analysis's reader", unmatched.keys[0])
            return []
        rest: list[str] = []
        by_reason: dict[Reason, list[str]] = {}
        for row, key in enumerate(unmatched.keys):
            reason = _own_reason(key, bool(declared[row]), cpra_drops)
            if reason is None:
                rest.append(key)
            else:
                by_reason.setdefault(Reason(reason), []).append(key)
        for reason, found in by_reason.items():
            self.unplaced(reason, found)
        return rest

    @property
    def lift_collided_rows(self) -> frozenset[str]:
        """The rows `unplaced_unmatched` dropped as `lift_collision`, as their sources
        spell them."""
        return frozenset(self._lift_collided)

    def streamed(self, tally: StreamTally) -> None:
        """What the Source Reader did to this Analysis's rows as it read them.

        Each row it dropped because no ALID can spell its identity (#365) is
        examined, dropped and logged under its reason; each reported frequency
        it made absent is counted (D7).
        """
        self._dropped_unjudged((key, Reason(reason)) for key, reason in tally.faults.rows)
        made_absent = tally.frequencies.made_absent
        if made_absent:
            self._counts += AdmissionCounts(eaf_made_absent=made_absent)
        if kept := tally.indel_rows_kept_by_hm_code:
            self._counts += AdmissionCounts(indel_rows_kept_by_hm_code=kept)

    def reference_changed(self, n: int) -> None:
        """``n`` admitted rows are at a lifted SNV whose REF was taken from GRCh38, its
        source's other allele, and re-signed (#540): counted, not dropped."""
        if n < 0:
            raise ValueError(
                f"Analysis {self.rules.analysis_id}: {n} rows cannot be counted "
                "lift_reference_changed"
            )
        if n:
            self._counts += AdmissionCounts(lift_reference_changed=n)

    def unplaced_rows(self, dropped: Sequence[str], verified: int) -> None:
        """This Analysis's rows its harmoniser placed nowhere (`hm_code` 14–16) that a
        0.4.0 build read flagged (#542): ``dropped``, the source keys of those that did
        not check out against dbSNP, dropped as `hm_unplaced` as they always were;
        and ``verified``, how many of the rest were admitted, counted
        `hm_unplaced_verified`, not dropped. The dropped rows never reached `admit`, as
        a reader's drops never do (`streamed`): each is examined, dropped and logged."""
        if verified < 0:
            raise ValueError(
                f"Analysis {self.rules.analysis_id}: {verified} rows cannot be counted "
                "hm_unplaced_verified"
            )
        self._dropped_unjudged((key, Reason.HM_UNPLACED) for key in dropped)
        if verified:
            self._counts += AdmissionCounts(hm_unplaced_verified=verified)

    def _dropped_unjudged(self, rows: Iterable[tuple[str, Reason]]) -> None:
        """Rows dropped before `admit` judged them, each by its source key and reason:
        examined, dropped and logged (`streamed`, `unplaced_rows`)."""
        held = list(rows)
        if held:
            reasons = Counter(reason for _, reason in held)
            self._counts += AdmissionCounts(examined=len(held), dropped=reasons)
            self._dropped.extend(held)

    def collapsed(self, n: int) -> None:
        """``n`` admitted rows agreed with an earlier row for their place."""
        if n:
            self._counts += AdmissionCounts(admitted=-n, dropped={Reason.DUPLICATE_COLLAPSED: n})

    def duplicates(self, conflicting: Sequence[str], collapsed: int) -> None:
        """One batch of duplicates resolved: the keys of the rows dropped because
        their (variant, Analysis) conflicts, and how many rows collapsed."""
        self.unplaced(Reason.DUPLICATE_CONFLICTING, conflicting)
        self.collapsed(collapsed)

    def admit(self, batch: RoutedBatch) -> np.ndarray:
        """`source_rows` for one of Variant Routing's batches: its ``admit=``.

        An Analysis that declared no score was read without one, so its rows'
        scores are not handed on, and one whose rules judge no position is handed
        none (`AnalysisRules.sequence`). A logged row is named by its source
        coordinate, ``chromosome:position:ref:alt`` as the reader spelt it.
        """
        declared = self.reads_imputation_scores
        placed = self.rules.sequence is not None
        return self.source_rows(
            SourceRows(
                eaf=batch.eaf,
                imputation_score=batch.imputation_score if declared else None,
                imputation_status=batch.imputation_status if declared else None,
                se=batch.se,
                z=batch.z,
                chromosome=np.asarray(batch.chromosome, dtype=object) if placed else None,
                position=np.asarray(batch.position, dtype=np.int64) if placed else None,
                keys_at=lambda positions: [
                    f"{batch.chromosome[i]}:{batch.position[i]}:{batch.ref[i]}:{batch.alt[i]}"
                    for i in positions.tolist()
                ],
            )
        )


def _by_reason(
    keys: Sequence[str],
    lifted_away: Mapping[str, str],
    lift_collided: Collection[str],
    lift_ambiguous: Collection[str],
) -> dict[Reason, list[str]]:
    """``keys`` by the reason their rows left the axis, in precedence order: a
    collided lifted site, a native row spelling its key, a lift to where no Store
    row can be (under the reason it carries), else `off_axis`."""
    held: dict[Reason, list[str]] = {
        reason: []
        for reason in (
            Reason.OFF_AXIS, Reason.LIFT_OFF_PRIMARY, Reason.LIFT_COLLISION, Reason.LIFT_AMBIGUOUS,
            Reason.IN_ASSEMBLY_GAP, Reason.PAST_CONTIG_END,
        )
    }
    for key in keys:
        if key in lift_collided:
            held[Reason.LIFT_COLLISION].append(key)
        elif key in lift_ambiguous:
            held[Reason.LIFT_AMBIGUOUS].append(key)
        elif key in lifted_away:
            held.setdefault(Reason(lifted_away[key]), []).append(key)
        else:
            held[Reason.OFF_AXIS].append(key)
    return held


def _own_reason(
    key: str, declared: bool, cpra_drops: Mapping[tuple[str, bool], str]
) -> str | None:
    """The reason a row of ``key`` under its own declaration is dropped, or None for a key
    the CPRA settlement never judged. A key it judged under the other declaration only has
    no verdict for this row, which would otherwise be counted `off_axis`: refused (#517)."""
    reason = cpra_drops.get((key, declared))
    if reason is None and (key, not declared) in cpra_drops:
        own, other = ("declared", "undeclared") if declared else ("undeclared", "declared")
        raise ValueError(
            f"{key}: its {other} sighting was settled ({cpra_drops[(key, not declared)]}), "
            f"but this row is {own}, and no {own} sighting of it was read in Pass 1; a row "
            "takes only its own declaration's verdict (spec §4.0, #517)"
        )
    return reason


def counting_gate(rules: AnalysisRules) -> Gate:
    """A gate that writes no record and keeps only its own counts: the resolver's."""
    return Gate(rules)
