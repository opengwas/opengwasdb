"""A build's Admission record: what each Analysis examined, admitted and dropped.

Written beside the Store Release, never inside it, so a Store's bytes and its
`format_version` do not depend on it:

    <directory>/admission.json            the summary, written last
    <directory>/parts/<index>.json        one Analysis's counts, while building
    <directory>/dropped/<index>.tsv.gz    one Analysis's logged drops, if any:
                                          `source_key`, `reason`, in source order
    <directory>/parts/<index>.<stage>.json
    <directory>/dropped/<index>.<stage>.tsv.gz
                                          what a later stage dropped of the rows
                                          the gate admitted (the Hybrid's fold)

A part is written by whichever process judged the Analysis -- a forked Pass 2
worker, typically -- temp-then-rename, so a part is either whole or absent.
`AdmissionRecord.finish` reads one part per Analysis, refuses a record that
lacks one, adds each stage's part to it, and writes `admission.json`. A
resumed build keeps the parts its first run wrote; any other build discards
whatever record it finds, because
the Store it described is the one this build replaces (the Store's own
destination check decides whether it may).
"""

from __future__ import annotations

import gzip
import io
import json
import os
import shutil
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

from opengwasdb.admission.gate import Gate
from opengwasdb.admission.rules import AdmissionCounts, AnalysisRules, Reason

__all__ = [
    "ADMISSION_RULES",
    "READABLE_ADMISSION_RULES",
    "RULE_SET_REASONS",
    "ReasonMismatch",
    "AdmissionRecord",
    "AdmissionSummary",
    "RecordIncomplete",
    "admission_record_for",
    "reason_mismatch",
]

#: The rule set's version, recorded in every summary; each change to what a rule
#: admits, or to what the record counts, moves it (ADR 0072). `admission/18` (#540)
#: holds `admission/17`'s reasons, but admits a lifted SNV whose GRCh38 REF is its
#: source's other allele, and counts it `lift_reference_changed`; and admits a GWAS-SSF
#: row its harmoniser placed nowhere whose raw position checks out against dbSNP, and
#: counts it `hm_unplaced_verified` (#542); and drops a lifted site whose source rsid
#: dbSNP places 100 kb or more away, as `lift_rsid_disagrees` (#543): an `admission/18`
#: release built before #543 has no such reason, and is refused (`RULE_SET_REASONS`).
ADMISSION_RULES = "admission/18"
#: The rule sets whose reasons are this package's `Reason`s, in their positions, so a
#: record or release under one of them reads as it was written. Only `ADMISSION_RULES` is
#: written, and only a release under it is spliced or extended (ADR 0112); an
#: `admission/17` release reads, and `validate` finds it must be rebuilt (#540).
READABLE_ADMISSION_RULES = frozenset({"admission/17", ADMISSION_RULES})
#: Each readable rule set's reasons, in their positions: `admission/18` appends
#: `lift_rsid_disagrees` (#543), which `admission/17` never dropped a row for, so an
#: `admission/17` record or release holds every reason but that one, and an `admission/18`
#: one lacking it is refused (spec §20.0a).
RULE_SET_REASONS: Mapping[str, tuple[Reason, ...]] = {
    "admission/17": tuple(r for r in Reason if r is not Reason.LIFT_RSID_DISAGREES),
    ADMISSION_RULES: tuple(Reason),
}


class ReasonMismatch(NamedTuple):
    """How a declaration's reason keys differ from its rule set's reasons
    (`reason_mismatch`): those it lacks and those it holds that the set does not, each
    sorted. False where it holds exactly the set's reasons."""

    missing: tuple[str, ...]
    extra: tuple[str, ...]

    def __bool__(self) -> bool:
        return bool(self.missing or self.extra)


def reason_mismatch(rules: str, held: Iterable[str]) -> ReasonMismatch:
    """How ``held``, the reason keys a declaration under rule set ``rules`` counts, differs
    from that set's reasons (`RULE_SET_REASONS`, which must name ``rules``): the one test of
    "a declaration holds exactly its rule set's reasons", which each reader words as its
    own error (spec §20.0a)."""
    reasons = {reason.value for reason in RULE_SET_REASONS[rules]}
    keys = set(held)
    return ReasonMismatch(tuple(sorted(reasons - keys)), tuple(sorted(keys - reasons)))

SUMMARY = "admission.json"
#: The Analyses whose Trait position a lifting build could not lift (#433); written
#: by the build beside the summary, and cleared with the rest of a record.
UNLIFTED_TRAIT_POSITIONS = "trait_positions_unlifted.tsv"
#: The source sites a lift collision dropped (#325), one row each with the ALID the
#: lift sent it to: what the per-Analysis `lift_collision` counts and logs cannot say.
#: Written by the build beside the summary, and cleared with the rest of a record.
LIFT_COLLISIONS = "lift_collisions.tsv"
#: The variants a Hybrid build found off its Dense axis and dropped because no
#: Analysis holds an association there (#257), one ALID a row: no Analysis's counts
#: say so, since each of their rows was dropped, and counted, for its own reason.
#: Written by the build beside the summary, and cleared with the rest of a record.
UNASSOCIATED_VARIANTS = "unassociated_variants.tsv"
_PARTS = "parts"
_DROPPED = "dropped"


class RecordIncomplete(RuntimeError):
    """A record was finished without a part for every Analysis it was opened for."""


def admission_record_for(destination: str | Path, named: str | Path | None = None) -> Path:
    """Where a build for ``destination`` writes its record: ``named``, or beside the Store."""
    if named is not None:
        return Path(named)
    path = Path(destination)
    return path.with_name(f"{path.name}.admission")


@dataclass(frozen=True)
class AdmissionSummary:
    """A finished record's counts, by Analysis, in the order it was opened with."""

    counts: Mapping[str, AdmissionCounts]


class AdmissionRecord:
    """One build's record, opened for its Analyses in Manifest Row order."""

    def __init__(self, directory: Path, analyses: Sequence[str], command: str) -> None:
        if len(set(analyses)) != len(analyses):
            raise ValueError("an Admission record's Analyses must be distinct")
        self.directory = directory
        self.analyses = tuple(analyses)
        self.command = command
        #: Each Analysis's place: looked up once an Analysis, so never searched for.
        self._index = {analysis_id: i for i, analysis_id in enumerate(self.analyses)}

    @classmethod
    def open(
        cls,
        directory: str | Path,
        analyses: Sequence[str],
        *,
        command: str,
        resume: bool = False,
    ) -> AdmissionRecord:
        """Open a record for a build; ``resume`` keeps the parts already written,
        and anything else starts the record afresh."""
        record = cls(Path(directory), analyses, command)
        if not resume:
            record._clear()
        (record.directory / _PARTS).mkdir(parents=True, exist_ok=True)
        return record

    @contextmanager
    def gate(self, rules: AnalysisRules) -> Iterator[Gate]:
        """One Analysis's gate; its log and part are written when the block exits
        cleanly, the part last, so a part's presence means its log is whole."""
        index = self._index[rules.analysis_id]
        gate = Gate(rules)
        yield gate
        self._write_log(index, gate.dropped)
        self._write_part(index, gate.counts)

    @contextmanager
    def stage(self, analysis_id: str, name: str) -> Iterator[Gate]:
        """A later stage's gate for one Analysis: the rows the Analysis's gate
        admitted that ``name`` then dropped, through `Gate.unplaced` and
        `Gate.duplicates`.

        Written as that stage's own part and log when the block exits cleanly,
        replacing whatever an interrupted run of the stage wrote, so a stage
        run again for an Analysis counts its rows once.
        """
        if not name or not name.isidentifier():
            raise ValueError(f"an Admission stage is named by an identifier, not {name!r}")
        index = self._index[analysis_id]
        gate = Gate(AnalysisRules(analysis_id))
        yield gate
        self._write_log(index, gate.dropped, name)
        self._write_part(index, gate.counts, name)

    def write_lift_collisions(
        self,
        dropped: Iterable[tuple[str, str, str]],
        *,
        keep_existing: bool = False,
        cpra_keys: bool = False,
    ) -> None:
        """Name every source site a lift collision dropped, as ``(target ALID,
        source key, rsid)`` rows (#325), or write nothing when there are none. A 0.4.0
        build's targets are CPRAs (``cpra_keys``), under `target_cpra` (spec §21.5).

        The sources are named once for the build, not once per Analysis: an
        Analysis's own log says which of its rows were dropped, and this file
        says whose identities collided, so a reader can find the other source.

        With none, a fresh write leaves no file, removing one an earlier build left,
        as `write_unassociated_variants` does; one that ``keep_existing`` keeps what
        the record already names."""
        path = self.directory / LIFT_COLLISIONS
        rows = _with_held(list(dropped), path) if keep_existing else list(dropped)
        if not rows:
            if not keep_existing:
                path.unlink(missing_ok=True)
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        target = "target_cpra" if cpra_keys else "target_alid"
        text = f"{target}\tsource_key\trsid\n" + "".join(
            "\t".join(row) + "\n" for row in rows
        )
        _write_bytes(path, text.encode("utf-8"))

    def write_unassociated_variants(self, alids: Sequence[str]) -> None:
        """Name every variant the build dropped for holding no association (#257),
        or write nothing when there are none."""
        path = self.directory / UNASSOCIATED_VARIANTS
        if not alids:
            path.unlink(missing_ok=True)
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        _write_bytes(path, ("alid\n" + "".join(f"{alid}\n" for alid in alids)).encode("utf-8"))

    def finish(self) -> AdmissionSummary:
        """Read every part, write the summary, and return the counts.

        Raises `RecordIncomplete` naming the Analyses that have no part, before
        anything is written.
        """
        parts = {i: self._read_part(i) for i in range(len(self.analyses))}
        missing = [self.analyses[i] for i, part in parts.items() if part is None]
        if missing:
            raise RecordIncomplete(
                f"the Admission record at {self.directory} has no part for "
                f"{len(missing)} Analysis/Analyses (first: {missing[:5]}); the build "
                "that should have written them did not finish them"
            )
        stages = self._stages()
        counts = {
            self.analyses[i]: sum(stages.get(i, ()), part)
            for i, part in parts.items()
            if part is not None
        }
        _require_recorded(self.directory, counts)
        _write_json(self.directory / SUMMARY, self._summary(counts))
        return AdmissionSummary(counts=counts)

    def _summary(self, counts: Mapping[str, AdmissionCounts]) -> dict[str, Any]:
        return {
            "rules": ADMISSION_RULES,
            "command": self.command,
            "analyses": [
                {"analysis_id": analysis_id, **counts[analysis_id].as_dict()}
                for analysis_id in self.analyses
            ],
        }

    def _clear(self) -> None:
        (self.directory / SUMMARY).unlink(missing_ok=True)
        (self.directory / UNLIFTED_TRAIT_POSITIONS).unlink(missing_ok=True)
        (self.directory / LIFT_COLLISIONS).unlink(missing_ok=True)
        (self.directory / UNASSOCIATED_VARIANTS).unlink(missing_ok=True)
        for name in (_PARTS, _DROPPED):
            shutil.rmtree(self.directory / name, ignore_errors=True)

    def _part_path(self, index: int, stage: str | None = None) -> Path:
        name = f"{index}.json" if stage is None else f"{index}.{stage}.json"
        return self.directory / _PARTS / name

    def _stages(self) -> dict[int, list[AdmissionCounts]]:
        """The parts later stages wrote, by Analysis, each Analysis's in name order. The
        directory is listed once: listed an Analysis at a time, a record of 1.2 million
        Analyses would read 1.2 million listings of as many names (#644)."""
        found: dict[int, list[AdmissionCounts]] = {}
        for name in sorted(os.listdir(self.directory / _PARTS)):
            index, stage, suffix = (*name.split("."), "", "")[:3]
            if index.isdigit() and stage and suffix == "json":
                found.setdefault(int(index), []).append(
                    self._read_counts(int(index), self.directory / _PARTS / name)
                )
        return found

    def _write_log(
        self, index: int, dropped: list[tuple[str, Reason]], stage: str | None = None
    ) -> None:
        name = f"{index}.tsv.gz" if stage is None else f"{index}.{stage}.tsv.gz"
        path = self.directory / _DROPPED / name
        if not dropped:
            path.unlink(missing_ok=True)
            return
        path.parent.mkdir(exist_ok=True)
        text = "source_key\treason\n" + "".join(f"{key}\t{reason}\n" for key, reason in dropped)
        buffer = io.BytesIO()
        # No name and a zero mtime in the header: the same drops give the same bytes.
        with gzip.GzipFile(filename="", mode="wb", fileobj=buffer, mtime=0) as fh:
            fh.write(text.encode("utf-8"))
        _write_bytes(path, buffer.getvalue())

    def _write_part(self, index: int, counts: AdmissionCounts, stage: str | None = None) -> None:
        _write_json(
            self._part_path(index, stage),
            {"analysis_id": self.analyses[index], **counts.as_dict()},
        )

    def _read_part(self, index: int) -> AdmissionCounts | None:
        path = self._part_path(index)
        if not path.exists():
            return None
        return self._read_counts(index, path)

    def _read_counts(self, index: int, path: Path) -> AdmissionCounts:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("analysis_id") != self.analyses[index]:
            raise RecordIncomplete(
                f"{path} records Analysis {data.get('analysis_id')!r}, not "
                f"{self.analyses[index]!r}: the record was written for another manifest"
            )
        return AdmissionCounts.from_dict(data)


#: The counts an `admission/18` part holds that an earlier build's lacks, each with
#: the rows that build dropped and this rule set keeps.
_KEPT_COUNTS = (
    (
        "lift_reference_changed",
        "lifted SNVs whose GRCh38 REF is the source's other allele (#540)",
    ),
    (
        "hm_unplaced_verified",
        "hm_code 14-16 rows whose raw position checks out against dbSNP (#542)",
    ),
)


def _require_recorded(directory: Path, counts: Mapping[str, AdmissionCounts]) -> None:
    """Refuse a part an earlier build wrote: an `admission/17` one has no
    `lift_reference_changed`, and one written before #542 no `hm_unplaced_verified`;
    each dropped rows `admission/18` keeps, so no summary of this rule set can hold it."""
    for count, kept in _KEPT_COUNTS:
        unrecorded = [name for name, n in counts.items() if getattr(n, count) is None]
        if unrecorded:
            raise RecordIncomplete(
                f"the Admission record at {directory} holds parts for {len(unrecorded)} "
                f"Analysis/Analyses (first: {unrecorded[:5]}) with no {count} count: an "
                f"{ADMISSION_RULES} summary cannot be written from parts an earlier build "
                f"wrote, which dropped the {kept} it now keeps. Start the build again "
                "without resuming."
            )


def _with_held(rows: list[tuple[str, str, str]], path: Path) -> list[tuple[str, str, str]]:
    """``rows`` with those `LIFT_COLLISIONS` at ``path`` already names, where it exists and
    there are rows to add; else ``rows``."""
    if not rows or not path.exists():
        return rows
    held = path.read_text(encoding="utf-8").splitlines()[1:]
    return sorted({*rows, *(_row_of(line) for line in held)})


def _row_of(line: str) -> tuple[str, str, str]:
    """One data line of `LIFT_COLLISIONS`."""
    alid, source_key, rsid = line.split("\t")
    return alid, source_key, rsid


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Write ``payload`` whole or not at all."""
    _write_bytes(path, (json.dumps(payload, indent=1) + "\n").encode("utf-8"))


def _write_bytes(path: Path, data: bytes) -> None:
    """Write ``data`` whole or not at all: a temp file renamed into place."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_bytes(data)
    tmp.replace(path)
