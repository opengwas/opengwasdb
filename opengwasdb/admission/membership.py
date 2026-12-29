"""Release-bound Admission rejection counts for a CPRA release's membership changes.

A splice restates the release's Admission totals, so it needs what each Analysis it drops
was counted. A Hybrid build keeps them (`ADMISSION_COUNTS_FILE`); a Dense build does not, but
its own Admission Record, beside the Store, does, and is believed only where it names each of
the release's Analyses and adds up to its totals (`from_build_records`, ADR 0125 §5).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ogquery.format import UnsupportedFormatVersion, require_admission

from opengwasdb.admission.record import (
    ADMISSION_RULES,
    RULE_SET_REASONS,
    SUMMARY,
    reason_mismatch,
)
from opengwasdb.admission.rules import AdmissionCounts, Reason
from opengwasdb.model.manifest import ADMISSION_COUNTS_FILE, ADMISSION_COUNTS_SHA256
from opengwasdb.store_reader.enums import PrimaryStorageLayout

if TYPE_CHECKING:
    from opengwasdb.store.open import OpenGWASDBStore

ADMISSION_MEMBERSHIP_PROVEN = "admission_membership_proven"
_REASONS = tuple(reason.value for reason in Reason)
_SHA256 = re.compile(r"[0-9a-f]{64}")


class AdmissionMembershipError(ValueError):
    """A CPRA release's Admission counts cannot prove its membership."""


@dataclass(frozen=True)
class MembershipAdmission:
    """Rejection totals and, where known exactly, the individual current members' counts."""

    totals: dict[str, int] | None
    rows: dict[str, dict[str, int]] | None
    content: bytes | None = None

    def aggregate(self) -> dict[str, Any]:
        assert self.totals is not None
        return {"rules": ADMISSION_RULES, "dropped": self.totals}


def _from_rows(
    rows: dict[str, dict[str, int]], content: bytes | None = None,
    rules: str = ADMISSION_RULES,
) -> MembershipAdmission:
    totals = dict.fromkeys(_reasons(rules), 0)
    for dropped in rows.values():
        for reason, count in dropped.items():
            totals[reason] += count
    return MembershipAdmission(totals, rows, content)


def write_build_counts(path: Path, counts: Mapping[str, AdmissionCounts]) -> str:
    """Use the same finished Admission Record counts that supplied the Build's totals."""
    return _write_rows(path, {
        analysis: {reason.value: count for reason, count in record.dropped.items() if count}
        for analysis, record in counts.items()
    })


def _write_rows(path: Path, rows: dict[str, dict[str, int]]) -> str:
    data = json.dumps({"rules": ADMISSION_RULES, "analyses": rows},
                      sort_keys=True, separators=(",", ":")).encode("utf-8") + b"\n"
    (path / ADMISSION_COUNTS_FILE).write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def write_membership_counts(path: Path, membership: MembershipAdmission) -> str | None:
    """An old aggregate-only source can prove totals without reconstructing individual rows."""
    return None if membership.rows is None else _write_rows(path, membership.rows)


def read_membership_counts(
    store: OpenGWASDBStore, ids: Sequence[str],
) -> MembershipAdmission:
    """Read a CPRA Hybrid's shared summary, or a Dense release's own, after checking its
    declaration, IDs and totals."""
    root, dense = store.manifest.provenance, _grid_component(store).manifest.provenance
    rules, totals = _verified_totals(store.path, root.get("admission"), dense.get("admission"))
    path = store.path / ADMISSION_COUNTS_FILE
    if ADMISSION_COUNTS_SHA256 not in root and ADMISSION_COUNTS_SHA256 not in dense:
        if path.exists() or path.is_symlink():
            raise AdmissionMembershipError(f"{path}: Admission counts have no manifest digest")
        return _older_counts(root, ids, totals, rules)
    digest = root.get(ADMISSION_COUNTS_SHA256)
    if not isinstance(digest, str) or not _SHA256.fullmatch(digest):
        raise AdmissionMembershipError(f"{path}: invalid manifest Admission SHA-256")
    if digest != dense.get(ADMISSION_COUNTS_SHA256):
        raise AdmissionMembershipError(f"{path}: root and Dense Admission digests differ")
    return _read_verified_counts(path, ids, totals, digest, rules)


def _grid_component(store: OpenGWASDBStore) -> OpenGWASDBStore:
    """The component whose manifest restates the root's: a Dense release is its own."""
    hybrid = store.manifest.primary_layout is PrimaryStorageLayout.HYBRID
    return store.dense_component() if hybrid else store


def from_build_records(
    held: MembershipAdmission, records: Sequence[str | Path], ids: Sequence[str],
) -> MembershipAdmission:
    """``held`` with each Analysis's counts, taken from the Admission Records of the builds
    that made the release (each an `admission.json`, or the directory it is in), oldest
    first: its own build's, then each Increment's spliced into it since. A later record's row
    stands for an Analysis an earlier one names too, which it replaced; an Analysis dropped
    since is passed over. Refused unless each is under this rule set and together they name
    every one of ``ids`` and add up to ``held``'s totals, reason by reason, and, where
    ``held`` has each Analysis's already, agree with them."""
    named = ", ".join(map(str, records))
    rows: dict[str, dict[str, int]] = {}
    for record in records:
        rows.update(_recorded_drops(Path(record)))
    missing = [analysis for analysis in ids if analysis not in rows]
    if missing:
        raise AdmissionMembershipError(
            f"{named}: no Admission Record given names {len(missing)} of the release's "
            f"Analyses (first: {missing[:3]})")
    found = _from_rows({analysis: rows[analysis] for analysis in ids})
    if found.totals != held.totals or held.rows not in (None, found.rows):
        raise AdmissionMembershipError(
            f"{named}: the counts are not the release's: these are not the Admission Records "
            "of the builds that made it")
    return found


def _recorded_drops(record: Path) -> dict[str, dict[str, int]]:
    """An Admission Record's drops by Analysis, a reason that dropped nothing left out."""
    path = record / SUMMARY if record.is_dir() else record
    try:
        data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)
        rows = _unique_object([
            (row["analysis_id"], {k: n for k, n in row["dropped"].items() if n})
            for row in data["analyses"]])
        return _summary_rows({"rules": data["rules"], "analyses": rows}, list(rows),
                             ADMISSION_RULES)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise AdmissionMembershipError(f"{path}: {exc}") from exc


def _verified_totals(path: Path, root: Any, dense: Any) -> tuple[str, dict[str, int]]:
    """The rule set the Hybrid records and its totals, judged against that rule set, not
    the writer's: a consistent `admission/17` Hybrid reads (#540)."""
    try:
        require_admission(root)
    except UnsupportedFormatVersion as exc:
        raise AdmissionMembershipError(f"{path}: {exc}") from exc
    if root != dense:
        raise AdmissionMembershipError(f"{path}: root and Dense must agree on the Admission rules")
    rules: str = root["rules"]
    if rules not in RULE_SET_REASONS:
        raise AdmissionMembershipError(
            f"{path}: the Admission rules {rules!r} are not a rule set this package reads "
            f"({', '.join(sorted(RULE_SET_REASONS))})"
        )
    totals: dict[str, int] = root["dropped"]
    if reason_mismatch(rules, totals):
        raise AdmissionMembershipError(
            f"{path}: Admission totals do not cover the reasons of {rules} (#543 added "
            "lift_rsid_disagrees to admission/18)"
        )
    return rules, totals


def _reasons(rules: str) -> tuple[str, ...]:
    """The reasons of a rule set this package reads, as strings."""
    return tuple(reason.value for reason in RULE_SET_REASONS[rules])


def _older_counts(
    provenance: Mapping[str, Any], ids: Sequence[str], totals: dict[str, int], rules: str,
) -> MembershipAdmission:
    lineage = provenance.get("lineage")
    if lineage and not _has_proven_membership(lineage):
        return MembershipAdmission(None, None)
    if not any(totals.values()):
        return _from_rows({analysis: {} for analysis in ids}, rules=rules)
    if len(ids) == 1:
        return _from_rows({ids[0]: {reason: n for reason, n in totals.items() if n}}, rules=rules)
    return MembershipAdmission(totals, None)


def _has_proven_membership(lineage: Any) -> bool:
    """Whether the last change of membership proved its counts: an entry that added and
    dropped nothing (`rescale-effects`, `repair-sample-sizes`) left them as they were."""
    if not isinstance(lineage, list) or not all(isinstance(entry, dict) for entry in lineage):
        return False
    changed = membership_changes(lineage)
    return not changed or changed[-1].get(ADMISSION_MEMBERSHIP_PROVEN) is True


def membership_changes(lineage: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """The entries of a `provenance.lineage` that added or dropped an Analysis, or do not say."""
    return [entry for entry in lineage
            if entry.get("added") != [] or entry.get("dropped") != []]


def _read_verified_counts(
    path: Path, ids: Sequence[str], totals: dict[str, int], digest: str, rules: str,
) -> MembershipAdmission:
    try:
        if path.is_symlink() or not path.is_file():
            raise ValueError("the summary must be a regular file owned by the Hybrid")
        content = path.read_bytes()
        if hashlib.sha256(content).hexdigest() != digest:
            raise ValueError("SHA-256 differs from the manifest Admission digest")
        data = json.loads(content, object_pairs_hook=_unique_object)
        rows = _summary_rows(data, ids, rules)
    except (OSError, UnicodeError, ValueError) as exc:
        raise AdmissionMembershipError(f"{path}: {exc}") from exc
    summary = _from_rows(rows, content, rules)
    if summary.totals != totals:
        raise AdmissionMembershipError(f"{path}: per-Analysis Admission counts differ from totals")
    return summary


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    values = dict(pairs)
    if len(values) != len(pairs):
        raise ValueError("duplicate key in the Admission counts")
    return values


def _summary_rows(data: Any, ids: Sequence[str], rules: str) -> dict[str, dict[str, int]]:
    if not isinstance(data, dict) or set(data) != {"rules", "analyses"}:
        raise ValueError("expected rules and analyses in the Admission counts")
    if data["rules"] != rules:
        raise ValueError("the per-Analysis Admission rules differ from the manifest")
    rows = data["analyses"]
    if not isinstance(rows, dict) or rows.keys() != set(ids) or len(rows) != len(ids):
        raise ValueError("the Admission counts must name each current Analysis once")
    for analysis, counts in rows.items():
        _require_reason_counts(analysis, counts, rules)
    return rows


def _require_reason_counts(analysis: str, counts: Any, rules: str) -> None:
    """``counts`` holds positive counts of reasons of the recorded rule set ``rules`` alone
    (spec §20.0a): an `admission/17` count of `lift_rsid_disagrees`, #543's, is refused,
    naming the Analysis and the reason."""
    if not isinstance(counts, dict):
        raise ValueError(f"{analysis}: the Admission counts must be an object of reasons")
    unknown = reason_mismatch(rules, counts).extra
    if unknown:
        raise ValueError(f"{analysis}: {', '.join(unknown)} is not a reason of {rules}")
    if any(type(n) is not int or n <= 0 for n in counts.values()):
        raise ValueError(
            f"{analysis}: expect positive integer Admission counts for recorded reasons"
        )


def retain_membership(
    before: MembershipAdmission, *, kept: Sequence[str], removed: Sequence[str],
) -> MembershipAdmission:
    if not kept:
        return _from_rows({})
    if before.rows is not None:
        return _from_rows({analysis: before.rows[analysis] for analysis in kept})
    if not removed and before.totals is not None:
        return before
    raise AdmissionMembershipError(
        "cannot establish Admission counts for the kept Analyses: SOURCE holds only their "
        "totals. Give --admission-record, the record its build wrote, or rebuild SOURCE with "
        "per-Analysis Admission counts before splicing"
    )


def append_membership(
    kept: MembershipAdmission, added: MembershipAdmission,
) -> MembershipAdmission:
    if kept.rows is not None and added.rows is not None:
        return _from_rows({**kept.rows, **added.rows})
    if kept.totals is None or added.totals is None:
        raise AdmissionMembershipError("the added Analyses have no verified Admission totals")
    return MembershipAdmission({r: kept.totals[r] + added.totals[r] for r in _REASONS}, None)
