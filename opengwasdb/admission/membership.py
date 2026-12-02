"""Release-bound Admission rejection counts for CPRA Hybrid membership changes."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ogquery.format import UnsupportedFormatVersion, require_admission

from opengwasdb.admission.record import ADMISSION_RULES, RULE_SET_REASONS, reason_mismatch
from opengwasdb.admission.rules import AdmissionCounts, Reason
from opengwasdb.model.manifest import ADMISSION_COUNTS_FILE, ADMISSION_COUNTS_SHA256

if TYPE_CHECKING:
    from opengwasdb.store.open import OpenGWASDBStore

ADMISSION_MEMBERSHIP_PROVEN = "admission_membership_proven"
_REASONS = tuple(reason.value for reason in Reason)
_SHA256 = re.compile(r"[0-9a-f]{64}")


class AdmissionMembershipError(ValueError):
    """A CPRA Hybrid's Admission counts cannot prove its membership."""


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
    """Read a CPRA Hybrid's shared summary after checking its declaration, IDs and totals."""
    root = store.manifest.provenance
    dense = store.dense_component().manifest.provenance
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
    return (isinstance(lineage, list) and isinstance(lineage[-1], dict)
            and lineage[-1].get(ADMISSION_MEMBERSHIP_PROVEN) is True)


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
        "cannot establish Admission counts for the kept Analyses. "
        "Rebuild SOURCE with per-Analysis Admission counts before splicing"
    )


def append_membership(
    kept: MembershipAdmission, added: MembershipAdmission,
) -> MembershipAdmission:
    if kept.rows is not None and added.rows is not None:
        return _from_rows({**kept.rows, **added.rows})
    if kept.totals is None or added.totals is None:
        raise AdmissionMembershipError("the added Analyses have no verified Admission totals")
    return MembershipAdmission({r: kept.totals[r] + added.totals[r] for r in _REASONS}, None)
