"""What a variant query says about the identifiers it could not answer plainly (#544, spec §19).

On a 0.4.0 release an identifier that names no row, and an rsid answered through dbSNP's
merge, are never left silent. The Store Reader (ogquery 0.16) records every one of them on
the answer: a swapped CPRA, an absent indel, an absent SNV (`position_absent` or
`cpra_absent`) and an absent rsid as a `VariantMiss`, a merged rsid as an `RsidAlias`
(opengwas/ogquery#65). This module only writes those records out.

A release before 0.4.0 has neither diagnostic (spec §19) and is reported on as having none.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from ogquery.cpra_query import RsidAlias, VariantMiss
from ogquery.format import carries_cpra


@dataclass(frozen=True)
class Diagnostic:
    """One stderr line: the object §19 gives (`kind` first), and its text form."""

    record: dict[str, Any]
    text: str


@dataclass(frozen=True)
class QueryReport:
    """The diagnostics of one query, in the order the identifiers were asked, and what was asked."""

    cpra_keyed: bool
    requested: tuple[str, ...]
    diagnostics: tuple[Diagnostic, ...]

    @property
    def every_identifier_missed(self) -> bool:
        """Whether identifiers were asked and each of them gave no row. An alias is an answer."""
        missed = {
            d.record["identifier"] for d in self.diagnostics if d.record["kind"] == "variant_miss"
        }
        return bool(self.requested) and set(self.requested) <= missed

    def lines(self, *, as_json: bool) -> list[str]:
        """One stderr line per diagnostic: a JSON object, or the text §4.0 gives."""
        if as_json:
            return [json.dumps(d.record, allow_nan=False) for d in self.diagnostics]
        return [d.text for d in self.diagnostics]


def _miss(miss: VariantMiss) -> Diagnostic:
    return Diagnostic(
        {
            "kind": "variant_miss", "identifier": miss.identifier, "release_id": miss.release_id,
            "reason": miss.reason, "cpra": miss.cpra, "variant_index": miss.variant_index,
            "cpra_normal_form": _form_object(miss.cpra_normal_form),
        },
        f"variant not found: {miss.describe()}",
    )


def _alias(alias: RsidAlias) -> Diagnostic:
    return Diagnostic(
        {
            "kind": "rsid_alias", "identifier": alias.identifier, "rsid": alias.rsid,
            "release_id": alias.release_id,
        },
        f"rsid merged: {alias.describe()}",
    )


def _form_object(form: Any) -> dict[str, Any]:
    sequence = form.sequence
    return {
        "alleles": form.alleles, "signed_for": form.signed_for, "indels": form.indels,
        "sequence": None if sequence is None else {
            "assembly": sequence.assembly, "digest": sequence.digest,
        },
    }


def _recorded(answer: Any) -> dict[str, list[Diagnostic]]:
    """The reader's aliases and misses by identifier, each identifier's in the order asked."""
    recorded: dict[str, list[Diagnostic]] = defaultdict(list)
    for alias in answer.aliases:
        recorded[alias.identifier].append(_alias(alias))
    for miss in answer.misses:
        recorded[miss.identifier].append(_miss(miss))
    return recorded


def report_on(query: Any, answer: Any, requested: Sequence[str]) -> QueryReport:
    """The report for `answer`, a query facade's `Associations`, of the identifiers `requested`."""
    if not carries_cpra(query.store.manifest.format_version):
        return QueryReport(False, tuple(requested), ())
    recorded = _recorded(answer)
    diagnostics = [
        recorded[identifier].pop(0) for identifier in requested if recorded.get(identifier)
    ]
    return QueryReport(True, tuple(requested), tuple(diagnostics))
