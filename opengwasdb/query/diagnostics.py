"""What a variant query says about the identifiers it could not answer plainly (#544, spec §19).

On a 0.4.0 release an identifier that names no row, and an rsid answered through dbSNP's
merge, are never left silent. The Store Reader (ogquery 0.11) records a swapped CPRA, an
absent indel and an absent rsid (`VariantMiss`) and a merged rsid (`RsidAlias`) on the
answer. It records no plain absent SNV CPRA, so the CLI names that one itself,
`cpra_absent`: it asks the query facade for the CPRAs no record accounts for, once, and
reports those it holds no row for.

A release before 0.4.0 has neither diagnostic (spec §19) and is reported on as having none.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ogquery.cpra_query import RsidAlias, VariantMiss, is_rsid, parse_cpra
from ogquery.format import carries_cpra

CPRA_ABSENT = "cpra_absent"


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


def _cpra_absent(identifier: str, release_id: str, form: Any) -> Diagnostic:
    """The miss of a CPRA the release holds no row for and the reader gave no record."""
    return Diagnostic(
        {
            "kind": "variant_miss", "identifier": identifier, "release_id": release_id,
            "reason": CPRA_ABSENT, "cpra": None, "variant_index": None,
            "cpra_normal_form": _form_object(form),
        },
        f"variant not found: identifier={identifier} release_id={release_id} "
        f"reason={CPRA_ABSENT} cpra=None variant_index=None "
        f"cpra_normal_form=({form.describe()})",
    )


def _recorded(answer: Any) -> dict[str, list[Diagnostic]]:
    """The reader's aliases and misses by identifier, each identifier's in the order asked."""
    recorded: dict[str, list[Diagnostic]] = defaultdict(list)
    for alias in answer.aliases:
        recorded[alias.identifier].append(_alias(alias))
    for miss in answer.misses:
        recorded[miss.identifier].append(_miss(miss))
    return recorded


def _absent_cpras(query: Any, requested: Sequence[str], recorded: Mapping[str, Any]) -> set[str]:
    """The CPRAs asked that the release holds no row for and the reader gave no record for."""
    bare = [i for i in dict.fromkeys(requested) if i not in recorded and not is_rsid(i)]
    # The facade warns and logs only for what it records, and these have no record.
    held = {row["cpra"] for row in query.variants(bare).values()} if bare else set()
    # The reader resolves `chr1:100003:t:c` as 1:100003:T:C, so compare the canonical key.
    return {i for i in bare if parse_cpra(i).cpra not in held}


def report_on(query: Any, answer: Any, requested: Sequence[str]) -> QueryReport:
    """The report for `answer`, a query facade's `Associations`, of the identifiers `requested`."""
    if not carries_cpra(query.store.manifest.format_version):
        return QueryReport(False, tuple(requested), ())
    recorded = _recorded(answer)
    absent = _absent_cpras(query, requested, recorded)
    diagnostics: list[Diagnostic] = []
    for identifier in requested:
        if identifier in absent:
            diagnostics.append(_cpra_absent(identifier, query.release_id, answer.cpra_normal_form))
        elif recorded.get(identifier):
            diagnostics.append(recorded[identifier].pop(0))
    return QueryReport(True, tuple(requested), tuple(diagnostics))
