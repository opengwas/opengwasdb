"""What a variant query says about the identifiers it could not answer plainly (#544, spec §19).

On a 0.4.0 release an identifier that names no row, and an rsid answered through dbSNP's
merge, are never left silent. The Store Reader records a swapped CPRA and an absent indel
(`VariantMiss`) and a merged rsid (`RsidAlias`) on the answer; this module adds the two
plain absences the reader of ogquery 0.10 does not record, a CPRA not stored
(`cpra_absent`) and an rsid not indexed (`rsid_absent`), by asking the release's Variant
Axis about each identifier nothing else accounts for. When the reader records an rsid miss
itself, that record is used and this module adds nothing for it.

A release before 0.4.0 has neither diagnostic (spec §19) and is reported on as having none.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ogquery.cpra_query import RsidAlias, VariantMiss, is_rsid

from opengwasdb.store.open import open_store

CPRA_ABSENT = "cpra_absent"
RSID_ABSENT = "rsid_absent"


@dataclass(frozen=True)
class QueryReport:
    """The diagnostics of one query, in the order the identifiers were asked, each the object
    §19 gives (`kind` first), and what asked about them."""

    cpra_keyed: bool
    requested: tuple[str, ...]
    diagnostics: tuple[dict[str, Any], ...]

    @property
    def every_identifier_missed(self) -> bool:
        """Whether identifiers were asked and each of them gave no row. An alias is an answer."""
        missed = {d["identifier"] for d in self.diagnostics if d["kind"] == "variant_miss"}
        return bool(self.requested) and set(self.requested) <= missed

    def lines(self, *, as_json: bool) -> list[str]:
        """One stderr line per diagnostic: a JSON object, or the text §4.0 gives."""
        if as_json:
            return [json.dumps(d, sort_keys=False, allow_nan=False) for d in self.diagnostics]
        return [_text(d) for d in self.diagnostics]


def _text(diagnostic: Mapping[str, Any]) -> str:
    lead = "variant not found" if diagnostic["kind"] == "variant_miss" else "rsid merged"
    fields = " ".join(
        f"{key}={_form(value) if key == 'cpra_normal_form' else value}"
        for key, value in diagnostic.items()
        if key != "kind"
    )
    return f"{lead}: {fields}"


def _form(form: Mapping[str, Any]) -> str:
    sequence = form["sequence"]
    named = "no recorded sequence" if sequence is None else (
        f"{sequence['assembly']} sequence {sequence['digest']}"
    )
    return f"({form['alleles']}, {form['signed_for']}, {form['indels']}, {named})"


def _miss(miss: VariantMiss) -> dict[str, Any]:
    return {
        "kind": "variant_miss", "identifier": miss.identifier, "release_id": miss.release_id,
        "reason": miss.reason, "cpra": miss.cpra, "variant_index": miss.variant_index,
        "cpra_normal_form": dataclasses.asdict(miss.cpra_normal_form),
    }


def _alias(alias: RsidAlias) -> dict[str, Any]:
    return {
        "kind": "rsid_alias", "identifier": alias.identifier, "rsid": alias.rsid,
        "release_id": alias.release_id,
    }


def _plain_absence(identifier: str, release_id: str, form: dict[str, Any]) -> dict[str, Any]:
    """The miss of an identifier the release holds no row for and no record explained."""
    return {
        "kind": "variant_miss", "identifier": identifier, "release_id": release_id,
        "reason": RSID_ABSENT if is_rsid(identifier) else CPRA_ABSENT,
        "cpra": None, "variant_index": None, "cpra_normal_form": form,
    }


def report_on(store_path: Path, answer: Any, requested: Sequence[str]) -> QueryReport:
    """The report for `answer`, a query's `Associations`, of the identifiers `requested`."""
    with closing(open_store(store_path).variant_axis(aliases=False)) as axis:
        if not axis.keys_are_cpra:
            return QueryReport(False, tuple(requested), ())
        by_identifier: dict[str, list[dict[str, Any]]] = {}
        for alias in answer.aliases:
            by_identifier.setdefault(alias.identifier, []).append(_alias(alias))
        for miss in answer.misses:
            by_identifier.setdefault(miss.identifier, []).append(_miss(miss))
        form = dataclasses.asdict(axis.cpra_normal_form)
        release_id = axis.index_space.identity.release_id
        diagnostics: list[dict[str, Any]] = []
        for identifier in dict.fromkeys(requested):
            found = by_identifier.get(identifier)
            if found is None and not len(axis.resolve_identifiers([identifier]).indices):
                found = [_plain_absence(identifier, release_id, form)]
            diagnostics.extend(found or ())
    return QueryReport(True, tuple(requested), tuple(diagnostics))
