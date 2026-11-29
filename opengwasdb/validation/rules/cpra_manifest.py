"""The manifest rules of a 0.4.0 release: what it declares of its keys, sequence, drops and
rsids (spec §2, §4.0, §20.0a; ADR 0108 §8, ADR 0110).

A 0.4.0 manifest declares `cpra_normal_form`, `provenance.reference_sequence`,
`provenance.admission` and `provenance.dbsnp`. Each rule here judges one of them, by what
the spec gives it, and none reads the others' verdicts but where a rule says it does
(`after`): so a planted fault in one entry fails that rule and no other. `ogquery`'s own
refusal at open (`cpra_normal_form`) reads the same entries for what a reader relies on;
this is the validator's, whose message names each fault a manifest has, not the first.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any, Final

import numpy as np

from opengwasdb.admission.rules import Reason
from opengwasdb.store_reader.format import (
    ABSENT,
    CPRA_NORMAL_FORM_VALUES,
    carries_cpra,
)
from opengwasdb.validation.rule import Check, Kind, Rule, Target
from opengwasdb.validation.rules.release import REQUIRED

#: The rule the other three manifest rules run after (spec §20.0a).
CPRA_NORMAL_FORM = "manifest.cpra_normal_form"

_SHA256: Final = re.compile(r"[0-9a-f]{64}")
_MD5: Final = re.compile(r"[0-9a-f]{32}")
_RULE_SET: Final = re.compile(r"admission/(?P<number>[0-9]+)")

#: The Byte Genome format ogquery reads (`ogquery.genome`, ogquery ADR 0003).
BYTE_GENOME_FORMAT: Final = "ogquery-byte-genome"
BYTE_GENOME_FORMAT_VERSION: Final = "1.0"

#: The rule sets this validator implements, and the reasons each holds. A rule set it does
#: not know is refused, since it cannot say which reasons that set holds (spec §20.0a).
ADMISSION_RULE_SETS: Final[Mapping[str, frozenset[str]]] = {
    "admission/17": frozenset(reason.value for reason in Reason),
}
_FIRST_RULE_SET: Final = 17

#: The keys of `provenance.reference_sequence` and their JSON types (spec §2).
_SEQUENCE_KEYS: Final[Mapping[str, type]] = {
    "assembly": str,
    "digest": str,
    "sha256": str,
    "format": str,
    "format_version": str,
    "path": str,
    "source": dict,
}


def judges_0_4_0(target: Target) -> bool:
    """Whether the release is of the 0.4.0 series, which these rules judge."""
    return carries_cpra(target.store.manifest.format_version)


def _is_int(value: object) -> bool:
    """A JSON integer: Python's `bool` is an `int`, and no JSON integer is `true`."""
    return isinstance(value, int) and not isinstance(value, bool)


def _json_type(value: object) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "a boolean"
    if isinstance(value, str):
        return "a string"
    if isinstance(value, int):
        return "an integer"
    if isinstance(value, float):
        return "a number"
    if isinstance(value, dict):
        return "an object"
    return "an array"


def _declared(target: Target) -> Any:
    return target.store.manifest.cpra_normal_form_entry


def _provenance(target: Target) -> Mapping[str, Any]:
    provenance = target.store.manifest.provenance
    return provenance if isinstance(provenance, dict) else {}


def _hybrid_root_manifest(target: Target) -> Any:
    """The manifest of the Hybrid root a Dense Component belongs to, or None for any other
    release: what a Dense Component's declarations are held equal to (spec §2)."""
    if target.parent is None or target.parent.parent is not None:
        return None
    return target.parent.store.manifest


def _differs_from_root(target: Target, what: str, own: Any, root_value: Any) -> Iterator[str]:
    if own != root_value:
        yield (
            f"the Dense Component's {what} is {own!r}, but its Hybrid root's is {root_value!r}: "
            "a Hybrid declares it equal in its two manifests (spec §2)"
        )


def cpra_normal_form(target: Target) -> Iterator[str]:
    """`cpra_normal_form` holds exactly the values spec §2 gives; a Hybrid's root and Dense
    Component declare equal ones."""
    entry = _declared(target)
    if entry is ABSENT or entry is None:
        yield "manifest.json declares no cpra_normal_form, which a 0.4.0 release must (spec §2)"
        return
    yield from _form_faults(entry, target.store.manifest.reference_assembly)
    root = _hybrid_root_manifest(target)
    if root is not None:
        yield from _differs_from_root(
            target, "cpra_normal_form", entry, root.cpra_normal_form_entry
        )


def _form_faults(entry: Any, assembly: str) -> Iterator[str]:
    if not isinstance(entry, dict):
        yield f"cpra_normal_form must be an object (spec §2); this one is {entry!r}"
        return
    expected = {*CPRA_NORMAL_FORM_VALUES, "sequence"}
    if set(entry) != expected:
        yield (
            f"cpra_normal_form must hold exactly {sorted(expected)} (spec §2); "
            f"missing {sorted(expected - set(entry))}, extra {sorted(set(entry) - expected)}"
        )
    for key, value in CPRA_NORMAL_FORM_VALUES.items():
        if key in entry and entry[key] != value:
            yield f"cpra_normal_form.{key} must be {value!r} (spec §2); this one is {entry[key]!r}"
    if "sequence" in entry:
        yield from _sequence_faults(entry["sequence"], assembly)


def _sequence_faults(sequence: Any, assembly: str) -> Iterator[str]:
    if not isinstance(sequence, dict) or set(sequence) != {"assembly", "digest"}:
        yield (
            "cpra_normal_form.sequence must be an object of exactly ['assembly', 'digest'] "
            f"(spec §2); this one is {sequence!r}"
        )
        return
    if sequence["assembly"] != assembly:
        yield (
            f"cpra_normal_form.sequence.assembly is {sequence['assembly']!r}, but the release's "
            f"reference_assembly is {assembly!r}; spec §2 requires them equal"
        )
    digest = sequence["digest"]
    if not isinstance(digest, str) or not _SHA256.fullmatch(digest):
        yield (
            "cpra_normal_form.sequence.digest must be 64 lower-case hex characters "
            f"(spec §2); this one is {digest!r}"
        )


def _form_sequence(target: Target) -> Mapping[str, Any]:
    """`cpra_normal_form.sequence` as far as it is one: what the rules after
    `manifest.cpra_normal_form` compare to, which passed, so it is an object."""
    entry = _declared(target)
    sequence = entry.get("sequence") if isinstance(entry, dict) else None
    return sequence if isinstance(sequence, dict) else {}


def reference_sequence(target: Target) -> Iterator[str]:
    """`provenance.reference_sequence` holds exactly §2's seven keys of §2's types, equal
    to `cpra_normal_form.sequence` where §2 says, and names a Byte Genome format ogquery
    reads."""
    where = "provenance.reference_sequence"
    entry = _provenance(target).get("reference_sequence", ABSENT)
    if entry is ABSENT:
        yield f"manifest.json declares no {where}, which a 0.4.0 release must (spec §2)"
        return
    if not isinstance(entry, dict):
        yield f"{where} must be an object (spec §2); this one is {entry!r}"
        return
    if set(entry) != set(_SEQUENCE_KEYS):
        yield (
            f"{where} must hold exactly {sorted(_SEQUENCE_KEYS)} (spec §2); "
            f"missing {sorted(set(_SEQUENCE_KEYS) - set(entry))}, "
            f"extra {sorted(set(entry) - set(_SEQUENCE_KEYS))}"
        )
    for key, kind in _SEQUENCE_KEYS.items():
        if key in entry and not isinstance(entry[key], kind):
            yield (
                f"{where}.{key} must be {_json_type(kind())} (spec §2); this one is {entry[key]!r}"
            )
    yield from _sequence_equalities(where, entry, _form_sequence(target))
    yield from _format_faults(where, entry)
    root = _hybrid_root_manifest(target)
    if root is not None:
        yield from _differs_from_root(
            target, where, entry, root.provenance.get("reference_sequence", ABSENT)
        )


def _sequence_equalities(
    where: str, entry: Mapping[str, Any], form: Mapping[str, Any]
) -> Iterator[str]:
    for key in ("assembly", "digest"):
        if key in entry and key in form and entry[key] != form[key]:
            yield (
                f"{where}.{key} is {entry[key]!r}, not cpra_normal_form.sequence.{key} "
                f"{form[key]!r} (spec §2 requires them equal)"
            )
    sha256 = entry.get("sha256")
    if isinstance(sha256, str) and not _SHA256.fullmatch(sha256):
        yield (
            f"{where}.sha256 must be 64 lower-case hex characters (spec §2); this one is "
            f"{sha256!r}"
        )


def _format_faults(where: str, entry: Mapping[str, Any]) -> Iterator[str]:
    kind, version = entry.get("format"), entry.get("format_version")
    if isinstance(kind, str) and kind != BYTE_GENOME_FORMAT:
        yield (
            f"{where}.format is {kind!r}, not a Byte Genome format ogquery reads "
            f"({BYTE_GENOME_FORMAT!r})"
        )
    if isinstance(version, str) and version != BYTE_GENOME_FORMAT_VERSION:
        yield (
            f"{where}.format_version is {version!r}, not the version of {BYTE_GENOME_FORMAT!r} "
            f"ogquery reads ({BYTE_GENOME_FORMAT_VERSION!r})"
        )


def cpra_admission(target: Target) -> Iterator[str]:
    """`provenance.admission` is `{rules, dropped}`: a rule set this validator implements,
    and one integer of at least 0 for each reason of it."""
    where = "provenance.admission"
    entry = _provenance(target).get("admission", ABSENT)
    if entry is ABSENT:
        yield f"manifest.json declares no {where}, which a 0.4.0 release must (spec §2)"
        return
    if not isinstance(entry, dict) or set(entry) != {"rules", "dropped"}:
        yield (
            f"{where} must be an object of exactly ['dropped', 'rules'] (spec §2); this one is "
            f"{entry!r}"
        )
        return
    reasons = _rule_set_reasons(where, entry["rules"])
    if isinstance(reasons, str):
        yield reasons
    dropped = entry["dropped"]
    if not isinstance(dropped, dict):
        yield (
            f"{where}.dropped must be an object of reasons to counts (spec §2); this one is "
            f"{dropped!r}"
        )
    elif not isinstance(reasons, str):
        yield from _dropped_faults(where, dropped, reasons)
    root = _hybrid_root_manifest(target)
    if root is not None:
        yield from _differs_from_root(
            target, where, entry, root.provenance.get("admission", ABSENT)
        )


def _rule_set_reasons(where: str, rules: Any) -> frozenset[str] | str:
    """The reasons of the rule set `rules` names, or the fault that names it."""
    if not isinstance(rules, str):
        return f"{where}.rules must be a string naming a rule set (spec §2); this one is {rules!r}"
    found = _RULE_SET.fullmatch(rules)
    if found is not None and int(found["number"]) < _FIRST_RULE_SET:
        return (
            f"{where}.rules is {rules!r}, a rule set before admission/{_FIRST_RULE_SET}, "
            "which no 0.4.0 release is built under (spec §20.0a)"
        )
    known = ADMISSION_RULE_SETS.get(rules)
    if known is None:
        return (
            f"{where}.rules is {rules!r}, a rule set this validator does not know "
            f"(it knows {', '.join(sorted(ADMISSION_RULE_SETS))}), so it cannot say which "
            "reasons that set holds"
        )
    return known


def _dropped_faults(
    where: str, dropped: Mapping[str, Any], reasons: frozenset[str]
) -> Iterator[str]:
    for reason in sorted(reasons - set(dropped)):
        yield f"{where}.dropped has no key {reason!r}, which every reason of its rule set has"
    for reason in sorted(set(dropped) - reasons):
        yield f"{where}.dropped has the key {reason!r}, which no reason of its rule set is"
    for reason in sorted(set(dropped) & reasons):
        count = dropped[reason]
        if not _is_int(count) or count < 0:
            yield (
                f"{where}.dropped.{reason} must be a JSON integer of at least 0 (spec §2); "
                f"this one is {count!r}"
            )


_DBSNP_KEYS: Final = ("build", "reference", "vcf", "merged", "table", "variants", "aliases")
_FILE_KEYS: Final = ("name", "bytes", "md5", "sha256")
_VARIANT_KEYS: Final = ("named", "absent", "disputed")


def dbsnp(target: Target) -> Iterator[str]:
    """`provenance.dbsnp` is present on a release that carries a Variant Table, absent on a
    Hybrid's Dense Component, and counts what the rsid and alias indexes hold (spec §4.0)."""
    where = "provenance.dbsnp"
    entry = _provenance(target).get("dbsnp", ABSENT)
    if target.is_component:
        if entry is not ABSENT:
            yield (
                f"a Hybrid's Dense Component carries no Variant Table and declares no {where}, "
                "which its root manifest holds (spec §4.0)"
            )
        return
    if entry is ABSENT:
        yield f"manifest.json declares no {where}, which a 0.4.0 release must (spec §4.0)"
        return
    faults = list(_dbsnp_shape(where, entry))
    yield from faults
    if not faults:
        yield from _dbsnp_agrees(target, where, entry)


def _dbsnp_shape(where: str, entry: Any) -> Iterator[str]:
    if not isinstance(entry, dict) or set(entry) != set(_DBSNP_KEYS):
        keys = sorted(entry) if isinstance(entry, dict) else entry
        yield (
            f"{where} must be an object of exactly {sorted(_DBSNP_KEYS)} (spec §4.0); this one is "
            f"{keys!r}"
        )
        return
    yield from _dbsnp_values(where, entry)
    yield from _counts_faults(f"{where}.variants", entry["variants"], _VARIANT_KEYS)
    if not _is_int(entry["aliases"]) or entry["aliases"] < 0:
        yield (
            f"{where}.aliases must be a JSON integer of at least 0; this one is "
            f"{entry['aliases']!r}"
        )


def _dbsnp_values(where: str, entry: Mapping[str, Any]) -> Iterator[str]:
    """The strings, the two files and the table of `provenance.dbsnp`, each of its type."""
    for key in ("build", "reference"):
        if not isinstance(entry[key], str):
            yield f"{where}.{key} must be a string (spec §4.0); this one is {entry[key]!r}"
    for key in ("vcf", "merged"):
        yield from _file_faults(f"{where}.{key}", entry[key])
    yield from _table_faults(f"{where}.table", entry["table"])


def _file_faults(where: str, entry: Any) -> Iterator[str]:
    if not isinstance(entry, dict) or set(entry) != set(_FILE_KEYS):
        yield (
            f"{where} must be an object of exactly {sorted(_FILE_KEYS)} (spec §4.0); this one is "
            f"{entry!r}"
        )
        return
    if not isinstance(entry["name"], str):
        yield f"{where}.name must be a string; this one is {entry['name']!r}"
    if not _is_int(entry["bytes"]):
        yield f"{where}.bytes must be a JSON integer; this one is {entry['bytes']!r}"
    for key, pattern, width in (("md5", _MD5, 32), ("sha256", _SHA256, 64)):
        value = entry[key]
        if not isinstance(value, str) or not pattern.fullmatch(value):
            yield f"{where}.{key} must be {width} lower-case hex characters; this one is {value!r}"


def _table_faults(where: str, entry: Any) -> Iterator[str]:
    keys = ("format", "format_version", "sequence_digest")
    if not isinstance(entry, dict) or set(entry) != set(keys):
        yield (
            f"{where} must be an object of exactly {sorted(keys)} (spec §4.0); this one is "
            f"{entry!r}"
        )
        return
    if not isinstance(entry["format"], str):
        yield f"{where}.format must be a string; this one is {entry['format']!r}"
    if not _is_int(entry["format_version"]):
        yield (
            f"{where}.format_version must be a JSON integer; this one is "
            f"{entry['format_version']!r}"
        )
    if not isinstance(entry["sequence_digest"], str):
        yield f"{where}.sequence_digest must be a string; this one is {entry['sequence_digest']!r}"


def _counts_faults(where: str, entry: Any, keys: tuple[str, ...]) -> Iterator[str]:
    if not isinstance(entry, dict) or set(entry) != set(keys):
        yield (
            f"{where} must be an object of exactly {sorted(keys)} (spec §4.0); this one is "
            f"{entry!r}"
        )
        return
    for key in keys:
        if not _is_int(entry[key]) or entry[key] < 0:
            yield f"{where}.{key} must be a JSON integer of at least 0; this one is {entry[key]!r}"


def _npy_length(path: Path) -> int | str:
    """The length of one array file, or the words that say why it has none."""
    if not path.is_file():
        return f"{path.name} is missing"
    try:
        return int(np.load(path, mmap_mode="r").shape[0])
    except (OSError, ValueError, IndexError) as exc:
        return f"{path.name} cannot be read: {exc}"


def _dbsnp_agrees(target: Target, where: str, entry: Mapping[str, Any]) -> Iterator[str]:
    digest = _form_sequence(target).get("digest")
    if entry["table"]["sequence_digest"] != digest:
        yield (
            f"{where}.table.sequence_digest is {entry['table']['sequence_digest']!r}, not "
            f"cpra_normal_form.sequence.digest {digest!r}: the table was derived against "
            "another sequence"
        )
    variants = entry["variants"]
    total = sum(variants[key] for key in _VARIANT_KEYS)
    n_variants = target.variant_axis.n_variants
    if total != n_variants:
        yield (
            f"{where}.variants names {total} variants (named {variants['named']} + absent "
            f"{variants['absent']} + disputed {variants['disputed']}), but the release has "
            f"{n_variants}"
        )
    path = target.store.path
    for key, name, claimed in (
        ("variants.named", "variant_rsid_index.npy", variants["named"]),
        ("aliases", "variant_rsid_alias_merged.npy", entry["aliases"]),
    ):
        length = _npy_length(path / name)
        if isinstance(length, str):
            yield f"{where}.{key} is {claimed}, but {length}"
        elif length != claimed:
            yield f"{where}.{key} is {claimed}, but {name} holds {length} entries"


RULES: tuple[Rule, ...] = (
    Check(
        name=CPRA_NORMAL_FORM,
        kinds=Kind.RELEASE,
        when=judges_0_4_0,
        after=("manifest.format_stamp",),
        run=cpra_normal_form,
    ),
    Check(
        name="manifest.reference_sequence",
        kinds=Kind.RELEASE,
        when=judges_0_4_0,
        after=(CPRA_NORMAL_FORM,),
        run=reference_sequence,
    ),
    Check(
        name="manifest.cpra_admission",
        kinds=Kind.RELEASE,
        when=judges_0_4_0,
        after=(CPRA_NORMAL_FORM,),
        run=cpra_admission,
    ),
    Check(
        name="manifest.dbsnp",
        kinds=Kind.RELEASE,
        when=judges_0_4_0,
        after=(REQUIRED, CPRA_NORMAL_FORM),
        run=dbsnp,
    ),
)
