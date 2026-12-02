"""The manifest rules of a 0.4.0 release: what it declares of its keys, sequence, drops and
rsids (spec §2, §4.0, §20.0a; ADR 0108 §8, ADR 0110).

A 0.4.0 manifest declares `cpra_normal_form`, `provenance.reference_sequence`,
`provenance.admission` and `provenance.dbsnp`. Each rule here judges one of them, by what
the spec gives it, and none reads the others' verdicts but where a rule says it does
(`after`): so a planted fault in one entry fails that rule and no other. ogquery owns what a
reader relies on, and refuses it at open (`cpra_normal_form`); each verdict here is ogquery's
(`parse_cpra_normal_form`, `_declaration_refusal`), and what ogquery does not read (the Byte
Genome format and the admission rule set and its reasons) is judged here.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable, Iterator, Mapping
from io import BytesIO
from pathlib import Path
from typing import Any, BinaryIO, Final

import numpy as np
from ogquery.format import (
    CpraNormalForm,
    parse_cpra_normal_form,
    require_admission,
    require_reference_sequence,
)
from ogquery.genome import FORMAT_NAME, FORMAT_VERSION, SHA256_HEX

from opengwasdb.admission.membership import (
    AdmissionMembershipError,
    read_membership_counts,
)
from opengwasdb.admission.record import READABLE_ADMISSION_RULES
from opengwasdb.admission.rules import Reason
from opengwasdb.model.manifest import ADMISSION_COUNTS_SHA256
from opengwasdb.store.open import RSID_ALIAS_FILES, RSID_INDEX_FILES
from opengwasdb.store_reader import format as reader_format
from opengwasdb.store_reader.enums import PrimaryStorageLayout
from opengwasdb.store_reader.format import (
    ABSENT,
    UnsupportedCpraNormalForm,
    UnsupportedFormatVersion,
)
from opengwasdb.validation.rule import Check, Kind, Rule, Target
from opengwasdb.validation.rules.release import REQUIRED
from opengwasdb.validation.rules.variants import is_0_4_0

#: The rule the other three manifest rules run after (spec §20.0a).
CPRA_NORMAL_FORM = "manifest.cpra_normal_form"

_MD5: Final = re.compile(r"[0-9a-f]{32}")
_RULE_SET: Final = re.compile(r"admission/(?P<number>[0-9]+)")
_DBSNP_COUNTS = getattr(reader_format, "dbsnp_counts", None)

#: The rule sets this validator implements, and the reasons each holds. A rule set it does
#: not know is refused, since it cannot say which reasons that set holds (spec §20.0a).
ADMISSION_RULE_SETS: Final[Mapping[str, frozenset[str]]] = {
    rules: frozenset(reason.value for reason in Reason) for rules in READABLE_ADMISSION_RULES
}
_FIRST_RULE_SET: Final = 17
#: The first rule set that keeps a lifted SNV whose GRCh38 REF is its source's other
#: allele, re-signed, rather than dropping it as `lift_reference_mismatch` (#540).
_KEEPS_CHANGED_REFERENCE: Final = 18


def is_count(value: object) -> bool:
    """A non-negative JSON integer. In Python, `bool` is also an `int`."""
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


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
    """`cpra_normal_form` is what ogquery's parser accepts (`parse_cpra_normal_form`, the one
    parser of an entry, spec §2); a Hybrid's root and Dense Component declare equal ones."""
    entry = _declared(target)
    if entry is ABSENT or entry is None:
        yield "manifest.json declares no cpra_normal_form, which a 0.4.0 release must (spec §2)"
        return
    try:
        parse_cpra_normal_form(
            entry, reference_assembly=target.store.manifest.reference_assembly, what="this release"
        )
    except UnsupportedCpraNormalForm as exc:
        yield str(exc)
    root = _hybrid_root_manifest(target)
    if root is not None:
        yield from _differs_from_root(
            target, "cpra_normal_form", entry, root.cpra_normal_form_entry
        )


def _refusal(check: Callable[[], None]) -> str | None:
    """ogquery's refusal from one declaration check, or None where it accepts."""
    try:
        check()
    except UnsupportedCpraNormalForm as exc:
        return str(exc)
    return None


def _form_of(manifest: Any) -> CpraNormalForm:
    """The form the manifest declares: the rules that need it run after
    `manifest.cpra_normal_form`, which passed, so ogquery accepts it."""
    return parse_cpra_normal_form(
        manifest.cpra_normal_form_entry,
        reference_assembly=manifest.reference_assembly,
        what="this release",
    )


def _form_sequence(target: Target) -> Mapping[str, Any]:
    """`cpra_normal_form.sequence` as far as it is one: what the rules after
    `manifest.cpra_normal_form` compare to, which passed, so it is an object."""
    entry = _declared(target)
    sequence = entry.get("sequence") if isinstance(entry, dict) else None
    return sequence if isinstance(sequence, dict) else {}


def reference_sequence(target: Target) -> Iterator[str]:
    """`provenance.reference_sequence` is what ogquery's declaration check accepts (its keys,
    their types, and its `assembly` and `digest` equal to `cpra_normal_form.sequence`'s), and
    names a Byte Genome format ogquery reads."""
    where = "provenance.reference_sequence"
    manifest = target.store.manifest
    refusal = _refusal(lambda: require_reference_sequence(manifest, _form_of(manifest)))
    if refusal is not None:
        yield refusal
    entry = _provenance(target).get("reference_sequence", ABSENT)
    if isinstance(entry, dict):
        yield from _format_faults(where, entry)
    root = _hybrid_root_manifest(target)
    if root is not None:
        yield from _differs_from_root(
            target, where, entry, root.provenance.get("reference_sequence", ABSENT)
        )


def _format_faults(where: str, entry: Mapping[str, Any]) -> Iterator[str]:
    kind, version = entry.get("format"), entry.get("format_version")
    if isinstance(kind, str) and kind != FORMAT_NAME:
        yield (
            f"{where}.format is {kind!r}, not a Byte Genome format ogquery reads ({FORMAT_NAME!r})"
        )
    if isinstance(version, str) and version != FORMAT_VERSION:
        yield (
            f"{where}.format_version is {version!r}, not the version of {FORMAT_NAME!r} "
            f"ogquery reads ({FORMAT_VERSION!r})"
        )


def cpra_admission(target: Target) -> Iterator[str]:
    """`provenance.admission` is what ogquery's declaration check accepts (`{rules, dropped}`,
    each count a JSON integer of at least 0), and its `rules` is a rule set this validator
    implements, with one `dropped` key for each reason of it."""
    where = "provenance.admission"
    entry = _provenance(target).get("admission", ABSENT)
    refusal = _refusal(lambda: require_admission(entry))
    if refusal is not None:
        yield refusal
    if refusal is None and isinstance(entry, dict):
        yield from _reason_faults(where, entry)
    root = _hybrid_root_manifest(target)
    if root is not None:
        yield from _differs_from_root(
            target, where, entry, root.provenance.get("admission", ABSENT)
        )


def _reason_faults(where: str, entry: Mapping[str, Any]) -> Iterator[str]:
    """What ogquery does not read: the rule set is one this validator knows, and `dropped`
    holds exactly its reasons."""
    reasons = _rule_set_reasons(where, entry.get("rules"))
    if isinstance(reasons, str):
        yield reasons
    elif isinstance(entry.get("dropped"), dict):
        yield from _dropped_faults(where, entry["dropped"], reasons)


def lift_reference_changed(target: Target) -> Iterator[str]:
    """`provenance.admission.rules` is `admission/18` or later: a release built under an
    earlier rule set dropped every lifted SNV whose GRCh38 REF is its source's other
    allele (#540), and every GWAS-SSF row whose `hm_code` is 14, 15 or 16, which
    `admission/18` keeps where its raw position checks out against dbSNP (#542). It
    reads the rule set itself and runs after nothing but `manifest.cpra_normal_form`, so
    a fault elsewhere in the declaration, which
    `manifest.cpra_admission` reports, hides no rebuild finding. It judges only a rule set
    the validator reads (`ADMISSION_RULE_SETS`): one before `admission/17`, or unknown, is
    `manifest.cpra_admission`'s finding alone."""
    entry = _provenance(target).get("admission")
    rules = entry.get("rules") if isinstance(entry, dict) else None
    readable = isinstance(rules, str) and rules in ADMISSION_RULE_SETS
    found = _RULE_SET.fullmatch(rules) if readable and isinstance(rules, str) else None
    if found is not None and int(found["number"]) < _KEEPS_CHANGED_REFERENCE:
        yield (
            f"provenance.admission.rules is {rules!r}: this release was built before lifted "
            "SNVs whose GRCh38 REF is the source's other allele were kept (#540, "
            f"admission/{_KEEPS_CHANGED_REFERENCE}), so it dropped each as "
            "lift_reference_mismatch; it also dropped every GWAS-SSF row whose hm_code is "
            "14, 15 or 16 as hm_unplaced, which that rule set keeps where the row's raw "
            "position and rsid check out against dbSNP (#542); rebuild it (spec §4.0)"
        )


def cpra_admission_membership(target: Target) -> Iterator[str]:
    """Check a CPRA Hybrid's shared counts against its manifests and Analysis IDs."""
    if target.is_component:
        return
    if target.layout is not PrimaryStorageLayout.HYBRID:
        if ADMISSION_COUNTS_SHA256 in _provenance(target):
            yield "only a CPRA Hybrid declares a shared Admission digest"
        return
    try:
        read_membership_counts(target.store, [row["analysis_id"] for row in target.analyses.rows])
    except AdmissionMembershipError as exc:
        yield str(exc)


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


_DBSNP_KEYS: Final = ("build", "reference", "vcf", "merged", "table", "variants", "aliases")
_FILE_KEYS: Final = ("name", "bytes", "md5", "sha256")
_VARIANT_KEYS: Final = ("named", "absent", "disputed")
#: The dbSNP table versions a 0.4.0 release may record. The version selects what
#: `variants.disputed` counts (spec §4.0): under 1 the variants a dispute left unnamed, so
#: `named + absent + disputed` is every variant; under 2 the variants named by the lowest
#: of several rsids, a subset of `named`, so `named + absent` is (ADR 0110 §1, #541).
_TABLE_VERSIONS: Final = (1, 2)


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
    faults = list(_dbsnp_declaration_faults(target, where, entry))
    yield from faults
    if not faults:
        yield from _dbsnp_agrees(target, where, entry)


def _dbsnp_declaration_faults(target: Target, where: str, entry: Any) -> Iterator[str]:
    manifest = target.store.manifest
    if _DBSNP_COUNTS is not None:
        try:
            _DBSNP_COUNTS(manifest, _form_of(manifest))
        except UnsupportedFormatVersion as exc:
            yield str(exc)
        return

    # The development lock predates the reader's dbSNP declaration check.
    faults = list(_dbsnp_shape(where, entry))
    yield from faults
    if faults:
        return
    digest = _form_sequence(target).get("digest")
    if entry["table"]["sequence_digest"] != digest:
        yield (
            f"{where}.table.sequence_digest is {entry['table']['sequence_digest']!r}, not "
            f"cpra_normal_form.sequence.digest {digest!r}: the table was derived against "
            "another sequence"
        )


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
    if not is_count(entry["aliases"]):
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
    if not is_count(entry["bytes"]):
        yield f"{where}.bytes must be a JSON integer of at least 0; this one is {entry['bytes']!r}"
    for key, pattern, width in (("md5", _MD5, 32), ("sha256", SHA256_HEX, 64)):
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
    if entry["format"] != "opengwasdb-dbsnp-rsids":
        yield f"{where}.format must be 'opengwasdb-dbsnp-rsids'; this one is {entry['format']!r}"
    if not is_count(entry["format_version"]) or entry["format_version"] not in _TABLE_VERSIONS:
        yield (
            f"{where}.format_version must be the integer 1 or 2; this one is "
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
        if not is_count(entry[key]):
            yield f"{where}.{key} must be a JSON integer of at least 0; this one is {entry[key]!r}"


def _bounded_npy_header(stream: BinaryIO, field_size: int) -> BytesIO:
    # NumPy checks its default 10,000-byte limit after reading the declared length.
    # Give it the bounded header already read from the file.
    field = stream.read(field_size)
    size = int.from_bytes(field, "little")
    if len(field) != field_size or size > 10_000:
        raise ValueError("invalid NumPy header length")
    return BytesIO(field + stream.read(size))


def _npy_length(path: Path) -> int | None:
    """Read the length from the header alone. The rsid rules judge the arrays."""
    if not path.is_file():
        return None
    try:
        with path.open("rb") as stream:
            version = np.lib.format.read_magic(stream)
            if version == (1, 0):
                header = _bounded_npy_header(stream, 2)
                shape, _, dtype = np.lib.format.read_array_header_1_0(header)
            elif version in ((2, 0), (3, 0)):
                # Versions 2 and 3 use the same header size field. The numeric
                # rsid dtype descriptors are ASCII in both.
                header = _bounded_npy_header(stream, 4)
                shape, _, dtype = np.lib.format.read_array_header_2_0(header)
            else:
                return None
            remaining = os.fstat(stream.fileno()).st_size - stream.tell()
    except (OSError, ValueError, EOFError):
        return None
    if len(shape) == 1 and not dtype.hasobject and 0 <= shape[0] * dtype.itemsize <= remaining:
        return shape[0]
    return None


def _dbsnp_agrees(target: Target, where: str, entry: Mapping[str, Any]) -> Iterator[str]:
    variants = entry["variants"]
    n_variants = target.variant_axis.n_variants
    if entry["table"]["format_version"] == 1:
        total = sum(variants[key] for key in _VARIANT_KEYS)
        terms = f"named {variants['named']} + absent {variants['absent']} + disputed " + str(
            variants["disputed"]
        )
    else:
        total = variants["named"] + variants["absent"]
        terms = f"named {variants['named']} + absent {variants['absent']}"
        if variants["disputed"] > variants["named"]:
            yield (
                f"{where}.variants.disputed is {variants['disputed']}, more than named "
                f"{variants['named']}: under table format_version 2 it counts named variants"
            )
    if total != n_variants:
        yield (
            f"{where}.variants names {total} variants ({terms}), but the release has "
            f"{n_variants}"
        )
    path = target.store.path
    for key, name, claimed in (
        ("variants.named", RSID_INDEX_FILES[0], variants["named"]),
        ("aliases", RSID_ALIAS_FILES[0], entry["aliases"]),
    ):
        length = _npy_length(path / name)
        if length is not None and length != claimed:
            yield f"{where}.{key} is {claimed}, but {name} holds {length} entries"


RULES: tuple[Rule, ...] = (
    Check(
        name=CPRA_NORMAL_FORM,
        kinds=Kind.RELEASE,
        when=is_0_4_0,
        after=("manifest.format_stamp",),
        run=cpra_normal_form,
    ),
    Check(
        name="manifest.reference_sequence",
        kinds=Kind.RELEASE,
        when=is_0_4_0,
        after=(CPRA_NORMAL_FORM,),
        run=reference_sequence,
    ),
    Check(
        name="manifest.cpra_admission",
        kinds=Kind.RELEASE,
        when=is_0_4_0,
        after=(CPRA_NORMAL_FORM,),
        run=cpra_admission,
    ),
    Check(
        name="manifest.lift_reference_changed",
        kinds=Kind.RELEASE,
        when=is_0_4_0,
        after=(CPRA_NORMAL_FORM,),
        run=lift_reference_changed,
    ),
    Check(
        name="manifest.cpra_admission_membership",
        kinds=Kind.RELEASE,
        when=is_0_4_0,
        after=(REQUIRED, "manifest.cpra_admission"),
        run=cpra_admission_membership,
    ),
    Check(
        name="manifest.dbsnp",
        kinds=Kind.RELEASE,
        when=is_0_4_0,
        after=(REQUIRED, CPRA_NORMAL_FORM, "manifest.reference_sequence"),
        run=dbsnp,
    ),
)
