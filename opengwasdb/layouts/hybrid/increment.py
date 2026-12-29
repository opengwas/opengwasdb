"""What an Increment is pinned to (ADR 0112 §3, §12, #522).

Every `build-hybrid` records `provenance.build_inputs`, the facts a later splice pins an
Increment to, each taken when the build read its input, never later:

- `variant_reference_sha256` and `reference_panel_sha256`: the digests of the files the
  build read, `null` for one it was not given;
- `rsid_conflict_policy` (ADR 0066);
- `build_rules`: the rule sets that decide what a build keeps (`BUILD_RULES`): an
  Increment built under other rules than SOURCE's would admit or drop other rows
  (#410, #325, #510, #257), and the two would not be one build's;
- `source_assembly`: each Analysis's effective assembly, its manifest row's or the CLI
  default, one record per Analysis;
- `rsid_disputes`: how many routing keys the sources named two ways, and every variant
  those keys reach (ADR 0112 §7), which splice withholds a name at;
- `source_alid_collisions`: the presence and count of the build's collision record, the
  shared rows two source origins collided onto, whose `source_alid` it therefore wrote as
  none (ADR 0105 §8). The rows are a sidecar beside the Variant Table
  (`store.collisions`), never a manifest list: the sidecar's none is also a row no source
  observed, and splice's merge tells the two apart by this record (ADR 0112 §7).

`build-hybrid --increment-of SOURCE` records `provenance.increment_of`, the release it was
built for, and refuses at its start every pin `pin_mismatches` names. Splice checks them
again, with the completion's panel, before it stages anything (`SourcePins`): a pin is a
digest or a value recorded at build time, compared with SOURCE's own record, or, where
SOURCE recorded none, with the registry's attestation (`--source-record`), never with a
resemblance.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np

from opengwasdb.admission.record import ADMISSION_RULES, reason_mismatch
from opengwasdb.build.eaf_orientation import EafReference
from opengwasdb.build.effect_consistency import EFFECT_CONSISTENCY_RULES
from opengwasdb.layouts.hybrid.unassociated import UNASSOCIATED_RULES
from opengwasdb.model.record_values import is_sha256
from opengwasdb.store.collisions import COLLISIONS, CollisionRecordError, entry_fault, recorded
from opengwasdb.store.fingerprint import release_fingerprint
from opengwasdb.store.open import (
    COLLISION_RECORD_FORMAT_VERSION,
    OpenGWASDBStore,
    check_hybrid_component_format,
    check_release_format_stamp,
    open_store,
)
from opengwasdb.store_reader.assembly import normalise_build
from opengwasdb.store_reader.encoding.plan import EafEncoding, SeEncoding, StoreEncoding
from opengwasdb.store_reader.format import (
    ALID_SIDECAR_FORMAT_VERSION,
    CPRA_FORMAT_VERSION,
    UnsupportedFormatVersion,
)
from opengwasdb.store_reader.hybrid import dense_to_shared_path
from opengwasdb.store_reader.release import StoreRelease, release_arrays
from opengwasdb.variants.dbsnp_build import cpra_dbsnp_identity, dbsnp_input_paths

__all__ = [
    "ATTESTABLE",
    "BUILD_INPUTS",
    "BUILD_RULES",
    "INCREMENT_OF",
    "PINNED",
    "IncrementTarget",
    "PinError",
    "SourcePins",
    "build_inputs_record",
    "pin_mismatches",
    "source_pins",
]

#: The provenance block every Hybrid build writes (module docstring).
BUILD_INPUTS = "build_inputs"

#: The provenance block an Increment build writes: the release it was built for.
INCREMENT_OF = "increment_of"

#: Native pin and attestation record carried from Increment build through Completion.
INCREMENT_SOURCE = "increment_source"

CPRA_FILE_PINS = ("variant_reference_sha256", "reference_panel_sha256", "dbsnp_inputs")
CPRA_BUILD_PINS = (*CPRA_FILE_PINS, "cpra_normal_form", "dbsnp", "byte_genome_sha256")

#: The rule sets that decide what a build admits, drops or stamps, by name and version.
#: `admission` moves with every Admission rule, #410's assembly gaps and #325's lift
#: collisions among them; the other two are the build's own checks outside Admission.
BUILD_RULES: Mapping[str, str] = MappingProxyType({
    "admission": ADMISSION_RULES,
    "effect_consistency": EFFECT_CONSISTENCY_RULES,
    "unassociated_off_panel": UNASSOCIATED_RULES,
})

#: The `build_inputs` keys an Increment's record must equal SOURCE's, value for value.
PINNED = (
    "variant_reference_sha256", "reference_panel_sha256", "rsid_conflict_policy",
    "build_rules",
)

#: The facts an attestation may give for a SOURCE that did not record them (§9).
ATTESTABLE = (*PINNED, "source_assembly", "ld_panel_digest")


class PinError(ValueError):
    """A pin no record anchors, or an attestation that contradicts SOURCE's record."""


def collided_rows(alids: Sequence[str], source_of: Mapping[str, str | None]) -> np.ndarray:
    """The rows of `alids` whose source origin `source_of` holds as none: two origins
    collided there (`note_origin`). A variant no source observed has no entry at all."""
    return np.asarray([row for row, alid in enumerate(alids)
                       if alid in source_of and source_of[alid] is None], dtype=np.int64)


def build_inputs_record(
    *,
    variant_reference_sha256: str | None,
    reference_panel_sha256: str | None,
    rsid_conflict_policy: str,
    assemblies: Sequence[tuple[str, str]],
    disputed_keys: int | None,
    disputed_alids: Iterable[str],
    collisions: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """The `build_inputs` block (module docstring). `assemblies` is each Analysis's id and
    effective assembly, in Manifest Row order."""
    return {
        "variant_reference_sha256": variant_reference_sha256,
        "reference_panel_sha256": reference_panel_sha256,
        "rsid_conflict_policy": rsid_conflict_policy,
        "build_rules": dict(BUILD_RULES),
        "source_assembly": [
            {"analysis_id": analysis_id, "source_assembly": assembly}
            for analysis_id, assembly in assemblies
        ],
        "rsid_disputes": {"n_keys": disputed_keys, "alids": sorted(disputed_alids)},
        # The collision record's entry, its rows a sidecar (`store.collisions`); None
        # before routing, which knows no axis yet.
        COLLISIONS: None if collisions is None else dict(collisions),
    }


@dataclass(frozen=True)
class SourcePins:
    """SOURCE's value for each `ATTESTABLE` key, and the attested facts that gave one:
    a lineage entry records exactly those (§9)."""

    values: Mapping[str, Any]
    attested: Mapping[str, Any]

    def lineage_record(self) -> dict[str, Any] | None:
        """The lineage entry's `source_record`: the attested facts used, or None."""
        return dict(self.attested) if self.attested else None


def source_pins(
    provenance: Mapping[str, Any],
    record: Mapping[str, Any] | None,
    *,
    keys: Sequence[str] = ATTESTABLE,
    ids: Sequence[str] | None = None,
) -> SourcePins:
    """SOURCE's pins, each from its own record where it holds one, else from `record`,
    the registry's attestation (§3): an attested key SOURCE records differently is
    refused, and a key neither gives is refused, never assumed. With `ids`, SOURCE's
    Analyses, its assembly records must be exactly one each: a partial list is refused."""
    recorded = _recorded(provenance, ids)
    values: dict[str, Any] = {}
    used: dict[str, Any] = {}
    for key in keys:
        values[key], attested = _anchored(key, recorded, record or {})
        if attested:
            used[key] = values[key]
    if used:
        used.update(_attestation_identity(record or {}))
    return SourcePins(values, used)


def _recorded(provenance: Mapping[str, Any], ids: Sequence[str] | None) -> dict[str, Any]:
    """The pins a release recorded: its `build_inputs`, and its completion's panel."""
    found: dict[str, Any] = {}
    inputs = provenance.get(BUILD_INPUTS)
    if isinstance(inputs, Mapping):
        found.update({key: inputs[key] for key in PINNED if key in inputs})
        records = inputs.get("source_assembly")
        if isinstance(records, list):
            # Coverage first, whoever gave the records; then only a build's own records
            # pin, never ones a splice took from an attestation (§3).
            _refuse_partial(records, ids)
            if not any(r.get("attested") for r in records):
                found["source_assembly"] = _assemblies(records)
    digest = provenance.get("completion", {}).get("ld_panel_digest")
    if digest:
        found["ld_panel_digest"] = digest
    return found


def _refuse_partial(records: Sequence[Mapping[str, Any]], ids: Sequence[str] | None) -> None:
    named = _assembly_ids(records)
    if ids is not None and sorted(named) != sorted(ids):
        raise PinError(
            f"SOURCE's build_inputs holds {len(named)} source_assembly record(s) for "
            f"{len(ids)} Analyses: one per Analysis, or no record to pin to (ADR 0112 §3)"
        )


def _assemblies(records: Sequence[Mapping[str, Any]]) -> str:
    """One effective assembly for every record, or `mixed`: refused by the comparison."""
    held = {normalise_build(str(item["source_assembly"])) for item in records}
    return held.pop() if len(held) == 1 else "mixed"


def _anchored(key: str, recorded: Mapping[str, Any], record: Mapping[str, Any]) -> tuple[Any, bool]:
    """`key`'s value and whether the attestation gave it (`source_pins`)."""
    if key in recorded:
        if key in record and _comparable(key, record[key]) != _comparable(key, recorded[key]):
            raise PinError(
                f"--source-record attests {key} {record[key]!r}, and SOURCE records "
                f"{recorded[key]!r}: an attestation stands only for a fact SOURCE did not "
                "record (ADR 0112 §3)"
            )
        return recorded[key], False
    if key in record:
        return _comparable(key, record[key]), True
    raise PinError(
        f"SOURCE records no {key}, and no --source-record attests it: an Increment's "
        "pins are compared with SOURCE's own record or an attestation, never assumed "
        "(ADR 0112 §3)"
    )


def _comparable(key: str, value: Any) -> Any:
    return normalise_build(str(value)) if key == "source_assembly" else value


def _attestation_identity(record: Mapping[str, Any]) -> dict[str, Any]:
    """Who accepted the attestation and from what: refused where it does not say."""
    if not record.get("attested_by"):
        raise PinError(
            "the --source-record names no attested_by: an attestation records who "
            "accepted it (ADR 0112 §3, §9)"
        )
    return {"attested_by": record["attested_by"], "evidence": record.get("evidence")}


#: Every key an Increment's `build_inputs` must hold (§3, §7): absent is not null.
REQUIRED_INPUTS = (*PINNED, "source_assembly", "rsid_disputes", COLLISIONS)


def missing_inputs(inputs: Mapping[str, Any], ids: Sequence[str]) -> list[str]:
    """Each fact an Increment's `build_inputs` does not record, by name: an absent pin is
    never read as a recorded null, absent dispute evidence never as "no disputes", and
    the assembly records must be exactly one per Analysis (#522)."""
    found = [f"build_inputs records no {key}" for key in REQUIRED_INPUTS if key not in inputs]
    if found:
        return found
    found.extend(_name_record_faults(inputs))
    named = _assembly_ids(inputs["source_assembly"])
    if sorted(named) != sorted(ids):
        found.append(f"build_inputs holds {len(named)} source_assembly record(s) for "
                     f"{len(ids)} Analyses: one source_assembly record per Analysis")
    return found


def _name_record_faults(inputs: Mapping[str, Any]) -> Iterator[str]:
    """What the dispute and collision records lack (`missing_inputs`)."""
    disputes = inputs["rsid_disputes"]
    if not (isinstance(disputes, Mapping) and isinstance(disputes.get("alids"), list)):
        yield "build_inputs records no rsid_disputes alids"
    elif "n_keys" not in disputes:
        yield "build_inputs records no rsid_disputes n_keys"
    fault = entry_fault(inputs[COLLISIONS])
    if fault:
        yield f"build_inputs records no {COLLISIONS} entry: it {fault}"
    elif inputs[COLLISIONS]["kept_unknown"]:
        yield f"build_inputs.{COLLISIONS} is partial, and a build's record is whole"


def _assembly_ids(records: Any) -> list[Any]:
    return [item.get("analysis_id") for item in records] if isinstance(records, list) else []


def pin_mismatches(
    source: SourcePins,
    increment: Mapping[str, Any],
    *,
    reference_assembly: str,
    keys: Sequence[str] = PINNED,
) -> list[str]:
    """Each pin `increment` (its `build_inputs` block) does not share with SOURCE, and
    each effective assembly that is not the Store's reference assembly, SOURCE's
    included: a union build drops a key declared under two assemblies, and a splice
    cannot find such keys afterwards (§3). Empty where every pin holds."""
    found = [
        f"{key}: the Increment's {increment.get(key)!r}, SOURCE's {source.values[key]!r}"
        for key in keys
        if increment.get(key) != source.values[key]
    ]
    wanted = normalise_build(reference_assembly)
    if source.values.get("source_assembly", wanted) != wanted:
        found.append(
            f"source_assembly: SOURCE's rows are {source.values['source_assembly']}, not "
            f"the Store's {reference_assembly}"
        )
    found.extend(
        f"source_assembly: the Increment's {item['analysis_id']!r} is "
        f"{item['source_assembly']}, not the Store's {reference_assembly}"
        for item in increment.get("source_assembly", [])
        if normalise_build(str(item["source_assembly"])) != wanted
    )
    return found


def _cpra_source_pins(
    root: StoreRelease, record: Mapping[str, Any] | None, fingerprint: Mapping[str, Any],
) -> SourcePins:
    """SOURCE's CPRA pins, each attested value held to what SOURCE records (ADR 0112 §11)."""
    if not isinstance(record, Mapping):
        raise PinError("a format 0.4.0 Increment requires a CPRA --source-record")
    manifest = root.manifest
    provenance = manifest.provenance
    digest, ancestry = _cpra_completion_pins(root)
    byte_sha = _cpra_reference_pins(provenance)
    mirrors = {
        "format_version": CPRA_FORMAT_VERSION,
        "store_id": manifest.store_id,
        "release_id": manifest.release_id,
        "source_fingerprint": dict(fingerprint),
        "cpra_normal_form": manifest.cpra_normal_form_entry,
        "dbsnp": cpra_dbsnp_identity(provenance["dbsnp"]),
        "ld_panel_digest": digest,
    }
    for key, value in mirrors.items():
        if record.get(key) != value:
            raise PinError(f"CPRA --source-record {key} differs from SOURCE")
    if not record.get("evidence"):
        raise PinError("CPRA --source-record must name the accepted evidence")
    attribution = _attestation_identity(record)
    _require_cpra_record_inputs(record, manifest.reference_assembly, provenance)
    attested = {key: record[key] for key in (*CPRA_FILE_PINS, "source_assembly")}
    return SourcePins({
        **mirrors, **attested, "byte_genome_sha256": byte_sha, "ld_ancestry": ancestry,
        "source_assembly": normalise_build(record["source_assembly"]),
    }, {**mirrors, **attested, **attribution})


def _cpra_completion_pins(root: StoreRelease) -> tuple[str, str]:
    """The LD panel digest and ancestry SOURCE's root and Dense Completion both record."""
    completion = root.manifest.provenance.get("completion", {})
    digest = completion.get("ld_panel_digest")
    dense = root.dense_component().manifest.provenance.get("completion", {})
    ancestry = completion.get("ancestry")
    if (not is_sha256(digest) or digest != dense.get("ld_panel_digest")
            or not ancestry or ancestry != dense.get("ancestry")):
        raise PinError("SOURCE's root and Dense Completion must pin the same LD panel and ancestry")
    return digest, ancestry


def _cpra_reference_pins(provenance: Mapping[str, Any]) -> str:
    """SOURCE's Byte Genome SHA-256, after its Admission rules are found to be this
    writer's."""
    byte_sha = provenance.get("reference_sequence", {}).get("sha256")
    if not is_sha256(byte_sha):
        raise PinError("SOURCE's Reference Sequence must pin its Byte Genome SHA-256")
    admission = provenance.get("admission", {})
    if admission.get("rules") != ADMISSION_RULES:
        raise PinError("SOURCE's CPRA Admission rules differ from this writer's rules")
    _require_rule_set_reasons(admission.get("dropped"))
    return str(byte_sha)


def _require_rule_set_reasons(dropped: object) -> None:
    """SOURCE's Admission declaration counts this writer's reasons exactly: an
    `admission/18` one written before #543 has no `lift_rsid_disagrees`, and admitted
    lifted rows this writer drops, so it is refused before ingest (ADR 0112 §§3, 12)."""
    mismatch = reason_mismatch(
        ADMISSION_RULES, dropped if isinstance(dropped, Mapping) else ()
    )
    if mismatch:
        named = "; ".join(part for part in (
            f"lacks {', '.join(mismatch.missing)}" if mismatch.missing else "",
            f"has {', '.join(mismatch.extra)}" if mismatch.extra else "",
        ) if part)
        raise PinError(
            f"SOURCE's {ADMISSION_RULES} Admission declaration {named}: it was built under "
            "other rules than this writer's; rebuild SOURCE"
        )


def _require_cpra_record_inputs(
    record: Mapping[str, Any], assembly: str, provenance: Mapping[str, Any],
) -> None:
    """The record's assembly, axis input digests and consumed dbSNP files, each held to
    SOURCE's declarations."""
    if record.get("source_assembly") != assembly:
        raise PinError("CPRA --source-record source_assembly differs from SOURCE assembly")
    for name in ("variant_reference", "reference_panel"):
        _require_cpra_input_digest(record, name, provenance)
    _require_cpra_dbsnp_inputs(record.get("dbsnp_inputs"))
    recorded = provenance.get(BUILD_INPUTS, {})
    for key in CPRA_FILE_PINS:
        if key in recorded and recorded[key] != record[key]:
            raise PinError(f"CPRA --source-record {key} differs from SOURCE's build_inputs")


def _require_cpra_dbsnp_inputs(files: object) -> None:
    if (not isinstance(files, Mapping) or files.keys() != dbsnp_input_paths(Path(".")).keys()
            or not all(is_sha256(value) for value in files.values())):
        raise PinError("CPRA --source-record dbsnp_inputs must pin every consumed dbSNP file")


def _require_cpra_input_digest(
    record: Mapping[str, Any], name: str, provenance: Mapping[str, Any],
) -> None:
    key = f"{name}_sha256"
    value = record.get(key)
    if key not in record or (value is not None and not is_sha256(value)):
        raise PinError(f"CPRA --source-record must give {key} as SHA-256 or explicit null")
    if (name == "variant_reference" or name in provenance) and (
        bool(provenance.get(name)) != (value is not None)
    ):
        raise PinError(f"CPRA --source-record {key} contradicts SOURCE's {name} declaration")


#: The Hybrid root formats that share splice's identity and sign rules (ADR 0112 §11).
SPLICE_FORMAT_VERSIONS = (ALID_SIDECAR_FORMAT_VERSION, COLLISION_RECORD_FORMAT_VERSION)


def require_splice_formats(root: StoreRelease, *, cpra_drop_plan: bool = False) -> None:
    """Check the root and component stamps before reading splice inputs.

    CPRA is opt-in for paths equipped to use its key and sign rules (ADR 0112 §11).
    """
    version = root.manifest.format_version
    if version not in SPLICE_FORMAT_VERSIONS and not (
        cpra_drop_plan and version == CPRA_FORMAT_VERSION
    ):
        raise PinError(
            f"{root.manifest_path}: format_version {version}; splice supports "
            f"{' or '.join(SPLICE_FORMAT_VERSIONS)} (ADR 0112 §11)"
        )
    dense = root.dense_component()
    try:
        check_hybrid_component_format(root, dense, source=str(dense.manifest_path))
        for component in (root, dense):
            check_release_format_stamp(component, source=str(component.manifest_path))
    except UnsupportedFormatVersion as exc:
        raise PinError(str(exc)) from exc


@dataclass(frozen=True)
class IncrementTarget:
    """The release an Increment is built for (`build-hybrid --increment-of SOURCE`), as
    its build reads it: SOURCE's identity, its pins (`source_pins`, the attestation
    given for what it did not record), its Store Encoding and the records the build's
    own settings must equal."""

    path: Path
    store_id: str
    release_id: str
    pins: SourcePins
    encoding: StoreEncoding
    provenance: Mapping[str, Any]
    reference_assembly: str
    association_coverage: str
    #: The attestation, as given: a resumed build reopens SOURCE with it.
    record: Mapping[str, Any] | None = None
    #: SOURCE's content fingerprint when the build opened it (`release_fingerprint`): a
    #: checkpoint records it, so a resume refuses another release at the same path.
    fingerprint: Mapping[str, Any] | None = None
    format_version: str = ALID_SIDECAR_FORMAT_VERSION

    @classmethod
    def open(
        cls, path: str | Path, record: Mapping[str, Any] | None = None, *,
        cpra: bool | None = None,
    ) -> IncrementTarget:
        """SOURCE, after refusing anything but a supported Reference-Completed Hybrid
        or a pin neither its manifest nor `record` anchors. For CPRA, the
        attested LD panel must agree with both SOURCE manifests. Opened here, and
        fingerprinted once those checks pass (`of`)."""
        return cls.of(open_store(Path(path).resolve()), record, cpra=cpra)

    @classmethod
    def of(
        cls, root: OpenGWASDBStore, record: Mapping[str, Any] | None = None, *,
        cpra: bool | None = None, fingerprint: Mapping[str, Any] | None = None,
    ) -> IncrementTarget:
        """SOURCE as ``root`` holds it, after every refusal `open` makes, judged on
        ``root``'s manifests. ``fingerprint`` is SOURCE's as a caller took it once it had
        read the manifests ``root`` holds, and holds SOURCE to them (a splice,
        `splice.release.InputManifests`, #597): the same attestation is judged against it, and
        SOURCE is not inventoried again. Without one it is taken here, once the checks
        pass."""
        manifest = root.manifest
        if (manifest.primary_layout.value, manifest.completion_state.value) != (
            "hybrid", "reference_completed"
        ):
            raise PinError(
                f"--increment-of {root.path}: a {manifest.completion_state.value} "
                f"{manifest.primary_layout.value} release; an Increment is built for a "
                "Reference-Completed Hybrid only (ADR 0112 §1)"
            )
        is_cpra = manifest.format_version == CPRA_FORMAT_VERSION
        if cpra is not None and cpra != is_cpra:
            raise PinError(
                f"--increment-of {root.path}: a build cannot cross the ALID and CPRA series "
                f"(SOURCE is format {manifest.format_version})"
            )
        require_splice_formats(root, cpra_drop_plan=is_cpra)
        provenance = manifest.provenance
        fingerprint = release_fingerprint(root.path) if fingerprint is None else dict(fingerprint)
        if is_cpra:
            pins = _cpra_source_pins(root, record, fingerprint)
        else:
            try:
                recorded(root)
            except CollisionRecordError as exc:
                raise PinError(str(exc)) from exc
            pins = source_pins(provenance, record, keys=(*PINNED, "source_assembly"),
                               ids=_ids(root))
        return cls(
            path=root.path, store_id=manifest.store_id, release_id=manifest.release_id,
            pins=pins, encoding=manifest.encoding, provenance=provenance,
            reference_assembly=manifest.reference_assembly,
            association_coverage=manifest.association_coverage.value, record=record,
            fingerprint=fingerprint, format_version=manifest.format_version,
        )

    def as_record(self) -> dict[str, Any]:
        """The Increment's `provenance.increment_of` block."""
        return {"store_id": self.store_id, "release_id": self.release_id}

    def identity(self) -> dict[str, Any]:
        """What a checkpoint pins SOURCE by: the release, never the path to it."""
        return {**self.as_record(), "fingerprint": dict(self.fingerprint or {})}

    def require_identity(self, recorded: Mapping[str, Any] | None) -> None:
        """Refuse, by name, a SOURCE at this path that is not the release a checkpoint's
        evidence was taken against: D1's orientation and the plan were (#522). A checkpoint
        that records no identity is refused too: nothing then says which release it was."""
        if not recorded:
            raise PinError(
                f"--increment-of {self.path}: this checkpoint records no identity of the "
                "release its evidence was taken against, so a resume cannot hold the path's "
                "release to it; build again"
            )
        if dict(recorded) != self.identity():
            raise PinError(
                f"--increment-of {self.path}: this checkpoint's evidence (its EAF "
                f"orientation against the release's baselines, its plan) was taken against "
                f"release {recorded.get('release_id')!r} (fingerprint "
                f"{str(recorded.get('fingerprint', {}).get('sha256'))[:12]}), and the path "
                f"now holds release {self.release_id!r} (fingerprint "
                f"{str((self.fingerprint or {}).get('sha256'))[:12]}). Resume only against "
                "the release it was built for, or build again"
            )

    def refusals(
        self, inputs: Mapping[str, Any], settings: Mapping[str, Any]
    ) -> list[str]:
        """Every pin the build's own `build_inputs` (less what only its end knows) and
        `settings` do not share with SOURCE: the §3 table's build-time rows."""
        keys = CPRA_BUILD_PINS if self.format_version == CPRA_FORMAT_VERSION else PINNED
        found = pin_mismatches(
            self.pins, inputs, reference_assembly=self.reference_assembly, keys=keys,
        )
        held = {
            "chain_file": self.provenance.get("chain_file"),
            "association_coverage": self.association_coverage,
            "reference_assembly": self.reference_assembly,
            **_orientation_settings(self.provenance.get("eaf_orientation", {})),
        }
        found.extend(
            f"{key}: the Increment's {settings.get(key)!r}, SOURCE's {value!r}"
            for key, value in held.items() if settings.get(key) != value
        )
        if not self.encoding.eaf.is_residual:
            found.append(
                f"eaf: SOURCE's plan is {self.encoding.eaf.kind}, which keeps no EAF Baselines, "
                "so an added Analysis's orientation cannot be verified against the "
                "release's (ADR 0112 §3, D1)"
            )
        return found

    @property
    def owes_exact_se(self) -> bool:
        """Whether an Increment of this release must carry its exact SEs (`se_exact`)
        beside its `float16` plane: for a release whose `se` is `int8_residual`, whose
        splice codes each added SE from the value a union build codes from, never a
        `float16` rounding (ADR 0112 §3, #355). Whether one does is
        `splice.add.carries_exact_se`."""
        return bool(self.encoding.se.is_residual)

    def encoding_for(self, has_eaf: bool) -> StoreEncoding:
        """The Increment's plan: SOURCE's `z`, `se` `float16` and `eaf` exact (`float32`),
        or `absent` where no added Analysis has one, so splice codes each new cell once,
        under SOURCE's plan. A `float16` SOURCE stores the `se` plane as it is; for an
        `int8_residual` one the Increment also carries its exact SEs (`se_exact`,
        `owes_exact_se`), which splice codes against the EAF the spliced release stores,
        with each added Analysis's own fit (§3, §5, ruling 10, #355)."""
        eaf = EafEncoding(kind="float32" if has_eaf else "absent")
        return StoreEncoding(z=self.encoding.z, se=SeEncoding("float16"), eaf=eaf,
                             n=self.encoding.n)

    def eaf_reference(self, alids: Sequence[str]) -> EafReference:
        """SOURCE's EAF Baselines as the reference D1 verifies each added Analysis
        against (§3): each sampled ALID's baseline, a Dense row's from the Dense
        Component and an off-panel one's from the Overflow, `reference_id`
        `release:<SOURCE release_id>`. A SOURCE with no baselines is refused: its
        `eaf` is not residual-coded, and nothing else is the release's consensus."""
        if not self.encoding.eaf.is_residual:
            raise PinError(
                f"--increment-of {self.path}: its eaf plan is {self.encoding.eaf.kind}, "
                "which keeps no EAF Baselines, so an added Analysis's orientation cannot "
                "be verified against the release's (ADR 0112 §3, D1)"
            )
        baselines, checksum = self._baselines()
        with closing(open_store(self.path).variant_axis(aliases=False)) as axis:
            rows = axis.alid_index.search(list(alids)) if alids else np.empty(0, np.int64)
        held = np.isfinite(baselines)
        return EafReference(
            reference_id=f"release:{self.release_id}", checksum=checksum,
            n_variants=int(held.sum()),
            fraction_above_half=float((baselines[held] > 0.5).mean()) if held.any() else 0.0,
            eaf={alid: float(baselines[row]) for alid, row in zip(alids, rows, strict=True)
                 if row >= 0 and held[row]},
        )

    def _baselines(self) -> tuple[np.ndarray, str]:
        """SOURCE's baseline per shared row (the Dense one at a Dense row), and the
        sha256 of the two stored arrays it was read from."""
        dense = np.asarray(release_arrays(self.path / "dense")["eaf_baseline"][:], np.float32)
        overflow = np.asarray(release_arrays(self.path)["ragged"]["eaf_baseline"][:], np.float32)
        shared = overflow.copy()
        shared[np.load(dense_to_shared_path(self.path))] = dense
        digest = hashlib.sha256(dense.tobytes() + overflow.tobytes()).hexdigest()
        return shared, digest


def _ids(root: Any) -> list[str]:
    """A release's `analysis_id`s, from its `analyses.tsv`."""
    from opengwasdb.store_reader.analyses import read_analyses

    return [row["analysis_id"] for row in read_analyses(root.analyses_path).rows]


def _orientation_settings(block: Mapping[str, Any]) -> dict[str, Any]:
    """The orientation check's settings, which an Increment's must equal (§3)."""
    return {key: block.get(key) for key in ("min_overlap", "min_variance", "allow_unverified")}
