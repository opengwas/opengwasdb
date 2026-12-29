"""What an Increment for a Hybrid and one for a Dense release share (ADR 0112 §3, ADR 0125).

An Increment is pinned to its SOURCE: a value recorded when a build or a completion read its
input, compared with SOURCE's own record or, where SOURCE recorded none, with the registry's
attestation (`--source-record`), never with a resemblance. This module holds what does not
depend on the layout: the provenance blocks, the attestation's identity, the pins of a 0.4.0
SOURCE's references and Admission rules, the encoding an Increment is written under, and the
check of its frequencies against SOURCE's EAF Baselines. `layouts.hybrid.increment` and
`layouts.dense.increment` each say what their own layout pins besides.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from opengwasdb.admission.record import ADMISSION_RULES, reason_mismatch
from opengwasdb.build.eaf_orientation import (
    EafOrientationReport,
    EafReference,
    check_eaf_orientation,
    enforce_eaf_orientation,
)
from opengwasdb.model.record_values import is_sha256
from opengwasdb.store.open import open_store
from opengwasdb.store_reader.encoding.plan import EafEncoding, SeEncoding, StoreEncoding
from opengwasdb.store_reader.manifest import StoreManifest
from opengwasdb.variants.dbsnp_build import cpra_dbsnp_identity, dbsnp_input_paths

__all__ = [
    "BUILD_INPUTS",
    "INCREMENT_OF",
    "INCREMENT_SOURCE",
    "IncrementSource",
    "PinError",
    "SourcePins",
    "attestation_identity",
    "attested_facts",
    "cpra_reference_pins",
    "orientation_against",
    "require_attested_mirrors",
    "require_cpra_dbsnp_inputs",
    "require_outside_source",
]

#: The provenance block a build writes: the facts an Increment is pinned to.
BUILD_INPUTS = "build_inputs"

#: The provenance block an Increment build writes: the release it was built for.
INCREMENT_OF = "increment_of"

#: Native pin and attestation record carried from Increment build through Completion.
INCREMENT_SOURCE = "increment_source"


class PinError(ValueError):
    """A pin no record anchors, or an attestation that contradicts SOURCE's record."""


@dataclass(frozen=True)
class SourcePins:
    """SOURCE's value for each pinned key, and the attested facts that gave one: a lineage
    entry records exactly those (§9)."""

    values: Mapping[str, Any]
    attested: Mapping[str, Any]

    def lineage_record(self) -> dict[str, Any] | None:
        """The lineage entry's `source_record`: the attested facts used, or None."""
        return dict(self.attested) if self.attested else None


def attestation_identity(record: Mapping[str, Any]) -> dict[str, Any]:
    """Who accepted the attestation and from what: refused where it does not say."""
    if not record.get("attested_by"):
        raise PinError(
            "the --source-record names no attested_by: an attestation records who "
            "accepted it (ADR 0112 §3, §9)"
        )
    return {"attested_by": record["attested_by"], "evidence": record.get("evidence")}


def attested_facts(
    manifest: StoreManifest, fingerprint: Mapping[str, Any], ld_panel_digest: str,
) -> dict[str, Any]:
    """The facts of a 0.4.0 SOURCE that its own release holds and an attestation of it must
    state (`require_attested_mirrors`): which release it is, by its content too, how its
    CPRAs are formed and named, and the LD panel it was completed against."""
    return {
        "format_version": manifest.format_version,
        "store_id": manifest.store_id,
        "release_id": manifest.release_id,
        "source_fingerprint": dict(fingerprint),
        "cpra_normal_form": manifest.cpra_normal_form_entry,
        "dbsnp": cpra_dbsnp_identity(manifest.provenance["dbsnp"]),
        "ld_panel_digest": ld_panel_digest,
    }


def require_attested_mirrors(record: Mapping[str, Any], mirrors: Mapping[str, Any]) -> None:
    """A CPRA attestation is of this SOURCE: each fact SOURCE itself holds (``mirrors``) is
    the one it states, and it names the evidence it was accepted on (ADR 0112 §11)."""
    for key, value in mirrors.items():
        if record.get(key) != value:
            raise PinError(f"CPRA --source-record {key} differs from SOURCE")
    if not record.get("evidence"):
        raise PinError("CPRA --source-record must name the accepted evidence")


def cpra_reference_pins(provenance: Mapping[str, Any]) -> str:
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


def require_cpra_dbsnp_inputs(files: object) -> None:
    """``files`` gives the SHA-256 of every dbSNP file a writer consumes, and no other."""
    if (not isinstance(files, Mapping) or files.keys() != dbsnp_input_paths(Path(".")).keys()
            or not all(is_sha256(value) for value in files.values())):
        raise PinError("CPRA --source-record dbsnp_inputs must pin every consumed dbSNP file")


def require_outside_source(source: Path, *written: Path) -> None:
    """Nothing an Increment's build writes lies in SOURCE, or holds it."""
    for path in (each.resolve() for each in written):
        if path.is_relative_to(source) or source.is_relative_to(path):
            raise PinError("Increment output and Admission Record must be outside its SOURCE")


def _orientation_settings(block: Mapping[str, Any]) -> dict[str, Any]:
    """The orientation check's settings, which an Increment's must equal (§3)."""
    return {key: block.get(key) for key in ("min_overlap", "min_variance", "allow_unverified")}


@dataclass(frozen=True)
class IncrementSource:
    """The release an Increment is built for (`--increment-of SOURCE`), as its build reads
    it: SOURCE's identity, its pins, its Store Encoding and the records the build's own
    settings must equal. Each layout's own subclass opens it and refuses what it must."""

    path: Path
    store_id: str
    release_id: str
    pins: SourcePins
    encoding: StoreEncoding
    provenance: Mapping[str, Any]
    reference_assembly: str
    association_coverage: str
    format_version: str
    #: The attestation, as given: a resumed build reopens SOURCE with it.
    record: Mapping[str, Any] | None = None
    #: SOURCE's content fingerprint when the build opened it (`release_fingerprint`): a
    #: checkpoint records it, so a resume refuses another release at the same path.
    fingerprint: Mapping[str, Any] | None = None

    def as_record(self) -> dict[str, Any]:
        """The Increment's `provenance.increment_of` block."""
        return {"store_id": self.store_id, "release_id": self.release_id}

    def setting_faults(self, settings: Mapping[str, Any]) -> list[str]:
        """Each of the build's ``settings`` that SOURCE's record does not share, and a
        SOURCE whose plan keeps no EAF Baselines to verify an added Analysis against."""
        held = {
            "association_coverage": self.association_coverage,
            "reference_assembly": self.reference_assembly,
            **_orientation_settings(self.provenance.get("eaf_orientation", {})),
        }
        found = [
            f"{key}: the Increment's {settings.get(key)!r}, SOURCE's {value!r}"
            for key, value in held.items() if settings.get(key) != value
        ]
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
        against (§3): each sampled ALID's (or CPRA's) baseline, `reference_id`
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
        """SOURCE's EAF Baseline per row of its Variant Axis, and the sha256 of the stored
        arrays it was read from: each layout's own."""
        raise NotImplementedError


def orientation_against(
    source: IncrementSource, observations: Mapping[str, Mapping[str, float]], *,
    allow_unverified: bool, panel_frequencies: frozenset[str],
) -> EafOrientationReport:
    """An Increment's orientation check, against its release's EAF Baselines (ADR 0112 §3,
    D1), enforced. An Analysis whose frequencies are the LD panel's is not checked (ADR
    0123)."""
    sites = sorted({
        alid for analysis_id, observed in observations.items()
        if analysis_id not in panel_frequencies for alid in observed
    })
    report = check_eaf_orientation(
        observations, reference=source.eaf_reference(sites), n_sites=len(sites),
        panel_frequencies=panel_frequencies,
    )
    enforce_eaf_orientation(report, allow_unverified=allow_unverified)
    return report
