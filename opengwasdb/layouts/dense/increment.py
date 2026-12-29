"""An Increment for a Dense release: built on SOURCE's own Variant Axis (ADR 0125 §2, §5).

`build-dense-vcf --increment-of SOURCE` gives routing SOURCE's axis, by CPRA, as its
reference: a source row with no row there is dropped as `off_axis`, and how many each
Analysis read and lost is recorded in the Increment (`INCREMENT_ROWS`), for the splice to
publish. SOURCE is a Reference-Completed Dense release of format 0.4.0.

The axis stands in the Variant Reference's place among the pins, so an Increment may come from
GRCh37 or GRCh38 files, or both: each row is placed on a fixed GRCh38 axis and checked against
the reference sequence, and no key's fate depends on another file (ADR 0125 §2). The build's
rules besides Admission are recorded and not pinned, as in a 0.4.0 Hybrid's (ADR 0124): they
judge a whole Analysis against its own source, and never which rows it keeps.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from opengwasdb.admission.record import ADMISSION_RULES
from opengwasdb.admission.rules import AdmissionCounts, Reason
from opengwasdb.build.cpra_build import CpraBuild
from opengwasdb.build.effect_consistency import EFFECT_CONSISTENCY_RULES
from opengwasdb.layouts.build_manifest import ManifestRow
from opengwasdb.layouts.increment import (
    BUILD_INPUTS,
    INCREMENT_OF,
    INCREMENT_SOURCE,
    IncrementSource,
    PinError,
    SourcePins,
    attestation_identity,
    attested_facts,
    cpra_reference_pins,
    require_attested_mirrors,
    require_cpra_dbsnp_inputs,
)
from opengwasdb.model.digests import compute_file_sha256
from opengwasdb.model.record_values import is_sha256
from opengwasdb.store.fingerprint import release_fingerprint
from opengwasdb.store.open import OpenGWASDBStore, open_store
from opengwasdb.store_reader.format import CPRA_FORMAT_VERSION
from opengwasdb.store_reader.release import release_arrays
from opengwasdb.variants.dbsnp_build import (
    BuildDbsnp,
    cpra_dbsnp_identity,
    dbsnp_input_digests,
)
from opengwasdb.variants.reference import VariantReference

__all__ = [
    "DENSE_BUILD_PINS",
    "INCREMENT_ROWS",
    "DenseIncrementTarget",
    "dense_build_inputs",
    "increment_records",
    "require_source_axis",
]

#: The `build_inputs` keys an Increment's record must equal SOURCE's, value for value.
DENSE_BUILD_PINS = ("cpra_normal_form", "byte_genome_sha256", "dbsnp", "dbsnp_inputs")

#: The provenance block a Dense Increment records of its rows: for each Analysis, how many
#: its source gave (`rows_read`) and how many had no row on SOURCE's axis (`off_axis`).
INCREMENT_ROWS = "increment_rows"

#: The CPRA Variant Reference format an axis is given to routing as (spec §4.0).
_CPRA_REFERENCE_VERSION = 2


def dense_build_inputs(
    rows: Sequence[ManifestRow], cpra: CpraBuild, naming: BuildDbsnp,
    variant_reference: str | Path | None,
) -> dict[str, Any]:
    """The `provenance.build_inputs` of a 0.4.0 Dense build (spec §2c): what it read, each
    digest taken as it starts, and the rules it judged by."""
    return {
        "variant_reference_sha256": (
            None if variant_reference is None else compute_file_sha256(variant_reference)
        ),
        "cpra_normal_form": cpra.declared({}).normal_form,
        "byte_genome_sha256": cpra.data_sha256,
        "dbsnp": cpra_dbsnp_identity(naming.identity),
        "dbsnp_inputs": dbsnp_input_digests(naming.table),
        "build_rules": {
            "admission": ADMISSION_RULES, "effect_consistency": EFFECT_CONSISTENCY_RULES,
        },
        "source_assembly": [
            {"analysis_id": row.trait_id, "source_assembly": row.source_assembly} for row in rows
        ],
    }


def increment_records(
    target: DenseIncrementTarget, admission: Mapping[str, AdmissionCounts],
) -> dict[str, Any]:
    """An Increment's own provenance blocks: the release it was built for, how SOURCE was
    found and pinned, and each Analysis's rows read and rows off SOURCE's axis."""
    return {
        INCREMENT_OF: target.as_record(),
        INCREMENT_SOURCE: {
            **target.pins.attested,
            "source_path": str(target.path),
            "source_fingerprint": dict(target.fingerprint or {}),
        },
        INCREMENT_ROWS: {"analyses": [
            {
                "analysis_id": analysis_id,
                "rows_read": counts.examined,
                "off_axis": counts.dropped.get(Reason.OFF_AXIS, 0),
            }
            for analysis_id, counts in admission.items()
        ]},
    }


def require_source_axis(built: Sequence[str], source: Sequence[str]) -> None:
    """The axis an Increment's build wrote is SOURCE's, row for row: a splice only adds
    columns."""
    if list(built) != list(source):
        raise PinError(
            f"--increment-of: the build's Variant Axis ({len(built):,} rows) is not SOURCE's "
            f"({len(source):,} rows) in SOURCE's order (ADR 0125 §1)"
        )


def _source_pins(
    root: OpenGWASDBStore, record: Mapping[str, Any] | None, fingerprint: Mapping[str, Any],
) -> SourcePins:
    """SOURCE's pins, from what it recorded and, for the dbSNP files its build consumed,
    which a release built before `build_inputs` never recorded, the attestation (ADR 0125
    §5). An attestation given is held to everything SOURCE itself says."""
    manifest = root.manifest
    provenance = manifest.provenance
    completion = provenance.get("completion", {})
    digest, ancestry = completion.get("ld_panel_digest"), completion.get("ancestry")
    if not is_sha256(digest) or not ancestry:
        raise PinError("SOURCE's completion must pin its LD panel's digest and ancestry")
    mirrors = attested_facts(manifest, fingerprint, digest)
    attested: dict[str, Any] = {}
    if record is not None:
        require_attested_mirrors(record, mirrors)
        attested = {**mirrors, **attestation_identity(record)}
    recorded = provenance.get(BUILD_INPUTS, {}).get("dbsnp_inputs")
    files = _consumed_dbsnp(recorded, None if record is None else record.get("dbsnp_inputs"))
    if recorded is None:
        attested["dbsnp_inputs"] = files
    return SourcePins({
        **mirrors, "dbsnp_inputs": files, "ld_ancestry": ancestry,
        "byte_genome_sha256": cpra_reference_pins(provenance),
    }, attested)


def _consumed_dbsnp(recorded: Any, given: Any) -> Any:
    """The digests of the dbSNP files SOURCE's build consumed: those it ``recorded``, which
    an attestation may not contradict, else those the attestation has ``given``."""
    if recorded is None and given is None:
        raise PinError(
            "SOURCE records no dbsnp_inputs, the dbSNP files its build consumed, and no "
            "--source-record attests them: an Increment's pins are never assumed (ADR 0125 §5)"
        )
    if recorded is not None and given is not None and given != recorded:
        raise PinError("CPRA --source-record dbsnp_inputs differs from SOURCE's build_inputs")
    files = given if recorded is None else recorded
    require_cpra_dbsnp_inputs(files)
    return files


@dataclass(frozen=True)
class DenseIncrementTarget(IncrementSource):
    """The Dense release an Increment is built for (`build-dense-vcf --increment-of
    SOURCE`), as its build and its completion read it (`IncrementSource`)."""

    @classmethod
    def open(
        cls, path: str | Path, record: Mapping[str, Any] | None = None,
    ) -> DenseIncrementTarget:
        """SOURCE, after refusing anything but a Reference-Completed Dense release of format
        0.4.0, or a pin neither its manifest nor ``record`` anchors."""
        root = open_store(Path(path).resolve())
        manifest = root.manifest
        if (manifest.primary_layout.value, manifest.completion_state.value) != (
            "dense", "reference_completed"
        ):
            raise PinError(
                f"--increment-of {root.path}: a {manifest.completion_state.value} "
                f"{manifest.primary_layout.value} release; build-dense-vcf builds an Increment "
                "for a Reference-Completed Dense release only (ADR 0125 §2)"
            )
        if manifest.format_version != CPRA_FORMAT_VERSION:
            raise PinError(
                f"--increment-of {root.path}: format {manifest.format_version}; an Increment of "
                f"a Dense release is built on its CPRAs, which only {CPRA_FORMAT_VERSION} has "
                "(ADR 0125 §2)"
            )
        fingerprint = release_fingerprint(root.path)
        return cls(
            path=root.path, store_id=manifest.store_id, release_id=manifest.release_id,
            pins=_source_pins(root, record, fingerprint), encoding=manifest.encoding,
            provenance=manifest.provenance, reference_assembly=manifest.reference_assembly,
            association_coverage=manifest.association_coverage.value,
            format_version=manifest.format_version, record=record, fingerprint=fingerprint,
        )

    @classmethod
    def reopened(
        cls, provenance: Mapping[str, Any], path: str | Path | None = None,
    ) -> DenseIncrementTarget:
        """The SOURCE an Increment's ``provenance`` names, at ``path`` or where its build
        read it, refused unless it is byte for byte the release the build was pinned to."""
        held = provenance.get(INCREMENT_SOURCE)
        if not isinstance(held, Mapping) or not held.get("source_path"):
            raise PinError("a Dense Increment's completion requires its build's increment_source")
        target = cls.open(path or held["source_path"], held if held.get("attested_by") else None)
        if (provenance.get(INCREMENT_OF) != target.as_record()
                or held.get("source_fingerprint") != target.fingerprint):
            raise PinError(
                f"--increment-of {target.path}: not the release this Increment was built for "
                f"({provenance.get(INCREMENT_OF)}), or it has changed since; build it again"
            )
        return target

    def refuse(self, inputs: Mapping[str, Any], settings: Mapping[str, Any]) -> None:
        """Refuse, before a source is read, a build whose ``inputs`` or ``settings`` are not
        SOURCE's, naming each (ADR 0125 §5)."""
        found = [
            f"{key}: the Increment's {inputs.get(key)!r}, SOURCE's {self.pins.values[key]!r}"
            for key in DENSE_BUILD_PINS if inputs.get(key) != self.pins.values[key]
        ]
        found += self.setting_faults(settings)
        if settings.get("store_id") != self.store_id:
            found.append(f"store_id: the Increment's {settings.get('store_id')!r}, SOURCE's "
                         f"{self.store_id!r}")
        if found:
            raise PinError(
                f"--increment-of {self.path}: this build would not be pinned to it "
                f"(ADR 0125 §5): {'; '.join(found)}"
            )

    def axis(self) -> VariantReference:
        """SOURCE's Variant Axis as the build's Variant Reference: every row, observed or
        added by completion, in its stored order. It names no source keys, so routing places
        each source row itself; its lookup is left empty, since routing never reads one that
        names none. The genome its CPRAs were formed on is pinned, so they are not checked
        against it again."""
        with closing(open_store(self.path).variant_axis(aliases=False)) as axis:
            rows = np.arange(axis.n_variants, dtype=np.int64)
            cpras = axis.alid_index.alids(rows, expect_space=axis.index_space).tolist()
        return VariantReference(
            alids=cpras, source_lookup={}, rsid_by_alid={}, explicit_source_keys=False,
            reoriented=frozenset(), version=_CPRA_REFERENCE_VERSION,
        )

    def _baselines(self) -> tuple[np.ndarray, str]:
        held = np.asarray(release_arrays(self.path)["eaf_baseline"][:], np.float32)
        return held, hashlib.sha256(held.tobytes()).hexdigest()
