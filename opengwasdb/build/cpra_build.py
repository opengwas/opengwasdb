"""A build that writes format 0.4.0: its Byte Genome, its settlement, and what its manifest
declares (#517, spec §2, §4.0, ADR 0108 §7–§9).

`--byte-genome PATH` names the reference every 0.4.0 build forms its CPRAs against, and is
what makes a build write 0.4.0: a build given none writes 0.3.0, as before (#517's builders
slice; the completion slice decides when 0.3.0 stops being written). `open_cpra_build` opens
the Byte Genome once per build and verifies it (`ByteGenome.verify`) before a source is read,
so no CPRA is formed against bytes that are not what their sidecar records (spec §2: "the one
statement of these refusals").

A `CpraBuild` then gives the two things a builder needs from it:

- the routing's settlement (`settlement`): the genome, and each site's declarations as the
  build's readers noted them in Pass 1 (`SiteDeclarations`);
- the manifest's three 0.4.0 entries, with spec §2's JSON types: `cpra_normal_form`,
  `provenance.reference_sequence` and `provenance.admission` (`declarations`). A Hybrid
  writes the one `CpraDeclarations` into both of its manifests, so the two are equal.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ogquery.genome import FORMAT_NAME, FORMAT_VERSION, ByteGenome, sidecar_path

from opengwasdb.admission.record import ADMISSION_RULES
from opengwasdb.admission.rules import AdmissionCounts, Reason
from opengwasdb.variants.routing.cpra import CpraSettlement, SiteDeclarations

log = logging.getLogger(__name__)

#: The one assembly a Byte Genome, and so a 0.4.0 release, exists for (spec §4.0).
CPRA_ASSEMBLY = "GRCh38"

#: The option every build names its Byte Genome by (spec §2).
BYTE_GENOME_OPTION = "--byte-genome"


class ByteGenomeRefused(ValueError):
    """A Byte Genome a 0.4.0 build cannot form CPRAs against: not GRCh38's, or not what its
    sidecar records (`ByteGenome.verify` raises the latter's own error)."""


@dataclass(frozen=True)
class CpraDeclarations:
    """A 0.4.0 manifest's three entries (spec §2), each a JSON value: ``normal_form`` is
    `cpra_normal_form`, ``reference_sequence`` is `provenance.reference_sequence`, and
    ``admission`` is `provenance.admission`."""

    normal_form: dict[str, Any]
    reference_sequence: dict[str, Any]
    admission: dict[str, Any]

    def provenance(self) -> dict[str, Any]:
        """The two entries a manifest's `provenance` holds."""
        return {"reference_sequence": self.reference_sequence, "admission": self.admission}


@dataclass
class CpraBuild:
    """One 0.4.0 build's Byte Genome, opened and verified, and the declarations its readers
    note in Pass 1 (`SiteDeclarations`)."""

    genome: ByteGenome
    path: Path
    digest: str
    data_sha256: str
    declarations: SiteDeclarations = field(default_factory=SiteDeclarations)

    @property
    def settlement(self) -> CpraSettlement:
        """What the build's routing settles its sites against (`route_variants(cpra=…)`)."""
        return CpraSettlement(self.genome, self.declarations)

    def declared(self, admission: Mapping[str, AdmissionCounts]) -> CpraDeclarations:
        """The manifest's three 0.4.0 entries, ``admission`` being the build's Admission
        Record counts by Analysis (`AdmissionRecord.finish`)."""
        return CpraDeclarations(
            normal_form={
                "alleles": "ref_alt",
                "signed_for": "alt",
                "indels": "left_aligned",
                "sequence": {"assembly": CPRA_ASSEMBLY, "digest": self.digest},
            },
            reference_sequence={
                "assembly": CPRA_ASSEMBLY,
                "digest": self.digest,
                "sha256": self.data_sha256,
                "format": FORMAT_NAME,
                "format_version": FORMAT_VERSION,
                "path": str(self.path),
                "source": self.genome.provenance,
            },
            admission=admission_entry(admission.values()),
        )


def open_cpra_build(path: str | Path) -> CpraBuild:
    """Open the Byte Genome ``path`` for a 0.4.0 build and verify it, once.

    Refuses (`ByteGenomeRefused`) a genome of any assembly but GRCh38, and raises ogquery's
    `ByteGenomeMismatch` for one whose bytes are not what its sidecar records: its contigs'
    SHA-256s, its sequence digest, its data file's SHA-256 (spec §2)."""
    genome = ByteGenome.open(path)
    if genome.assembly != CPRA_ASSEMBLY:
        genome.close()
        raise ByteGenomeRefused(
            f"{path} is a Byte Genome of {genome.assembly}; a 0.4.0 release's CPRAs are "
            f"formed on {CPRA_ASSEMBLY} only (spec §4.0)"
        )
    log.info("Byte Genome %s: verifying its bytes against its sidecar", path)
    genome.verify()
    recorded = json.loads(sidecar_path(genome.path).read_text(encoding="utf-8"))
    return CpraBuild(genome, Path(path), genome.digest(), str(recorded["data_sha256"]))


def admission_entry(counts: Iterable[AdmissionCounts]) -> dict[str, Any]:
    """`provenance.admission` (spec §2): the rule set, and every reason of it with the rows
    dropped for it, summed over every Analysis; a reason no row was dropped for is 0."""
    total = sum(counts, AdmissionCounts())
    return {
        "rules": ADMISSION_RULES,
        "dropped": {str(reason): int(total.dropped.get(reason, 0)) for reason in Reason},
    }
