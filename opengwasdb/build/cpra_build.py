"""A build that writes format 0.4.0: its Byte Genome, its settlement, and what its manifest
declares (#517, spec §2, §4.0, ADR 0108 §7–§9).

`--byte-genome PATH` names the reference every 0.4.0 build forms its CPRAs against, and is
what makes a build write 0.4.0: a build given none writes 0.3.0, as before (#517's builders
slice; the completion slice decides when 0.3.0 stops being written). `open_cpra_build` opens
the Byte Genome once per build and verifies it (`ByteGenome.verify`) before a source is read,
so no CPRA is formed against bytes that are not what their sidecar records (spec §2: "the one
statement of these refusals").

A `CpraBuild` then gives the manifest's three 0.4.0 entries, with spec §2's JSON types:
`cpra_normal_form`, `provenance.reference_sequence` and `provenance.admission` (`declared`).
A Hybrid writes the one `CpraDeclarations` into both of its manifests, so the two are equal.
What the routing settles against is the routing's own (`CpraSettlement.noted`).
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ogquery.genome import FORMAT_NAME, FORMAT_VERSION, ByteGenome

from opengwasdb.admission.record import ADMISSION_RULES
from opengwasdb.admission.rules import AdmissionCounts, Reason
from opengwasdb.model.manifest import ADMISSION_COUNTS_SHA256

if TYPE_CHECKING:
    from opengwasdb.variants.dbsnp_build import BuildDbsnp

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
    admission_counts_sha256: str | None = None

    def provenance(self) -> dict[str, Any]:
        """The provenances shared by CPRA Builds and the optional Hybrid summary digest."""
        provenance: dict[str, Any] = {
            "reference_sequence": self.reference_sequence, "admission": self.admission,
        }
        if self.admission_counts_sha256 is not None:
            provenance[ADMISSION_COUNTS_SHA256] = self.admission_counts_sha256
        return provenance


@dataclass
class CpraBuild:
    """One 0.4.0 build's Byte Genome, opened and verified, and the hashes of the bytes it
    verified."""

    genome: ByteGenome
    path: Path
    digest: str
    data_sha256: str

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


def switched_build(
    byte_genome: str | Path | None, variant_reference: str | Path | None = None
) -> CpraBuild | None:
    """A build's Byte Genome, opened and verified (`open_cpra_build`), or None: a 0.3.0
    build. Its ``variant_reference``'s version is checked here too, before any source is
    read: a 0.4.0 build reads version 2 alone, a 0.3.0 build refuses it
    (`require_reference_version`, spec §4.0). Every builder calls it first.

    TEMPORARY (epic #525): `--byte-genome` is the switch, and without it the build writes
    0.3.0, a recorded deviation from spec §21.3 ("no facility for writing an older
    format") and §2's refusal to run without it. The epic's last engine slice retires
    0.3.0 writing and makes the option required."""
    # On use: the reference reader is a builder's, and this module's manifest types are
    # imported by every release manifest.
    from opengwasdb.variants.reference import require_reference_version

    cpra = None if byte_genome is None else open_cpra_build(byte_genome)
    if variant_reference is not None:
        try:
            require_reference_version(variant_reference, cpras=cpra is not None)
        except BaseException:
            if cpra is not None:
                cpra.genome.close()
            raise
    return cpra


@contextmanager
def named_build(
    byte_genome: str | Path | None,
    dbsnp: str | Path | None,
    variant_reference: str | Path | None = None,
) -> Iterator[tuple[CpraBuild | None, BuildDbsnp | None]]:
    """Keep a verified 0.4.0 build reference pair open for the build (ADR 0110).

    Both inputs are required together. With neither supplied, retain the
    transitional 0.3.0 path and its Variant Reference version check. A 0.4.0 build's
    ``variant_reference``, an artifact extracted against another dbSNP table or none, is
    refused before any source is read (`require_extracted_with`), whatever the builder
    reads it for.
    """
    from opengwasdb.variants.dbsnp import DbsnpError
    from opengwasdb.variants.dbsnp_build import BuildDbsnp, cpra_dbsnp_identity
    from opengwasdb.variants.reference import require_extracted_with

    if (byte_genome is None) != (dbsnp is None):
        raise DbsnpError("--dbsnp and --byte-genome must be supplied together")
    cpra = switched_build(byte_genome, variant_reference)
    if cpra is None or dbsnp is None:
        yield None, None
    else:
        with cpra.genome:
            naming = BuildDbsnp.open(dbsnp, sequence_digest=cpra.digest)
            if variant_reference is not None:
                require_extracted_with(variant_reference, cpra_dbsnp_identity(naming.identity))
            yield cpra, naming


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
    try:
        genome.verify()
        # The verified handle owns the hashes. Reading the sidecar again might see a replacement.
        return CpraBuild(genome, Path(path), genome.digest(), genome.data_sha256())
    except BaseException:
        genome.close()
        raise


def admission_entry(counts: Iterable[AdmissionCounts]) -> dict[str, Any]:
    """`provenance.admission` (spec §2): the rule set, and every reason of it with the rows
    dropped for it, summed over every Analysis; a reason no row was dropped for is 0."""
    total = sum(counts, AdmissionCounts())
    return {
        "rules": ADMISSION_RULES,
        "dropped": {str(reason): int(total.dropped.get(reason, 0)) for reason in Reason},
    }
