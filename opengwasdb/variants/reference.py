"""Variant Reference artifacts: a routing, frozen, for single-pass builds (issue #185).

A Variant Reference is the precomputed variant axis a build stores against,
plus the mapping from a source's own ``(chrom, pos, ref, alt)`` coordinate to
the canonical hg38 ALID whose row it populates. A build given one routes by it
(`opengwasdb.variants.routing.FromReference`) instead of by Pass 1's lifted
union. This module is the artifact format -- reading, writing, and the rsid
oracles a routing is checked against; extracting one from a manifest's
sources is Variant Routing's (`opengwasdb.variants.routing.extract_variant_reference`).

Three inputs are accepted, distinguished by content rather than by suffix:

* ``*.variant-ref.tsv.gz`` -- the artifact the standalone
  ``extract-variant-reference`` stage writes (issue #187). It carries explicit
  ``routed_source_keys``, so an hg19 source variant resolves to its lifted
  hg38 ALID without re-running Pass 1, and ``reoriented_keys``, the source
  keys whose statistics that lift re-oriented (issue #354). An artifact whose
  routing column is still ``source_keys`` predates that record and is refused
  (`refuse_unmarked_artifact`): it cannot say which keys the lift re-oriented,
  and if it was written before extraction refused a reverse-strand lift it may
  name their ALIDs on the source's strand. The column was renamed so that an
  engine before issue #354, which requires ``source_keys``, refuses this
  format in turn rather than read it without its re-orientation.
* a plain ALID list -- one canonical GRCh38 ALID per line. Source keys are the
  ALID's own coordinate (either allele order only for equal-length alleles).
* a store ``variants.tsv.gz`` -- the Store Variant Table. Source keys are
  identity, as for a plain list.

Anything that cannot be read as one of these fails loudly. A build must not
proceed against an empty or corrupt axis and silently store nothing -- an empty
result indistinguishable from a real answer is the failure mode this package
exists to prevent.

An input containing indels must declare reference-first semantics with
``REFERENCE_FIRST_MARKER`` as its first physical line (owner, 16 Nov 2026,
issue #381). Unmarked SNV/substitution inputs remain usable; detached Store
tables have no format-version exemption. Parsing and refusal live here so
streaming consumers cannot mistake historical sorted deletions for insertions.

**Version 2** (spec §4.0, #517) is a 0.4.0 build's: declared by `CPRA_MARKER`, every key
in it is a CPRA, normal by shape (`ogquery.cpra_query.parse_cpra`), or the input is
refused naming its row. An artifact's columns are version 1's with ``alid`` as
``cpra`` and ``a1``, ``a2`` as ``ref``, ``alt``, and no ``rsid`` column; a plain list
holds one CPRA a line. Its ``reoriented_keys`` lists the routed source keys whose
statistics, as their source signs them, are for the CPRA's REF. Each reader takes
``cpras``: a 0.4.0 build's (True) refuses version 1 and an undeclared input, a 0.3
build's (False) refuses version 2 (`UnsupportedReferenceVersion`). A
`VariantReference` read from version 2 holds its CPRAs in ``alids`` and says so by
``version``.
"""

from __future__ import annotations

import gzip
import hashlib
import itertools
import json
import logging
import os
import resource
import tempfile
import time
from collections import Counter
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import IO, Any, Literal, TypeVar

from ogquery.cpra_query import parse_cpra
from ogquery.genome import ByteGenome
from ogquery.identity import VariantNormalisationError

from opengwasdb.model.digests import compute_file_sha256
from opengwasdb.store_reader.alid import parse_canonical_alid
from opengwasdb.store_reader.variant_axis import variant_table_path
from opengwasdb.variants.axis import alid_sort_key
from opengwasdb.variants.legacy_table import iter_variant_records
from opengwasdb.variants.normalise import SourceKey as SourceKey
from opengwasdb.variants.normalise import canonical_alid, folded_site
from opengwasdb.variants.windows import DEFAULT_WINDOW_SIZE_MB, window_key, window_size_bp

log = logging.getLogger(__name__)

__all__ = [
    "ConversionReport",
    "CPRA_MARKER",
    "REFERENCE_FIRST_MARKER",
    "UnsupportedReferenceVersion",
    "UnmarkedArtifactError",
    "VariantReference",
    "convert_variant_reference",
    "cpra_artifact_header",
    "expected_rsids_by_routed_key",
    "expected_rsids_by_routing",
    "iter_reference_alids",
    "read_variant_reference",
    "reference_dbsnp",
    "refuse_unmarked_artifact",
    "require_extracted_with",
    "require_reference_version",
    "require_rsids_match_expected",
    "require_written_rsids_match",
    "write_variant_reference",
]

#: Columns the artifact writer emits; the reader requires every one but
#: ``rsid`` (a source that named no rsid writes it blank).
_ARTIFACT_COLUMNS = (
    "alid", "chromosome", "position", "a1", "a2", "routed_source_keys", "reoriented_keys"
)

#: The routing column of an artifact written before issue #354.
_UNMARKED_ROUTING_COLUMN = "source_keys"

#: Version 1 declares reference-first indels. A tab makes an older full reader
#: refuse this as an unknown header instead of losing an artifact's routing.
REFERENCE_FIRST_MARKER = "#opengwasdb-variant-reference\t1\n"
#: Version 2 (spec §4.0, #517): every key is a CPRA, a 0.4.0 build's.
CPRA_MARKER = "#opengwasdb-variant-reference\t2\n"
_MARKER_NAME = "#opengwasdb-variant-reference"
#: Each marker's version; an input with none is version 0, undeclared.
_VERSIONS = {REFERENCE_FIRST_MARKER.rstrip("\n"): 1, CPRA_MARKER.rstrip("\n"): 2}
#: A version-2 artifact's columns, by version 1's name for each: ``alid`` is ``cpra``,
#: ``a1`` and ``a2`` are ``ref`` and ``alt`` (spec §4.0). It has no ``rsid`` column.
_CPRA_COLUMNS = {"cpra": "alid", "ref": "a1", "alt": "a2"}

#: The artifact's preamble. The streaming extraction writes it as the first
#: gzip member (issue #196). ``routed_source_keys`` and ``reoriented_keys`` mark
#: an artifact that records the lift's re-orientation (issue #354).
ARTIFACT_HEADER = (
    REFERENCE_FIRST_MARKER
    + "#alid\tchromosome\tposition\ta1\ta2\trsid\trouted_source_keys\treoriented_keys\n"
)
CPRA_ARTIFACT_HEADER = (
    CPRA_MARKER + "#cpra\tchromosome\tposition\tref\talt\trouted_source_keys\treoriented_keys\n"
)
#: The line a version-2 artifact names the dbSNP table it was extracted against by, after
#: its marker: this, a tab, and the table's naming identity as one JSON object
#: (`dbsnp_build.cpra_dbsnp_identity`). Its routes keep and drop what that table decides
#: (#542, #543), so a build with another table, or one given an artifact without the
#: line, refuses it (`require_extracted_with`). An engine before it refuses the line as
#: a header naming no ``cpra`` column.
DBSNP_LINE = "#dbsnp"


def cpra_artifact_header(dbsnp: Mapping[str, Any]) -> str:
    """A version-2 artifact's preamble, naming the dbSNP table it was extracted against
    (`DBSNP_LINE`)."""
    named = json.dumps(dict(dbsnp), sort_keys=True, separators=(",", ":"))
    return CPRA_ARTIFACT_HEADER.replace(CPRA_MARKER, f"{CPRA_MARKER}{DBSNP_LINE}\t{named}\n", 1)


class UnsupportedReferenceVersion(ValueError):
    """A Variant Reference of a version this build does not read: a 0.4.0 build reads
    version 2 alone, and a 0.3 build versions 1 and 0 (spec §4.0)."""


class UnmarkedArtifactError(ValueError):
    """A Variant Reference artifact predates the record of the lift's re-orientation.

    Such an artifact names its routing column ``source_keys`` and carries no
    ``reoriented_keys``. Read as it stands, it would re-orient nothing, and a
    key whose statistics the lift re-oriented would be stored with the
    source's sign; written before extraction refused a reverse-strand lift, it
    may also name that key's ALID on the source's strand, so even its ALIDs
    cannot be checked against. Nothing in the file says which, so every reader
    of an artifact refuses it, and the remedy is to extract it again (issue
    #354).
    """


def refuse_unmarked_artifact(columns: Sequence[str], path: str | Path) -> None:
    """Refuse a reference whose header names the pre-#354 routing column.

    ``columns`` is the header's field names, without a leading ``#``. Every
    reader of a reference calls this on the header alone, before any row, so
    a streaming reader stays streaming; a plain ALID list and a Store Variant
    Table name no such column and pass.
    """
    if _UNMARKED_ROUTING_COLUMN in columns:
        raise UnmarkedArtifactError(
            f"variant reference {path} is a Variant Reference artifact from an engine "
            "before issue #354 (its routing column is source_keys, which the format "
            "renamed when it added reoriented_keys): it cannot say which source keys "
            "the lift re-oriented, and one written before extraction refused a "
            "reverse-strand lift may name their ALIDs on the source's strand. Extract it "
            "again with `opengwasdb extract-variant-reference` from the manifest it was "
            "made from."
        )


@dataclass(frozen=True)
class VariantReference:
    """A precomputed variant axis and the source coordinates resolving to it.

    ``source_lookup`` maps a source's raw ``(chrom, pos, ref, alt)`` (the exact
    tuple a ``SourceReader`` streams) to the canonical hg38 ALID whose row it
    populates. ``explicit_source_keys`` records whether that mapping came from
    an artifact's ``routed_source_keys`` column or was inferred by identity, so a
    caller can tell a genuinely-hg38 panel from one carrying hg19 provenance.
    ``reoriented`` holds the source keys whose statistics the lift re-oriented
    (a reverse-strand chain block that made the other allele A1), which a
    routing negates and complements as Pass 1 does; it is empty for an
    identity reference, which nothing lifted (issue #354).
    """

    alids: list[str]
    source_lookup: dict[SourceKey, str]
    rsid_by_alid: dict[str, str]
    explicit_source_keys: bool
    reoriented: frozenset[SourceKey]
    #: The format's version: 2 where every key in ``alids`` is a CPRA and ``reoriented``
    #: the keys whose statistics are for its REF (spec §4.0), else 1, or 0 undeclared.
    version: int = 1


def read_variant_reference(path: str | Path, *, cpras: bool = False) -> VariantReference:
    """Read a variant reference, failing loudly on anything unreadable.

    A header selects the artifact or Store Variant Table reader by its columns,
    after an optional versioned semantics marker; otherwise it is a plain ALID
    list. Identity headers accept the resolver's historical case-insensitive
    ``alid``, ``variant_id`` and ``id``, separated by tabs or whitespace. An
    unmarked input containing an indel fails before returning any routing.
    ``cpras`` is a 0.4.0 build's: it reads version 2 alone, and a 0.3 build refuses it
    (`UnsupportedReferenceVersion`, spec §4.0).
    """
    reference_path = Path(path)
    if not reference_path.is_file():
        raise ValueError(f"variant reference {reference_path} does not exist")
    version, header, lines = _read_header_and_lines(reference_path, cpras=cpras)
    if header is None:
        return _reference_from_alid_lines(reference_path, lines, version)
    refuse_unmarked_artifact(header, reference_path)
    if _artifact_header(header):
        return _reference_from_artifact(reference_path, header, lines, version)
    if "alid" in header:
        return _reference_from_store_table(reference_path, header, lines, version)
    raise ValueError(
        f"variant reference {reference_path} has neither an 'alid' nor a "
        "'routed_source_keys' column"
    )


def iter_reference_alids(path: str | Path, *, cpras: bool = False) -> Iterator[str]:
    """Stream declared Variant Reference identities without retaining routing.

    Plain lists and tables share the full reader's semantics marker and refusal
    policy. Consumers must exhaust the iterator before using its result: an
    unmarked indel anywhere refuses the input, not only at requested positions.
    Memory is bounded by one row, including gzip inputs (issue #381). ``cpras`` reads a
    version-2 reference's CPRAs, as `read_variant_reference` does.
    """
    reference_path = Path(path)
    with _reference_input(reference_path, cpras=cpras) as (version, header, lines):
        if header is not None and "alid" not in header:
            raise ValueError(
                f"reference {reference_path} is tab-separated but has no 'alid' column"
            )
        column = header.index("alid") if header is not None else None
        for line in lines:
            token = _reference_token(line, column, reference_path)
            if token is not None:
                yield _key(token, reference_path, version)


#: A candidate or routing key: the raw source tuple, or the string form a
#: route table keys it by (`opengwasdb.variants.routing.keys.routing_key`).
_SiteKeyT = TypeVar("_SiteKeyT")


def expected_rsids_by_routed_key(
    rsid_by_site: Mapping[_SiteKeyT, str],
    routing: Mapping[str, str],
    key: Callable[[_SiteKeyT], str],
    *,
    drop_disputed: bool = False,
    named: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """The oracle for a *raw* candidate map routed through a build's key function.

    It walks the raw candidates in their own `(rank, site)` order and applies
    ``key`` itself to each before looking the site up, rather than reading a map
    that was already keyed: a preparation that collapses two raw sites onto one
    key and keeps the wrong name therefore disagrees here, which an oracle
    sharing that preparation by construction could not see (issue #255 round 4).

    Takes the first non-empty rsid per routed ALID, exactly as
    `expected_rsids_by_routing` does for an already-keyed map. With
    ``drop_disputed`` -- a build run under ``--on-rsid-conflict drop`` -- a
    variant that any key whose sites name more than one rsid routes to expects
    no name at all (issue #306).

    ``named`` is a Variant Reference's own names, which win (issue #258): they
    are the first candidates, ahead of every source, so a variant the reference
    names expects that name whatever its sources say or dispute.
    """
    if drop_disputed:
        return _expected_without_disputed_keys(rsid_by_site, routing, key, named or {})
    expected: dict[str, str] = dict(named or {})
    for site, rsid in rsid_by_site.items():
        alid = routing.get(key(site))
        if alid and rsid and alid not in expected:
            expected[alid] = rsid
    return expected


def _expected_without_disputed_keys(
    rsid_by_site: Mapping[_SiteKeyT, str],
    routing: Mapping[str, str],
    key: Callable[[_SiteKeyT], str],
    named: Mapping[str, str],
) -> dict[str, str]:
    """`expected_rsids_by_routed_key` when a disputed variant names nothing.

    Finds the disputed keys itself rather than taking the build's list, so a
    build that missed one -- and kept a name its sources disagree on -- fails
    the comparison. Any ALID a disputed key routes to expects no name, whatever
    another key routed there says. Each key's first name is kept in the order
    its first named site came, which is the raw `(rank, site)` order restricted
    to named sites, so the first key routed to an ALID is the one the raw walk
    finds. A variant ``named`` names expects that name, disputed or not.
    """
    first_name, disputed = _first_names_and_disputed_keys(rsid_by_site, key)
    unnamed = {routing.get(routed) for routed in disputed}
    expected: dict[str, str] = dict(named)
    for routed, rsid in first_name.items():
        alid = routing.get(routed)
        if alid and alid not in expected and alid not in unnamed:
            expected[alid] = rsid
    return expected


def expected_rsids_by_routing(
    rsid_by_site: Mapping[_SiteKeyT, str], routing: Mapping[_SiteKeyT, str]
) -> dict[str, str]:
    """An independent oracle for the ALID -> rsid map a harvest should produce.

    Deliberately simple and separate from `_rekey_rsids_to_alids` and from how
    the routing was built: it walks the candidates in the mapping's own order
    (Pass 1's `(rank, site)`, which a dict preserves), takes the first non-empty
    rsid per *routed* ALID, and returns the exact map. Comparing the resolved
    map against this is what makes the issue #255 check value-sensitive -- a run
    that keeps every key but attaches the wrong name to one of them disagrees
    here, which a set-membership check cannot see.
    """
    expected: dict[str, str] = {}
    for site, rsid in rsid_by_site.items():
        alid = routing.get(site)
        if alid and rsid and alid not in expected:
            expected[alid] = rsid
    return expected


def _first_names_and_disputed_keys(
    rsid_by_site: Mapping[_SiteKeyT, str], key: Callable[[_SiteKeyT], str]
) -> tuple[dict[str, str], set[str]]:
    """Each key's first name in raw order, and the keys named more than one way."""
    first_name: dict[str, str] = {}
    disputed: set[str] = set()
    for site, rsid in rsid_by_site.items():
        if not rsid:
            continue
        routed = key(site)
        if first_name.setdefault(routed, rsid) != rsid:
            disputed.add(routed)
    return first_name, disputed


def require_rsids_match_expected(
    resolved_by_alid: Mapping[str, str], expected_by_alid: Mapping[str, str]
) -> None:
    """Refuse a resolved rsid map that differs from the routed expectation.

    Value-sensitive, unlike a set comparison: an ALID carrying the wrong name
    fails, as does a missing or an extra one. The caller builds
    ``expected_by_alid`` with `expected_rsids_by_routing` from the harvest's
    candidates and the routing the build actually uses, so a rekey or merge that
    misplaces a name fails before publication.

    It cannot catch a *source read* that omitted a variant: a table written from
    the same omitted candidates agrees with this expectation, and so does
    `require_written_rsids_match`. That omission is a reader-level failure and
    only an independent second read could see it.

    A source that names nothing builds an empty expectation and passes: "the
    sources name none" and "every named variant is present" stay different
    answers, but only the second is required.

    Equal maps return at once: only a disagreement sorts every ALID to name
    the first that differs, which over a Store's 12M names took 20 s (#379).
    """
    if resolved_by_alid == expected_by_alid:
        return
    wrong = sorted(
        alid
        for alid in set(resolved_by_alid) | set(expected_by_alid)
        if resolved_by_alid.get(alid) != expected_by_alid.get(alid)
    )
    if not wrong:
        return
    alid = wrong[0]
    raise ValueError(
        f"the resolved rsid map disagrees with the routed harvest for {len(wrong)} "
        f"variant(s) (e.g. {alid!r}: resolved {resolved_by_alid.get(alid)!r}, expected "
        f"{expected_by_alid.get(alid)!r}); refusing to publish identifiers that are not "
        "the ones the sources named for the variants they route to"
    )


def require_written_rsids_match(
    store_path: str | Path,
    alids: Sequence[str],
    rsid_by_alid: Mapping[str, str],
) -> None:
    """Refuse to publish a Store Variant Table that disagrees with its rsid map.

    The second half of the issue #255 rule: after the axis is resolved and the
    table written, the table is read back and compared row for row against the
    resolved map, so a partial loss, an off-reference row dropped from the
    write, or a table written from a stale map fails on the bytes a query will
    read rather than being trusted from the map that produced them.

    It complements, and does not replace, `require_rsids_match_expected`: this
    compares the bytes with the map, that compares the map with the routed
    candidates. A source read that omitted a variant is invisible to both, since
    the table is written from the same omitted map.

    A source that names nothing writes `.` (read back as ``""``) and passes: the
    expected map is built with ``""`` for an absent name, so "the sources name
    none" and "this row has no name" stay the same answer.
    """
    expected = {alid: rsid_by_alid.get(alid, "") for alid in alids}
    seen = 0
    for record in iter_variant_records(variant_table_path(store_path)):
        seen += 1
        wanted = expected.get(record.alid)
        written = record.rsid or ""
        if wanted is None:
            raise ValueError(
                f"{store_path} variant table holds {record.alid!r}, which the resolved "
                "axis does not -- the written table and the rsid map disagree"
            )
        if written != wanted:
            raise ValueError(
                f"{store_path} variant table row {record.alid!r} carries rsid {written!r} "
                f"but the resolved map says {wanted!r}; refusing to publish a variant "
                "table that disagrees with the identifiers the build resolved"
            )
    if seen != len(alids):
        raise ValueError(
            f"{store_path} variant table has {seen} row(s) but the resolved axis has "
            f"{len(alids)}; refusing to publish a variant table that lost rows"
        )


def write_variant_reference(
    path: str | Path,
    alids: Sequence[str],
    source_lookup: Mapping[SourceKey, str],
    rsid_by_alid: Mapping[str, str] | None = None,
    *,
    reoriented: Collection[SourceKey],
    window_size_mb: float = DEFAULT_WINDOW_SIZE_MB,
    cpras: bool = False,
    plain_list: bool = False,
) -> None:
    """Write the artifact the inline two-pass Pass 1 would otherwise recompute.

    With ``cpras`` and ``plain_list`` it writes version 2's plain list instead: `CPRA_MARKER`
    and one CPRA a line (``source_lookup`` and ``reoriented`` empty; the converter's form).

    ``source_lookup`` is exactly the ``(source coord) -> hg38 ALID`` map Pass
    1's lifted union routes by, and ``reoriented`` the source keys its lift
    re-oriented, so a store built through a written artifact is identical to
    one built from the same manifest in two passes. ``reoriented`` has no
    default: an artifact says which keys the lift re-oriented, and a caller
    that lifted nothing says so with an empty one (issue #354).

    Rows are assembled window by window (issue #188): each genomic window's
    ALIDs are sorted and the windows concatenate in genomic order, so the axis
    is never re-sorted as a whole -- only one window at a time.

    The preamble declares reference-first indels (issue #381). Callers supply
    identities already formed from a declared reference; this is not a way to
    upgrade a legacy sorted list whose orientation has been lost.
    """
    out = Path(path)
    _require_writable(source_lookup, reoriented, cpras, plain_list)
    rsids = rsid_by_alid or {}
    # Ordered before the file is opened, so an ALID that cannot be placed in a
    # window leaves no partial artifact behind.
    if cpras:
        _require_cpra_artifact(out, alids, rsids)
    ordered = list(_in_windowed_order(alids, window_size_bp(window_size_mb)))
    header, encode = _row_encoding(source_lookup, reoriented, rsids, cpras, plain_list)
    out.parent.mkdir(parents=True, exist_ok=True)
    # No filename and mtime 0 in the gzip header: the same rows give the same bytes, whatever
    # the file is called, so its digest identifies it.
    with out.open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz:
        gz.write(header.encode("utf-8"))
        for batch in itertools.batched(ordered, _ROW_BATCH):
            gz.write("".join(map(encode, batch)).encode("utf-8"))


#: Rows encoded and compressed at a time: a whole-genome axis is never one string.
_ROW_BATCH = 100_000


def _require_writable(
    source_lookup: Mapping[SourceKey, str], reoriented: Collection[SourceKey],
    cpras: bool, plain_list: bool,
) -> None:
    if not plain_list:
        _require_routed(reoriented, source_lookup)
    elif not cpras:
        raise ValueError("a plain list is version 2's form: pass cpras=True")
    elif source_lookup or reoriented:
        raise ValueError("a plain list carries no routing: source_lookup and reoriented are empty")


def _row_encoding(
    source_lookup: Mapping[SourceKey, str], reoriented: Collection[SourceKey],
    rsids: Mapping[str, str], cpras: bool, plain_list: bool,
) -> tuple[str, Callable[[str], str]]:
    """The preamble and the row of each ALID for a format: version 2's plain list (the key
    alone), or the artifact of version 1 or 2."""
    if plain_list:
        return CPRA_MARKER, lambda alid: alid + "\n"
    keys_by_alid = _source_keys_by_alid(source_lookup)
    reoriented_by_alid = _source_keys_by_alid({key: source_lookup[key] for key in reoriented})
    return (CPRA_ARTIFACT_HEADER if cpras else ARTIFACT_HEADER), lambda alid: artifact_line(
        alid, keys_by_alid.get(alid, ()), rsids.get(alid, ""), reoriented_by_alid.get(alid, ()),
        cpras=cpras,
    )


@dataclass(frozen=True, slots=True)
class ConversionReport:
    """What `convert_variant_reference` did: every input key is kept, merged or refused.

    ``kept`` counts the distinct CPRAs written; ``respelt`` the keys whose CPRA is spelt
    otherwise than their version-1 key (REF second, or an indel moved), kept or merged;
    ``merged`` the keys whose CPRA an earlier key already gave; ``refused`` the keys the
    normaliser refused, by its status. ``read == kept + merged + sum(refused.values())``.
    """

    read: int
    kept: int
    respelt: int
    merged: int
    refused: dict[str, int]
    per_chromosome: dict[str, int]
    output: Path
    dispositions: Path
    provenance: Path


def convert_variant_reference(
    source: str | Path, output: str | Path, *, byte_genome: str | Path, engine_commit: str
) -> ConversionReport:
    """Convert the version-1 Variant Reference ``source`` to a version-2 plain list (#577).

    Each key is spelt as a CPRA on ``byte_genome`` by ogquery's normaliser (`to_cpra`):
    an indel declares its first allele REF, as version 1 does (`REFERENCE_FIRST_MARKER`),
    an equal-length key's REF is the genome's base, so a sorted SNV is respelt REF
    first. A key whose CPRA an earlier key gave is merged, and one the genome refuses is
    refused; each is written to ``<output>.dispositions.tsv`` with its reason, and none
    is dropped silently. ``<output>.json`` records the input's and the genome's identity,
    the counts, the versions, the cost and ``engine_commit``, which the caller supplies (the
    CLI reads it from `opengwasdb.build.resolve_manifest`, ADR 0045; this layer cannot import
    the build).

    The list holds `CPRA_MARKER`, then each CPRA in genomic order, and is checked before
    it is published: it reads back through `read_variant_reference` (``cpras=True``) with
    the kept count, and passes the build's own axis check (`require_axis_cpras`) against
    the genome. An existing ``output`` is never overwritten, and a failure leaves none.
    """
    started = time.monotonic()
    src, out, genome_path = Path(source), Path(output), Path(byte_genome)
    if require_reference_version(src, cpras=False) != 1:
        raise UnsupportedReferenceVersion(
            f"variant reference {src} is not version 1: only a reference-first version-1 "
            f"list ({REFERENCE_FIRST_MARKER.strip()!r} first) converts (#577)"
        )
    if not out.name.lower().endswith(".gz"):
        raise ValueError(f"{out}: the list is gzip, so its name ends in .gz")
    finals = (out, out.with_name(out.name + ".json"), out.with_name(out.name + ".dispositions.tsv"))
    for target in finals:
        if target.exists():
            raise FileExistsError(f"{target} exists; a conversion never overwrites one")
    out.parent.mkdir(parents=True, exist_ok=True)
    with ByteGenome.open(genome_path) as genome:
        spelt = _spell_version_1_keys(src, genome)
        counts = spelt.counts()
        staged = _Staged(out.parent)
        try:
            _stage_and_publish(src, finals, spelt, counts, genome, genome_path, started, staged,
                               engine_commit)
        finally:
            staged.discard()
    return ConversionReport(
        spelt.read, counts["kept"], spelt.respelt, spelt.merged, counts["refused_by_reason"],
        counts["per_chromosome"], output=finals[0], dispositions=finals[2], provenance=finals[1],
    )


def _stage_and_publish(
    src: Path, finals: tuple[Path, Path, Path], spelt: _Spelt, counts: dict[str, Any],
    genome: ByteGenome, genome_path: Path, started: float, staged: _Staged, engine_commit: str,
) -> None:
    """Stage the three files, check the list, and publish them together (or none)."""
    from ogquery.genome import sidecar_path

    out, record_path, ledger = finals
    staged.listing = staged.stage(".gz")
    staged.provenance = staged.stage(".json")
    staged.dispositions = staged.stage(".tsv")
    staged.dispositions.write_text(
        "disposition\tkey\tcpra\treason\tother_key\n" + "".join(sorted(spelt.rows)),
        encoding="utf-8",
    )
    if not spelt.first_key:
        # The ledger is what survives: it says why every row was refused.
        _publish_staged([(staged.dispositions, ledger)])
        raise ValueError(
            f"{src}: every row was refused (or repeated); nothing converts. The reasons are in "
            f"{ledger}"
        )
    write_variant_reference(
        staged.listing, list(spelt.first_key), {}, reoriented=(), cpras=True, plain_list=True
    )
    _check_staged_list(staged.listing, len(spelt.first_key), genome, out)
    digest = json.loads(sidecar_path(genome_path).read_text())["sequence_digest"]
    record = _conversion_record(
        src, out, staged.listing, genome_path, digest, counts, started, engine_commit
    )
    staged.provenance.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    # The list last: its presence means the set is complete.
    _publish_staged(
        [(staged.provenance, record_path), (staged.dispositions, ledger), (staged.listing, out)]
    )


@dataclass(slots=True)
class _Spelt:
    """The keys of a version-1 list as the normaliser spelt them."""

    first_key: dict[str, str]
    refused: Counter[str]
    rows: list[str]
    read: int = 0
    respelt: int = 0
    merged: int = 0

    def counts(self) -> dict[str, Any]:
        """The counts, once, with the invariant that every row read is accounted for."""
        refused = sum(self.refused.values())
        if self.read != len(self.first_key) + self.merged + refused:
            raise RuntimeError(
                f"{self.read} rows read but {len(self.first_key)} kept + {self.merged} merged "
                f"+ {refused} refused: a row is unaccounted for"
            )
        return {
            "read": self.read, "kept": len(self.first_key), "respelt": self.respelt,
            "merged": self.merged, "refused": refused,
            "refused_by_reason": dict(sorted(self.refused.items())),
            "per_chromosome": dict(Counter(c.split(":", 1)[0] for c in self.first_key)),
        }


class _Staged:
    """The conversion's files under unique temporary names beside the output, each made
    inside the caller's try so `discard` removes every one a later failure leaves."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.paths: list[Path] = []
        self.listing = self.provenance = self.dispositions = directory

    def stage(self, suffix: str) -> Path:
        handle, name = tempfile.mkstemp(dir=self.directory, prefix=".convert-", suffix=suffix)
        os.close(handle)
        self.paths.append(Path(name))
        return self.paths[-1]

    def discard(self) -> None:
        for path in self.paths:
            path.unlink(missing_ok=True)


def _publish_staged(pairs: list[tuple[Path, Path]]) -> None:
    """Link each staged file to its final name, which must not exist (`os.link` refuses a
    target that appeared meanwhile); if any fails, the names already linked are removed."""
    linked: list[Path] = []
    try:
        for staged, final in pairs:
            os.link(staged, final)
            linked.append(final)
    except BaseException:
        for final in linked:
            final.unlink(missing_ok=True)
        raise


def _spell(key: str, genome: ByteGenome) -> tuple[str | None, str]:
    """``key``'s CPRA on ``genome``, or None and the reason it has none."""
    from ogquery.cpra import ContigNotHeld, CpraStatus, to_cpra

    chrom, raw_position, first, second = key.split(":")
    declared: Literal["a1"] | None = "a1" if len(first) != len(second) else None
    try:
        result = to_cpra(chrom, int(raw_position), first, second, sequence=genome,
                         declared_ref=declared)
    except ContigNotHeld:
        return None, "contig_not_held"
    if result.status is not CpraStatus.OK:
        return None, result.status.value
    return result.cpra, ""


def _spell_version_1_keys(source: Path, genome: ByteGenome) -> _Spelt:
    """Spell each key of ``source`` as a CPRA: the first key to give a CPRA keeps it, and a
    repeated key, or one that gives an earlier key's CPRA, is merged and listed."""
    spelt = _Spelt({}, Counter(), [])
    merged_keys: set[str] = set()
    for key in iter_reference_alids(source):
        spelt.read += 1
        cpra, reason = _spell(key, genome)
        if cpra is None:
            spelt.refused[reason] += 1
            spelt.rows.append(f"refused\t{key}\t\t{reason}\t\n")
            continue
        spelt.respelt += cpra != key
        earlier = spelt.first_key.get(cpra)
        if earlier is None:
            spelt.first_key[cpra] = key
            continue
        spelt.merged += 1
        repeated = earlier == key or key in merged_keys
        merged_keys.add(key)
        reason = "duplicate_key" if repeated else "multiple_keys_one_cpra"
        spelt.rows.append(f"merged\t{key}\t{cpra}\t{reason}\t{earlier}\n")
    return spelt


def _content_sha256(path: Path) -> str:
    """The SHA-256 of a gzip file's decompressed text, which its header does not touch."""
    digest = hashlib.sha256()
    with gzip.open(path, "rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _check_staged_list(staged: Path, kept: int, genome: ByteGenome, out: Path) -> None:
    """The staged list reads back with every CPRA and passes the build's axis check."""
    from opengwasdb.variants.cpra import require_axis_cpras

    if sum(1 for _ in iter_reference_alids(staged, cpras=True)) != kept:
        raise ValueError(f"{out}: the list read back holds a different number of CPRAs")
    require_axis_cpras(iter_reference_alids(staged, cpras=True), genome=genome, path=out)


def _conversion_record(
    src: Path, out: Path, staged: Path, genome_path: Path, sequence_digest: str,
    counts: dict[str, Any], started: float, engine_commit: str,
) -> dict[str, object]:
    from importlib.metadata import version as package_version

    return {
        "command": "convert-variant-reference",
        "input": {"path": str(src), "bytes": src.stat().st_size,
                  "sha256": compute_file_sha256(src)},
        "output": {"path": str(out), "bytes": staged.stat().st_size,
                   "sha256": compute_file_sha256(staged),
                   "content_sha256": _content_sha256(staged)},
        "engine_commit": engine_commit,
        "byte_genome": {"path": str(genome_path), "sequence_digest": sequence_digest},
        "counts": counts,
        "versions": {"opengwasdb": package_version("opengwasdb"),
                     "ogquery": package_version("ogquery")},
        "converted_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "wall_seconds": round(time.monotonic() - started, 1),
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "pid": os.getpid(),
    }


def _require_cpra_artifact(path: Path, cpras: Sequence[str], rsids: Mapping[str, str]) -> None:
    if any(rsids.values()):
        raise ValueError("a version-2 Variant Reference carries no rsid column")
    for cpra in cpras:
        _normal_cpra(cpra, path)


def _require_routed(
    reoriented: Collection[SourceKey], source_lookup: Mapping[SourceKey, str]
) -> None:
    """Refuse a re-oriented key the lookup does not route: a key the lift
    re-oriented is one it placed."""
    unrouted = [key for key in reoriented if key not in source_lookup]
    if unrouted:
        raise ValueError(
            f"{len(unrouted)} re-oriented source key(s) route nowhere (first: "
            f"{min(unrouted)!r}); a key the lift re-oriented is one it placed"
        )


def _in_windowed_order(alids: Sequence[str], size_bp: int) -> Iterator[str]:
    """The unique ALIDs, each genomic window's sorted by ``alid_sort_key`` and
    the windows in genomic order (issue #188)."""
    windows: dict[tuple[tuple[int, str], int], list[str]] = {}
    for alid in set(alids):
        chrom, position, _a1, _a2 = alid.split(":")
        windows.setdefault(window_key(chrom, int(position), size_bp), []).append(alid)
    for window in sorted(windows):
        yield from sorted(windows[window], key=alid_sort_key)


def artifact_line(
    alid: str, source_keys: Sequence[str], rsid: str, reoriented_keys: Sequence[str],
    *, cpras: bool = False,
) -> str:
    """One artifact row: the ALID, its coordinate, its rsid, its source keys,
    and those of them the lift re-oriented."""
    chrom, position, a1, a2 = alid.split(":")
    name = "" if cpras else f"{rsid}\t"
    return (f"{alid}\t{chrom}\t{position}\t{a1}\t{a2}\t{name}{';'.join(source_keys)}"
            f"\t{';'.join(reoriented_keys)}\n")


# ── reading ──────────────────────────────────────────────────────────────────


def _open_text(path: Path) -> IO[str]:
    if str(path).lower().endswith((".gz", ".bgz", ".bgzf")):
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, encoding="utf-8")


def _read_header_and_lines(
    path: Path, *, cpras: bool = False
) -> tuple[int, list[str] | None, list[str]]:
    """The input's version, its normalized table header, when present, and every data
    line."""
    with _reference_input(path, cpras=cpras) as (version, header, lines):
        return version, header, list(lines)


@contextmanager
def _reference_input(
    path: Path, *, cpras: bool = False
) -> Iterator[tuple[int, list[str] | None, Iterator[str]]]:
    """One streaming interpretation of the declaration, header and every key.

    No consumer may skip unrequested rows: an indel anywhere makes an unmarked
    reference unsafe, even when a lift asks about no positions (issue #381).
    """
    with _open_text(path) as handle:
        first = handle.readline()
        version = _version(first, path, cpras=cpras)
        if version:
            first = handle.readline()
        named = version == 2 and _dbsnp_line(first, path) is not None
        first = handle.readline() if named else first
        if not first.strip():
            raise ValueError(f"variant reference {path} is empty")
        header = _cpra_header(first, path) if version == 2 else _reference_header(first, path)
        _refuse_named_list(path, named, header)
        lines = (
            _tabular_reference_lines(handle, _artifact_header(header))
            if header is not None else itertools.chain([first], handle)
        )
        start = 1 + int(version > 0) + int(named) + int(header is not None)
        yield version, header, _validated_reference_lines(path, header, lines, version, start)


def require_reference_version(path: str | Path, *, cpras: bool) -> int:
    """The version ``path`` declares, from its first line alone, refused where the build
    does not read it (`UnsupportedReferenceVersion`): what a build checks before it reads
    a source, without reading the whole reference."""
    reference_path = Path(path)
    if not reference_path.is_file():
        raise ValueError(f"variant reference {reference_path} does not exist")
    with _open_text(reference_path) as handle:
        return _version(handle.readline(), reference_path, cpras=cpras)


def reference_dbsnp(path: str | Path) -> dict[str, Any] | None:
    """The dbSNP table a version-2 artifact at ``path`` names (`DBSNP_LINE`), from its
    first lines alone, or None where it names none."""
    with _open_text(Path(path)) as handle:
        if _VERSIONS.get(handle.readline().rstrip("\r\n")) != 2:
            return None
        return _dbsnp_line(handle.readline(), Path(path))


def require_extracted_with(path: str | Path, dbsnp: Mapping[str, Any] | None) -> None:
    """Refuse a version-2 artifact at ``path`` a build cannot use with its dbSNP table
    ``dbsnp`` (its naming identity, `dbsnp_build.cpra_dbsnp_identity`): one extracted
    against another table, or against none. An artifact's routes already keep and drop what
    its table decides, and its CPRAs are the axis: a lifted site the build's table would
    drop, or an unplaced row's CPRA it would keep, would leave a CPRA on the axis with no
    association, or lose a row (#542, #543). A plain list routes nothing, and is never
    refused here. Read from the first lines alone, so a builder checks it before any
    source, whatever it then reads the reference for."""
    reference_path = Path(path)
    with _reference_input(reference_path, cpras=True) as (_version, header, _lines):
        if header is None or not _artifact_header(header):
            return
    recorded = reference_dbsnp(reference_path)
    if recorded == (None if dbsnp is None else dict(dbsnp)):
        return
    said = "no dbSNP table" if recorded is None else f"dbSNP table {recorded}"
    raise ValueError(
        f"variant reference {path} was extracted against {said}, but this build names "
        f"{'none' if dbsnp is None else dict(dbsnp)}: an artifact's routes keep and drop what "
        "its table decides (#542, #543). Extract it again with this build's --dbsnp"
    )


def _refuse_named_list(path: Path, named: bool, header: Sequence[str] | None) -> None:
    """Refuse a `DBSNP_LINE` above anything but an artifact's header."""
    if named and (header is None or not _artifact_header(header)):
        raise ValueError(
            f"variant reference {path} names a dbSNP table ({DBSNP_LINE}) but is no "
            "artifact: only an extraction's routes depend on one"
        )


def _dbsnp_line(line: str, path: Path) -> dict[str, Any] | None:
    """The table a `DBSNP_LINE` names, or None where ``line`` is none."""
    if not line.startswith(f"{DBSNP_LINE}\t"):
        return None
    try:
        named = json.loads(line[len(DBSNP_LINE) + 1:])
    except ValueError as exc:
        raise ValueError(f"variant reference {path}: unreadable {DBSNP_LINE} line: {exc}") from exc
    if not isinstance(named, dict) or not named:
        raise ValueError(f"variant reference {path}: its {DBSNP_LINE} line names no table")
    return named


def _version(first: str, path: Path, *, cpras: bool) -> int:
    """The version ``first``, an input's first line, declares (0 where it declares none),
    refused where the build does not read it (spec §4.0)."""
    version = 0
    if first.startswith(_MARKER_NAME):
        version = _VERSIONS.get(first.rstrip("\r\n"), -1)
        if version < 0:
            raise ValueError(f"variant reference {path} has an unsupported semantics marker")
    if cpras and version != 2:
        said = f"is version {version}" if version else "declares no version"
        raise UnsupportedReferenceVersion(
            f"variant reference {path} {said}: a 0.4.0 build reads a version-2 Variant "
            f"Reference alone ({CPRA_MARKER.strip()!r} first), whose keys are CPRAs; an "
            "earlier one's SNV keys are sorted, not REF:ALT, Store Variant Tables and "
            "SNV-only lists of earlier releases included (spec §4.0)"
        )
    if not cpras and version == 2:
        raise UnsupportedReferenceVersion(
            f"variant reference {path} has an unsupported semantics marker for a 0.3 build: "
            "it is version 2, whose keys are CPRAs, and a 0.3 build reads version 1 (spec "
            "§4.0); build with --byte-genome to read it"
        )
    return version


def _reference_header(first: str, path: Path) -> list[str] | None:
    """Keep the resolver's legacy identity columns inside the shared parser."""
    columns = [field.lstrip("#").strip().lower() for field in first.split()]
    refuse_unmarked_artifact(columns, path)
    if _artifact_header(columns):
        return [field.lstrip("#").strip().lower() for field in first.rstrip("\r\n").split("\t")]
    for name in ("alid", "variant_id", "id"):
        if name in columns:
            columns[columns.index(name)] = "alid"
            return columns
    if "\t" in first and parse_canonical_alid(first.split()[0]) is None:
        return columns
    return None


def _cpra_header(first: str, path: Path) -> list[str] | None:
    """A version-2 input's header, its names read as version 1's (`_CPRA_COLUMNS`; its keys
    stay CPRAs), or None for a plain list.
    Its keys are under ``cpra``, and it has no ``rsid`` column: a 0.4.0 build names its
    variants from dbSNP (spec §4.0)."""
    if parse_canonical_alid(first.split()[0]) is not None and "\t" not in first.strip():
        return None
    columns = [field.lstrip("#").strip().lower() for field in first.rstrip("\r\n").split("\t")]
    if "cpra" not in columns or {"alid", "a1", "a2", "rsid"} & set(columns):
        raise ValueError(
            f"variant reference {path}: a version-2 header names its keys 'cpra' and its "
            "alleles 'ref' and 'alt', with no 'alid', 'a1', 'a2' or 'rsid' column (spec "
            f"§4.0); it names {columns}"
        )
    return [_CPRA_COLUMNS.get(name, name) for name in columns]


def _artifact_header(columns: Sequence[str]) -> bool:
    return "routed_source_keys" in columns or ("a1" in columns and "a2" in columns)


def _tabular_reference_lines(lines: Iterator[str], artifact: bool) -> Iterator[str]:
    """Identity tables use split(); artifacts preserve tab-delimited empty cells."""
    for line in lines:
        yield line if artifact else "\t".join(line.split()) + "\n"


def _validated_reference_lines(
    path: Path, header: list[str] | None, lines: Iterator[str], version: int, start: int,
) -> Iterator[str]:
    alid_column = None
    if header is not None:
        if "alid" not in header:
            yield from lines
            return
        alid_column = header.index("alid")
    for number, line in enumerate(lines, start=start):
        if line.startswith(_MARKER_NAME):
            raise ValueError(f"variant reference {path}:{number}: misplaced semantics marker")
        token = _reference_token(line, alid_column, path)
        if token is not None:
            alid = _key(token, path, version, number)
            _chrom, _pos, a1, a2 = alid.split(":")
            if not version and len(a1) != len(a2):
                raise ValueError(
                    f"variant reference {path}:{number}: indel {token!r} has no declared "
                    "orientation; the reference must be regenerated with reference-first "
                    "indels (issue #381)"
                )
        yield line


def _reference_token(line: str, column: int | None, path: Path) -> str | None:
    if not line.strip() or line.lstrip().startswith("#"):
        return None
    if column is None:
        return line.split()[0]
    return _field(line.rstrip("\n").split("\t"), column, path).strip()


def _key(token: str, path: Path, version: int, number: int | None = None) -> str:
    """A row's key: on version 2 a CPRA, normal by shape (`_normal_cpra`); else a canonical
    ALID (`_canonical_alid`)."""
    return _normal_cpra(token, path, number) if version == 2 else _canonical_alid(token, path)


def _normal_cpra(token: str, path: Path, number: int | None = None) -> str:
    """``token``, a version-2 key, as the CPRA it is: well-formed and normal by shape
    (`ogquery.cpra_query.parse_cpra`), else refused, naming its row (spec §4.0)."""
    where = path if number is None else f"{path}:{number}"
    try:
        return parse_cpra(token).cpra
    except VariantNormalisationError as refused:
        raise ValueError(
            f"variant reference {where}: {token!r} is not a CPRA normal by shape, which every "
            f"key of a version-2 reference is (spec §4.0): {refused}"
        ) from refused


def _canonical_alid(token: str, path: Path) -> str:
    """Normalise an ALID to ``chrom:pos:a1:a2`` (`canonical_alid`) or fail loudly.

    Alleles of one length are sorted. An indel's order is its meaning -- its
    reference first (ADR 0079) -- so it is kept as written.
    """
    parsed = parse_canonical_alid(token)
    if parsed is None:
        raise ValueError(f"variant reference {path} contains invalid ALID {token!r}")
    return canonical_alid(
        parsed.chromosome, parsed.position, parsed.effect_allele, parsed.other_allele
    )


def _identity_keys(alid: str) -> Iterator[SourceKey]:
    """The raw source tuples a canonical ALID can be reported as.

    An SNV or a substitution either way round; an indel only as its reference
    then its alternate, since the other order is the other variant.
    """
    chrom, position, a1, a2 = alid.split(":")
    pos = int(position)
    yield (chrom, pos, a1, a2)
    if len(a1) == len(a2):
        yield (chrom, pos, a2, a1)


def _identity_lookup(alids: Sequence[str]) -> dict[SourceKey, str]:
    """Identity source keys -- for panels whose sources are already hg38."""
    lookup: dict[SourceKey, str] = {}
    for alid in alids:
        for key in _identity_keys(alid):
            lookup[key] = alid
    return lookup


def _require_alids(alids: Sequence[str], path: Path) -> None:
    if not alids:
        raise ValueError(f"variant reference {path} contained no ALIDs")


def _reference_from_alid_lines(
    path: Path, lines: Sequence[str], version: int = 1
) -> VariantReference:
    alids: list[str] = []
    seen: set[str] = set()
    for token in _alid_tokens(lines):
        _append_alid(path, _key(token, path, version), seen, alids)
    _require_alids(alids, path)
    return VariantReference(
        alids=alids,
        source_lookup=_identity_lookup(alids),
        rsid_by_alid={},
        explicit_source_keys=False,
        reoriented=frozenset(),
        version=version,
    )


def _alid_tokens(lines: Sequence[str]) -> Iterator[str]:
    for line in lines:
        token = line.strip().split()[0] if line.strip() else ""
        if token and not token.startswith("#"):
            yield token


def _data_rows(lines: Sequence[str]) -> list[list[str]]:
    return [
        line.rstrip("\n").split("\t")
        for line in lines
        if line.strip() and not line.lstrip().startswith("#")
    ]


def _append_alid(path: Path, alid: str, seen: set[str], alids: list[str]) -> None:
    if alid in seen:
        raise ValueError(f"variant reference {path} contains duplicate ALID {alid!r}")
    seen.add(alid)
    alids.append(alid)


def _field(fields: Sequence[str], index: int, path: Path) -> str:
    if index >= len(fields):
        raise ValueError(
            f"variant reference {path} row has {len(fields)} fields, expected at least {index + 1}"
        )
    return fields[index]


def _record_rsid(
    path: Path,
    fields: Sequence[str],
    rsid_col: int | None,
    alid: str,
    rsid_by_alid: dict[str, str],
) -> None:
    rsid = _field(fields, rsid_col, path).strip() if rsid_col is not None else ""
    if rsid and rsid != ".":
        rsid_by_alid[alid] = rsid


def _reference_from_store_table(
    path: Path, header: Sequence[str], lines: Sequence[str], version: int = 1
) -> VariantReference:
    alid_col = header.index("alid")
    rsid_col = header.index("rsid") if "rsid" in header else None
    alids: list[str] = []
    rsid_by_alid: dict[str, str] = {}
    seen: set[str] = set()
    for fields in _data_rows(lines):
        alid = _key(_field(fields, alid_col, path), path, version)
        _append_alid(path, alid, seen, alids)
        _record_rsid(path, fields, rsid_col, alid, rsid_by_alid)
    _require_alids(alids, path)
    return VariantReference(
        alids=alids,
        source_lookup=_identity_lookup(alids),
        rsid_by_alid=rsid_by_alid,
        explicit_source_keys=False,
        reoriented=frozenset(),
        version=version,
    )


def _reference_from_artifact(
    path: Path, header: Sequence[str], lines: Sequence[str], version: int = 1
) -> VariantReference:
    missing = [name for name in _ARTIFACT_COLUMNS if name not in header]
    if missing:
        raise ValueError(
            f"variant reference {path} is missing the column(s) {', '.join(missing)}"
        )
    alids: list[str] = []
    rsid_by_alid: dict[str, str] = {}
    source_lookup: dict[SourceKey, str] = {}
    reoriented: set[SourceKey] = set()
    seen: set[str] = set()
    rsid_col = header.index("rsid") if "rsid" in header else None
    for fields in _data_rows(lines):
        alid = _artifact_alid(path, header, fields, version)
        _append_alid(path, alid, seen, alids)
        source_keys = _field(fields, header.index("routed_source_keys"), path)
        reoriented_keys = _field(fields, header.index("reoriented_keys"), path)
        if version == 2:
            _bind_cpra_routes(path, alid, source_keys, reoriented_keys, source_lookup, reoriented)
        else:
            keys = _add_source_keys(path, source_keys, alid, source_lookup)
            reoriented.update(_reoriented_keys(path, reoriented_keys, alid, keys))
        _record_rsid(path, fields, rsid_col, alid, rsid_by_alid)
    _require_alids(alids, path)
    return VariantReference(
        alids=alids,
        source_lookup=source_lookup,
        rsid_by_alid=rsid_by_alid,
        explicit_source_keys=True,
        reoriented=frozenset(reoriented),
        version=version,
    )


def _bind_cpra_routes(
    path: Path, cpra: str, raw_keys: str, raw_flips: str,
    lookup: dict[SourceKey, str], reoriented: set[SourceKey],
) -> None:
    """Keep CPRA routes case-insensitive, checking both the key and its sign."""
    keys = [_parse_source_key(path, token)
            for token in _key_list(path, raw_keys, cpra, "routed_source_keys")]
    flips = set(_reoriented_keys(path, raw_flips, cpra, keys))
    for raw in keys:
        key, flip = folded_site(raw), raw in flips
        if key in lookup and (key in reoriented) != flip:
            raise ValueError(f"variant reference {path}: source key {key!r} has two orientations")
        _bind_source_key(path, key, cpra, lookup)
        if flip:
            reoriented.add(key)


def _artifact_alid(
    path: Path, header: Sequence[str], fields: Sequence[str], version: int = 1
) -> str:
    """The row's key, cross-checked against its own coordinate columns (on version 2 its
    CPRA, against ``chromosome``, ``position``, ``ref`` and ``alt``)."""
    alid = _key(_field(fields, header.index("alid"), path), path, version)
    described = ":".join(
        _field(fields, header.index(name), path)
        for name in ("chromosome", "position", "a1", "a2")
    )
    constructed = _key(described, path, version)
    if constructed != alid:
        raise ValueError(
            f"variant reference {path}: row columns describe {constructed!r} but "
            f"the alid column says {alid!r}"
        )
    return alid


def _add_source_keys(
    path: Path, raw_keys: str, alid: str, lookup: dict[SourceKey, str]
) -> list[SourceKey]:
    """Bind a row's source keys to its ALID, and return the keys it names."""
    tokens = _key_list(path, raw_keys, alid, "routed_source_keys")
    if not tokens:
        # An external panel row carries no source mapping; identity is the only
        # honest reading (its sources are already on the reference build).
        for key in _identity_keys(alid):
            _bind_source_key(path, key, alid, lookup)
        return []
    keys = [_parse_source_key(path, token) for token in tokens]
    for key in keys:
        _bind_source_key(path, key, alid, lookup)
    return keys


def _key_list(path: Path, raw_keys: str, alid: str, column: str) -> list[str]:
    """A cell's ``;``-separated keys, refused when the list is malformed.

    An empty cell lists no keys. A list with an empty element (``;``,
    ``key;;``) or a key named twice (``key;key``) is a corrupt artifact: read
    leniently, it would be fewer keys, or for ``routed_source_keys`` an
    identity routing, which is an answer the file never gave (issue #354).
    """
    if not raw_keys.strip():
        return []
    tokens = [token.strip() for token in raw_keys.split(";")]
    if "" in tokens:
        raise ValueError(
            f"variant reference {path}: row {alid!r} has an empty element in its {column} "
            f"list {raw_keys!r}"
        )
    if len(set(tokens)) != len(tokens):
        twice = next(token for token in tokens if tokens.count(token) > 1)
        raise ValueError(
            f"variant reference {path}: row {alid!r} names {twice!r} twice in its {column} "
            "list"
        )
    return tokens


def _reoriented_keys(
    path: Path, raw_keys: str, alid: str, source_keys: Sequence[SourceKey]
) -> list[SourceKey]:
    """A row's re-oriented keys, each one of the row's own source keys.

    A key the lift re-oriented is a key it placed on this row, so one the row
    does not route is a corrupt artifact, not a key to re-orient elsewhere.
    """
    tokens = _key_list(path, raw_keys, alid, "reoriented_keys")
    keys = [_parse_source_key(path, token) for token in tokens]
    stray = [key for key in keys if key not in source_keys]
    if stray:
        raise ValueError(
            f"variant reference {path}: row {alid!r} names re-oriented key "
            f"{':'.join(map(str, stray[0]))!r}, which is not one of its source keys"
        )
    return keys


def _bind_source_key(path: Path, key: SourceKey, alid: str, lookup: dict[SourceKey, str]) -> None:
    existing = lookup.get(key)
    if existing is not None and existing != alid:
        raise ValueError(
            f"variant reference {path}: source key {key!r} maps to both "
            f"{existing!r} and {alid!r}"
        )
    lookup[key] = alid


def _parse_source_key(path: Path, token: str) -> SourceKey:
    parts = token.split(":")
    if len(parts) != 4:
        raise ValueError(f"variant reference {path} contains invalid source key {token!r}")
    chrom, position, ref, alt = parts
    try:
        pos = int(position)
    except ValueError as exc:
        raise ValueError(
            f"variant reference {path} contains invalid source key {token!r}"
        ) from exc
    if pos <= 0 or not chrom or not ref or not alt:
        raise ValueError(f"variant reference {path} contains invalid source key {token!r}")
    return (chrom, pos, ref, alt)


def _source_keys_by_alid(
    source_lookup: Mapping[SourceKey, str],
) -> dict[str, list[str]]:
    by_alid: dict[str, list[str]] = {}
    for (chrom, pos, ref, alt), alid in source_lookup.items():
        by_alid.setdefault(alid, []).append(f"{chrom}:{pos}:{ref}:{alt}")
    for keys in by_alid.values():
        keys.sort()
    return by_alid
