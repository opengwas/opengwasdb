"""GWAS-VCF SourceReader (issue #19; updated for #17, #20, #21, #278, #56).

One GWAS-VCF holds one Analysis in its one sample column. Every projection but
the variant one reads the file through one streaming ``bcftools query`` --
header-probed for its FORMAT tags and sample count, and exit-checked -- whose
records become `SourceRow`s (`_record_rows`), presented by
`opengwasdb.readers.rows`: the associations, the resolver's metric blocks and
the sites ancestry assignment and phenotype-SD estimation read. ALT is the
effect allele; a record's z is its `EZ` where it reports one, else `ES/SE`. A
header declaring neither `EZ` nor both `ES` and `SE` gives no record a z, so the
file is refused before a record is read rather than stored as an Analysis with
0 associations (issue #363).

`stored_effect_scale` is supplied at construction rather than read from the
VCF: the source header is not authoritative for effect scale (issue #17, the
ieu-a-7 fix), and nothing here reads ``##SAMPLE``'s `StudyType`.
`stream_variants` keeps a faster query of the identity columns alone, the
superset the dense and hybrid builders' union-variant pass needs (issue #20).

`write_regions_file` and the liftover helpers live here, since
they are GWAS-VCF/bcftools-specific, not ancestry-specific.
"""

from __future__ import annotations

import contextlib
import math
import re
import shutil
import signal
import subprocess
import sys
import tempfile
from collections.abc import Generator, Iterable, Iterator, KeysView, Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import IO, Any, ClassVar, TextIO

from opengwasdb.model.enums import StoredEffectScale
from opengwasdb.readers import _gunzip, interface
from opengwasdb.readers.interface import (
    ReaderAssociation,
    SiteMetrics,
    SourceVariant,
    StreamTally,
)
from opengwasdb.readers.orientation import is_palindromic
from opengwasdb.readers.rows import (
    MetricsChunk,
    ReaderBatch,
    SourceRow,
    extract_at_sites,
    metrics_chunks_from_rows,
    stream_associations,
    stream_batches,
)
from opengwasdb.stats import FrequencyTally, parse_af
from opengwasdb.store_reader.identity import (
    MalformedIdentity,
    VariantNormalisationError,
    identity_allele,
    is_primary_contig,
    normalise_chromosome,
)
from opengwasdb.variants.normalise import (
    IdentityFaults,
    LiftedOffPrimary,
    Orientation,
    allele_fault,
    orient_to_canonical,
    oriented_alid,
)
from opengwasdb.variants.span_lift import reverse_complement

GWAS_VCF_CAPABILITY = "opengwasdb.gwas-vcf"


def write_regions_file(alids: Iterable[str], path: str | Path) -> Path:
    """Write a bcftools ``-R`` regions file (``CHROM\tPOS``) from canonical ALIDs.

    Positions are de-duplicated and sorted so ``bcftools query -R`` reads each
    site once in coordinate order.
    """
    seen: set[tuple[str, int]] = set()
    for alid in alids:
        chrom, pos_str, _a1, _a2 = alid.split(":", 3)
        seen.add((chrom, int(pos_str)))

    def _key(cp: tuple[str, int]) -> tuple[int, str, int]:
        chrom, pos = cp
        return (int(chrom) if chrom.isdigit() else 1000, chrom, pos)

    path = Path(path)
    with open(path, "w", encoding="utf-8") as fh:
        for chrom, pos in sorted(seen, key=_key):
            fh.write(f"{chrom}\t{pos}\n")
    return path


@cache
def load_liftover(
    from_build: str = "hg19", to_build: str = "hg38", chain_file: str | None = None
) -> object:
    """Load a pyliftover ``LiftOver`` for orienting study AF onto the reference build."""
    from pyliftover import LiftOver  # type: ignore[import-untyped]

    return LiftOver(chain_file) if chain_file else LiftOver(from_build, to_build)


class LiftoverProjectionError(ValueError):
    """A coordinate lift cannot identify one allele-aligned target variant."""


def _require_snp(effect: str, other: str) -> None:
    alleles = (effect, other)
    if any(len(allele) != 1 or allele.upper() not in "ACGT" for allele in alleles):
        raise LiftoverProjectionError(
            f"liftover supports one biallelic SNP at a time, got {effect!r}/{other!r}"
        )


def _unique_mapping(
    mapped: list[tuple[str, float, str, float]], identity: str
) -> tuple[str, float, str, float] | None:
    if not mapped:
        return None
    if len(mapped) != 1:
        raise LiftoverProjectionError(
            f"ambiguous liftover for {identity}: expected one mapping, found {len(mapped)}"
        )
    return mapped[0]


def project_lifted_alleles(
    strand: str, effect: str, other: str, identity: str = "the lifted variant"
) -> tuple[str, str]:
    """The `(effect, other)` alleles as they read on the target assembly.

    A chain block's orientation says which strand of the target a source region
    landed on, so a reverse-strand mapping's alleles are reverse-complemented
    (`span_lift.reverse_complement`: for one base, its complement; a multi-base
    allele is read the other way along too, #479) before any identity is formed
    from them. Every lift in the package projects through
    this one rule -- the resolver's `oriented_variant` (issue #282) and the
    builders' `opengwasdb.build.liftover` (issue #284) -- because two lifts that
    each complement on their own are two answers to the same question, and the
    builder's answer was missing the complement entirely.

    `identity` names the variant in the refusal of an unrecognised strand: the
    resolver passes its own `chrom:pos:effect:other` spelling, so a bad chain
    fails naming the row it was reading.
    """
    if strand == "+":
        return effect, other
    if strand == "-":
        return reverse_complement(effect), reverse_complement(other)
    raise LiftoverProjectionError(f"unsupported liftover strand {strand!r} for {identity}")


def _lift_variant(
    liftover: object, chrom: str, pos_str: str, effect: str, other: str
) -> tuple[str, str, str, str] | None:
    """Lift one SNP and project its alleles onto one unambiguous mapping strand."""
    _require_snp(effect, other)
    bare = chrom[3:] if chrom.lower().startswith("chr") else chrom
    identity = f"{chrom}:{pos_str}:{effect}:{other}"
    try:
        mapped = liftover.convert_coordinate(f"chr{bare}", int(pos_str) - 1)  # type: ignore[attr-defined]
    except (ValueError, KeyError):
        return None
    mapping = _unique_mapping(mapped, identity)
    if mapping is None:
        return None
    new_chrom, new_pos, strand, *_rest = mapping
    effect, other = project_lifted_alleles(strand, effect, other, identity)
    bare_target = new_chrom[3:] if new_chrom.lower().startswith("chr") else new_chrom
    return bare_target, str(int(new_pos) + 1), effect, other


def oriented_variant(
    liftover: object | None,
    chrom: str,
    pos: str,
    effect: str,
    other: str,
    *,
    other_is_reference: bool,
    off_primary: list[str] | None = None,
) -> Orientation | None:
    """One source row's canonical orientation, lifted first when `liftover` is set.

    `None` when the row names no usable variant: unnormalisable alleles, a lift
    that did not land, or one that landed on an alt, random or unplaced contig,
    which a Store does not hold (#376): ``off_primary``, given, then gets the row's
    own spelling, so a caller can tell the last from the others. An indel or an ambiguous mapping under a lift
    raises `LiftoverProjectionError` instead, because no single position lift
    can establish its target identity (ADR 0044). Shared with the BESD resolver
    (issue #282), which aligns `.esi` rows by the same rule.
    """
    if liftover is not None:
        lifted = _lift_variant(liftover, chrom, pos, effect, other)
        if lifted is None:
            return None
        if not is_primary_contig(lifted[0]):
            if off_primary is not None:
                off_primary.append(f"{chrom}:{pos}:{effect}:{other}")
            return None
        chrom, pos, effect, other = lifted
    try:
        return orient_to_canonical(
            chrom, pos, effect, other, other_is_reference=other_is_reference
        )
    except VariantNormalisationError:
        return None


def _parse_positive_float(value: str) -> float | None:
    if value in {".", ""}:
        return None
    try:
        parsed = float(value)
    except ValueError:
        return None
    return parsed if parsed > 0.0 and math.isfinite(parsed) else None




def _sample_size(cell: str, chromosome: str, position: int, ref: str, alt: str) -> float | None:
    """A record's `SS` as its source wrote it (`_query`'s ``as_text``), None where it is
    `.`, the one missing value. Anything else that is not a finite number -- two values on a
    biallelic record, text, an empty cell -- is no sample size, and the read stops naming
    the record rather than store it missing (ADR 0117). Never estimated."""
    if cell == ".":
        return None
    value = _parse_float(cell)
    if value is None or not math.isfinite(value):
        raise ValueError(
            f"GWAS-VCF record {chromosome}:{position}:{ref}:{alt}: FORMAT {SAMPLE_SIZE_TAG} "
            f"{cell!r} is not a sample size; only '.' is missing (ADR 0117). If the tag is "
            "not one, say so in the manifest's sample_size_column_exclusion_reason"
        )
    return value


def _require_bcftools() -> str:
    path = shutil.which("bcftools")
    if path is None:
        raise RuntimeError(
            "bcftools not found in PATH — install via conda: conda install -c bioconda bcftools"
        )
    return path


def _is_ordinary_gzip(path: str | Path) -> bool:
    """Whether the source is gzip but not BGZF, judged by its first bytes as htslib judges
    them (`hts_detect_format`): gzip's magic, and no ``BC`` extra field in the first
    member's header. Never by its name: either is spelt ``.vcf.gz``."""
    with open(path, "rb") as source:
        head = source.read(18)
    if head[:2] != b"\x1f\x8b":
        return False
    return not (len(head) == 18 and head[3] & 4 and head[12:16] == b"BC\x02\x00")


def _header_lines(path: str | Path) -> list[str]:
    """The source's header, as bcftools reads it."""
    bcftools = _require_bcftools()
    result = subprocess.run(
        [bcftools, "view", "-h", str(path)], capture_output=True, text=True, check=False
    )
    if result.returncode != 0:
        message = result.stderr.strip() or "no diagnostic"
        raise OSError(f"{path}: bcftools header query failed ({result.returncode}): {message}")
    return result.stdout.splitlines()


@contextlib.contextmanager
def _header_as_text(path: str | Path, tag: str) -> Iterator[str]:
    """A file holding the source's header with FORMAT ``tag`` declared a String, for
    `bcftools reheader`: htslib then keeps each value as the source wrote it, where a
    declared Float is held in 32 bits and printed to six digits (1000001 as 1e+06)."""
    prefix = f"##FORMAT=<ID={tag},"
    lines = [
        re.sub(r"Type=[A-Za-z]+", "Type=String", line, count=1) if line.startswith(prefix)
        else line
        for line in _header_lines(path)
    ]
    with tempfile.NamedTemporaryFile("w", suffix=".header.vcf", encoding="utf-8") as header:
        header.write("\n".join(lines) + "\n")
        header.flush()
        yield header.name


def _format_tags(path: str | Path) -> set[str]:
    """Read FORMAT capability once; this is not a source-record traversal.

    A GWAS-VCF holds one Analysis in one sample column, so a file with any
    other number of samples is refused before a record is read.
    """
    lines = _header_lines(path)
    columns = next((line.split("\t") for line in lines if line.startswith("#CHROM\t")), [])
    sample_count = max(0, len(columns) - 9)
    if sample_count != 1:
        raise ValueError(
            f"{path}: a GWAS-VCF source requires exactly one sample column, found {sample_count}"
        )
    prefix = "##FORMAT=<ID="
    return {
        line[len(prefix) :].split(",", 1)[0]
        for line in lines
        if line.startswith(prefix)
    }


def _require_effect_tags(path: str | Path, tags: set[str]) -> None:
    """Refuse a header that cannot give a record its z (issue #363).

    A GWAS-VCF reports an effect as ``EZ``, or as ``ES`` with ``SE``. A file
    declaring neither still reads: every record's z is ``None``, so the Analysis
    is stored with 0 associations and nothing says why. The refusal is on the
    declared tags alone -- a declared tag whose *records* hold ``.`` is a record
    with no association, not a broken file, and stays a missing association.
    """
    if "EZ" in tags or {"ES", "SE"} <= tags:
        return
    declared = ", ".join(sorted(tags)) or "no FORMAT tags"
    raise ValueError(
        f"{path}: a GWAS-VCF source requires FORMAT/EZ, or FORMAT/ES with FORMAT/SE; "
        f"the header declares {declared}"
    )


#: The FORMAT tags a record row reads, in query order. A tag the header does
#: not declare is queried as `.`, a missing value, because bcftools fails the
#: whole query when asked for an undeclared tag (ADR 0036: AF is optional; so
#: is LP, the -log10 p-value the effect-consistency check compares, #510; and SS, each
#: row's own sample size, ADR 0117).
_RECORD_TAGS = ("EZ", "ES", "SE", "AF", "LP", "SS")
_RECORD_FIELDS = 11
#: The FORMAT tag a GWAS-VCF reports its p-value in, as -log10 p.
P_VALUE_TAG = "LP"
#: The FORMAT tag a GWAS-VCF reports each row's sample size in (ADR 0117).
SAMPLE_SIZE_TAG = "SS"


def _record_query_format(
    tags: set[str], *, p_value: bool = False, sample_size: bool = False
) -> str:
    """The record query. `LP` is queried only when the read wants the p-value, and `SS`
    only when it wants each row's N: elsewhere each prints `.`, so the per-record path
    parses nothing it drops."""
    wanted = tags - ({P_VALUE_TAG} if not p_value else set()) - (
        {SAMPLE_SIZE_TAG} if not sample_size else set()
    )
    fields = ["%CHROM", "%POS", "%ID", "%REF", "%ALT"]
    fields.extend(f"[%{tag}]" if tag in wanted else "." for tag in _RECORD_TAGS)
    return "\t".join(fields) + "\n"


def _validated_cells(lines: Iterable[str], n_fields: int) -> Iterator[list[str]]:
    for row_number, line in enumerate(lines, start=1):
        cells = line.rstrip("\n").split("\t")
        if len(cells) != n_fields:
            raise ValueError(
                f"malformed bcftools output at record {row_number}: "
                f"expected {n_fields} fields, got {len(cells)}"
            )
        yield cells


_QUERY_STOP_TIMEOUT_SECONDS = 5.0


def _bounded_wait(proc: subprocess.Popen[Any]) -> tuple[int, bool]:
    try:
        return proc.wait(timeout=_QUERY_STOP_TIMEOUT_SECONDS), False
    except subprocess.TimeoutExpired:
        proc.kill()
    try:
        return proc.wait(timeout=_QUERY_STOP_TIMEOUT_SECONDS), True
    except subprocess.TimeoutExpired as exc:
        raise OSError("bcftools query could not be reaped after kill") from exc


def _raise_query_failure(
    path: str | Path, returncode: int, errors: TextIO, stage: str = "bcftools record query"
) -> None:
    errors.seek(0)
    message = errors.read().strip() or "no diagnostic"
    raise OSError(f"{path}: {stage} failed ({returncode}): {message}")


#: The record query's own name among the processes a read starts.
_QUERY = "bcftools record query"


def _stop(proc: subprocess.Popen[Any], *, cancel: bool) -> tuple[int, bool, bool]:
    """Stop ``proc`` if ``cancel`` and it still runs, close its output and reap it, each
    step attempted whatever the one before raised: ``(returncode, killed, cancelled)``."""
    cancelled = cancel and proc.poll() is None
    try:
        if cancelled:
            proc.terminate()
    finally:
        try:
            if proc.stdout is not None:
                proc.stdout.close()
        finally:
            returncode, killed = _bounded_wait(proc)
    return returncode, killed, cancelled


class _Stages:
    """The processes one read starts, upstream first, and their one lifecycle.

    Each is registered the moment it starts, before anything else that can fail (the
    parent closing its end of a pipe, the next start), so whatever stops the read stops
    and reaps it. `finish` judges every exit once the read is done; `abandon` stops a
    read that could not start, raising the start's own error.
    """

    def __init__(self, errors: TextIO) -> None:
        self.errors = errors
        self.started: list[tuple[str, subprocess.Popen[Any]]] = []

    def start(
        self, stage: str, argv: list[str], *, text: bool = False, source: IO[bytes] | None = None
    ) -> subprocess.Popen[Any]:
        """Start ``argv``, reading ``source``, else the last stage's output, else nothing:
        its own file. The parent's end of the pipe is closed once the stage holds it, so a
        stage that stops, stops the one feeding it."""
        upstream = self.started[-1][1] if self.started and source is None else None
        stdin = source if source is not None else (upstream.stdout if upstream else None)
        if stdin is None:
            proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=self.errors, text=text)
        else:
            proc = subprocess.Popen(
                argv, stdin=stdin, stdout=subprocess.PIPE, stderr=self.errors, text=text
            )
        self.started.append((stage, proc))
        if upstream is not None and upstream.stdout is not None:
            upstream.stdout.close()
        return proc

    def finish(self, completed: bool, path: str | Path) -> None:
        """Reap every stage, downstream first, and fail the read on any exit it did not
        cause: after a read that ``completed``, any but 0; after one stopped early, any but
        the SIGTERM it sent (SIGKILL, if that was ignored) or, upstream of the query, the
        SIGPIPE of a reader gone. Every stage is reaped; the first failure is raised."""
        failures: list[Exception] = []
        for stage, proc in reversed(self.started):
            try:
                returncode, killed, cancelled = _stop(proc, cancel=not completed)
                if not _expected_exit(returncode, killed, cancelled, completed, stage):
                    label = stage if stage == _QUERY else f"{stage} feeding the record query"
                    _raise_query_failure(path, returncode, self.errors, label)
            except Exception as failure:  # the next stage is still reaped
                failures.append(failure)
        if failures:
            first, *later = failures
            for other in later:
                first.add_note(f"also: {other}")
            raise first

    def abandon(self, cause: BaseException) -> None:
        """Stop and reap every stage of a read that could not start, downstream first.
        Their exits are not judged, and a stage that cannot be stopped is noted on
        ``cause``, the error the caller raises."""
        for stage, proc in reversed(self.started):
            try:
                _stop(proc, cancel=True)
            except Exception as failure:  # noted on the error being raised
                cause.add_note(f"stopping {stage} also failed: {failure!r}")


def _expected_exit(
    returncode: int, killed: bool, cancelled: bool, completed: bool, stage: str
) -> bool:
    if returncode == 0:
        return True
    if completed:
        return False
    stopped = {-signal.SIGTERM, -signal.SIGKILL} if cancelled and killed else (
        {-signal.SIGTERM} if cancelled else set()
    )
    if stage != _QUERY:
        stopped.add(-signal.SIGPIPE)
    return returncode in stopped


def _query(
    path: str | Path, query_format: str, n_fields: int, restriction: Sequence[str] = (),
    *, as_text: str | None = None,
) -> Generator[list[str], None, None]:
    """Every record's cells from one streaming ``bcftools query``, exit-checked.

    A query that fails, or prints a record with the wrong number of fields,
    raises rather than yield a short stream (issue #278). ``restriction`` is
    bcftools' ``-r`` or ``-R`` argument pair, for a site extraction. ``as_text`` names a
    FORMAT tag read as the source wrote it: the query then reads the source through
    ``bcftools reheader`` (`_header_as_text`, `_start_feeds`), in the same single pass,
    and every process is exit-checked (`_Stages`); no restriction applies to such a read.
    """
    if as_text is not None and restriction:
        raise ValueError("a restricted query reads an indexed file, not a reheadered stream")
    bcftools = _require_bcftools()
    completed = False
    with contextlib.ExitStack() as stack:
        errors = stack.enter_context(tempfile.TemporaryFile(mode="w+", encoding="utf-8"))
        stages = _Stages(errors)
        try:
            if as_text is not None:
                header = stack.enter_context(_header_as_text(path, as_text))
                _start_feeds(stages, bcftools, path, header)
            source = "-" if stages.started else str(path)
            proc = stages.start(
                _QUERY, [bcftools, "query", "-f", query_format, *restriction, source],
                text=True,
            )
        except BaseException as cause:
            stages.abandon(cause)
            raise
        try:
            assert proc.stdout is not None
            yield from _validated_cells(proc.stdout, n_fields)
            completed = True
        finally:
            stages.finish(completed, path)


def _gunzip_argv() -> list[str]:
    """`_gunzip` run as a script by this interpreter: ``-I`` keeps the working directory,
    ``PYTHONPATH`` and user site-packages off its module path and ``-S`` site-packages
    and their ``.pth`` paths (an editable install's checkout among them)."""
    if not sys.executable:
        raise RuntimeError("no Python interpreter path to decompress an ordinary gzip source")
    return [sys.executable, "-I", "-S", str(Path(_gunzip.__file__).resolve())]


def _start_feeds(stages: _Stages, bcftools: str, path: str | Path, header: str) -> None:
    """Start the processes the query reads through, upstream first: ``bcftools
    reheader``, which reads a BGZF or plain source itself and writes it to the query with
    the new header, and, for an ordinary gzip source it cannot read, `_gunzip` streaming
    the opened file's text into it, every member checked. Nothing is buffered whole or
    written to disk, and no tool but bcftools is needed."""
    source = str(path)
    if _is_ordinary_gzip(path):
        with open(path, "rb") as compressed:
            stages.start("gzip -d", _gunzip_argv(), source=compressed)
        source = "-"
    stages.start("bcftools reheader", [bcftools, "reheader", "-h", header, source])


#: A one-base allele in either case, which nearly every record holds.
_ONE_BASE = frozenset("ACGTacgt")


def _identity(
    chromosomes: dict[str, str], chrom_raw: str, ref: str, alt: str
) -> str | MalformedIdentity:
    """A record's bare chromosome, or why its identity is malformed (#365).

    ``chromosomes`` caches each spelling's normalised name, so a record pays a
    dictionary lookup and two set lookups. A chromosome refused for another
    reason (an unsupported number) still raises.
    """
    chrom = chromosomes.get(chrom_raw)
    if chrom is None:
        try:
            chrom = normalise_chromosome(chrom_raw)
        except MalformedIdentity as missing:
            return missing
        chromosomes[chrom_raw] = chrom
    if ref in _ONE_BASE and alt in _ONE_BASE:
        return chrom
    invalid = allele_fault(ref, alt)
    return chrom if invalid is None else invalid


def _oriented(chrom: str, pos: str, effect: str, other: str) -> tuple[int, str, bool] | None:
    """``(position, alid, flipped)`` of a record whose identity is judged, or ``None``
    for an unparseable position or one allele spelt twice."""
    position = _position(pos)
    if position is None:
        return None
    oriented = oriented_alid(chrom, position, effect, other, other_is_reference=True)
    return None if oriented is None else (position, *oriented)


def _position(cell: str) -> int | None:
    try:
        position = int(cell)
    except ValueError:
        return None
    return position if position > 0 else None


#: How bcftools prints a missing value, and an empty cell.
_MISSING_CELLS = frozenset({".", ""})


def _parse_float(s: str) -> float | None:
    if s in {".", ""}:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _p_value(lp_cell: str) -> float | None:
    """A record's p-value from its `LP` (-log10 p), as the file wrote it; ``None``
    where it reports none. No range rule is applied (`TabularMetricsRow.p_value`):
    a p of 0, an `LP` too large for a float, is left for the check to pass over."""
    if lp_cell in _MISSING_CELLS:
        return None
    lp = _parse_float(lp_cell)
    if lp is None or not math.isfinite(lp):
        return None
    try:
        return float(10.0 ** -lp)
    except OverflowError:  # an LP below -308: no float p, and no p at all
        return None


def declares_p_value(path: str | Path) -> bool:
    """Whether a GWAS-VCF's header declares `LP`, its p-value: the effect-consistency
    check reads a source that does (#510), and records one that does not as
    `no_source_p_value` without reading a record."""
    return P_VALUE_TAG in _format_tags(path)


def _derive_z(ez_str: str, es_str: str, se: float | None) -> float | None:
    """A record's z: its EZ when it reports one, else ES/SE; ``None`` for no effect.

    An infinite EZ or ES is a value the record reports, not a missing one, so
    the z stays infinite, for Association Admission to drop as `z_nonfinite`
    (D4), rather than ES/SE standing in for an infinite EZ or an infinite ES
    reading as no effect. A NaN reports nothing. ``se`` is the record's usable
    SE, or ``None``.
    """
    if ez_str not in _MISSING_CELLS:
        try:
            ez = float(ez_str)
        except ValueError:
            ez = math.nan
        if ez == ez:  # not NaN
            return ez
    es = _parse_float(es_str)
    if es is not None and not math.isnan(es) and se is not None:
        return es / se
    return None


def _row(
    chromosome: str, position: int, ref: str, alt: str, alid: str, flipped: bool,
    af: float | None, se: float | None, z: float | None, id_field: str, lp_cell: str,
    ss_cell: str,
) -> SourceRow:
    """A record's `SourceRow`, built without its frozen ``__init__``.

    Pass 2 reads one per record of a genome-wide file, and every value here is
    already validated, so one dictionary update gives the same row. ``beta``
    is ``z * se`` where both are finite, which is what the resolver's metrics
    read; the association reads ``z`` itself, so a reported EZ is stored as it
    is rather than rebuilt.
    """
    row = object.__new__(SourceRow)
    object.__setattr__(
        row,
        "__dict__",
        {
            "chromosome": chromosome,
            "position": position,
            "ref": ref,
            "alt": alt,
            "alid": alid,
            "flipped": flipped,
            "af_alt": af,
            "beta": z * se if z is not None and se is not None and math.isfinite(z) else None,
            "se": se,
            "z": z,
            "rsid": id_field if id_field.startswith("rs") else "",
            "source_id": "" if id_field == "." else id_field,
            "p_value": _p_value(lp_cell),
            "n": None if ss_cell == "." else _sample_size(ss_cell, chromosome, position, ref, alt),
        },
    )
    return row


def _record_rows(
    path: str | Path,
    *,
    tally: StreamTally | None = None,
    liftover: object | None = None,
    restriction: Sequence[str] = (),
    sites: bool = False,
    p_value: bool = False,
    sample_size: bool = False,
) -> Generator[SourceRow, None, None]:
    """Every biallelic record of one GWAS-VCF as a `SourceRow`, in file order.

    ALT is the effect allele and REF the other. A file whose header declares
    neither ``EZ`` nor both ``ES`` and ``SE`` is refused rather than read as a
    source of no association (issue #363; `_require_effect_tags`). A record whose
    identity is malformed is named in ``tally`` and left out (#365), as is one with an
    unparseable position or two spellings of one allele. With ``liftover``
    each row is lifted onto the reference build before its identity is formed
    (`oriented_variant`), which refuses an indel or an ambiguous mapping.
    ``sites`` is a site extraction's order: a record with no usable AF or SE,
    or a palindromic pair, is passed over before it is lifted. ``p_value`` reads
    each record's `LP` into its `p_value`, which only the metric blocks read (#510), and
    ``sample_size`` its `SS` into its `n`, where the header declares the tag (ADR 0117).
    """
    tally = tally or StreamTally()
    tags = _format_tags(path)
    if not sites:
        # A site extraction reads AF and SE alone (issue #21), so only a read
        # that forms an association or a metric block needs the effect fields.
        _require_effect_tags(path, tags)
    query_format = _record_query_format(tags, p_value=p_value, sample_size=sample_size)
    # An `SS` is read as the source wrote it, never htslib's 32-bit float (ADR 0117).
    as_text = SAMPLE_SIZE_TAG if sample_size and SAMPLE_SIZE_TAG in tags else None
    with contextlib.closing(
        _query(path, query_format, _RECORD_FIELDS, restriction, as_text=as_text)
    ) as records:
        # A site extraction's frequencies are not the stream's to count (D7).
        frequencies = None if sites else tally.frequencies
        rows = filter(_usable_site, records) if sites else records
        if liftover is None:
            yield from _rows_of(rows, tally.faults, frequencies)
        else:
            yield from _lifted_rows_of(rows, tally.faults, frequencies, liftover)


def _rows_of(
    records: Iterable[list[str]], faults: IdentityFaults, frequencies: FrequencyTally | None
) -> Iterator[SourceRow]:
    """Each record's row in its own coordinates: Pass 2's per-record path."""
    chromosomes: dict[str, str] = {}
    for chrom_raw, pos, id_field, ref, alt, ez, es, se_cell, af_cell, lp_cell, ss in records:
        if "," in alt:
            continue
        # A one-base pair on a chromosome already seen is the common record.
        chrom = chromosomes.get(chrom_raw)
        if chrom is None or ref not in _ONE_BASE or alt not in _ONE_BASE:
            identity = _identity(chromosomes, chrom_raw, ref, alt)
            if isinstance(identity, MalformedIdentity):
                faults.record(f"{chrom_raw}:{pos}:{ref}:{alt}", identity)
                continue
            chrom = identity
        oriented = _oriented(chrom, pos, alt, ref)
        if oriented is None:
            continue
        se = _parse_positive_float(se_cell)
        yield _row(
            chrom, oriented[0], ref, alt, oriented[1], oriented[2],
            parse_af(af_cell, frequencies), se, _derive_z(ez, es, se), id_field, lp_cell, ss,
        )


def _lifted_rows_of(
    records: Iterable[list[str]],
    faults: IdentityFaults,
    frequencies: FrequencyTally | None,
    liftover: object,
) -> Iterator[SourceRow]:
    """Each record's row lifted onto the reference build (`oriented_variant`)."""
    chromosomes: dict[str, str] = {}
    for chrom_raw, pos, id_field, ref, alt, ez, es, se_cell, af_cell, lp_cell, ss in records:
        if "," in alt:
            continue
        identity = _identity(chromosomes, chrom_raw, ref, alt)
        if isinstance(identity, MalformedIdentity):
            faults.record(f"{chrom_raw}:{pos}:{ref}:{alt}", identity)
            continue
        off_primary: list[str] = []
        orientation = oriented_variant(
            liftover, chrom_raw, pos, alt, ref, other_is_reference=True, off_primary=off_primary
        )
        if orientation is None:
            if off_primary:
                faults.record(f"{chrom_raw}:{pos}:{ref}:{alt}", LiftedOffPrimary(off_primary[0]))
            continue
        variant = orientation.variant
        se = _parse_positive_float(se_cell)
        yield _row(
            variant.chromosome, variant.position, ref, alt, variant.alid, orientation.flipped,
            parse_af(af_cell, frequencies), se, _derive_z(ez, es, se), id_field, lp_cell, ss,
        )


def _usable_site(cells: list[str]) -> bool:
    """Whether a record can give a site its A1 frequency and SE: both usable, and
    its pair not palindromic. Judged before a record is lifted."""
    _chrom, _pos, _id, ref, alt, _ez, _es, se_cell, af_cell, _lp, _ss = cells
    return (
        _parse_positive_float(se_cell) is not None
        and parse_af(af_cell) is not None
        and not is_palindromic(ref, alt)
    )


def _variants(path: str | Path) -> Iterator[SourceVariant]:
    """`stream_variants`' fast projection: identity and ID alone, one query.

    Pass 1 reads every record of every source, so this queries the five
    identity columns rather than the FORMAT fields, and yields exactly the
    records `_record_rows` yields, held to it by a parity test.
    """
    chromosomes: dict[str, str] = {}
    _format_tags(path)
    with contextlib.closing(_query(path, "%CHROM\t%POS\t%REF\t%ALT\t%ID\n", 5)) as records:
        yield from _variants_of(records, chromosomes)


def _variants_of(
    records: Iterable[list[str]], chromosomes: dict[str, str]
) -> Iterator[SourceVariant]:
    for chrom_raw, pos, ref, alt, id_field in records:
        if "," in alt:
            continue
        chrom = _identity(chromosomes, chrom_raw, ref, alt)
        if isinstance(chrom, MalformedIdentity):
            continue  # the association stream names it; no axis holds it
        position = _position(pos)
        if position is None or identity_allele(ref) == identity_allele(alt):
            continue
        rsid = id_field if id_field.startswith("rs") else ""
        # GWAS-VCF's REF column is the genome's reference by the format (spec §4.0).
        yield SourceVariant(
            chromosome=chrom, position=position, ref=ref, alt=alt, rsid=rsid, declared=True
        )


@dataclass(frozen=True)
class GwasVcfReader:
    """SourceReader for one GWAS-VCF file.

    `stored_effect_scale` is Analytical Metadata for this file's Analysis,
    resolved by the caller from the build manifest (issue #16's schema) --
    not derived from the file itself. It defaults to `SD` because callers that
    only ever use `extract_at_sites` (ancestry assignment, phenotype-SD
    estimation) have no effect-scale concept to supply and never read it back.

    `regions_file` and `region` are `extract_at_sites`-only concerns (issue
    #21); `liftover` also applies to the resolver metrics stream (issue #278).
    bcftools rejects ``-r``/``-R`` together, so `region`
    (bcftools ``-r``, e.g. ``"1"`` -- a cheap chromosome-level restriction)
    takes priority when set, skipping the ``-R`` regions file entirely
    (typical pairing: `region` with `liftover`, since post-lift ALIDs can't
    drive a pre-lift `-R` regions file anyway -- see below). Otherwise, when
    `liftover` is set, `extract_at_sites` does a full unrestricted scan,
    lifting each row before computing its canonical ALID, since a `-R`
    regions file built from post-lift (target-build) ALIDs would not match
    this file's pre-lift coordinates. When neither `region` nor `liftover` is
    set, `regions_file` -- if supplied -- is reused as-is (callers extracting
    from many files against the same site set build it once); otherwise one
    is built internally from the requested ALIDs, as before.

    The associations and variants are never lifted: they are read in the
    file's own assembly, and Variant Routing lifts them.
    """

    #: Whether the source declares every row's `ref` the reference (`reader_declaration`,
    #: #517): GWAS-VCF's REF column is the genome's reference, by the format.
    reference_declared: ClassVar[bool] = True
    path: str | Path
    stored_effect_scale: StoredEffectScale = StoredEffectScale.SD
    liftover: object | None = None
    regions_file: str | Path | None = None
    region: str | None = None
    chunk_rows: int = 50_000
    #: Whether each row's N is read from its FORMAT `SS` (ADR 0117); False where the
    #: Analysis's manifest says that tag is not a sample size.
    sample_size: bool = True

    def __post_init__(self) -> None:
        if self.chunk_rows <= 0:
            raise ValueError(f"chunk_rows must be positive, got {self.chunk_rows!r}")

    @property
    def sample_size_column(self) -> str | None:
        """`SS` where the header declares it and it is read; None otherwise. A header
        without it reports no N, which is never derived from another tag (ADR 0117)."""
        if not self.sample_size or SAMPLE_SIZE_TAG not in _format_tags(self.path):
            return None
        return SAMPLE_SIZE_TAG

    def stream_associations(self, tally: StreamTally | None = None) -> Iterator[ReaderAssociation]:
        with contextlib.closing(
            _record_rows(self.path, tally=tally, sample_size=self.sample_size)
        ) as rows:
            yield from stream_associations(rows, self.stored_effect_scale)

    def stream_batches(self, tally: StreamTally | None = None) -> Iterator[ReaderBatch]:
        with contextlib.closing(
            _record_rows(self.path, tally=tally, sample_size=self.sample_size)
        ) as rows:
            yield from stream_batches(rows, chunk_rows=self.chunk_rows)

    def stream_variants(self) -> Iterator[SourceVariant]:
        yield from _variants(self.path)

    def stream_metric_chunks(self) -> Iterator[MetricsChunk]:
        """Yield bounded resolver metrics from one streaming record query (#278).

        Every record naming a variant is kept, its statistics missing where it
        reports none, so ancestry and phenotype-SD apply their own eligibility
        rules downstream.
        """
        # Closed explicitly, so a query that failed is reported to a caller
        # that stops early (the resolver's row cap) rather than lost (#278).
        with contextlib.closing(
            _record_rows(self.path, liftover=self.liftover, p_value=True)
        ) as rows:
            yield from metrics_chunks_from_rows(rows, chunk_rows=self.chunk_rows)

    def extract_at_sites(
        self,
        alids: Iterable[str],
        *,
        region: str | None = None,
        regions_file: interface.RegionsFile = None,
    ) -> dict[str, SiteMetrics]:
        """The requested sites, read by bcftools' own restriction.

        ``region`` and ``regions_file`` are the reader's own when not given.
        """
        wanted = (
            alids if isinstance(alids, (set, frozenset, dict, KeysView)) else set(alids)
        )
        if not wanted:
            return {}
        region = self.region if region is None else region
        regions_file = self.regions_file if regions_file is None else regions_file
        with contextlib.ExitStack() as stack:
            # bcftools rejects -r/-R together, so region (a coarser, cheaper
            # restriction) takes priority when set.
            restriction: tuple[str, ...] = ()
            if region is not None:
                restriction = ("-r", str(region))
            elif self.liftover is None:
                if regions_file is not None:
                    regions_path = Path(regions_file)
                else:
                    tmp_dir = stack.enter_context(tempfile.TemporaryDirectory())
                    regions_path = write_regions_file(wanted, Path(tmp_dir) / "regions.tsv")
                restriction = ("-R", str(regions_path))
            rows = _record_rows(
                self.path, liftover=self.liftover, restriction=restriction, sites=True
            )
            return extract_at_sites(rows, wanted)
