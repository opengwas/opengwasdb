"""`opengwasdb to-cpra`: a user's TSV spelt as a Store spells it (#518).

The command reads a table of variants (chromosome, position, ``a1`` the user's effect
allele, ``a2``, optionally the table's REF) and writes it back with five columns added:
``cpra``, ``ref``, ``alt``, ``effect_is_alt`` and ``status``, by
`opengwasdb.variants.naming.to_cpra`, which is ogquery's `align` on the byte genome. A row
that cannot be aligned has a status and empty cells: it is never guessed and never
complemented. The per-status counts go to stderr, and to ``--json``.

The table is read, aligned and written in chunks of ``--chunk-rows`` rows, so memory
follows the chunk and not the table; the per-status counts are tallied as the chunks go.
A row's answer depends on that row alone, so the chunk size changes nothing in the output.
Named outputs are published after the table succeeds. With both named outputs, the JSON
summary is published first and can remain after TSV publication fails. Its ``output`` field
records the requested TSV path or null for stdout. Stdout streams before the full table has
been read. Callers must check the exit status in either output mode.

Nothing heavy is imported until the command runs, so registering it costs `main` nothing.
"""

from __future__ import annotations

import csv
import gzip
import io
import json
import os
import sys
import tempfile
import time
from collections.abc import Iterator
from contextlib import AbstractContextManager, ExitStack, nullcontext
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, NoReturn, TextIO

import typer

if TYPE_CHECKING:
    from ogquery.align import Alignment

    from opengwasdb.variants.naming import AlignmentGenome, StatusTally

#: The columns the command adds, in order; ``--prefix`` goes before each.
ADDED_COLUMNS = ("cpra", "ref", "alt", "effect_is_alt", "status")

#: A REF cell that declares nothing, compared upper-cased (as a source's missing chromosome
#: is). This is the CLI's spelling of "no REF" for a table's cells: the library takes None or
#: an empty string only, and judges `.` or `NA` a REF that is neither allele (`invalid_allele`).
_NO_REF = frozenset({"", ".", "NA"})

#: Rows aligned and written at a time. The 21.3-million-row FinnGen benchmark peaked at 7.7 GB RSS.
CHUNK_ROWS = 1_000_000


class Assembly(StrEnum):
    GRCh38 = "GRCh38"
    GRCh37 = "GRCh37"


class TableError(ValueError):
    """The input table cannot be read as the options say."""


_BYTE_GENOME = Annotated[
    Path,
    typer.Option("--byte-genome", help="The GRCh38 byte genome (`derive-byte-genome`'s output)"),
]
_OUTPUT = Annotated[
    Path | None,
    typer.Option(help="Write the table here (never over an existing file); default stdout"),
]
_ASSEMBLY = Annotated[
    Assembly, typer.Option(help="The assembly the table's positions are on; GRCh37 is lifted")
]
_CHAIN = Annotated[
    Path | None,
    typer.Option(
        exists=True, dir_okay=False, readable=True,
        help="The hg19->hg38 chain a GRCh37 table is lifted by (pyliftover's builtin if unset)",
    ),
]
_REF_COLUMN = Annotated[
    str | None,
    typer.Option(
        help="The column declaring each row's reference allele (a1 or a2); "
        "without it an indel cannot be aligned"
    ),
]
_PREFIX = Annotated[
    str, typer.Option(help="Put before each added column's name, if the table has them")
]
_CHUNK = Annotated[
    int, typer.Option(min=1, help="Rows read, aligned and written at a time (memory follows it)")
]
_JSON = Annotated[
    Path | None, typer.Option("--json", help="Also write the per-status summary here, as JSON")
]


def to_cpra_command(
    table: Annotated[Path, typer.Argument(help="The variant table: a TSV with a header row")],
    byte_genome: _BYTE_GENOME,
    output: _OUTPUT = None,
    assembly: _ASSEMBLY = Assembly.GRCh38,
    chain_file: _CHAIN = None,
    chr_column: Annotated[str, typer.Option(help="The chromosome column")] = "chr",
    pos_column: Annotated[str, typer.Option(help="The 1-based position column")] = "pos",
    a1_column: Annotated[str, typer.Option(help="The effect allele column (a1)")] = "a1",
    a2_column: Annotated[str, typer.Option(help="The other allele column (a2)")] = "a2",
    ref_column: _REF_COLUMN = None,
    prefix: _PREFIX = "",
    json_path: _JSON = None,
    chunk_rows: _CHUNK = CHUNK_ROWS,
) -> None:
    """Spell a table of variants as a Store spells them: CPRA, REF, ALT, effect_is_alt, status.

    Each row of TABLE gets its CPRA on GRCh38, the REF and ALT it spells, whether a1 (the
    effect allele) is ALT, and a status: ok, ref_mismatch, allele_not_reference,
    indel_unresolved, off_sequence, contig_not_primary, invalid_allele or, for GRCh37,
    lift_failed. A row with a status other than ok has empty cells: nothing is guessed
    and nothing is complemented. The summary of statuses goes to stderr.

    Each row is spelt as a Store would spell that site. Whether a build keeps it also
    depends on the other rows the build sees (two source sites a lift puts on one GRCh38
    site are judged together, spec section 4.0), which a table alone cannot tell.

    Named outputs are published after the whole table succeeds. If TSV publication fails
    after the JSON summary is published, the summary stays in place. Its output field records
    the requested TSV path or null for stdout. Stdout streams in chunks and may contain
    earlier rows after a late parse error. Check the exit status in either output mode.
    """
    columns = {"chr": chr_column, "pos": pos_column, "a1": a1_column, "a2": a2_column}
    _run(
        table, byte_genome, columns, ref_column, output, assembly, chain_file, prefix, json_path,
        chunk_rows,
    )


def _run(
    table: Path,
    byte_genome: Path,
    columns: dict[str, str],
    ref_column: str | None,
    output: Path | None,
    assembly: Assembly,
    chain_file: Path | None,
    prefix: str,
    json_path: Path | None,
    chunk_rows: int,
) -> None:
    from ogquery.genome import ByteGenome, ByteGenomeError

    from opengwasdb.variants.naming import require_grch38_target

    started = time.perf_counter()
    _check_destinations(output, json_path)
    try:
        genome = ByteGenome.open(byte_genome)
    except (ByteGenomeError, OSError) as exc:
        _fail(f"{byte_genome}: {exc}")
    try:
        with genome, ExitStack() as stack:
            require_grch38_target(genome)
            staged = _stage_outputs(stack, json_path, output)
            with _open_output(staged[output] if output is not None else None) as sink:
                tally = _stream(
                    table, columns, ref_column, sink, genome, assembly, chain_file, prefix,
                    chunk_rows,
                )
            seconds = time.perf_counter() - started
            if json_path is not None:
                _write_summary(staged[json_path], tally, table, output, assembly, seconds)
            _publish_outputs(staged, stack)
    except (OSError, ValueError, csv.Error) as exc:
        _fail(str(exc))
    _echo_summary(tally, assembly, seconds)


def _fail(message: str) -> NoReturn:
    typer.echo(f"error: {message}", err=True)
    raise typer.Exit(code=1)


def _check_destinations(output: Path | None, json_path: Path | None) -> None:
    for path, option in ((output, "--output"), (json_path, "--json")):
        if path is not None and os.path.lexists(path):
            raise typer.BadParameter(f"{path} exists; it is never overwritten", param_hint=option)
    if output is None or json_path is None:
        return
    try:
        same_destination = output.resolve() == json_path.resolve()
    except (OSError, RuntimeError) as exc:
        _fail(str(exc))
    if same_destination:
        raise typer.BadParameter("--output and --json must name different destinations")


def _stage_outputs(stack: ExitStack, *paths: Path | None) -> dict[Path, Path]:
    """Create private sibling directories so hard links can publish on each filesystem."""
    return {
        path: Path(stack.enter_context(
            tempfile.TemporaryDirectory(dir=path.parent, prefix=".to-cpra-"),
        )) / "staged"
        for path in paths if path is not None
    }


def _publish_outputs(staged: dict[Path, Path], stack: ExitStack) -> None:
    """Publish the summary first so an error there stops the run before the named TSV."""
    published = None
    for path, temporary in staged.items():
        try:
            os.link(temporary, path)
        except OSError as exc:
            if isinstance(exc, FileExistsError):
                reason = "destination exists and is never overwritten"
            else:
                reason = exc.strerror or str(exc)
            message = f"could not publish {path}: {reason}"
            if published is not None:
                # The directory entry can change after linking. Leave public paths alone.
                message += (
                    f". This run already published the JSON summary at {published}. "
                    "To retry, choose unused paths for --output and --json."
                )
            # Report staging cleanup alongside the publication failure it would mask.
            try:
                stack.close()
            except OSError as cleanup_error:
                message += f" Staging cleanup failed: {cleanup_error}"
            raise OSError(message) from exc
        published = path


class _Rows:
    """One chunk of the table's rows: the cells as read, and the columns the tool aligns."""

    def __init__(self, with_ref: bool) -> None:
        self.original: list[list[str]] = []
        self.chrom: list[str] = []
        self.pos: list[int] = []
        self.a1: list[str] = []
        self.a2: list[str] = []
        self.ref: list[str | None] | None = [] if with_ref else None


def _chunks(
    reader: Iterator[list[str]], path: Path, header: list[str], index: dict[str, int],
    chunk_rows: int, with_ref: bool,
) -> Iterator[_Rows]:
    """The rows of ``reader`` (after its header) ``chunk_rows`` at a time."""
    rows = _Rows(with_ref)
    for line, cells in enumerate(reader, start=2):
        if len(cells) != len(header):
            raise TableError(
                f"{path}:{line}: {len(cells)} cells where the header has {len(header)}"
            )
        rows.original.append(cells)
        rows.chrom.append(cells[index["chr"]])
        rows.pos.append(_position(path, line, cells[index["pos"]]))
        rows.a1.append(cells[index["a1"]])
        rows.a2.append(cells[index["a2"]])
        if rows.ref is not None:
            cell = cells[index["ref"]]
            rows.ref.append(None if cell.strip().upper() in _NO_REF else cell)
        if len(rows.original) == chunk_rows:
            yield rows
            rows = _Rows(with_ref)
    if rows.original:
        yield rows


def _open_text(path: Path) -> TextIO:
    """The table as text: a `.gz` is read through gzip, as a source table usually is."""
    if path.suffix == ".gz":
        return io.TextIOWrapper(gzip.open(path, "rb"), newline="", encoding="utf-8")
    return path.open(newline="", encoding="utf-8")


def _column_indexes(
    path: Path, header: list[str], columns: dict[str, str], ref_column: str | None
) -> dict[str, int]:
    wanted = dict(columns)
    if ref_column is not None:
        wanted["ref"] = ref_column
    missing = [f"{name!r} (the {role} column)" for role, name in wanted.items()
               if name not in header]
    if missing:
        raise TableError(
            f"{path}: no column {', '.join(missing)}; its columns are {', '.join(header)}. "
            "Name them with --chr-column, --pos-column, --a1-column, --a2-column, --ref-column"
        )
    # The REF column may be the a1 or a2 column itself (a source's REF is its other allele).
    _require_distinct(path, header, list(columns.values()))
    if ref_column in (columns["chr"], columns["pos"]):
        raise TableError(f"{path}: the REF column {ref_column!r} is the chromosome or position")
    _require_unique_in_header(path, header, list(wanted.values()))
    return {role: header.index(name) for role, name in wanted.items()}


def _require_distinct(path: Path, header: list[str], names: list[str]) -> None:
    """The named columns are different columns."""
    if len(set(names)) != len(names):
        raise TableError(f"{path}: one column is named for two roles: {', '.join(names)}")


def _require_unique_in_header(path: Path, header: list[str], names: list[str]) -> None:
    """Each named column is in the header once."""
    twice = [name for name in names if header.count(name) > 1]
    if twice:
        raise TableError(f"{path}: the header names column {twice[0]!r} more than once")


def _position(path: Path, line: int, cell: str) -> int:
    try:
        return int(cell)
    except ValueError:
        raise TableError(f"{path}:{line}: position {cell!r} is not an integer") from None


def _added_names(header: list[str], prefix: str) -> list[str]:
    names = [prefix + column for column in ADDED_COLUMNS]
    clash = [name for name in names if name in header]
    if clash:
        raise TableError(
            f"the table already has column {clash[0]!r}: name the added columns apart with "
            "--prefix"
        )
    return names


def _stream(
    path: Path, columns: dict[str, str], ref_column: str | None, sink: TextIO,
    genome: AlignmentGenome, assembly: Assembly, chain_file: Path | None, prefix: str,
    chunk_rows: int,
) -> StatusTally:
    """Read ``path`` in chunks, align each, write it to the sink and tally its statuses."""
    from opengwasdb.variants.naming import StatusTally

    tally = StatusTally()
    with _open_text(path) as source:
        reader = csv.reader(source, delimiter="\t", quoting=csv.QUOTE_NONE)
        header = next(reader, None)
        if header is None:
            raise TableError(f"{path}: the table is empty (no header row)")
        index = _column_indexes(path, header, columns, ref_column)
        names = _added_names(header, prefix)
        writer = csv.writer(sink, delimiter="\t", lineterminator="\n",
                            quoting=csv.QUOTE_NONE, quotechar=None)
        writer.writerow([*header, *names])
        with_ref = ref_column is not None
        for rows in _chunks(reader, path, header, index, chunk_rows, with_ref):
            alignment = _align(genome, rows, assembly, chain_file)
            _write(writer, rows.original, alignment)
            tally.add(alignment)
    return tally


def _open_output(path: Path | None) -> AbstractContextManager[TextIO]:
    if path is None:
        return nullcontext(sys.stdout)
    return path.open("x", newline="", encoding="utf-8")


def _align(
    genome: AlignmentGenome, rows: _Rows, assembly: Assembly, chain_file: Path | None
) -> Alignment:
    import numpy as np

    from opengwasdb.variants.naming import to_cpra

    return to_cpra(
        genome,
        rows.chrom, np.asarray(rows.pos, dtype=np.int64), rows.a1, rows.a2, rows.ref,
        assembly=assembly.value, chain_file=chain_file,
    )


def _write(writer: Any, original: list[list[str]], alignment: Alignment) -> None:
    for cells, cpra, ref, alt, effect, status in zip(
        original, alignment.cpra.tolist(), alignment.ref.tolist(), alignment.alt.tolist(),
        alignment.effect_is_alt.tolist(), alignment.status.tolist(), strict=True,
    ):
        writer.writerow([
            *cells, cpra or "", ref or "", alt or "",
            "" if effect is None else str(effect).lower(), str(status),
        ])


def _write_summary(
    staged: Path, tally: StatusTally, table: Path, output: Path | None, assembly: Assembly,
    seconds: float,
) -> None:
    summary = {
        "table": str(table), "output": None if output is None else str(output),
        "assembly": assembly.value, "rows": tally.rows, "status": tally.counts(),
        "seconds": round(seconds, 3),
    }
    with staged.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(summary, sort_keys=True) + "\n")


def _echo_summary(tally: StatusTally, assembly: Assembly, seconds: float) -> None:
    typer.echo(f"to-cpra: {tally.rows} rows ({assembly.value}) in {seconds:.1f}s", err=True)
    for status, n in tally.counts().items():
        typer.echo(f"  {status:<22}{n:>12}", err=True)
