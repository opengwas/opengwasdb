"""Which files of an LD reference panel a completion may read (#327, spec §12.1).

The one owner of that question: the block loader, the EAF reader and the panel's digest
all take their files from here, so none can read a file the others do not know of. It
sits in `model` so that the EAF reader, which sits below completion, can use it.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from errno import ELOOP, ENOENT, ENOTDIR
from functools import cache
from pathlib import Path
from stat import S_ISDIR, S_ISLNK

from opengwasdb.model.file_stamp import FileStamp, file_stamp

#: The indel-reference table and its provenance, beside a panel's blocks in
#: ``ld_dir/{ancestry}``: bgzipped and tabix-indexed, one row per panel indel
#: (`scripts/build_panel_indel_reference.py`).
INDEL_REFERENCE_TABLE = "indel_reference.tsv.gz"
INDEL_REFERENCE_PROVENANCE = "indel_reference.json"
#: A CPRA-native panel's provenance (`opengwasdb.ld.format.cpra_panel`, ADR 0114): its genome's
#: digest is what a completion checks, so it is an input of the panel's digest.
CPRA_PANEL_PROVENANCE = "cpra_panel.json"
#: A panel keyed on read's provenance of one block, beside its table (``<block>.provenance.json``):
#: its ``n_individuals`` is the block's sample count, which a 0.4.0 fill's r2_pred score reads
#: (epic #556, ruling (b)). A CPRA-native panel records the count in its manifest instead. It is
#: an input of a 0.4.0 completion only (``cpra``, `panel_input_files`): a 0.3 completion's inputs,
#: its checkpoint's version and its digest are what they were before 0.4.0 read it.
BLOCK_PROVENANCE_SUFFIX = ".provenance.json"


def indel_reference_index(table: Path) -> Path:
    return table.with_name(table.name + ".tbi")


def list_chromosomes(ld_dir: str | Path, ancestry: str) -> list[str]:
    """Return the chromosome names present in the panel for *ancestry*."""
    ancestry_dir = Path(ld_dir) / ancestry
    if (inputs := _BOUND_INPUTS.get()) is not None:
        inputs.check_directory(ancestry_dir)
        return inputs.chromosomes
    return _list_chromosomes(ancestry_dir)


def _list_chromosomes(ancestry_dir: Path) -> list[str]:
    if not ancestry_dir.is_dir():
        return []
    return sorted(
        (p.name for p in ancestry_dir.iterdir() if p.is_dir()),
        key=lambda c: (len(c), c),
    )


def chromosome_tables(ld_dir: str | Path, ancestry: str, chrom: str) -> list[Path]:
    """Every block table (``*.tsv``) in one chromosome directory, sorted. Whether a table is
    a loadable block is `load_block`'s to say; the EAF reader reads them all."""
    directory = Path(ld_dir) / ancestry / chrom
    if (inputs := _BOUND_INPUTS.get()) is not None:
        inputs.check_directory(directory)
        return inputs.tables[chrom]
    return sorted(directory.glob("*.tsv"))


def block_matrix_files(table: Path) -> list[Path]:
    """The files beside a block table that carry its LD, those that exist: the stored
    eigendecomposition, then the LD matrix. A table with neither is not a loadable block."""
    return [path for path in _matrix_paths(table) if panel_input_exists(path)]


def _matrix_paths(table: Path) -> tuple[Path, Path]:
    return table.with_suffix(".ldeig.npz"), table.with_suffix(".unphased.vcor1.gz")


def block_provenance_path(table: Path) -> Path:
    """The provenance beside a block table of a panel keyed on read (`BLOCK_PROVENANCE_SUFFIX`)."""
    return table.with_suffix(BLOCK_PROVENANCE_SUFFIX)


def panel_input_files(
    ld_dir: str | Path, ancestry: str, *, cpra: bool | None = None
) -> list[Path]:
    """Every file a completion may read from the panel, in the order it reads them: the one
    place that says which, for a 0.3 completion and for a 0.4.0 one (``cpra``).

    In each chromosome directory `list_chromosomes` finds (links followed, as there), every
    block table `chromosome_tables` lists, each followed by its `block_matrix_files` and, for a
    0.4.0 completion of a panel keyed on read, its provenance (`block_provenance_path`). Then
    the indel-reference table beside them, its tabix index and its provenance, then a
    CPRA-native panel's provenance. Nothing else
    under the directory is an input: a stray ``.rds`` or log changes nothing completion does.

    Under bound inputs (`bound_panel_inputs`) they are the bound inventory's, which was
    scanned for one format: asking for the other is refused. Unbound, ``cpra`` None is 0.3's.
    """
    root = Path(ld_dir) / ancestry
    if (inputs := _BOUND_INPUTS.get()) is not None:
        inputs.check_directory(root)
        if cpra is not None and cpra != inputs.cpra:
            raise ValueError(
                f"the inputs bound for {root} are a {_format(inputs.cpra)} completion's, "
                f"and a {_format(cpra)} completion's were asked for"
            )
        return list(inputs.files)
    return _input_files(root, _chromosome_tables(root), cpra=bool(cpra))


def _format(cpra: bool) -> str:
    return "0.4.0" if cpra else "0.3"


def _chromosome_tables(root: Path) -> dict[str, list[Path]]:
    return {chrom: sorted((root / chrom).glob("*.tsv")) for chrom in _list_chromosomes(root)}


def _input_files(
    root: Path, tables: dict[str, list[Path]], exists: Callable[[Path], bool] = Path.exists,
    *, cpra: bool,
) -> list[Path]:
    files: list[Path] = []
    keyed_on_read = cpra and not exists(root / CPRA_PANEL_PROVENANCE)
    for paths in tables.values():
        for table in paths:
            beside = (*_matrix_paths(table), *([block_provenance_path(table)] * keyed_on_read))
            files += [table, *(path for path in beside if exists(path))]
    reference = root / INDEL_REFERENCE_TABLE
    files += [
        path for path in (
            reference, indel_reference_index(reference),
            reference.with_name(INDEL_REFERENCE_PROVENANCE),
            root / CPRA_PANEL_PROVENANCE,
        ) if exists(path)
    ]
    return files


class PanelInputChanged(ValueError):
    """A Dense completion encountered a panel input outside its captured version."""


class PanelInputUnavailable(OSError):
    """An I/O failure prevented reading a Dense input whose identity is inconclusive."""


def panel_path_lost(error: OSError) -> bool:
    """Whether a path definitively fails to reach its input."""
    return isinstance(error, (FileNotFoundError, NotADirectoryError)) or error.errno in (
        ENOENT, ENOTDIR, ELOOP,
    )


def changed_panel(path: Path) -> PanelInputChanged:
    return PanelInputChanged(
        f"LD panel changed at {path} during Dense completion. "
        "The checkpoint may hold results from different panels. Restart with --overwrite"
    )


def _stamp(stat: os.stat_result) -> tuple[int, ...]:
    if S_ISDIR(stat.st_mode):
        # Directory times also change when an unrelated sibling is created.
        # Guard the directory's identity at traversal and the file at open.
        return (stat.st_dev, stat.st_ino)
    return file_stamp(stat)


@dataclass(frozen=True)
class PanelInputs:
    """One inventory, shared by hashing, preparation and forked workers."""

    version: str
    tables: dict[str, list[Path]]
    directories: dict[Path, tuple[int, ...]]
    files: dict[Path, tuple[int, ...]]
    legacy_version: str | None
    #: Whether these are a 0.4.0 completion's inputs (`panel_input_files`), else a 0.3 one's.
    cpra: bool = False

    @property
    def chromosomes(self) -> list[str]:
        return list(self.tables)

    def check_directory(self, path: Path) -> None:
        if self.directories.get(path) != _stamp_path(path):
            raise changed_panel(path)


_BOUND_INPUTS: ContextVar[PanelInputs | None] = ContextVar("_BOUND_INPUTS", default=None)


@contextmanager
def bound_panel_inputs(inputs: PanelInputs) -> Iterator[None]:
    token = _BOUND_INPUTS.set(inputs)
    try:
        yield
    finally:
        _BOUND_INPUTS.reset(token)


def _stamp_path(path: Path) -> tuple[int, ...]:
    try:
        return _stamp(path.stat())
    except OSError as exc:
        if panel_path_lost(exc):
            raise changed_panel(path) from exc
        raise unavailable_panel_input(path, exc) from exc


def unavailable_panel_input(path: Path, error: OSError) -> PanelInputUnavailable:
    """Report the original panel path in place of a library's descriptor path."""
    return PanelInputUnavailable(error.errno, error.strerror or str(error), str(path))


@contextmanager
def panel_input_io(path: Path) -> Iterator[None]:
    """Keep guarded read errors distinct from unreadable block formats."""
    try:
        yield
    except OSError as exc:
        if (
            _BOUND_INPUTS.get() is not None and exc.errno is not None
            and not isinstance(exc, PanelInputUnavailable)
        ):
            raise unavailable_panel_input(path, exc) from exc
        raise


def panel_input_exists(path: Path) -> bool:
    inputs = _BOUND_INPUTS.get()
    return path.exists() if inputs is None else path in inputs.files


def panel_input_size(path: Path) -> int:
    inputs = _BOUND_INPUTS.get()
    return path.stat().st_size if inputs is None else FileStamp(*inputs.files[path]).size


def bound_panel_version() -> str | None:
    inputs = _BOUND_INPUTS.get()
    return None if inputs is None else inputs.version


def panel_file_opener(name: str, flags: int) -> int:
    """Check the opened file itself so a directory swap cannot race path validation."""
    path = Path(name)
    inputs = _BOUND_INPUTS.get()
    if inputs is None:
        return os.open(path, flags)
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        if panel_path_lost(exc):
            raise changed_panel(path) from exc
        raise unavailable_panel_input(path, exc) from exc
    try:
        with panel_input_io(path):
            if inputs.files.get(path) != _stamp(os.fstat(fd)):
                raise changed_panel(path)
    except BaseException:
        os.close(fd)
        raise
    return fd


@contextmanager
def panel_input_path(path: Path) -> Iterator[str]:
    """Bind libraries that accept only a filename to the same checked file."""
    if _BOUND_INPUTS.get() is None:
        yield str(path)
    else:
        with open(path, "rb", opener=panel_file_opener) as handle:
            yield f"/proc/self/fd/{handle.fileno()}"


def _stat_if_present(path: Path) -> os.stat_result | None:
    try:
        return path.stat()
    except OSError as exc:
        if panel_path_lost(exc):
            return None
        raise


def _present(path: Path) -> bool:
    return _stat_if_present(path) is not None


def _scan_chromosome_tables(root: Path) -> dict[str, list[Path]]:
    # Path predicates and glob can suppress I/O failures, making a partial inventory
    # look complete. Read the live directory and distinguish absent paths explicitly.
    chromosomes = sorted(
        (p.name for p in root.iterdir()
         if (info := _stat_if_present(p)) is not None and S_ISDIR(info.st_mode)),
        key=lambda c: (len(c), c),
    )
    return {
        chrom: sorted(path for path in (root / chrom).iterdir() if path.name.endswith(".tsv"))
        for chrom in chromosomes
    }


def scan_panel_inputs(
    ld_dir: Path, ancestry: str, *, legacy: bool = False, cpra: bool = False
) -> PanelInputs:
    """Capture the names and file identities of precisely the inputs a completion of the format
    ``cpra`` says reads (`panel_input_files`): a 0.3 one's by default."""
    root = ld_dir / ancestry
    tables = _scan_chromosome_tables(root)
    directories = (root, *(root / chrom for chrom in tables))
    files = _input_files(root, tables, _present, cpra=cpra)
    entries, resolved, legacy_entries = _versioned_entries((ld_dir, *directories, *files))
    version = hashlib.sha256()
    for path, stamp in entries.items():
        # A plain tuple's text, as every captured version was hashed (`tuple` drops the name).
        version.update(f"{path}\n{tuple(stamp)}\n".encode())
    return PanelInputs(
        version.hexdigest(), tables,
        {path: entries[resolved[path]] for path in directories},
        {path: entries[resolved[path]] for path in files},
        _legacy_panel_version(ld_dir, legacy_entries) if legacy else None, cpra,
    )


def _versioned_entries(
    paths: tuple[Path, ...],
) -> tuple[dict[Path, tuple[int, ...]], dict[Path, Path], dict[Path, os.stat_result]]:
    """Follow link chains while retaining the identity of each link traversed."""
    entries: dict[Path, os.stat_result] = {}
    legacy_entries: dict[Path, os.stat_result] = {}

    @cache
    def follow(path: Path) -> Path:
        if path == path.parent:
            return path
        parent = follow(path.parent)
        if path.name == "..":
            return parent.parent
        entry = parent / path.name
        stat = entry.lstat()
        entries[entry] = stat
        if S_ISLNK(stat.st_mode):
            legacy_entries[entry] = stat
            path.stat()  # Report a missing target or link loop before following the chain.
            return follow(parent / entry.readlink())
        return entry

    root, *members = paths
    resolved: dict[Path, Path] = {root: follow(root)}
    for path in members:
        resolved[path] = entry = follow(path)
        if entry not in entries:
            # Traversal normally omits the filesystem root. Stamp it if selected as an input.
            entries[entry] = entry.lstat()
        legacy_entries[entry] = entries[entry]
    return {path: _stamp(stat) for path, stat in entries.items()}, resolved, legacy_entries


def _legacy_panel_version(ld_dir: Path, entries: dict[Path, os.stat_result]) -> str:
    """Verify a format-3 read interrupted before the bound-input protocol."""
    root_stat = ld_dir.stat()
    version = hashlib.sha256(f"{root_stat.st_dev}:{root_stat.st_ino}\n".encode())
    for path, stat in entries.items():
        version.update(f"{path}\n{tuple(file_stamp(stat))}\n".encode())
    return version.hexdigest()
