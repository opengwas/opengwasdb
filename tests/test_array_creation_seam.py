"""#243: every Store array is created through one seam, and roles fix layout.

The static scan in this module is the enforcement arm of the refactor: a new
direct ``create_dataset``/``create_group``/creation-capable ``open_group``/
``Blosc(...)`` anywhere outside ``opengwasdb/store/arrays.py`` fails here rather
than waiting for a review to notice it.  Since #244 a write-mode ``open_group``
is a violation too -- a creating open must be an explicit
``open_group_for_write``, because under zarr-python 3 the unqualified
``open_group(mode="w")`` silently creates a Zarr v3 group.  It resolves imports and simple local
aliases (``import zarr as zr``, ``from zarr import array``,
``from numcodecs import Blosc as Codec``, ``factory = zarr.zeros``), judges
receivers that are chained off ``self``/subscripts/call results, and flags a
mapping write through a name bound from a Zarr group opener
(``destination["z"] = values``).

**This scan is best-effort, not a proof.**  Python can create an array by any
number of routes a source scan cannot follow: an alias built at runtime, a
group returned from a helper the scan cannot trace, ``setattr``, a
``__setitem__`` on a receiver not bound from a tracked opener, a call through
``getattr``, and so on.  The behavioural backstop is
``tests/test_array_conformance.py``: it builds every builder's fixture store and
checks the arrays those builders actually wrote against the seam's policy.
Adding a route the scan misses is survivable; a wrong array is not.
"""

from __future__ import annotations

import ast
import asyncio
from pathlib import Path

import numpy as np
import pytest
from ogquery_seam import ogquery_source

from opengwasdb.store.arrays import (
    PartialShardWriteError,
    ShardWriteRecorder,
    _block_selection_to_elements,
    create_array,
    open_group_for_write,
    require_whole_shard_write,
    require_whole_shard_writes,
    sharded_compressor,
)
from opengwasdb.store_reader.layout import ArrayRole, chunk_layout

PACKAGE_ROOT = Path(__file__).resolve().parent.parent / "opengwasdb"
SEAM = PACKAGE_ROOT / "store" / "arrays.py"
#: The seam's read side (#464): zarr's runtime configuration and the read-only
#: open of a Store's group, which the Store Reader may not import the creation
#: seam for. It may open a group read-only and nothing else (see below).
# The read side of the seam is ogquery's (#475): `opengwasdb.store_reader.arrays` re-exports
# it, so this guard reads the installed package's source, which opengwasdb's reads rely on.
READ_SEAM = ogquery_source("arrays.py")
#: Since ogquery 0.3 the open itself is `ogquery.opening.open_group`, which sets no zarr
#: configuration so the LD read path can use it (opengwas/ogquery#2, ogquery ADR 0002);
#: `ogquery.arrays` re-exports it under its old name and keeps the configuration.
READ_OPEN = ogquery_source("opening.py")
#: opengwasdb.ld writes LD Stores and Genotype Stores, a different format with its
#: own writer (`opengwasdb/ld/store/writer.py`, docs/spec/ld-store.md); this seam
#: is the GWAS Store's, so it does not scan them (#455).
LD_ENGINE = PACKAGE_ROOT / "ld"

#: The seam's own module path, whose creation helpers other modules import.
_SEAM_MODULE = "opengwasdb.store.arrays"

#: The read side's module (#464), whose one API name is its read-only `open_group`
#: (`test_the_read_seam_only_opens_a_group_read_only`).
_READ_SEAM_MODULE = "opengwasdb.store_reader.arrays"

#: The seam's own creation/open API: the only names other modules may use.
_SEAM_API = frozenset(
    {"create_array", "create_group", "require_group", "open_group", "open_group_for_write"}
)

#: Creation methods that only a Zarr array/group has.  Any call to one of these
#: on a receiver that is not the seam or numpy is a violation, whatever the
#: receiver is named.
_ZARR_ONLY_METHODS = frozenset(
    {
        "create_dataset",
        "require_dataset",
        "create_array",
        "require_array",
        "create_group",
        "require_group",
        "open_group",
        "open_array",
    }
)
#: Creation methods shared with numpy (``np.zeros``, ``np.array``, ...).  These
#: are applied only to receivers that look like an instance -- a lowercase
#: name, or an attribute chain rooted in one -- so this package's own
#: ``Table.empty()``/``cls.empty()`` classmethod calls are not mistaken for
#: Zarr creators.  A receiver resolvable to numpy is never flagged.
_SHARED_CREATION_METHODS = frozenset(
    {
        "create",
        "zeros",
        "ones",
        "empty",
        "full",
        "array",
        "open_like",
        "zeros_like",
        "ones_like",
        "empty_like",
        "full_like",
        "save",
        "save_array",
        "save_group",
    }
)
#: ``numcodecs`` names whose construction is the seam's to own, matched against
#: any ``numcodecs.*`` submodule too (``numcodecs.blosc.Blosc``).
_FORBIDDEN_NUMCODECS = frozenset({"Blosc"})


def _is_zarr(module: str) -> bool:
    return module == "zarr" or module.startswith("zarr.")


def _is_numcodecs(module: str) -> bool:
    return module == "numcodecs" or module.startswith("numcodecs.")


def _is_numpy(module: str) -> bool:
    return module == "numpy" or module.startswith("numpy.")


def _root_name(node: ast.expr) -> str | None:
    """The leftmost identifier of an expression.

    Unwraps attributes, subscripts and calls, so ``self.group``,
    ``group["tier"]`` and ``get_target()`` all resolve to their root name.
    """
    while True:
        if isinstance(node, ast.Attribute):
            node = node.value
        elif isinstance(node, ast.Subscript):
            node = node.value
        elif isinstance(node, ast.Call):
            node = node.func
        else:
            break
    return node.id if isinstance(node, ast.Name) else None


def _looks_like_instance(node: ast.expr) -> bool:
    """Whether a receiver looks like an object, not a class or type.

    A bare ``cls``/``self`` and Capitalised-or-``_Capitalised`` names are treated
    as types, so this package's ``ZOverflowTable.empty()`` and a direct
    ``cls.empty()`` are not judged by the shared-creation-method rule.  A
    receiver *chained* off ``self``/``cls`` (``self.group.zeros()``) is an
    object, and is judged.
    """
    if isinstance(node, ast.Name):
        if node.id in {"cls", "self"}:
            return False
        return not node.id.lstrip("_")[:1].isupper()
    name = _root_name(node)
    if name is None:
        return True
    return not name.lstrip("_")[:1].isupper()


def _canonical_is_zarr_or_numcodecs(canonical: str) -> bool:
    """Whether a canonical dotted path names something in zarr or numcodecs."""
    module = canonical.rsplit(".", 1)[0] if "." in canonical else canonical
    return _is_zarr(module) or _is_numcodecs(module)


def _callable_canonical(
    value: ast.expr, modules: dict[str, str], names: dict[str, str]
) -> str | None:
    """The canonical path of a callable expression, when it resolves to a creator.

    Catches the simple alias ``factory = zarr.zeros`` (and chains of it) -- a
    form that bypasses an import-name scan.
    """
    if isinstance(value, ast.Attribute):
        path = _module_of(value, modules, names)
        return path if path is not None and _canonical_is_zarr_or_numcodecs(path) else None
    if isinstance(value, ast.Name):
        canonical = names.get(value.id)
        return canonical if canonical and _canonical_is_zarr_or_numcodecs(canonical) else None
    return None


def _import_aliases(tree: ast.AST) -> tuple[dict[str, str], dict[str, str]]:
    """Resolve local names to their source: modules, imports and simple aliases."""
    modules: dict[str, str] = {}
    names: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                modules[alias.asname or alias.name.split(".")[0]] = alias.name
        elif isinstance(node, ast.ImportFrom) and node.module:
            for alias in node.names:
                names[alias.asname or alias.name] = f"{node.module}.{alias.name}"
    # A second pass so an alias can refer to an import seen anywhere in the file.
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
        ):
            canonical = _callable_canonical(node.value, modules, names)
            if canonical is not None:
                names[node.targets[0].id] = canonical
    return modules, names


def _module_of(node: ast.expr, modules: dict[str, str], names: dict[str, str]) -> str | None:
    """The dotted module an expression refers to, when it is a resolvable import.

    ``from pkg import mod as alias`` maps ``alias`` to ``pkg.mod`` itself, so a
    base name resolves to that canonical path; ``import zarr as zr`` maps to
    ``zarr``.
    """
    if isinstance(node, ast.Name):
        if node.id in modules:
            return modules[node.id]
        return names.get(node.id)
    if isinstance(node, ast.Attribute):
        base = _module_of(node.value, modules, names)
        return None if base is None else f"{base}.{node.attr}"
    return None


def _call_returns_zarr_group(
    value: ast.expr, modules: dict[str, str], names: dict[str, str]
) -> bool:
    """Whether a call expression produces a Zarr group handle.

    Covers the module creators (``zarr.open_group``) and the seam/envelope
    openers.  Used only to track names that a later ``name[...] = ...`` writes
    through.
    """
    if not isinstance(value, ast.Call):
        return False
    func = value.func
    if isinstance(func, ast.Attribute):
        base = _module_of(func.value, modules, names)
        if base is not None and _is_zarr(base):
            return True
        if base == _SEAM_MODULE and func.attr in {"open_group", "open_group_for_write"}:
            return True
        return func.attr in {"open_group", "open_group_for_write", "arrays"}
    if isinstance(func, ast.Name):
        canonical = names.get(func.id)
        if canonical is not None and _canonical_is_zarr_or_numcodecs(canonical):
            return True
        return func.id in {"open_group", "open_group_for_write"}
    return False


def _zarr_group_handles(tree: ast.AST, modules: dict[str, str], names: dict[str, str]) -> set[str]:
    """Local names bound from a Zarr group opener.

    A mapping write through one of these (``destination["z"] = values``) creates
    an array through ``Group.__setitem__``, so it is flagged.  A receiver not
    bound this way cannot be typed statically and is left to the runtime
    conformance test.
    """
    handles: set[str] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and _call_returns_zarr_group(node.value, modules, names)
        ):
            handles.add(node.targets[0].id)
    return handles


def _assignment_violation(
    node: ast.Assign, modules: dict[str, str], names: dict[str, str], handles: set[str]
) -> str | None:
    """A mapping-assignment creation (``group[...] = values``), or `None`.

    Only a *direct* subscript on a tracked group name counts: ``group["z"]``
    goes through ``Group.__setitem__`` and creates an array, while
    ``group.attrs["x"]`` and other chained subscripts do not.
    """
    for target in node.targets:
        if not isinstance(target, ast.Subscript):
            continue
        receiver = target.value
        if isinstance(receiver, ast.Name) and receiver.id in handles:
            return f"{receiver.id}[...] ="
        if _call_returns_zarr_group(receiver, modules, names):
            return "zarr.group[...] ="
    return None
    return None


def _call_violation(
    func: ast.expr, modules: dict[str, str], names: dict[str, str]
) -> str | None:
    """The forbidden-creation token for one called function, or `None`.

    Two rules, in order:

    1. any call whose callee resolves into the ``zarr`` or ``numcodecs``
       packages -- any attribute path, alias or submodule -- is a violation.
       Type annotations and ``isinstance``/``cast`` arguments are not calls, so
       ``zarr.Array`` and ``isinstance(x, zarr.Array)`` are untouched.
    2. Zarr-only creation methods (``group.create_dataset`` and friends) are a
       violation on any non-seam, non-numpy receiver; the methods Zarr shares
       with numpy (``zeros``, ``array``, ``*_like``, ...) are a violation on a
       receiver that looks like an instance rather than a numpy alias or a
       class.
    """
    if isinstance(func, ast.Attribute):
        attr = func.attr
        base = _module_of(func.value, modules, names)
        if base == _SEAM_MODULE and attr in _SEAM_API:
            return None  # the seam's own API, e.g. `store_arrays.create_array(...)`
        if base == _READ_SEAM_MODULE and attr == "open_group":
            return None  # the read side's read-only open
        if base is not None and (_is_zarr(base) or _is_numcodecs(base)):
            return f"{base}.{attr}("
        if base is not None and _is_numpy(base):
            return None
        if attr in _ZARR_ONLY_METHODS:
            return f"{attr}("
        if attr in _SHARED_CREATION_METHODS and _looks_like_instance(func.value):
            return f"{attr}("
        return None
    if isinstance(func, ast.Name):
        name = func.id
        canonical = names.get(name)
        if canonical is not None:
            module, _, attr = canonical.rpartition(".")
            if module == _SEAM_MODULE and attr in _SEAM_API:
                return None
            if module == _READ_SEAM_MODULE and attr == "open_group":
                return None
            if _is_zarr(module) or _is_numcodecs(module):
                return f"{module}.{attr}("
            return None
        if name in _FORBIDDEN_NUMCODECS:
            return f"{name}("
    return None


def _seam_open_group_call(
    node: ast.Call, modules: dict[str, str], names: dict[str, str]
) -> bool:
    """Whether a call expression invokes the seam's ``open_group``."""
    func = node.func
    if isinstance(func, ast.Name):
        return names.get(func.id) == f"{_SEAM_MODULE}.open_group"
    if isinstance(func, ast.Attribute):
        return _module_of(func.value, modules, names) == _SEAM_MODULE and func.attr == "open_group"
    return False


def _literal_mode(node: ast.Call) -> str | None:
    """The literal access mode a call passes, if it passes one positionally or by keyword."""
    if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant):
        value = node.args[1].value
        return value if isinstance(value, str) else None
    for keyword in node.keywords:
        if keyword.arg == "mode" and isinstance(keyword.value, ast.Constant):
            value = keyword.value.value
            return value if isinstance(value, str) else None
    return None


#: ``open_group`` modes that create a group.  A creating open must be an
#: explicit ``open_group_for_write`` so the caller cannot forget which format
#: the group is created in (#244); ``open_group`` with one of these is a
#: violation even though the seam's own read opener is allowed anywhere.
_WRITE_MODES = frozenset({"w", "a", "w-", "x"})


def _write_mode_open_violation(
    node: ast.Call, modules: dict[str, str], names: dict[str, str]
) -> str | None:
    """A write-mode call to the seam's read opener, or `None`.

    `open_group` auto-detects the format of an existing group, but a creating
    open has to *choose* one; under zarr-python 3 the unqualified choice is a
    Zarr v3 group.  Only `open_group_for_write` pins `STORE_ZARR_FORMAT`, so a
    creating `open_group` is a violation.  A mode the scan cannot resolve to a
    literal is left to review -- the seam itself is the only remaining caller
    and forwards its mode from the envelope's `arrays(mode=...)`.
    """
    if not _seam_open_group_call(node, modules, names):
        return None
    mode = _literal_mode(node)
    if mode in _WRITE_MODES:
        return f"open_group(mode={mode!r})"
    return None


def _violations(source: str, filename: str = "<source>") -> list[str]:
    """The forbidden creation calls in one source string, as `file:line: token`."""
    tree = ast.parse(source, filename=filename)
    modules, names = _import_aliases(tree)
    found: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        token = _call_violation(node.func, modules, names)
        if token is None:
            token = _write_mode_open_violation(node, modules, names)
        if token is not None:
            found.append(f"{filename}:{node.lineno}: {token}")
    handles = _zarr_group_handles(tree, modules, names)
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            token = _assignment_violation(node, modules, names, handles)
            if token is not None:
                found.append(f"{filename}:{node.lineno}: {token}")
    return found


def test_scanner_detects_each_forbidden_call() -> None:
    """The scanner must catch every pattern it is meant to forbid."""
    source = "\n".join(
        [
            "import zarr",
            "from numcodecs import Blosc",
            "g.create_dataset('a', data=x)",
            "g.create_array('b', data=x)",
            "g.create_group('c')",
            "g.require_group('d')",
            "g.open_group('e')",
            "zarr.create('f')",
            "zarr.zeros((1,))",
            "zarr.open_array('g')",
            "zarr.array([1])",
            "zarr.open_group('h', mode='w')",
            "zarr.group('i')",
            "zarr.open('j')",
            "Blosc(cname='zstd')",
        ]
    )
    tokens = {v.split(": ")[1] for v in _violations(source)}
    assert tokens == {
        "create_dataset(",
        "create_array(",
        "create_group(",
        "require_group(",
        "open_group(",
        "zarr.create(",
        "zarr.zeros(",
        "zarr.open_array(",
        "zarr.array(",
        "zarr.open_group(",
        "zarr.group(",
        "zarr.open(",
        "numcodecs.Blosc(",
    }


def test_scanner_allows_the_seams_own_api() -> None:
    """Names imported from the seam are the sanctioned way to create."""
    source = "\n".join(
        [
            "from opengwasdb.store.arrays import (",
            "    create_array, create_group, open_group, open_group_for_write, require_group,",
            ")",
            "from opengwasdb.store import arrays as store_arrays",
            "create_array(g, 'a', role)",
            "create_group(g, 'b')",
            "require_group(g, 'c')",
            "open_group('p')",
            "open_group_for_write('q', 'a')",
            "store_arrays.create_array(g, 'd', role)",
            "store_arrays.open_group_for_write('r', 'w')",
            "from opengwasdb.store.arrays import chunk_layout",
            "from opengwasdb.store.arrays import compressor",
            "chunk_layout(role, shape, component_chunk=1000)",
            "compressor()",
        ]
    )
    assert _violations(source) == []


def test_scanner_rejects_a_write_mode_open_group() -> None:
    """A creating open must name `open_group_for_write`, not `open_group`.

    The seam's read opener auto-detects an existing group's format, but a
    creating open has to choose one; only `open_group_for_write` pins the Store
    format (#244).
    """
    cases = {
        (
            "from opengwasdb.store.arrays import open_group\nopen_group('p', 'w')"
        ): "open_group(mode='w')",
        (
            "from opengwasdb.store.arrays import open_group\nopen_group('p', mode='a')"
        ): "open_group(mode='a')",
        (
            "from opengwasdb.store import arrays as store_arrays\n"
            "store_arrays.open_group('p', mode='w-')"
        ): "open_group(mode='w-')",
        (
            "from opengwasdb.store.arrays import open_group as og\nog('p', 'x')"
        ): "open_group(mode='x')",
    }
    for source, token in cases.items():
        found = _violations(source)
        assert found, f"scanner missed {source!r}"
        assert any(token in violation for violation in found), (source, found)
    # A read open stays allowed wherever it is, including `r+`; the named write
    # opener is allowed too.
    allowed = "\n".join(
        [
            "from opengwasdb.store.arrays import open_group, open_group_for_write",
            "open_group('p')",
            "open_group('p', 'r')",
            "open_group('p', mode='r+')",
            "open_group_for_write('p', 'w')",
            "open_group_for_write('p', mode='a')",
        ]
    )
    assert _violations(allowed) == []


def test_no_module_outside_the_seam_creates_arrays() -> None:
    """Every array/group creation, writable open and Blosc construction is in the seam."""
    scanned = 0
    offenders: list[str] = []
    for path in sorted(PACKAGE_ROOT.rglob("*.py")):
        if path in (SEAM, READ_SEAM) or "__pycache__" in path.parts or LD_ENGINE in path.parents:
            continue
        scanned += 1
        offenders.extend(
            _violations(path.read_text(encoding="utf-8"), str(path.relative_to(PACKAGE_ROOT)))
        )
    # Assert the scan is meaningful before trusting a clean result: the package
    # has far more than a handful of modules, and the seam itself must match the
    # scanner (it is the one place these calls are allowed).
    assert scanned > 50, f"only {scanned} modules scanned; the glob is wrong"
    assert _violations(SEAM.read_text(encoding="utf-8")), "the scanner missed the seam's own calls"
    assert offenders == [], "direct Zarr/Blosc creation outside the seam:\n" + "\n".join(offenders)


def test_the_read_seam_only_opens_a_group_read_only() -> None:
    """The read side of the seam sets zarr's runtime configuration and opens a group in mode
    ``r``: it creates nothing, and every other call the scanner forbids stays in `SEAM`.
    Since ogquery 0.3 it is two modules: `ogquery.arrays` sets the configuration, and
    `ogquery.opening` opens, a local path once and an http(s) URL once, both read-only."""
    sources = {
        "ogquery/arrays.py": READ_SEAM.read_text(encoding="utf-8"),
        "ogquery/opening.py": READ_OPEN.read_text(encoding="utf-8"),
    }
    found = [entry for name, source in sources.items() for entry in _violations(source, name)]
    assert sorted(entry.rsplit(": ", 1)[1] for entry in found) == [
        "zarr.config.set(",
        "zarr.config.set(",
        "zarr.core.sync.sync(",
        "zarr.open_group(",
        "zarr.open_group(",
        "zarr.storage.LocalStore.open(",
    ], found
    assert [e.rsplit(": ", 1)[1] for e in found if e.startswith("ogquery/arrays.py")] == [
        "zarr.config.set(",
        "zarr.config.set(",
    ], "ogquery.arrays configures and opens nothing itself"
    opens = [
        node
        for source in sources.values()
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "open_group"
    ]
    assert len(opens) == 2
    for call in opens:
        modes = [keyword.value for keyword in call.keywords if keyword.arg == "mode"]
        assert [ast.literal_eval(mode) for mode in modes] == ["r"]


#: One (shape, component_chunk) per role, for the default-layout coverage test
#: below.  `component_chunk` is the variant-axis chunk of the plane a
#: `PER_VARIANT` or `RAGGED_PER_VARIANT` array serves; it is `None` for every
#: other role.  Kept as a dict keyed by role so adding an `ArrayRole` without a
#: case fails loudly.
_ROLE_CASES: dict[ArrayRole, tuple[tuple[int, ...], int | None]] = {
    ArrayRole.DENSE_STATISTIC_PLANE: ((10_000, 100), None),
    ArrayRole.DENSE_IMPUTED_MASK: ((10_000, 100), None),
    ArrayRole.DENSE_ON_PANEL: ((10_000,), None),
    ArrayRole.DENSE_SAMPLE_SIZE_GRID: ((10_000, 3), None),
    ArrayRole.ASSOCIATION_SEQUENCE: ((51_000,), None),
    ArrayRole.ASSOCIATION_OFFSETS: ((51,), None),
    ArrayRole.PER_VARIANT: ((51_000,), 1000),
    ArrayRole.RAGGED_PER_VARIANT: ((51_000,), 200_000),
    ArrayRole.TOP_HIT_INDEX: ((51_000,), None),
    ArrayRole.TOP_HIT_ANALYSIS_OFFSETS: ((51,), None),
    ArrayRole.EXCEPTION_TABLE: ((51_000,), None),
    ArrayRole.RAGGED_EXCEPTION_TABLE: ((51_000,), None),
    ArrayRole.SE_COEFFICIENTS: ((51, 2), None),
    ArrayRole.RHO_ARRAY: ((51_000,), None),
    # Indexed Variant Subsets are Analysis-major, so the shape order is
    # (n_analyses, n_subset_variants) (#264, ADR 0061).
    ArrayRole.INDEXED_SUBSET_PLANE: ((100, 51_000), None),
    ArrayRole.INDEXED_SUBSET_VARIANT_INDEX: ((51_000,), None),
}


def test_every_role_has_a_default_layout_from_role_shape_and_component_chunk() -> None:
    """`chunk_layout(role, shape, component_chunk=...)` is total.

    The converter has role, shape and the component plane's chunk; it needs no
    builder group and no other input.
    """
    assert set(_ROLE_CASES) == set(ArrayRole)
    for role, (shape, component_chunk) in _ROLE_CASES.items():
        chunks = chunk_layout(role, shape, component_chunk=component_chunk)
        assert len(chunks) == len(shape), f"{role} chunks {chunks} for shape {shape}"
        assert all(isinstance(size, int) and size > 0 for size in chunks), f"{role}: {chunks}"


def test_open_group_for_write_rejects_a_read_mode(tmp_path: Path) -> None:
    """The write opener fails loudly rather than silently opening for read."""
    with pytest.raises(ValueError, match="open_group_for_write"):
        open_group_for_write(tmp_path / "store.zarr", "r")


def test_store_module_introspection_lists_lazy_exports() -> None:
    """The lazy `open` re-exports are discoverable and cached, not hidden."""
    import opengwasdb.store as store

    assert "open_store" in dir(store)
    assert "open_store" in store.__dir__()
    value = store.open_store
    assert callable(value)
    assert store.__dict__["open_store"] is value


# ── no build path writes a partial shard (#247) ─────────────────────────────
# A shard is the unit a 0.2.0+ release stores as one file (ADR 0057); a write
# covering part of one is a read-modify-write of the whole shard -- correct, but
# invisible, since a small fixture's shard is the whole array.
# `require_whole_shard_writes` is the test-time hook that refuses such a write
# through every Zarr write route, and the seam refuses an inner chunk that would
# derive a different shard. Production pays nothing: the hook is entered only by
# tests or when `OPEN_GWASDB_REQUIRE_WHOLE_SHARD_WRITES=1`, which the real-data
# pilot sets.


#: A plane small enough to build in a test but with **two** shards on the
#: Analysis axis and two on the variant axis, so an unaligned selection is
#: observably different from an aligned one.
_PLANE_SHAPE = (20, 16)
_PLANE_INNER = (10, 4)
_PLANE_SHARD = (20, 8)


@pytest.fixture
def plane(tmp_path: Path) -> tuple[object, object]:
    """A v3 Dense plane with a 2x2 grid of shards, and a band buffer for it."""
    root = open_group_for_write(tmp_path / "data.zarr", "w", zarr_format=3)
    array = create_array(
        root,
        "z",
        ArrayRole.DENSE_STATISTIC_PLANE,
        shape=_PLANE_SHAPE,
        dtype="float32",
        fill_value=np.nan,
        compressor=sharded_compressor(),
        inner_chunk=_PLANE_INNER,
        shards=_PLANE_SHARD,
    )
    assert tuple(int(size) for size in array.shards) == _PLANE_SHARD
    assert _PLANE_SHAPE[1] > _PLANE_SHARD[1]  # more than one shard on the Analysis axis
    return array, np.zeros((_PLANE_SHAPE[0], _PLANE_SHARD[1]), dtype="float32")


def test_the_guard_covers_every_write_api(plane: tuple[object, object]) -> None:
    """Every Zarr write route is refused for a sub-shard selection (#247 r1/r3).

    `__setitem__`, `oindex`, `vindex` and `blocks` all delegate to one of the
    `set_*_selection` methods, so patching those covers the sync API, and
    `AsyncArray.setitem` covers the async one.  A whole-shard `blocks` write is
    aligned by construction (`array.blocks` indexes the **shard** grid); a
    sub-shard element selection through any route still raises.
    """
    array, band = plane
    whole = (slice(None), slice(0, _PLANE_SHARD[1]))
    partial = (slice(None), slice(0, _PLANE_INNER[1]))
    one = (np.array([0]), np.array([0]))
    with require_whole_shard_writes():
        array[whole] = band  # aligned, must pass
        asyncio.run(array.async_array.setitem(whole, band))  # aligned async
        # `array.blocks[0, 0]` is exactly one whole shard (the block grid is the
        # shard grid: `(20, 8)`), the minimal aligned block write.
        array.blocks[0, 0] = 1.0
        # A stepped block selection addresses disjoint whole shards, so the guard
        # must not reject it for being non-contiguous.  zarr 3.4's block indexing
        # itself refuses `step != 1`, so the translation is checked directly.
        stepped = _block_selection_to_elements(
            array, (slice(None), slice(None, None, 2))
        )
        require_whole_shard_write(array, stepped)
        for write in (
            lambda: array.__setitem__(partial, band[:, : _PLANE_INNER[1]]),
            lambda: array.set_basic_selection(partial, band[:, : _PLANE_INNER[1]]),
            lambda: array.set_orthogonal_selection(one, np.array([1.0])),
            lambda: array.set_mask_selection(np.zeros(_PLANE_SHAPE, dtype=bool), 1.0),
            lambda: array.set_coordinate_selection(one, np.array([1.0])),
            lambda: array.oindex.__setitem__(one, np.array([1.0])),
            lambda: array.vindex.__setitem__(one, np.array([1.0])),
            # The async route: `AsyncArray.setitem`.
            lambda: asyncio.run(
                array.async_array.setitem((slice(None), slice(0, _PLANE_INNER[1])), 1.0)
            ),
        ):
            with pytest.raises(PartialShardWriteError):
                write()


#: A plane whose shards do not tile it: 3 x 3 shards of 10 x 8, the last row of shards 5
#: rows high and the last column of shards 3 wide, as a Dense grid's last band is (#592).
_EDGE_SHAPE = (25, 19)
_EDGE_SHARD = (10, 8)


def _edge_plane(root: object, name: str, dtype: str, *, shape: tuple[int, int] = _EDGE_SHAPE,
                shards: tuple[int, int] = _EDGE_SHARD, inner: tuple[int, int] = (5, 4)) -> object:
    array = create_array(
        root, name, ArrayRole.DENSE_STATISTIC_PLANE, shape=shape, dtype=dtype,
        fill_value=0, compressor=sharded_compressor(), inner_chunk=inner, shards=shards,
    )
    assert tuple(int(size) for size in array.shards) == shards
    return array


def _shards_written(recorder: ShardWriteRecorder) -> dict[str, dict[str, int]]:
    return {array: dict(keys) for array, keys in recorder.chunk_writes().items()}


def test_a_cell_write_rewrites_each_touched_shard_once_and_no_neighbour(tmp_path: Path) -> None:
    """Cells in three of nine shards, two of them clipped at the plane's edge, are one
    whole-shard write each, judged by the guard; every other cell of those shards, and
    every other shard, keeps what it held (#592)."""
    from opengwasdb.store.arrays import count_shard_writes, write_shard_cells

    root = open_group_for_write(tmp_path / "data.zarr", "w", zarr_format=3)
    array = _edge_plane(root, "z", "float32")
    before = np.arange(25 * 19, dtype=np.float32).reshape(_EDGE_SHAPE)
    array[...] = before
    # Shard (0, 0); shard (2, 2), 5 x 3 at the corner; shard (1, 2), 10 x 3 at the edge.
    rows = np.array([24, 3, 11, 0, 20, 19], dtype=np.int64)
    cols = np.array([18, 7, 16, 0, 16, 18], dtype=np.int64)
    values = np.array([-1.0, -2.0, -3.0, -4.0, -5.0, -6.0], dtype=np.float32)
    with require_whole_shard_writes(), count_shard_writes() as recorder:
        write_shard_cells(array, rows, cols, values)
    assert _shards_written(recorder) == {"z": {"z/c/0/0": 1, "z/c/1/2": 1, "z/c/2/2": 1}}
    after = np.asarray(array[...])
    changed = np.argwhere(after != before)
    assert sorted(map(tuple, changed.tolist())) == [
        (0, 0), (3, 7), (11, 16), (19, 18), (20, 16), (24, 18)]
    assert [after[r, c] for r, c in zip(rows, cols, strict=True)] == [
        -1.0, -2.0, -3.0, -4.0, -5.0, -6.0]


def test_one_partition_serves_every_plane_of_its_placement_and_no_other(
    tmp_path: Path,
) -> None:
    """A batch of cells is partitioned once per placement: two planes of one shape and
    shard share it, an array of another shard or shape is partitioned on its own, and a
    partition handed to an array of another placement, or values that are not one per
    cell, are refused before any shard is written (#592)."""
    from opengwasdb.store.arrays import count_shard_writes, write_shard_groups
    from opengwasdb.store.shard_groups import (
        CellPartitions,
        IncompatiblePlacementError,
        Placement,
    )

    root = open_group_for_write(tmp_path / "data.zarr", "w", zarr_format=3)
    z, r2 = _edge_plane(root, "z", "float32"), _edge_plane(root, "r2_pred", "uint8")
    finer = _edge_plane(root, "finer", "float32", shards=(5, 8))
    narrow = _edge_plane(root, "n", "uint32", shape=(25, 3), shards=(10, 3), inner=(5, 3))
    rows = np.array([24, 3, 11, 0], dtype=np.int64)
    cols = np.array([18, 7, 16, 0], dtype=np.int64)
    cells = CellPartitions(rows, cols)
    groups = cells.of(z)
    assert cells.of(r2) is groups
    assert cells.of(finer) is not groups
    # 10 x 8 shards: (2, 2), (0, 0) twice, (1, 2). 5 x 8 shards: (4, 2), (0, 0) twice, (2, 2).
    assert cells.partitions == {Placement((25, 19), (10, 8)): 3,
                                Placement((25, 19), (5, 8)): 3}
    with require_whole_shard_writes(), count_shard_writes() as recorder:
        write_shard_groups(z, groups, np.array([1, 2, 3, 4], dtype=np.float32))
        write_shard_groups(r2, groups, np.array([5, 6, 7, 8], dtype=np.uint8))
        with pytest.raises(IncompatiblePlacementError, match="finer"):
            write_shard_groups(finer, groups, np.zeros(4, dtype=np.float32))
        with pytest.raises(IncompatiblePlacementError, match="'n'"):
            write_shard_groups(narrow, groups, np.zeros(4, dtype=np.uint32))
        with pytest.raises(ValueError, match="one per cell"):
            write_shard_groups(r2, groups, np.zeros(3, dtype=np.uint8))
    assert _shards_written(recorder) == {
        name: {f"{name}/c/0/0": 1, f"{name}/c/1/2": 1, f"{name}/c/2/2": 1}
        for name in ("z", "r2_pred")}
    assert [int(r2[r, c]) for r, c in zip(rows, cols, strict=True)] == [5, 6, 7, 8]
    assert not np.asarray(finer[...]).any() and not np.asarray(narrow[...]).any()
    with pytest.raises(IndexError, match="column 3"):
        CellPartitions(np.array([0]), np.array([3])).of(narrow)


def test_partitioning_allocates_per_cell_whatever_the_coordinates() -> None:
    """The partition's working memory is bounded by the cells and the shards they touch,
    `PARTITION_BYTES_PER_CELL` and `PARTITION_BYTES_PER_GROUP`, never by the plane's
    shape: 20,000 cells spread over a plane of 2**40 rows and 2**30 columns allocate no
    more than the same cells over a 1,000 x 1,000 one, and no more than the bound. Each
    cell is in exactly one group, the one whose region holds it (#592)."""
    import tracemalloc

    from opengwasdb.store.shard_groups import (
        PARTITION_BYTES_PER_CELL,
        PARTITION_BYTES_PER_GROUP,
        Placement,
        ShardGroups,
    )

    n = 20_000
    generator = np.random.default_rng(592)

    def peak(shape: tuple[int, int]) -> tuple[int, ShardGroups]:
        rows = generator.integers(0, shape[0], n, dtype=np.int64)
        cols = generator.integers(0, shape[1], n, dtype=np.int64)
        tracemalloc.start()
        try:
            groups = ShardGroups.of(rows, cols, Placement(shape, (100_000, 1_024)))
            return tracemalloc.get_traced_memory()[1], groups
        finally:
            tracemalloc.stop()

    large, groups = peak((2**40, 2**30))
    small, _ = peak((1_000, 1_000))
    assert len(groups) > n // 2, "fixture: the large plane's cells fall in many shards"
    bound = PARTITION_BYTES_PER_CELL * n + PARTITION_BYTES_PER_GROUP * len(groups) + 65_536
    assert large <= bound and small <= bound, (large, small, bound)
    seen = np.zeros(n, dtype=np.int64)
    for group in groups:
        seen[group.positions] += 1
        (r0, r1), (c0, c1) = ((s.start, s.stop) for s in group.region)
        held_rows, held_cols = groups.rows[group.positions], groups.cols[group.positions]
        assert ((held_rows >= r0) & (held_rows < r1) & (held_cols >= c0)
                & (held_cols < c1)).all()
        assert r1 - r0 == 100_000 and c1 - c0 == 1_024
    assert (seen == 1).all()
    with pytest.raises(OverflowError):
        ShardGroups.of(np.array([0]), np.array([0]), Placement((2**62, 2**62), (1, 1)))


def test_an_inner_chunk_that_does_not_tile_the_dense_shard_is_refused() -> None:
    """A build cannot derive a different shard from its inner chunk (#247 r1).

    `chunk_layout`/`shard_layout` are the seam's one authority: an inner chunk
    that does not divide an axis of the decided `[100000, 1024]` shard is
    refused, with the values that do named, instead of writing `[100000, 1000]`.
    A small array still clips.
    """
    from opengwasdb.store_reader.layout import chunk_layout, shard_layout

    shape = (200_000, 2_000)
    inner = chunk_layout(ArrayRole.DENSE_STATISTIC_PLANE, shape, hint=(1000, 1000))
    with pytest.raises(ValueError, match="does not tile") as excinfo:
        shard_layout(ArrayRole.DENSE_STATISTIC_PLANE, shape, inner_chunk=inner)
    assert "1024" in str(excinfo.value) and "1000" in str(excinfo.value)
    assert "Allowed Analysis-axis inner chunks" in str(excinfo.value)

    # A divisor of 1024 is accepted and produces the decided shard.
    tiling = chunk_layout(ArrayRole.DENSE_STATISTIC_PLANE, shape, hint=(1000, 512))
    assert shard_layout(ArrayRole.DENSE_STATISTIC_PLANE, shape, inner_chunk=tiling) == (
        100_000,
        1_024,
    )
    # A small array clips instead of refusing.
    small = chunk_layout(ArrayRole.DENSE_STATISTIC_PLANE, (11, 3), hint=(1000, 1000))
    assert shard_layout(ArrayRole.DENSE_STATISTIC_PLANE, (11, 3), inner_chunk=small) == (11, 3)


# ── the row-block writers choose whole-shard multiples ───────────────────────


# ── 1-D Ragged sequences (#249) ──────────────────────────────────────────────
