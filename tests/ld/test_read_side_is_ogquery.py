"""`opengwasdb.ld` reads LD Stores and Genotype Stores through ogquery, not through a copy
(opengwas/ogquery#2, #11).

The LD read path moved to `ogquery.ld` (ogquery ADR 0002), and the Genotype Store's reader after
it (ADR 0002, amended). opengwasdb keeps building, writing and validating, and re-exports the read
side where its own modules name it. Two properties keep that true:

* every read name `opengwasdb.ld` and its mixed modules export is the very object `ogquery.ld`
  has, so an `isinstance` across the two import paths cannot say no and one process decodes with
  one reader;
* no function or class body under `opengwasdb/ld/` (nor the shared primitives in
  `opengwasdb/variants/`) is also one of ogquery's, so nothing here can re-implement a read and
  drift from ogquery's answers.
"""

from __future__ import annotations

import ast
from pathlib import Path

from ogquery_seam import exported, module_pair, not_the_same_object, ogquery_root

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "opengwasdb" / "ld"
OGQUERY = ogquery_root()


#: Each opengwasdb module that re-exports an ogquery module's read side, and the names it keeps
#: as its own though ogquery has the same name: `REncoding`, opengwasdb's subclass carrying the
#: build members.
MIXED = {
    "opengwasdb.ld.format": {"REncoding"},
    "opengwasdb.ld.format.encoding": {"REncoding"},
    "opengwasdb.ld.format.geometry": set(),
    "opengwasdb.ld.format.provenance": set(),
    "opengwasdb.ld.genotypes": set(),
    "opengwasdb.ld.genotypes.adjust": set(),
    "opengwasdb.ld.query": set(),
    "opengwasdb.ld.store": set(),
    "opengwasdb.ld.store.frames": {"REncoding"},
    "opengwasdb.ld.store.layout": {"REncoding"},
    "opengwasdb.ld.store.tables": set(),
}


def test_a_module_s_read_names_are_ogquery_s_objects() -> None:
    for name in sorted(MIXED):
        ours, theirs = module_pair(name, name.replace("opengwasdb.ld", "ogquery.ld", 1))
        # A mixed module is not complete: it has the build names beside the read ones, and keeps
        # the few it extends (`MIXED[name]`). What it does share with ogquery is ogquery's object.
        shared = [n for n in exported(theirs) if hasattr(ours, n) and n not in MIXED[name]]
        assert shared, f"{name} re-exports nothing of {theirs.__name__}"
        assert not_the_same_object(ours, theirs, shared) == [], name


def test_the_moved_genotype_modules_and_names_are_gone_from_opengwasdb() -> None:
    """Deleted, not left as a second copy: the reader and pgen modules, and the layout names a read
    opens a store with."""
    import importlib.util

    from opengwasdb.ld.genotypes import adjust, layout

    for module in ("reader", "pgen"):
        assert importlib.util.find_spec(f"opengwasdb.ld.genotypes.{module}") is None, module
    assert importlib.util.find_spec("opengwasdb.ld.query.ldstore") is None
    moved = ("KEY", "VERSION", "ARRAYS", "check_input", "Fileset", "open_filesets", "mapped_arrays")
    assert [name for name in moved if hasattr(layout, name)] == []
    assert not hasattr(adjust, "r")
    assert layout.input_pin and layout.fileset_record, "what a writer records stays"


#: Bodies opengwasdb keeps though ogquery has the same one, each with the reason it cannot call
#: ogquery's: a name ogquery keeps private is not a seam opengwasdb may depend on.
EXEMPT = {
    # `isinstance(value, int) and not isinstance(value, bool)`: ogquery's are
    # `ogquery.ld.format.encoding._whole` and `ogquery.ld.store.layout._is_row`, both private.
    "store/validation.py:_is_int": "ogquery's copies are private (`_whole`, `_is_row`)",
    # `len(self.indptr) - 1`: `Partners`, a writer's table, counts its rows as ogquery's
    # `PartnerFrames.rows` counts its own; two classes over their own CSR, not one function twice.
    "store/tables.py:__len__": "Partners' own row count, as PartnerFrames.rows counts its own",
    # `raise error`: os.walk's onerror for the join's `_link_tree`; ogquery's copy is the private
    # `ld.store.layout._source_walk_error`, and its walker follows symlinks the join refuses.
    "store/joining.py:_raise": "ogquery's copy is private (`_source_walk_error`); no public walk",
}


def _forwards(body: list[ast.stmt]) -> bool:
    """Whether `body` is trivial forwarding or an accessor: one statement that returns, or calls,
    an attribute or an argument -- `return self._variant_table.rows_of(alids)`,
    `return self._opened.location`, `self._handles.close()`. Two readers composing one
    `VariantTable` forward to it alike; that is the seam, not a copy (opengwas/ogld#94)."""
    if len(body) != 1:
        return False
    statement = body[0]
    if isinstance(statement, ast.Return):
        value = statement.value
    elif isinstance(statement, ast.Expr):
        value = statement.value
    else:
        return False

    def plain(node: ast.expr | None) -> bool:
        return isinstance(node, ast.Name | ast.Attribute | ast.Constant) or node is None

    if plain(value):
        return True
    if isinstance(value, ast.Call):
        arguments = [*value.args, *(k.value for k in value.keywords)]
        return isinstance(value.func, ast.Name | ast.Attribute) and all(map(plain, arguments))
    return False


def _bodies(path: Path) -> dict[str, str]:
    """Each function and class in `path`, at any depth, by `file:name`, as a docstring-free AST
    dump, less trivial forwarding (`_forwards`) and the named exemptions."""
    found = {}
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
                body = body[1:]
            name = f"{path.parent.name}/{path.name}:{node.name}"
            if body and not _forwards(body) and name not in EXEMPT:
                found[name] = ast.dump(ast.Module(body=body, type_ignores=[]))
    return found


def test_the_forwarding_rule_exempts_forwarding_and_nothing_else() -> None:
    def body(source: str) -> list[ast.stmt]:
        return ast.parse(source).body

    assert _forwards(body("return self._variant_table.rows_of(alids)"))
    assert _forwards(body("return self._opened.location"))
    assert _forwards(body("self._handles.close()"))
    assert not _forwards(body("return isinstance(value, int) and not isinstance(value, bool)"))
    assert not _forwards(body("return (code - 1) / self.scale"))
    assert not _forwards(body("return f(g(x))"))
    assert not _forwards(body("x = 1\nreturn x"))


def test_no_body_under_opengwasdb_ld_is_also_ogquery_s() -> None:
    """The ticket's `rg` for a read function that exists twice, as an AST comparison."""
    theirs: dict[str, str] = {}
    for path in sorted((OGQUERY / "ld").rglob("*.py")) + [
        OGQUERY / "identity.py",
        OGQUERY / "alid.py",
    ]:
        theirs.update({dump: name for name, dump in _bodies(path).items()})
    assert len(theirs) > 200, "ogquery's read side must be scanned for this to mean anything"
    ours = {}
    sources = sorted(PACKAGE.rglob("*.py")) + [
        ROOT / "opengwasdb" / "variants" / "normalise.py",
        ROOT / "opengwasdb" / "variants" / "sorted_spelling.py",
    ]
    for path in sources:
        ours.update(_bodies(path))
    assert len(ours) > 300
    copies = sorted(
        f"{name} = ogquery's {theirs[dump]}" for name, dump in ours.items() if dump in theirs
    )
    assert copies == []
