"""Where a Validation Rule is skipped with no failure behind it (ADR 0074, D1).

`validate` prints `ok`, `errors` and `warnings`, and no skips, so its "valid" is
truthful only while a rule is skipped with no error recorded just where it has
nothing to judge. The runner records a skip behind a prerequisite that failed or
was skipped, behind a read that failed part-way, or behind the fold that reports an
undecodable plane; each failure there is an error. The other skips are the rules
that raise `Skip` themselves, listed here with what each has nothing to judge, and
the rules their skip stops. A new one fails here until it is reviewed, here and in
ADR 0074.
"""

from __future__ import annotations

import ast
from pathlib import Path

from opengwasdb.validation import RULES

ROOT = Path(__file__).resolve().parents[1] / "opengwasdb"

#: Every function under `validation/` that raises `Skip`, by the rule it judges for.
RAISED = {
    ("validation/rules/analyses.py", "top_hit_counts"): "analyses.top_hit_counts",
    ("validation/rules/associations.py", "_judge_eaf_range"): "associations.eaf_range",
    ("validation/rules/by_variant.py", "present"): "by_variant.present",
    ("validation/rules/clumps.py", "reclump"): "clumps.reclump",
    ("validation/rules/completion.py", "_completion_record"): "completion.recorded_total",
    ("validation/rules/cpra_reference.py", "ref_alt"): "variant_table.ref_alt",
    ("validation/rules/cpra_reference.py", "indel_left_aligned"): (
        "variant_table.indel_left_aligned"
    ),
    ("validation/rules/cpra_rsid.py", "_alias_membership_faults"): "variant_table.rsid_alias_index",
    ("validation/rules/cpra_rsid.py", "_dbsnp_table"): "variant_table.rsid_dbsnp",
    ("validation/rules/palindrome_strand.py", "_analyses"): "associations.palindrome_strand",
    ("validation/rules/variants.py", "_require_a_gap_table"): "variant_table.assembly_gap",
    ("validation/rules/variants.py", "variant_aliases"): "sqlite.variant_aliases",
}

#: The rules a skip of one of those stops: the index rules after `by_variant.present`,
#: which have no index to judge on a component that need not carry one, and
#: `hybrid.overflow_associated` (#257), which reads each variant's run from it.
STOPPED = {
    "by_variant.analyses",
    "by_variant.counts",
    "by_variant.layout",
    "by_variant.members",
    "by_variant.offsets",
    "by_variant.order",
    "by_variant.planes",
    "by_variant.provenance",
    "by_variant.sample",
    "hybrid.overflow_associated",
    # `variant_table.ref_alt` not run (no Byte Genome): the indel rule runs exactly when it does.
    "variant_table.indel_left_aligned",
    # An alias membership skip leaves the dbSNP comparison without a checked alias index.
    "variant_table.rsid_dbsnp",
}


def _names_skip(node: ast.expr | None) -> bool:
    called = node.func if isinstance(node, ast.Call) else node
    return (isinstance(called, ast.Name) and called.id == "Skip") or (
        isinstance(called, ast.Attribute) and called.attr == "Skip"
    )


class _Raises(ast.NodeVisitor):
    """The innermost function around each `raise Skip`."""

    def __init__(self) -> None:
        self.functions: list[str] = []
        self.found: set[str] = set()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self.functions.append(node.name)
        self.generic_visit(node)
        self.functions.pop()

    def visit_Raise(self, node: ast.Raise) -> None:
        if _names_skip(node.exc):
            self.found.add(self.functions[-1] if self.functions else "<module>")


def _raising() -> set[tuple[str, str]]:
    found: set[tuple[str, str]] = set()
    for path in sorted((ROOT / "validation").rglob("*.py")):
        raises = _Raises()
        raises.visit(ast.parse(path.read_text(encoding="utf-8")))
        found |= {(str(path.relative_to(ROOT)), name) for name in raises.found}
    return found


def test_only_the_reviewed_rules_raise_skip() -> None:
    assert _raising() == set(RAISED)


def test_a_skip_stops_only_the_rules_that_have_nothing_left_to_judge() -> None:
    by_name = {rule.name: rule for rule in RULES}
    assert set(RAISED.values()) <= by_name.keys()
    stopped: set[str] = set()
    pending = list(RAISED.values())
    while pending:
        name = pending.pop()
        for rule in RULES:
            if name in rule.after and not rule.only_failures_block and rule.name not in stopped:
                stopped.add(rule.name)
                pending.append(rule.name)
    assert stopped == STOPPED


