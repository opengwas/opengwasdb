"""The Validation Rule runner, driven by rules that read nothing (ADR 0074).

What `evaluate` promises any rule: it runs in registration order on every target it
applies to; a prerequisite that failed or was skipped skips it, and the skip is
recorded rather than reported; an exception fails that rule alone; findings come
out in rule order, then target order; a selection runs what it names and what that
runs after.

Each rule that runs logs its start and elapsed time, and each pass of a scan a
progress line per block (#308); a pass that runs past its count keeps saying so.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable, Iterator
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from opengwasdb.validation import validate_store
from opengwasdb.validation.rule import (
    Check,
    Finding,
    Fold,
    Kind,
    Rule,
    Scan,
    Severity,
    Skip,
    Target,
    check_registry,
)
from opengwasdb.validation.run import evaluate
from opengwasdb.validation.scans import Undecodable


def _check(
    name: str,
    *messages: str,
    kinds: Kind = Kind.RELEASE,
    after: tuple[str, ...] = (),
    severity: Severity = Severity.ERROR,
) -> Check:
    def run(target: Target) -> Iterable[str]:
        return [f"{name}: {m} on {target.label}" for m in messages]

    return Check(name=name, kinds=kinds, after=after, severity=severity, run=run)


RELEASE = Target(Kind.RELEASE, ".")
GRID = Target(Kind.GRID, "data.zarr", parent=RELEASE)


def test_a_prerequisite_that_does_not_apply_constrains_nothing() -> None:
    rules = [
        _check("a", "never", kinds=Kind.SUBSET),
        _check("b", "ran", kinds=Kind.GRID, after=("a",)),
    ]
    result = evaluate(rules, [RELEASE, GRID])
    assert result.errors == ["b: ran on data.zarr"]
    assert result.skipped == {}


def test_a_selection_runs_its_rules_and_their_prerequisites_only() -> None:
    rules = [_check("a", "p"), _check("b", "q", after=("a",)), _check("c", "r")]
    result = evaluate(rules, [RELEASE], selection={"b"})
    assert result.failed() == {"a"}
    assert result.skipped == {"b": ("a",)}
    assert evaluate(rules, [RELEASE], selection={"c"}).failed() == {"c"}


def test_an_unknown_rule_name_is_refused_before_the_release_is_read(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no validation rule is named 'no.such.rule'"):
        validate_store(tmp_path / "absent", rules={"no.such.rule"})


def test_the_registry_refuses_a_name_twice_and_a_prerequisite_registered_later() -> None:
    with pytest.raises(ValueError, match="registered twice"):
        check_registry([_check("a"), _check("a")])
    with pytest.raises(ValueError, match="not registered before it"):
        check_registry([_check("b", after=("a",)), _check("a")])


def test_a_release_that_cannot_be_opened_fails_the_manifest_rule(tmp_path: Path) -> None:
    result = validate_store(tmp_path)
    assert result.failed() == {"manifest.loads"}
    assert result.errors == ["missing manifest.json"]


def _counting_scan(blocks: list[int], reads: list[int]) -> Scan[int]:
    def read(target: Target) -> Iterator[int]:
        for block in blocks:
            reads.append(block)
            yield block

    return Scan("numbers", read)


def _sum_fold(
    name: str, scan: Scan[int], limit: int, after: tuple[str, ...] = ()
) -> Fold[int, int]:
    def judge(target: Target, total: int) -> Iterable[str]:
        return [f"{name}: total {total}"] if total > limit else []

    return Fold(
        name=name,
        kinds=Kind.RELEASE,
        after=after,
        scan=scan,
        zero=0,
        measure=lambda target, block: block,
        judge=judge,
    )


def test_a_fold_that_raises_fails_alone() -> None:
    scan = _counting_scan([1, 2], [])

    def measure(target: Target, block: int) -> int:
        raise RuntimeError("bad block")

    broken = Fold(
        name="broken",
        kinds=Kind.RELEASE,
        scan=scan,
        zero=0,
        measure=measure,
        judge=lambda target, total: [],
    )
    result = evaluate([broken, _sum_fold("fine", scan, 2)], [RELEASE])
    failure = Finding("broken", Severity.ERROR, "validation failed: bad block", ".")
    assert result.of("broken") == [failure]
    assert result.of("fine")[0].message == "fine: total 3"


def test_a_plane_that_cannot_be_decoded_blocks_only_the_folds_that_read_it() -> None:
    """The first fold to read it reports it, once; a fold that never reads it sees
    every block."""

    def read(target: Target) -> Iterator[int]:
        yield from (1, 2, 3)

    scan = Scan("numbers", read, lambda target, exc: f"cannot decode numbers: {exc}")

    def decoded(target: Target, block: int) -> int:
        raise Undecodable("bad codes")

    def reads_the_plane(name: str) -> Fold[int, int]:
        return Fold(
            name=name,
            kinds=Kind.RELEASE,
            scan=scan,
            zero=0,
            measure=decoded,
            judge=lambda target, total: [],
        )

    rules = [reads_the_plane("first"), _sum_fold("codes", scan, 0), reads_the_plane("later")]
    result = evaluate(rules, [RELEASE])
    assert result.errors == ["cannot decode numbers: bad codes", "codes: total 6"]
    assert result.failed() == {"first", "codes"}
    assert result.skipped == {"later": ("first",)}


def test_a_plane_that_names_its_reporter_is_skipped_behind_it_or_reported_alone() -> None:
    """A rule that already says why the plane cannot be decoded reports it, however
    late it is registered; without that rule, the reader reports it."""

    def read(target: Target) -> Iterator[int]:
        yield from (1, 2, 3)

    scan = Scan("numbers", read, lambda target, exc: f"cannot decode numbers: {exc}")

    def decoded(target: Target, block: int) -> int:
        raise Undecodable("bad codes", reported_by="explains")

    reader = Fold(
        name="reader",
        kinds=Kind.RELEASE,
        scan=scan,
        zero=0,
        measure=decoded,
        judge=lambda target, total: [],
    )
    explains = _sum_fold("explains", scan, 0)

    result = evaluate([reader, explains], [RELEASE])
    assert result.errors == ["explains: total 6"]
    assert result.skipped == {"reader": ("explains",)}

    alone = evaluate([reader, explains], [RELEASE], selection={"reader"})
    assert alone.errors == ["cannot decode numbers: bad codes"]
    assert alone.skipped == {}


def test_a_when_that_raises_fails_its_own_rule_and_no_other() -> None:
    def broken(target: Target) -> bool:
        raise FileNotFoundError("data.zarr")

    rules = [
        Check(name="a", kinds=Kind.RELEASE, when=broken, run=lambda target: ["ran"]),
        _check("b", "ran"),
    ]
    result = evaluate(rules, [RELEASE])
    assert result.of("a") == [
        Finding("a", Severity.ERROR, "validation failed: data.zarr", ".")
    ]
    assert result.errors == ["validation failed: data.zarr", "b: ran on ."]


def test_a_when_is_not_asked_behind_a_failed_prerequisite() -> None:
    """The prerequisite found what `when` would read broken; asking would only repeat it."""
    asked: list[str] = []

    def reads(target: Target) -> bool:
        asked.append(target.label)
        return True

    scan = _counting_scan([1], [])
    rules: list[Rule] = [
        _check("a", "broken"),
        Check(name="b", kinds=Kind.RELEASE, after=("a",), when=reads, run=lambda t: ["ran"]),
        Fold(
            name="c",
            kinds=Kind.RELEASE,
            after=("a",),
            when=reads,
            scan=scan,
            zero=0,
            measure=lambda target, block: block,
            judge=lambda target, total: ["ran"],
        ),
    ]
    result = evaluate(rules, [RELEASE])
    assert asked == []
    assert result.skipped == {"b": ("a",), "c": ("a",)}


def test_a_rule_stopped_only_by_failures_runs_past_a_skip_and_not_past_a_failure() -> None:
    def nothing(target: Target) -> Iterable[str]:
        raise Skip("nothing to check")

    def last(name: str, after: tuple[str, ...]) -> Check:
        return Check(
            name=name,
            kinds=Kind.RELEASE,
            after=after,
            only_failures_block=True,
            run=lambda target: [f"{name} ran"],
        )

    skipped = Check(name="skipped", kinds=Kind.RELEASE, run=nothing)
    rules = [skipped, _check("failed", "bad"), last("past_skip", ("skipped",))]
    rules.append(last("past_failure", ("skipped", "failed")))
    result = evaluate(rules, [RELEASE])
    assert result.errors == ["failed: bad on .", "past_skip ran"]
    assert result.skipped == {"skipped": ("nothing to check",), "past_failure": ("failed",)}


def test_the_registry_takes_a_fold_after_an_earlier_fold_on_its_scan_not_a_later_one() -> None:
    scan = _counting_scan([1], [])
    earlier, later = _sum_fold("a", scan, 0), _sum_fold("b", scan, 0, after=("a",))
    assert check_registry([earlier, later]) == (earlier, later)
    with pytest.raises(ValueError, match=r"'b' runs after \['a'\], which are not registered"):
        check_registry([later, earlier])


def _judging(
    name: str, scan: Scan[int], says: str, judged: list[str], after: tuple[str, ...] = ()
) -> Fold[int, int]:
    """A summing fold that records being judged, then passes, fails or skips as `says`."""

    def judge(target: Target, total: int) -> Iterable[str]:
        judged.append(name)
        if says == "skip":
            raise Skip("nothing to judge")
        return [f"{name}: total {total}"] if says == "fail" else []

    return replace(_sum_fold(name, scan, 0, after), judge=judge)


@pytest.mark.parametrize("says", ["pass", "fail"])
def test_a_fold_after_an_earlier_fold_on_its_scan_is_judged_only_once_that_one_passed(
    says: str,
) -> None:
    """Both measure in the one read. The earlier fold is judged first; the later one
    is judged only if it passed, and is skipped behind it otherwise, as behind any
    prerequisite."""
    reads: list[int] = []
    judged: list[str] = []
    scan = _counting_scan([1, 2], reads)
    rules = [
        _judging("a", scan, says, judged),
        _judging("b", scan, "fail", judged, after=("a",)),
    ]

    result = evaluate(rules, [RELEASE])

    assert reads == [1, 2]
    if says == "pass":
        assert judged == ["a", "b"]
        assert (result.errors, result.skipped) == (["b: total 3"], {})
    else:
        assert judged == ["a"]
        assert result.skipped["b"] == ("a",)
        assert result.errors == (["a: total 3"] if says == "fail" else [])


class _FormatTarget:
    """Just what a format-gated fold reads of a target: its format, the deviations its
    conversion records, and its label."""

    def __init__(self, format_version: str, deviations: dict[str, str]) -> None:
        self.store = SimpleNamespace(manifest=SimpleNamespace(format_version=format_version))
        self._deviations = deviations
        self.label = "release"

    def converted_deviations(self) -> dict[str, str]:
        return self._deviations


@pytest.mark.parametrize(
    ("format_version", "severity"),
    [("0.2.3", Severity.WARNING), ("0.3.0", Severity.WARNING), ("0.4.0", Severity.ERROR)],
)
def test_the_recorded_total_rule_is_an_error_from_0_4_0_and_a_warning_before(
    format_version: str, severity: Severity
) -> None:
    """`completion.recorded_total` owes its error to 0.4.0 on, a later cutoff than the other
    format-gated folds', because the published 0.3.0 records are stale (#545)."""
    from opengwasdb.validation.rules import completion

    rule = next(r for r in completion.RULES if r.name == "completion.recorded_total")
    rule = replace(rule, judge=lambda _target, _total: ["found"])
    (finding,) = rule.judged(_FormatTarget(format_version, {}), rule.zero)
    assert finding.severity is severity


@pytest.mark.parametrize(
    ("rule_name", "lowered"),
    [("associations.z_plausible", True), ("variant_table.assembly_gap", False)],
)
def test_a_format_gated_fold_lowers_on_a_recorded_deviation_only_where_it_says(
    rule_name: str, lowered: bool
) -> None:
    """One `FoldByFormat` owns both rules' severity: an error on a release the current
    builders write, a warning on an earlier one. A deviation the conversion recorded
    lowers #510's finding and never #410's."""
    from opengwasdb.validation.rules import variants, z_plausibility
    from opengwasdb.validation.rules.release import FoldByFormat

    rule = next(r for r in (*z_plausibility.RULES, *variants.RULES) if r.name == rule_name)
    assert isinstance(rule, FoldByFormat)
    rule = replace(rule, judge=lambda _target, _total: ["found"])

    def severity(format_version: str, deviations: dict[str, str]) -> Severity:
        (finding,) = rule.judged(_FormatTarget(format_version, deviations), rule.zero)
        return finding.severity

    assert severity("0.3.0", {}) is Severity.ERROR
    assert severity("0.2.1", {}) is Severity.WARNING
    recorded = severity("0.3.0", {rule_name: "converted"})
    assert recorded is (Severity.WARNING if lowered else Severity.ERROR)


# ── The run logs its phases (#308) ──────────────────────────────────────────


def test_the_untimed_rules_are_named_by_validate_constants() -> None:
    """The rule left without a phase is `validate`'s, named from its own constant.

    A copied string would let a rename pass silently and bring back a 0 s row for a rule
    whose work happened before the run (issue #308).
    """
    from opengwasdb.validation import run as validation_run
    from opengwasdb.validation.validate import MANIFEST_RULE

    assert MANIFEST_RULE in validation_run.untimed_rules()


def test_a_pass_that_runs_past_its_count_shows_the_overrun(
    dense_store_path, monkeypatch, caplog
) -> None:
    """The variant table's count is its sidecar's, so a longer table overruns it.

    The progress line has to keep saying `k/N` past `N` — that is how an operator sees
    the disagreement before `variant_table.rows` reports it — and the pass warns once.
    The count is the ALID sidecar's on 0.3.0 (#469).
    """
    from format_0_2_3 import count_one_row_fewer

    from opengwasdb.validation.rules import variants

    monkeypatch.setattr(variants, "_BLOCK_ROWS", 1)
    total = count_one_row_fewer(dense_store_path)  # the sidecar now claims one row fewer

    with caplog.at_level(logging.INFO, logger="opengwasdb.validation.run"):
        validate_store(dense_store_path)

    messages = [
        record.getMessage()
        for record in caplog.records
        if record.name == "opengwasdb.validation.run"
    ]
    pattern = re.compile(r"^scan variant_table on \.: \d+/\d+ ")
    lines = [message for message in messages if pattern.match(message)]
    counts = [line.split(": ", 1)[1].split()[0] for line in lines]
    assert counts == [f"{done}/{total}" for done in range(1, total + 2)], lines
    warnings = [message for message in messages if "more than its sidecar" in message]
    assert len(warnings) == 1, warnings
