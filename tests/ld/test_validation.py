"""The validation rules beyond the contract (ld-store §12; ogld#4): the ways a rule names, read in
small windows and on threads, on write, on damage, and through the CLI.

The contract (tests/ld/contract/test_store.py) breaks each rule once at the default window, which
reads the Test Store's arrays in one piece. Here a breaker straddles a window edge, so a rule's
state must carry across windows.
"""

from __future__ import annotations

import importlib
import json
import multiprocessing
import re
import shutil
import sys
import tracemalloc
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
import zarr
from ogquery.ld.format import InputError
from ogquery.ld.store import StoreReader, Variants
from store_copies import (
    FLOOR,
    R_SCALE,
    TEST_STORE,
    copy_store,
    sourced,
    writer_for_test_store,
)

import opengwasdb.ld
import opengwasdb.ld.format as fmt
from opengwasdb.ld import cli
from opengwasdb.ld.format import REQUIRED_KEYS, VALIDATION_RULES
from opengwasdb.ld.store import StoreWriter, validation
from opengwasdb.ld.store.validation import ValidationFailed, validate_group

#: The Partner Rows' ten rules (ld-store §12; partner-rows §10): the component's, and the provenance
#: key that describes its threshold.
PARTNER_RULES = [
    rule
    for rule in VALIDATION_RULES
    if rule.startswith("partners.") or rule == "provenance.partner_threshold"
]
#: The eight of them that read frames (the other two read none).
PARTNER_FRAME_RULES = [
    rule for rule in PARTNER_RULES if rule.startswith("partners.") and rule != "partners.files"
]


#: Every rule one pass over each chromosome's Near Band, Far Pairs and Partner Rows feeds
#: (ld-store §12), read from the registry.
SCANNED = list(validation._SCANNED)


@cache
def contract() -> ModuleType:
    """The contract's module. It imports its siblings, so their directory goes first."""
    directory = str(Path(__file__).resolve().parent / "contract")
    if directory not in sys.path:
        sys.path.insert(0, directory)
    return importlib.import_module("test_store")


def breakers() -> dict[str, Callable[[Path], None]]:
    """The contract's breakers, one per rule."""
    found: dict[str, Callable[[Path], None]] = contract().BREAKERS
    return found


@pytest.fixture
def small_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    # chr22's Near Band is 17 windows of 4,096 codes; chr22's variants are 6 windows of 100 rows.
    # Four frames a block, so chr22's 37 frames are ten blocks of the Partner Rows.
    monkeypatch.setattr(validation, "_WINDOW", 4096)
    monkeypatch.setattr(validation, "_ROWS", 100)
    monkeypatch.setattr(validation, "_FRAMES_PER_BLOCK", 4)


def findings(
    store: Path, rules: list[str], threads: int = 1
) -> dict[str, list[opengwasdb.ld.Finding]]:
    root = zarr.open_group(store, mode="r")
    return validate_group(root, root.attrs["ld_store"], rules, threads=threads)


def test_every_required_key_has_a_type_to_check() -> None:
    assert set(REQUIRED_KEYS) <= set(validation._SCHEMA)
    assert set(VALIDATION_RULES) == set(validation._RULES) | set(validation._SCANNED)
    assert not set(validation._RULES) & set(validation._SCANNED)


@pytest.mark.usefixtures("small_windows")
def test_rows_out_of_order_across_a_window_edge_are_found(tmp_path: Path) -> None:
    # chr22 starts at row 468, so with windows of 100 rows, 567 and 568 sit in two windows.
    copy = copy_store(tmp_path / "store")
    position = zarr.open_array(copy / "variants" / "position", mode="r+")
    before, after = int(position[567]), int(position[568])
    assert before < after, "the two rows must hold distinct positions to swap"
    position[567:569] = np.array([after, before], dtype=np.int32)
    (found,) = findings(copy, ["variants.order"])["variants.order"]
    assert found.message == "out of order at 568"


def edit_doc(node: str, edit: Callable[[dict[str, Any]], object]) -> Callable[[Path], None]:
    """An edit of the metadata document of `node` ("" for the root) of a copy."""

    def change(store: Path) -> None:
        meta = store / node / "zarr.json"
        doc = json.loads(meta.read_text())
        edit(doc)
        meta.write_text(json.dumps(doc))

    return change


def edit_ld_store(edit: Callable[[dict[str, Any]], object]) -> Callable[[Path], None]:
    return edit_doc("", lambda doc: edit(doc["attributes"]["ld_store"]))


def edit_ranges(edit: Callable[[list[dict[str, Any]]], object]) -> Callable[[Path], None]:
    return edit_doc("variants", lambda doc: edit(doc["attributes"]["chromosomes"]))


def write_array(path: str, at: slice, value: Any) -> Callable[[Path], None]:
    def change(store: Path) -> None:
        zarr.open_array(store / path, mode="r+")[at] = value

    return change


#: One edit per way a rule says a store breaks it, and what that rule's finding then says.
WAYS: dict[str, tuple[str, Callable[[Path], None], str]] = {
    "a null where none is allowed": (
        "provenance.complete",
        edit_ld_store(lambda p: p.update(reference_assembly=None)),
        "allows nowhere",
    ),
    "a null allowed only for an import": (
        "provenance.complete",
        edit_ld_store(lambda p: p["panel"].update(samples_sha256=None)),
        "only for an ld_matrix source",
    ),
    "near_bp of 2 Mb": (
        "provenance.distances",
        edit_ld_store(lambda p: p.update(near_bp=2_000_000)),
        "2,000,000, not 3,000,000",
    ),
    "near_bp that is text": (
        "provenance.distances",
        edit_ld_store(lambda p: p.update(near_bp="3 Mb")),
        "cannot be checked: provenance near_bp is '3 Mb', not an integer",
    ),
    "k_min above k": (
        "provenance.threshold",
        edit_ld_store(lambda p: p["adjustment"].update(k_min=11)),
        "k_min ≤ k ≤ k_target",
    ),
    "a k = 10 build with no PC File": (
        "provenance.threshold",
        edit_ld_store(lambda p: p["adjustment"].update(pc_file=None, k_min=None)),
        "is unadjusted, k = k_target = 0",
    ),
    "covariates that are not a list": (
        "provenance.threshold",
        edit_ld_store(lambda p: p["adjustment"].update(covariates="PC1")),
        "cannot be checked: adjustment.covariates is not a list",
    ),
    "nine covariates for k = 10": (
        "provenance.threshold",
        edit_ld_store(lambda p: p["adjustment"]["covariates"].pop()),
        "k is 10, but 9 covariates are named",
    ),
    "another q": (
        "provenance.threshold",
        edit_ld_store(lambda p: p.update(t_far_q=20.0)),
        "20.0, not 20.84",
    ),
    "n − k − 1 not above q": (
        "provenance.threshold",
        edit_ld_store(lambda p: p["panel"].update(n=31)),
        "must exceed q",
    ),
    "a floor one too low": (
        "provenance.threshold",
        edit_ld_store(lambda p: p.update(far_code_floor=FLOOR - 1)),
        f"{FLOOR - 1}, but t_far 0.027421052631578947 at × {R_SCALE} gives {FLOOR}",
    ),
    "chromosomes out of order": (
        "variants.chromosomes",
        edit_ranges(lambda ranges: ranges.reverse()),
        "chromosome 21 is out of chromosome order",
    ),
    "a position of 0": (
        "variants.identity",
        write_array("variants/position", slice(9, 10), 0),
        "at 9",
    ),
    "a1_frequency stored as float64": (
        "envelope.arrays",
        edit_doc("variants/a1_frequency", lambda doc: doc.update(data_type="float64")),
        "its dtype is float64, not float32",
    ),
    "n_variants one short of the variant table": (
        "envelope.arrays",
        edit_ld_store(lambda p: p.update(n_variants=1055)),
        "provenance records 1,055, but variants/ holds 1,056 rows",
    ),
    "an empty scan entry": (
        "provenance.complete",
        edit_ld_store(lambda p: p["adjustment"]["pc_check"].update(scan=[{}])),
        "missing",
    ),
    "no near_100kb_change quantiles": (
        "provenance.complete",
        edit_ld_store(lambda p: p["pc_diagnostic"].update(near_100kb_change={})),
        "missing",
    ),
    "a measured rate null though pairs were measured": (
        "provenance.complete",
        edit_ld_store(lambda p: p["pc_diagnostic"].update(rate_r2_ge_0_01_adjusted=None)),
        "null, which ld-store §7 allows only when pc_diagnostic.pairs.n_pairs is 0",
    ),
    "a measured rate though no pair was measured": (
        "provenance.complete",
        edit_ld_store(lambda p: p["pc_diagnostic"]["pairs"].update(n_pairs=0)),
        "but pc_diagnostic.pairs.n_pairs is 0, so nothing was measured",
    ),
    "a missing indptr": (
        "envelope.arrays",
        lambda store: shutil.rmtree(store / "near" / "22" / "indptr"),
        "missing",
    ),
    "a partner group with no frames array": (
        "partners.files",
        lambda store: shutil.rmtree(store / "partners" / "22" / "frames"),
        "missing (partner-rows §5.1)",
    ),
    "a partner frames array of another dtype": (
        "partners.files",
        edit_doc("partners/22/frames", lambda doc: doc.update(data_type="int8")),
        "its dtype is int8, not uint8",
    ),
    "a partner frames array of another length": (
        "partners.files",
        lambda store: zarr.open_group(store / "partners" / "22", mode="r+").attrs.update(
            frames_bytes=44_700
        ),
        "its shape is (44656,), not (44,700,), the frames' bytes",
    ),
    "offsets that do not start at 0": (
        "partners.files",
        write_array("partners/22/frames_idx", slice(0, 1), 1),
        "starts at 1, not 0",
    ),
    "offsets that do not ascend": (
        "partners.files",
        lambda store: write_array(
            "partners/22/frames_idx",
            slice(3, 4),
            int(zarr.open_array(store / "partners" / "22" / "frames_idx", mode="r")[2]),
        )(store),
        "does not ascend strictly at offset(s) 3",
    ),
    "a frames chunk file the store lost": (
        "partners.files",
        lambda store: (store / "partners" / "22" / "frames" / "c" / "0").unlink(),
        "cannot be read: FileNotFoundError",
    ),
    "an autosome store with a ploidy record": (
        "provenance.ploidy",
        edit_ld_store(lambda p: p["variant_filters"].update(ploidy={"chromosomes": ["X"]})),
        "holds the autosomes only, so it records no ploidy",
    ),
    "a format version this ogld does not read": (
        "provenance.encoding",
        edit_ld_store(lambda p: p.update(format_version="0.4.0")),
        "'0.4.0': this opengwasdb.ld reads 0.1.0 and 0.2.0 and 0.3.0 only",
    ),
    "a CPRA store that records no form": (
        "provenance.cpra_normal_form",
        edit_ld_store(lambda p: p.update(format_version="0.3.0")),
        "must be an object of exactly",
    ),
}


@pytest.mark.parametrize("way", list(WAYS))
def test_each_way_to_break_a_rule_is_named(way: str, tmp_path: Path) -> None:
    rule, edit, says = WAYS[way]
    assert not findings(TEST_STORE, [rule])[rule], "the Test Store passes the rule"
    copy = copy_store(tmp_path / "store")
    edit(copy)
    found = findings(copy, [rule])[rule]
    assert any(says in f.message for f in found), found


def corrupt(store: Path, path: str) -> None:
    """Flip bytes inside the first chunk's zstd frame of the array at `path`."""
    shard = store / path / "c" / "0"
    data = bytearray(shard.read_bytes())
    data[20:60] = bytes(b ^ 0xFF for b in data[20:60])
    shard.write_bytes(bytes(data))


@pytest.mark.parametrize(
    ("path", "needs", "said"),
    [
        (
            "far/22/partner",
            ["far.rows", "far.distance", "partners.far"],
            "cannot be read: ValueError",
        ),
    ],
)
def test_a_corrupt_chunk_is_a_finding_of_each_rule_that_reads_it(
    tmp_path: Path, path: str, needs: list[str], said: str
) -> None:
    copy = copy_store(tmp_path / "store")
    corrupt(copy, path)
    found = opengwasdb.ld.validate(copy)
    for rule in needs:
        assert any(f.where == path and f.message.startswith(said) for f in found[rule]), (
            rule,
            found[rule],
        )
    assert not found["provenance.complete"], "a rule that reads no array still passes"


@pytest.mark.parametrize(
    ("node", "needs"),
    [("near/22/r", ["envelope.arrays", "envelope.fill", "near.codes", "partners.near"])],
)
def test_a_corrupt_metadata_document_is_a_finding_not_a_crash(
    tmp_path: Path, node: str, needs: list[str]
) -> None:
    copy = copy_store(tmp_path / "store")
    (copy / node / "zarr.json").write_text("{ not json")
    found = opengwasdb.ld.validate(copy)
    for rule in needs:
        assert any(
            f.where == node and f.message.startswith("cannot be read: JSONDecodeError")
            for f in found[rule]
        ), (rule, found[rule])
    assert not found["provenance.complete"], "a rule that reads no array still passes"


# ------------------------------------------------------------------ what validation costs


def test_a_block_is_planned_only_once_a_finished_one_is_handed_back() -> None:
    # ld-store §12: a pass holds its threads' blocks at once, and no more. `_plans` decodes a block
    # before it is submitted, so the next plan must not be made while the queue is full: what the
    # pass holds then is its threads' blocks, plus the one frame the planner keeps for the next.
    produced = 0
    taken = 0
    peak = 0

    def blocks() -> Iterator[int]:
        nonlocal produced, peak
        for number in range(50):
            produced += 1
            peak = max(peak, produced - taken)
            yield number

    for value in validation._in_order(lambda n: n, blocks(), 4):
        assert value == taken, (value, taken)  # the items' order, whatever the threads
        taken += 1
    assert taken == 50
    assert peak <= 4, f"{peak} blocks were held at once on 4 threads"


def test_validation_needs_a_thread() -> None:
    with pytest.raises(ValueError, match="needs at least one thread, not 0"):
        findings(TEST_STORE, SCANNED, threads=0)


@pytest.mark.parametrize(
    ("path", "needs"),
    [("far/22/indptr", ["far.distance", "far.threshold", "partners.far"])],
)
def test_an_indptr_that_ends_past_its_array_is_a_finding_not_a_crash(
    tmp_path: Path, path: str, needs: list[str]
) -> None:
    copy = copy_store(tmp_path / "store")
    write_array(path, slice(-1, None), 10**9)(copy)
    tracemalloc.start()
    try:
        found = opengwasdb.ld.validate(copy)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    for rule in needs:
        assert any(
            "cannot be checked" in f.message and "fewer than its indptr" in f.message
            for f in found[rule]
        ), (rule, found[rule])
    # What a block holds follows what was read, not the 10⁹ elements indptr claims.
    assert peak < 64 << 20, f"validation held {peak:,} bytes"


def test_a_zarr_v2_hierarchy_fails_envelope_arrays(tmp_path: Path) -> None:
    zarr.open_group(tmp_path / "v2", mode="w", zarr_format=2)
    found = opengwasdb.ld.validate(tmp_path / "v2")
    assert found["envelope.arrays"][0].message == "the hierarchy is Zarr v2, not v3 (ld-store §1)"


def test_ogld_validate_exits_1_naming_the_rule_a_store_breaks(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    copy = copy_store(tmp_path / "store")
    breakers()["partners.symmetric"](copy)
    assert cli.main(["validate", "--threads", "4", str(copy)]) == 1
    out = capsys.readouterr().out
    assert "FAIL partners.symmetric" in out
    assert "ok   far.rows" in out
    assert cli.main(["info", str(tmp_path / "nothing")]) == 2
    for threads in ("0", "x"):
        with pytest.raises(SystemExit) as refused:
            cli.main(["validate", "--threads", threads, str(copy)])
        assert refused.value.code == 2
        said = capsys.readouterr().err
        assert "Invalid value for '--threads'" in said


# ------------------------------------------------------------------ on write


def four_rows(tmp_path: Path, name: str, frequency: float | None = None) -> StoreWriter:
    """A writer over the Test Store's first four variants, chr21, each within 3 Mb of the rest,
    with their r written below the far code floor, so an empty Proxy Index. `frequency`, when
    given, replaces every A1 frequency."""
    variants = StoreReader.open(TEST_STORE).variants(np.arange(4))
    assert set(variants.chrom) == {"21"}, "the four rows must share a chromosome"
    assert np.ptp(variants.position) <= 3_000_000, "and all lie within near_bp"
    if frequency is not None:
        v = variants
        variants = Variants(v.chrom, v.position, v.alid, v.a1, v.a2, np.full(4, frequency))
    writer = writer_for_test_store(tmp_path / name, variants)
    r = np.full((4, 4), np.nan)
    r[np.triu_indices(4, k=1)] = np.array([10, -20, 30, 40, -50, 60]) / R_SCALE
    writer.write(writer.cut(0, r))
    return writer


def test_finish_refuses_a_store_that_breaks_a_rule_and_leaves_it_unreadable(
    tmp_path: Path,
) -> None:
    # The store derives t_far itself (ogld#17), so a rule is broken here through what the
    # producer supplies: an A1 frequency of 1, which no variant of an LD Store has.
    with pytest.raises(ValidationFailed, match=r"variants\.frequency") as failed:
        four_rows(tmp_path, "bad", frequency=1.0).finish(sourced())
    assert [rule for rule, found in failed.value.findings.items() if found] == [
        "variants.frequency"
    ]
    with pytest.raises(InputError, match="provenance"):
        StoreReader.open(tmp_path / "bad")


def raise_validation_failed(findings: dict[str, list[validation.Finding]]) -> None:
    """A spawned worker's failure: what `StoreWriter.finish` raises on a chromosome's process."""
    raise ValidationFailed(findings)


def test_validation_failed_reaches_the_parent_of_a_spawned_worker_whole() -> None:
    # A conversion writes each chromosome on a spawned process (#532). Its refusal is pickled
    # there and unpickled in the parent: its findings, and so the rule and where, must arrive.
    findings = {
        "near.rows": [validation.Finding("near.rows", "near/4 row 7", "a code past its row")],
        "variants.order": [],
    }
    spawn = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(1, mp_context=spawn) as pool:
        arrived = pool.submit(raise_validation_failed, findings).exception()
    # Unpicklable, it broke the pool instead (`BrokenProcessPool`), and the rule was lost.
    assert isinstance(arrived, ValidationFailed), repr(arrived)
    assert arrived.findings == findings
    assert str(arrived) == str(ValidationFailed(findings))
    assert "near.rows at near/4 row 7: a code past its row" in str(arrived)


def test_finish_refuses_a_provenance_json_cannot_hold(tmp_path: Path) -> None:
    dropped = {"zero_variance": np.int64(0), "duplicate_reversed_indel": 0}
    writer = four_rows(tmp_path, "numpy")
    with pytest.raises(ValueError, match="plain JSON"):
        writer.finish(sourced(variants_dropped=dropped))
    assert "ld_store" not in zarr.open_group(tmp_path / "numpy", mode="r").attrs


# ------------------------------------------------------------------ the Partner Rows' damage


def test_damaged_frames_are_named_with_the_chromosome_and_the_frame(tmp_path: Path) -> None:
    # partner-rows §5.4: a frame is never read as a short row, and a finding names the chromosome
    # and the frame, so a reader knows which byte range to fetch again or refuse. This frame's
    # checksum is valid: only decoding it finds its first partner below row 0.
    assert not findings(TEST_STORE, ["partners.frames"])["partners.frames"]
    copy = copy_store(tmp_path / "store")
    contract().a_frame_with_a_delta_below_row_0(copy)
    found = findings(copy, ["partners.frames"])["partners.frames"]
    assert found
    assert any("frame 2 of chromosome 22" in f.message for f in found), found
    assert all(f.where == "partners/22/frames" for f in found), found


# ------------------------------------------------------------------ the scales and the versions


def entries_held(monkeypatch: pytest.MonkeyPatch, budget: int) -> list[int]:
    """The entries of every block the pass builds, with the Partner Rows' budget at `budget`."""
    monkeypatch.setattr(validation, "_PARTNER_ENTRIES", budget)
    monkeypatch.setattr(validation, "_FRAMES_PER_BLOCK", 1 << 16)
    held: list[int] = []
    build = validation._entries

    def counting(frames: list[validation._Decoded], per_frame: int) -> validation._Span:
        span = build(frames, per_frame)
        held.append(len(span))
        return span

    monkeypatch.setattr(validation, "_entries", counting)
    return held


def test_a_block_the_partner_rows_join_holds_a_budget_of_entries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # ld-store §12: a block the Partner Rows join is bounded by its entries, not its rows, because a
    # later row holds an entry for every earlier partner within far_bp. chr22's 24,020 entries at
    # 4,096 a block are several blocks, and no block holds more than the budget.
    held = entries_held(monkeypatch, 4096)
    group = zarr.open_group(TEST_STORE, mode="r")
    found = validate_group(group, group.attrs["ld_store"], PARTNER_FRAME_RULES)
    assert not any(found.values()), found
    assert len(held) > 3, f"the budget must split the chromosome: {held}"
    assert max(held) <= 4096, held


def test_a_crash_s_temporary_group_is_named_and_refused(tmp_path: Path) -> None:
    # A writer builds a chromosome's group under `partners/.<chrom>.tmp-*` and publishes it with
    # one rename (partner-rows §5.1), so a dot-prefixed entry is a group a crash left behind: it
    # is named, and the store is refused rather than read as whole beside it.
    copy = copy_store(tmp_path / "store")
    contract().a_temporary_group_a_crash_left(copy)
    (found,) = findings(copy, ["partners.files"])["partners.files"]
    assert found.where == "partners/.22.tmp-crashed", found
    assert "left behind" in found.message


def test_a_0_2_0_store_with_no_partner_rows_fails_its_ten_rules(tmp_path: Path) -> None:
    # ld-store §13: a 0.2.0 store without the component is not one, so `partners.files` names the
    # missing node, then each chromosome's group, and every rule that needs a frame says it cannot
    # be checked (partner-rows §5.1: `partners/` is a node of the store's one hierarchy).
    later = copy_store(tmp_path / "later")
    shutil.rmtree(later / "partners")
    found = findings(later, VALIDATION_RULES)
    assert [f.where for f in found["partners.files"]] == ["partners", "partners/21", "partners/22"]
    assert "is not a group of the store's hierarchy" in found["partners.files"][0].message
    assert all(
        f.message == "missing: every chromosome of the Variant Set has one (partner-rows §5.1)"
        for f in found["partners.files"][1:]
    )
    for rule in PARTNER_FRAME_RULES:
        assert found[rule], rule
        assert all(f.message.startswith("cannot be checked") for f in found[rule]), rule
    assert not found["provenance.partner_threshold"], "its keys are still there"


# ------------------------------------------------------------------

# The spec's tables and the code's constants say the same thing.
#
# `docs/spec/ld-store.md` is the authority. `opengwasdb.ld.format` carries its provenance keys (§7)
# and validation rules (§12) as data, and these tests read both tables out of the spec, so
# a rule added to one and not the other fails here instead of drifting.


SPEC = Path(__file__).resolve().parents[2] / "docs" / "spec" / "ld-store.md"


def section(number: int) -> str:
    text = SPEC.read_text(encoding="utf-8")
    match = re.search(rf"^## {number}\. .*?(?=^## {number + 1}\. )", text, re.M | re.S)
    assert match, f"ld-store §{number} not found"
    return match.group(0)


def first_column(text: str) -> list[str]:
    """The backticked name opening each row of the section's tables."""
    return re.findall(r"^\| `([^`]+)` \|", text, re.M)


def test_the_provenance_keys_are_spec_section_7_s() -> None:
    keys = first_column(section(7))
    assert len(keys) > 30, "the §7 table must have been read for this to mean anything"
    assert tuple(keys) == fmt.REQUIRED_KEYS


def test_the_validation_rules_are_spec_section_12_s_in_order() -> None:
    rules = first_column(section(12))
    assert len(rules) > 10, "the §12 table must have been read for this to mean anything"
    assert tuple(rules) == fmt.VALIDATION_RULES
