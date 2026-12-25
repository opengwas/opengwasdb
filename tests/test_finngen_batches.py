"""FinnGen's association batches are exactly its per-row associations (#318).

The per-row reader is the reference, pinned case by case to a golden. Over the
`finngen_cases` that each read a path of their own, the columnar batches must
yield the same associations in the same order, every float bit for bit, drop
the same rows, name the same faults and count the same frequencies made absent;
a source the per-row reader refuses, they refuse.
"""

from __future__ import annotations

import gzip
import json
import math
import random
import struct
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import finngen_cases
import numpy as np
import pytest
from batch_fixtures import (
    Built,
    assert_identical,
    drop_reasons,
    fallbacks,
    paired_builds,
)
from finngen_cases import CASES, GOLDEN, _row
from liftover_fixtures import ALT_LIFTED_ROW, PRIMARY_LIFTED_ROW
from pandas_categories import infer_categories
from ssf_cases import implied_p

import opengwasdb.readers.columnar as columnar
import opengwasdb.readers.finngen as finngen
from opengwasdb.readers.finngen import FinnGenR13Reader
from opengwasdb.readers.interface import (
    AssociationBatch,
    ReaderAssociation,
    StreamTally,
)

# ── every FinnGen source ─────────────────────────────────────────────────────


def _generated(directory: Path) -> Path:
    """Six thousand rows of every ordinary kind: both orientations, both cases,
    indels, a missing effect, an unusable SE, a frequency made absent, many
    chromosomes. Plain text, and every row decided by its columns."""
    pick = random.Random(318)
    bases = "ACGTacgt"
    lines = [finngen_cases.HEADER]
    for i in range(6_000):
        ref, alt = pick.sample(bases, 2)
        if ref.upper() == alt.upper():
            alt = "T" if ref.upper() != "T" else "C"
        if i % 7 == 0:
            alt = ref + "".join(pick.choice("ACGT") for _ in range(pick.randint(1, 5)))
        if i % 11 == 0:
            ref, alt = alt, ref
        beta = "NA" if i % 97 == 0 else repr(pick.gauss(0, 0.3))
        se = "0" if i % 89 == 0 else repr(abs(pick.gauss(0.05, 0.02)) + 1e-6)
        af = "1" if i % 79 == 0 else ("-0.5" if i % 83 == 0 else repr(pick.random()))
        chrom = pick.choice(["1", "2", "7", "22", "23", "X"])
        row = finngen_cases._row(chrom, str(1_000 + 37 * i), ref, alt, beta, se, af)
        lines.append(_with_implied_p(row, beta, se))
    path = directory / "generated.tsv.gz"
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return path


def _with_implied_p(row: str, beta: str, se: str) -> str:
    """``row`` with the `pval` its beta and SE imply, so a build's check of beta/se
    against the source's p (#510, ADR 0069) finds them agreeing, as a real file's do."""
    cells = row.split("\t")
    cells[6] = implied_p(beta, se)
    return "\t".join(cells)


#: The FinnGen sources the identity is held over, by name: each `finngen_cases`
#: case, and a large generated one.
SOURCES: dict[str, Callable[[Path], Path]] = {
    **{f"case {case.name}": case.write for case in CASES},
    "generated": _generated,
}


# ── what each path yields ────────────────────────────────────────────────────


def _bits(value: float) -> str:
    return struct.pack(">d", value).hex()


def _strings(values: Sequence[object]) -> list[str]:
    """Each value, which must be a `str` itself (not a numpy string)."""
    assert all(type(value) is str for value in values)
    return [str(value) for value in values]


@dataclass(frozen=True)
class Read:
    """One path's answer for one source: its columns and its tally, or its refusal."""

    columns: dict[str, list[object]] | None
    tally: tuple[object, ...] | None
    refused: str | None = None


def _tally(tally: StreamTally) -> tuple[object, ...]:
    return (
        list(tally.faults.rows),
        tally.frequencies.made_absent,
        tally.indel_rows_kept_by_hm_code,
    )


def _rows(associations: list[ReaderAssociation]) -> dict[str, list[object]]:
    return {
        "chromosome": _strings([a.chromosome for a in associations]),
        "position": [a.position for a in associations],
        "ref": _strings([a.ref for a in associations]),
        "alt": _strings([a.alt for a in associations]),
        "z": [_bits(a.z) for a in associations],
        "se": [_bits(a.se) for a in associations],
        "eaf": [_bits(math.nan if a.eaf is None else a.eaf) for a in associations],
        "imputation_score": [
            _bits(math.nan if a.imputation_score.value is None else a.imputation_score.value)
            for a in associations
        ],
        "imputation_status": [a.imputation_score.status for a in associations],
        "declared": [a.declared for a in associations],
        "n": [_bits(math.nan if a.n is None else a.n) for a in associations],
    }


def _columns(batches: list[AssociationBatch]) -> dict[str, list[object]]:
    def joined(name: str) -> list[object]:
        return [value for batch in batches for value in getattr(batch, name)]

    for batch in batches:
        assert len(batch), "a batch holds at least one association"
        for name in ("z", "se", "eaf", "imputation_score"):
            assert getattr(batch, name).dtype == np.float64, name
    return {
        "chromosome": _strings(joined("chromosome")),
        "position": [int(p) for p in joined("position")],
        "ref": _strings(joined("ref")),
        "alt": _strings(joined("alt")),
        **{name: [_bits(float(v)) for v in joined(name)] for name in
           ("z", "se", "eaf", "imputation_score")},
        "imputation_status": joined("imputation_status"),
        # Each row's own declaration, where the batch says one (#517).
        "declared": [
            value for batch in batches
            for value in ([None] * len(batch) if batch.declared is None else batch.declared)
        ],
        # Each row's own N (ADR 0117); a batch that holds none reads as every row missing.
        "n": [
            _bits(float(value)) for batch in batches
            for value in (np.full(len(batch), np.nan) if batch.n is None else batch.n)
        ],
    }


def _per_row(path: Path) -> Read:
    tally = StreamTally()
    try:
        associations = list(FinnGenR13Reader(path).stream_associations(tally))
    except Exception as refused:
        return Read(None, None, type(refused).__name__)
    return Read(_rows(associations), _tally(tally))


def _batched(path: Path) -> Read:
    tally = StreamTally()
    try:
        batches = list(FinnGenR13Reader(path).stream_association_batches(tally))
    except Exception as refused:
        return Read(None, None, type(refused).__name__)
    return Read(_columns(batches), _tally(tally))


# ── the cases hold, and the per-row reader is the one it was ─────────────────


def test_each_case_holds_what_it_is_named_for(tmp_path: Path) -> None:
    for case in CASES:
        tally = StreamTally()
        try:
            associations = list(FinnGenR13Reader(case.write(tmp_path)).stream_associations(tally))
        except Exception:
            assert case.refuses, case.name
            continue
        assert not case.refuses, case.name
        assert case.holds(case.text, associations, tally), case.name


def test_the_golden_names_every_case() -> None:
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    assert sorted(golden) == sorted(case.name for case in CASES)
    assert sum(len(entry.get("associations", ())) for entry in golden.values()) > 150


def test_the_per_row_reader_reads_each_case_as_it_did_before_the_batches(
    tmp_path: Path,
) -> None:
    goldens = json.loads(GOLDEN.read_text(encoding="utf-8"))
    for case in CASES:
        golden = goldens[case.name]
        observed = finngen_cases.per_row(case.write(tmp_path))
        if "refused" in golden:
            assert observed["refused"].split(":")[0] == golden["refused"].split(":")[0], case.name
            continue
        assert observed == golden, case.name


# ── the batches are the associations ─────────────────────────────────────────

#: The cases whose identity reads a path no other case does, one byte a block so a
#: line is split across blocks; the generated source in 4 KiB blocks, about
#: 200 of them, each parsed as columns with a line carried over; and every source
#: with pandas inferring each category's type, as pandas 3.1 does (`pandas_categories`).
READS = [
    pytest.param("case empty", 1, False, id="case empty-1B"),
    pytest.param("case huge-position", 1, False, id="case huge-position-1B"),
    pytest.param("case no-trailing-newline", 1, False, id="case no-trailing-newline-1B"),
    pytest.param("generated", 1 << 12, False, id="generated-4KiB"),
] + [
    pytest.param(source, None, True, id=f"{source}-pandas-3.1-categories")
    for source in SOURCES
]


@pytest.mark.parametrize(("source", "block", "infer"), READS)
def test_the_batches_are_the_per_row_associations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str, block: int | None,
    infer: bool,
) -> None:
    if block is not None:
        monkeypatch.setattr(columnar, "BLOCK_BYTES", block)
    asked = infer_categories(monkeypatch) if infer else []
    path = SOURCES[source](tmp_path)
    per_row, batched = _per_row(path), _batched(path)
    assert per_row == batched
    assert asked == [], "a block read a column as pandas' category, whose type pandas infers"


_CASES = {case.name: case for case in CASES}


def _fallbacks(caplog: pytest.LogCaptureFixture) -> list[str]:
    return fallbacks(caplog, finngen)


def _with_a_quote(directory: Path, *, last: bool) -> tuple[Path, int]:
    """The generated source with a quoted gene in a line far past the first
    4 KiB block, or in its last line, left unterminated; and that quote's byte."""
    with gzip.open(_generated(directory), "rt", encoding="utf-8") as fh:
        lines = fh.read().splitlines()
    at = len(lines) - 1 if last else 3_000
    lines[at] = lines[at].replace("GENE", '"GE NE"')
    text = "\n".join(lines) + ("" if last else "\n")
    path = directory / f"quoted-{'last' if last else 'later'}.tsv"
    path.write_text(text, encoding="utf-8")
    return path, text.encode().find(b'"')


@pytest.mark.parametrize("last", [True], ids=["unterminated-tail"])
def test_a_fallback_names_its_true_byte_past_the_first_block(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, last: bool
) -> None:
    path, byte = _with_a_quote(tmp_path, last=last)
    assert byte > 4 * (1 << 12), "the quote must lie past the first blocks"
    monkeypatch.setattr(columnar, "BLOCK_BYTES", 1 << 12)
    with caplog.at_level("WARNING", logger=finngen.__name__):
        assert _batched(path) == _per_row(path)
    first, extent = _fallbacks(caplog)
    assert first == (
        f"FinnGen source {path}: read row by row from byte {byte} on, since it holds a quote"
    )
    assert extent.startswith(f"FinnGen source {path}: ")


# ── through a Dense build's Pass 2 ───────────────────────────────────────────


def _off_primary(directory: Path) -> Path:
    """A source declared hg19 whose first row the alt-target chain lifts onto
    an alt contig, which the Store does not hold (#376), and its second onto a
    primary one."""
    path = directory / "off-primary.tsv"
    rows = [_row(c, str(p), r, a) for c, p, r, a, _alid in (ALT_LIFTED_ROW, PRIMARY_LIFTED_ROW)]
    path.write_text("\n".join([finngen_cases.HEADER, *rows]) + "\n", encoding="utf-8")
    return path


#: What a Dense build reads, and the assembly its manifest declares: three
#: sources that between them meet every reason a FinnGen row is dropped for,
#: and one declared hg19 whose lift puts a row off the primary assembly. The
#: other cases differ only in how a row is read, which the identity tests
#: above hold.
_BUILDS: dict[str, tuple[Callable[[Path], Path], str]] = {
    "empty-cells": (_CASES["empty-cells"].write, "hg38"),
    "alleles": (_CASES["alleles"].write, "hg38"),
    "beta": (_CASES["beta"].write, "hg38"),
    "off-primary": (_off_primary, "hg19"),
}


@pytest.fixture(scope="module")
def builds(tmp_path_factory: pytest.TempPathFactory) -> dict[str, tuple[Built, Built]]:
    return paired_builds(
        tmp_path_factory.mktemp("builds"), _BUILDS, reader=FinnGenR13Reader, module=finngen,
        capability=finngen.FINNGEN_R13_CAPABILITY,
    )


@pytest.mark.parametrize("name", list(_BUILDS))
def test_pass2_reads_finngen_batches_as_it_reads_its_associations(
    builds: dict[str, tuple[Built, Built]], name: str
) -> None:
    assert_identical(*builds[name])


def test_the_builds_meet_every_drop_reason(builds: dict[str, tuple[Built, Built]]) -> None:
    """What the builds compare includes a row dropped for each reason a FinnGen
    row can be, a lift onto an alt contig among them."""
    assert drop_reasons(builds) >= {
        "allele_invalid", "chromosome_missing", "se_unusable", "effect_missing", "z_nonfinite",
        "duplicate_collapsed", "duplicate_conflicting", "lift_off_primary",
    }
