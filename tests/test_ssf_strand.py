"""A harmonised GWAS-SSF file's SNVs are read on GRCh38's forward strand (ADR 0127).

EBI's harmoniser lifts from GRCh37 without the strand its chain gives. Where the two
assemblies run in opposite directions an ordinary SNV still comes out right, because its
alleles fit GRCh38 only once complemented, and `hm_code` 12 or 13 says it was. An A/T or
C/G SNV there comes out with its effect on the other allele, and no code says so.

The file below lies in two real places: GRCh38 1:145,601,946-146,073,499, one of the
stretches GRCh37 reaches on the reverse strand, and 1:1,000,000 on, which is not one.
"""

from __future__ import annotations

import gzip
import random
import subprocess
import sys
from collections.abc import Iterable
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pytest

import opengwasdb.readers.ssf_strand as ssf_strand
import opengwasdb.variants.strand_turns as strand_turns
import opengwasdb.variants.turned_frequencies as turned_frequencies
from opengwasdb.readers.gwas_ssf import GwasSsfReader
from opengwasdb.readers.interface import StreamTally
from tests.ssf_cases import MAIN, row, text

TURNED, PLAIN = 145_700_000, 1_000_000
#: Where one turned stretch starts, and the end of the one 2,222 bp before it.
NEXT, BEFORE_NEXT = 13_170_722, 13_168_500
#: In a stretch a lift can reach on either strand, and where a turned one starts beside one.
EITHER, BESIDE_EITHER = 13_250_000, 145_301_404
OWN = [*MAIN, "hm_other_allele", "hm_effect_allele"]
SOURCED = [*MAIN, "frequency_source"]
#: What a row says when its effect stands, when it is on the other allele, or when it is not read.
KEPT, SWAPPED, DROPPED = "A", "T", None

Rows = list[list[str]]


def _ordinary(start: int, codes: Iterable[str], step: int = 100) -> Rows:
    return [row(pos=str(start + 1 + step * i), hm=code) for i, code in enumerate(codes)]


def _palindrome(start: int, code: str) -> list[str]:
    """An A/T SNV half way along ten neighbours, its effect on `A`."""
    return row(pos=str(start + 450), effect="A", other="T", hm=code)


def _write(tmp_path: Path, header: list[str], rows: Rows) -> Path:
    path = tmp_path / "GCST.h.tsv.gz"
    padded = [cells + ["NA"] * (len(header) - len(cells)) for cells in rows]
    path.write_bytes(gzip.compress(text(header, padded, newline="\r\n").encode()))
    return path


def _effects(path: Path) -> list[dict[int, tuple[str, str]]]:
    """Each read path's ``(other, effect)`` by position; the four must agree."""
    reader = GwasSsfReader(path)
    batches = {
        int(position): (str(ref), str(alt))
        for batch in reader.stream_association_batches()
        for position, ref, alt in zip(batch.position, batch.ref, batch.alt, strict=True)
    }
    return [
        batches,
        {a.position: (a.ref, a.alt) for a in reader.stream_associations()},
        {v.position: (v.ref, v.alt) for v in reader.stream_variants()},
        {m.position: (m.ref, m.alt) for m in reader.stream_metrics()},
    ]


def _effect_at(path: Path, position: int) -> str | None:
    reads = _effects(path)
    assert all(read == reads[0] for read in reads), "the read paths disagree"
    alleles = reads[0].get(position)
    return None if alleles is None else alleles[1]


#: A file lifted without its strand: twenty and more ordinary SNVs of a turned stretch, far
#: from the row asked about, were complemented.
_LIFTED = _ordinary(TURNED + 200_000, ["12", "13"] * 12)
_NOT_LIFTED = _ordinary(TURNED + 200_000, ["10", "11"] * 12)
_ACROSS = _ordinary(BEFORE_NEXT - 600, ["12"] * 10, step=50)
_EITHER_SIDE = _ordinary(BESIDE_EITHER - 700, ["10"] * 10, step=50)

CASES = [
    # In a turned stretch the neighbours say the strand, whatever the harmoniser assumed.
    ("neighbours reverse", MAIN, TURNED, "5", ["12", "13"] * 5, [], SWAPPED),
    ("neighbours reverse, effect flipped", MAIN, TURNED, "6", ["12"] * 10, [], SWAPPED),
    ("neighbours reverse, so said", MAIN, TURNED, "7", ["12"] * 10, [], KEPT),
    ("neighbours forward", MAIN, TURNED, "5", ["10", "11"] * 5, [], KEPT),
    ("neighbours forward, not so said", MAIN, TURNED, "8", ["10"] * 10, [], SWAPPED),
    ("neighbours reverse, unknown", MAIN, TURNED, "9", ["12"] * 10, [], SWAPPED),
    ("neighbours forward, unknown", MAIN, TURNED, "17", ["10"] * 10, [], KEPT),
    ("neighbours disagree", MAIN, TURNED, "5", ["10", "12"] * 5, [], DROPPED),
    # With none, the file's other turned stretches do.
    ("alone in a lifted file", MAIN, TURNED, "5", [], _LIFTED, SWAPPED),
    ("alone in a file not lifted", MAIN, TURNED, "5", [], _NOT_LIFTED, KEPT),
    ("alone, reverse, not lifted", MAIN, TURNED, "7", [], _NOT_LIFTED, KEPT),
    ("alone", MAIN, TURNED, "5", [], [], DROPPED),
    ("mostly reverse, lifted", MAIN, TURNED, "5", ["12"] * 7 + ["10"] * 3, _LIFTED, SWAPPED),
    ("mostly reverse", MAIN, TURNED, "5", ["12"] * 7 + ["10"] * 3, _NOT_LIFTED, DROPPED),
    # Where a lift can take either strand only the neighbours there say, and only as one.
    ("either, neighbours reverse", MAIN, EITHER, "5", ["12"] * 10, [], SWAPPED),
    ("either, neighbours forward", MAIN, EITHER, "5", ["10"] * 10, _LIFTED, KEPT),
    ("either, mostly reverse, lifted", MAIN, EITHER, "5", ["12"] * 7 + ["10"] * 3, _LIFTED,
     DROPPED),
    ("either, alone in a lifted file", MAIN, EITHER, "5", [], _LIFTED, DROPPED),
    ("either, alone in a file not lifted", MAIN, EITHER, "5", [], _NOT_LIFTED, KEPT),
    ("turned, beside one that is either", MAIN, BESIDE_EITHER, "5", ["12"] * 3, _EITHER_SIDE,
     SWAPPED),
    # Another stretch may be on the other strand, however near it is.
    ("another stretch reverse", MAIN, NEXT, "5", ["10"] * 5, _ACROSS, KEPT),
    ("another stretch reverse, alone", MAIN, NEXT, "5", [], _ACROSS, DROPPED),
    # Outside one the harmoniser's strand stands.
    ("not turned", MAIN, PLAIN, "5", ["12"] * 10, _LIFTED, KEPT),
    ("not turned, unknown", MAIN, PLAIN, "9", ["10"] * 10, _LIFTED, DROPPED),
    # The study's own alleles in the main columns: complemented wherever they are reverse.
    ("own, neighbours reverse", OWN, TURNED, "5", ["12"] * 10, [], SWAPPED),
    ("own, reverse and so said", OWN, TURNED, "7", ["12"] * 10, [], SWAPPED),
    ("own, neighbours forward", OWN, TURNED, "7", ["10"] * 10, [], KEPT),
    ("own, not turned", OWN, PLAIN, "5", ["10"] * 10, [], KEPT),
    ("own, not turned, said reverse", OWN, PLAIN, "8", ["10"] * 10, [], SWAPPED),
]


@pytest.mark.parametrize(
    ("header", "place", "code", "near", "far", "effect"),
    [pytest.param(*case[1:], id=case[0]) for case in CASES],
)
def test_a_palindromic_snv_is_read_on_the_strand_its_neighbours_say(
    tmp_path: Path, header: list[str], place: int, code: str, near: list[str], far: Rows,
    effect: str | None,
) -> None:
    turns = strand_turns.grch38()
    (turned,) = turns.hold(np.array([place + 450]))
    assert turned == (place != PLAIN), "fixture: the place is not what it is named for"
    if place == NEXT:
        assert {NEXT, BEFORE_NEXT} <= {*turns.starts.tolist(), *turns.ends.tolist()}
    stretch = turns.at(np.array([place + 450]))
    assert turned <= (turns.either[stretch] == (place == EITHER)), "fixture: another stretch"
    path = _write(tmp_path, header, [*_ordinary(place, near), _palindrome(place, code), *far])
    assert _effect_at(path, place + 450) == effect


@pytest.mark.parametrize(
    ("place", "placed", "near", "effect"),
    [
        pytest.param(EITHER, "lo", [], DROPPED, id="lifted, no neighbour"),
        pytest.param(EITHER, "rs", [], KEPT, id="placed by its rsid"),
        pytest.param(EITHER, "lo", ["10"] * 3, KEPT, id="lifted, neighbours forward"),
        pytest.param(TURNED, "lo", [], KEPT, id="lifted, where a lift has one strand"),
    ],
)
def test_a_lifted_row_that_can_be_on_either_strand_is_not_told_by_the_file(
    tmp_path: Path, place: int, placed: str, near: list[str], effect: str | None
) -> None:
    """A file lifted with its strand still took one of two strands there (GCST90399697)."""
    asked = [*_palindrome(place, "5"), placed]
    path = _write(tmp_path, [*MAIN, "hm_coordinate_conversion"],
                  [*_ordinary(place, near), asked, *_NOT_LIFTED])
    assert _effect_at(path, place + 450) == effect


def _judged(code: str, ordinary_code: str, *, reverse: int, wrong_column: bool) -> Rows:
    """Sixty SNVs whose frequency tells their allele, half of them A/T and C/G, whose first
    ``reverse`` have the other allele's; with ``wrong_column`` every frequency is of the
    allele the file does not name."""
    table = turned_frequencies.turned_frequencies()
    lines = [x.split("\t") for x in turned_frequencies.TABLE.read_text().splitlines()[7:]]
    assert len(lines) == len(table.places), "fixture: the table's header moved"
    palindromes = [x for x in lines if x[2] + x[3] in ("AT", "TA", "CG", "GC")][:30]
    others = [x for x in lines if x[2] + x[3] not in ("AT", "TA", "CG", "GC")][:30]
    rows = []
    for i, (contig, position, ref, alt, lowest, _) in enumerate([*palindromes, *others]):
        other_s = (i < reverse) != wrong_column
        eaf = 0.2 if (float(lowest) < 0.5) != other_s else 0.8
        rows.append(row(chrom=contig, pos=position, effect=alt, other=ref, af=str(eaf),
                        hm=code if i < 30 else ordinary_code))
    return rows


@pytest.mark.parametrize(
    ("near", "reverse", "wrong_column", "effect"),
    [
        pytest.param(["12"] * 10, 0, False, KEPT, id="fit the forward strand"),
        pytest.param(["10"] * 10, 30, False, SWAPPED, id="fit the reverse strand"),
        pytest.param([], 30, False, SWAPPED, id="fit the reverse strand, no neighbour"),
        pytest.param(["12"] * 10, 15, False, DROPPED, id="fit neither"),
        pytest.param(["10"] * 10, 1, False, DROPPED, id="nearly all fit the forward strand"),
        pytest.param(["12"] * 10, 1, True, SWAPPED, id="are of the other allele"),
    ],
)
def test_a_file_s_own_frequencies_overrule_its_neighbours(
    tmp_path: Path, near: list[str], reverse: int, wrong_column: bool, effect: str | None
) -> None:
    """A submitter may have complemented the ordinary SNVs alone, or joined studies lifted
    differently. Frequencies say so, where they fit the ordinary SNVs' alleles. Whatever the
    rest are given, an SNV its own frequency tells takes that."""
    judged = _judged("5", near[0] if near else "10", reverse=reverse, wrong_column=wrong_column)
    path = _write(tmp_path, MAIN, [*_ordinary(TURNED, near), _palindrome(TURNED, "5"), *judged])
    assert _effect_at(path, TURNED + 450) == effect
    if not wrong_column:
        read = {(v.chromosome, v.position): v.alt for v in GwasSsfReader(path).stream_variants()}
        given = [(x[0], int(x[1]), x[2]) for x in judged[:30]]
        assert [read[c, p] != alt for c, p, alt in given] == [i < reverse for i in range(30)]


@pytest.mark.parametrize(
    ("source", "af", "effect", "eaf"),
    [
        pytest.param("reported", "0.2", KEPT, 0.2, id="the study's"),
        pytest.param("source:maf", "0.2", KEPT, 0.2, id="the study's, from another column"),
        pytest.param("OGL-00007", "0.2", SWAPPED, 0.2, id="a panel's"),
        pytest.param("OGL-00007", "0.0125", SWAPPED, 0.0125, id="a panel's, to four decimals"),
        pytest.param("OGL-00007", "2e-1", SWAPPED, None, id="a panel's, no room for its other"),
        pytest.param("OGL-00007", "NA", SWAPPED, None, id="the panel has none"),
    ],
)
def test_a_frequency_the_study_did_not_report_tells_no_strand(
    tmp_path: Path, source: str, af: str, effect: str, eaf: float | None
) -> None:
    """It was looked up for the allele as it was spelt, so every one fits the forward strand
    whichever the study's effects are on. It stays with that allele, which here is `A`, A1."""
    rows = [*_ordinary(TURNED, ["12"] * 10), _palindrome(TURNED, "5"),
            *_judged("5", "12", reverse=0, wrong_column=False)]
    rows[10][4] = af
    path = _write(tmp_path, SOURCED, [[*cells, source] for cells in rows])
    assert _effect_at(path, TURNED + 450) == effect
    (found,) = [a for a in GwasSsfReader(path).stream_associations() if a.position == TURNED + 450]
    assert found.eaf == (None if eaf is None else pytest.approx(eaf))


def test_the_statistics_stay_with_the_effect_the_file_gives(tmp_path: Path) -> None:
    """Only the allele changes: the file's beta and frequency are `T`'s, not `A`'s. An
    association states both for A1, which here is `A`."""
    rows = [*_ordinary(TURNED, ["12"] * 10), _palindrome(TURNED, "5")]
    (found,) = [
        a for a in GwasSsfReader(_write(tmp_path, MAIN, rows)).stream_associations()
        if a.position == TURNED + 450
    ]
    assert (found.ref, found.alt, found.eaf) == ("A", "T", pytest.approx(0.8))
    assert found.z == pytest.approx(-0.1 / 0.05)


def test_an_ordinary_reverse_snv_of_the_older_layout_is_read_as_the_genome_spells_it(
    tmp_path: Path,
) -> None:
    """Its main columns are the study's: `A`/`G` on the reverse strand is GRCh38's `T`/`C`,
    and read as it stood it was dropped as `allele_not_reference`. In the newer layout the
    harmoniser has complemented it already."""
    rows = [row(pos=str(PLAIN), hm="12"), row(pos=str(PLAIN + 1), effect="g", hm="13"),
            row(pos=str(PLAIN + 2), hm="10")]
    for header, reverse in ((OWN, [("T", "C"), ("T", "c")]), (MAIN, [("A", "G"), ("A", "g")])):
        (batches, associations, _, metrics) = _effects(_write(tmp_path, header, rows))
        expected = dict(zip(range(PLAIN, PLAIN + 3), [*reverse, ("A", "G")], strict=True))
        assert batches == associations == metrics == expected


def test_an_snv_already_spelt_as_the_genome_does_is_not_complemented_again(tmp_path: Path) -> None:
    """A copy of an older-layout file may have complemented a row and kept its code."""
    rows = [[*row(pos=str(PLAIN + i), hm=code), *harmonised] for i, (code, harmonised) in enumerate(
        [("12", "AG"), ("13", "GA"), ("12", "TC"), ("12", ["NA", "NA"])])]
    expected = [("A", "G"), ("A", "G"), ("T", "C"), ("T", "C")]
    for read in _effects(_write(tmp_path, OWN, rows)):
        assert [read[PLAIN + i] for i in range(4)] == expected


@pytest.mark.parametrize(
    ("place", "effect"),
    [pytest.param(502_896, "T", id="shared with Y"), pytest.param(50_000_000, "A", id="X's own")],
)
def test_an_ordinary_snv_x_shares_with_y_keeps_the_study_s_alleles(
    tmp_path: Path, place: int, effect: str
) -> None:
    """Its code says to complement alleles that are the genome's as they stand, as in 29 of
    OGS-00032's sources."""
    said = [*row(chrom="X", pos=str(place), effect="T", other="C", hm="13"), "A", "G"]
    assert _effect_at(_write(tmp_path, OWN, [said]), place) == effect


def test_a_row_of_unknown_strand_is_dropped_and_named(tmp_path: Path) -> None:
    path = _write(tmp_path, MAIN, [*_ordinary(PLAIN, ["10"] * 3), _palindrome(PLAIN, "9")])
    per_row, batched = StreamTally(), StreamTally()
    list(GwasSsfReader(path).stream_associations(per_row))
    list(GwasSsfReader(path).stream_association_batches(batched))
    expected = [(f"1:{PLAIN + 450}:T:A", "hm_unplaced")]
    assert per_row.faults.rows == batched.faults.rows == expected


@pytest.mark.parametrize("block", [64, 1 << 22])
def test_neighbours_count_wherever_in_the_file_they_are(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, block: int
) -> None:
    """The older layout's rows are in no order, and a file is read in blocks, whose edges
    split a line: neither changes what a row's neighbours say."""
    monkeypatch.setattr(ssf_strand, "_BLOCK", block)
    rows = [*_ordinary(TURNED, ["12"] * 10), _palindrome(TURNED, "5"),
            *_ordinary(PLAIN, ["10"] * 40), *_ordinary(TURNED + 200_000, ["12"] * 30)]
    random.Random(127).shuffle(rows)
    assert int(rows[0][1]) > int(rows[1][1]) or int(rows[1][1]) > int(rows[2][1]), "fixture: sorted"
    assert _effect_at(_write(tmp_path, OWN, rows), TURNED + 450) == SWAPPED


def test_an_irregular_line_moves_no_other_row(tmp_path: Path) -> None:
    """A short line, a blank one and one with a cell too many, among rows that are changed."""
    rows = [*_ordinary(TURNED, ["12"] * 10), _palindrome(TURNED, "5")]
    lines = text(MAIN, rows).splitlines(keepends=True)
    lines[3:3] = ["1\t145700050\tA\n", "\n", "\t".join([*row(pos=str(PLAIN)), "x"]) + "\n"]
    path = tmp_path / "GCST.tsv"
    path.write_text("".join(lines).rstrip("\n"))
    reader = GwasSsfReader(path)
    (alt,) = [v.alt for v in reader.stream_variants() if v.position == TURNED + 450]
    assert alt == SWAPPED
    assert len(list(reader.stream_variants())) == len(rows) + 1


def test_a_quoted_cell_a_strand_needs_is_refused(tmp_path: Path) -> None:
    rows = [row(pos=str(PLAIN), effect='"G"', hm="10")]
    with pytest.raises(ValueError, match="quoted effect_allele cell"):
        list(GwasSsfReader(_write(tmp_path, MAIN, rows)).stream_variants())


def test_a_file_is_parsed_for_its_strands_once_a_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its four projections share what the first found; a file rewritten is read again."""
    parsed: list[int] = []
    read = ssf_strand._Rows.read
    monkeypatch.setattr(
        ssf_strand._Rows, "read", lambda rows, source: parsed.append(1) or read(rows, source)
    )
    path = _write(tmp_path, MAIN, [*_ordinary(TURNED, ["12"] * 10), _palindrome(TURNED, "5")])
    assert _effect_at(path, TURNED + 450) == SWAPPED
    assert len(parsed) == 1
    rows = [*_ordinary(TURNED, ["10"] * 11), _palindrome(TURNED, "5")]
    assert _effect_at(_write(tmp_path, MAIN, rows), TURNED + 450) == KEPT
    assert len(parsed) == 2


def test_a_build_s_passes_share_what_the_first_found(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each pass forks workers of its own, so the process's memory of a file is not enough."""
    log = tmp_path / "parsed"
    read = ssf_strand._Rows.read

    def logged(rows: np.ndarray, source: ssf_strand.StrandedSource) -> ssf_strand._Rows:
        with log.open("a") as fh:
            fh.write("1")
        return read(rows, source)

    monkeypatch.setattr(ssf_strand._Rows, "read", logged)
    path = _write(tmp_path, MAIN, [*_ordinary(TURNED, ["12"] * 10), _palindrome(TURNED, "5")])

    def two_passes() -> list[str | None]:
        found: list[str | None] = []
        for _ in range(2):
            with get_context("fork").Pool(1) as pool:
                found += pool.map(partial(_effect_at, position=TURNED + 450), [path])
        return found

    with ssf_strand.kept_between_passes():
        assert two_passes() == [SWAPPED, SWAPPED]
        assert log.read_text() == "1"
        _write(tmp_path, MAIN, [*_ordinary(TURNED, ["10"] * 11), _palindrome(TURNED, "5")])
        assert two_passes() == [KEPT, KEPT], "a file rewritten is read again"
    assert log.read_text() == "11"
    assert two_passes() == [KEPT, KEPT]
    assert log.read_text() == "1111", "fixture: two pools share memory without it"


# ── where the two assemblies run in opposite directions ──────────────────────


def _chain(path: Path, *chains: str) -> Path:
    path.write_bytes(gzip.compress("\n\n".join(chains).encode() + b"\n"))
    return path


def test_the_turns_are_derived_from_two_sets_of_chains(tmp_path: Path) -> None:
    """A reverse chain's blocks, counted back from its target's end. Two are one stretch over
    a gap no chain reaches, and not over one a forward chain does, in either set; what a
    forward chain reaches too is on either strand. A contig no Store holds gives none."""
    turning = """chain 9 chr1 100000 + 200 5320 chr2 100000 - 1000 6020 2
100\t10\t0
20\t5000\t4900
50"""
    straight = "chain 9 chr1 100000 + 0 {n} chr2 100000 + {at} {end} 1\n{n}"
    elsewhere = "chain 9 chr1 100000 + 300 400 chr1_random 100000 - 0 100 3\n100"
    one = _chain(tmp_path / "one.gz", turning, elsewhere)
    derived = {}
    for name, at, n in (("nothing", 0, 100), ("part", 98_900, 20), ("between", 94_000, 10)):
        two = _chain(tmp_path / f"{name}.gz", straight.format(at=at, n=n, end=at + n))
        derived[name] = strand_turns.derive(one, two)
        assert strand_turns.derive(two, one) == derived[name], "which set says so is no matter"
    alone = [("2", 93_931, 93_980, "reverse"), ("2", 98_881, 99_000, "reverse")]
    assert derived == {
        "nothing": alone,
        "between": alone,
        "part": [alone[0], ("2", 98_881, 98_900, "reverse"), ("2", 98_901, 98_920, "either"),
                 ("2", 98_921, 99_000, "reverse")],
    }


@pytest.mark.parametrize(
    ("at", "stretches"),
    [pytest.param(None, 1, id="nothing reaches the gap"),
     pytest.param(99_450, 2, id="a forward chain reaches the gap")],
)
def test_two_turned_blocks_are_one_stretch_unless_a_straight_chain_parts_them(
    tmp_path: Path, at: int | None, stretches: int
) -> None:
    turning = "chain 9 chr1 100000 + 0 200 chr2 100000 - 0 900 1\n100\t0\t700\n100"
    straight = "" if at is None else f"chain 9 chr1 9000 + 0 9 chr2 100000 + {at} {at + 9} 2\n9"
    found = strand_turns.derive(
        _chain(tmp_path / "a.gz", turning), _chain(tmp_path / "b.gz", straight))
    assert len(found) == stretches
    assert (found[0][1], found[-1][2]) == (99_101, 100_000)


def test_the_committed_table_is_the_one_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    turns = strand_turns.grch38()
    assert (len(turns.starts), int(turns.either.sum())) == (16005, 11456)
    assert (turns.starts[1:] > turns.ends[:-1]).all()
    damaged = tmp_path / "turns.tsv"
    damaged.write_text("".join(strand_turns.TABLE.read_text().splitlines(keepends=True)[:-1]))
    monkeypatch.setattr(strand_turns, "TABLE", damaged)
    with pytest.raises(ValueError, match="strand-turn table recorded"):
        strand_turns.grch38()


def test_the_table_is_packaged_beside_its_module() -> None:
    ran = subprocess.run(
        [sys.executable, "-c", "from opengwasdb.variants import strand_turns as t; "
         "print(t.TABLE.name, len(t.grch38().starts))"],
        capture_output=True, text=True, check=True, cwd=Path(strand_turns.__file__).parents[2],
    )
    assert ran.stdout.split() == ["grch38-strand-turns.tsv", "16005"]


def test_an_snv_tells_its_allele_where_one_is_the_rarer_in_every_group() -> None:
    at = strand_turns.grch38().starts[0]
    places = at + np.arange(6)
    alleles = ["AT", "CG", "AT", "AT", "AT", "A" * 3]
    low, high = np.full(6, 0.1), np.array([0.3, 0.6, 0.45, 0.3, 0.3, 0.3])
    second = np.array([at, at + 1, at + 2, at + 3, at - 10_000_000, at + 5])
    groups = [(places, alleles, low), (second, [*alleles[:3], "TA", *alleles[4:]], high)]
    assert turned_frequencies.select(groups) == [(int(at), "AT", 0.1, 0.3)]


def test_a_frequency_fits_the_allele_it_can_be_of() -> None:
    table = turned_frequencies.TurnedFrequencies(
        np.array([10, 20]), np.frombuffer(b"TG", dtype=np.uint8), np.array([True, False]))
    places = np.array([10, 10, 20, 20, 10, 10, 11])
    effect = np.frombuffer(b"TAGCTTT", dtype=np.uint8)
    eaf = np.array([0.1, 0.1, 0.9, 0.9, 0.45, np.nan, 0.1])
    assert table.fits(places, effect, eaf).tolist() == [1, 0, 1, 0, -1, -1, -1]


def test_a_frequency_table_that_changed_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    table = turned_frequencies.turned_frequencies()
    assert len(table.places) == 1352 and (np.diff(table.places) > 0).all()
    assert strand_turns.grch38().hold(table.places).all()
    damaged = tmp_path / "frequencies.tsv"
    damaged.write_text(turned_frequencies.TABLE.read_text().replace("\t0.", "\t0.9", 1))
    turned_frequencies.turned_frequencies.cache_clear()
    monkeypatch.setattr(turned_frequencies, "TABLE", damaged)
    with pytest.raises(ValueError, match="but the table recorded is"):
        turned_frequencies.turned_frequencies()
