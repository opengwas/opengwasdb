"""The A/T and C/G audit flags an Analysis lifted without its strand (#367, ADR 0127).

Where GRCh38 runs against GRCh37 such an SNV's effect is on the other allele, and its
frequency reads as one minus the panel's. Each expectation is a literal about cells written
by hand, over the axis of a Store built with SNVs in and out of a turned stretch.
"""

from __future__ import annotations

import numpy as np
import pytest

from opengwasdb.layouts.dense.build_vcf import build_dense_from_vcf_manifest
from opengwasdb.store.open import OpenGWASDBStore
from opengwasdb.validation import RULES
from opengwasdb.validation.rule import Finding, Kind, Severity, Skip, Target
from opengwasdb.validation.rules import palindrome_strand as ps
from opengwasdb.validation.rules.release import FoldByFormat
from opengwasdb.validation.scans import Block

TURNED, PLAIN = 145_700_000, 1_000_000
#: 100 A/T SNVs in a turned stretch; then ones the rule must leave out: the same pair
#: outside one, and an ordinary SNV inside.
N_TURNED = 100
SITES = [
    *((PLAIN + i, "T", "A") for i in range(10)),
    *((TURNED + i, "T", "A") for i in range(N_TURNED)),
    *((TURNED + 1_000 + i, "A", "G") for i in range(10)),
]
PANEL = np.full(len(SITES), 0.2, dtype=np.float32)


@pytest.fixture(scope="module")
def store(tmp_path_factory: pytest.TempPathFactory) -> OpenGWASDBStore:
    tmp = tmp_path_factory.mktemp("palindrome-strand")
    lines = ["chromosome\tbase_pair_location\tother_allele\teffect_allele\tbeta\tstandard_error"]
    lines += [f"1\t{pos}\t{other}\t{effect}\t0.1\t0.05" for pos, other, effect in SITES]
    (tmp / "a.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (tmp / "manifest.tsv").write_text(
        "trait_id\tfile_path\ttrait_name\tn\tstored_effect_scale\toriginal_sd_method"
        "\tsource_assembly\tsource_reader_capability\n"
        f"a\t{tmp / 'a.tsv'}\ta\t1000\tsd\tdeclared_standardised\thg38\topengwasdb.gwas-ssf\n",
        encoding="utf-8",
    )
    build_dense_from_vcf_manifest(
        tmp / "manifest.tsv", tmp / "s.opengwasdb", store_id="ps", release_id="r1"
    )
    return OpenGWASDBStore.open(tmp / "s.opengwasdb")


def _target(store: OpenGWASDBStore, panel: np.ndarray | None = PANEL) -> Target:
    release = Target(Kind.RELEASE, ".", store)
    group = {} if panel is None else {"eaf_reference": panel}
    return Target(Kind.GRID, "data.zarr", store, parent=release, group=group)


def _eaf(swapped: int) -> np.ndarray:
    """The panel's frequencies, ``swapped`` of the turned A/T SNVs' and every row the rule
    must leave out reading as the other allele's."""
    eaf = np.full(len(SITES), 0.8, dtype=np.float32)
    eaf[10 + swapped : 10 + N_TURNED] = 0.25
    return eaf


def _block(*eaf: np.ndarray, **kwargs: np.ndarray) -> Block:
    columns = np.stack(eaf, axis=1)
    return Block.of(np.ones_like(columns), np.ones_like(columns), eaf=columns, **kwargs)


def _rule() -> FoldByFormat[Block, ps.Counts]:
    (rule,) = ps.RULES
    assert isinstance(rule, FoldByFormat) and rule in RULES
    return rule


def _measured(target: Target, block: Block) -> list[list[int]]:
    counts: list[list[int]] = _rule().measure(target, block).by_analysis.tolist()
    return counts


def _judged(target: Target, fits: int, swapped: int) -> list[Finding]:
    """What the rule says of one Analysis's counts, no variant's being given."""
    return list(_rule().judged(target, _rule().zero + ps.Counts(
        np.array([[fits], [swapped]]), np.empty(0, np.int64), np.empty((2, 0), np.int64))))


def test_only_palindromes_of_a_turned_stretch_are_counted(store: OpenGWASDBStore) -> None:
    rows = ps.turned_palindromes(_target(store).variant_axis)
    assert rows.tolist() == list(range(10, 10 + N_TURNED))
    assert _measured(_target(store), _block(_eaf(0), _eaf(30))) == [[100, 70], [0, 30]]


def test_a_cell_that_tells_nothing_is_not_counted(store: OpenGWASDBStore) -> None:
    """A panel frequency near a half, a study's that fits neither, a missing one and an
    imputed cell; and a component with no panel frequency at all."""
    panel = PANEL.copy()
    panel[10:15] = 0.45
    eaf = _eaf(N_TURNED)
    eaf[15:20], eaf[20:25] = 0.5, np.nan
    imputed = np.zeros((len(SITES), 1), dtype=np.uint8)
    imputed[25:30] = 1
    assert _measured(_target(store, panel), _block(eaf, imputed=imputed)) == [[0], [80]]
    assert _measured(_target(store, None), _block(eaf)) == [[0], [0]]


def test_a_band_and_a_sequence_count_as_the_whole_grid_does(store: OpenGWASDBStore) -> None:
    whole = _measured(_target(store), _block(_eaf(5), _eaf(30)))
    assert whole == [[95, 70], [5, 30]]
    bands = [
        Block.of(np.ones((stop - start, 2)), np.ones((stop - start, 2)), offset=start * 2,
                 eaf=np.stack([_eaf(5), _eaf(30)], axis=1)[start:stop])
        for start, stop in ((0, 40), (40, 41), (41, len(SITES)))
    ]
    target = _target(store)
    assert sum(np.array(_measured(target, band)) for band in bands).tolist() == whole
    n = len(SITES)
    ones, eaf = np.ones(2 * n, dtype=np.float32), np.concatenate([_eaf(5), _eaf(30)])
    sequence = Block(
        offset=0, n_analyses=2, z_codes=ones, se_codes=ones, z_missing=np.zeros(2 * n, bool),
        eaf_codes=eaf, eaf=eaf, analysis=np.repeat([0, 1], n), variant=np.tile(np.arange(n), 2),
    )
    assert _measured(target, sequence) == whole


def test_a_release_nothing_can_be_judged_in_is_skipped_not_passed(
    store: OpenGWASDBStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No panel frequency, or none of the study's: the rule has looked at no SNV, and says so."""
    unjudged = _rule().measure(_target(store, None), _block(_eaf(N_TURNED)))
    with pytest.raises(Skip, match="no A/T or C/G SNV"):
        list(_rule().judged(_target(store), unjudged))
    assert _judged(_target(store), 1, 0) == []
    # Nor has it when every frequency is a panel's, which fits the panel whatever the effects are.
    borrowed = _target(store)
    release = borrowed.outer_release()
    (row,) = release.analyses.rows
    monkeypatch.setitem(row, "eaf_source", "reference_panel")
    with pytest.raises(Skip, match="the study's own frequency"):
        _judged(borrowed, 100, 0)
    assert len(_judged(borrowed, 0, 100)) == 1


@pytest.mark.parametrize(
    ("fits", "swapped", "flagged"), [(95, 5, False), (94, 6, True), (0, 19, False), (0, 20, True)]
)
def test_more_than_a_twentieth_of_twenty_or_more_is_an_error(
    store: OpenGWASDBStore, fits: int, swapped: int, flagged: bool
) -> None:
    found = _judged(_target(store), fits, swapped)
    assert [f.severity for f in found] == ([Severity.ERROR] if flagged else [])
    if flagged:
        assert f"'a': {swapped} of {fits + swapped}" in found[0].message


def _many(n: int, wrong: int) -> np.ndarray:
    """``n`` Analyses' frequencies, a column each: the panel's everywhere, but for one A/T
    SNV, the third turned, that the first ``wrong`` hold on the other allele."""
    eaf = np.full((len(SITES), n), 0.25, dtype=np.float32)
    eaf[12, :wrong] = 0.8
    return eaf


@pytest.mark.parametrize(
    ("n", "wrong", "flagged"), [(40, 20, False), (40, 21, True), (19, 19, False), (20, 20, True)]
)
def test_a_variant_wrong_in_many_analyses_is_an_error_though_no_analysis_is(
    store: OpenGWASDBStore, n: int, wrong: int, flagged: bool
) -> None:
    """One SNV in a hundred is no Analysis's 5%, and is every Analysis's fault (#367)."""
    target = _target(store)
    eaf = _many(n, wrong)
    band = _rule().measure(target, _block(*eaf.T))
    assert band.by_analysis[1].max() == 1, "fixture: no Analysis is flagged on its own"
    parts = [
        Block.of(np.ones((stop - start, n)), np.ones((stop - start, n)), offset=start * n,
                 eaf=eaf[start:stop])
        for start, stop in ((0, 12), (12, 13), (13, len(SITES)))
    ]
    rows, ones = len(SITES), np.ones(n * len(SITES), dtype=np.float32)
    sequence = _rule().measure(target, Block(
        offset=0, n_analyses=n, z_codes=ones, se_codes=ones,
        z_missing=np.zeros(n * rows, dtype=bool), eaf_codes=eaf.T.ravel(), eaf=eaf.T.ravel(),
        analysis=np.repeat(np.arange(n), rows), variant=np.tile(np.arange(rows), n),
    ))
    in_bands = sum((_rule().measure(target, part) for part in parts), start=_rule().zero)
    assert parts and _rule().measure(target, parts[0]).rows.tolist() == [10, 11], (
        "a block hands back the variants it touched, and no more")
    # As the scan's driver leaves it: what the pass read is let go before anything is judged.
    unread = _target(store, None)
    for counts in (band, sequence, in_bands):
        found = list(_rule().judged(unread, counts))
        assert [f.severity for f in found] == ([Severity.ERROR] if flagged else [])
        if flagged:
            assert f"1:{TURNED + 2}: {wrong} of {n}" in found[0].message


def test_a_borrowed_frequency_says_nothing_of_a_variant(
    store: OpenGWASDBStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A panel's frequency fits the panel whatever the effect is, so it is no vote."""
    block = _block(_eaf(0), _eaf(0))
    assert _rule().measure(_target(store), block).by_variant[0].tolist() == [2] * N_TURNED
    target = _target(store)
    (row,) = target.outer_release().analyses.rows
    monkeypatch.setitem(row, "eaf_source", "reference_panel")
    assert _rule().measure(target, block).by_variant[0].tolist() == [1] * N_TURNED
