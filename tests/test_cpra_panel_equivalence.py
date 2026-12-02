"""#535 seam 5: a CPRA-native block and the same block keyed on read impute the same z.

One block of 30 rows on chr1 of `tests/cpra_genome.py`'s genome, whose bases outside its window
repeat `TGCA` (position p holds `TGCA[(p - 1) % 4]`), so every row's REF is that base and no
indel can shift. 400 samples' ALT dosages come from three latent factors, so the block's LD has
several components. Rows 3, 7, 11, 15, 19 and 23 are labelled on read with `EA` = REF (flipped);
rows 5 and 17 are deletions and 9 is an insertion, which the on-read table declares by `REF`.

Both panels hold one eigensystem: `generate_panel` takes the native one from the dosages, and
the on-read block is that eigensystem with each flipped row's eigenvector row negated and its
`EAF` the REF frequency, as a panel built for `EA` holds it. The production imputer (`run_block`)
completes each against the same observed z, by CPRA; the eight unobserved rows include two flips
and two indels. The two must agree within float tolerance: that shows the on-read path's keying
and flips and the native panel's key join agree.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest
from ogquery.genome import ByteGenome

from opengwasdb.completion.block import ObservedReader, run_block
from opengwasdb.completion.ld_panel import LDBlock, load_block, open_cpra_panel
from opengwasdb.completion.options import CompletionOptions
from opengwasdb.ld.build.cpra_panel import BlockSpan, SourceRows, generate_panel
from opengwasdb.ld.format import cpra_panel as fmt
from opengwasdb.variants.ploidy import Zone
from tests.dbsnp_writer_fixtures import primary_genome

N, M = 400, 30
POSITIONS = 150_001 + 7 * np.arange(M)
FLIPPED = (3, 7, 11, 15, 19, 23)
DELETIONS, INSERTIONS = (5, 17), (9,)
UNOBSERVED = (2, 5, 9, 11, 15, 20, 25, 28)


def base(position: int) -> str:
    return "TGCA"[(position - 1) % 4]


def alleles(row: int) -> tuple[str, str]:
    """(REF, ALT) of a row, normal on the genome: no base repeats, so no indel shifts."""
    p = int(POSITIONS[row])
    if row in DELETIONS:
        return base(p) + base(p + 1), base(p)
    if row in INSERTIONS:
        return base(p), base(p) + base(p + 2)  # base(p + 2) is never base(p): no left shift
    return base(p), "TGCA"[("TGCA".index(base(p)) + 2) % 4]


def cpras() -> list[str]:
    return [f"1:{int(POSITIONS[row])}:{':'.join(alleles(row))}" for row in range(M)]


def dosages() -> npt.NDArray[np.float64]:
    """N x M ALT dosages from three latent factors, every row common."""
    rng = np.random.default_rng(535)
    factors = rng.standard_normal((N, 3))
    loading = np.zeros((M, 3))
    loading[np.arange(M), np.arange(M) * 3 // M] = 1.5
    liability = factors @ loading.T + rng.standard_normal((N, M))
    return np.digitize(liability, [-0.6, 0.6]).astype(np.float64)


class _Dosages:
    """An `LdSource` of the 30 rows: their CPRAs, and their standardised ALT dosages."""

    def __init__(self, genome: Path) -> None:
        with ByteGenome.open(genome) as opened:
            self.sequence_digest = opened.digest()
        self.g = dosages()

    @property
    def record(self) -> fmt.SourceRecord:
        return {"kind": "test_dosages", "id": "seam 5", "digest": "5" * 64, "location": "here"}

    def block_rows(self, span: BlockSpan, zone: Zone) -> SourceRows:
        assert zone is Zone.DIPLOID
        alt = self.g.sum(axis=0)
        return SourceRows(
            rows=np.arange(M, dtype=np.int64),
            cpra=np.array(cpras()),
            position=POSITIONS.astype(np.int64),
            ref=np.array([alleles(row)[0] for row in range(M)]),
            alt=np.array([alleles(row)[1] for row in range(M)]),
            alt_frequency=alt / (2 * N),
            mac=np.minimum(alt, 2 * N - alt),
            source_floor=fmt.MAC_MIN,
            n=N,
        )

    def adjusted(self, rows: npt.NDArray[np.int64]) -> npt.NDArray[np.float64]:
        centred = self.g[:, rows] - self.g[:, rows].mean(axis=0)
        unit: npt.NDArray[np.float64] = centred / np.sqrt((centred**2).mean(axis=0))
        return unit


SPAN = BlockSpan("1", int(POSITIONS[0]), int(POSITIONS[-1]))


@pytest.fixture(scope="module")
def genome(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return primary_genome(tmp_path_factory.mktemp("genome") / "grch38.bytes")


@pytest.fixture(scope="module")
def panels(genome: Path, tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """The native block's table, and the on-read block's, from one eigensystem."""
    root = tmp_path_factory.mktemp("panels")
    generate_panel(_Dosages(genome), [SPAN], root / "native", ancestry="EUR")
    stem = root / "native" / "EUR" / "1" / f"{SPAN.start}-{SPAN.end}"
    with np.load(stem.with_suffix(".ldeig.npz")) as saved:
        values, vectors = saved["values"], saved["vectors"]
    alt_frequency = [float(line.split("\t")[2]) for line in stem.with_suffix(".tsv").read_text()
                     .splitlines()[1:]]
    sign = np.array([-1.0 if row in FLIPPED else 1.0 for row in range(M)])
    legacy = root / "on-read" / "EUR" / "1"
    legacy.mkdir(parents=True)
    lines = ["CHR\tSNP\tOA\tEA\tEAF\tBP\tREF"]
    for row in range(M):
        ref, alt = alleles(row)
        effect, other = (ref, alt) if row in FLIPPED else (alt, ref)
        eaf = 1 - alt_frequency[row] if row in FLIPPED else alt_frequency[row]
        declared = ref if len(ref) != len(alt) else ""
        snp = f"1:{int(POSITIONS[row])}:{':'.join(sorted((ref, alt)))}"
        lines.append(f"1\t{snp}\t{other}\t{effect}\t{eaf!r}\t{int(POSITIONS[row])}\t{declared}")
    (legacy / stem.with_suffix(".tsv").name).write_text("\n".join(lines) + "\n")
    np.savez(legacy / stem.with_suffix(".ldeig.npz").name, values=values,
             vectors=sign[:, None] * vectors)
    return stem.with_suffix(".tsv"), legacy / stem.with_suffix(".tsv").name


def observed() -> dict[str, tuple[float, float]]:
    """Each observed row's ALT-signed (z, SE), by CPRA: a causal signal at rows 4 and 21 seen
    through the dosages' own r, with SE by the scalar-N model at N = 10,000."""
    g = dosages()
    r = np.corrcoef(g.T)
    z = 6.0 * r[:, 4] - 4.0 * r[:, 21]
    p = g.mean(axis=0) / 2
    se = 1 / np.sqrt(2 * p * (1 - p) * 10_000)
    return {
        key: (float(z[row]), float(se[row]))
        for row, key in enumerate(cpras()) if row not in UNOBSERVED
    }


def _complete(block: LDBlock) -> dict[str, tuple[float, float]]:
    seen = observed()

    def reader(loaded: LDBlock, keys: list[str | None]) -> tuple[range, ObservedReader]:
        z = np.array([seen.get(str(key), (np.nan, np.nan))[0] for key in keys])
        se = np.array([seen.get(str(key), (np.nan, np.nan))[1] for key in keys])
        return range(1), lambda _analysis: (z, se)

    options = CompletionOptions()
    result = run_block(
        block.tsv_path, options.thresh, options.min_cor, None, reader, prepared=block
    )
    assert result is not None
    return {
        str(block.alids[int(fill["local_index"])]): (float(fill["z"]), float(fill["se"]))
        for fill in result.fills
    }


def test_the_fixture_holds_flips_indels_and_several_components(
    panels: tuple[Path, Path], genome: Path
) -> None:
    native, legacy = panels
    with ByteGenome.open(genome) as opened:
        block = load_block(legacy, genome=opened)
    assert block is not None
    assert int(block.flipped.sum()) == len(FLIPPED)
    assert block.n_indels == block.n_indels_placed == 3
    assert block.alids == cpras()
    with np.load(native.with_suffix(".ldeig.npz")) as saved:
        assert saved["vectors"].shape[1] > 3
    assert {cpras()[row] for row in UNOBSERVED} & {cpras()[row] for row in FLIPPED}
    indels = {cpras()[row] for row in (*DELETIONS, *INSERTIONS)}
    assert {cpras()[row] for row in UNOBSERVED} & indels


def test_the_native_panel_and_the_on_read_path_impute_the_same_z(
    panels: tuple[Path, Path], genome: Path
) -> None:
    native_tsv, legacy_tsv = panels
    with ByteGenome.open(genome) as opened:
        assert open_cpra_panel(native_tsv.parents[2], "EUR", opened) is not None
        native_block, legacy_block = (load_block(t, genome=opened) for t in panels)
    assert native_block is not None and legacy_block is not None
    native, legacy = _complete(native_block), _complete(legacy_block)
    unobserved = {cpras()[row] for row in UNOBSERVED}
    assert set(native) == set(legacy) and len(native) >= 6
    assert unobserved & {cpras()[row] for row in FLIPPED} <= set(native)
    for key, (z, se) in legacy.items():
        assert native[key][0] == pytest.approx(z, abs=1e-9), key
        assert native[key][1] == pytest.approx(se, abs=1e-9), key
    assert max(abs(z) for z, _se in native.values()) > 0.5
