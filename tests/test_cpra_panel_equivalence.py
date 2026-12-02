"""#535 seam 5: a CPRA-native block and the same block keyed on read impute the same z.

One block of 30 rows on chr1 of `tests/cpra_genome.py`'s genome, whose bases outside its window
repeat `TGCA` (position p holds `TGCA[(p - 1) % 4]`), so every row's REF is that base and no
indel can shift. 400 samples' ALT dosages come from three latent factors, so the block's LD has
several components. Rows 3, 7, 11, 15, 19 and 23 are labelled on read with `EA` = REF (flipped);
rows 5 and 17 are deletions and 9 is an insertion, which the on-read table declares by `REF`.

Both panels hold one eigensystem: `generate_panel` takes the native one from the dosages, and
the on-read block is that eigensystem with each flipped row's eigenvector row negated and its
`EAF` the REF frequency, as a panel built for `EA` holds it. A 0.4.0 Dense Store of one Analysis
observes the other 22 rows (a GWAS-VCF build on the genome, so each is its CPRA as the Store
keys it), and is completed against each panel by `complete_dense_store`, through each path's own
join of the Store's CPRAs to the panel's rows. With `min_cor` 0 every one of the eight
unobserved rows, two flips and two indels among them, must be imputed by both, and the two
completed Stores must hold the same z, SE and ALT frequency at each, value for value as stored:
so the on-read path's keying and flips and the native panel's rows agree, and a fill
both paths omit fails it. The z and SE are also compared to 1e-9 as the imputer returns them, in
float64, before the checkpoint encodes them: an encoding's rounding would hide a difference.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
from ogquery.genome import ByteGenome

from opengwasdb.completion.ld_panel import load_block
from opengwasdb.completion.options import CompletionOptions
from opengwasdb.layouts.dense.build_vcf import build_dense_from_vcf_manifest
from opengwasdb.ld.build.cpra_panel import BlockSpan, DosageSource, SourceRows, generate_panel
from opengwasdb.ld.format import cpra_panel as fmt
from opengwasdb.variants.ploidy import Zone
from tests.dbsnp_writer_fixtures import primary_genome, study_dbsnp
from tests.pass2_fixtures import write_vcf
from tests.test_cpra_completion import _cells, _complete

pytestmark = pytest.mark.filterwarnings("ignore::ogquery.format.MixedCpraNormalForms")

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


class _Dosages(DosageSource):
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


def observed() -> dict[str, tuple[float, float, float]]:
    """Each observed row's ALT-signed (z, SE, ALT frequency), by CPRA: a causal signal at rows 4
    and 21 seen through the dosages' own r, with SE by the scalar-N model at N = 10,000."""
    g = dosages()
    r = np.corrcoef(g.T)
    z = 6.0 * r[:, 4] - 4.0 * r[:, 21]
    p = g.mean(axis=0) / 2
    se = 1 / np.sqrt(2 * p * (1 - p) * 10_000)
    return {
        key: (float(z[row]), float(se[row]), float(p[row]))
        for row, key in enumerate(cpras()) if row not in UNOBSERVED
    }


@pytest.fixture(scope="module")
def study(genome: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A 0.4.0 Dense Store of Analysis `a`, observing the 22 rows `observed` names."""
    tmp = tmp_path_factory.mktemp("study")
    rows = [
        ("1", int(key.split(":")[1]), *key.split(":")[2:], z * se, se, eaf)
        for key, (z, se, eaf) in observed().items()
    ]
    vcf = write_vcf(tmp / "a.vcf", rows)
    manifest = tmp / "manifest.tsv"
    manifest.write_text(
        "trait_id\tfile_path\ttrait_name\tn\tstored_effect_scale\toriginal_sd_method"
        f"\tsource_assembly\na\t{vcf}\tA\t10000\tsd\tdeclared_standardised\thg38\n",
        encoding="utf-8",
    )
    store = tmp / "study.opengwasdb"
    build_dense_from_vcf_manifest(
        manifest, store, store_id="seam5", release_id="r1", byte_genome=genome,
        dbsnp=study_dbsnp(genome),
    )
    return store


Cells = dict[str, tuple[str, float, float, float, int]]
#: Each fill's (z, SE) by CPRA, as the imputer returned them in float64, before the checkpoint
#: encodes them.
Fills = dict[str, tuple[float, float]]


@pytest.fixture(scope="module")
def completed(
    study: Path, panels: tuple[Path, Path], genome: Path,
    tmp_path_factory: pytest.TempPathFactory,
) -> dict[str, tuple[Cells, Fills]]:
    """Every cell of the study completed against each panel, by CPRA, and every fill as the
    imputer returned it (Dense's `run_block`, on one worker, so in this process)."""
    from opengwasdb.layouts.dense import complete

    tmp = tmp_path_factory.mktemp("completed")
    out = {}
    for name, table in zip(("native", "on-read"), panels, strict=True):
        fills: Fills = {}
        run = complete.run_block

        def kept(*args: Any, _fills: Fills = fills, _run: Any = run, **kwargs: Any) -> Any:
            result = _run(*args, **kwargs)
            for fill in [] if result is None else result.fills.tolist():
                local, _analysis, z, se = fill
                _fills[result.alids[local]] = (z, se)
            return result

        dest = tmp / f"{name}.opengwasdb"
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(complete, "run_block", kept)
            _complete(
                study, dest, table.parents[2], genome,
                options=CompletionOptions(min_cor=0.0, n_workers=1),
            )
        out[name] = (_cells(dest), fills)
    return out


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


def test_the_study_observes_every_row_but_the_eight(study: Path) -> None:
    cells = _cells(study)
    assert sorted(cells) == sorted(observed())
    for key, (z, se, eaf) in observed().items():
        # As the Store holds them, at its half-precision encoding of the effect and its SE.
        assert cells[key][1:4] == pytest.approx((z, se, eaf), rel=2**-8, abs=1e-3), key


def test_the_native_panel_and_the_on_read_path_impute_the_same_z(
    completed: dict[str, tuple[Cells, Fills]],
) -> None:
    """The same z and SE to 1e-9 as the imputer returns them, before the checkpoint encodes
    them (ADR 0114), and the same value as each Store holds them."""
    unobserved = {cpras()[row] for row in UNOBSERVED}
    for name, (_cells_of, fills) in completed.items():
        assert set(fills) == unobserved, name
    native, on_read = completed["native"][1], completed["on-read"][1]
    for key, (z, se) in on_read.items():
        assert native[key] == pytest.approx((z, se), rel=0, abs=1e-9), key
    assert max(abs(z) for z, _se in native.values()) > 0.5
    imputed = {
        name: {key: cell for key, cell in cells.items() if cell[4]}
        for name, (cells, _fills) in completed.items()
    }
    assert set(imputed["native"]) == set(imputed["on-read"]) == unobserved
    for key, cell in imputed["on-read"].items():
        assert imputed["native"][key] == cell, key
