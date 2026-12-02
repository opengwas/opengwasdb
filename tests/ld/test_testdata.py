"""The Test Panel is what its manifest and README say it is (tests/ld/testdata.py; ADR 0088).

Expected values come from outside the loader: the SHA-256s from manifest.json, plink2's own r,
plink2's `--export A` dosages recomputed here by a different route (`numpy.linalg.lstsq`
residuals), and literal rows and positions copied from tests/ld/data/test-panel/README.md's
edge-case table. Nothing here recomputes an answer the way scripts/ld/make_test_panel.py does.
"""

from __future__ import annotations

import hashlib
from functools import cache

import numpy as np
import pytest
import testdata as td

HALF_STEP = 1 / 65534  # half of one int16 step: the quantisation tolerance (ld-store.md §3)

N_VARIANTS = 1061


#: What the Test Panel's directory holds that its manifest does not list: written by a build.
GENERATED = ("store", "store-k0", "genotype-store", "genotype-store.SOURCE")


def test_every_file_matches_its_manifest_hash() -> None:
    # The Test Stores, the Genotype Store and its recipe are not the Test Panel: scripts write them.
    files = td.manifest()["files"]
    on_disk = sorted(
        str(p.relative_to(td.TEST_PANEL))
        for p in td.TEST_PANEL.rglob("*")
        if p.is_file()
        and p.name != "manifest.json"
        and p.relative_to(td.TEST_PANEL).parts[0] not in GENERATED
    )
    assert len(on_disk) >= 12, "the fixture must hold the Test Panel's files"
    assert on_disk == sorted(files), "every file is listed, and every listed file exists"
    for name in on_disk:
        data = (td.TEST_PANEL / name).read_bytes()
        assert len(data) == files[name]["bytes"], name
        assert hashlib.sha256(data).hexdigest() == files[name]["sha256"], name


def test_the_panel_is_within_its_size_budget() -> None:
    total = sum(p.stat().st_size for p in td.TEST_PANEL.rglob("*") if p.is_file())
    assert 2_000_000 < total <= 5_000_000, "the whole directory, manifest included"


def test_panel_files_and_counts() -> None:
    p = td.panel()
    for path in (p.pgen, p.pvar, p.psam, p.keep, p.pcs):
        assert path.is_file(), path
    assert (p.n_samples, p.n_variants) == (771, N_VARIANTS)
    keep = p.keep.read_text().splitlines()
    assert keep[0] == "#IID"
    assert len(keep) == 772
    pcs = p.pcs.read_text().splitlines()
    assert pcs[0].split("\t") == ["#IID", *(f"PC{k}" for k in range(1, 21))]
    assert {x.split("\t")[0] for x in pcs[1:]} == set(keep[1:]), "a PC row for every sample"


def test_reference_r_at_k0_equals_plink2_s() -> None:
    ref, plink2 = td.reference_r(0), td.plink2_r()
    assert np.array_equal(ref.row_i, plink2.row_i)
    assert np.array_equal(ref.row_j, plink2.row_j)
    strong = np.abs(plink2.r) > 0.9
    assert strong.sum() > 100, "the fixture must hold strong LD for this to mean anything"
    # Complete genotypes: numpy's Pearson r and plink2's agree to rounding (ADR 0088), far
    # inside the quantisation step the builder is held to.
    assert np.max(np.abs(ref.r - plink2.r)) <= HALF_STEP
    assert np.max(np.abs(ref.r - plink2.r)) < 1e-12


@cache
def _dosage_r(k: int) -> dict[tuple[int, int], float]:
    """r between the exported rows at k, by lstsq residuals on [1, the PC Check's first k PCs].

    A different route from scripts/ld/test_panel/reference.py (QR projections, no lstsq), from a
    different file (plink2's `--export A` text, not panel.pgen through plink2 --make-bed).
    """
    d, pcs = td.dosages(), td.pcs()
    covariates = list(td.manifest()["pc_check"]["covariates"])[:k]
    by_iid = {iid: n for n, iid in enumerate(pcs.iids)}
    columns = [pcs.names.index(name) for name in covariates]
    design = np.column_stack(
        [np.ones(len(d.iids)), pcs.values[[by_iid[i] for i in d.iids]][:, columns]]
    )
    g = d.alt_counts.astype(np.float64)
    resid = g - design @ np.linalg.lstsq(design, g, rcond=None)[0]
    resid /= np.linalg.norm(resid, axis=0)
    r = resid.T @ resid
    return {
        (int(a), int(b)): float(r[x, y])
        for x, a in enumerate(d.rows)
        for y, b in enumerate(d.rows)
        if a < b
    }


@pytest.mark.parametrize("k", td.KS)
def test_reference_r_matches_an_independent_recomputation(k: int) -> None:
    assert list(td.manifest()["pc_check"]["covariates"])[:10] == [f"PC{n}" for n in range(1, 11)]
    ref = td.reference_r(k)
    index = {(int(i), int(j)): n for n, (i, j) in enumerate(zip(ref.row_i, ref.row_j, strict=True))}
    recomputed = {pair: r for pair, r in _dosage_r(k).items() if pair in index}
    assert len(recomputed) >= 20, "the dosage file must cover enough reference pairs"
    worst = max(abs(r - float(ref.r[index[pair]])) for pair, r in recomputed.items())
    assert worst < 1e-12
