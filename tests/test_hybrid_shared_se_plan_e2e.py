"""Literal end-to-end Hybrid shared-SE-plan coverage (issue #141, AC9; issue #355).

The Hybrid builder selects one shared `se` encoding for the Dense Component
and the Ragged Overflow (ADR 0037, issue #119/#141). This builds a real Hybrid
store whose fixture traverses both components under a residual shared plan,
and asserts that an exact SE exception in the Dense Component is the source's
`float32`, not its `float16` rounding (#355), through the stored table, the
decoded plane, the public query, the top-hit index and validation.

``test_query_eaf_reads`` builds its Hybrid fixtures with ``_build_hybrid``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import residual_fixtures as fixtures
from query_assertions import decoded_se, indexed_se

from opengwasdb.layouts.hybrid.build import build_hybrid_from_vcf_manifest
from opengwasdb.store.open import open_store
from opengwasdb.store_reader.encoding.plan import SE_EXCEPTION
from opengwasdb.store_reader.encoding.planes import DenseSePlane
from opengwasdb.store_reader.manifest import StoreManifest
from opengwasdb.validation import validate_store

#: Panel variants (Dense Component rows) are 1:1000 .. 1:400000; the Ragged
#: Overflow starts at 1:500000 so the two position spans can never collide no
#: matter how many rows a fixture uses (a collision silently shrinks one
#: component and turns a "traverses both components" fixture into a lie).
OFF_BASE = 500_000
N_PANEL = 400
N_OFF_PANEL = 400


def panel_alid(row: int) -> str:
    return f"1:{(row + 1) * 1000}:A:G"


def overflow_alid(row: int) -> str:
    return f"1:{OFF_BASE + row * 1000}:A:G"


def _se_value(column: int, freq: float, phase: int) -> float:
    """SE that tracks ``log(se) ~ a + b * log(2f(1-f))`` per Analysis closely.

    The same deterministic model the decision/codec fixtures use, with a small
    per-cell wobble so the fit is not degenerate: every EAF-bearing cell lands
    inside the ±0.5 candidate, so a Hybrid build that measures this data end
    to end selects the residual coding (a float16 outcome on this data is
    therefore always caused by a veto, never by an uncodeable fixture).
    """
    return float(
        np.exp(
            (-3.0 + column * 0.2)
            - 0.5 * np.log(2.0 * freq * (1.0 - freq))
            + 0.12 * np.sin(phase * (0.07 + column * 0.01))
        )
    )


def _analysis_rows(
    column: int,
    *,
    drop_eaf_at: str | None = None,
    exact_exception_at: tuple[str, ...] = (),
    exact_se_at: dict[str, float] | None = None,
    missing_dense_from: int | None = None,
    exception_factor: float = 50.0,
) -> list[str]:
    """One Analysis's VCF rows: every panel variant, then every overflow one.

    ``drop_eaf_at`` names a single ALID (on the calling component) whose row
    is written without the AF field: a finite standard error with no EAF,
    which is the one cell that vetoes residual eligibility for the whole pair
    (issue #141 AC2/AC3). ``exact_exception_at`` names ALIDs whose SE is
    scaled by ``exception_factor``, pushing the residual far beyond every
    candidate range so each must be stored exactly. ``exact_se_at`` names
    ALIDs whose SE is a given value instead of the model's, for an exception
    whose exact value the test knows. ``missing_dense_from`` leaves the tail
    panel variants unobserved, so their Dense cells stay missing. Rows are
    emitted in position order.
    """
    exact_se_at = exact_se_at or {}
    frequencies = np.linspace(0.05, 0.95, N_PANEL, dtype=np.float64)
    off_frequencies = np.linspace(0.10, 0.90, N_OFF_PANEL, dtype=np.float64)
    rows: list[str] = []
    for row in range(N_PANEL):
        if missing_dense_from is not None and row >= missing_dense_from:
            continue
        rows.append(_row((row + 1) * 1000, frequencies[row], row, column,
                         drop_eaf=(panel_alid(row) == drop_eaf_at),
                         scale=exception_factor if panel_alid(row) in exact_exception_at else 1.0,
                         se_override=exact_se_at.get(panel_alid(row))))
    for row in range(N_OFF_PANEL):
        in_exceptions = overflow_alid(row) in exact_exception_at
        rows.append(_row(OFF_BASE + row * 1000, off_frequencies[row], row, column,
                         drop_eaf=(overflow_alid(row) == drop_eaf_at),
                         scale=exception_factor if in_exceptions else 1.0,
                         se_override=exact_se_at.get(overflow_alid(row))))
    return rows


def _row(
    position: int,
    freq: float,
    phase: int,
    column: int,
    *,
    drop_eaf: bool,
    scale: float,
    se_override: float | None = None,
) -> str:
    """One ``1:POS A G`` hg38 row; REF=A is the stored effect allele, so the
    z the store reports is -ES/SE (the two cancel in every assertion below,
    which is about `se`)."""
    se = _se_value(column, freq, phase) * scale if se_override is None else se_override
    # Row 0 and every 50th row carries |z| = 8 (a p < 5e-8 top hit), which is
    # what lets the exception rows appear in the top-hit index; the rest are
    # filler that keeps the dense plane's byte gates honest.
    z = 8.0 if phase % 50 == 0 else 1.0
    effect = f"{z * se:.6f}:{se:.6f}"
    if drop_eaf:
        return f"1\t{position}\t.\tA\tG\t.\tPASS\t.\tES:SE\t{effect}\n"
    return f"1\t{position}\t.\tA\tG\t.\tPASS\t.\tES:SE:AF\t{effect}:{freq:.6f}\n"


def _build_hybrid(tmp_path: Path, label: str, analyses: list[dict]) -> Path:
    """A real Hybrid build (hg38 rows, no liftover) from per-Analysis configs.

    Each entry in ``analyses`` is the keyword dict for ``_analysis_rows`` of
    one Analysis, named ``trait_{column}`` in manifest order. Returns the
    store path; the caller reads the persisted plan, query results and
    validation from the public API.
    """
    manifest_rows: list[str] = []
    for column, config in enumerate(analyses):
        vcf = fixtures.write_gwas_vcf_with_eaf(
            tmp_path / f"{label}_trait_{column}.vcf", _analysis_rows(column, **config)
        )
        manifest_rows.append(
            f"trait_{column}\t{vcf}\tTrait {column}\t1000\tsd\tdeclared_standardised\thg38"
        )
    manifest = tmp_path / f"{label}.manifest.tsv"
    manifest.write_text(
        "trait_id\tfile_path\ttrait_name\tn\tstored_effect_scale"
        "\toriginal_sd_method\tsource_assembly\n" + "\n".join(manifest_rows) + "\n",
        encoding="utf-8",
    )
    panel = tmp_path / f"{label}.panel.txt"
    panel.write_text("\n".join(panel_alid(row) for row in range(N_PANEL)) + "\n",
                     encoding="utf-8")
    store = tmp_path / f"{label}.opengwasdb"
    build_hybrid_from_vcf_manifest(
        manifest, store, reference_panel=panel, store_id="s", release_id="r"
    )
    return store


def _dense_row_by_alid(store: Path) -> dict[str, int]:
    """Panel ALID -> row index on the Dense Component's own variant axis."""
    axis = open_store(store / "dense").variant_axis(aliases=False)
    rows = {record.alid: int(record.variant_index) for record in axis.all()}
    axis.close()
    return rows


def _dense_group(store: Path):
    return open_store(store).dense_component().arrays(mode="r")


# -- the Dense Component's exceptions are the source's float32 ----------------


def test_dense_component_exception_is_the_source_se_float16_cannot_hold(
    tmp_path: Path,
) -> None:
    """Issue #355 through a Hybrid's Dense Component.

    The component is written by the Dense band-writer that ``build-dense-vcf``
    shares, so its exception table used to hold the `float16` rounding of the
    source's SE rather than the source's `float32` (spec §6a). The odd SE is
    `1.0001`, which `float16` rounds to exactly 1.0, and the residual it implies
    is far outside every candidate range, so it must be an exact exception.
    """
    unrepresentable = float(np.float32(1.0001))
    assert np.float16(unrepresentable) == np.float16(1.0), (
        "the fixture must carry an SE float16 cannot represent, or this proves nothing"
    )
    alid = panel_alid(50)
    store = _build_hybrid(tmp_path, "exact-se", [{"exact_se_at": {alid: 1.0001}}, dict()])
    encoding = StoreManifest.load(store)
    assert encoding.encoding.se.is_residual, "the fixture must residual-code its se plane"
    assert encoding.encoding.se == StoreManifest.load(store / "dense").encoding.se

    dense_group = _dense_group(store)
    row = _dense_row_by_alid(store)[alid]
    flat = row * int(dense_group["se"].shape[1])
    assert int(np.asarray(dense_group["se"][row, 0])) == SE_EXCEPTION, (
        "the odd SE must be an exact exception, or the table is not under test"
    )
    index = np.asarray(dense_group["se_exception_index"][:]).tolist()
    assert index.count(flat) == 1
    stored = float(np.asarray(dense_group["se_exception_value"][:])[index.index(flat)])
    assert stored == unrepresentable, (
        f"the exception table holds {stored!r}; the source carried {unrepresentable!r}"
    )
    decoded = DenseSePlane.open(dense_group, encoding.encoding).band(row, row + 1)[0, 0]
    assert float(decoded) == unrepresentable

    assert decoded_se(store, alid, "trait_0") == unrepresentable
    assert indexed_se(store, alid, "trait_0") == unrepresentable
    assert validate_store(store).ok, validate_store(store).errors
