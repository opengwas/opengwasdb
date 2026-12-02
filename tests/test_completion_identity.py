"""Reference Completion writes the Store it wrote before Phase 3 streamed (#424).

The residual Ragged completion is compared, file by file and array by array, with the
digest the code at `1ab2b09` wrote for the same fixture (`tests/golden/completion_stores.json`,
see `store_digest`). Ragged completion's merge, assembly and write were rebuilt to stream,
and Dense's fill shards and duplicate rule moved into `opengwasdb.completion`; neither may
change a byte a reader decodes. The fixture is `test_ragged_completion_keeps_observed_se`'s:
a residual SE plane coded against its source's model (#301). Beside it, LD blocks fill one
variant twice, agreeing at one and disagreeing at another (D5).

The pin holds the entries the code writes since `1ab2b09`, each re-derived where a change
said it must and every other entry checked unchanged: the reference-first indel stamp and
panel placement record (#381, ADR 0079), `n_missing_se_out_of_range` and the completion's
`se_out_of_range` (#338, ADR 0068), the 0.3.0 sidecars (#467, #468, ADR 0105), no tier
`abs_z` or `p_value` (#471, ADR 0102), each row's `source_alid` (#449), the panel fields of
`provenance.completion` (#327; a fixture panel's gzip header holds no time, so its digest is
the same on every run), and the `effect_consistency` columns (#510). The other completions
`1ab2b09` pinned were retired with their tests (#534).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import test_ragged_completion as trc
import test_ragged_completion_keeps_observed_se as keeps
from region_tables import NO_SIGNIFICANT_REGIONS, with_regions
from store_digest import GOLDEN, matches_pin
from stored_rows import stored_rows

from opengwasdb.completion.ld_panel import PanelSource
from opengwasdb.completion.options import CompletionOptions
from opengwasdb.layouts.ragged.build_besd import build_ragged_from_besd
from opengwasdb.layouts.ragged.complete import complete_ragged_store
from opengwasdb.variants.axis import VariantAxis

# The fixtures these pins reuse, bound here so pytest finds them.
completions = keeps.completions

#: The panel-only variants of the overlapping-block panel. Blocks A and B are one
#: block written twice, so both fill `AGREED` with one value; block C also holds
#: `DISPUTED`, with its own LD, so its fill there disagrees with theirs.
AGREED = "1:1050500:C:T"
DISPUTED = "1:1125000:A:G"


#: Each completion fixture's (source, panel), by its completed Store, for the counts
#: check (`completion_counts`).
_INPUTS: dict[Path, tuple[Path, Path]] = {}


def _ragged_totals(result) -> dict[str, int]:
    return {
        name: int(getattr(result, name))
        for name in ("n_variants", "n_analyses", "n_associations", "n_imputed", "n_missing")
    }


def _observed_rich(root: Path) -> Path:
    out = root / "rich_obs.opengwasdb"
    build_ragged_from_besd(
        trc._make_rich_besd_fixture(root), out, store_id="test", release_id="obs-v1",
        tissue="Blood", association_coverage="cis_and_signals",
    )
    return out


def _overlapping_panel(root: Path) -> Path:
    """Three chr-1 blocks over the rich fixture's variants (`AGREED`, `DISPUTED`).

    The seeds are ones whose LD imputes both variants in A and B and `DISPUTED`
    in C: at 1ab2b09 the completion logs three fills disagreeing at `DISPUTED`.
    """
    observed = [(alid, eaf, bp) for alid, eaf, bp in trc._RICH_OBSERVED]
    agreed, disputed = (AGREED, 0.40, 1_050_500), (DISPUTED, 0.25, 1_125_000)
    blocks = {
        "900000-1200000": (sorted([*observed, agreed, disputed], key=lambda r: r[2]), 4),
        "900000-1250000": (sorted([*observed, agreed, disputed], key=lambda r: r[2]), 4),
        "900000-1210000": (sorted([*observed, disputed], key=lambda r: r[2]), 54),
    }
    chromosome = root / "panel" / "EUR" / "1"
    chromosome.mkdir(parents=True)
    for name, (rows, seed) in blocks.items():
        scratch = root / "scratch" / name
        keeps._write_panel(scratch, rows, seed)
        for suffix in (".tsv", ".ldeig.npz"):
            (scratch / f"skewed{suffix}").rename(chromosome / f"{name}{suffix}")
    return root / "panel"


@pytest.fixture(scope="module")
def overlapping_completion(tmp_path_factory: pytest.TempPathFactory):
    root = tmp_path_factory.mktemp("identity-overlap")
    dst = root / "comp.opengwasdb"
    source = with_regions(_observed_rich(root), NO_SIGNIFICANT_REGIONS)
    panel = _overlapping_panel(root)
    result = complete_ragged_store(
        source, dst, PanelSource(panel, ancestry="EUR"),
        CompletionOptions(min_cor=0.0, release_id="comp-v1"), cis_window_bp=500_000,
    )
    _INPUTS[dst] = (source, panel)
    return dst, _ragged_totals(result)


def _pins() -> dict:
    import json

    return json.loads(GOLDEN.read_text(encoding="utf-8"))


def test_the_pins_are_not_vacuous():
    """The pinned release holds imputed and missing cells, and its panel placed every
    row."""
    completion = _pins()["ragged_residual"]["store"]["manifest.json"]["provenance"]["completion"]
    assert completion["n_imputed"] > 0 and completion["n_missing"] > 0
    assert _unplaced(completion) == {}


def _completion_record(store: Path) -> dict:
    """A completed release's `provenance.completion`."""
    import json

    manifest = json.loads((store / "manifest.json").read_text(encoding="utf-8"))
    return manifest["provenance"]["completion"]


def _unplaced(completion: dict) -> dict[tuple[str, str], int]:
    """The panel rows a completion record says were not placed, by kind and reason."""
    counts = {
        **{("snv", reason): n for reason, n in completion["panel_snvs_unplaced"].items()},
        **{("indel", reason): n for reason, n in completion["panel_indels"]["unplaced"].items()},
    }
    return {key: n for key, n in counts.items() if n}


def test_the_overlapping_blocks_fill_one_variant_twice(overlapping_completion):
    """Both D5 outcomes are reached: `AGREED` is imputed once, and `DISPUTED`,
    which the blocks disagree on, is held missing."""
    store, _ = overlapping_completion
    assert _unplaced(_completion_record(store)) == {}, "the panel must place every row"
    rows = stored_rows(store, 0)
    axis = VariantAxis(store)
    try:
        alids = [
            axis.by_index(int(v), expect_space=axis.index_space).alid for v in rows.variant_index
        ]
    finally:
        axis.close()
    at = {alid: i for i, alid in enumerate(alids)}
    assert np.isfinite(rows.z[at[AGREED]]), "the agreeing fills must be one imputed cell"
    assert np.isnan(rows.z[at[DISPUTED]]), "the disagreeing fills must all be dropped"


def test_a_residual_completion_matches_its_pin(completions):
    completed = completions.runs["in_range"]
    matches_pin("ragged_residual", completed.path, {"n_imputed": int(completed.n_imputed)})


