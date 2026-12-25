"""Shared query-shape construction and RSS probing for the full-scale benchmarks.

The ukb-b (OGS-00009), Reference-Completed (OGS-00010) and FinnGen R13
(OGS-00016) benchmarks time the same seven query shapes on the same
fresh-interpreter RSS probe, so their reports are comparable. Holding the shape
construction and the probe contract in one place is what keeps them from
drifting into almost-the-same queries: a selection, a seed or a shape renamed
in one harness would otherwise silently change what the others measured
(issue #241). #240's store-comparison harness builds on this module.

The harness-specific half stays with each script: which Store Release to open,
which Analysis and region drive the shapes, and the extra argv the fresh
interpreter needs. `benchmarks/_rss.py` owns the probe mechanics; this module
owns what is probed and how the argv that re-invokes a probe is shaped.
"""

from __future__ import annotations

import argparse
import gc
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from benchmarks import _hm3
from benchmarks._rss import sample_query
from opengwasdb.query import query_store
from opengwasdb.store_reader.manifest import StoreManifest
from opengwasdb.validation.rules.variants import identity

# The random-lookup shapes keep their historical sizes and seed. The committed
# OGS-00009 and OGS-00016 artifacts were measured with `default_rng(0)` drawing
# this many variants and Analyses, so changing either would make a re-run
# incomparable with them rather than a reproduction of them (issue #241).
RANDOM_AXIS_SIZE = 100
LOOKUP_NARROW_AXIS_SIZE = 10
GENOME_WIDE = 5e-8

# What the two random-lookup shapes query, in the order the reports describe
# them. Recorded in the OGS-00009 and OGS-00016 artifacts, so it lives with the
# shapes rather than being restated per harness (issue #241).
RANDOM_LOOKUP_SHAPES = [
    {"n_variants": LOOKUP_NARROW_AXIS_SIZE, "n_analyses": RANDOM_AXIS_SIZE},
    {"n_variants": RANDOM_AXIS_SIZE, "n_analyses": LOOKUP_NARROW_AXIS_SIZE},
]


def resolve_axis_selections(
    axis: Any,
    analyses: dict[int, dict[str, Any]],
    n_variants: int,
    n_analyses: int,
) -> tuple[list[str], list[str]]:
    """The random-lookup variant keys and Analysis ids the shapes query.

    A variant's key is its `identity`: its CPRA on a 0.4.0 Store, its ALID on
    an earlier one. The selection's `*_alid*` names predate 0.4.0 and are kept,
    so recorded selections and the release report's anchors still read.

    Draw order is part of the measurement: variants first, then Analyses, from
    one `default_rng(0)`. Callers pass the axis sizes explicitly rather than
    reading them off `axis`, because the OGS-00010 probe re-derives the
    OGS-00009 selections against the *source* release's recorded sizes.
    """
    rng = np.random.default_rng(0)
    random_alids = [
        identity(record)
        for record in (
            axis.by_index(int(v), expect_space=axis.index_space)
            for v in rng.choice(n_variants, size=RANDOM_AXIS_SIZE, replace=False)
        )
        if record is not None
    ]
    random_analyses = [
        analyses[int(a)]["analysis_id"]
        for a in rng.choice(n_analyses, size=RANDOM_AXIS_SIZE, replace=False)
    ]
    return random_alids, random_analyses


def strongest_hit_window(
    q: Any, hits: Any, analysis_index: int, half_width: int = 500_000
) -> tuple[Any, int, float, int, int] | None:
    """The strongest of one Analysis's `hits` (an imputed one if it has any): its variant
    record, `variant_index` and z, and the window `half_width` each side of it; None if
    the Analysis has no hit. The record is read in the hits' own variant space."""
    mask = (hits["analysis_index"] == analysis_index) & (
        hits["association_status"] == "imputed"
    )
    if not np.any(mask):
        mask = hits["analysis_index"] == analysis_index
    if not np.any(mask):
        return None
    strongest = int(np.argmax(np.abs(hits["z"][mask])))
    variant_index = int(hits["variant_index"][mask][strongest])
    center = q._variant_axis.by_index(variant_index, expect_space=hits.variant_space)
    start = max(1, int(center.position) - half_width)
    return (center, variant_index, float(hits["z"][mask][strongest]), start,
            int(center.position) + half_width)


def regional_alids(axis: Any, region: tuple[str, int, int]) -> list[str]:
    """The variant keys (`identity`) of one chromosome window, in axis order."""
    rows = axis.range_indices(*region)
    return [
        identity(record)
        for record in (axis.by_index(int(row), expect_space=axis.index_space) for row in rows)
        if record is not None
    ]


def resolve_dense_alids(dense_axis: Any, n_dense_variants: int) -> list[str]:
    """The random-lookup variant ALIDs drawn from a Hybrid's Dense Component.

    The variant half of `resolve_axis_selections`, against the panel's own axis
    rather than the shared one: an off-axis ALID has no Dense row, so a draw
    over the shared axis would silently ask a smaller question than the shared
    shapes do. The draw itself -- `default_rng(0)`, `RANDOM_AXIS_SIZE` variants
    -- is the same, so a re-run reproduces it.
    """
    rng = np.random.default_rng(0)
    return [
        identity(record)
        for record in (
            dense_axis.by_index(int(v), expect_space=dense_axis.index_space)
            for v in rng.choice(n_dense_variants, size=RANDOM_AXIS_SIZE, replace=False)
        )
        if record is not None
    ]


def dense_axis_size(q: Any) -> int:
    """How many variants the Dense Component holds: the panel map's length."""
    panel = getattr(q, "_dense_to_shared", None)
    if panel is not None:
        return int(len(panel))
    return int(q._dense._variant_axis.n_variants)


def dense_component_query_patterns(
    q: Any,
    *,
    exposure: str,
    region: tuple[str, int, int],
    random_analyses: list[str],
    dense_random_alids: list[str] | None = None,
) -> dict[str, Callable[[], dict[str, np.ndarray]]]:
    """The four shapes only a Hybrid Store's Dense Component can answer.

    A Hybrid lookup is not a panel lookup: it resolves every identifier on the
    shared axis and searches each requested Analysis's Overflow segment as
    well, and a Hybrid regional PheWAS walks a window that only partly lies on
    the panel. Both are what a Hybrid costs, and neither is what a reader who
    queries the reference axis alone pays -- the Dense Component is the whole
    answer for them. These twins ask the same exposure, region and Analyses
    of the component directly (`q._dense`), so a report can put the two beside
    each other instead of attributing the shared-axis and Overflow work to the
    panel.

    Returns `{}` when `q` has no Dense Component (a Dense or Ragged Store):
    there is no second number to report there. A Dense or Ragged Store's plain
    `lookup`/`range_phewas` already is the panel query.

    `dense_random_alids` pins the variant draw. The generic two-Store harness
    resolves it once against its first store and passes it here, so an RSS
    probe and a second store ask for the identical identifiers rather than a
    fresh draw -- `resolve_dense_alids` would reproduce the draw, but only for
    a store whose panel is the same size.
    """
    dense = getattr(q, "_dense", None)
    if dense is None:
        return {}
    if dense_random_alids is None:
        dense_random_alids = resolve_dense_alids(dense._variant_axis, dense_axis_size(q))
    regional = regional_alids(dense._variant_axis, region)
    return {
        "regional_dense_only": lambda: dense.range_phewas(*region),
        "regional_one_analysis_dense_only": lambda: dense.lookup(regional, [exposure]),
        "random_lookup_10_variants_100_analyses_dense_only": lambda: dense.lookup(
            dense_random_alids[:LOOKUP_NARROW_AXIS_SIZE], random_analyses
        ),
        "random_lookup_100_variants_10_analyses_dense_only": lambda: dense.lookup(
            dense_random_alids, random_analyses[:LOOKUP_NARROW_AXIS_SIZE]
        ),
    }


def common_query_patterns(
    q: Any,
    *,
    exposure: str,
    phewas_alid: str,
    region: tuple[str, int, int],
    random_alids: list[str],
    random_analyses: list[str],
    regional: list[str] | None = None,
) -> dict[str, Callable[[], dict[str, np.ndarray]]]:
    """The seven shapes every full-scale dense benchmark times.

    The region is resolved against `q` here, but the random selections are
    captured rather than drawn, so the OGS-00010 harness can pass the ALIDs it
    re-derived from the source release. `regional` overrides the region's
    ALIDs for `regional_one_analysis`: two Stores with different axes resolve
    one window to different variants, so a two-Store comparison passes the
    ALIDs both carry (#312).
    """
    if regional is None:
        regional = regional_alids(q._variant_axis, region)
    return {
        "bulk": lambda: q.analysis(exposure),
        "phewas": lambda: q.phewas(phewas_alid),
        "regional": lambda: q.range_phewas(*region),
        "regional_one_analysis": lambda: q.lookup(regional, [exposure]),
        "tophits": lambda: q.top_hits(analysis_id=exposure, threshold=GENOME_WIDE),
        "random_lookup_10_variants_100_analyses": lambda: q.lookup(
            random_alids[:LOOKUP_NARROW_AXIS_SIZE], random_analyses
        ),
        "random_lookup_100_variants_10_analyses": lambda: q.lookup(
            random_alids, random_analyses[:LOOKUP_NARROW_AXIS_SIZE]
        ),
    }


def build_query_patterns(
    q: Any,
    analyses: dict[int, dict[str, Any]],
    n_variants: int,
    n_analyses: int,
    *,
    exposure: str,
    phewas_alid: str,
    region: tuple[str, int, int],
) -> dict[str, Callable[[], dict[str, np.ndarray]]]:
    """The common shapes for a harness that draws its selections from `q` itself."""
    random_alids, random_analyses = resolve_axis_selections(
        q._variant_axis, analyses, n_variants, n_analyses
    )
    return common_query_patterns(
        q,
        exposure=exposure,
        phewas_alid=phewas_alid,
        region=region,
        random_alids=random_alids,
        random_analyses=random_analyses,
    )


def measure_hm3_extract(query: Any, analysis_id: str, **kwargs: Any) -> dict[str, Any]:
    """The per-Store HM3 extraction record every generic benchmark emits (#272).

    The optional derived-artifact shape that sits alongside the seven timed
    shapes: it is a *record*, not one of the `common_query_patterns` callables,
    because a Store without a usable `hm3` Indexed Variant Subset has no result
    to time or digest and must report a non-failing status instead. All five
    full-scale harnesses and `benchmark_store_comparison.py` call this one seam
    (accepted keyword arguments are `store_path` and `reps`), so the record
    below is the stable contract the release-side report
    (`opengwas/opengwasdb-stores#212`) consumes.

    The record always carries `subset`, `status` and `detail`. `status` is one
    of:

    - `measured`: the Store publishes a structurally valid `hm3` subset and its
      extraction was timed; the record additionally carries `analysis_id`,
      `first_read_ms`, `median_ms`, `p95_ms`, `reps`, `result_count`,
      `warm_result_count`, and the subset's recorded counts and provenance
      (`subset_n_variants`, `subset_n_analyses`, `subset_requested_count`,
      `subset_resolved_count`, `subset_absent_count`,
      `subset_reference_assembly`, `subset_input_sha256`). No timing key is
      present otherwise, so a consumer cannot read a non-measurement as a
      zero-row result.
    - `missing`: no subset named `hm3` is published on a Store that has a Dense
      Component.
    - `not_applicable`: the Store is Ragged-only; an Indexed Variant Subset is
      Dense-only.
    - `unsupported`: a published group whose *declared* subset schema or encoding
      kind this build cannot read (forward compatibility).

    `missing`, `not_applicable` and `unsupported` never fail the run. A `hm3`
    group that is present and structurally corrupt, damaged or stale raises
    (`classify_hm3`), and an extraction failure on a present, valid subset
    propagates -- a broken index is never reported as absent.
    """
    return _hm3.measure_hm3_extract(query, analysis_id, **kwargs)


def report_hm3_extract(
    query: Any,
    analysis_id: str,
    *,
    store_path: str | Path | None = None,
    reps: int = 5,
    label: str | None = None,
) -> dict[str, Any]:
    """Measure HM3, print one status line, and return the same record.

    The console sibling of `measure_hm3_extract`: every harness prints the
    status so a run log shows it beside the seven timed shapes, and sharing the
    one formatter keeps the wording from drifting between reports.
    """
    record = measure_hm3_extract(query, analysis_id, store_path=store_path, reps=reps)
    prefix = f"[{label}] " if label is not None else ""
    print(f"{prefix}HM3 extract: status={record['status']} {record['detail']}", flush=True)
    return record


def measure_shape_rss(
    build_patterns: Callable[[], dict[str, Callable[[], Any]]],
    shape: str,
    *,
    release_patterns: bool = True,
) -> dict[str, float]:
    """Build and run one shape in this interpreter and return its RSS record.

    `build_patterns` is called *inside* this frame so this frame owns the only
    reference to the mapping. If a caller built the mapping itself and passed
    it in, its own reference would survive the `del` below and keep every other
    shape's closures — and the selections they captured — alive while
    `sample_query` measures the baseline.

    By default the mapping is then dropped and collected before sampling, so
    `baseline_mb` reflects the store plus this shape's own inputs only. The
    OGS-00010 harness passes `release_patterns=False` to keep its historical
    probe, which sampled `patterns[shape]` with the complete mapping still
    alive and collected no garbage. Its release-comparison report is a
    different measurement from the OGS-00009/FinnGen one — normalising it is a
    benchmark change that needs its own evidence, not a silent side effect of
    this refactor (issue #241).
    """
    patterns = build_patterns()
    fn = patterns[shape]
    if release_patterns:
        del patterns
        gc.collect()
    record = sample_query(fn)
    record["query"] = shape
    return record


def emit_rss_probe(
    args: argparse.Namespace,
    measure: Callable[[argparse.Namespace, str], dict[str, float]],
) -> bool:
    """Handle the internal `--rss-shape` re-invocation, in a fresh interpreter.

    The parent re-runs the script once per shape because a query's intermediate
    buffers are freed before it returns, so its peak RSS cannot be read in the
    parent after another shape has run. Returns True when the probe record was
    printed and the caller should stop.
    """
    if not args.rss_shape:
        return False
    print(json.dumps(measure(args, args.rss_shape)))
    return True


def add_common_args(ap: argparse.ArgumentParser) -> None:
    """The argv every full-scale dense benchmark accepts."""
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--skip-rss", action="store_true", help="skip the per-shape RSS probes")
    ap.add_argument(
        "--rss-shape", default=None, help="internal: measure one shape's RSS and exit"
    )


def open_benchmark_store(store: Path) -> tuple[Any, StoreManifest]:
    """Open a Store Release and its manifest together, for a normal (non-probe) run."""
    return query_store(store), StoreManifest.load(store)


def probe_variant_alid(
    query: Any, *, off_panel: bool | None = None, samples: int = 2000
) -> str | None:
    """The key (`identity`) of a variant the store holds rows for, found in bounded time.

    Deliberately *not* `query.variants_table()`: on OGS-00011's shared axis that
    materialises a ~164,000,000-record dict and is a memory bomb (#252 step 5).
    The variant axis is asked by index instead -- `O(samples)` probes, each one
    `by_index` or one offsets read -- so a full-scale store costs a few MB, not
    tens of GB.  `off_panel` narrows to a Hybrid's Overflow or Dense side; a
    standalone Ragged component has no panel, so it is ignored there.
    """
    axis = query._variant_axis
    n_variants = int(axis.n_variants)
    if n_variants == 0:
        return None
    step = max(1, n_variants // max(1, samples))
    candidates = list(range(0, n_variants, step))
    on_panel = getattr(query, "_shared_is_on_panel", None)
    if off_panel is not None and on_panel is not None:
        wanted = [i for i in candidates if bool(on_panel(i)) != bool(off_panel)]
        candidates = wanted or candidates
    if off_panel is False and candidates:
        # An on-panel variant: the Dense Component holds its rows, the Overflow
        # index does not, so the row probe below would find nothing and wander.
        return identity(axis.by_index(candidates[0], expect_space=axis.index_space))
    reader = getattr(query, "_by_variant", None)
    if reader is not None:
        for index in candidates:
            start, end = reader.rows_for_variant(index, expect_space=reader.index_space)
            if end > start:
                return identity(axis.by_index(index, expect_space=axis.index_space))
    return identity(axis.by_index(candidates[-1], expect_space=axis.index_space))


def start_benchmark(
    parser: argparse.ArgumentParser,
    measure: Callable[[argparse.Namespace, str], dict[str, float]],
) -> tuple[argparse.Namespace, Any, StoreManifest]:
    """Parse argv, honour an internal RSS probe, then open the Store Release.

    A probe re-invocation prints its one JSON record and exits before a store is
    opened; a normal run gets the parsed args, the query handle and the manifest
    back. Harnesses whose argv has no pre-store mode (the OGS-00010 and FinnGen
    benchmarks) use this directly; the ukb-b (OGS-00009) harness, which has a
    top-hits experiment to handle first, calls the two steps itself. The
    per-shape RSS probe is different again: it must own the only patterns
    reference (see `measure_shape_rss`).
    """
    args = parser.parse_args()
    if emit_rss_probe(args, measure):
        raise SystemExit(0)
    q, plan = open_benchmark_store(args.store)
    return args, q, plan
