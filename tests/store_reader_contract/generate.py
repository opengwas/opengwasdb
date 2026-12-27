"""Generate the Store Reader contract bundle (#474): its releases and what each answers.

Run from the opengwasdb repository root; it rewrites `releases/`, `expected/` and
`VERSION` beside this file, and nothing else:

    pixi run -e dev python tests/store_reader_contract/generate.py

It builds the releases with the test suite's own fixture builders, so it runs in
opengwasdb only: the six `store_reader_digests.build_releases` releases (the
`digest_releases` session fixture) and the three `one_source_releases.LAYOUTS` ones
(`range_releases`). Then it plants, through the helpers the tests already plant with,
what no build writes in so small a release (`PLANTINGS`): ALIDs over 100 bytes and at
each length an ALID index searches differently, rows with no rsID, an rsID naming the
variants of one site, lifted variants and an Indexed Variant Subset. Then the two states
a reader still meets that no release the validator passes holds (`LEGACY_STATES`): an
infinite SE and a Top-Hit tier without per-Analysis offsets. Last it asks each release
every question (`opengwasdb.store.query_digests`) through the Store Reader, and writes
the answers to `expected/<release>.json`.

**Byte for byte.** Two runs write the same bytes (`tests/test_store_reader_contract_bundle.py`
holds it). A build stamps the time it ran and, in a Ragged build's provenance, the path it
read its sources from; an Indexed Variant Subset also records the package version that
built it. No build takes these as an input, so `normalise` re-stamps them once the
release is built, as `format_0_2_3.as_0_2_3` re-stamps a `format_version`: every
`created_at` is `STAMP`, every `builder_version` is `BUILDER_VERSION` and the build root
is `BUILD_ROOT`, and it refuses a release in which any of the originals is left. A version
a 0.4.0 build hashes, which no re-stamping can reach, is fixed before the build instead
(`pinned_version`).
Threaded Blosc writes a chunk's blocks in the order its threads finish (#243), and c-blosc
reads `BLOSC_NTHREADS` at every compression. And the package must run on the locked
environment's numpy: a numpy in the user's site-packages shadows it unless
`PYTHONNOUSERSITE=1`, and moved Reference Completion's quality statistics, which
`index.sqlite` holds, in their last bits (numpy 2.3.5 there, 2.4.6 locked, on the node
this was written on). So the generator runs in `PINNED_ENVIRONMENT`, the test task's own
(`pixi run -e dev test`) with one Blosc thread: `main` re-executes itself in it.
"""

from __future__ import annotations

import contextlib
import csv
import json
import os
import re
import shutil
import sys
import tempfile
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

BUNDLE = Path(__file__).resolve().parent
REPOSITORY = BUNDLE.parents[1]
for _path in (REPOSITORY / "tests", REPOSITORY, BUNDLE):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

#: The bundle's own version: raised whenever a release or an expected answer changes.
BUNDLE_VERSION = "8"
#: The `format_version` every release of the bundle is.
FORMAT_VERSION = "0.3.0"
#: What `normalise` stamps in place of each build's time, version and build root.
STAMP = "2026-11-24T00:00:00+00:00"
BUILDER_VERSION = "store-reader-contract"
BUILD_ROOT = "/store-reader-contract/build"

#: The `digest_releases`, and the `range_releases` by their layout.
DIGEST_RELEASES = (
    "dense_observed", "dense_completed", "ragged_observed", "ragged_completed",
    "hybrid_observed", "hybrid_completed",
)
RANGE_RELEASES = {"dense_ranges": "dense", "ragged_ranges": "ragged", "hybrid_ranges": "hybrid"}
#: The Hybrid release with an Overflow-only Analysis (`overflow_only_hybrid`, #496).
OVERFLOW_ONLY_RELEASE = "hybrid_overflow_only"
#: The Dense release of the same four Analyses (`overflow_only_dense`): the standalone Rho
#: Matrix with an interior estimate. The digest releases' two Analyses are near-identical,
#: so their off-diagonal Rho is 1.0, which a reader returning the diagonal for every pair
#: would also answer.
INTERIOR_RHO_RELEASE = "dense_rho"

#: The Rho Matrix each release carries (`build_rho`), by the options `build-dense-rho` is
#: given: the digest releases' two Analyses clear a support floor of two over one thinned
#: variant a base pair, at the Z threshold 2.0 their null Z do not all fall under.
DIGEST_RHO = {"window_bp": 1, "z_thresh": 2.0, "min_nulls": 2}

#: The ALID lengths, in bytes, `relabel_long_alids` gives one row each: either side of the
#: ALID sidecar's 24-byte key and of the 0.2 series' 32-byte slot
#: (`ogquery.digests.PROBED_ALID_LENGTHS`), and two over 100.
LONG_ALID_LENGTHS = (23, 24, 25, 32, 33, 101, 160)
#: The rsIDs `name_rsids` plants on a digest release's first rows: two rows with none, and
#: a cell naming two rsIDs, which is one name, whole (spec §19).
PLANTED_RSIDS = (None, None, "rs77;rs78")
#: The Indexed Variant Subset the Dense and Hybrid digest releases carry: every third row.
SUBSET = "contract"
#: The Top-Hit tier the completed releases store without `analysis_offsets`.
OFFSETLESS_TIER = "p_5e_04"


def _overflow_only_fixture(root: Path) -> Path:
    from overflow_only_hybrid import overflow_only_hybrid

    return overflow_only_hybrid(root)


def _interior_rho_fixture(root: Path) -> Path:
    from overflow_only_hybrid import overflow_only_dense

    return overflow_only_dense(root)


#: The releases built from `overflow_only_hybrid`'s four Analyses, by their builders (the
#: fixture module is a test's, so it is imported when one is built).
RHO_FIXTURES: dict[str, Callable[[Path], Path]] = {
    OVERFLOW_ONLY_RELEASE: _overflow_only_fixture,
    INTERIOR_RHO_RELEASE: _interior_rho_fixture,
}


def build(root: Path) -> dict[str, Path]:
    """The ten releases, as the builders write them, under `root`."""
    from one_source_releases import LAYOUTS
    from store_reader_digests import build_releases

    built = build_releases(root / "digest")
    for name, layout in RANGE_RELEASES.items():
        built[name] = LAYOUTS[layout](_fresh(root / "ranges" / layout))
    for name, fixture in RHO_FIXTURES.items():
        built[name] = fixture(_fresh(root / name))
    return built


def _fresh(path: Path) -> Path:
    path.mkdir(parents=True)
    return path


# ── what each release is given ─────────────────────────────────────────────────────


def _axis_records(release: Path) -> list[Any]:
    from opengwasdb.variants.axis import VariantAxis

    axis = VariantAxis(release)
    try:
        return axis.all()
    finally:
        axis.close()


def _rewrite_axis(release: Path, records: list[Any], rename: dict[int, Any]) -> None:
    """Rewrite `release`'s Variant Axis with the rows of `rename` respelt, every rsID and
    `source_alid` kept by row."""
    from opengwasdb.variants import CanonicalVariant, write_variant_axis

    variants = [
        rename.get(
            r.variant_index,
            CanonicalVariant(r.chromosome, r.position, r.effect_allele, r.other_allele),
        )
        for r in records
    ]
    write_variant_axis(
        release,
        variants,
        {v.alid: r.rsid for v, r in zip(variants, records, strict=True) if r.rsid},
        [r.source_alid for r in records],
    )


def relabel_long_alids(release: Path) -> dict[int, str]:
    """Respell one row at each of `LONG_ALID_LENGTHS` as an insertion of that ALID length,
    spread over the axis, at a position no other row holds. Its cells are unchanged: the
    reader resolves a row by its identity, and the grid is addressed by row. Returns the
    new ALIDs by row."""
    from opengwasdb.variants import CanonicalVariant

    records = _axis_records(release)
    positions = [(r.chromosome, r.position) for r in records]
    alone = [
        i for i in range(1, len(records) - 1) if positions.count(positions[i]) == 1
    ]
    assert len(alone) >= len(LONG_ALID_LENGTHS), f"{release}: too few rows to respell"
    chosen = np.linspace(0, len(alone) - 1, len(LONG_ALID_LENGTHS) + 2)[1:-1].round()
    rename = {}
    for at, length in zip(chosen.astype(int), LONG_ALID_LENGTHS, strict=True):
        r = records[alone[at]]
        head = f"{r.chromosome}:{r.position}:A:"
        inserted = "A" + ("ACGT" * 64)[: length - len(head) - 1]
        variant = CanonicalVariant(r.chromosome, r.position, "A", inserted)
        assert len(variant.alid.encode()) == length, (variant.alid, length)
        rename[r.variant_index] = variant
    _rewrite_axis(release, records, rename)
    return {row: v.alid for row, v in rename.items()}


def name_rsids(release: Path) -> dict[str, str]:
    """Give every row an rsID but `PLANTED_RSIDS`' first rows (`rsid_releases.with_rsids`)."""
    from rsid_releases import with_rsids

    return with_rsids(release, planted=PLANTED_RSIDS)


def name_site_rsids(release: Path) -> dict[str, str]:
    """A range release's rsIDs: the first two of the three variants at 1:5000 share one,
    the third has none, and every other row has its own (`rsid_releases.rsid_names`)."""
    from rsid_releases import rewrite_with_rsids, rsid_names

    records = _axis_records(release)
    site = [r.alid for r in records if (r.chromosome, r.position) == ("1", 5000)]
    assert len(site) == 3, f"{release}: the site 1:5000 must hold three variants, not {site}"
    names = rsid_names([r.alid for r in records])
    names[site[0]] = names[site[1]] = "rs5000"
    del names[site[2]]
    return rewrite_with_rsids(release, names)


def plant_source_alids(release: Path) -> dict[str, str | None]:
    """`source_alid` in each state: none, the row's own ALID and a lifted one, lifted
    values of 24, 32, 33 and 130 bytes among them (`test_source_alid_sidecar.plant`)."""
    from test_source_alid_sidecar import plant

    return plant(release)


#: The association `plant_infinite_se` gives an infinite SE: its ALID and Analysis column.
INFINITE_SE_CELL = ("1:1000:A:G", 0)


def plant_infinite_se(release: Path) -> int:
    """`+inf` as the SE of `INFINITE_SE_CELL`, in the grid and in every Top-Hit tier that
    holds it, as a build before format 0.2.3 wrote an SE above float16's range (spec §19):
    its `beta`, `pval` and `log10_p` are NaN. Only a release whose SE plane is float16 can
    hold it (`plane_edits`; a residual plane's codec refuses it, #338). Returns its row."""
    import plane_edits
    import zarr

    from opengwasdb.store.open import open_store
    from opengwasdb.store_reader.encoding.planes import DenseSePlane

    alid, column = INFINITE_SE_CELL
    row = next(r.variant_index for r in _axis_records(release) if r.alid == alid)
    opened = open_store(release)
    assert opened.manifest.encoding.se.kind == "float16", opened.manifest.encoding.se
    plane_edits.patch(
        opened.arrays(mode="r+"), opened.manifest.encoding, DenseSePlane,
        np.array([row]), np.array([column]), np.array([np.inf], dtype=np.float32),
    )
    tiers = zarr.open_group(release / "data.zarr" / "top_hits", mode="r+")
    held = 0
    for name in sorted(tiers.group_keys()):
        tier = tiers[name]
        at = np.flatnonzero(
            (tier["variant_index"][:] == row) & (tier["analysis_index"][:] == column)
        )
        for k in at.tolist():
            tier["se"][k] = np.float32(np.inf)
        held += len(at)
    assert held, f"{release}: no tier holds {alid}, so the plant would not reach top_hits"
    return row


def build_subset(release: Path) -> int:
    """Publish `SUBSET`, every third of the Dense Component's rows, the long ALIDs among
    them where they fall on one. Returns how many rows it names."""
    from opengwasdb.layouts.dense.indexed_subsets import build_indexed_subset

    records = _axis_records(release)
    mapped = release / "dense" / "dense_to_shared.npy"
    rows = np.load(mapped).tolist() if mapped.exists() else list(range(len(records)))
    alids = [records[row].alid for row in rows[::3]]
    listing = release.parent / f"{release.name}.{SUBSET}.alid.txt"
    listing.write_text("".join(f"{alid}\n" for alid in alids), encoding="utf-8")
    manifest = json.loads((release / "manifest.json").read_text(encoding="utf-8"))
    build_indexed_subset(
        release, SUBSET, listing, reference_assembly=manifest["reference_assembly"], n_workers=1
    )
    return len(alids)


def drop_analysis_offsets(release: Path) -> list[Path]:
    """Remove `analysis_offsets` from `OFFSETLESS_TIER` in every component: a tier written
    before per-Analysis offsets, which every layout still answers one Analysis from (spec
    §18). Returns the tiers changed."""
    changed = []
    for component in (release, release / "dense"):
        tier = component / "data.zarr" / "top_hits" / OFFSETLESS_TIER
        if (tier / "analysis_offsets").is_dir():
            shutil.rmtree(tier / "analysis_offsets")
            changed.append(tier)
    assert changed, f"{release}: no {OFFSETLESS_TIER} tier carries analysis_offsets"
    return changed


def build_rho(release: Path) -> dict[str, Any]:
    """`_build_rho` on a digest release, with `DIGEST_RHO`: no Overflow-only Analysis."""
    return _build_rho(release, DIGEST_RHO, overflow_only=None)


def build_overflow_only_rho(release: Path) -> dict[str, Any]:
    """`_build_rho` on `OVERFLOW_ONLY_RELEASE`, with the options its fixture is built for:
    `trait_c`, the third Analysis, is Overflow-only."""
    from overflow_only_hybrid import ANALYSES, OVERFLOW_ONLY, RHO_OPTIONS

    return _build_rho(release, RHO_OPTIONS, overflow_only=[ANALYSES.index(OVERFLOW_ONLY)])


def build_interior_rho(release: Path) -> dict[str, Any]:
    """`_build_rho` on `INTERIOR_RHO_RELEASE`, with its fixture's options: a Dense release."""
    from overflow_only_hybrid import RHO_OPTIONS

    return _build_rho(release, RHO_OPTIONS, overflow_only=None)


def _build_rho(
    release: Path, options: dict[str, Any], overflow_only: list[int] | None
) -> dict[str, Any]:
    """Build `release`'s Rho Matrix with `opengwasdb build-dense-rho`: a Dense release's own,
    or a Hybrid release's in its Dense Component, which records its Overflow-only Analyses
    (#496). Returns what it must hold to answer anything: a finite Rho and, for the
    Hybrid release with an Overflow-only Analysis, that Analysis recorded."""
    import zarr

    from opengwasdb.layouts.dense.rho import build_dense_rho
    from opengwasdb.store_reader.rho import OVERFLOW_ONLY_ATTR

    build_dense_rho(release, **options, n_workers=1)
    component = release / "dense" if (release / "dense").is_dir() else release
    group = zarr.open_group(component / "data.zarr" / "rho", mode="r")
    rho = np.asarray(group["rho"][:])
    assert np.isfinite(rho).any(), f"{release}: no pair has a Rho, so the matrix proves nothing"
    assert int(np.asarray(group["n_null"][:]).max()) > 0, f"{release}: no pair has null support"
    recorded = group.attrs.get(OVERFLOW_ONLY_ATTR)
    expected = overflow_only if overflow_only is not None else recorded
    assert recorded == expected, (release, recorded, overflow_only)
    assert overflow_only is not None or not recorded, (release, recorded)
    return {"rho": rho.tolist(), "overflow_only": recorded}


#: What each release is given, in order: the axis first, then what reads it. Each leaves
#: a release the validator passes, so its 0.2.3 form rewrites (the parity test).
PLANTINGS: dict[str, tuple[Callable[[Path], Any], ...]] = {
    "dense_observed": (
        relabel_long_alids, name_rsids, plant_source_alids, build_subset, build_rho
    ),
    "dense_completed": (
        relabel_long_alids, name_rsids, plant_source_alids, build_subset, build_rho
    ),
    "ragged_observed": (relabel_long_alids, name_rsids, plant_source_alids),
    "ragged_completed": (relabel_long_alids, name_rsids, plant_source_alids),
    "hybrid_observed": (
        relabel_long_alids, name_rsids, plant_source_alids, build_subset, build_rho
    ),
    "hybrid_completed": (
        relabel_long_alids, name_rsids, plant_source_alids, build_subset, build_rho
    ),
    OVERFLOW_ONLY_RELEASE: (build_overflow_only_rho,),
    INTERIOR_RHO_RELEASE: (build_interior_rho,),
    "dense_ranges": (name_site_rsids,),
    "ragged_ranges": (name_site_rsids,),
    "hybrid_ranges": (name_site_rsids,),
}

#: The states a reader still meets that no release the validator passes holds: an SE
#: above float16's range (stored missing from format 0.2.3, ADR 0068) and a Top-Hit tier
#: without `analysis_offsets` (which every format requires, and the reader answers
#: without, spec §18). Given after `PLANTINGS`; the rewrite refuses to publish either, so
#: the parity test gives them to the rewritten release.
LEGACY_STATES: dict[str, tuple[Callable[[Path], Any], ...]] = {
    "dense_completed": (drop_analysis_offsets,),
    "ragged_completed": (drop_analysis_offsets,),
    "hybrid_completed": (drop_analysis_offsets,),
    "dense_ranges": (plant_infinite_se,),
}


def plant(name: str, release: Path) -> None:
    """Give release `name` its `PLANTINGS`."""
    for planting in PLANTINGS[name]:
        planting(release)


def give_legacy_states(name: str, release: Path) -> None:
    """Give release `name` its `LEGACY_STATES`, if any."""
    for planting in LEGACY_STATES.get(name, ()):
        planting(release)


# ── byte for byte ──────────────────────────────────────────────────────────────────

_STAMPED = re.compile(r'"(created_at|builder_version)": "([^"]*)"')
#: The files `normalise` reads as text; every other file of a release is binary
#: (`.npy`, Zarr chunks, BGZF, SQLite), where a short stamp could match by chance.
_TEXT_SUFFIXES = (".json", ".html", ".tsv")
#: An ISO-8601 time, and an absolute path: what a build records of when and where it ran.
_TIME = re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:[+-]\d{2}:\d{2}|Z)?")
_ABSOLUTE_PATH = re.compile(r"(?<![\w.:/<])/(?:[\w.-]+/)+[\w.-]+")


def normalise(release: Path, build_root: Path) -> None:
    """Re-stamp what a build records of when, by which version and from where it ran
    (module docstring) in every text file of `release`, then refuse the release if any
    text file still holds a time other than `STAMP` or an absolute path other than under
    `BUILD_ROOT` -- whatever field a builder records it in -- or any file, binary
    included, holds the build root."""
    roots = {str(build_root.resolve()), str(build_root)}
    texts = sorted(p for p in release.rglob("*") if p.is_file() and p.suffix in _TEXT_SUFFIXES)
    replacements = dict.fromkeys(roots, BUILD_ROOT)
    for path in texts:
        if path.suffix == ".json":
            for key, value in _STAMPED.findall(path.read_text(encoding="utf-8")):
                replacements[value] = STAMP if key == "created_at" else BUILDER_VERSION
    for kept in (STAMP, BUILDER_VERSION):
        replacements.pop(kept, None)
    for path in texts:
        text = original = path.read_text(encoding="utf-8")
        for old in sorted(replacements, key=len, reverse=True):
            text = text.replace(old, replacements[old])
        if text != original:
            path.write_text(text, encoding="utf-8")
    _require_no_stamp_left(release, texts, roots)


def _require_no_stamp_left(release: Path, texts: list[Path], roots: set[str]) -> None:
    left = _stamps_left(release, texts, roots, stamp=STAMP, path_prefix=BUILD_ROOT)
    assert not left, f"a build's time or path is left in the bundle: {left[:5]}"


def _stamps_left(
    tree: Path, texts: list[Path], roots: set[str], *, stamp: str, path_prefix: str | None
) -> list[tuple[Path, str]]:
    """Each time other than `stamp` and absolute path not under `path_prefix` (none, when
    it is None) in `texts`, and each file of `tree`, binary included, holding a build root."""
    left = []
    for path in texts:
        text = path.read_text(encoding="utf-8")
        left += [(path, t) for t in _TIME.findall(text) if t != stamp]
        left += [
            (path, a) for a in _ABSOLUTE_PATH.findall(text)
            if path_prefix is None or not a.startswith(path_prefix)
        ]
    left += [
        (path, root)
        for path in sorted(p for p in tree.rglob("*") if p.is_file())
        for root in roots
        if root.encode() in path.read_bytes()
    ]
    return left


# ── the bundle ─────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Edition:
    """One bundle the generator writes (#576): the format its releases are, its own
    version, and what each release is given once it is built."""

    bundle_version: str
    format_version: str
    #: What each release is given, in order, by release: every release the bundle holds.
    plantings: dict[str, tuple[Callable[[Path], Any], ...]]
    #: The states given after `plantings` that the validator refuses (`LEGACY_STATES`).
    legacy_states: dict[str, tuple[Callable[[Path], Any], ...]]
    #: What a release is turned into before its plantings (`_contract_format`).
    prepare: Callable[[Path], None]
    #: The releases whose Rho Matrix holds an interior estimate, and those whose Rho
    #: questions name an Overflow-only Analysis (`_require_meaningful_rho`).
    interior_rho: frozenset[str]
    overflow_only: frozenset[str]
    #: A check of each release once normalised, given the build's root.
    check: Callable[[Path, Path], None]


def write_bundle(built: dict[str, Path], build_root: Path, out: Path) -> None:
    """The 0.3.0 bundle (`LEGACY`) to `out` (`write_edition`)."""
    write_edition(LEGACY, built, build_root, out)


def write_edition(
    edition: Edition, built: dict[str, Path], build_root: Path, out: Path
) -> None:
    """Copy each of `built` into `out/releases`, plant it (`edition.plantings`), normalise
    it, and write what it answers to `out/expected` and the bundle's `VERSION`."""
    from contract_reader import answers

    plantings = edition.plantings
    assert set(built) == set(plantings), sorted(set(built) ^ set(plantings))
    for name in ("releases", "expected"):
        shutil.rmtree(out / name, ignore_errors=True)
        (out / name).mkdir(parents=True)
    for name in sorted(plantings):
        release = Path(shutil.copytree(built[name], out / "releases" / name))
        edition.prepare(release)
        for planting in (*plantings[name], *edition.legacy_states.get(name, ())):
            planting(release)
        normalise(release, build_root)
        _require_contract_release(release, edition.format_version)
        edition.check(release, build_root)
        found = answers(release)
        _require_meaningful(name, found, edition)
        document = {
            "bundle_version": edition.bundle_version,
            "format_version": edition.format_version,
            "release": name,
            **found,
        }
        (out / "expected" / f"{name}.json").write_text(
            json.dumps(document, indent=1, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    for listing in (out / "releases").glob(f"*.{SUBSET}.*.txt"):
        listing.unlink()
    (out / "VERSION").write_text(
        f"bundle {edition.bundle_version}\nformat_version {edition.format_version}\n",
        encoding="utf-8",
    )


def _contract_format(release: Path) -> None:
    """Keep this query bundle on 0.3.0 when the builder adds a splice-only feature."""
    from format_0_2_3 import remove_collision_record

    from opengwasdb.overview import write_overview_html
    from opengwasdb.store.collisions import COLLIDED_FILENAME
    from opengwasdb.store.open import COLLISION_RECORD_FORMAT_VERSION
    from opengwasdb.store_reader.analyses import read_analyses

    path = release / "manifest.json"
    if json.loads(path.read_text(encoding="utf-8"))["format_version"] == (
        COLLISION_RECORD_FORMAT_VERSION
    ):
        remove_collision_record(release)
        manifest = json.loads(path.read_text(encoding="utf-8"))
        manifest["format_version"] = FORMAT_VERSION
        path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        overview = release / "overview.html"
        if overview.is_file() and COLLIDED_FILENAME in overview.read_text(encoding="utf-8"):
            write_overview_html(release, read_analyses(release / "analyses.tsv"))


def _require_contract_release(release: Path, format_version: str) -> None:
    """Every component is stamped `format_version`, and no directory is empty: git keeps
    no empty directory, so the committed bundle would not be the one generated."""
    for manifest in release.rglob("manifest.json"):
        stamped = json.loads(manifest.read_text(encoding="utf-8"))["format_version"]
        assert stamped == format_version, (manifest, stamped)
    empty = [p for p in release.rglob("*") if p.is_dir() and not any(p.iterdir())]
    assert not empty, f"an empty directory git would drop: {empty[:3]}"


#: The refusal every release is asked for, by question (`query_digests.refusal_questions`).
REFUSED = {
    "top_hits/unknown_analysis": "UnknownAnalysisError",
    "analysis/unknown_analysis": "UnknownAnalysisError",
    "lookup/unknown_analysis": "UnknownAnalysisError",
    "range_phewas/unsupported_chromosome": "UnsupportedChromosome",
    "variants_in_range/unsupported_chromosome": "UnsupportedChromosome",
}


def _require_meaningful(name: str, found: dict[str, Any], edition: Edition) -> None:
    """A release whose answers are all empty would pass whatever a reader did, and one
    that answers a refusal question has lost the refusal."""
    shapes = found["readable"]["shapes"]
    answered = [s for s, a in shapes.items() if a.get("rows")]
    assert len(answered) > 10, (name, len(answered))
    refused = {s: a.get("error") for s, a in found["readable"]["refusals"].items()}
    assert refused == REFUSED, (name, refused)
    _require_meaningful_rho(name, found["readable"]["rho"], edition)


def _require_meaningful_rho(name: str, rho: dict[str, Any], edition: Edition) -> None:
    """A release with a Rho Matrix answers a finite Rho, one with an Overflow-only
    Analysis refuses it by name, and one without a matrix (`ragged_*`, `*_ranges`) asks
    no Rho question or answers every one empty: an empty answer on a release that holds a
    matrix would pass whatever a reader did."""
    carries = bool(RHO_PLANTINGS & set(edition.plantings[name]))
    if not carries:
        answered = [n for n, a in rho.items() if "error" not in a and a["rho"]["values"]]
        assert not answered, (name, answered, "answers Rho without a matrix")
        return
    support = [v for row in rho["rho_matrix"]["n_null"]["values"] for v in row]
    assert max(support) > 0, (name, "no pair of the Rho Matrix has null support")
    if name in edition.interior_rho:
        pairs = [v for row in rho["rho_matrix"]["rho"]["values"] for v in row]
        assert any(isinstance(v, float) and abs(v) < 0.99 for v in pairs), (name, pairs)
    errors = {a["error"] for a in rho.values() if "error" in a}
    expected = {"OverflowOnlyAnalysisError", "UnknownAnalysisError"}
    overflow_only = name in edition.overflow_only
    assert errors == (expected if overflow_only else {"UnknownAnalysisError"}), (name, errors)


# ── the 0.4.0 bundle (#576) ────────────────────────────────────────────────────────

def build_cpra(root: Path) -> dict[str, Path]:
    """The six 0.4.0 releases, as the builders write them from one world's inputs, under
    `root` (`cpra_contract_world`), built as by software of version `BUILDER_VERSION`
    (`pinned_version`)."""
    from cpra_contract_world import build as build_world

    with pinned_version(BUILDER_VERSION):
        return build_world(root)


@contextlib.contextmanager
def pinned_version(stamp: str) -> Iterator[None]:
    """While the block runs, the opengwasdb version a build in this process records is
    `stamp`: `opengwasdb.version`'s `__version__`, and the installed distribution's version
    its `installed_version` reads. Then both are as before.

    A version a build records is hashed where `normalise`, which re-stamps a finished
    release's text, cannot reach it: the completion panel's provenance names the software
    that generated it (`opengwasdb/ld/build/cpra_panel.py`), and a completed release records
    the panel's digest over its files. So a fresh install, whose version names its commit,
    changed four manifests' `ld_panel_digest` and `ld_panel_id`, and the Ragged releases'
    Clumps record, which no Indexed Subset's `builder_version` re-stamps. Fixed before the
    build, as `cpra_contract_world.pin_build_record` fixes the LD resources' software before
    anything hashes them, the bytes are the same whatever is installed. The generator's
    alone: what a build records is unchanged."""
    import opengwasdb.version as installed

    looked_up, recorded = installed.version, installed.__version__

    def version(distribution: str) -> str:
        return stamp if distribution == "opengwasdb" else looked_up(distribution)

    installed.version, installed.__version__ = version, stamp
    try:
        yield
    finally:
        installed.version, installed.__version__ = looked_up, recorded


#: What the 0.4.0 bundle commits beside its releases, each built from the same world: the
#: Byte Genome they were built against (raw: ogquery memory-maps it), and the local LD --
#: an LD Store, a Genotype Store and the genotype filesets the Genotype Store pins.
CPRA_GENOME = "genome"
CPRA_LD = "ld"
CPRA_LD_PARTS = ("ld_store", "genotype_store", "genotypes")


def write_cpra_resources(build_root: Path, out: Path) -> None:
    """Copy the world's Byte Genome and its LD resources into `out` (beside `releases/`),
    the Genotype Store's genotypes beside it, where its relative pins name them. A store's
    `.lock` is a derivation's runtime lock, never part of it. Refuse a text file that still
    holds a time other than the stores' pinned one or an absolute path, or any file the build
    root."""
    from cpra_contract_world import LD_STAMP, input_paths, ld_path

    for name in (CPRA_GENOME, CPRA_LD):
        shutil.rmtree(out / name, ignore_errors=True)
    genome = input_paths(build_root)[0]
    (out / CPRA_GENOME).mkdir()
    for path in (genome, genome.with_name(genome.name + ".json")):
        shutil.copyfile(path, out / CPRA_GENOME / path.name)
    for part in CPRA_LD_PARTS:
        shutil.copytree(
            ld_path(build_root) / part, out / CPRA_LD / part,
            ignore=shutil.ignore_patterns(".lock"),
        )
    roots = {str(build_root.resolve()), str(build_root)}
    left = []
    for name in (CPRA_GENOME, CPRA_LD):
        texts = [
            p for p in sorted((out / name).rglob("*"))
            if p.is_file() and p.suffix in (".json", ".pvar", ".psam", ".keep")
        ]
        left += _stamps_left(out / name, texts, roots, stamp=LD_STAMP, path_prefix=None)
    assert not left, f"a build's time or path is left in the 0.4.0 resources: {left[:5]}"


def build_cpra_subset(release: Path) -> int:
    """Publish `SUBSET`, every third of the Dense Component's rows, named by CPRA.
    Returns how many rows it names."""
    from ogquery.release import open_release

    from opengwasdb.layouts.dense.indexed_subsets import build_indexed_subset

    with open_release(release).query() as q:
        variants = q.variants_table()
    cpras = [variants[k]["cpra"] for k in sorted(variants)]
    mapped = release / "dense" / "dense_to_shared.npy"
    rows = np.load(mapped).tolist() if mapped.exists() else list(range(len(cpras)))
    named = [cpras[row] for row in rows[::3]]
    listing = release.parent / f"{release.name}.{SUBSET}.cpra.txt"
    listing.write_text("".join(f"{cpra}\n" for cpra in named), encoding="utf-8")
    build_indexed_subset(release, SUBSET, listing, reference_assembly="GRCh38", n_workers=1)
    return len(named)


def build_cpra_rho(release: Path) -> dict[str, Any]:
    """`_build_rho` with `DIGEST_RHO` on a 0.4.0 release: on the Hybrid, its Overflow-only
    Analysis `d` is recorded (`cpra_contract_world.ANALYSES`)."""
    from cpra_contract_world import OVERFLOW_ONLY

    from opengwasdb.store_reader.analyses import read_analyses

    ids = [row["analysis_id"] for row in read_analyses(release / "analyses.tsv").rows]
    hybrid = (release / "dense").is_dir()
    return _build_rho(release, DIGEST_RHO, overflow_only=[ids.index(OVERFLOW_ONLY)] if hybrid
                      else None)


#: What each 0.4.0 release is given once built: what a Store Release is given after its
#: build, never a state planted. Every other state is its inputs' (`cpra_contract_world`).
CPRA_PLANTINGS: dict[str, tuple[Callable[[Path], Any], ...]] = {
    "dense_observed": (build_cpra_subset, build_cpra_rho),
    "dense_completed": (build_cpra_subset, build_cpra_rho),
    "ragged_observed": (),
    "ragged_completed": (),
    "hybrid_observed": (build_cpra_subset, build_cpra_rho),
    "hybrid_completed": (build_cpra_subset, build_cpra_rho),
}

#: The plantings that write a Rho Matrix.
RHO_PLANTINGS: frozenset[Callable[[Path], Any]] = frozenset(
    {build_rho, build_overflow_only_rho, build_interior_rho, build_cpra_rho}
)


def _unchanged(release: Path) -> None:
    """A 0.4.0 release is committed as its build wrote it."""


def _validated_by_its_test(release: Path, build_root: Path) -> None:
    """A 0.3.0 release is validated by `test_store_reader_contract_bundle`, which fails
    exactly the releases its README names."""


#: The rules `require_cpra_release` requires to have run, which only a validation given the
#: release's Byte Genome and dbSNP table runs.
CPRA_REFERENCE_RULES = (
    "variant_table.ref_alt", "variant_table.indel_left_aligned", "variant_table.rsid_dbsnp",
)


def require_cpra_release(release: Path, build_root: Path) -> None:
    """A 0.4.0 release holds every state its inputs were written to make, read through
    the Store Reader (`require_cpra_states`), and `ogdb validate` passes it with its Byte
    Genome and dbSNP table, so with every rule that reads them, which
    `test_store_reader_contract_bundle` cannot run: neither is committed."""
    from cpra_contract_world import input_paths

    from opengwasdb.validation.validate import validate_store

    require_cpra_states(release)
    genome, dbsnp = input_paths(build_root)
    result = validate_store(release, byte_genome=genome, dbsnp=dbsnp)
    errors = [(f.rule, f.target, f.message) for f in result.findings if f.severity == "error"]
    assert not errors, (release.name, errors)
    skipped = {f.rule for f in result.findings if f.severity == "skip"}
    assert not skipped & set(CPRA_REFERENCE_RULES), (release.name, skipped)


def require_cpra_states(release: Path) -> None:
    """Refuse a 0.4.0 release without a state the bundle exists to hold: a CPRA either side
    of the sidecar's 24-byte key and one over 100 bytes; rows with no rsid and the
    multi-allelic rsid on two; the alias index; and `source_cpra` in states 1 and 2, and 0
    where a release has rows no source observed. A world whose inputs stopped making one
    would otherwise write a bundle that passes whatever a reader did there."""
    from contract_reader import open_query
    from cpra_contract_world import MULTI_ALLELIC_RSID, aliases

    with open_query(release) as q:
        rows = list(q.variants_table().values())
    lengths = {len(row["cpra"].encode()) for row in rows}
    assert {23, 24, 25, 32, 33} <= lengths and max(lengths) > 100, (release.name, lengths)
    rsids = [row["rsid"] for row in rows]
    assert None in rsids and rsids.count(f"rs{MULTI_ALLELIC_RSID}") == 2, release.name
    merged = np.load(release / "variant_rsid_alias_merged.npy")
    assert sorted(f"rs{m}" for m in merged.tolist()) == sorted(aliases()), (release.name, merged)
    states = {
        0 if row["source_cpra"] is None else 1 if row["source_cpra"] == row["cpra"] else 2
        for row in rows
    }
    unobserved = release.name.endswith("_completed") or release.name == "hybrid_observed"
    assert states == ({0, 1, 2} if unobserved else {1, 2}), (release.name, states)
    # The Clumps: `a`'s four loci (on 1, X and MT) and its one row no LD resource holds;
    # `b`'s two; none of Unassigned `c`'s, which is not clumped.
    with (release / "analyses.tsv").open(encoding="utf-8") as table:
        counted = {
            row["analysis_id"]: (row["n_loci_5e8"], row["n_unclumped_5e8"])
            for row in csv.DictReader(table, delimiter="\t")
        }
    assert counted["a"] == ("4", "1") and counted["b"] == ("2", "0"), (release.name, counted)
    assert counted["c"] == ("", ""), (release.name, counted)


#: The two bundles: the 0.3.0 one, and the 0.4.0 one in `contract_reader.CPRA_DIRECTORY`.
LEGACY = Edition(
    bundle_version=BUNDLE_VERSION,
    format_version=FORMAT_VERSION,
    plantings=PLANTINGS,
    legacy_states=LEGACY_STATES,
    prepare=_contract_format,
    interior_rho=frozenset({OVERFLOW_ONLY_RELEASE, INTERIOR_RHO_RELEASE}),
    overflow_only=frozenset({OVERFLOW_ONLY_RELEASE}),
    check=_validated_by_its_test,
)
CPRA = Edition(
    bundle_version="10",
    format_version="0.4.0",
    plantings=CPRA_PLANTINGS,
    # No 0.4.0 release holds a state the validator refuses: no 0.4.0 build wrote an
    # infinite SE or a tier without `analysis_offsets`.
    legacy_states={},
    prepare=_unchanged,
    interior_rho=frozenset(n for n, p in CPRA_PLANTINGS.items() if build_cpra_rho in p),
    overflow_only=frozenset({"hybrid_observed", "hybrid_completed"}),
    check=require_cpra_release,
)
#: Each bundle's edition, by the format its releases are (`contract_reader.BUNDLES`).
EDITIONS = {LEGACY.format_version: LEGACY, CPRA.format_version: CPRA}


#: The environment the bundle is generated in (module docstring): the test task's, and
#: one Blosc thread. Read when a process starts, so `main` re-executes itself in it.
PINNED_ENVIRONMENT = {
    "PYTHONNOUSERSITE": "1",
    "BLOSC_NTHREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
}


def generate_bundle(out: Path) -> None:
    """Build, plant and answer every release, and write the bundle to `out`. In
    `PINNED_ENVIRONMENT` only: run `generate.py`, which re-executes itself in it."""
    unpinned = {k: os.environ.get(k) for k, v in PINNED_ENVIRONMENT.items()
                if os.environ.get(k) != v}
    assert not unpinned, f"the bundle is generated in {PINNED_ENVIRONMENT}, not {unpinned}"
    from tests.assembly_gap_fixtures import grch38_without_gaps

    with tempfile.TemporaryDirectory() as scratch, tempfile.TemporaryDirectory() as table:
        root = Path(scratch)
        # The bundle's synthetic rows sit at positions like `1:1000`, in GRCh38's first
        # gap; like the suite's, they read the gap-free test table (#410).
        with grch38_without_gaps(Path(table)):
            write_bundle(build(root), root, out)
    # The 0.4.0 bundle is written in its directory of the 0.3.0 bundle's.
    from contract_reader import CPRA_DIRECTORY

    with tempfile.TemporaryDirectory() as scratch:
        root = Path(scratch)
        write_edition(CPRA, build_cpra(root), root, out / CPRA_DIRECTORY)
        write_cpra_resources(root, out / CPRA_DIRECTORY)


def main(argv: list[str]) -> None:
    """``generate.py [OUT]``: write the bundle to `OUT`, by default beside this file."""
    if any(os.environ.get(k) != v for k, v in PINNED_ENVIRONMENT.items()):
        environment = {**os.environ, **PINNED_ENVIRONMENT}
        os.execve(sys.executable, [sys.executable, __file__, *argv[1:]], environment)
    out = Path(argv[1]).resolve() if len(argv) > 1 else BUNDLE
    generate_bundle(out)
    print(f"wrote the Store Reader contract bundle {BUNDLE_VERSION}, and the 0.4.0 bundle "
          f"{CPRA.bundle_version} in its directory, to {out}")


if __name__ == "__main__":
    main(sys.argv)
