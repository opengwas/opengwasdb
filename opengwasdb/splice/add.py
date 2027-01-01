"""Splice's add direction: an Increment's Analyses enter a release (ADR 0112 §1-§5, §7, #522).

`release.py` owns the operation and its drop; this module is what an add brings to it:

- **The refusals** an Increment meets before anything is staged (`plan_add`): the version
  gate, the panel identity, the id rules, every pin of §3's table (`increment.pin_mismatches`
  and the completion's, encoding's and axes' records), and the ancestry fallback.
- **The union axis** (§2): SOURCE's kept shared axis and the Increment's, merged in
  `variants.axis.sorted_alids` order, and each side's monotone map onto it, by `AlidIndex`.
- **The names at the merge** (§7, `merged_names`), decided per ALID from each release's
  final name and the Increment's record of the variants its disputes reached.
- **The new cells**, coded under SOURCE's plan and against its EAF Baselines, never a
  re-derived one (§5): `z` and `imputed` carried code for code (the plans are pinned
  equal), `eaf` quantised once from the Increment's exact `float32`, and `se` carried from
  the Increment's `float16` plane, or, into an `int8_residual` release, coded once from its
  exact SEs (`se_exact`, #355) against the EAF the spliced release stores, with each added
  Analysis's own fit (`splice_se`, ruling 10).

A Dense row SOURCE leaves without an `eaf_baseline` keeps none: no record a release holds
tells a reference row from one completion added, so an added cell there is held exactly,
as an exception, which is what a union build holds on a panel-added row and within half a
step of what it holds on a reference row (ADR 0112 §4, amended by #522). An Overflow row
SOURCE leaves without one takes the median of the Increment's frequencies there, which is
the union's (§4).
"""

from __future__ import annotations

import logging
import time
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path
from typing import Any

import numpy as np

from opengwasdb.admission.record import ADMISSION_RULES
from opengwasdb.completion.ancestry_filter import imputes_every_analysis
from opengwasdb.completion.schema import CROSSOVER_OVERWRITTEN, crossover_parts
from opengwasdb.completion.se_out_of_range import PROVENANCE_KEY as SE_OUT_OF_RANGE
from opengwasdb.completion.se_out_of_range import LeftOut
from opengwasdb.layouts.hybrid.increment import (
    BUILD_INPUTS,
    CPRA_BUILD_PINS,
    INCREMENT_OF,
    INCREMENT_SOURCE,
    IncrementTarget,
    SourcePins,
    missing_inputs,
    pin_mismatches,
    source_pins,
)
from opengwasdb.model.analyses import COMPLETION_REFERENCE_N, SPLICE_OPTIONAL_COLUMNS
from opengwasdb.model.info_score_policy import InfoScoreState
from opengwasdb.model.maf_policy import MafState
from opengwasdb.splice.reference_n import column_faults, fills_reference_n
from opengwasdb.store import effect_rescale
from opengwasdb.store.arrays import (
    R2_PRED,
    SE_EXACT,
    completed_mask_plane,
    imputed_flags,
    mask_plane,
    observed_cells,
)
from opengwasdb.store.collisions import CollisionRecord, CollisionRecordError, recorded
from opengwasdb.store.fingerprint import release_fingerprint
from opengwasdb.store.open import OpenGWASDBStore, open_store
from opengwasdb.store.sample_size_repair import record_faults
from opengwasdb.store_reader.analyses import AnalysesTable
from opengwasdb.store_reader.arrays import inner_chunk_of
from opengwasdb.store_reader.enums import PrimaryStorageLayout
from opengwasdb.store_reader.format import (
    CPRA_FORMAT_VERSION,
    require_joinable,
)
from opengwasdb.store_reader.hybrid import dense_to_shared_path
from opengwasdb.store_reader.manifest import release_spaces
from opengwasdb.store_reader.release import release_arrays
from opengwasdb.variants.dbsnp_build import cpra_dbsnp_identity

#: The completion's settings an Increment's must equal, beside its panel digest (§3).
_COMPLETION_SETTINGS = ("ancestry", "method", "min_cor", "pca_thresh")

#: The orientation check's settings an Increment's must equal (§3).
_ORIENTATION_SETTINGS = ("min_overlap", "min_variance", "allow_unverified")


log = logging.getLogger(__name__)


class AddRefused(ValueError):
    """An Increment `plan_add` refuses; `release.py` raises it as a `SpliceError`."""


@dataclass(frozen=True)
class HeldRelease(OpenGWASDBStore):
    """An input as the splice first read its two manifests (`splice.release.InputManifests`,
    #597): its `manifest` and its Dense Component's are those records, typed, never the
    files read again, so every check of the plan -- the Increment's schema and its indexed
    records beside SOURCE's, the pins, the planes, the names -- judges the release the join
    is made from. Its arrays and tables are the release's own files. Build's owner judges
    SOURCE's pins on it too (`IncrementTarget.of`), never on a second reading."""

    #: A Hybrid's Dense Component; None for a Dense release, which is its own grid.
    held_dense: OpenGWASDBStore | None = field(kw_only=True, repr=False, compare=False)

    @property
    def is_hybrid(self) -> bool:
        return self.manifest.primary_layout is PrimaryStorageLayout.HYBRID

    def dense_component(self) -> OpenGWASDBStore:
        self._require_hybrid()
        assert self.held_dense is not None, "a Hybrid is read with its Dense Component"
        return self.held_dense

    def grid_component(self) -> OpenGWASDBStore:
        """The component that holds the Dense grid (ADR 0125 §6)."""
        return self.dense_component() if self.is_hybrid else self


@dataclass(frozen=True)
class AddSide:
    """What an add brings to a splice (`plan_add`, `union_maps`)."""

    path: Path
    release_id: str
    #: The Increment's `analysis_id`s, in its `analysis_index` order: they follow the kept.
    ids: tuple[str, ...]
    #: The added ids SOURCE holds and `--drop` names (§1).
    replaced: tuple[str, ...]
    pins: SourcePins
    table: AnalysesTable
    fingerprint: Mapping[str, Any] | None = None
    #: What a Dense add's lineage entry records besides (`dense_add.dense_lineage`).
    lineage: Mapping[str, Any] = field(default_factory=dict)


def plan_add(
    source: HeldRelease,
    source_rows: Sequence[Mapping[str, str]],
    increment: HeldRelease,
    increment_table: AnalysesTable,
    drop: Sequence[str],
    record: Mapping[str, Any] | None,
    source_fingerprint: Mapping[str, Any],
) -> AddSide:
    """The add's refusals (§1, §3), in the order a request meets them; the Increment
    itself is already opened by `splice.release._refuse_increment` (the version gate, the scope,
    the panel identity). Each input is its manifests as the splice first read them
    (`HeldRelease`), and ``source_fingerprint`` SOURCE's as the splice took it."""
    ids = tuple(row["analysis_id"] for row in increment_table.rows)
    held = {row["analysis_id"] for row in source_rows}
    _refuse_unnamed_replace(ids, held, drop)
    _refuse_uncarried_records(source, increment, ProvenanceSide(INCREMENT, ids, adding=True),
                              len(source_rows))
    is_cpra = source.manifest.format_version == CPRA_FORMAT_VERSION
    pins, found = (_hybrid_pins if source.is_hybrid else _dense_pins)(
        source, increment, record, source_rows, ids, source_fingerprint, is_cpra=is_cpra)
    if not found:
        found.extend(_planes(source, increment))
    found.extend(_columns(source_rows, increment_table, cpra=is_cpra))
    _refuse_found(source, increment, found)
    return AddSide(
        path=increment.path, release_id=increment.manifest.release_id, ids=ids,
        replaced=tuple(aid for aid in ids if aid in held), pins=pins, table=increment_table,
        fingerprint=release_fingerprint(increment.path) if is_cpra else None,
        lineage=_dense_lineage(increment),
    )


def _refuse_found(source: HeldRelease, increment: HeldRelease, found: Sequence[str]) -> None:
    if found:
        raise AddRefused(
            f"{increment.path} is not an Increment of {source.path} "
            f"({'ADR 0112 §3' if source.is_hybrid else 'ADR 0125 §5'}): " + "; ".join(found))


def _hybrid_pins(
    source: HeldRelease, increment: HeldRelease, record: Mapping[str, Any] | None,
    source_rows: Sequence[Mapping[str, str]], ids: Sequence[str],
    source_fingerprint: Mapping[str, Any], *, is_cpra: bool,
) -> tuple[SourcePins, list[str]]:
    """A Hybrid SOURCE's pins, and where the Increment does not share them."""
    pins, found = _input_pins(source, increment, record, source_rows, ids,
                              source_fingerprint, is_cpra=is_cpra)
    return pins, found or _pins(source, increment, pins, is_cpra=is_cpra)


def _dense_pins(
    source: HeldRelease, increment: HeldRelease, record: Mapping[str, Any] | None,
    _source_rows: Sequence[Mapping[str, str]], ids: Sequence[str],
    source_fingerprint: Mapping[str, Any], *, is_cpra: bool,
) -> tuple[SourcePins, list[str]]:
    """A Dense SOURCE's (`splice.dense_add`)."""
    from opengwasdb.splice.dense_add import dense_faults, dense_pins

    assert is_cpra, "splice takes a Dense release of format 0.4.0 only"
    pins = dense_pins(source, increment, record, source_fingerprint)
    return pins, list(dense_faults(source, increment, pins, ids))


def _dense_lineage(increment: HeldRelease) -> dict[str, Any]:
    """What a Dense Increment's lineage entry records besides (`dense_lineage`); a Hybrid's,
    nothing."""
    from opengwasdb.splice.dense_add import dense_lineage

    return {} if increment.is_hybrid else dense_lineage(increment)


def _refuse_uncarried_records(
    source: HeldRelease, increment: HeldRelease, side: ProvenanceSide, n_source: int,
) -> None:
    """The Increment's per-Analysis provenance, by the check its writing meets
    (`refuse_unsupported_provenance`), on both manifests, and each indexed record beside
    SOURCE's, before anything is staged rather than hours into the splice (#579, #597).
    SOURCE's own is `splice.release.plan_splice`'s, a drop's too."""
    pairs: list[tuple[OpenGWASDBStore, OpenGWASDBStore, str]] = [
        (source, increment, ROOT_MANIFEST)]
    if source.is_hybrid:
        pairs.append((source.dense_component(), increment.dense_component(), DENSE_MANIFEST))
    for theirs, mine, where in pairs:
        refuse_unsupported_provenance(
            mine.manifest.provenance, side,
            ProvenanceManifest(where, mine.manifest.format_version, grid=len(pairs) == 1))
        for path in INDEXED_RECORDS:
            _paired_indexed(theirs.manifest.provenance, mine.manifest.provenance, path,
                            (n_source, len(side.ids)))


def _input_pins(
    source: HeldRelease, increment: HeldRelease, record: Mapping[str, Any] | None,
    source_rows: Sequence[Mapping[str, str]], ids: Sequence[str],
    source_fingerprint: Mapping[str, Any], *, is_cpra: bool,
) -> tuple[SourcePins, list[str]]:
    """Check the build evidence each format's writer actually records."""
    if is_cpra:
        pins = _cpra_pins(source, increment, record, source_fingerprint)
        return pins, _recorded_cpra_inputs(increment, pins, ids, source.manifest.reference_assembly)
    return _source_pins(source, record, source_rows), _recorded_inputs(increment, ids)


def _recorded_inputs(increment: OpenGWASDBStore, ids: Sequence[str]) -> list[str]:
    """Each fact the Increment's `build_inputs` must record and does not (§3)."""
    inputs = increment.manifest.provenance.get(BUILD_INPUTS)
    if not isinstance(inputs, Mapping):
        return ["the Increment records no build_inputs: it was not built for a splice"]
    return missing_inputs(inputs, ids)


def _cpra_pins(
    source: HeldRelease, increment: HeldRelease, record: Mapping[str, Any] | None,
    fingerprint: Mapping[str, Any],
) -> SourcePins:
    """Use the same source attestation as Build and Completion before joining any CPRAs,
    through Build's own owner (`IncrementTarget.of`), judged on SOURCE's manifests as the
    splice first read them and the fingerprint it took then: never on a second reading,
    nor a second inventory, of SOURCE (#597)."""
    if increment.manifest.store_id != source.manifest.store_id:
        raise AddRefused("the CPRA Increment's store_id differs from SOURCE")
    try:
        require_joinable(source, increment)
        require_joinable(source.dense_component(), increment.dense_component())
        return IncrementTarget.of(source, record, cpra=True, fingerprint=fingerprint).pins
    except (KeyError, ValueError) as exc:
        raise AddRefused(str(exc)) from exc


def _recorded_cpra_inputs(
    increment: OpenGWASDBStore, pins: SourcePins, ids: Sequence[str], assembly: str,
) -> list[str]:
    """The completed Increment's writer evidence for its source, references and Analyses."""
    p = increment.manifest.provenance
    inputs = p.get(BUILD_INPUTS)
    if not isinstance(inputs, Mapping):
        return ["the Increment records no build_inputs: it was not built for a splice"]
    expected = p.get(INCREMENT_SOURCE)
    if not isinstance(expected, Mapping):
        return ["the Increment records no CPRA increment_source evidence"]
    found = [f"increment_source.{key}: differs from the source record" for key, value in
             pins.attested.items() if expected.get(key) != value]
    build_faults = list(cpra_build_faults(p, inputs, pins, ids))
    build_faults.extend(
        f"build_inputs records no {key}" for key in CPRA_BUILD_PINS if key not in inputs
    )
    if not build_faults:
        found.extend(pin_mismatches(pins, inputs, reference_assembly=assembly,
                                    keys=CPRA_BUILD_PINS))
    return [*found, *build_faults]


def cpra_build_faults(
    provenance: Mapping[str, Any], inputs: Mapping[str, Any],
    pins: SourcePins, ids: Sequence[str],
) -> Iterator[str]:
    rows = inputs.get("source_assembly")
    if not isinstance(rows, list) or not all(
        isinstance(row, Mapping) and isinstance(row.get("source_assembly"), str) for row in rows
    ):
        yield "build_inputs records no source_assembly entries"
    elif [row.get("analysis_id") for row in rows] != list(ids):
        yield "build_inputs source_assembly must name each Increment Analysis in order"
    expected = pins.values
    completion = provenance.get("completion", {})
    orientation = provenance.get("eaf_orientation", {})
    yield from equal_faults("", {
        "admission.rules": (provenance.get("admission", {}).get("rules"), ADMISSION_RULES),
        "dbsnp": (_increment_dbsnp_identity(provenance), expected["dbsnp"]),
        "reference_sequence.sha256": (provenance.get("reference_sequence", {}).get("sha256"),
                                      expected["byte_genome_sha256"]),
        "completion.ancestry": (completion.get("ancestry"), expected["ld_ancestry"]),
        "eaf_orientation.reference_id": (orientation.get("reference_id"),
                                         f"release:{expected['release_id']}"),
        "eaf_orientation.method": (orientation.get("method"), "reference_panel"),
    })


def _increment_dbsnp_identity(provenance: Mapping[str, Any]) -> dict[str, Any] | None:
    try:
        return cpra_dbsnp_identity(provenance["dbsnp"])
    except (KeyError, TypeError):
        return None


def _refuse_unnamed_replace(ids: Sequence[str], held: set[str], drop: Sequence[str]) -> None:
    clashing = [aid for aid in ids if aid in held and aid not in drop]
    if clashing:
        raise AddRefused(
            f"the source already holds {', '.join(map(repr, clashing))}: an added Analysis "
            "whose analysis_id it holds is a replace, which --drop must name too (ADR 0112 §1)"
        )


def _source_pins(
    source: HeldRelease, record: Mapping[str, Any] | None,
    rows: Sequence[Mapping[str, str]],
) -> SourcePins:
    try:
        return source_pins(source.manifest.provenance, record,
                           ids=[row["analysis_id"] for row in rows])
    except ValueError as exc:
        raise AddRefused(str(exc)) from exc


def _pins(
    source: HeldRelease, increment: HeldRelease, pins: SourcePins, *, is_cpra: bool,
) -> list[str]:
    """§3's recorded pins: the build's (`pin_mismatches`), the panel's, the plan's and
    the release the Increment names as its own."""
    mine, theirs = increment.manifest, source.manifest
    found = [] if is_cpra else pin_mismatches(pins, mine.provenance[BUILD_INPUTS],
                                             reference_assembly=theirs.reference_assembly)
    named = mine.provenance.get(INCREMENT_OF, {})
    if named.get("release_id") != theirs.release_id:
        found.append(
            f"increment_of: the Increment was built for release {named.get('release_id')!r}, "
            f"and SOURCE is {theirs.release_id!r}: its orientation was verified against "
            "another release's baselines"
        )
    if named.get("store_id") != theirs.store_id:
        found.append(f"increment_of: the Increment was built for store "
                     f"{named.get('store_id')!r}, and SOURCE is {theirs.store_id!r}")
    found.extend(equal_faults("", {
        "reference_assembly": (mine.reference_assembly, theirs.reference_assembly),
        "association_coverage": (mine.association_coverage, theirs.association_coverage),
        "chain_file": (mine.provenance.get("chain_file"), theirs.provenance.get("chain_file")),
        "ld_panel_digest": (mine.provenance.get("completion", {}).get("ld_panel_digest"),
                            pins.values["ld_panel_digest"]),
    }))
    dense = (increment.dense_component().manifest.provenance,
             source.dense_component().manifest.provenance)
    found.extend(equal_faults("dense ", {"ld_panel_digest": (
        dense[0].get("completion", {}).get("ld_panel_digest"),
        dense[1].get("completion", {}).get("ld_panel_digest") or pins.values["ld_panel_digest"],
    )}))
    found.extend(setting_faults("completion", *dense, _COMPLETION_SETTINGS))
    found.extend(setting_faults("eaf_orientation", mine.provenance, theirs.provenance,
                           _ORIENTATION_SETTINGS))
    return found


def equal_faults(prefix: str, pairs: Mapping[str, tuple[Any, Any]]) -> Iterator[str]:
    for key, (mine, theirs) in pairs.items():
        if mine != theirs:
            yield f"{prefix}{key}: the Increment's {mine!r}, SOURCE's {theirs!r}"


def setting_faults(
    block: str, mine: Mapping[str, Any], theirs: Mapping[str, Any], keys: Sequence[str]
) -> Iterator[str]:
    """`keys` of each release's `block`: the Dense manifest's completion settings."""
    a, b = mine.get(block, {}), theirs.get(block, {})
    yield from (f"{block}.{key}: recorded by neither release, so nothing says the two agree"
                for key in keys if key not in a and key not in b)
    yield from equal_faults(f"{block}.", {key: (a.get(key), b.get(key)) for key in keys
                                    if key in a or key in b})


def carries_exact_se(increment: Path) -> bool:
    """Whether an Increment does carry `se_exact` in both its components (ADR 0112 §3);
    whether it must is `IncrementTarget.owes_exact_se`."""
    return SE_EXACT in release_arrays(increment / "dense") and SE_EXACT in release_arrays(
        increment)["ragged"]


def _planes(source: HeldRelease, increment: HeldRelease) -> list[str]:
    """The plan (§3, §5): `z` SOURCE's, so its codes are carried; `eaf` exact in the
    Increment (`float32`) and `se` `float16`, so each is coded once, under SOURCE's plan;
    into an `int8_residual` `se`, from the Increment's exact SEs (`se_exact`, #355), with
    each added Analysis's own fit (ruling 10); an absent `eaf` in SOURCE refused for an
    add; and the Dense axes, `eaf_reference` and `on_panel` identical, the pinned inputs'
    consistency check (§3)."""
    mine, theirs = increment.manifest.encoding, source.manifest.encoding
    found = list(equal_faults("encoding.", {"z": (mine.z.to_manifest(), theirs.z.to_manifest())}))
    if mine.se.kind != "float16":
        found.append(f"encoding.se: the Increment's is {mine.se.kind}, not float16")
    if mine.eaf.kind not in ("float32", "absent"):
        found.append(f"encoding.eaf: the Increment's is {mine.eaf.kind}, not exact (float32)")
    if theirs.se.is_residual and not _carries_exact_se(increment):
        found.append(f"{SE_EXACT}: SOURCE's se is int8_residual, and the Increment carries "
                     "no exact SEs beside its float16 plane, in both components, which the "
                     "splice codes each added SE from (#355); build it again with this "
                     "version's --increment-of")
    if theirs.eaf.is_absent and not mine.eaf.is_absent:
        found.append("encoding.eaf: SOURCE stores no eaf, and the Increment carries one, "
                     "which would be dropped silently")
    found.extend(_same_dense(source, increment))
    return found


def _carries_exact_se(increment: HeldRelease) -> bool:
    if increment.is_hybrid:
        return carries_exact_se(increment.path)
    return SE_EXACT in release_arrays(increment.path)


def _same_dense(source: HeldRelease, increment: HeldRelease) -> Iterator[str]:
    """The Dense axes ALID for ALID (a Hybrid's through `dense_to_shared` and each shared
    ALID sidecar), and `eaf_reference` and `on_panel` bitwise (§3, ADR 0125 §5)."""
    alids = [_dense_alids(release) for release in (source, increment)]
    if len(alids[0]) != len(alids[1]) or not np.array_equal(alids[0], alids[1]):
        differs = np.flatnonzero(alids[0][: len(alids[1])] != alids[1][: len(alids[0])])
        row = int(differs[0]) if differs.size else min(len(alids[0]), len(alids[1]))
        yield (f"the Dense axes differ from row {row} (SOURCE {len(alids[0])} rows, the "
               f"Increment {len(alids[1])}): they were not built from one Variant Reference "
               "and reference panel, or completed against one panel")
        return
    held = [release_arrays(release.grid_component().path) for release in (source, increment)]
    for name in ("eaf_reference", "on_panel"):
        found = _same_array(name, held[0], held[1])
        if found:
            yield found


def _same_array(name: str, theirs: Any, mine: Any) -> str | None:
    """Why the two Dense groups' per-variant `name` arrays differ, or None."""
    if (name in theirs) != (name in mine):
        return f"dense {name}: one release holds it and the other does not"
    if name in theirs and np.asarray(theirs[name][:]).tobytes() != np.asarray(
            mine[name][:]).tobytes():
        return f"dense {name}: the Increment's is not SOURCE's, bit for bit"
    return None


def _dense_alids(release: HeldRelease) -> np.ndarray:
    path = release.path
    with closing(open_store(path).variant_axis(aliases=False)) as axis:
        rows = (np.load(dense_to_shared_path(path)) if release.is_hybrid
                else np.arange(axis.n_variants, dtype=np.int64))
        return np.asarray(
            axis.alid_index.alids(rows, expect_space=release_spaces(path).variant), dtype=object
        )


def _columns(
    source_rows: Sequence[Mapping[str, str]], table: AnalysesTable, *, cpra: bool,
) -> list[str]:
    """An `analyses.tsv` column the Increment carries and SOURCE does not: a splice would
    drop it, or carry a column no kept row fills; but for the reference N, which a splice
    fills for SOURCE's kept rows from what SOURCE's completion applied
    (`splice_reference_n`), and which an Increment must carry where SOURCE does (#579);
    and but for optional metadata, whose absence means unmeasured: a splice takes the
    union and leaves that side's rows blank (ADRs 0123/0124)."""
    held = list(source_rows[0]) if source_rows else []
    fills = fills_reference_n(held, table.fieldnames, cpra=cpra)
    extra = [name for name in table.fieldnames
             if name not in held and name not in SPLICE_OPTIONAL_COLUMNS
             and not (fills and name == COMPLETION_REFERENCE_N)]
    found = [f"analyses.tsv: the Increment carries {', '.join(extra)}, which SOURCE does not"] \
        if extra else []
    return [*found, *column_faults(held, table.fieldnames)]


def refuse_fallback(
    source_rows: Sequence[Mapping[str, str]],
    keep: np.ndarray,
    added_rows: Sequence[Mapping[str, str]],
) -> None:
    """Refuse an add whose final membership changes whether completion imputes every
    Analysis (§3): from SOURCE's, or from the Increment's, which its completion followed
    alone. Where none switches, each added Analysis was imputed as a union build would."""
    final = [row for row, kept in zip(source_rows, keep, strict=True) if kept] + list(added_rows)
    every = {name: imputes_every_analysis(rows) for name, rows in (
        ("SOURCE", source_rows), ("the Increment", added_rows), ("the spliced release", final)
    )}
    if len(set(every.values())) > 1:
        detail = ", ".join(f"{name} {'imputes every Analysis' if on else 'filters by ancestry'}"
                           for name, on in every.items())
        raise AddRefused(
            f"the splice switches the ancestry filter's fallback ({detail}): a union build "
            "would impute a different set of Analyses than SOURCE's and the Increment's "
            "completions did (ADR 0112 §3)"
        )


# ── the union axis (§2) ──────────────────────────────────────────────────────


@dataclass(frozen=True)
class UnionAxis:
    """The spliced shared axis after an add: SOURCE's kept rows and the Increment's,
    merged in `sorted_alids` order (§2), with each side's monotone map onto it."""

    source_map: np.ndarray
    increment_map: np.ndarray
    n_after: int
    #: The ALIDs new to the release: rows only the Increment holds.
    added_alids: tuple[str, ...]


def held_alids(path: Path) -> np.ndarray:
    """Every ALID of `path`'s shared axis, in axis order."""
    with closing(open_store(path).variant_axis(aliases=False)) as axis:
        n = int(axis.n_variants)
        return np.asarray(
            axis.alid_index.alids(np.arange(n), expect_space=release_spaces(path).variant),
            dtype=object,
        )


def increment_holds(increment: Path, alids: Sequence[str]) -> np.ndarray:
    """For each of `alids`, whether the Increment's shared axis holds it."""
    with closing(open_store(increment).variant_axis(aliases=False)) as axis:
        rows = axis.alid_index.search(list(alids)) if len(alids) else np.empty(0, np.int64)
    return np.asarray(rows) >= 0


def union_axis(source: Path, keep: np.ndarray, increment: Path) -> UnionAxis:
    """The union of SOURCE's kept rows (`keep`, over its shared axis) and the Increment's
    axis, ordered by `variants.axis.alid_order`, the axis's one order (§11), and each
    side's rows mapped onto it, by string: one sort of both sides together, a run of equal
    ALIDs one row of the union. Two ALIDs the order holds equal that are not one string are
    refused. OGS-00011's union took 760 s sorted, then hashed and looked up a row at a time
    (#599 fix 2)."""
    from opengwasdb.variants.axis import AlidKeys, alid_text

    kept = held_alids(source)[keep]
    added_side = held_alids(increment)
    text = alid_text([*kept.tolist(), *added_side.tolist()])
    del added_side
    keys = AlidKeys.of(text)
    order = keys.order()
    ordered = text[order]
    del text
    begins = np.concatenate(([True], ordered[1:] != ordered[:-1]))
    starts = np.flatnonzero(begins)
    tied = keys.tied(order[starts])
    if tied.any():
        at = int(np.flatnonzero(tied)[0])
        raise AddRefused(f"the union holds {str(ordered[starts[at]])!r} and "
                         f"{str(ordered[starts[at + 1]])!r}, two spellings of one variant")
    del keys
    row_of = np.empty(len(order), dtype=np.int64)
    row_of[order] = np.cumsum(begins) - 1
    source_map = np.full(len(keep), -1, dtype=np.int64)
    source_map[keep] = row_of[: len(kept)]
    new = np.ones(len(starts), dtype=bool)
    new[row_of[: len(kept)]] = False
    return UnionAxis(source_map, row_of[len(kept):], len(starts),
                     tuple(str(alid) for alid in ordered[starts[new]].tolist()))


# ── the names at the merge (§7) ──────────────────────────────────────────────


@dataclass
class MergedAxis:
    """The spliced axis's rows, names and `source_alid`s, and every row whose name or
    `source_alid` the merge changed from SOURCE's, or whose SOURCE blank it kept (§7)."""

    variants: list[Any]
    rsids: dict[str, str]
    source_alids: list[str | None]
    changes: list[dict[str, Any]]
    kept_blanks: list[dict[str, Any]]
    #: The rows the merge wrote none for a collision, by row of the spliced axis.
    collided: list[int] = field(default_factory=list)


def merge_axes(
    source: Path, increment: Path, union: UnionAxis, *, disputed: frozenset[str],
    source_disputed: frozenset[str] | None, refuse: bool,
    collisions: tuple[CollisionRecord | None, CollisionRecord],
) -> MergedAxis:
    """Each row of the union axis, named as §7's table says: decided per ALID from each
    release's final name and each build's record of the variants its disputes reached
    (`disputed`, the Increment's; `source_disputed`, SOURCE's, None where SOURCE records
    none), and its `source_alid` from each build's record of the variants two origins
    collided onto (`collisions`: SOURCE's, None where it records none, then the
    Increment's). Under `refuse`, two names for one variant are refused, as the union
    build would refuse them."""
    from opengwasdb.variants.normalise import CanonicalVariant

    rows: list[list[Any]] = [[None, None] for _ in range(union.n_after)]
    for side, (path, image) in enumerate(((source, union.source_map),
                                          (increment, union.increment_map))):
        with closing(open_store(path).variant_axis(aliases=False)) as axis:
            for record in axis.records():
                if image[record.variant_index] >= 0:
                    rows[int(image[record.variant_index])][side] = record
    merged = MergedAxis([], {}, [], [], [])
    collided = _collided(rows, (source, increment), collisions)
    for at, (theirs, mine) in enumerate(rows):
        held = theirs if theirs is not None else mine
        merged.variants.append(CanonicalVariant(held.chromosome, held.position,
                                                held.effect_allele, held.other_allele))
        name = _merged_name(theirs, mine, held.alid in disputed, refuse, merged,
                            source_disputed)
        if name:
            merged.rsids[held.alid] = name
        merged.source_alids.append(_merged_source_alid(theirs, mine, merged, at in collided))
    return merged


def _collided(rows: Sequence[Sequence[Any]], paths: tuple[Path, Path],
              collisions: tuple[CollisionRecord | None, CollisionRecord]) -> set[int]:
    """The union rows where one release holds a `source_alid` and the other none, and
    that none is a collision: one its build recorded, or, for a SOURCE that records none
    (built before the record), one at a row it observed (`observed_at`), the inference
    whose limit ADR 0112 §7 names (§7)."""
    found: set[int] = set()
    for side, path in enumerate(paths):
        at = [i for i, pair in enumerate(rows) if _alone_without(pair, side)]
        found.update(_side_collided(rows, at, side, path, collisions[side]))
    return found


def _side_collided(rows: Sequence[Sequence[Any]], at: list[int], side: int, path: Path,
                   record: CollisionRecord | None) -> list[int]:
    """Of the rows `at`, those whose none on `side` is a collision (`_collided`): the
    record's where it decides the row, else inferred from observation (a SOURCE without
    a record, or the kept rows a partial record leaves unknown)."""
    if not at:
        return []
    own = np.asarray([rows[i][side].variant_index for i in at], dtype=np.int64)
    collided = np.zeros(len(at), dtype=bool) if record is None else record.collided_at(own)
    unknown = np.ones(len(at), dtype=bool) if record is None else ~record.decides(own)
    if unknown.any():
        collided[unknown] = observed_at(path, own[unknown])
    return [i for i, flag in zip(at, collided.tolist(), strict=True) if flag]


def _alone_without(pair: Sequence[Any], side: int) -> bool:
    """Whether both releases hold the row and only `side`'s `source_alid` is none."""
    if pair[0] is None or pair[1] is None:
        return False
    return _source_alid(pair[side]) is None and _source_alid(pair[1 - side]) is not None


def observed_at(path: Path, rows: np.ndarray) -> np.ndarray:
    """For each of `rows` of `path`'s shared axis, whether the release observed the
    variant (§7): an Overflow association there (its `by_variant` index), or a Dense cell
    it holds and did not impute. An Overflow holds no imputed cell (spec §2c)."""
    started = time.perf_counter()
    rows = np.asarray(rows, dtype=np.int64)
    offsets = release_arrays(path)["ragged"]["by_variant"]["offsets"]
    starts = np.asarray(offsets.get_coordinate_selection(rows))
    ends = np.asarray(offsets.get_coordinate_selection(rows + 1))
    seen = np.asarray((ends > starts) | _dense_observes(path, rows), dtype=bool)
    log.info("names: whether %s observed %d row(s), read in %.1f s (%d observed)",
             path.name, len(rows), time.perf_counter() - started, int(seen.sum()))
    return seen


def _dense_observes(path: Path, rows: np.ndarray) -> np.ndarray:
    """For each of `rows` (shared), whether a Dense cell there is held and not imputed:
    read a band at a time under the decoded-band budget (`band_rows`), only the bands
    that hold one, and of each only up to its last such row."""
    from opengwasdb.encoding.banding import band_rows
    from opengwasdb.encoding.codec import StoreCodec

    dense = _dense_rows_of(np.load(dense_to_shared_path(path)), rows)
    out = np.zeros(len(rows), dtype=bool)
    order = np.flatnonzero(dense >= 0)
    if not order.size:
        return out
    grid = release_arrays(path / "dense")
    missing = StoreCodec(open_store(path / "dense").manifest.encoding).missing_mask
    z, mask = grid["z"], mask_plane(grid)
    step = band_rows(int(z.shape[1]), inner_chunk_of(z)[0])
    order = order[np.argsort(dense[order], kind="stable")]
    bands = dense[order] // step
    for group in np.split(order, np.flatnonzero(np.diff(bands)) + 1):
        r0 = int(dense[group[0]] // step) * step
        local = dense[group] - r0
        r1 = r0 + int(local.max()) + 1
        held = None if mask is None else np.asarray(grid[mask][r0:r1])[local]
        seen = observed_cells(missing(np.asarray(z[r0:r1])[local]), mask, held)
        out[group] = seen.any(axis=1)
    return out


def _dense_rows_of(dense_to_shared: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Each shared row's Dense row, or -1 where the Dense axis does not hold it."""
    size = int(max(dense_to_shared.max(initial=-1), rows.max(initial=-1))) + 1
    inverse = np.full(size, -1, dtype=np.int64)
    inverse[dense_to_shared] = np.arange(len(dense_to_shared), dtype=np.int64)
    return np.asarray(inverse[rows], dtype=np.int64)


def _merged_name(theirs: Any, mine: Any, disputed: bool, refuse: bool, merged: MergedAxis,
                 source_disputed: frozenset[str] | None) -> str:
    """One row's name (§7's table); a change from SOURCE's, and a SOURCE blank kept
    against an Increment name, are listed on `merged`."""
    if theirs is None or mine is None:
        return _name(_held(theirs, mine))
    before, offered = _name(theirs), _name(mine)
    if not before:
        return _source_blank(theirs.alid, offered, source_disputed, merged)
    if offered == before or not (offered or disputed):
        return before
    reason = _withheld(theirs.alid, before, offered, refuse)
    merged.changes.append({"alid": theirs.alid, "field": "rsid", "before": before,
                           "after": None, "increment": offered or None, "reason": reason})
    return ""


def _held(theirs: Any, mine: Any) -> Any:
    """The one release's record, where only one holds the row."""
    return theirs if theirs is not None else mine


def _name(record: Any) -> str:
    return str(record.rsid or "")


def _source_blank(alid: str, offered: str, source_disputed: frozenset[str] | None,
                  merged: MergedAxis) -> str:
    """A SOURCE blank against the Increment's name (§7). A blank against a name is no
    conflict: where SOURCE's build recorded no dispute reaching the variant, no SOURCE
    source named it, and the Increment's name stands, as a union build's harvest takes it;
    listed as a change. Where SOURCE recorded one, or records none at all (a release built
    before #522, whose blanks cannot be told apart), the blank stays, and is listed."""
    if not offered:
        return ""
    if source_disputed is None or alid in source_disputed:
        merged.kept_blanks.append({"alid": alid, "increment": offered})
        return ""
    merged.changes.append({"alid": alid, "field": "rsid", "before": None, "after": offered,
                           "increment": offered, "reason": "only the Increment's sources named it"})
    return offered


def _withheld(alid: str, before: str, offered: str, refuse: bool) -> str:
    """Why SOURCE's name `before` is withheld at `alid`; two names under `refuse` are
    refused, as the union build would refuse them."""
    if not offered:
        return "the Increment's build recorded a dispute reaching it"
    if refuse:
        raise AddRefused(
            f"{alid} is {before} in SOURCE and {offered} in the Increment, both built "
            "under --on-rsid-conflict refuse: a union build would refuse it (ADR 0112 §7)"
        )
    return "the Increment names it otherwise"


def _merged_source_alid(theirs: Any, mine: Any, merged: MergedAxis,
                        collided: bool) -> str | None:
    """One row's `source_alid` (§7's second table). Two values that differ, or a value
    against a none at a row that release observed (`collided`), are the sidecar's collided
    state (ADR 0105 §8), as in the union. A value against a none at a row that release
    holds only as a panel row is no collision: the release that observed the variant names
    its source, as a union build does. A change from SOURCE's is listed."""
    if theirs is None or mine is None:
        return _source_alid(_held(theirs, mine))
    before, offered = _source_alid(theirs), _source_alid(mine)
    if before == offered:
        return before
    if collided or (before is not None and offered is not None):
        _collision(theirs.alid, before, offered, merged)
        return None
    if before is None:
        merged.changes.append({"alid": theirs.alid, "field": "source_alid", "before": None,
                               "after": offered, "increment": offered,
                               "reason": "only the Increment's sources observed it"})
        return offered
    return before


def _collision(alid: str, before: str | None, offered: str | None,
               merged: MergedAxis) -> None:
    """A collided row's `source_alid`, none; a change from SOURCE's value is listed."""
    merged.collided.append(len(merged.source_alids))
    if before is not None:
        merged.changes.append({"alid": alid, "field": "source_alid", "before": before,
                               "after": None, "increment": offered,
                               "reason": "two source variants collided onto one row"})


def _source_alid(record: Any) -> str | None:
    return record.source_alid or None


#: A splice's dispute record names whether the release it built on recorded its own: where
#: that one recorded none, the kept rows' disputes are unknown (spec §2c).
KEPT_UNKNOWN = "kept_unknown"


@dataclass(frozen=True)
class SourceDisputes:
    """What SOURCE's dispute record says (§7, spec §2c): the variants it lists, and
    whether its kept rows' disputes are unknown (no record, or `kept_unknown`)."""

    listed: frozenset[str]
    unknown: bool

    @classmethod
    def of(cls, source: OpenGWASDBStore) -> SourceDisputes:
        """SOURCE's record, read; a `kept_unknown` other than true or false is refused."""
        disputes = source.manifest.provenance.get(BUILD_INPUTS, {}).get("rsid_disputes")
        if not isinstance(disputes, Mapping) or not isinstance(disputes.get("alids"), list):
            return cls(frozenset(), True)
        unknown = disputes.get(KEPT_UNKNOWN, False)
        if not isinstance(unknown, bool):
            raise AddRefused(f"{source.path}: build_inputs.rsid_disputes.{KEPT_UNKNOWN} is "
                             f"{unknown!r}, neither true nor false")
        return cls(frozenset(disputes["alids"]), unknown)


def source_disputes(source: OpenGWASDBStore) -> frozenset[str] | None:
    """The variants SOURCE's builds recorded a dispute reaching (§7, spec §2c), or None
    where its blanks cannot be told apart (a withheld dispute or a variant no source
    named): a release built before #522, which records none, or one spliced onto such a
    release, whose record says its kept rows' disputes are unknown."""
    record = SourceDisputes.of(source)
    return None if record.unknown else record.listed


def spliced_disputes(
    source: SourceDisputes, increment: frozenset[str], changes: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """The spliced release's dispute record (§7, spec §2c): every variant SOURCE's record
    lists, whatever it says of its kept rows, every variant the Increment's build recorded
    a dispute reaching, and every row this merge withheld a name at, so a later splice
    withholds there too; and, where SOURCE's kept rows' disputes are unknown, that this
    release's are too, so a later splice keeps their blanks as it keeps a legacy
    SOURCE's. No key count spans two builds."""
    withheld = {c["alid"] for c in changes if c["field"] == "rsid" and c["after"] is None}
    return {"n_keys": None, "alids": sorted({*source.listed, *increment, *withheld}),
            KEPT_UNKNOWN: source.unknown}


def recorded_collisions(store: OpenGWASDBStore) -> CollisionRecord | None:
    """`store`'s collision record (§7, spec §2c, `store.collisions`), or None where it
    records none: a release built before the record, whose collisions the merge infers.
    A present entry that is not one, `null` included, is refused, never read as absent."""
    try:
        return recorded(store)
    except CollisionRecordError as exc:
        raise AddRefused(str(exc)) from exc


def spliced_record(
    source: CollisionRecord | None, increment: CollisionRecord, source_map: np.ndarray,
    increment_map: np.ndarray, merged: Sequence[int],
) -> CollisionRecord:
    """The spliced release's collision record (§7, spec §2c), on its axis: SOURCE's at
    the rows it keeps, the Increment's, and every row the merge itself collided. Where
    SOURCE's kept rows are unknown (it records none, or a partial record), so are they
    here: the record decides only the rows only the Increment brought, those SOURCE's
    partial record already decided, and every collision it holds."""
    collided = [*_mapped(increment.collided, increment_map), *merged]
    if source is not None:
        collided += _mapped(source.collided, source_map)
    if source is not None and source.known is None:
        return CollisionRecord.of(collided)
    brought = np.setdiff1d(increment_map[increment_map >= 0], source_map[source_map >= 0])
    known = [*brought.tolist(), *([] if source is None or source.known is None
                                  else _mapped(source.known, source_map))]
    return CollisionRecord.of(collided, known)


def kept_record(source: CollisionRecord, source_map: np.ndarray) -> CollisionRecord:
    """A drop's collision record: SOURCE's at the rows it keeps, renumbered (§7)."""
    known = None if source.known is None else _mapped(source.known, source_map)
    return CollisionRecord.of(_mapped(source.collided, source_map), known)


def _mapped(rows: np.ndarray, image: np.ndarray) -> list[int]:
    """`rows` through `image` onto the spliced axis, the rows it drops left out."""
    moved = image[np.asarray(rows, dtype=np.int64)]
    return [int(row) for row in moved[moved >= 0]]


def recorded_disputes(increment: OpenGWASDBStore) -> frozenset[str]:
    """The variants the Increment's build recorded a dispute reaching (§7, §12.1); a
    record that holds none is refused, never read as "no disputes" (`plan_add` refuses it
    first)."""
    disputes = increment.manifest.provenance.get(BUILD_INPUTS, {}).get("rsid_disputes")
    if not isinstance(disputes, Mapping) or not isinstance(disputes.get("alids"), list):
        raise AddRefused(f"{increment.path}: build_inputs records no rsid_disputes alids")
    return frozenset(disputes["alids"])


# ── the manifests: SOURCE's lists filtered, the Increment's appended (§4) ─────


def _number(value: Any, top: float) -> bool:
    return type(value) in (int, float) and isfinite(value) and 0 <= value <= top


def _info_states(threshold: Any) -> frozenset[str]:
    """The `info_score_state`s an INFO record's threshold allows (`InfoScorePolicy`, and
    `declared_score_state`'s `no_usable_scores` for a declared score); none where the
    threshold is neither null nor a number in [0, 1]."""
    if threshold is None:
        return frozenset({InfoScoreState.LEGACY_ABSENT, InfoScoreState.UNAVAILABLE})
    if not _number(threshold, 1):
        return frozenset()
    numeric = InfoScoreState.DISABLED if threshold == 0 else InfoScoreState.FILTERED
    return frozenset({numeric, InfoScoreState.NO_USABLE_SCORES})


def _maf_states(threshold: Any) -> frozenset[str]:
    """The `maf_state`s a MAF record's threshold allows (`MafPolicy`); none where the
    threshold is neither null nor a number in [0, 0.5]."""
    if threshold is None:
        return frozenset({MafState.UNAVAILABLE})
    if not _number(threshold, 0.5):
        return frozenset()
    return frozenset({MafState.DISABLED if threshold == 0 else MafState.FILTERED})


@dataclass(frozen=True)
class PolicyRecords:
    """A filter's per-Analysis record, as its build writes it (`build.py`'s
    `_info_score_provenance`, `_maf_provenance`): its state and threshold, its counts,
    which a splice's reconstruction leaves null, unknown (#522), and the state of an
    Analysis that declared no policy, which a build writes no block for where every
    Analysis takes it (spec §7a)."""

    state: str
    threshold: str
    undeclared: str
    counts: tuple[str, ...]
    states: Callable[[Any], frozenset[str]]

    @property
    def fields(self) -> tuple[str, ...]:
        return ("analysis_id", self.state, self.threshold, *self.counts)

    def absent(self, analysis_id: str) -> dict[str, Any]:
        """The record an Analysis whose release wrote no block takes: no policy declared,
        no threshold, every count unknown, never 0."""
        return {**dict.fromkeys(self.fields), "analysis_id": analysis_id,
                self.state: self.undeclared}

    def declares(self, record: Mapping[str, Any]) -> bool:
        return bool(record[self.state] != self.undeclared)

    def faults(self, record: Mapping[str, Any]) -> Iterator[str]:
        """What a record holds that its build does not write: other fields, a state its
        threshold does not allow, a count that is neither null nor a non-negative
        integer."""
        aid = record["analysis_id"]
        if set(record) != set(self.fields):
            yield f"{aid!r} holds {sorted(record)}, not exactly {list(self.fields)}"
            return
        state, allowed = record[self.state], self.states(record[self.threshold])
        if not isinstance(state, str) or state not in allowed:
            yield (f"{aid!r}: {self.state} {state!r:.40} with {self.threshold} "
                   f"{record[self.threshold]!r:.40}, which allows {sorted(map(str, allowed))}")
        if odd := [key for key in self.counts if not _count(record[key])]:
            yield f"{aid!r}: {odd} are neither null nor a non-negative integer"


def _count(value: Any) -> bool:
    """A filter's count: a non-negative integer, or null, unknown (#522)."""
    return value is None or (type(value) is int and value >= 0)


#: The INFO and MAF filters' records (stores #175, #176).
INFO_RECORDS = PolicyRecords(
    "info_score_state", "info_score_threshold", InfoScoreState.LEGACY_ABSENT,
    ("associations_observed", "associations_retained", "associations_below_threshold",
     "associations_missing", "associations_malformed", "associations_nonfinite",
     "associations_out_of_range", "associations_usable"), _info_states)
MAF_RECORDS = PolicyRecords("maf_state", "maf_threshold", MafState.UNAVAILABLE,
                            ("associations_below_threshold", "associations_missing"),
                            _maf_states)

#: The per-Analysis lists keyed by `analysis_id`, by path, and the filter whose records
#: they are, which an absent record is reconstructed by; None where it cannot be.
KEYED_RECORDS: Mapping[tuple[str, ...], PolicyRecords | None] = {
    ("maf", "analyses"): MAF_RECORDS,
    ("info_score", "analyses"): INFO_RECORDS,
    ("eaf_orientation", "analyses"): None,
    (BUILD_INPUTS, "source_assembly"): None,
    # A residual `se`'s Dense exceptions, which a `float16` Increment never records: the
    # added Analyses' entries are the splice's own count (`splice_se`, ruling 10).
    ("completion", "se_exceptions", "analyses"): None,
}

#: Each Analysis's effective assembly, which an attestation may give for SOURCE (§3).
_ASSEMBLY = (BUILD_INPUTS, "source_assembly")

#: The per-Analysis lists keyed by `analysis_id` that hold a record only for some
#: Analyses: those keeping per-variant N, and those excluded from it (ADR 0117). A side
#: without the list holds no such Analysis, so each side's are appended as they are (#587).
SPARSE_RECORDS: tuple[tuple[str, ...], ...] = (
    ("sample_size", "analyses"), ("sample_size", "excluded"),
    # The Analyses a completion left Observed-Only by name, with their reasons (#579).
    ("completion", "not_imputed"),
    # `repair-sample-sizes`' line per Analysis it repaired in place (#585): true of a kept
    # Analysis still; an added one was built with its N, so it holds none (#579).
    ("sample_size_repair", "analyses"),
    # `rescale-effects`' line per Analysis it corrected in place (ADR 0122): true of a kept
    # Analysis still; an added one was built on its own scale, so it holds none.
    (effect_rescale.RECORD, "analyses"),
)

#: The keyed lists whose writer may name an Analysis again, each later record following the
#: one before it: `rescale-effects`' second rescale of an Analysis names the line it follows
#: (ADR 0122), and its own `record_faults` holds the chain, not one record per Analysis.
CHAINED_RECORDS = ((effect_rescale.RECORD, "analyses"),)

#: The blocks whose lists are indexed by `analysis_index`, not keyed by id.
INDEXED_RECORDS = (("completion", "se_out_of_range"), ("completion", "crossover_overwritten"))

#: The indexed records a completion writes only where it has something to count, so that a
#: side without one counted zero for each of its Analyses: `crossover_overwritten` is
#: written only where the Overflow fold overwrote a cell (`hybrid.complete._Overwritten`).
ABSENT_MEANS_ZEROS = (("completion", "crossover_overwritten"),)


@dataclass(frozen=True)
class Membership:
    """The ids on each side of a splice's provenance: the kept and the added."""

    kept: tuple[str, ...]
    added: tuple[str, ...]


def appended_provenance(
    kept: dict[str, Any], increment: Mapping[str, Any], ids: Membership,
    *, manifest: ProvenanceManifest, orientation: Mapping[str, Any] | None = None,
    attested_assembly: str | None = None,
) -> dict[str, Any]:
    """`kept` (SOURCE's provenance, its per-Analysis lists already filtered) with the
    Increment's per-Analysis entries appended, by the known lists (`KEYED_RECORDS`,
    `INDEXED_RECORDS`), from both sides: a list one side lacks is reconstructed where
    its absence says what each record is, and refused by name where it does not; the
    Increment's ``manifest`` is first held to the check its plan met
    (`refuse_unsupported_provenance`). An added orientation record carries the
    method and reference it was verified by (`orientation`, D1). Where SOURCE recorded no
    assembly records and the registry attested one assembly for every row
    (`attested_assembly`, §3), each kept Analysis's record is that, marked `attested`:
    never SOURCE's own build record."""
    import copy

    out = copy.deepcopy(kept)
    refuse_unsupported_provenance(increment, ProvenanceSide(INCREMENT, ids.added, adding=True),
                                  manifest)
    for path, policy in KEYED_RECORDS.items():
        joined = _joined_records(out, increment, path, policy, ids, attested_assembly)
        if joined is None:
            continue
        theirs, mine = joined
        if path[0] == "eaf_orientation" and orientation:
            mine = [{**record, **orientation} for record in mine]
        _put(out, path, [*theirs, *mine])
    for path in SPARSE_RECORDS:
        _join_sparse(out, increment, path, ids)
    for path in INDEXED_RECORDS:
        _join_indexed(out, increment, path, ids)
    omit_undeclared_policies(out)
    return out


def omit_undeclared_policies(provenance: dict[str, Any]) -> None:
    """A filter's block omitted where none of the records a splice leaves declares a
    policy, its SOURCE's dropped and its Increment's declaring none included: a build
    writes none then, and an absent block means none was declared, never that a
    filter dropped nothing (spec §7a, #597). Its presence is the surviving records'."""
    for path, policy in KEYED_RECORDS.items():
        records = _at(provenance, path)
        if policy is None or not isinstance(records, list):
            continue
        if not any(policy.declares(record) for record in records):
            block = _at(provenance, path[:-1])
            del block[path[-1]]
            if not block:
                del provenance[path[0]]


def _join_sparse(
    out: dict[str, Any], increment: Mapping[str, Any], path: tuple[str, ...],
    ids: Membership,
) -> None:
    """A `SPARSE_RECORDS` list: SOURCE's kept records, then the Increment's, each naming an
    Analysis of its own side, or refused; left out where neither side holds one."""
    theirs, mine = _at(out, path), _at(increment, path)
    if theirs is None and mine is None:
        return
    _require_own(theirs or [], "SOURCE", ids.kept, path)
    _require_own(mine or [], "the Increment", ids.added, path)
    _put(out, path, [*(theirs or []), *(mine or [])])


def _require_own(
    records: list[Any], side: str, own: Sequence[str], path: tuple[str, ...]
) -> None:
    named = {record["analysis_id"] for record in records} - set(own)
    if named:
        raise AddRefused(
            f"provenance {'.'.join(path)}: {side}'s records name {sorted(named)}, none of "
            "its Analyses"
        )


def _joined_records(
    out: Mapping[str, Any], increment: Mapping[str, Any], path: tuple[str, ...],
    policy: PolicyRecords | None, ids: Membership, attested_assembly: str | None,
) -> tuple[list[Any], list[Any]] | None:
    """Each side's records at `path`, a side's missing list rebuilt or refused
    (`_reconstructed`); None where neither side holds one."""
    theirs, mine = _at(out, path), _at(increment, path)
    if theirs is None and mine is None:
        return None
    if theirs is None and path == _ASSEMBLY and attested_assembly is not None:
        theirs = [{"analysis_id": aid, "source_assembly": attested_assembly, "attested": True}
                  for aid in ids.kept]
    return (_reconstructed(theirs, ids.kept, policy, path, "SOURCE"),
            _reconstructed(mine, ids.added, policy, path, "the Increment"))


def _at(value: Any, path: tuple[str, ...]) -> Any:
    for key in path:
        if not isinstance(value, Mapping) or key not in value:
            return None
        value = value[key]
    return value


def _put(value: dict[str, Any], path: tuple[str, ...], item: Any) -> None:
    for key in path[:-1]:
        value = value.setdefault(key, {})
    value[path[-1]] = item


def _reconstructed(
    held: Any, ids: Sequence[str], policy: PolicyRecords | None, path: tuple[str, ...],
    side: str,
) -> list[Any]:
    """`held`, a side's list; where the side wrote none, its records rebuilt from what
    the absence means, each its filter's whole record (`PolicyRecords.absent`), never
    another record's fields; refused by name where nothing says what they are."""
    if isinstance(held, list):
        return held
    if not ids:
        return []
    if policy is None:
        raise AddRefused(
            f"provenance {'.'.join(path)} holds per-Analysis records in one release and "
            f"none in {side}, and they cannot be reconstructed (ADR 0112 §4)"
        )
    return [policy.absent(aid) for aid in ids]


def _join_indexed(
    out: dict[str, Any], increment: Mapping[str, Any], path: tuple[str, ...], ids: Membership,
) -> None:
    theirs, mine = _paired_indexed(out, increment, path, (len(ids.kept), len(ids.added)))
    if theirs is not None:
        _put(out, path, {key: [*theirs[key], *mine[key]] for key in theirs})


#: A side whose provenance has no `ABSENT_MEANS_ZEROS` key at all: only that means zeros.
_ABSENT = object()


def _paired_indexed(
    source: Mapping[str, Any], increment: Mapping[str, Any], path: tuple[str, ...],
    counts: tuple[int, int],
) -> tuple[Any, Any]:
    """Each side's record at an `INDEXED_RECORDS` path, a count per Analysis of its own
    under each key (``counts``: SOURCE's, the Increment's; `_counts_held`), a side without
    an `ABSENT_MEANS_ZEROS` key given zeros under the other's keys; (None, None) where
    neither holds it; refused where the two cannot be appended (§4). The plan and the
    writer both pair them here."""
    theirs = _counts_held(source, path, counts[0], "SOURCE")
    mine = _counts_held(increment, path, counts[1], INCREMENT)
    if theirs is _ABSENT and mine is _ABSENT:
        return None, None
    if path in ABSENT_MEANS_ZEROS:
        theirs, mine = (_zeros_beside(theirs, mine, counts[0]),
                        _zeros_beside(mine, theirs, counts[1]))
    if theirs is _ABSENT or mine is _ABSENT or set(theirs) != set(mine):
        raise AddRefused(
            f"provenance {'.'.join(path)}: SOURCE and the Increment do not hold the same "
            "per-Analysis lists, so the added Analyses' entries cannot be appended (§4)"
        )
    return theirs, mine


def _counts_held(tree: Mapping[str, Any], path: tuple[str, ...], n: int, side: str) -> Any:
    """`_ABSENT` where ``side``'s provenance has no key at ``path``; else its record, which
    must be a non-negative integer count per Analysis under each key (#579, fix round 1).
    A record held as null or damaged is a lost record, not "nothing overwritten", so it is
    refused rather than read as zeros."""
    parent = _at(tree, path[:-1]) if len(path) > 1 else tree
    if not isinstance(parent, Mapping) or path[-1] not in parent:
        return _ABSENT
    record = parent[path[-1]]
    if not _counts_per_analysis(record, n):
        raise AddRefused(
            f"provenance {'.'.join(path)}: {side} holds {record!r}, not a non-negative "
            f"integer count for each of its {n} Analyses; only an absent record means none "
            "was overwritten (§4)"
        )
    return record


def _counts_per_analysis(record: Any, n: int) -> bool:
    """Whether ``record`` holds, under each of its keys, a non-negative integer for each of
    ``n`` Analyses."""
    return isinstance(record, Mapping) and bool(record) and all(
        isinstance(counts, list) and len(counts) == n
        and all(type(count) is int and count >= 0 for count in counts)
        for counts in record.values()
    )


def _zeros_beside(record: Any, other: Any, n: int) -> Any:
    """``record``, or where a side holds none (`_ABSENT`), zeros for its ``n`` Analyses
    under the other side's keys (`ABSENT_MEANS_ZEROS`)."""
    if record is not _ABSENT:
        return record
    return {key: [0] * n for key in other}


#: `KEYED_RECORDS`' paths, as tuples of keys.
_KNOWN = frozenset(KEYED_RECORDS) | frozenset(SPARSE_RECORDS)

#: `repair-sample-sizes`' record, which it writes on a release's root manifest only
#: (`store.sample_size_repair`, spec §21.4).
REPAIR = "sample_size_repair"

#: The lists of `analysis_id`s a splice filters to the kept (`splice.release._kept_provenance`):
#: `repair-sample-sizes`' flagged Analyses, beside its lines (`SPARSE_RECORDS`, #597).
ID_LISTS = ((REPAIR, "flagged"),)

#: The Increment, as a refusal names it; each input's two manifests.
INCREMENT = "the Increment"
ROOT_MANIFEST, DENSE_MANIFEST = "manifest.json", "dense/manifest.json"


def follows_membership(value: Any) -> bool:
    """Whether a provenance value is a list of records keyed by `analysis_id`, which a
    splice filters to the kept and appends the added to: the one classifier both use."""
    return isinstance(value, list) and bool(value) and all(
        isinstance(item, Mapping) and "analysis_id" in item for item in value)


@dataclass(frozen=True)
class ProvenanceSide:
    """One input of a splice as its provenance is checked: SOURCE or the Increment, its
    Analyses in `analysis_index` order (the axis its per-Analysis records follow), and
    whether the splice adds, so an unknown keyed list cannot be appended."""

    name: str
    ids: tuple[str, ...]
    adding: bool


@dataclass(frozen=True)
class ProvenanceManifest:
    """Which of an input's manifests a provenance is, and the format it was written at,
    which says what shape its writers gave it (a crossover record's counts)."""

    where: str
    format_version: str | None
    #: Whether it is a Dense release's one manifest, both its root and its grid's.
    grid: bool = False

    @property
    def dense(self) -> bool:
        """Whether it describes a Dense grid: a Hybrid's Dense Component's, or a Dense
        release's own."""
        return self.grid or self.where == DENSE_MANIFEST

    @property
    def root(self) -> bool:
        return self.where == ROOT_MANIFEST

    @property
    def scored(self) -> bool:
        return completed_mask_plane(self.format_version) == R2_PRED


@dataclass(frozen=True)
class _Check:
    side: ProvenanceSide
    manifest: ProvenanceManifest
    held: frozenset[str]


@dataclass(frozen=True)
class _At:
    """Where the traversal is: the keys to a node (a list's item is `[i]`), whether a list
    lies on the way, so that no filter or append reaches it, and whether it lies inside a
    record whose contents only the index rule reads (a keyed row, an indexed record's
    counts, the lineage, which records other releases)."""

    path: tuple[str, ...] = ()
    listed: bool = False
    inside: bool = False

    def into(self, key: str, *, listed: bool = False) -> _At:
        held = not self.listed and (self.path in _CONTENTS_HELD or self.path == ("lineage",))
        return _At((*self.path, key), self.listed or listed, self.inside or held)

    @property
    def named(self) -> str:
        return "/".join(self.path)

    @property
    def registered(self) -> bool:
        """Whether this is a registered path, reached through mappings alone."""
        return not self.listed and not self.inside and self.path in _REGISTERED


def refuse_unsupported_provenance(
    provenance: Mapping[str, Any], side: ProvenanceSide, manifest: ProvenanceManifest,
) -> None:
    """Refuse, naming ``side``, its ``manifest`` and each path, the per-Analysis provenance
    a splice cannot carry (ADR 0112 §4, #597): the one check `--plan` and the writer share,
    by one traversal of every mapping and list (`_walk`). Lengths are read against
    ``side``'s own Analyses, never inferred from a list's length."""
    check = _Check(side, manifest, frozenset(side.ids))
    _refuse_faults(side.name, manifest.where,
                   [*_enclosing_faults(provenance), *_walk(provenance, _At(), check)])


def refuse_malformed_blocks(provenance: Mapping[str, Any], side: str, where: str) -> None:
    """Refuse, naming ``side`` and its manifest ``where``, a block on the way to a
    registered path that is held but is not a mapping (`_enclosing_faults`): the part of
    `refuse_unsupported_provenance` a splice applies as it first reads an input, before any
    planning read uses the block, so a null `completion` is refused by name, never met as
    a raw TypeError (#597)."""
    _refuse_faults(side, where, list(_enclosing_faults(provenance)))


def _refuse_faults(side: str, where: str, faults: list[str]) -> None:
    if faults:
        raise AddRefused(f"{side}'s {where}: " + "; ".join(faults)
                         + "; it is refused rather than carried stale or short (ADR 0112 §4)")


def _walk(value: Any, at: _At, check: _Check) -> Iterator[str]:
    """Every fault under ``value``:

    - an `analysis_index` anywhere, lineage and every record included: no writer records
      one in `provenance`, and no renumbering reaches it (ADR 0112 §2);
    - at a registered path, reached through mappings alone, what its writer does not
      write (`_registered_faults`);
    - elsewhere, a keyed list no filter or append reaches, and positional numbers under
      `completion` (`_list_faults`); any other value is ordinary metadata, kept whole."""
    if isinstance(value, Mapping) and "analysis_index" in value:
        yield (f"provenance {at.named or '(the block)'} names an analysis_index, which no "
               "splice renumbers: an index is valid only in its own release (ADR 0112 §2)")
    if at.registered:
        yield from _REGISTERED[at.path](value, at, check)
    elif isinstance(value, list) and not at.inside:
        yield from _list_faults(value, at, check)
    for item, where in _children(value, at):
        yield from _walk(item, where, check)


def _children(value: Any, at: _At) -> Iterator[tuple[Any, _At]]:
    if isinstance(value, Mapping):
        for key, item in value.items():
            yield item, at.into(str(key))
    elif isinstance(value, list):
        for i, item in enumerate(value):
            yield item, at.into(f"[{i}]", listed=True)


def _enclosing_faults(provenance: Mapping[str, Any]) -> Iterator[str]:
    """Each block on the way to a registered path that is held but is not a mapping, null
    included: what it would have held is lost, not absent."""
    seen: set[tuple[str, ...]] = set()
    for path in _REGISTERED:
        node: Any = provenance
        for depth, key in enumerate(path[:-1], start=1):
            if key not in node:
                break
            node = node[key]
            if not isinstance(node, Mapping) and path[:depth] not in seen:
                seen.add(path[:depth])
                yield (f"provenance {'/'.join(path[:depth])} is {node!r:.80}, not the block "
                       f"that holds {'/'.join(path[depth:])}")
            if not isinstance(node, Mapping):
                break


def _list_faults(value: list[Any], at: _At, check: _Check) -> Iterator[str]:
    """A keyed list at an unregistered path: an add cannot append it, and nothing filters
    one a list holds; a drop filters one a mapping holds, by valid ids of the input. A list
    of numbers under `completion`, whose writer counts per Analysis only in its
    `INDEXED_RECORDS`, is a positional count no splice renumbers."""
    if follows_membership(value):
        yield from _unknown_keyed(value, at, check)
    elif at.path[:1] == ("completion",) and _numbers(value):
        yield _positional(at)


def _unknown_keyed(value: list[Any], at: _At, check: _Check) -> Iterator[str]:
    if check.side.adding or at.listed:
        yield (f"provenance {at.named} holds per-Analysis records splice does not know "
               f"how to carry for {'an add' if check.side.adding else 'a drop'}")
    else:
        yield from _id_faults(at.named, [row["analysis_id"] for row in value], check)


def _positional(at: _At) -> str:
    return (f"provenance {at.named} holds counts by position, which the completion writes "
            f"only in {sorted('/'.join(p) for p in INDEXED_RECORDS)}, so no splice "
            "renumbers them")


def _numbers(value: list[Any]) -> bool:
    return bool(value) and all(type(item) in (int, float) for item in value)


def _keyed_faults(value: Any, at: _At, check: _Check) -> Iterator[str]:
    """A known keyed list: a list of records, each naming by `analysis_id` a distinct
    Analysis of its own input (each writer writes one record per Analysis, some for only
    some of them); held as anything else it would be rebuilt or dropped, so is refused."""
    if not isinstance(value, list):
        yield f"provenance {at.named} is {value!r:.80}, not a list of records keyed by analysis_id"
        return
    rows = [i for i, row in enumerate(value) if not isinstance(row, Mapping)
            or "analysis_id" not in row]
    if rows:
        yield f"provenance {at.named}: items {rows[:5]} are not records keyed by analysis_id"
        return
    yield from _id_faults(at.named, [row["analysis_id"] for row in value], check,
                          one_each=None if at.path in CHAINED_RECORDS else at.path[-1])


def _policy_faults(value: Any, at: _At, check: _Check) -> Iterator[str]:
    """A filter's keyed list (`KEYED_RECORDS`): a known keyed list, each record the whole
    record its build writes (`PolicyRecords.faults`), so that what a splice reads as
    declared, keeps and reconstructs beside it is what the build meant (#597)."""
    faults = list(_keyed_faults(value, at, check))
    yield from faults
    policy = KEYED_RECORDS[at.path]
    if faults or policy is None:
        return
    for record in value:
        yield from (f"provenance {at.named}: {fault}" for fault in policy.faults(record))


def _id_list_faults(value: Any, at: _At, check: _Check) -> Iterator[str]:
    """A known list of `analysis_id`s (`ID_LISTS`): distinct ids of its own input."""
    if not isinstance(value, list):
        yield f"provenance {at.named} is {value!r:.80}, not a list of analysis_ids"
        return
    yield from _id_faults(at.named, value, check, one_each=at.path[-1])


def _id_faults(
    where: str, named: list[Any], check: _Check, *, one_each: str | None = None,
) -> Iterator[str]:
    """Each name that is not text, each named twice where its writer names each Analysis
    once (``one_each``), and each that is none of the input's Analyses."""
    text = [aid for aid in named if isinstance(aid, str)]
    if odd := [aid for aid in named if not isinstance(aid, str)]:
        yield f"provenance {where} names {odd[:5]!r:.80}, which are not analysis_ids"
    if one_each is not None:
        yield from _twice(where, text, one_each)
    unheld = sorted(set(text) - check.held)
    if unheld:
        yield f"provenance {where} names {unheld}, none of {check.side.name}'s Analyses"


def _twice(where: str, named: list[str], one_each: str) -> Iterator[str]:
    if twice := sorted(aid for aid, n in Counter(named).items() if n > 1):
        yield f"provenance {where} names {twice} more than once: one {one_each} record per Analysis"


def _left_out_faults(value: Any, at: _At, check: _Check) -> Iterator[str]:
    """`completion.se_out_of_range`, by its owner (`LeftOut.from_provenance`)."""
    try:
        LeftOut.from_provenance({SE_OUT_OF_RANGE: value}, len(check.side.ids))
    except ValueError as exc:
        yield f"provenance {at.named}: {exc}"


def _crossover_faults(value: Any, at: _At, check: _Check) -> Iterator[str]:
    """`completion.crossover_overwritten`, as `hybrid.complete` writes it: on the Dense
    Component only, its format's counts (`crossover_parts`), each a non-negative integer
    per Analysis (`_counts_per_analysis`)."""
    parts = crossover_parts(scored=check.manifest.scored)
    if not check.manifest.dense:
        yield f"provenance {at.named} is written on the Dense Component only"
    elif not (isinstance(value, Mapping) and set(value) == set(parts)
              and _counts_per_analysis(value, len(check.side.ids))):
        yield (f"provenance {at.named} is {value!r:.80}, not {list(parts)} each a "
               f"non-negative integer count for each of its {len(check.side.ids)} Analyses")


def _repair_faults(value: Any, at: _At, check: _Check) -> Iterator[str]:
    """SOURCE's root `sample_size_repair`, held to its writer (`record_faults`); an
    Increment's, refused: it is built with its N, so no Analysis it adds holds repair
    evidence; one on a Dense Component, refused: the writer writes the root's only."""
    if check.side.name == INCREMENT:
        yield (f"provenance {REPAIR}: an Increment is built with its N, and a repair record "
               "there describes no Analysis a splice adds")
    elif not check.manifest.root:
        yield f"provenance {REPAIR} is written on the root manifest only"
    else:
        yield from (f"provenance {REPAIR} {fault}" for fault in record_faults(value))


def _rescale_faults(value: Any, at: _At, check: _Check) -> Iterator[str]:
    """SOURCE's root `effect_rescale`, held to its writer (`effect_rescale.record_faults`);
    an Increment's, or one on a Dense Component, refused, as a repair's is."""
    record = effect_rescale.RECORD
    if check.side.name == INCREMENT:
        yield (f"provenance {record}: an Increment is built on its true scale, and a rescale "
               "record there describes no Analysis a splice adds")
    elif not check.manifest.root:
        yield f"provenance {record} is written on the root manifest only"
    else:
        yield from (f"provenance {record} {fault}" for fault in effect_rescale.record_faults(value))


def _increment_rows_faults(value: Any, at: _At, check: _Check) -> Iterator[str]:
    """`increment_rows.analyses`, a Dense Increment's count of the rows its build dropped for
    having no place on SOURCE's axis (ADR 0125 §2). A splice moves it into its lineage entry,
    so a published release holds none."""
    if check.side.name != INCREMENT:
        yield f"provenance {at.named}: only an Increment records its rows"
    else:
        yield from _keyed_faults(value, at, check)


#: A Dense Increment's own record (`layouts.dense.increment.INCREMENT_ROWS`).
_INCREMENT_ROWS = ("increment_rows", "analyses")

#: What each registered path's writer writes, by its check.
_REGISTERED: Mapping[tuple[str, ...], Callable[[Any, _At, _Check], Iterator[str]]] = {
    **{path: _keyed_faults for path in _KNOWN},
    **{path: _policy_faults for path, policy in KEYED_RECORDS.items() if policy is not None},
    **{path: _id_list_faults for path in ID_LISTS},
    ("completion", SE_OUT_OF_RANGE): _left_out_faults,
    ("completion", CROSSOVER_OVERWRITTEN): _crossover_faults,
    (REPAIR,): _repair_faults,
    (effect_rescale.RECORD,): _rescale_faults,
    _INCREMENT_ROWS: _increment_rows_faults,
}
assert set(INDEXED_RECORDS) <= set(_REGISTERED), "every indexed record has its writer's check"

#: The registered paths whose contents are their records' own (rows, counts, ids).
_CONTENTS_HELD = (frozenset(_KNOWN) | frozenset(INDEXED_RECORDS) | frozenset(ID_LISTS)
                  | {_INCREMENT_ROWS})


# ── the new cells, coded under SOURCE's plan (§4, §5) ────────────────────────


def _mask_fault(name: str, values: np.ndarray) -> str | None:
    """What is wrong with a stored mask plane's `values`: an `imputed` other than 0 and 1, or
    an `r2_pred` code of 0, which no cell may hold (§15.1)."""
    bad = values == 0 if name == R2_PRED else (values != 0) & (values != 1)
    if not bad.any():
        return None
    return f"{name} holds {values[bad][0]} at {int(bad.sum())} cell(s), which is not a value of it"


@dataclass
class ExceptionShare:
    """Each added Analysis's `eaf` cells and the exceptions among them (§5): reported
    against ADR 0037's budget, never enforced, as completion does (ADR 0078)."""

    cells: np.ndarray
    exceptions: np.ndarray

    @classmethod
    def none(cls, n: int) -> ExceptionShare:
        return cls(np.zeros(n, dtype=np.int64), np.zeros(n, dtype=np.int64))

    def add(self, columns: np.ndarray, values: np.ndarray, codes: np.ndarray,
            encoding: Any) -> None:
        """Count the EAF-bearing cells of `columns` and those coded as exceptions."""
        from opengwasdb.store_reader.encoding.plan import EAF_EXCEPTION

        bearing = np.isfinite(np.asarray(values, dtype=np.float64))
        exceptional = bearing & (np.asarray(codes) == EAF_EXCEPTION) if encoding.eaf.is_residual \
            else np.zeros_like(bearing)
        np.add.at(self.cells, columns[bearing], 1)
        np.add.at(self.exceptions, columns[exceptional], 1)

    def report(self, ids: Sequence[str]) -> dict[str, dict[str, Any]]:
        return {
            aid: {"eaf_cells": int(c), "eaf_exceptions": int(e),
                  "eaf_exception_share": (round(int(e) / int(c), 6) if c else None)}
            for aid, c, e in zip(ids, self.cells, self.exceptions, strict=True)
        }


def _made_tables(eaf: Any, se: Any, coefficients: np.ndarray | None) -> dict[str, Any]:
    """The exact-value tables an add's coding makes: `eaf`'s exceptions, and `se`'s where
    the release's `se` is residual (`coefficients` given)."""
    return {"eaf_exception_index": eaf,
            **({"se_exception_index": se} if coefficients is not None else {})}


class AddedDense:
    """The Increment's Dense columns, as the spliced planes take them: `z` and `imputed`
    code for code (the plans are pinned equal), `eaf` coded once under SOURCE's plan
    against its `eaf_baseline`, `se` carried, or coded with `se_coefficients` (each added
    Analysis's row) against the EAF the spliced release stores, and the exact-value
    entries of the new columns.

    ``increment`` is where the Increment's grid is (`splice.release.SplicePlan.grid`), and
    ``source`` SOURCE's grid's arrays. ``fills`` gives a row SOURCE has no EAF Baseline at
    the median of the frequencies the Increment observed there (`baseline_rows`, ADR 0125
    §4); ``baseline``, once a plan holds it filled, is that whole baseline."""

    def __init__(self, increment: Path, source: Any, encoding: Any, n_kept: int,
                 n_after: int, share: ExceptionShare,
                 se_coefficients: np.ndarray | None = None, *,
                 baseline: np.ndarray | None = None, fills: bool = False) -> None:
        from opengwasdb.encoding.codec import EafExceptionBuilder, SeExceptionBuilder, StoreCodec

        self.increment = increment
        self.held = release_arrays(increment)
        self.mask_name = mask_plane(self.held) or "imputed"
        self.n_added = int(self.held["z"].shape[1])
        self.n_kept, self.n_after, self.encoding = n_kept, n_after, encoding
        self.codec = StoreCodec(encoding)
        self.baseline, self.reference = (
            np.asarray(source[name][:], dtype=np.float32) if name in source else None
            for name in ("eaf_baseline", "eaf_reference"))
        self.fills, self.filled = fills and self.baseline is not None, None
        if baseline is not None and self.baseline is not None:
            self.filled = np.isnan(self.baseline) & np.isfinite(baseline)
            self.baseline, self.fills = baseline, False
        #: The band last read, and what was read of it: each plane once a band (`_rows`).
        self._band: tuple[tuple[int, int] | None, dict[str, np.ndarray]] = (None, {})
        self.eaf_exceptions, self.se_exceptions = EafExceptionBuilder(), SeExceptionBuilder()
        self.se_coefficients = se_coefficients
        self.made = _made_tables(self.eaf_exceptions, self.se_exceptions, se_coefficients)
        self.share = share
        self._held: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    @property
    def n_rows(self) -> int:
        return int(self.held["z"].shape[0])

    def bands(self) -> Iterator[tuple[int, int]]:
        """The Increment's Dense rows, a stored shard (or chunk) of rows at a time."""
        plane = self.held["z"]
        step = int(plane.shards[0] if plane.shards else plane.chunks[0])
        for r0 in range(0, self.n_rows, step):
            yield r0, min(r0 + step, self.n_rows)

    def fresh(self) -> None:
        """Start a band of its own (`splice_dense`): new exception builders and a new
        share, so what `band` codes and counts is that band's alone."""
        from opengwasdb.encoding.codec import EafExceptionBuilder, SeExceptionBuilder

        self.eaf_exceptions, self.se_exceptions = EafExceptionBuilder(), SeExceptionBuilder()
        self.made = _made_tables(self.eaf_exceptions, self.se_exceptions, self.se_coefficients)
        self.share = ExceptionShare.none(self.n_added)

    def band(self, name: str, r0: int, r1: int) -> np.ndarray:
        """Rows `[r0, r1)` of the Increment's columns of plane `name`, as the spliced plane
        stores them after the kept."""
        if name == "se" and self.se_coefficients is not None:
            return self._coded_se(r0, r1)
        if name != "eaf":
            return self._rows(name, r0, r1)
        values, codes = self._coded_eaf(r0, r1, self.eaf_exceptions)
        self.share.add(self.columns(r0, r1).ravel(), values.ravel(), codes.ravel(),
                       self.encoding)
        return codes

    def _rows(self, name: str, r0: int, r1: int) -> np.ndarray:
        """Rows `[r0, r1)` of the Increment's plane `name`, read once however many of the
        band's planes are made from it: an SE is coded against the frequency, and a
        frequency is the panel's by the imputed mask."""
        if self._band[0] != (r0, r1):
            self._band = ((r0, r1), {})
        held = self._band[1]
        if name not in held:
            held[name] = np.asarray(self.held[name][r0:r1])
        return held[name]

    def baseline_rows(self, r0: int, r1: int) -> np.ndarray | None:
        """Rows `[r0, r1)` of the EAF Baseline the spliced plane is coded against: SOURCE's,
        and, where it has none and this fills, the build's own median (`eaf_baseline_from_grid`)
        of the frequencies the Increment observed there. An imputed cell's is the panel's, and
        never counts (ADR 0125 §4)."""
        from opengwasdb.encoding.codec import eaf_baseline_from_grid

        if self.baseline is None:
            return None
        rows = self.baseline[r0:r1]
        holes = np.isnan(rows)
        if not self.fills or "eaf" not in self.held or not holes.any():
            return rows
        observed = np.where(self.imputed(r0, r1)[holes] == 1, np.nan,
                            self._rows("eaf", r0, r1)[holes])
        rows = rows.copy()
        rows[holes] = eaf_baseline_from_grid(observed)
        return rows

    def columns(self, r0: int, r1: int) -> np.ndarray:
        """Each cell's added Analysis, by its index among the added."""
        return np.broadcast_to(np.arange(self.n_added, dtype=np.int64)[None, :],
                               (r1 - r0, self.n_added))

    def _positions(self, r0: int, r1: int) -> np.ndarray:
        """Each cell's flat position on the spliced grid."""
        rows = np.arange(r0, r1, dtype=np.int64)[:, None]
        positions: np.ndarray = rows * self.n_after + self.n_kept + self.columns(r0, r1)
        return positions

    def _baseline(self, r0: int, r1: int) -> np.ndarray | None:
        rows = self.baseline_rows(r0, r1)
        return None if rows is None else np.broadcast_to(
            rows[:, None], (r1 - r0, self.n_added))

    def _coded_eaf(self, r0: int, r1: int, exceptions: Any) -> tuple[np.ndarray, np.ndarray]:
        """Rows `[r0, r1)`'s exact frequencies and their codes, the exceptions going to
        `exceptions`."""
        values = (self._rows("eaf", r0, r1).astype(np.float32, copy=False) if "eaf" in self.held
                  else np.full((r1 - r0, self.n_added), np.nan, dtype=np.float32))
        codes = self.codec.encode_eaf(values, baseline=self._baseline(r0, r1),
                                      exceptions=exceptions, positions=self._positions(r0, r1))
        return values, codes

    def decoded_eaf(self, r0: int, r1: int) -> np.ndarray:
        """Rows `[r0, r1)`'s frequencies as a reader of the spliced release decodes them:
        the codes `append` writes, through the Store Reader's decoder, an imputed cell
        reading the panel's (`eaf_reference`). What a residual `se` is fitted, coded and
        decoded against (ruling 10)."""
        from opengwasdb.encoding.codec import EafExceptionBuilder
        from opengwasdb.store_reader.encoding.codec import StoreDecoder

        made = EafExceptionBuilder()
        _, codes = self._coded_eaf(r0, r1, made)
        panel = self.encoding.eaf.reference and self.reference is not None
        return StoreDecoder(self.encoding, eaf_exceptions=made.table()).decode_eaf(
            codes, baseline=self._baseline(r0, r1), positions=self._positions(r0, r1),
            imputed=self.imputed(r0, r1) if panel else None,
            reference=(np.broadcast_to(self.reference[r0:r1, None], codes.shape)
                       if panel and self.reference is not None else None),
        )

    def imputed(self, r0: int, r1: int) -> np.ndarray:
        """Rows `[r0, r1)`'s imputed flags: the `imputed` mask, or, where the Increment scores
        its fills, the cells whose `r2_pred` code is not 255 (§15.1). The plane itself is
        carried code for code (`_band`)."""
        return imputed_flags(self.mask_name, self._rows(self.mask_name, r0, r1))

    def require_valid_mask(self, r0: int, r1: int) -> None:
        """Refuse a mask value the format forbids in rows `[r0, r1)`: `validate` refuses it
        too, but a plan runs without `validate`, and it would be counted as observed or
        imputed when it is neither."""
        if fault := _mask_fault(self.mask_name, self._rows(self.mask_name, r0, r1)):
            raise AddRefused(f"the Increment's Dense {fault}, so its observed SEs cannot be "
                             "told from its imputed ones (ADR 0112 §5)")

    def se_values(self, r0: int, r1: int) -> np.ndarray:
        """Rows `[r0, r1)`'s SEs as the Increment carries them exactly: its `se_exact`,
        where it carries one (into an `int8_residual` release, ADR 0112 §3), else its
        `float16` plane, which a `float16` release stores as it is."""
        name = SE_EXACT if SE_EXACT in self.held else "se"
        return self._rows(name, r0, r1).astype(np.float64)

    def _coded_se(self, r0: int, r1: int) -> np.ndarray:
        """Rows `[r0, r1)`'s SEs coded into the residual plane, the exceptions kept."""
        assert self.se_coefficients is not None
        coded: np.ndarray = self.codec.encode_se(
            self.se_values(r0, r1), eaf=self.decoded_eaf(r0, r1),
            analysis_index=self.columns(r0, r1), coefficients=self.se_coefficients,
            positions=self._positions(r0, r1), exceptions=self.se_exceptions,
        )
        return coded

    def entries(self, index_name: str, r0: int, r1: int) -> tuple[np.ndarray, np.ndarray]:
        """The new columns' entries of the exact-value table `index_name` in rows
        `[r0, r1)`, keyed on the spliced grid: the Increment's own `z` entries re-keyed,
        and the `eaf` (and a residual `se`'s) exceptions `band` made since `fresh`. A table
        the Increment holds entries in that SOURCE's plan has no place for is refused."""
        if index_name in self.made:
            return _held_entries(self.held, index_name, self.made, "dense")
        if index_name not in self._held:
            self._held[index_name] = _held_entries(self.held, index_name, self.made, "dense")
        keys, values = self._held[index_name]
        lo, hi = np.searchsorted(keys, [r0 * self.n_added, r1 * self.n_added])
        keys, values = keys[lo:hi], values[lo:hi]
        rows, columns = keys // self.n_added, keys % self.n_added
        return rows * self.n_after + self.n_kept + columns, values


def _held_entries(
    held: Any, index_name: str, made: Mapping[str, Any], component: str
) -> tuple[np.ndarray, np.ndarray]:
    """The entries of exact-value table `index_name` an add brings: the exceptions its
    coding made (`made`, by table), or the Increment's own `z` entries as it keyed them.
    Any other table the Increment holds entries in has no place in SOURCE's plan:
    refused."""
    if index_name in made:
        table = made[index_name].table()
        return np.asarray(table.index, np.int64), np.asarray(table.value, np.float32)
    if index_name not in held:
        return np.empty(0, np.int64), np.empty(0, np.float32)
    keys = np.asarray(held[index_name][:], dtype=np.int64)
    if index_name != "z_overflow_index" and len(keys):
        raise AddRefused(f"the Increment's {component} {index_name} holds entries SOURCE's "
                         "plan has no place for")
    return keys, np.asarray(held[index_name.replace("_index", "_value")][:], dtype=np.float32)


#: Kept entries placed at a time by `merged_entries`: its scratch, whatever the table's size.
_MERGE_CHUNK = 10_000_000


def merged_entries(
    kept: tuple[np.ndarray, np.ndarray], added: tuple[np.ndarray, np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    """A Dense table's kept entries and the new columns', in key order: the two interleave
    row by row. Either side empty, the other is the table, as given, never copied. Else
    both arrive sorted and are merged into one output pair, each side placed a bounded
    chunk at a time (`_place`), so the scratch is one chunk's, never a table-length mask
    or position array (ADR 0112 §13's one-buffer re-key). The keys never tie: the two
    sides hold different columns."""
    if not len(added[0]):
        return kept
    if not len(kept[0]):
        return added
    n = len(kept[0]) + len(added[0])
    keys, values = np.empty(n, np.int64), np.empty(n, np.float32)
    for side, other in ((added, kept), (kept, added)):
        _place(side, other[0], keys, values)
    return keys, values


def _place(
    side: tuple[np.ndarray, np.ndarray], other: np.ndarray, keys: np.ndarray, values: np.ndarray
) -> None:
    """Write `side`'s sorted entries into the merged output where they fall among the
    sorted `other` keys, a bounded chunk at a time: an entry's place is its own index plus
    how many of the other side's keys precede it."""
    for lo in range(0, len(side[0]), _MERGE_CHUNK):
        chunk = side[0][lo : lo + _MERGE_CHUNK]
        to = np.arange(lo, lo + len(chunk)) + np.searchsorted(other, chunk)
        keys[to], values[to] = chunk, side[1][lo : lo + len(chunk)]


class AddedOverflow:
    """The Increment's Overflow segments, as the spliced CSR takes them, after the kept
    (§4): `variant_index` through `increment_map`, `z` code for code, `eaf` coded once
    under SOURCE's plan against the spliced per-variant baseline, and `se` carried, or
    coded with `se_coefficients` against the EAF the spliced release stores."""

    def __init__(self, increment: Path, encoding: Any, increment_map: np.ndarray,
                 n_kept_analyses: int, share: ExceptionShare,
                 se_coefficients: np.ndarray | None = None) -> None:
        from opengwasdb.encoding.codec import EafExceptionBuilder, SeExceptionBuilder, StoreCodec

        self.held = release_arrays(increment)["ragged"]
        self.offsets = np.asarray(self.held["offsets"][:], dtype=np.int64)
        self.variant_index = increment_map[np.asarray(self.held["variant_index"][:], np.int64)]
        self.codec, self.encoding = StoreCodec(encoding), encoding
        self.eaf_exceptions, self.se_exceptions = EafExceptionBuilder(), SeExceptionBuilder()
        self.se_coefficients = se_coefficients
        self.made = _made_tables(self.eaf_exceptions, self.se_exceptions, se_coefficients)
        self.n_kept_analyses, self.share = n_kept_analyses, share

    def segments(self) -> np.ndarray:
        """Each association's added Analysis, by its index among the added."""
        return np.searchsorted(self.offsets, np.arange(len(self.variant_index)),
                               side="right") - 1

    def offsets_after(self, kept: np.ndarray) -> np.ndarray:
        """The spliced CSR offsets: the kept segments', then the Increment's."""
        return np.concatenate([kept, kept[-1] + self.offsets[1:]]).astype(np.int64)

    def eaf_values(self) -> np.ndarray:
        return (np.asarray(self.held["eaf"][:], dtype=np.float32) if "eaf" in self.held
                else np.full(len(self.variant_index), np.nan, dtype=np.float32))

    def baseline(self, moved: np.ndarray, kept: np.ndarray) -> np.ndarray:
        """The spliced per-variant baseline: SOURCE's moved onto the new axis, NaN on a
        row no kept association holds (`kept`, a mask over the new axis); where that leaves
        NaN, the median of the Increment's frequencies there (a union build's); NaN on a
        row no association holds (§4)."""
        from opengwasdb.encoding.codec import eaf_baseline_from_pairs

        out = np.asarray(moved, dtype=np.float32).copy()
        held = np.asarray(kept, dtype=bool).copy()
        out[~held] = np.nan
        fill = eaf_baseline_from_pairs(self.variant_index, self.eaf_values(), len(out))
        out = np.where(np.isnan(out), fill, out).astype(np.float32)
        held[self.variant_index] = True
        out[~held] = np.nan
        return out

    def values(self, name: str, kept_total: int, baseline: np.ndarray | None) -> np.ndarray:
        """The Increment's whole sequence `name`, as the spliced CSR stores it from
        ordinal `kept_total` on."""
        if name == "variant_index":
            return self.variant_index
        if name == "se" and self.se_coefficients is not None:
            coded: np.ndarray = self.codec.encode_se(
                self.se_values(), eaf=self.decoded_eaf(baseline),
                analysis_index=self.segments(), coefficients=self.se_coefficients,
                positions=self._positions(kept_total), exceptions=self.se_exceptions,
            )
            return coded
        if name != "eaf":
            return np.asarray(self.held[name][:])
        values = self.eaf_values()
        codes = self._coded_eaf(values, baseline, self.eaf_exceptions, kept_total)
        self.share.add(self.segments(), values, codes, self.encoding)
        return codes

    def _positions(self, kept_total: int) -> np.ndarray:
        return kept_total + np.arange(len(self.variant_index), dtype=np.int64)

    def _coded_eaf(self, values: np.ndarray, baseline: np.ndarray | None, exceptions: Any,
                   kept_total: int) -> np.ndarray:
        codes: np.ndarray = self.codec.encode_eaf(
            values, baseline=None if baseline is None else baseline[self.variant_index],
            exceptions=exceptions, positions=self._positions(kept_total),
        )
        return codes

    def decoded_eaf(self, baseline: np.ndarray | None) -> np.ndarray:
        """Each added association's frequency as a reader of the spliced release decodes
        it: the codes `values` writes against the spliced `baseline`, through the Store
        Reader's decoder (ruling 10)."""
        from opengwasdb.encoding.codec import EafExceptionBuilder
        from opengwasdb.store_reader.encoding.codec import StoreDecoder

        made = EafExceptionBuilder()
        codes = self._coded_eaf(self.eaf_values(), baseline, made, 0)
        return StoreDecoder(self.encoding, eaf_exceptions=made.table()).decode_eaf(
            codes, baseline=None if baseline is None else baseline[self.variant_index],
            positions=self._positions(0))

    def se_values(self) -> np.ndarray:
        """Each added association's SE as the Increment carries it exactly
        (`AddedDense.se_values`)."""
        name = SE_EXACT if SE_EXACT in self.held else "se"
        return np.asarray(self.held[name][:], dtype=np.float64)

    def entries(self, index_name: str, kept_total: int) -> tuple[np.ndarray, np.ndarray]:
        """The new segments' entries of the exact-value table `index_name`, keyed by
        spliced ordinal: they follow every kept entry, so the table stays sorted."""
        keys, values = _held_entries(self.held, index_name, self.made, "Overflow")
        if index_name in self.made:
            return keys, values
        return kept_total + keys, values
