"""The Store Release envelope: paths, manifest, and atomic construction.

``OpenGWASDBStore`` owns the physical shape of a Store Release on disk --
where its artifacts live, how its manifest is read and amended, and how a
release is staged and committed atomically. It does not own the contents of
those artifacts: callers still work with ``zarr.Group`` and
``sqlite3.Connection`` objects for array/table access.
"""

from __future__ import annotations

import fcntl
import json
import logging
import os
import shutil
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import zarr

from opengwasdb.model.files import replace_durably
from opengwasdb.model.manifest import ADMISSION_COUNTS_FILE, normalise_coverage
from opengwasdb.store.arrays import STORE_ZARR_FORMAT, open_group
from opengwasdb.store.collisions import (
    COLLISION_FILENAMES,
    COLLISIONS,
    CollisionRecordError,
    check_record_files,
    declares_record,
    has_record,
)
from opengwasdb.store_reader import format as reader_format
from opengwasdb.store_reader.alid_index import ALID_INDEX_FILENAMES, alid_index_kind
from opengwasdb.store_reader.alid_sidecar import AlidSidecar
from opengwasdb.store_reader.enums import CompletionState, PrimaryStorageLayout
from opengwasdb.store_reader.format import (
    ABSENT,
    ALID_SIDECAR_FORMAT_VERSION,
    CPRA_FORMAT_VERSION,
    LAST_0_2_FORMAT_VERSION,
    UnsupportedFormatVersion,
    carries_alid_sidecar,
    carries_cpra,
    carries_index_metadata,
    carries_position_sidecar,
    carries_source_alid_sidecar,
    carries_variant_offsets,
    check_format_version,
    dense_component_shares_axis,
    indels_reference_first,
    parse_format_version,
    split_format_version,
    zarr_format_for_version,
)
from opengwasdb.store_reader.format import WRITTEN_FORMAT_VERSIONS as _READER_WRITTEN_FORMATS
from opengwasdb.store_reader.format import format_version_for as _base_format_version_for
from opengwasdb.store_reader.hybrid import dense_to_shared_path
from opengwasdb.store_reader.manifest import StoreManifest
from opengwasdb.store_reader.panel_axis import AnyVariantAxis, PanelVariantAxis
from opengwasdb.store_reader.position_sidecar import POSITION_SIDECAR_FILENAMES
from opengwasdb.store_reader.release import (
    ReleasePaths,
    StoreRelease,
    open_release,
    release_paths,
)
from opengwasdb.store_reader.rsid_index import MalformedRsidIndex, MissingRsidIndex
from opengwasdb.store_reader.source_alid_sidecar import SOURCE_ALID_SIDECAR_FILENAMES
from opengwasdb.store_reader.variant_axis import VARIANT_OFFSETS_FILENAME, source_sidecar_kind
from opengwasdb.variants.legacy_table import open_legacy_variant_table
from opengwasdb.variants.rsid_files import RSID_ALIAS_FILES as RSID_ALIAS_FILES
from opengwasdb.variants.rsid_files import RSID_INDEX_FILES as RSID_INDEX_FILES

if TYPE_CHECKING:
    import sqlite3


#: The source-build format advertised by the engine for the Stores release pin.
#: The Builders still stamp their actual features, and Reference Completion
#: preserves the parent's series. Stores selects this format with the paired
#: Byte Genome and dbSNP options.
CURRENT_FORMAT_VERSION = CPRA_FORMAT_VERSION


# The development lock predates integer rsid support. That reader's CPRA axis
# already ignores rsid files. The reconciled reader supplies the typed refusals
# and the release state for a CPRA-only axis.
_DBSNP_REFUSAL: type[UnsupportedFormatVersion] | None = getattr(
    reader_format, "MalformedDbsnpProvenance", None
)
_RSID_ENVELOPE_REFUSALS = (
    () if _DBSNP_REFUSAL is None else (_DBSNP_REFUSAL, MissingRsidIndex, MalformedRsidIndex)
)


#: A Hybrid's manifest-declared collision record along its shared Variant Axis (spec §2c).
COLLISION_RECORD_FORMAT_VERSION = "0.3.1"
WRITTEN_FORMAT_VERSIONS = tuple(sorted(
    {*_READER_WRITTEN_FORMATS, COLLISION_RECORD_FORMAT_VERSION}, key=parse_format_version
))


def format_version_for(
    *,
    carries_regions: bool,
    reference_first_indels: bool,
    records_se_out_of_range: bool = True,
    alid_sidecar: bool = True,
    carries_collision_record: bool = False,
    cpra_keys: bool = False,
    signed_for_alt: bool = False,
) -> str:
    """The lowest format that represents the files and features a release carries."""
    base = _base_format_version_for(
        carries_regions=carries_regions,
        reference_first_indels=reference_first_indels,
        records_se_out_of_range=records_se_out_of_range,
        alid_sidecar=alid_sidecar,
        cpra_keys=cpra_keys,
        signed_for_alt=signed_for_alt,
    )
    if not carries_collision_record:
        return base
    if base != ALID_SIDECAR_FORMAT_VERSION:
        raise ValueError("a collision record needs 0.3.0's Variant Axis (spec §2c)")
    return COLLISION_RECORD_FORMAT_VERSION


#: The first `format_version` whose `analyses.tsv` must record
#: `n_missing_se_out_of_range` on every row (ADR 0068, issue #338). Below it the
#: column may be absent or blank, which reads as unknown, never 0.
SE_OUT_OF_RANGE_COUNTED_SINCE = (0, 2, 3)


def records_se_out_of_range(version: str) -> bool:
    """Whether a Store of ``version`` records `n_missing_se_out_of_range` on every
    Analysis, and so holds no association whose SE is above 65,504 (ADR 0068)."""
    return parse_format_version(version) >= SE_OUT_OF_RANGE_COUNTED_SINCE


def completed_format_version(
    source_version: str, *, carries_regions: bool, carries_cpra_normal_form: bool = False
) -> str:
    """The `format_version` a Reference Completion of a ``source_version`` release is
    stamped: its source's features, and the count every completion records.

    A completion writes into its source's arrays, so it keeps every feature its
    source's stamp declares (ADR 0038 §4), and adds `n_missing_se_out_of_range`,
    which it counts as it writes (issue #338), and the variable-length ALID sidecar,
    which `write_variant_axis` writes for the completed axis (#467): a 0.2.2 or 0.2.3
    source completes to 0.3.0. A 0.4.0 source, keyed by CPRA and signed for ALT,
    completes to 0.4.0 (spec §21.4, #517): its panel rows are keyed by CPRA and signed
    for ALT as its own are (`completion.genome`).
    The source must already be one this build completes (`check_writable_format_version`).
    """
    check_format_version_stamp(
        source_version,
        carries_regions=carries_regions,
        carries_cpra_normal_form=carries_cpra_normal_form,
    )
    cpra = carries_cpra(source_version)
    return format_version_for(
        carries_regions=carries_regions,
        reference_first_indels=indels_reference_first(source_version),
        records_se_out_of_range=True,
        cpra_keys=cpra,
        signed_for_alt=cpra,
    )


def declares_cpra_normal_form(manifest: StoreManifest) -> bool:
    """Whether the manifest declares `cpra_normal_form`: what the stamp is judged beside."""
    return manifest.cpra_normal_form_entry is not ABSENT


def completed_manifest_version(source_version: str, source: StoreManifest) -> str:
    """`completed_format_version` for the release `source` describes, stamped `source_version`."""
    return completed_format_version(
        source_version,
        carries_regions=source.regions is not None,
        carries_cpra_normal_form=declares_cpra_normal_form(source),
    )


def check_format_version_stamp(
    version: str,
    *,
    carries_regions: bool,
    source: str = "release",
    carries_cpra_normal_form: bool = False,
    carries_collision_record: bool = False,
) -> str:
    """Return `version` if it is the stamp a release with these features gets
    (`format_version_for`); raise otherwise.

    A release stamped otherwise disagrees with itself: a 0.2.0 release carrying
    `regions.tsv` is one an older reader takes as fully understood, and a 0.2.1 one
    without it is not what any writer stamps. The stamp itself says whether the
    release's indels are spelt reference first (`indels_reference_first`), which
    `variant_table.indel_order` holds it to. Completion refuses a release stamped
    otherwise rather than re-stamp it, and `validate` fails it (spec §21.3).

    A version newer than every one this build writes (`newer_than_written`) is not
    judged: which stamp its features give is the rule of the package that writes it,
    and naming this build's stamp would send its owner to re-stamp it, the wrong fix,
    instead of upgrading (as package 0.9.0 tells a 0.2.2 release it "is 0.2.1").

    From 0.4.0 the stamp also says whether the manifest declares `cpra_normal_form`
    (`carries_cpra_normal_form`, spec §2): a release stamped 0.4.0 without it, and one of
    an earlier stamp that carries it, disagrees with itself (ADR 0108 §8).
    """
    if newer_than_written(version):
        raise UnsupportedFormatVersion(newer_than_written_text(version, source=source))
    if carries_cpra(version) != carries_cpra_normal_form:
        what = (
            "carries no cpra_normal_form, which every 0.4.0 release declares"
            if carries_cpra(version)
            else "carries cpra_normal_form, which only a 0.4.0 release declares"
        )
        raise UnsupportedFormatVersion(
            f"{source} is stamped {version}, but it {what} (spec §2, §21.3)"
        )
    if carries_collision_record and version != COLLISION_RECORD_FORMAT_VERSION:
        raise UnsupportedFormatVersion(
            f"{source} is stamped {version}, but {COLLISIONS} needs "
            f"{COLLISION_RECORD_FORMAT_VERSION} (spec §21.3)"
        )
    stamp = format_version_for(
        carries_regions=carries_regions,
        reference_first_indels=indels_reference_first(version),
        records_se_out_of_range=records_se_out_of_range(version),
        alid_sidecar=carries_alid_sidecar(version),
        cpra_keys=carries_cpra_normal_form,
        signed_for_alt=carries_cpra_normal_form,
        carries_collision_record=carries_collision_record,
    )
    if version != stamp:
        carried = _stamp_evidence(version, carries_regions, carries_collision_record)
        raise UnsupportedFormatVersion(
            f"{source} is stamped {version}, but a release carrying {carried} is {stamp} "
            "(spec §21.3)"
        )
    return version


def _stamp_evidence(version: str, carries_regions: bool, carries_collision_record: bool) -> str:
    if carries_collision_record:
        return COLLISIONS
    if version == COLLISION_RECORD_FORMAT_VERSION:
        return f"no {COLLISIONS} record"
    return "regions.tsv" if carries_regions else "no region table"


def _check_collision_placement(release: StoreRelease, source: str) -> None:
    for name in COLLISION_FILENAMES:
        path = release.data_path / name
        if path.exists() or path.is_symlink():
            raise UnsupportedFormatVersion(
                f"{source}: data.zarr/{name} belongs beside the Hybrid's Variant Table "
                "(spec §2c)"
            )
    if release.manifest.primary_layout is not PrimaryStorageLayout.HYBRID and has_record(release):
        raise UnsupportedFormatVersion(
            f"{source}: {COLLISIONS} belongs to the shared Variant Axis of a Hybrid release "
            "(spec §2c)"
        )


def check_release_format_stamp(
    release: StoreRelease, *, source: str = "release", check_collision_files: bool = True,
) -> str:
    """Hold features to their stamp. Validation reports file-set faults in its collision rule."""
    _check_collision_placement(release, source)
    manifest = release.manifest
    version = check_format_version_stamp(
        manifest.format_version,
        carries_regions=manifest.regions is not None,
        carries_collision_record=declares_record(manifest.provenance),
        carries_cpra_normal_form=declares_cpra_normal_form(manifest),
        source=source,
    )
    if check_collision_files and manifest.primary_layout is PrimaryStorageLayout.HYBRID:
        try:
            check_record_files(release)
        except CollisionRecordError as exc:
            raise UnsupportedFormatVersion(f"{source}: {exc.diagnostic}") from exc
    return version


def check_hybrid_component_format(
    hybrid: StoreRelease, dense: StoreRelease, *, source: str = "dense/manifest.json",
) -> None:
    """Match the Hybrid and Dense stamps before sharing their root Variant Axis."""
    outer = hybrid.manifest.format_version
    inner = dense.manifest.format_version
    if carries_cpra(outer) and inner != outer:
        raise UnsupportedFormatVersion(
            f"{source}: Hybrid format {outer} requires a {outer} Dense Component, "
            f"found {inner} (spec §2, §16)"
        )
    if outer in (ALID_SIDECAR_FORMAT_VERSION, COLLISION_RECORD_FORMAT_VERSION) and (
        inner != ALID_SIDECAR_FORMAT_VERSION
    ):
        raise UnsupportedFormatVersion(
            f"{source}: Hybrid format {outer} requires a {ALID_SIDECAR_FORMAT_VERSION} "
            f"Dense Component, found {inner} (spec §2c, §16)"
        )


def newer_than_written(version: str) -> bool:
    """Whether `version` is newer than every `format_version` this build writes in its
    series: a newer remainder of a series it reads (ADR 0041 §2), which a later package
    writes. A 0.2.4 release is one, though this build writes 0.3.0: what 0.2.4 adds to
    the 0.2 series is that package's, not 0.3.0's."""
    newest = _newest_written_in_series(version)
    return newest is not None and parse_format_version(version) > parse_format_version(newest)


def _newest_written_in_series(version: str) -> str | None:
    series = split_format_version(version)[0]
    written = [v for v in WRITTEN_FORMAT_VERSIONS if split_format_version(v)[0] == series]
    return written[-1] if written else None


def newer_than_written_text(version: str, *, source: str = "release") -> str:
    """What this build says of a release newer than it writes: upgrade, not re-stamp."""
    return (
        f"{source} is stamped {version}, newer than any format_version this build writes "
        f"in its series ({_newest_written_in_series(version)}), so which stamp its features "
        "give is the rule of "
        "the package that wrote it. Upgrade opengwasdb to judge its stamp or to complete "
        "it; do not re-stamp the release (spec §21.3)."
    )


def check_writable_zarr_layout(version: str, *, source: str = "release") -> int:
    """Return `version`'s Zarr on-disk format, refusing one this build cannot write.

    A pass that adds arrays to a release's own data group has to write them in
    the format that group already is: a Zarr v3 array in a `0.1.0` release --
    Zarr v2 -- puts a `zarr.json` beside the release's `.zgroup`, which zarr 3
    then reads as the group's format, hiding every v2 array it has (issue #313).

    The series-to-layout rule is `zarr_format_for_version`'s and what this build
    writes is `STORE_ZARR_FORMAT`'s. It is deliberately not a comparison with
    `CURRENT_FORMAT_VERSION`: that constant moves *within* a series (#381, to
    `0.2.2`), and a release of the same series stays writable when it does.
    """
    layout = zarr_format_for_version(version, source=source)
    if layout != STORE_ZARR_FORMAT:
        raise UnsupportedFormatVersion(
            f"{source} declares format_version={version!r}, whose arrays are stored in "
            f"Zarr format {layout}, and this build writes Zarr format {STORE_ZARR_FORMAT}: "
            "arrays written here would sit beside metadata that says otherwise, hiding "
            "every array the release has. Convert the 0.1.0 release with "
            "scripts/convert_store_to_0_2_0.py and write to the converted release; or "
            "rebuild the release from source."
        )
    return layout


log = logging.getLogger(__name__)


def connect_index(path: Path) -> sqlite3.Connection:
    """An `index.sqlite` connection with named columns; `sqlite3` is imported here, on use,
    so opening a Store Release does not load it (#465).

    Read-write, for the writers (`index_connection`), so it creates an index that
    is not there. Every read of a release's index opens it read-only instead,
    through `opengwasdb.variants.legacy_table.open_index_read_only` (#473)."""
    import sqlite3

    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    return conn


class DestinationExistsError(FileExistsError):
    """A staging/publication destination is already occupied.

    A ``FileExistsError`` subclass so every existing caller that catches
    ``FileExistsError`` (the release stager included) is unchanged, while a
    derived-artifact writer can tell "the destination exists" apart from an
    unrelated ``FileExistsError`` raised inside its staged body (#264 review).
    """


def check_writable_format_version(version: str, *, source: str = "release") -> str:
    """Return `version` if this build can write it; raise otherwise (ADR 0038 §4).

    Reference Completion writes into the source's arrays and therefore into the
    source's encoding, so a completed release keeps its source's
    `format_version` rather than being stamped with the current one. That is
    only honest while this build can actually write that format. A store on disk
    in a version this build does not write (`WRITTEN_FORMAT_VERSIONS`) would
    otherwise be stamped a version onto arrays that are not in it -- a store that
    lies about its own encoding, which is the failure class this project exists
    to avoid. 0.2.0, 0.2.1 and 0.2.2 are written by the same encoders (issue #430).

    Since #381 a source whose indels are sorted -- `0.2.1`, `0.2.0`, or a `0.1.0`
    Zarr v2 one -- is refused here: completing it would add panel ALIDs spelt
    reference first (ADR 0079) beside the source's own deletions spelt like
    insertions, one deletion under two ALIDs. Nothing in such a Store says which of
    its indels are deletions, so it is rebuilt, not converted (the converter keeps
    the sorted spelling), before it is completed.
    """
    check_format_version(version, source=source)
    if not indels_reference_first(version):
        # A completion would add panel ALIDs spelt by ADR 0079 to a Store whose
        # own deletions are spelt like insertions: one deletion, two ALIDs.
        raise UnsupportedFormatVersion(
            f"{source} is format_version={version!r}, which this build reads but does "
            "not complete. A "
            f"{version} Store sorts an indel's alleles, so a deletion in it is spelt "
            "like the insertion of the same sequence; this build spells an indel "
            "reference first (ADR 0079) and cannot tell which of its source's indels "
            "are deletions. Rebuild the release from source with this build, then "
            "complete the rebuilt release."
        )
    if version not in WRITTEN_FORMAT_VERSIONS:
        raise UnsupportedFormatVersion(
            f"{source} is format_version={version!r}, which this build reads but cannot "
            f"write (it writes {', '.join(map(repr, WRITTEN_FORMAT_VERSIONS))}). "
            "Completion preserves its source's format rather than re-encoding it "
            "(ADR 0038 §4), so this release cannot be completed by this build."
        )
    return version


# --- Store Release envelope (store-format spec §1/§10/§11/§16/§17) --------
#
# The closed set of top-level entries each Primary Storage Layout
# legitimately produces (issue #80): `opengwasdb.validation.validate` rejects
# a release carrying anything beyond this, the same way it was already
# checking that required entries are present but never that unexpected ones
# are absent -- the gap that let a stray Ragged `traits.tsv.gz` side-file
# (retired in issue #69) go unnoticed until a human spotted it (issues
# #69-#73 / PR #78). Reference Completion (§12) adds arrays inside
# `data.zarr/` and a `completion_quality` table inside `index.sqlite`. From
# 0.3.0 that table is all `index.sqlite` holds, so the file ships only with it
# (ADR 0102, #471): the constants leave it out, and `envelope_at` adds it by
# version and completion state.
_BASE_ENVELOPE: frozenset[str] = (
    frozenset(
        {
            "manifest.json",
            "analyses.tsv",
            "data.zarr",
            "variants.tsv.gz",
            "variants.tsv.gz.tbi",
            # rsid search index (issue #109). Every layout writes it, empty when the
            # source names no variants, so it belongs in the base envelope rather than
            # being optional per layout.
            "variant_rsid_bytes.npy",
            "variant_rsid_rows.npy",
        }
    )
    | set(AlidSidecar.FILENAMES)
    | set(POSITION_SIDECAR_FILENAMES)
    | set(SOURCE_ALID_SIDECAR_FILENAMES)
)

#: A release's `index.sqlite`: in every 0.2 release; from 0.3.0 only where it holds
#: `completion_quality` (`ships_index`).
INDEX_FILENAME = "index.sqlite"

#: Dense Observed-Only/Reference-Completed (§10, §16).
DENSE_ENVELOPE: frozenset[str] = _BASE_ENVELOPE | {"overview.html"}

#: Ragged Observed-Only/Reference-Completed (§11, §17) -- no `overview.html`,
#: which is Dense/Hybrid-only today -- and, optionally, `regions.tsv`, the region
#: table its build recorded and completion fills inside (issue #430).
RAGGED_ENVELOPE: frozenset[str] = _BASE_ENVELOPE | {"regions.tsv"}

#: A Hybrid release's own top-level entries (§16 introduces its nested
#: `dense/` Dense Component directory). The Dense Component's *own*
#: top-level entries are `HYBRID_DENSE_COMPONENT_ENVELOPE`, not this one.
HYBRID_ENVELOPE: frozenset[str] = _BASE_ENVELOPE | {"overview.html", "dense"}

#: A Hybrid release's nested `<store>/dense` Dense Component before format 0.3.0:
#: the ordinary Dense envelope plus `dense_to_shared.npy`, the Dense-row ->
#: shared-table index map only a Dense Component (never a standalone Dense
#: release) carries.
HYBRID_DENSE_COMPONENT_ENVELOPE: frozenset[str] = DENSE_ENVELOPE | {"dense_to_shared.npy"}

#: The same component from format 0.3.0 (#472, ADR 0102 §4): its grid, its manifest
#: and the map. It carries no Variant Table, `.tbi`, ALID, position or rsID sidecar,
#: `analyses.tsv` or `overview.html`: it reads the shared ones through the map. Its
#: `index.sqlite` ships where it holds `completion_quality` (`ships_index`).
SHARED_AXIS_DENSE_COMPONENT_ENVELOPE: frozenset[str] = frozenset(
    {"manifest.json", "data.zarr", "dense_to_shared.npy"}
)


def layout_envelope(layout: PrimaryStorageLayout, *, dense_component: bool) -> frozenset[str]:
    """The envelope constant of a release of `layout`, before its version and state:
    `dense_component` names a Hybrid's nested Dense Component (spec §16)."""
    if dense_component:
        return HYBRID_DENSE_COMPONENT_ENVELOPE
    return {
        PrimaryStorageLayout.DENSE: DENSE_ENVELOPE,
        PrimaryStorageLayout.RAGGED: RAGGED_ENVELOPE,
        PrimaryStorageLayout.HYBRID: HYBRID_ENVELOPE,
    }[layout]


def envelope_at(
    layout: PrimaryStorageLayout,
    format_version: str,
    completion_state: CompletionState,
    *,
    dense_component: bool,
) -> frozenset[str]:
    """The closed envelope of a release of `layout` (a Hybrid's nested Dense Component
    when `dense_component`), `format_version` and `completion_state`: its layout's
    constant (`layout_envelope`) with the ALID index that version carries
    (`alid_index_kind`) and no other, the position and `source_alid` sidecars only from
    0.3.0 (`carries_position_sidecar`, `carries_source_alid_sidecar`, #470),
    `variant_offsets.npy` only before it
    (`carries_variant_offsets`, #469), and `index.sqlite` where it ships (`ships_index`).
    A Dense Component from 0.3.0 is `SHARED_AXIS_DENSE_COMPONENT_ENVELOPE` and that
    `index.sqlite` alone (#472).

    The constants are what this build writes (0.3.0, the sidecars, no offsets, no
    `index.sqlite`). A 0.2 release carries the fixed-width pair and the offsets instead
    and neither the position nor the `source_alid` sidecar, and either one carrying the
    other's files fails its closed
    envelope (spec §1, §20); so does a 0.3.0 Observed-Only release carrying an
    `index.sqlite`.
    """
    ships = ships_index(layout, format_version, completion_state, dense_component=dense_component)
    if dense_component and dense_component_shares_axis(format_version):
        return SHARED_AXIS_DENSE_COMPONENT_ENVELOPE | ({INDEX_FILENAME} if ships else set())
    envelope = layout_envelope(layout, dense_component=dense_component)
    return (
        (envelope - ALID_INDEX_FILENAMES - _VERSIONED_SIDECARS - _rsid_files_before(format_version))
        | set(alid_index_kind(format_version).FILENAMES)
        | _rsid_files_from(format_version)
        | _position_sidecar_at(format_version)
        | _source_alid_sidecar_at(format_version)
        | _variant_offsets_at(format_version)
        | ({INDEX_FILENAME} if ships else set())
        | _hybrid_sidecar_files(layout, format_version)
    )


def _hybrid_sidecar_files(layout: PrimaryStorageLayout, format_version: str) -> set[str]:
    if layout is not PrimaryStorageLayout.HYBRID:
        return set()
    if carries_cpra(format_version):
        return {ADMISSION_COUNTS_FILE}
    if format_version == COLLISION_RECORD_FORMAT_VERSION:
        return set(COLLISION_FILENAMES)
    return set()


def _variant_offsets_at(format_version: str) -> frozenset[str]:
    """`variant_offsets.npy`, in a release of `format_version` that carries it: the 0.2
    and 0.1 series, which read their Variant Table by row offset."""
    carried = carries_variant_offsets(format_version)
    return frozenset({VARIANT_OFFSETS_FILENAME}) if carried else frozenset()


#: The sidecars a release carries from 0.3.0 on, which `envelope_at` adds by version.
_VERSIONED_SIDECARS = frozenset(POSITION_SIDECAR_FILENAMES) | frozenset(
    SOURCE_ALID_SIDECAR_FILENAMES
)


def _source_alid_sidecar_at(format_version: str) -> frozenset[str]:
    """The `source_alid` sidecar's files, in a release of `format_version` that carries
    them (#470), and from 0.4.0 the `source_cpra` sidecar's under their own names (spec
    §21.5), never the ALID ones; a 0.2 release holds `source_alid` in its Variant Table
    alone."""
    if not carries_source_alid_sidecar(format_version):
        return frozenset()
    return frozenset(source_sidecar_kind(format_version).FILENAMES)


#: The rsID index of 0.3.0 and earlier: dbSNP's integer index replaces it from 0.4.0
#: (spec §4.0, #524).
_RSID_STRING_FILENAMES = frozenset({"variant_rsid_bytes.npy", "variant_rsid_rows.npy"})

RSID_INTEGER_FILENAMES: frozenset[str] = frozenset({*RSID_INDEX_FILES, *RSID_ALIAS_FILES})


def _rsid_files_before(format_version: str) -> frozenset[str]:
    """The rsid files the base envelope names that a 0.4.0 release does not carry."""
    return _RSID_STRING_FILENAMES if carries_cpra(format_version) else frozenset()


def _rsid_files_from(format_version: str) -> frozenset[str]:
    """The rsid files a release of `format_version` carries beside the base's."""
    return RSID_INTEGER_FILENAMES if carries_cpra(format_version) else frozenset()


def _position_sidecar_at(format_version: str) -> frozenset[str]:
    """The position sidecar's files, in a release of `format_version` that carries them."""
    carried = carries_position_sidecar(format_version)
    return frozenset(POSITION_SIDECAR_FILENAMES) if carried else frozenset()


def ships_index(
    layout: PrimaryStorageLayout,
    format_version: str,
    completion_state: CompletionState,
    *,
    dense_component: bool,
) -> bool:
    """Whether a release of `layout` (a Hybrid's nested Dense Component when
    `dense_component`), `format_version` and `completion_state` carries `index.sqlite`.

    Every release of a version that carries the `metadata` table does
    (`carries_index_metadata`: the 0.2 series). From 0.3.0 the file holds only
    `completion_quality` (ADR 0102), so only a Reference-Completed release that holds
    its own carries one: every release but a Hybrid's outer one, whose Dense Component
    holds it (spec §16).
    """
    if carries_index_metadata(format_version):
        return True
    holds_its_own = dense_component or layout is not PrimaryStorageLayout.HYBRID
    return completion_state is CompletionState.REFERENCE_COMPLETED and holds_its_own


def _component_envelope(format_version: str, *, dense_component: bool) -> frozenset[str]:
    """A Reference-Completed Dense release's envelope at `format_version`: a Hybrid's
    Dense Component's when `dense_component`, a standalone one's otherwise. Taken
    Reference-Completed so `index.sqlite`, which #471 ships by state, is on both sides."""
    return envelope_at(
        PrimaryStorageLayout.DENSE,
        format_version,
        CompletionState.REFERENCE_COMPLETED,
        dense_component=dense_component,
    )


#: What a Hybrid's Dense Component carried at 0.2.3 and does not at 0.3.0 (#472): its
#: copy of the shared variants and Analyses, and the 0.2 indexes over that copy. What
#: the rewrite leaves out of a 0.2.3 component.
DENSE_COMPONENT_COPIES: frozenset[str] = _component_envelope(
    LAST_0_2_FORMAT_VERSION, dense_component=True
) - _component_envelope(ALID_SIDECAR_FORMAT_VERSION, dense_component=True)

#: What the unchanged Dense completion writes for a completed Dense Component, as for
#: a standalone 0.3.0 Dense release, and a 0.3.0 Dense Component does not carry: the
#: copies Hybrid completion drops once the shared table and the map are written (#472).
COMPLETED_DENSE_COMPONENT_COPIES: frozenset[str] = _component_envelope(
    ALID_SIDECAR_FORMAT_VERSION, dense_component=False
) - _component_envelope(ALID_SIDECAR_FORMAT_VERSION, dense_component=True)


@contextmanager
def directory_lock(directory: str | Path) -> Iterator[None]:
    """Hold an advisory exclusive ``flock`` on a directory's own inode.

    The lock primitive the publication and removal seams share.  The lock is
    the directory inode itself, flocked through an ``os.open`` handle, rather
    than a lock file.  A lock file has to live somewhere, and both obvious
    places fail: beside the destination it is renamed into the published
    release when that destination is a Hybrid release's nested Dense Component
    (staged at ``<outer-work>/dense``), and under the system temp directory its
    identity moves with ``TMPDIR`` and private temp namespaces -- two callers
    that do not share a temp root would not contend -- while a tmp cleaner can
    unlink it mid-hold, dropping the lock without any process noticing.  A
    directory inode is a stable filesystem identity, exists by the time a
    commit runs, and creates no entry that could be published.

    The cost is granularity: every destination in one directory shares this
    lock, so commits to different names in the same directory are serialised
    for the duration of a commit, including deletion of a replaced one.

    Advisory and host-local: ``flock`` is enforced by the local kernel and is
    released when the holding process dies, so a crashed writer cannot leave a
    destination permanently locked.  Whether it also serialises processes on
    another host depends on the filesystem -- NFS and other network
    filesystems may not propagate ``flock``, so this is not a cross-host lock.

    Two requirements follow, and both fail loudly rather than degrading: the
    directory must be openable for reading (``os.open(O_RDONLY)`` needs
    read/search permission on it), and the filesystem must implement ``flock``
    on directories.
    """
    fd = os.open(Path(directory), os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


@contextmanager
def destination_lock(dst: str | Path) -> Iterator[None]:
    """Serialise writes that publish or remove ``dst``, by locking its parent.

    The lock is held for the publication/removal window only, never the build.

    A filesystem that refuses ``flock`` outright fails the write loudly rather
    than proceeding unserialised.  Each rename inside a critical section is
    still atomic by the filesystem's own guarantee.
    """
    with directory_lock(Path(dst).parent):
        yield


def _adopt_staging_work_dir(
    work: Path, source: Path, announce: Callable[[Path], None] | None = None,
) -> None:
    """Replace this invocation's fresh work dir with a retained one.

    ``staging(adopt=...)`` is how a resumed build keeps writing the release a
    previous invocation left behind: the empty directory ``_new_staging_work_dir``
    just created exists only to be replaced, and the retained release is
    renamed into its place so the commit at the end of the context publishes it
    exactly as it publishes any other release. The rename requires one
    filesystem, so the retained release must be a sibling of the destination --
    which is where a checkpoint lives.

    ``announce`` is told ``work`` before the rename, so a caller can record where the
    retained release is going before it goes: a kill between the rename and any record
    made after it would leave the release under a name nothing recorded.
    """
    if not source.exists():
        raise FileNotFoundError(f"staging(adopt=...) was given {source}, which does not exist")
    if announce is not None:
        announce(work)
    shutil.rmtree(work)
    source.rename(work)


def _discard_staging_work_dir(work: Path, retain_to: Path | None) -> None:
    """Remove this invocation's work dir, or move it out of the way instead.

    ``staging(retain_on_failure_to=...)`` is how a build that crashed keeps the
    release it had written: the caller gets the partial release at ``retain_to``
    to resume from rather than losing it. The move is a rename, so it needs one
    filesystem. A failure to retain is reported and the work directory is
    removed: the exception being handled is the one worth propagating, and a
    silent no-op would leave a build that believes it has a checkpoint.
    """
    if retain_to is None:
        shutil.rmtree(work, ignore_errors=True)
        return
    if not work.exists():
        return
    try:
        if retain_to.exists():
            shutil.rmtree(retain_to)
        retain_to.parent.mkdir(parents=True, exist_ok=True)
        work.rename(retain_to)
    except OSError:
        log.warning("Could not retain staged release at %s; removing %s", retain_to, work)
        shutil.rmtree(work, ignore_errors=True)


def _new_staging_work_dir(dst: Path) -> Path:
    """Create this invocation's own staging directory beside ``dst``.

    Unique, and never reused. A fixed ``.{name}.tmp`` was the defect this
    replaces: a second invocation for the same destination deleted the
    directory the first was still writing, and the first build then failed
    mid-run with ``variant_offsets.npy`` ENOENT. A name collision raises
    rather than being cleaned up, for the same reason -- deleting a directory
    is only safe when this call created it.

    ``mkdir`` rather than ``tempfile.mkdtemp`` so the published release keeps
    the umask-derived mode an ordinary staging ``mkdir`` gave it, instead of
    ``mkdtemp``'s private 0700.
    """
    token = f"{os.getpid()}.{uuid.uuid4().hex[:12]}"
    work = dst.with_name(f"{_staging_prefix(dst)}{token}")
    work.mkdir()
    return work


def _staging_prefix(dst: Path) -> str:
    return f".{dst.name}.tmp."


def staging_work_dir(dst: str | Path, name: str) -> Path:
    """The staging directory ``name`` names beside ``dst``: one `_new_staging_work_dir`
    could have made for it, and nothing else -- not ``dst``, another release or any path
    out of its directory. Raises ``ValueError`` for any other name, so a record that names
    where a staged release went cannot send a move anywhere else."""
    dst = Path(dst)
    prefix = _staging_prefix(dst)
    if not name.startswith(prefix) or len(name) == len(prefix) or Path(name).name != name:
        raise ValueError(f"{name!r} is not this destination's staging ({prefix}*)")
    return dst.parent / name


def _commit_staged_release(
    dst: Path, work: Path, *, overwrite: bool, what: str = "release"
) -> None:
    """Publish the fully-written ``work`` directory at ``dst``, atomically.

    The destination is checked again *under the parent-directory lock* rather
    than trusting the check ``staging()`` made before the build began:
    another process may have published to ``dst`` while this one was writing,
    and a no-overwrite commit must fail loudly instead of clobbering it. That
    entry-time check is fail-fast only -- it cannot see a future publication,
    and it is not the thing that makes the decision.

    Replacement keeps the old release reachable throughout: it is renamed to a
    ``.{name}.old`` sibling, the new release is renamed in, and only then is
    the old one deleted. A failure between the two renames moves the old
    release back, so a failed commit leaves ``dst`` exactly as it was found
    rather than absent or half-swapped.

    ``overwrite=True`` is serialised by the lock but deliberately **last
    writer wins**: both builds commit successfully and the later one replaces
    the earlier, with no error and no record that a release was superseded.
    The lock only makes each replacement atomic and ordered; it does not decide
    which build *should* win, and it cannot stop two callers from doing
    redundant work. A higher-level orchestrator that must not schedule two
    builds for one destination, or that must reap a ``.{name}.tmp.*``
    directory orphaned by a killed build, is therefore complementary to this
    lock, not interchangeable with it (ADR 0043).
    """
    with destination_lock(dst):
        if dst.exists() and not overwrite:
            raise DestinationExistsError(
                f"output path already exists: {dst} "
                f"(another process published a {what} there while this one was staging)"
            )
        if dst.exists():
            old = dst.with_name(f".{dst.name}.old")
            if old.exists():
                shutil.rmtree(old)
            dst.rename(old)
            try:
                work.rename(dst)
            except BaseException:
                old.rename(dst)
                raise
            shutil.rmtree(old, ignore_errors=True)
        else:
            work.rename(dst)


@contextmanager
def _staged_directory(
    dst: Path, *, overwrite: bool, retain_to: Path | None, what: str,
    hand_back: Callable[[Path], bool] | None = None,
) -> Iterator[Path]:
    """The isolation/publication window both staging seams share (ADR 0043).

    Creates a unique ``.{name}.tmp.*`` sibling of ``dst``, yields its path, and
    on a clean exit commits it under the parent-directory lock.  Any
    ``BaseException`` -- from the body or from the commit -- discards this
    invocation's work directory (moving it to `retain_to` when a checkpointed
    build asked for that) and re-raises; unless ``hand_back``, told the work
    directory first, says it has taken it (`_discard_unless_handed_back`).
    """
    if dst.exists() and not overwrite:
        raise DestinationExistsError(f"output path already exists: {dst}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    work = _new_staging_work_dir(dst)
    try:
        yield work
    except BaseException:
        _discard_unless_handed_back(work, retain_to, hand_back)
        raise
    try:
        _commit_staged_release(dst, work, overwrite=overwrite, what=what)
    except BaseException:
        # `work` is still there exactly when the swap did not complete; if it
        # did, it has been renamed to `dst` and this is a no-op.
        _discard_unless_handed_back(work, retain_to, hand_back)
        raise


def _discard_unless_handed_back(
    work: Path, retain_to: Path | None, hand_back: Callable[[Path], bool] | None,
) -> None:
    """Discard (or retain) a failed invocation's ``work`` as `_discard_staging_work_dir`
    does, unless ``hand_back`` takes it: a caller whose own record names the release it
    holds keeps it there, or moves it, and the staging never deletes it. A hand-back that
    raises leaves ``work`` where it is."""
    if hand_back is not None and hand_back(work):
        return
    _discard_staging_work_dir(work, retain_to)


@dataclass(frozen=True)
class OpenGWASDBStore(StoreRelease):
    """A local Store Release opened from an explicit path.

    The Store Reader's read-only `StoreRelease` (#464), with what writes to a
    release added: its arrays opened in any mode, its ``index.sqlite``,
    in-place manifest writes (provenance amendment, an optional component's entry) and
    atomic staging. `open_store` opens one with
    opengwasdb's reader of the 0.2.x Store Variant Table
    (`open_legacy_variant_table`).

    Frozen: the manifest a caller holds never changes under them. An in-place
    manifest write (``amend_provenance``, ``set_manifest_entry``) rebinds it to a
    fresh instance rather than mutating this one.
    """

    # ---- opening -----------------------------------------------------------

    @classmethod
    def open(cls, path: str | Path) -> OpenGWASDBStore:
        """Alias for the module-level :func:`open_store`."""
        return open_store(path)

    def dense_component(self) -> OpenGWASDBStore:
        """`StoreRelease.dense_component`, opened as an `OpenGWASDBStore`."""
        self._require_hybrid()
        return open_store(self.path / "dense")

    def validation_variant_axis(self) -> AnyVariantAxis:
        """The axis used by validation, whose CPRA rsid rules inspect their own files."""
        if not carries_cpra(self.manifest.format_version):
            return self.variant_axis(aliases=False)
        shared = self.shared_root
        path = shared if shared is not None else self.path
        manifest = self.manifest if shared is None else StoreManifest.load(path)
        reader = StoreRelease(path, manifest, legacy=open_legacy_variant_table)
        # Use the reader's CPRA-only state on this private handle. The release
        # shared with other callers still opens its query axis strictly.
        if _DBSNP_REFUSAL is not None:
            object.__setattr__(reader, "_rsid_support", False)
        if shared is None:
            return reader.own_variant_axis(aliases=False)
        # Read the panel map first so a failed map open leaves no shared axis to close.
        panel = np.load(dense_to_shared_path(shared), mmap_mode="r")
        return PanelVariantAxis(reader.own_variant_axis(aliases=False), panel)

    # ---- array / table access -----------------------------------------

    def arrays(self, mode: str = "r") -> zarr.Group:
        """Open this release's ``data.zarr`` group."""
        return open_group(self.data_path, mode)

    def index_connection(self) -> sqlite3.Connection:
        """Open a connection to this release's ``index.sqlite``."""
        return connect_index(self.index_path)

    # ---- provenance amendment -------------------------------------------

    def amend_provenance(self, patch: dict[str, Any]) -> OpenGWASDBStore:
        """Fold additional facts into ``manifest.json``'s provenance dict, in place.

        One of the two in-place manifest writes against a built release, with
        `set_manifest_entry` -- e.g. folding release-level Catalogue facts into
        a store's manifest after the fact (``ancestry/subset.py``), or a format
        migration updating its own provenance
        (``scripts/migrate_store_to_analyses_tsv.py``). Everything else that
        changes association data or metadata derives a new release via
        ``staging()`` instead (spec §21.4).

        Returns a new ``OpenGWASDBStore`` bound to the amended manifest;
        this instance is left untouched.
        """

        def fold(data: dict[str, Any]) -> None:
            data["provenance"] = {**data.get("provenance", {}), **patch}

        return self._rewrite_manifest(fold)

    def set_manifest_entry(self, key: str, value: Any | None) -> OpenGWASDBStore:
        """Write the manifest's entry `key`, or remove it when `value` is None, in place.

        The other in-place manifest write: the entry declaring an optional component
        added to an existing release, the Clumps' ``clumps`` (spec §2, §21.4, ADR 0106
        §10), which only the step that writes that component writes. Every other key is
        kept as the manifest holds it. Returns a new ``OpenGWASDBStore`` bound to the
        rewritten manifest.
        """

        def put(data: dict[str, Any]) -> None:
            if value is None:
                data.pop(key, None)
            else:
                data[key] = value

        return self._rewrite_manifest(put)

    def _rewrite_manifest(self, change: Callable[[dict[str, Any]], None]) -> OpenGWASDBStore:
        """The in-place write of ``manifest.json`` behind `amend_provenance` and
        `set_manifest_entry`: read it, `change` it, write it beside itself and rename it over
        itself, so a reader sees the old manifest or the new one. (The Ragged variant-index
        build records its index with a rename of its own,
        `layouts.ragged.by_variant._record_index_in_manifest`.)

        The write is `model.files.replace_durably`: the file keeps its mode and group, and
        is flushed to disk before the rename and the directory after.

        The rewrite also leaves the coverage in the written vocabulary: editing a
        published release's metadata to it is the one in-place edit the pre-release
        rule allows (ADR 0064 §5), and it keeps `full` from surviving in a manifest
        this build just wrote (#298).
        """
        data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        change(data)
        normalise_coverage(data)
        replace_durably(
            self.manifest_path, json.dumps(data, indent=2, sort_keys=True) + "\n"
        )
        return OpenGWASDBStore(
            path=self.path, manifest=StoreManifest.from_dict(data), legacy=self.legacy
        )

    # ---- staging / atomic construction ----------------------------------

    @staticmethod
    @contextmanager
    def staging(
        dest_path: str | Path,
        *,
        overwrite: bool = False,
        adopt: Path | None = None,
        on_adopt: Callable[[Path], None] | None = None,
        retain_on_failure_to: Path | None = None,
        hand_back: Callable[[Path], bool] | None = None,
    ) -> Iterator[StagedRelease]:
        """Construct a release atomically at ``dest_path``.

        Each invocation writes into its **own** unique ``.{name}.tmp.*``
        sibling, so two builds for one destination -- or a second build after
        a crash -- can never delete or corrupt each other's work. Publication
        happens on successful exit from the ``with`` block, under a
        parent-directory advisory lock that re-checks the destination: a
        no-overwrite build that loses a race with a concurrent publisher
        fails loudly rather than replacing it.

        Replacing an existing release (``overwrite=True``) is two renames
        under that lock -- the old release aside, the new one in -- so
        ``dest_path`` is never absent while a large store is deleted
        (`_commit_staged_release` has the rest). It is last writer wins; an
        orchestrator that must not schedule two builds for one destination is
        complementary to this context, not interchangeable with it (ADR 0043).

        On error or interruption -- any ``BaseException``, including
        ``KeyboardInterrupt`` and ``SystemExit`` -- this invocation's own work
        directory is discarded and ``dest_path`` is left as it was found.

        The two opt-in parameters serve a checkpointed build (issue #227)
        without breaking that atomicity: ``adopt`` is the retained work
        directory a resumed build carries on writing, and
        ``retain_on_failure_to`` is where a failure moves this invocation's own
        instead of deleting it. Both are renames, so the path must be on this
        filesystem; each defaults to ``None``, preserving every existing
        caller's behaviour. ``on_adopt`` is told the work directory before ``adopt`` is
        renamed into it (`_adopt_staging_work_dir`). ``hand_back`` is offered the work
        directory on any failure, the commit's included, before it is discarded; it returns
        True once it has taken it (`_discard_unless_handed_back`).
        """
        dst = Path(dest_path)
        with _staged_directory(
            dst, overwrite=overwrite, retain_to=retain_on_failure_to, what="release",
            hand_back=hand_back,
        ) as work:
            if adopt is not None:
                _adopt_staging_work_dir(work, Path(adopt), on_adopt)
            yield StagedRelease(work)


@contextmanager
def staged_named_group(
    dest_path: str | Path, *, overwrite: bool = False
) -> Iterator[Path]:
    """Stage one named directory inside a published tree, atomically.

    The named-group companion of `OpenGWASDBStore.staging` (ADR 0043), for a
    derived artifact that lives *inside* an existing release rather than being
    a release of its own -- an Indexed Variant Subset under
    ``data.zarr/indexed_subsets/<name>`` (ADR 0061, #264).  It offers the same
    isolation and publication rules at the group level:

    * the body writes into a fresh, invocation-unique ``.{name}.tmp.*`` sibling
      created by `_new_staging_work_dir`, so two builds for one name can never
      touch each other's work and a killed build's directory is inert;
    * any ``BaseException`` discards exactly this invocation's work directory
      and re-raises, leaving an existing published group untouched;
    * publication runs under the parent-directory advisory lock, re-checks
      ``dest_path`` there, and swaps with the same two-rename sequence and
      rollback as a release commit -- so ``dest_path`` is never absent mid-swap
      and a failed replacement leaves the previous group exactly as it was.

    It yields the work directory's path; the caller has to create the contents
    (a Zarr group, for the derived indexes that use it).  ``dest_path``'s parent
    must already exist as the group the new name is published into.
    """
    with _staged_directory(
        Path(dest_path), overwrite=overwrite, retain_to=None, what="named group"
    ) as work:
        yield work


@dataclass(frozen=True)
class StagedRelease(ReleasePaths):
    """A release under construction in a ``.tmp`` staging directory.

    Offers the same path/array/table surface as an opened
    ``OpenGWASDBStore``, plus ``write_manifest`` -- staging directories have
    no manifest yet, so they are not themselves an ``OpenGWASDBStore`` until
    committed.
    """

    path: Path
    _paths: dict[str, Path] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_paths", release_paths(self.path))

    def arrays(self, mode: str = "w") -> zarr.Group:
        return open_group(self.data_path, mode)

    def index_connection(self) -> sqlite3.Connection:
        return connect_index(self.index_path)

    def write_manifest(self, manifest: StoreManifest) -> None:
        self.manifest_path.write_text(
            json.dumps(manifest.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )


def open_store(path: str | Path, *, refuse_declarations: bool = True) -> OpenGWASDBStore:
    """Open a local Store Release directory.

    The function intentionally opens exactly the path supplied by the
    caller. Release discovery and default selection belong to a higher-level
    catalogue. Raises ``UnsupportedFormatVersion`` if the release declares a
    format_version this build cannot interpret (ADR 0038 §2). The manifest is
    read, and the version checked, by the Store Reader's `open_release`.

    ``refuse_declarations=False`` is `open_release`'s: a 0.4.0 release whose manifest
    declarations are wrong is opened, for `validate`, which judges each by its own rule.
    """
    release = open_release(path, refuse_declarations=refuse_declarations)
    return OpenGWASDBStore(
        path=release.path, manifest=release.manifest, legacy=open_legacy_variant_table
    )


def open_store_for_validation(
    path: Path, *, judge_component_declaration: bool = False
) -> OpenGWASDBStore:
    """Open a release for validation, with a metadata path for component declaration rules."""
    try:
        store = open_store(path, refuse_declarations=False)
    except _RSID_ENVELOPE_REFUSALS:
        # The outer release can still diagnose its shared rsid files and open its
        # Dense Component separately. A component's own envelope has a separate check.
        store = OpenGWASDBStore(path, StoreManifest.load(path), legacy=open_legacy_variant_table)
        if not judge_component_declaration:
            _require_component_without_rsid(store)
    else:
        if _DBSNP_REFUSAL is None and not judge_component_declaration:
            _require_component_without_rsid(store)
    return store


def _require_component_without_rsid(store: OpenGWASDBStore) -> None:
    """Distinguish a forbidden component envelope from faults in the shared rsid files."""
    if not carries_cpra(store.manifest.format_version) or store.shared_root is None:
        return
    refusal = _DBSNP_REFUSAL or UnsupportedFormatVersion
    if "dbsnp" in store.manifest.provenance:
        raise refusal(
            f"{store.manifest_path} is a Hybrid's Dense Component; provenance.dbsnp "
            "belongs in the root manifest (spec §2)"
        )
    present = [
        name for name in (*RSID_INDEX_FILES, *RSID_ALIAS_FILES)
        if os.path.lexists(store.path / name)
    ]
    if present:
        raise refusal(
            f"{store.path} is a Hybrid's Dense Component, which shares the root's rsid index "
            f"files (spec §2, §16); found {', '.join(present)} in the component"
        )
