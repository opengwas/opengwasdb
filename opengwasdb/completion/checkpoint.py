"""Per-LD-block completion checkpoints -- the on-disk record one process-pool
worker writes for one block, read back by the parent in Phase 3. Shared by
dense and ragged completion so a worker crash or a resumed run behaves
identically in both: each block's result lives at its own path, written
atomically, independent of every other block's.
"""
from __future__ import annotations

import errno
import hashlib
import json
import os
import shutil
import uuid
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from opengwasdb.completion.genome import CompletionGenome
from opengwasdb.completion.ld_panel import (
    OpenedPanel,
    PanelIdentity,
    PanelSource,
    check_panel_has_chromosomes,
)
from opengwasdb.completion.options import CompletionOptions
from opengwasdb.model.analyses import read_analysis_records
from opengwasdb.model.digests import compute_file_sha256
from opengwasdb.model.files import write_atomically
from opengwasdb.model.ld_panel_files import (
    PanelInputChanged,
    PanelInputs,
    PanelInputUnavailable,
    changed_panel,
    panel_path_lost,
    scan_panel_inputs,
)
from opengwasdb.store.observed_maf_floor import FLOORS_KEY, ObservedMafFloors, floor_value
from opengwasdb.store_reader.manifest import StoreManifest

#: Most ALIDs are short (chr:pos:a1:a2), and a fixed-width byte string holds
#: millions of them compactly. An ALID of more bytes than this (a long indel,
#: ADR 0079) is never cut to fit: it is held whole beside them (`split_alids`),
#: because a width taken from the longest ALID would give every row of a
#: Store's axis that width (OGS-00013's longest is 761 bytes, its median 15).
#: The key of ``build_params.json`` that holds a CPRA-native panel's lineage, as the one gate
#: verified it when the checkpoint was started (ADR 0114 §5).
LINEAGE_KEY = "ld_panel_lineage"
ALID_WIDTH = 64
ALID_DTYPE = f"S{ALID_WIDTH}"


def is_long(encoded: bytes) -> bool:
    """Whether an encoded ALID is held in the wide array, not cut to `ALID_DTYPE`.
    The one place the rule is written: checkpoints and the union map both ask it."""
    return len(encoded) > ALID_WIDTH


#: The format a block checkpoint records (``format`` in its ``.npz``). A resume
#: refuses a directory holding a checkpoint without it, or under another number:
#: it may not reinterpret what its writer did not mean.
#:
#: **2** (ADR 0072): a block leaves the variant at its end that the next block
#: owns out of its fills and counts. A checkpoint written before (by a package
#: that wrote no format) fills and counts it, so resumed beside the next
#: block's it puts two fills on one cell and counts both. Nothing in it says
#: which rule wrote it, so it is refused, and the completion starts again.
#:
#: **3** (#361): a fill's ALID is held whole. Format 2 cut it to 64 bytes, so
#: a checkpoint of it that holds a longer ALID has already lost which variant
#: each such fill was for, and cannot be read right.
#:
#: **4** (#557): every fill carries its ``uint8`` r2_pred code (``f_r2``). A
#: format-3 checkpoint holds none, and nothing in it says what a fill's code
#: would have been, so it is refused rather than read with a made-up code.
#:
#: **5** (#599): a record names its block row (``{prefix}_local``, ``int32``), and the
#: block's ALIDs are held once (``b_alid``, `block_key_arrays`). Format 4 held a 64-byte
#: ALID per fill: 77 bytes a fill, ~605 GB of checkpoints for OGS-00011, and a binary
#: search of the axis's ALIDs per fill to merge them. A format-4 checkpoint is refused.
CHECKPOINT_FORMAT = 5

#: Format 5 stores the prepared CPRA keys separately from other block metadata.
#: Format 4 could settle indels through a stale cached table and subtract rounded
#: frequencies. A panel digest alone cannot verify those earlier results.
#: Format 6 (#557, ADR 0116): every fill carries its ``uint8`` r2_pred code
#: (``f_r2``), which a 0.4.0 Reference-Completed Store stores in place of the
#: ``imputed`` mask. A format-5 checkpoint's fills have none, so it is refused.
#: Format 7 (#579): each fill's r2_pred is scored on the components its block's fit kept.
#: A format-6 checkpoint's fills were scored on the block's 95%-variance basis, which
#: overstates a capped fit's accuracy; mixed with format-7 fills, one release would hold
#: two scores, so it is refused.
#: Format 8 (#587): a `variant_level` Analysis of a Dense release or Hybrid Dense Component
#: is fitted and scored at each tag's per-variant N, and each quality row records the tags
#: its fit was given (`q_nobs`) and how its fills were scored (`q_scoring`). A format-7
#: checkpoint's fills were fitted at the reference N throughout and its rows count neither,
#: so it is refused.
#: Format 9 (#587, owner ruling of 14 December 2026): an Analysis that keeps per-variant N is
#: fitted, scored and scaled at the largest N it stores, not at its `sample_size`. A format-8
#: checkpoint's fills of such an Analysis are at its `sample_size`, which its table still
#: records, so nothing in the checkpoint tells them apart: it is refused.
#: Format 10 (#599): records are keyed by block row and the block's keys are held once, as
#: format 5 of a 0.3 checkpoint (`CHECKPOINT_FORMAT`); a format-9 checkpoint keys each fill
#: by a 64-byte ALID, which this version no longer reads, so it is refused.
CPRA_CHECKPOINT_FORMAT = 10

#: Why a resume refuses each earlier CPRA checkpoint format, by the format found.
_OLDER_CPRA_FORMATS = {
    4: "it could settle indels through a stale cached table",
    5: "its fills carry no r2_pred code",
    6: "its fills' r2_pred was scored on the 95% basis, not on the components the fit kept",
    7: "its fills were fitted without each tag's per-variant N, and its rows record no "
    "n_observed or scoring method",
    8: "its fills of an Analysis that keeps per-variant N were fitted at its sample_size",
    9: "it keys each fill by a 64-byte ALID, not by its block row",
}
PREPARED_PANEL_DIR = "cpra-panel"


#: The `build_params.json` key binding a CPRA checkpoint to its Analyses' reference N.
SAMPLE_SIZES_KEY = "analysis_sample_sizes"


def cpra_checkpoint_inputs(
    source_path: Path, manifest: StoreManifest, genome: CompletionGenome | None,
    analyses_path: Path, floors: ObservedMafFloors | None,
    largest: Mapping[int, float] | None = None,
) -> dict[str, object]:
    """Identity of the immutable source release, the verified genome, what the fit reads
    of the source's Analysis table (`analysis_sample_sizes`), and each Analysis's observed
    MAF floor (``floors``, `FLOORS_KEY`, #565); nothing for a 0.3 completion (no
    ``genome``), which has no floor.

    The source and genome paths are recorded separately for reopening. The
    manifest hash also distinguishes replacements declaring the same IDs.
    """
    if genome is None:
        return {}
    if floors is None:
        raise AssertionError("a 0.4.0 completion floors its targets, so it binds its floors")
    return {
        "checkpoint_format": CPRA_CHECKPOINT_FORMAT,
        "byte_genome": str(genome.path),
        "byte_genome_digest": genome.digest,
        SOURCE_IDENTITY_KEY: source_identity(source_path, manifest),
        SAMPLE_SIZES_KEY: analysis_sample_sizes(analyses_path),
        FLOORS_KEY: analysis_record(floors.texts()),
        **({} if largest is None else {LARGEST_N_KEY: analysis_record(
            (name, _size_text(largest.get(i))) for i, name in enumerate(floors.ids)
        )}),
    }


#: The `build_params.json` key binding a Dense pass's checkpoint to each Analysis's largest
#: stored N (#587), its reference N where it keeps per-variant N: derived once, in the pass
#: that derives the floors (`observed_maf_floor.grid_observations`), and read back by a
#: resume, which derives neither again (#599).
LARGEST_N_KEY = "analysis_largest_sample_sizes"


def _size_text(n: float | None) -> str:
    """A largest N as a checkpoint binds it: the shortest text that reads back as the same
    float64, blank where the Analysis stores none."""
    return "" if n is None else repr(float(n))


def checkpointed_observations(
    params: Mapping[str, Any], ids: list[str]
) -> tuple[ObservedMafFloors, dict[int, float]]:
    """The observed MAF floors and largest N a 0.4.0 Dense pass's checkpoint binds
    (`FLOORS_KEY`, `LARGEST_N_KEY`), read back exactly, for a resume, which derives neither
    again (#599): refused, by name, where the checkpoint binds either not at all or for
    other Analyses than ``ids``, the source's, in ``analysis_index`` order. The source is the
    one the checkpoint was started on (`SOURCE_IDENTITY_KEY`, held by its manifest's digest),
    so what was derived from it then is what it holds now."""
    floors = _bound_values(params, FLOORS_KEY, ids, "its fills were not floored by the "
                           "observed MAF floor of each Analysis, so they cannot be resumed "
                           "beside fills that are")
    sizes = _bound_values(params, LARGEST_N_KEY, ids, "the largest N each Analysis stores, "
                          "its reference N, was not recorded where it was read")
    found: dict[int, float] = {}
    without: dict[int, str] = {}
    for index, (name, text) in enumerate(floors):
        floor = floor_value(text)
        if floor is None:
            raise ValueError(f"This checkpoint records {FLOORS_KEY} {text!r} for {name}, "
                             "which is no minor allele frequency; restart with --overwrite")
        if np.isnan(floor):
            without[index] = name
        else:
            found[index] = floor
    largest = {index: float(text) for index, (_, text) in enumerate(sizes) if text}
    return ObservedMafFloors(found, without, tuple(ids)), largest


def _bound_values(
    params: Mapping[str, Any], key: str, ids: list[str], why: str
) -> list[list[str]]:
    """The ``[id, value]`` pairs a checkpoint binds under ``key``, checked against its own
    digest and against ``ids``; refused by name where missing, altered or of other Analyses."""
    record = params.get(key)
    if not isinstance(record, dict) or "analyses" not in record:
        raise ValueError(
            f"This checkpoint records no {key}: {why}. Restart the completion with --overwrite"
        )
    pairs = [[str(a), str(v)] for a, v in record["analyses"]]
    if analysis_record((a, v) for a, v in pairs) != record:
        raise ValueError(f"This checkpoint's {key} does not match its own digest: it was "
                         "edited. Restart the completion with --overwrite")
    _require_same_analyses(key, [a for a, _ in pairs], ids)
    return pairs


def _require_same_analyses(key: str, named: list[str], ids: list[str]) -> None:
    """Refuse, by the first ``analysis_index`` they differ at, a checkpoint binding ``key``
    for other Analyses than the source's ``ids``."""
    if named == list(ids):
        return
    first = next((k for k, (a, b) in enumerate(zip(named, ids, strict=False)) if a != b),
                 min(len(named), len(ids)))
    raise ValueError(
        f"This checkpoint's {key} names {len(named):,} Analyses, the source's "
        f"analyses.tsv {len(ids):,}, first differing at analysis_index {first}. "
        "Restore the source, or restart with --overwrite"
    )


#: The `build_params.json` key under which a Hybrid completion records itself in its Dense
#: pass's checkpoint (#569): what `complete-hybrid-resume` reopens, and what
#: `complete-dense-resume` refuses by.
HYBRID_COMPLETION_KEY = "hybrid_completion"

#: The `build_params.json` key binding a checkpoint to the release it completes.
SOURCE_IDENTITY_KEY = "source_identity"


def source_identity(source_path: Path, manifest: StoreManifest) -> dict[str, str]:
    """The identity a checkpoint records of the release at ``source_path``: its ids and its
    manifest's SHA-256, which also distinguishes replacements declaring the same ids."""
    return {
        "store_id": manifest.store_id,
        "release_id": manifest.release_id,
        "manifest_sha256": compute_file_sha256(source_path / "manifest.json"),
    }


def analysis_sample_sizes(analyses_path: Path) -> dict[str, Any]:
    """What a 0.4.0 fit reads of the Analysis table at ``analyses_path``: each Analysis's id
    and recorded ``sample_size``, as written, in ``analysis_index`` order (its reference N,
    §12.2), and their SHA-256. A block checkpoint's fills were fitted, scored and scaled at
    those N, so a resume is held to them (`require_same_cpra_inputs`)."""
    records = sorted(read_analysis_records(analyses_path), key=lambda a: int(a.analysis_index))
    return analysis_record((a.analysis_id, str(a.sample_size)) for a in records)


def analysis_record(values: Iterable[tuple[str, str]]) -> dict[str, Any]:
    """Each Analysis's id and one value of it as text, in ``analysis_index`` order, and their
    SHA-256: how a 0.4.0 checkpoint binds what its fills depend on of each Analysis, its
    reference N (`SAMPLE_SIZES_KEY`) and its observed MAF floor (`FLOORS_KEY`)."""
    pairs = [[name, value] for name, value in values]
    text = json.dumps(pairs, separators=(",", ":"))
    return {"sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(), "analyses": pairs}


def require_same_cpra_inputs(
    params: dict[str, Any], source_path: Path, manifest: StoreManifest,
    genome: CompletionGenome | None, analyses_path: Path,
    floors: ObservedMafFloors | None = None,
) -> None:
    """Refuse old CPRA checkpoints and mismatched sources before resuming any writes:
    ``floors`` are the observed MAF floors the source gives now, which must be those the
    checkpoint's fills were floored by."""
    if genome is None and "checkpoint_format" not in params:
        return
    if genome is None:
        raise ValueError(
            "This checkpoint lacks a matching 0.4.0 source. "
            "Restore the source, or restart the completion with --overwrite"
        )
    _require_current_cpra_format(params.get("checkpoint_format"))
    expected = cpra_checkpoint_inputs(source_path, manifest, genome, analyses_path, floors)
    for key in ("byte_genome_digest", SOURCE_IDENTITY_KEY):
        require_recorded(params, key, expected[key])
    _require_same_sample_sizes(params.get(SAMPLE_SIZES_KEY), expected[SAMPLE_SIZES_KEY])
    _require_same_floors(params.get(FLOORS_KEY), expected[FLOORS_KEY])


def require_recorded(params: Mapping[str, Any], key: str, expected: object) -> None:
    """Refuse a checkpoint whose ``params`` record another ``key`` than the verified input
    has, naming both: a resume would mix work done on two inputs."""
    if params.get(key) != expected:
        raise ValueError(
            f"This checkpoint records {key}={params.get(key)!r}, but the verified input "
            f"has {expected!r}. Restore the input, or restart with --overwrite"
        )


def _require_same_floors(recorded: object, current: Any) -> None:
    """Refuse a resume whose source gives other observed MAF floors than the checkpoint's
    fills were floored by, naming each Analysis whose floor changed; or whose checkpoint
    records none, as one written before completion floored its targets did (#565)."""
    if recorded == current:
        return
    if not isinstance(recorded, dict) or "analyses" not in recorded:
        raise ValueError(
            f"This checkpoint records no {FLOORS_KEY}: its fills were not floored by the "
            "observed MAF floor of each Analysis, so they cannot be resumed beside fills that "
            "are. Restart the completion with --overwrite"
        )
    changed = _changed_values(recorded["analyses"], current["analyses"])
    raise ValueError(
        f"The observed MAF floor of Analysis {', '.join(changed)} changed since this "
        "checkpoint was written: its fills were floored by the floor it recorded. "
        "Restore the source, or restart the completion with --overwrite"
    )


def _require_same_sample_sizes(recorded: object, current: Any) -> None:
    """Refuse a resume whose Analysis table records other reference N than the checkpoint's
    fills were fitted at, naming each Analysis whose ``sample_size`` changed."""
    if recorded == current:
        return
    if not isinstance(recorded, dict) or "analyses" not in recorded:
        raise ValueError(
            "This checkpoint records no Analysis sample sizes, so the reference N its fills "
            "were fitted at is unknown; restart the completion with --overwrite"
        )
    changed = _changed_values(recorded["analyses"], current["analyses"])
    raise ValueError(
        f"The sample_size of Analysis {', '.join(changed)} changed since this checkpoint was "
        "written: its fills were fitted, scored and scaled at the reference N it recorded. "
        "Restore analyses.tsv, or restart the completion with --overwrite"
    )


def _changed_values(recorded: list[list[str]], current: list[list[str]]) -> list[str]:
    """Each Analysis whose recorded value (its ``sample_size``, or its floor) differs, as
    ``id ('old' -> 'new')``, ``absent`` where one side has no such Analysis; ``their
    order`` where only the order differs."""
    was: dict[str, str] = {analysis: size for analysis, size in recorded}
    now: dict[str, str] = {analysis: size for analysis, size in current}
    names = [*was, *(a for a in now if a not in was)]
    return [
        f"{a} ({was.get(a, 'absent')!r} -> {now.get(a, 'absent')!r})"
        for a in names if was.get(a) != now.get(a)
    ] or ["their order"]


def _require_current_cpra_format(found: object) -> None:
    """Refuse a CPRA checkpoint of another format, naming the one found and the one needed."""
    if found == CPRA_CHECKPOINT_FORMAT:
        return
    why = _OLDER_CPRA_FORMATS.get(found) if isinstance(found, int) else None
    raise ValueError(
        f"This checkpoint is CPRA checkpoint format {found}; this version needs "
        f"{CPRA_CHECKPOINT_FORMAT}{f' ({why})' if why else ''}, so it cannot be resumed. "
        "Restart the completion with --overwrite"
    )


def checkpoint_dir_for(dest_path: Path) -> Path:
    dest_path = Path(dest_path)
    return dest_path.parent / f".{dest_path.name}.checkpoint"


def destination_of(checkpoint_dir: str | Path) -> Path:
    """The destination the checkpoint at ``checkpoint_dir`` is for, by its name alone, as
    `checkpoint_dir_for` gives it (symlinks resolved): what a resume locks before it reads
    the checkpoint. Raises ``ValueError`` for a directory not so named."""
    path = Path(checkpoint_dir).resolve()
    prefix, suffix = ".", ".checkpoint"
    name = path.name
    if not (name.startswith(prefix) and name.endswith(suffix)
            and len(name) > len(prefix) + len(suffix)):
        raise ValueError(
            f"{checkpoint_dir} is not named for a destination: a completion's checkpoint is "
            "the .<destination>.checkpoint beside its destination, where it was made"
        )
    return path.parent / name[len(prefix):-len(suffix)]


def require_fresh_destination(
    dst: Path, checkpoint_dir: Path, overwrite: bool, resume: str
) -> None:
    """Raise unless *dst* and *checkpoint_dir* are clear to write into.

    Shared by `complete_dense_store` and `complete_ragged_store`, which faced
    off identically here before this was extracted: only the resume function
    named in the checkpoint's error message differed between them; the Hybrid
    build passes `resume_hybrid_build()` (issue #227), and a Hybrid completion the command
    that resumes it, `complete-hybrid-resume <checkpoint>` (#569). ``resume`` is said as
    given.

    A checkpoint directory is never overwritten in silence, whichever build
    finds it, so the refusal names both ways out: the resume function, and the
    flag that discards it. `overwrite=True` is what that flag sets, so both
    spellings are given -- a checkpoint holds the only copy of a release a
    build had already written, which is not something to lose by guessing.
    """
    if dst.exists() and not overwrite:
        raise FileExistsError(f"Destination already exists: {dst}. Use overwrite=True.")
    if checkpoint_dir.exists():
        if not overwrite:
            raise FileExistsError(
                f"A checkpoint directory already exists at {checkpoint_dir}. Use "
                f"{resume} to continue it, or --overwrite (overwrite=True) to "
                f"discard it."
            )
        shutil.rmtree(checkpoint_dir)


def _json_text(params: dict[str, Any]) -> str:
    return json.dumps(params, indent=2, sort_keys=True) + "\n"


def start_checkpoint(
    checkpoint_dir: Path, params: dict[str, Any], panel: PanelSource,
    *, genome: CompletionGenome | None, read_from: str | Path | None = None,
    gated: OpenedPanel | None = None, claim: bool = True,
) -> PanelIdentity:
    """Write a completion's ``build_params.json`` and the identity of its panel, and return
    that identity, whose inventory (`PanelIdentity.opened`) the completion loads blocks with.

    The parameters go down first, whole, so a run interrupted while it reads the
    panel is already a checkpoint. The panel's digest is added atomically once it
    has been read, through the one gate (`PanelIdentity.read`), with a CPRA-native panel's
    lineage as the gate verified it; ``ld_panel_path`` is the path as the caller gave it,
    ``ld_dir`` in ``params`` the one resolved to read it from, and ``ancestry`` is the panel's.
    ``gated`` is the inventory a caller's own gate verified (`PanelIdentity.read`).
    A new checkpoint is claimed with its parameters in it (`_claim_checkpoint`); ``claim``
    False records them in one that exists, a resume's whose panel was not yet hashed.
    """
    path = Path(checkpoint_dir) / "build_params.json"
    params = {
        **params, "ancestry": panel.ancestry, "ld_panel_path": str(panel.path),
        "ld_panel_id": panel.name,
    }
    if claim:
        _claim_checkpoint(Path(checkpoint_dir), _json_text(params))
    else:
        write_atomically(path, _json_text(params))
    identity = PanelIdentity.read(
        panel, genome=None if genome is None else genome.handle, read_from=read_from, gated=gated,
    )
    write_atomically(path, _json_text({
        **params, "ld_panel_digest": identity.digest, LINEAGE_KEY: dict(identity.lineage),
    }))
    return identity


#: What a rename onto a directory that holds anything raises: another claim's checkpoint.
_CLAIMED = frozenset({errno.ENOTEMPTY, errno.EEXIST})


def _claim_checkpoint(checkpoint_dir: Path, text: str) -> None:
    """Create the checkpoint with its `build_params.json` in it, or not at all (#569 fix
    round 1): the parameters are written in a sibling of its own and renamed into place, so
    an interrupted start leaves no checkpoint that refuses a fresh start and no resume can
    read. The rename fails with `_CLAIMED` where another invocation claimed the checkpoint
    meanwhile, and that checkpoint is kept: only ``--overwrite``, before a start, discards
    one. Any other failure (a permission, a full disk) raises as itself. Either way the
    staging directory is removed."""
    staging = checkpoint_dir.with_name(
        f"{checkpoint_dir.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:12]}"
    )
    staging.mkdir(parents=True)
    try:
        write_atomically(staging / "build_params.json", text)
        try:
            staging.rename(checkpoint_dir)
        except OSError as exc:
            if exc.errno not in _CLAIMED:
                raise
            raise FileExistsError(
                f"A checkpoint directory already exists at {checkpoint_dir}: another "
                "completion claimed it after this one started, and it is kept"
            ) from exc
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def read_checkpoint_params(checkpoint_dir: Path) -> dict[str, Any]:
    """The checkpoint's `build_params.json`, as `start_checkpoint` wrote it."""
    return dict(
        json.loads((Path(checkpoint_dir) / "build_params.json").read_text(encoding="utf-8"))
    )


def checkpoint_options(params: Mapping[str, Any], n_workers: int) -> CompletionOptions:
    """The options a checkpoint's ``params`` record of the run that wrote it, but for
    ``n_workers``, which a resume may change: the fills do not depend on it."""
    return CompletionOptions(
        min_cor=params["min_cor"], thresh=params["thresh"],
        max_components=params.get("max_components"),
        release_id=params["release_id"], n_workers=n_workers,
    )


def checkpointed_panel(checkpoint_dir: Path) -> PanelIdentity:
    """The panel a checkpoint recorded, as `start_checkpoint` wrote it and `require_same_panel`
    held it to the panel the gate verified: its lineage is that panel's, never defaulted."""
    params = read_checkpoint_params(checkpoint_dir)
    if LINEAGE_KEY not in params:
        raise ValueError(
            f"{checkpoint_dir}: this checkpoint records no {LINEAGE_KEY}, so the panel's "
            "lineage it would publish is unknown. Restart the completion with --overwrite"
        )
    path = params["ld_panel_path"]
    return PanelIdentity(
        path, params["ld_panel_digest"], str(Path(path) / params["ancestry"]),
        params["ld_panel_id"], params[LINEAGE_KEY],
    )


def require_same_panel(
    checkpoint_dir: Path, params: dict[str, Any], *, genome: CompletionGenome | None,
    gated: OpenedPanel | None = None,
) -> PanelIdentity:
    """Verify the recorded panel or repair its digest if preparation has yet to start, and
    return the identity the gate verified, whose inventory the resumed run loads blocks with.
    ``gated`` is the panel a caller's preflight has gated already (a resumed Hybrid
    Increment's): the checkpoint is held to it, and the panel is not hashed again (#599)."""
    expected = params.get("ld_panel_digest")
    recorded = "ld_panel_path" in params  # a checkpoint before #327 names no panel but ld_dir
    source = PanelSource(
        params.get("ld_panel_path", params["ld_dir"]), params["ancestry"],
        params["ld_panel_id"] if recorded else None,
    )
    check_panel_has_chromosomes(params["ld_dir"], source.ancestry)
    if not expected:
        if _has_panel_artifacts(checkpoint_dir):
            raise ValueError(
                "this checkpoint records no digest of its LD panel and holds prepared "
                "snapshots or completed blocks, so it cannot be shown to "
                "resume against the same panel. Restart the completion with --overwrite"
            )
        return start_checkpoint(
            checkpoint_dir, params, source, genome=genome, read_from=params["ld_dir"],
            gated=gated, claim=False,
        )
    panel = PanelIdentity.read(
        source, genome=None if genome is None else genome.handle, read_from=params["ld_dir"],
        gated=gated,
    )
    if panel.digest != expected:
        raise ValueError(
            f"the LD panel at {params['ld_dir']} has digest {panel.digest}, where this "
            f"checkpoint was started against {expected}: resuming would mix blocks completed "
            "under two panels. Restore the panel, or restart the completion with --overwrite"
        )
    _require_same_lineage(checkpoint_dir, params, panel)
    return panel


def _require_same_lineage(
    checkpoint_dir: Path, params: dict[str, Any], panel: PanelIdentity
) -> None:
    """Hold the checkpoint's lineage to the one the gate verified (ADR 0114 §5). A checkpoint
    of a CPRA-native panel that records none, or another, is refused: it would publish a record
    without the panel's lineage. One of a panel keyed on read, which has none, written before
    the key was, records it now."""
    if LINEAGE_KEY in params:
        if params[LINEAGE_KEY] != dict(panel.lineage):
            raise ValueError(
                f"this checkpoint records {LINEAGE_KEY} {params[LINEAGE_KEY]!r}, where the panel "
                f"the gate verified has {dict(panel.lineage)!r}. Restart the completion with "
                "--overwrite"
            )
        return
    if panel.lineage:
        raise ValueError(
            f"this checkpoint records no {LINEAGE_KEY} of its CPRA-native panel, so the "
            "completion it would publish could not name the panel's genome and sources. "
            "Restart the completion with --overwrite"
        )
    path = Path(checkpoint_dir) / "build_params.json"
    write_atomically(path, _json_text({**params, LINEAGE_KEY: {}}))


def _has_panel_artifacts(checkpoint_dir: Path) -> bool:
    return any((checkpoint_dir / "blocks").glob("*.npz")) or any(
        (checkpoint_dir / PREPARED_PANEL_DIR).glob("*/*.npz")
    )


_PANEL_READ_VERSION = "panel-read-version"
# Pre-attestation checkpoints can have the same block format and digest. Only this
# protocol records that inventory binding was active before any artifacts were made.
_READING = "bound-inputs-v1:"
_VERIFIED = "bound-inputs-v1:verified"
_UNVERIFIED = "unverified"


class PanelWorkerOutcomesUnknown(ValueError):
    """A guarded pool shut down before the parent received every worker's result."""

    def __init__(self) -> None:
        super().__init__(
            "Dense completion could not establish every LD block worker's outcome. "
            "Restart the completion with --overwrite"
        )


def checked_panel_version(
    checkpoint_dir: Path, ld_dir: Path, ancestry: str, *, cpra: bool,
    require_attestation: bool = False, bound: PanelInputs | None = None,
) -> PanelInputs:
    """Capture the input version before hashing and check any interrupted read: of the inputs a
    completion of the format ``cpra`` says reads (`scan_panel_inputs`), 0.4.0's or 0.3's. With
    ``bound``, the inputs a caller's preflight gated the panel under, those are checked rather
    than captured again (#599); a read recorded under the legacy version captures its own."""
    state = _eligible_panel_read_state(checkpoint_dir, ld_dir / ancestry, require_attestation)
    legacy = bool(state) and not state.startswith(_READING)
    inputs = (bound if bound is not None and not legacy
              else _captured_panel_inputs(ld_dir, ancestry, state, legacy=legacy, cpra=cpra))
    if state and state not in (_VERIFIED, _READING + inputs.version, inputs.legacy_version):
        raise changed_panel(ld_dir / ancestry)
    return inputs


def _captured_panel_inputs(
    ld_dir: Path, ancestry: str, state: str, *, legacy: bool, cpra: bool
) -> PanelInputs:
    """The panel's inputs, captured now (`scan_panel_inputs`): a path lost since a read the
    checkpoint records (``state``) is a changed panel; one lost before any is the missing
    panel `check_panel_has_chromosomes` names."""
    try:
        return scan_panel_inputs(ld_dir, ancestry, legacy=legacy, cpra=cpra)
    except OSError as exc:
        if not panel_path_lost(exc):
            raise
        if not state:
            check_panel_has_chromosomes(ld_dir, ancestry)
            raise
        raise changed_panel(ld_dir / ancestry) from exc


def _panel_read_state(checkpoint_dir: Path) -> str:
    marker = checkpoint_dir / _PANEL_READ_VERSION
    return marker.read_text(encoding="utf-8").strip() if marker.exists() else ""


def _eligible_panel_read_state(
    checkpoint_dir: Path, ancestry_dir: Path, require_attestation: bool,
) -> str:
    state = _panel_read_state(checkpoint_dir)
    if state == "changed":
        raise changed_panel(ancestry_dir)
    if state == _UNVERIFIED:
        raise PanelWorkerOutcomesUnknown
    if state.startswith(_READING):
        return state
    if not _has_panel_artifacts(checkpoint_dir):
        return ""
    if require_attestation:
        raise ValueError(
            "This checkpoint holds prepared snapshots or completed blocks without Dense "
            "panel guard attestation. Restart the completion with --overwrite"
        )
    return state


@contextmanager
def record_panel_changes(checkpoint_dir: Path) -> Iterator[None]:
    """Remember positive replacement evidence across retries, even after restoration."""
    try:
        yield
    except PanelInputChanged:
        if _panel_read_state(checkpoint_dir) != "changed":
            write_atomically(checkpoint_dir / _PANEL_READ_VERSION, "changed\n")
        raise


@contextmanager
def protect_panel_reads(
    checkpoint_dir: Path, ld_dir: Path, ancestry: str, hashed_version: PanelInputs,
) -> Iterator[None]:
    """Allow Dense to retain its artifacts only while its hashed inputs are current.

    A normal exit or a handled interruption can attest that the read was checked.
    A hard interruption leaves the bound version for resume to verify.
    A detected change or an unresolved worker outcome rules out reuse even
    after the original panel returns.
    """
    with record_panel_changes(checkpoint_dir):
        current = checked_panel_version(
            checkpoint_dir, ld_dir, ancestry, cpra=hashed_version.cpra
        )
        if current.version != hashed_version.version:
            raise changed_panel(ld_dir / ancestry)
        marker = checkpoint_dir / _PANEL_READ_VERSION
        write_atomically(marker, _READING + hashed_version.version + "\n")
        try:
            yield
        except PanelWorkerOutcomesUnknown:
            write_atomically(marker, _UNVERIFIED + "\n")
            raise
        except (PanelInputChanged, PanelInputUnavailable):
            # Unavailability keeps the active version for a retry to verify.
            raise
        except BaseException:
            _attest_panel_reads(checkpoint_dir, ld_dir, ancestry, hashed_version)
            raise
        else:
            _attest_panel_reads(checkpoint_dir, ld_dir, ancestry, hashed_version)


def _attest_panel_reads(
    checkpoint_dir: Path, ld_dir: Path, ancestry: str, hashed: PanelInputs
) -> None:
    current = checked_panel_version(checkpoint_dir, ld_dir, ancestry, cpra=hashed.cpra)
    if current.version != hashed.version:
        raise changed_panel(ld_dir / ancestry)
    write_atomically(checkpoint_dir / _PANEL_READ_VERSION, _VERIFIED + "\n")


def checkpoint_blocks_dir(
    checkpoint_dir: Path, *, format_version: int = CHECKPOINT_FORMAT
) -> Path:
    """The directory a completion's block checkpoints live in, created, and
    the checkpoints a resumed run would keep checked (`require_current_checkpoints`)."""
    blocks_dir = Path(checkpoint_dir) / "blocks"
    blocks_dir.mkdir(parents=True, exist_ok=True)
    require_current_checkpoints(checkpoint_dir, format_version=format_version)
    return blocks_dir


def require_current_checkpoints(
    checkpoint_dir: Path, *, format_version: int = CHECKPOINT_FORMAT
) -> None:
    """Refuse to resume from block checkpoints another format wrote.

    Called before a resumed completion schedules its blocks, so neither the
    checkpoints nor the blocks still to run are touched. The refusal names the
    directory and both ways out, as `require_fresh_destination` does.
    """
    written = sorted((Path(checkpoint_dir) / "blocks").glob("*.npz"))
    formats = {path: _format_of(path) for path in written}
    stale = [path for path in written if formats[path] != format_version]
    if stale:
        reason = (
            "an older package wrote them, before a variant two LD blocks share had one owner "
            "(ADR 0072), before an ALID over 64 bytes was kept whole (#361) or before every "
            "fill carried its r2_pred code (#557), or before a fill was keyed by its block "
            "row (#599)"
            if format_version == CHECKPOINT_FORMAT
            else "they lack the current CPRA checkpoint format"
        )
        raise ValueError(
            f"The checkpoint directory {checkpoint_dir} holds {len(stale):,} of "
            f"{len(written):,} block checkpoint(s) not written in format "
            f"{format_version} (first {stale[0].name}, format {formats[stale[0]]}): {reason}, "
            "and they cannot be resumed. "
            "Restart the completion: delete it, or rerun the completion with "
            "--overwrite (overwrite=True) to discard it."
        )


def _format_of(path: Path) -> int | None:
    with np.load(path, allow_pickle=False) as checkpoint:
        if "format" not in checkpoint.files:
            return None
        return int(checkpoint["format"][0])


def sanitize_block_id(block_id: str) -> str:
    return block_id.replace("/", "__")


class QualityRow(NamedTuple):
    """One ``completion_quality`` row: one (LD block, Analysis) pair's
    imputation outcome. ``pearson_r`` is ``None`` when imputation was never
    attempted (see ``BlockAnalysisResult``); ``n_missing`` is however many of
    the block's positions are still unfilled for this Analysis; ``n_below_floor``
    how many it skipped as rarer in the panel than its observed MAF floor, which
    only a 0.4.0 completion has (#565)."""

    analysis_index: int
    pearson_r: float | None
    n_imputed: int
    n_missing: int
    n_below_floor: int = 0
    #: The Analysis's observed tags in the block, every one of which its fit is given (#587).
    n_observed: int = 0
    #: How its fills were scored (`SCORING_METHODS`), None where none was (#587).
    r2_pred_scoring: str | None = None


# One-dimensional owned fills, in Analysis order then ascending local index.
# ALIDs live once on BlockCompletionResult, not once per imputed cell (#422).
# ``r2_code`` is the fill's r2_pred code (`opengwasdb.encoding.r2_pred`).
BLOCK_FILL_DTYPE = np.dtype([
    ("local_index", np.int64), ("analysis_index", np.int32),
    ("z", np.float64), ("se", np.float64), ("r2_code", np.uint8),
])


#: One target a 0.4.0 block skipped below its Analysis's observed MAF floor, owned by the
#: block for that Analysis (`completion.block.run_block`'s ``"cells"``).
BLOCK_SKIP_DTYPE = np.dtype([("local_index", np.int64), ("analysis_index", np.int32)])


class OwnedFrequencies(NamedTuple):
    """The block positions every Analysis owns (``local_index``), each with the panel MAF
    the observed MAF floor's gate judged it by (``maf``, `float32`): a Dense block's record
    of its skips, which the merge judges each cell by again (`run_block`'s ``"positions"``)."""

    local_index: np.ndarray
    maf: np.ndarray

    @classmethod
    def none(cls) -> OwnedFrequencies:
        return cls(np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32))


@dataclass(frozen=True)
class BlockCompletionResult:
    """One block's fills indexed into its ALIDs; no fill may name a None ALID.

    ``fills`` is a 1-D BLOCK_FILL_DTYPE array. The float64 kernel values narrow
    only when written to the unchanged float32 checkpoint fields. Empty results
    need no ALIDs, including the worker's acknowledgement after checkpointing.

    ``floored`` marks a 0.4.0 result, whose rows count the targets below each Analysis's
    observed MAF floor (#565), and which records them by ``skips`` (BLOCK_SKIP_DTYPE,
    Ragged) or ``owned`` (Dense); a 0.3 result has neither and writes neither.
    """

    block_id: str
    quality_rows: list[QualityRow]
    fills: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=BLOCK_FILL_DTYPE))
    alids: list[str | None] = field(default_factory=list)
    floored: bool = False
    skips: np.ndarray | None = None
    owned: OwnedFrequencies | None = None


def write_block_checkpoint(
    path: Path, result: BlockCompletionResult, *, format_version: int = CHECKPOINT_FORMAT
) -> None:
    """Write one block's result to ``path`` atomically, in the run's checkpoint format."""
    # Typed `Any` because `savez` takes `allow_pickle` beside the named arrays.
    arrays: dict[str, Any] = {
        "format": np.array([format_version], dtype=np.int32),
        "block_id": np.array([result.block_id]),
        **_quality_arrays(result.quality_rows, floored=result.floored),
        **block_key_arrays(result.alids),
        **_fill_arrays(result),
        **_skip_arrays(result),
    }
    tmp_path = path.with_name(path.name + ".tmp")
    with open(tmp_path, "wb") as fh:
        np.savez(fh, **arrays)
    os.replace(tmp_path, path)


def _quality_arrays(rows: list[QualityRow], *, floored: bool) -> dict[str, np.ndarray]:
    """The rows' arrays; ``q_nfloor`` only for a 0.4.0 result, so a 0.3 checkpoint is
    written as it always was (#565)."""
    below = _row_column(rows, "n_below_floor", np.int32)
    if not floored and below.any():
        raise AssertionError("a 0.3 completion floors no target")
    pearson = [np.nan if r.pearson_r is None else r.pearson_r for r in rows]
    arrays: dict[str, np.ndarray] = {
        "q_ai": _row_column(rows, "analysis_index", np.int32),
        "q_pearson": np.array(pearson, dtype=np.float64),
        "q_nimp": _row_column(rows, "n_imputed", np.int32),
        "q_nmiss": _row_column(rows, "n_missing", np.int32),
    }
    if not floored:
        return arrays
    return arrays | {
        QUALITY_BELOW_FLOOR: below,
        QUALITY_N_OBSERVED: _row_column(rows, "n_observed", np.int32),
        QUALITY_SCORING: np.array(
            [scoring_code(r.r2_pred_scoring) for r in rows], dtype=np.uint8
        ),
    }


def _row_column(rows: list[QualityRow], name: str, dtype: type) -> np.ndarray:
    """One integer field of every row, as an array of ``dtype``."""
    return np.array([getattr(r, name) for r in rows], dtype=dtype)


#: A 0.4.0 checkpoint's count of each row's targets below the floor (#565).
QUALITY_BELOW_FLOOR = "q_nfloor"
#: A 0.4.0 checkpoint's count of each row's observed tags, and its scoring method's code
#: (#587, `SCORING_METHODS`).
QUALITY_N_OBSERVED = "q_nobs"
QUALITY_SCORING = "q_scoring"

#: Each r2_pred scoring method a quality row may record, by its checkpoint code; code 0 is
#: none (no fill was scored). Every 0.4.0 completion scores exactly, on the fit's own
#: components (`r2_score.predicted_r2`, ADR 0116); an approximate score would record its
#: own name, so every block it scored can be audited (epic #579).
SCORING_METHODS = {1: "exact"}


def scoring_code(method: str | None) -> int:
    """``method``'s checkpoint code; 0 for none. One not in `SCORING_METHODS` is refused."""
    if method is None:
        return 0
    codes = {name: code for code, name in SCORING_METHODS.items()}
    if method not in codes:
        raise ValueError(f"r2_pred scoring method {method!r} is none of {sorted(codes)}")
    return codes[method]


def scoring_method(code: int) -> str | None:
    """The method a checkpoint ``code`` names; None for 0, refused for an unknown code."""
    if code == 0:
        return None
    if code not in SCORING_METHODS:
        raise ValueError(f"r2_pred scoring code {code} names no method")
    return SCORING_METHODS[code]


def split_alids(alids: Iterable[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``alids`` as ``(short, long_at, long)``, none of them cut.

    ``short`` holds each ALID of `ALID_WIDTH` bytes or fewer, and is empty at
    the position of a longer one; ``long_at`` is the positions of those, and
    ``long`` their ALIDs, as wide as the longest. ALIDs are UTF-8, as the
    Store's variant table writes them.
    """
    encoded = [alid.encode("utf-8") for alid in alids]
    at = [i for i, b in enumerate(encoded) if is_long(b)]
    short = np.array([b"" if is_long(b) else b for b in encoded], dtype=ALID_DTYPE)
    long_ = np.array([encoded[i] for i in at], dtype="S1" if not at else None)
    return short, np.array(at, dtype=np.int64), long_


#: A record's block row in a checkpoint: a block has far fewer rows than ``int32`` holds.
LOCAL_DTYPE = np.int32


def block_key_arrays(alids: list[str | None]) -> dict[str, np.ndarray]:
    """The block's key at each of its rows, held once (``b_alid``, ``b_long_at``,
    ``b_long_alid``, as `split_alids` splits them; an empty key where a row names none):
    every record names its row of these (``{prefix}_local``), never a key of its own."""
    short, long_at, long_ = split_alids(alid or "" for alid in alids)
    return {"b_alid": short, "b_long_at": long_at, "b_long_alid": long_}


def _fill_arrays(result: BlockCompletionResult) -> dict[str, np.ndarray]:
    return {
        "f_local": _local(result.fills["local_index"], result.alids),
        "f_ai": result.fills["analysis_index"],
        "f_z": result.fills["z"].astype(np.float32),
        "f_se": result.fills["se"].astype(np.float32),
        "f_r2": result.fills["r2_code"],
    }


def _skip_arrays(result: BlockCompletionResult) -> dict[str, np.ndarray]:
    """A 0.4.0 result's record of its skips below the floor: each skipped cell (``s_``) or
    each owned position's judged MAF (``p_``); nothing for a 0.3 result."""
    arrays: dict[str, np.ndarray] = {}
    if result.skips is not None:
        arrays["s_local"] = _local(result.skips["local_index"], result.alids)
        arrays["s_ai"] = result.skips["analysis_index"]
    if result.owned is not None:
        arrays["p_local"] = _local(result.owned.local_index, result.alids)
        arrays["p_maf"] = result.owned.maf
    return arrays


def _local(local: np.ndarray, alids: list[str | None]) -> np.ndarray:
    """Records' block rows as `LOCAL_DTYPE`, each a row of the block's keys."""
    rows = np.asarray(local, dtype=np.int64)
    if len(rows) and (rows.min() < 0 or rows.max() >= len(alids)):
        raise AssertionError(
            f"a record names block row {int(rows.max())} of a block of {len(alids)} rows"
        )
    return rows.astype(LOCAL_DTYPE)
