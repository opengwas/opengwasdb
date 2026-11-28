"""`splice-release --add`: the refusals a splice runs before staging anything (ADR 0109 §3,
§11, #522).

The Increments here are copies of the splice seed with one recorded fact changed, so each
test reaches exactly the refusal it names. The add's surgery is not built yet (see the
#522 report): a request that passes every refusal is refused by name as unbuilt.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from splice_releases import copied

from opengwasdb.layouts.hybrid.splice import SpliceError, plan_splice

IDS = ["a", "b", "c", "d", "e"]


def _increment(seed: Path, directory: Path, edit: Callable[[dict[str, Any]], None]) -> Path:
    """A copy of `seed` with `edit` applied to both of its manifests."""
    copy = copied(seed, directory)
    for name in ("manifest.json", "dense/manifest.json"):
        path = copy / name
        manifest = json.loads(path.read_text())
        edit(manifest)
        path.write_text(json.dumps(manifest))
    return copy


def _unchanged(manifest: dict[str, Any]) -> None:
    del manifest


def test_a_0_4_0_increment_into_a_0_3_0_release_is_refused_by_name(
    splice_seed: Path, tmp_path: Path
) -> None:
    """§11: the two sign their statistics for different alleles, a silent sign error. The
    gate comes first: this Increment would also fail every later check."""
    def at_0_4_0(manifest: dict[str, Any]) -> None:
        manifest["format_version"] = "0.4.0"

    increment = _increment(splice_seed, tmp_path, at_0_4_0)
    with pytest.raises(SpliceError, match=r"format_version 0\.4\.0.*0\.3\.0.*§11"):
        plan_splice(splice_seed, add=increment, drop=IDS)


def test_an_increment_completion_with_no_panel_identity_is_refused_by_name(
    splice_seed: Path, tmp_path: Path
) -> None:
    """Consequences: never `ld_panel_id`, matching ALIDs or panel EAF in its place."""
    def unrecorded(manifest: dict[str, Any]) -> None:
        del manifest["provenance"]["completion"]["ld_panel_digest"]

    increment = _increment(splice_seed, tmp_path, unrecorded)
    with pytest.raises(SpliceError, match=r"records no ld_panel_digest"):
        plan_splice(splice_seed, add=increment, drop=IDS)


def test_an_added_id_already_held_and_not_dropped_is_refused(
    splice_seed: Path, tmp_path: Path
) -> None:
    increment = _increment(splice_seed, tmp_path, _unchanged)
    with pytest.raises(SpliceError, match=r"already holds 'a'.*--drop"):
        plan_splice(splice_seed, add=increment, drop=IDS[1:])


def test_a_replace_of_every_analysis_passes_the_id_rules(
    splice_seed: Path, tmp_path: Path
) -> None:
    """A replaced id is in both `--drop` and the Increment (§1). Dropping all five and
    adding them back leaves five, so it is not refused as leaving none; it reaches the
    refusal of the unbuilt surgery."""
    increment = _increment(splice_seed, tmp_path, _unchanged)
    with pytest.raises(SpliceError, match=r"add surgery is not built"):
        plan_splice(splice_seed, add=increment, drop=IDS)
