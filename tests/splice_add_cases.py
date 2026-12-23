"""What the `test_splice_add*` modules share: the seed with `a` replaced and `f`, `g`
added (`replaced`, once for each module that uses it), and the manifest edits their cases
make (ADR 0112, #522).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from clump_stores import LD_STORE
from splice_releases import SUBSET, copied, subset_list
from typer.testing import CliRunner

from opengwasdb.cli.main import app
from opengwasdb.store.collisions import COLLISION_FILENAMES

IDS = ["a", "b", "c", "d", "e"]

ADDED = ["f", "g", "a"]

SPLICED = ["b", "c", "d", "e", "f", "g", "a"]

EUR = {"EUR": str(LD_STORE)}


def _edited(release: Path, directory: Path, edit: Callable[[dict[str, Any]], None]) -> Path:
    """A copy of `release` with `edit` applied to both of its manifests."""
    copy = copied(release, directory)
    for name in ("manifest.json", "dense/manifest.json"):
        path = copy / name
        manifest = json.loads(path.read_text())
        edit(manifest)
        path.write_text(json.dumps(manifest))
    return copy


def _manifest(release: Path, name: str = "manifest.json") -> dict[str, Any]:
    data: dict[str, Any] = json.loads((release / name).read_text())
    return data


def _format_stamps(release: Path) -> tuple[str, str]:
    return (_manifest(release)["format_version"],
            _manifest(release, "dense/manifest.json")["format_version"])


def _edited_one(release: Path, directory: Path, name: str,
                edit: Callable[[dict[str, Any]], None]) -> Path:
    """A copy of `release` with `edit` applied to its manifest `name` alone."""
    copy = copied(release, directory)
    manifest = _manifest(copy, name)
    edit(manifest)
    (copy / name).write_text(json.dumps(manifest))
    return copy


def _subsets(root: Path) -> list[str]:
    return ["--indexed-subset", f"{SUBSET}={subset_list(root)},skip"]


@pytest.fixture(scope="module")
def replaced(
    splice_seed: Path, splice_increment: Path, tmp_path_factory: pytest.TempPathFactory
) -> dict[str, Any]:
    """The seed with `a` replaced and `f`, `g` added, through the command line, once for
    the module."""
    root = tmp_path_factory.mktemp("added")
    destination = root / "spliced.opengwasdb"
    result = CliRunner().invoke(app, [
        "splice-release", str(splice_seed), str(destination), "--drop", "a",
        "--add", str(splice_increment), "--ld-store", f"EUR={LD_STORE}",
        *_subsets(splice_seed.parent), "--reason", "increment: test",
    ])
    assert result.exit_code == 0, result.output
    return {"path": destination, "report": json.loads(result.stdout)}


#: The MAF evidence `declared_increment` declares for each added Analysis, which SOURCE never
#: declared.
DECLARED_MAF = [{"analysis_id": aid, "maf_state": "filtered", "maf_threshold": 0.01,
                 "associations_below_threshold": 3, "associations_missing": 1}
                for aid in ADDED]


def _info(aid: str, state: str, threshold: float | None, observed: int) -> dict[str, Any]:
    """One Analysis's INFO record, every field its build writes (`_info_score_provenance`):
    every row it observed scored where it declared a threshold, one below a positive one;
    none scored where it declared none."""
    below = 1 if state == "filtered" else 0
    return {"analysis_id": aid, "info_score_state": state, "info_score_threshold": threshold,
            "associations_observed": observed, "associations_retained": observed - below,
            "associations_below_threshold": below, "associations_missing": 0,
            "associations_malformed": 0, "associations_nonfinite": 0,
            "associations_out_of_range": 0,
            "associations_usable": 0 if threshold is None else observed}


#: The INFO evidence `declared_increment` declares too: `f` filtered at 0.8, `g` declaring
#: no policy, `a` its score unavailable.
DECLARED_INFO = [_info("f", "filtered", 0.8, 40), _info("g", "legacy_absent", None, 31),
                 _info("a", "unavailable", None, 29)]

#: The evidence `declared_seed`'s build declares: `a` alone a policy of each filter (its
#: INFO score unavailable, a `NaN` threshold; a MAF threshold), every other Analysis none.
SOURCE_INFO = [_info(aid, "unavailable" if aid == "a" else "legacy_absent", None, 20 + i)
               for i, aid in enumerate(IDS)]

SOURCE_MAF = [{"analysis_id": aid, "maf_state": "filtered" if aid == "a" else "unavailable",
               "maf_threshold": 0.05 if aid == "a" else None,
               "associations_below_threshold": 2 if aid == "a" else 0,
               "associations_missing": 0} for aid in IDS]


DENSE = "dense/manifest.json"


def _rewrite(path: Path, edit: Callable[[dict[str, Any]], None]) -> None:
    manifest = json.loads(path.read_bytes())
    edit(manifest)
    path.write_text(json.dumps(manifest))


def _orientation(p: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = p["eaf_orientation"]["analyses"]
    return rows


def _renamed(release: Path, directory: Path, names: dict[str, str | None]) -> Path:
    """A copy of `release` whose shared axis names the ALIDs of `names` as given."""
    from opengwasdb.variants.axis import write_variant_axis
    from opengwasdb.variants.normalise import CanonicalVariant

    copy = copied(release, directory)
    from opengwasdb.store import open_store

    with closing(open_store(copy).variant_axis(aliases=False)) as axis:
        records = list(axis.records())
    rsids = {r.alid: r.rsid for r in records if r.rsid}
    for alid, name in names.items():
        rsids.pop(alid, None)
        if name:
            rsids[alid] = name
    write_variant_axis(
        copy, [CanonicalVariant(r.chromosome, r.position, r.effect_allele, r.other_allele)
               for r in records], rsids, [r.source_alid for r in records])
    return copy


def _make_legacy(release: Path) -> None:
    manifest = _manifest(release)
    del manifest["provenance"]["build_inputs"]
    manifest["format_version"] = "0.3.0"
    (release / "manifest.json").write_text(json.dumps(manifest))
    for name in COLLISION_FILENAMES:
        (release / name).unlink(missing_ok=True)


def _record(release: Path) -> Any:
    from opengwasdb.store import open_store
    from opengwasdb.store.collisions import recorded

    return recorded(open_store(release))


def _record_alids(release: Path, rows: Any) -> set[str]:
    """The ALIDs of `rows` of `release`'s shared axis."""
    from opengwasdb.store import open_store

    held = set(np.asarray(rows).tolist())
    with closing(open_store(release).variant_axis(aliases=False)) as axis:
        return {r.alid for r in axis.records() if r.variant_index in held}


def _source_names(release: Path) -> dict[str, str | None]:
    from opengwasdb.store import open_store

    with closing(open_store(release).variant_axis(aliases=False)) as axis:
        return {r.alid: r.source_alid for r in axis.records()}


def _rewritten_sources(release: Path, directory: Path,
                       sources: dict[str, str | None]) -> tuple[Path, list[Any]]:
    """A copy of `release` whose rows of `sources` name those source_alids, through the
    axis's one writer; with the copy's records as they were."""
    from opengwasdb.store import open_store
    from opengwasdb.variants.axis import write_variant_axis
    from opengwasdb.variants.normalise import CanonicalVariant

    copy = copied(release, directory)
    with closing(open_store(copy).variant_axis(aliases=False)) as axis:
        records = list(axis.records())
    write_variant_axis(
        copy, [CanonicalVariant(r.chromosome, r.position, r.effect_allele, r.other_allele)
               for r in records], {r.alid: r.rsid for r in records if r.rsid},
        [sources[r.alid] if r.alid in sources else r.source_alid
         for r in records])
    return copy, records


def _planted_collisions(
    release: Path, directory: Path, alids: set[str], *, blank: str | None = None,
) -> Path:
    """A copy of `release` whose sources collided at `alids`: each written with no
    source_alid, and recorded (the sidecar and its count), as a build records them."""
    from opengwasdb.store.collisions import CollisionRecord

    missing = alids if blank is None else alids | {blank}
    copy, records = _rewritten_sources(release, directory, dict.fromkeys(missing))
    record = CollisionRecord.of([r.variant_index for r in records if r.alid in alids])
    record.write(copy)
    manifest = _manifest(copy)
    manifest["provenance"]["build_inputs"]["source_alid_collisions"] = record.entry()
    (copy / "manifest.json").write_text(json.dumps(manifest))
    return copy
