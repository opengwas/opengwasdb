"""Read the Store Reader contract bundle through the Store Reader alone (#474).

The bundle (`README.md` beside this file) is a set of small format 0.3.0 Store Releases
and, for each, what the Store Reader must answer: `expected/<release>.json`. A second
bundle, of 0.4.0 releases, has the same three in `0.4.0/` (#576); a function that reads
a bundle takes its directory, `BUNDLE` by default. This module
opens a release with the Store Reader -- `open_release(path)` and `query_release`, never
opengwasdb's `query_store`, and no Variant Table reader: a 0.3.0 release's table refuses
every read, so a read that reached `variants.tsv.gz` fails the contract -- and compares
its answers with that file. It imports the Store Reader and the questions
(`opengwasdb.store.query_digests`), and ogquery's Byte Genome and LD readers for the 0.4.0
bundle's `genome/` and `ld/` (the Genotype Store's needs ogquery's `genotype` extra), and
nothing else of opengwasdb or of its tests, so the directory moves to ogquery whole: there
the imports below are the only lines that change.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ogquery.ld.format.semantics import InputError as InputError

from opengwasdb.store.query_digests import (
    CROSS_MACHINE_RTOL,
    VALUES,
    differences,
    readable_differences,
    readable_value,
    release_answers,
)
from opengwasdb.store_reader.facade import query_release
from opengwasdb.store_reader.format import CpraNormalFormMismatch as CpraNormalFormMismatch
from opengwasdb.store_reader.format import require_joinable as require_joinable
from opengwasdb.store_reader.release import open_release

BUNDLE = Path(__file__).resolve().parent
RELEASES = BUNDLE / "releases"
EXPECTED = BUNDLE / "expected"
#: The 0.4.0 bundle's directory in the 0.3.0 bundle's: it holds its own `releases`,
#: `expected` and `VERSION` (#576).
CPRA_DIRECTORY = "0.4.0"
#: Every bundle's directory, by the format its releases are.
BUNDLES = {"0.3.0": BUNDLE, "0.4.0": BUNDLE / CPRA_DIRECTORY}


def open_query(path: Path) -> Any:
    """The query facade over the release at `path`, opened by the Store Reader alone."""
    return query_release(open_release(path))


def open_store_release(path: Path) -> Any:
    """The release at `path` as the Store Reader opens it: its `cpra_normal_form` and
    `release_id` are what `require_joinable` compares."""
    return open_release(path)


def open_byte_genome(path: Path) -> Any:
    """The Byte Genome at `path` (`ogquery.genome.ByteGenome`), memory-mapped."""
    from ogquery.genome import ByteGenome

    return ByteGenome.open(path)


def open_ld_store(path: Path) -> Any:
    """The LD Store at `path`, as the Store Reader's LD reader opens it."""
    from ogquery.ld.store.reader import StoreReader

    return StoreReader.open(path)


def open_genotype_store(path: Path) -> Any:
    """The Genotype Store at `path`; its pinned genotype inputs must carry their recorded
    mtime (the 0.4.0 bundle's README, "Local LD")."""
    from ogquery.ld.genotypes.reader import GenotypeReader

    return GenotypeReader.open(path)


def version(bundle: Path = BUNDLE) -> dict[str, str]:
    """`VERSION`: the bundle's version and the `format_version` its releases are."""
    lines = (bundle / "VERSION").read_text(encoding="utf-8").splitlines()
    return dict(line.split(" ", 1) for line in lines if line.strip())


def release_names(bundle: Path = BUNDLE) -> list[str]:
    """Every release the bundle holds, by its directory name."""
    return sorted(path.name for path in (bundle / "releases").iterdir() if path.is_dir())


def expected(name: str, bundle: Path = BUNDLE) -> dict[str, Any]:
    """What release `name` of the bundle must answer."""
    return json.loads((bundle / "expected" / f"{name}.json").read_text(encoding="utf-8"))


def answers(path: Path) -> dict[str, Any]:
    """What the Store Reader answers on the release at `path`: its digests and its
    readable values, in the form `expected/<release>.json` holds them. A `pval` or a
    resolved row's `log10_p` is NaN where its SE is infinite, and JSON holds no NaN, so
    each is spelt as `readable_value` spells it; `differences` reads ``"NaN"`` back as NaN."""
    found = release_answers(path, query=open_query)
    digests = found["digests"]
    for kind in VALUES:
        digests[kind] = {
            shape: [readable_value(v) for v in values] for shape, values in digests[kind].items()
        }
    return found


def mismatches(path: Path, want: dict[str, Any]) -> list[str]:
    """Every place the release at `path` answers other than `want`; none if it agrees."""
    return disagreements(answers(path), want)


def disagreements(found: dict[str, Any], want: dict[str, Any]) -> list[str]:
    """Every place `found` (`answers`) differs from `want`. `want` was written on another
    machine, so `pval` and `log10_p` are compared to a few ulps (`CROSS_MACHINE_RTOL`);
    every other value exactly."""
    out = differences(want["digests"], found["digests"], rtol=CROSS_MACHINE_RTOL)
    if found["digests"]["unposed_range_questions"] != want["digests"]["unposed_range_questions"]:
        out.append("unposed_range_questions")
    return out + readable_differences(want["readable"], found["readable"], rtol=CROSS_MACHINE_RTOL)
