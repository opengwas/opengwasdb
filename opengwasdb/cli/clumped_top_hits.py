"""CLI output for the clumped Top-Hit Query (issue #419)."""

from __future__ import annotations

import csv
import json
import math
import sys
from collections.abc import Iterator
from contextlib import ExitStack
from typing import TYPE_CHECKING, cast

import typer
from ogquery.format import CpraNormalFormMismatch, carries_cpra

from opengwasdb.cli.main import (
    OutputFormat,
    _format_eaf,
    _format_p,
    _json_cell,
)
from opengwasdb.ld import InputError, Refusal
from opengwasdb.ld import open as open_ld_store
from opengwasdb.store_reader.associations import statistics_of

if TYPE_CHECKING:
    from ogquery.clumped_top_hits import ClumpedTopHits

    from opengwasdb.cli.main import QueryFacade
    from opengwasdb.ld import LDStore

_CLUMP_COLUMNS = ("variant_index", "lead_variant_index", "r", "clump_status", "source", "ld_store")


def query_clumps(
    query: QueryFacade,
    *,
    analysis_id: str | None,
    threshold: float,
    limit: int | None,
    location: str | None,
    defaults: dict[str, str],
    defaults_y: dict[str, str],
    defaults_mt: dict[str, str],
    r2: float | None,
    kb: float | None,
) -> ClumpedTopHits:
    from ogquery.clumped_top_hits import ClumpUnavailable, TopHitClumpOptions
    from ogquery.top_hits import MalformedClumps

    if location is not None:
        defaults = {}
    try:
        with ExitStack() as stores:
            options = None
            if any((location is not None, defaults, defaults_y, defaults_mt,
                    r2 is not None, kb is not None)):
                ancestries = _assigned_ancestries(query, analysis_id)
                # Let top_hits diagnose a missing Analysis before opening any LD Store.
                if ancestries:
                    explicit = (
                        stores.enter_context(open_ld_store(location))
                        if location is not None else None
                    )
                    options = TopHitClumpOptions(
                        ld_store=explicit,
                        ld_stores=_open_by_ancestry(stores, defaults, ancestries),
                        ld_stores_y=_open_by_ancestry(stores, defaults_y, ancestries),
                        ld_stores_mt=_open_by_ancestry(stores, defaults_mt, ancestries),
                        r2=r2,
                        kb=kb,
                    )
            return query.top_hits(
                analysis_id=analysis_id, threshold=threshold, limit=limit,
                clump=True, clump_options=options,
            )
    except (
        ClumpUnavailable, CpraNormalFormMismatch, InputError, MalformedClumps, OSError, Refusal
    ) as refused:
        typer.echo(str(refused), err=True)
        raise typer.Exit(1) from refused


def _assigned_ancestries(query: QueryFacade, analysis_id: str | None) -> set[str]:
    return {
        row.get("assigned_ancestry", "").strip()
        for row in query.analyses_table().values()
        if analysis_id is None or row["analysis_id"] == analysis_id
    }


def _open_by_ancestry(
    stores: ExitStack, locations: dict[str, str], ancestries: set[str]
) -> dict[str, LDStore]:
    return {
        ancestry: stores.enter_context(open_ld_store(path))
        for ancestry, path in locations.items()
        if ancestry in ancestries
    }


def _clump_rows(result: ClumpedTopHits) -> Iterator[tuple[object, ...]]:
    for variant, lead, r, status, source, store in zip(
        result.associations.variant_index, result.lead_variant_index, result.r,
        result.clump_status, result.source, result.ld_store,
        strict=True,
    ):
        identity = None if store is None else {
            "name": store.name,
            "kind": store.kind,
            "format_version": store.format_version,
            "samples_sha256": store.samples_sha256,
            "provenance_sha256": store.provenance_sha256,
            "r2": store.r2,
            "kb": store.kb,
        }
        yield (int(variant), None if lead == -1 else int(lead), _json_cell(r), str(status),
               str(source), identity)


def _emit_json(result: ClumpedTopHits) -> None:
    associations = result.associations
    stats = statistics_of(associations)
    rows = []
    for i, clump in enumerate(_clump_rows(result)):
        row = {
            "analysis_index": int(associations["analysis_index"][i]),
            "z": _json_cell(associations["z"][i]),
            "se": _json_cell(associations["se"][i]),
            "beta": _json_cell(stats.beta[i]),
            "pval": _json_cell(stats.pval[i]),
            "log10_p": _json_cell(stats.log10_p[i]),
            "eaf": _json_cell(associations["eaf"][i]),
            "association_status": str(associations["association_status"][i]),
            **dict(zip(_CLUMP_COLUMNS, clump, strict=True)),
        }
        if "n" in associations:
            n = associations["n"][i]
            row["n"] = int(n) if math.isfinite(n) else None
        rows.append(row)
    typer.echo(json.dumps(rows, sort_keys=True, allow_nan=False))


def _tsv_cell(value: object) -> object:
    if isinstance(value, dict):
        return json.dumps(value, sort_keys=True, allow_nan=False)
    return "." if value is None else value


def _emit_tsv(query: QueryFacade, result: ClumpedTopHits, include_variant_info: bool) -> None:
    header = ["analysis_id", "analysis_label"]
    if include_variant_info:
        header.append("rsid")
    header.extend(("chromosome", "position"))
    if carries_cpra(query.store.manifest.format_version):
        header.extend(("ref", "alt", "cpra"))
    else:
        header.extend(("alid", "effect_allele", "other_allele"))
    header.extend(("z", "se", "beta", "p", "eaf"))
    if "n" in result.associations:
        header.append("n")
    header.append("association_status")
    writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    writer.writerow([*header, *_CLUMP_COLUMNS])
    resolved = query.resolve(result.associations, include_variant_info=include_variant_info)
    for row, clump in zip(resolved, _clump_rows(result), strict=True):
        fields = {
            **row,
            "z": f"{row['z']:.6g}",
            "se": f"{row['se']:.6g}",
            "beta": f"{row['beta']:.6g}",
            "p": _format_p(cast(float, row["pval"]), cast(float, row["log10_p"])),
            "eaf": _format_eaf(row.get("eaf")),
        }
        writer.writerow([*(fields[key] for key in header), *map(_tsv_cell, clump)])


def emit_clumped(
    query: QueryFacade,
    result: ClumpedTopHits,
    output_format: OutputFormat,
    include_variant_info: bool,
) -> None:
    if output_format is OutputFormat.json:
        _emit_json(result)
        return
    _emit_tsv(query, result, include_variant_info)
