#!/usr/bin/env python3
"""Bytes per cell of candidate encodings for the Dense `n` grid (ADR 0117).

Each source's per-row N, in genomic order, is cut into 1,000-row chunks (the Dense
grid's variant-axis inner chunk), and each chunk is compressed with the Store's own
codec (`opengwasdb.store.arrays.compressor()`: Blosc zstd 3, bitshuffle). A shard adds
a 16-byte index entry per chunk, the same for every option, and that is counted. A
partial last chunk is padded to the chunk shape, as zarr pads it. The options:

* ``uint32``: N as `uint32`, missing ``2**32 - 1`` (ADR 0067's codes), whole N only;
* ``uint32_delta``: the same codes through numcodecs' ``Delta('<u4')`` before Blosc;
* ``dictionary``: per Analysis, `uint8` codes for at most 255 distinct values (plus
  the missing code) or `uint16` for at most 65,535, plus the dictionary itself
  (`float64`, compressed once); none for more distinct values;
* ``float32``: N as `float32`, missing NaN (a reference: exact only below 2**24).

``--pick K`` lists, instead, the first K GWAS-SSF Analyses whose `n` column varies in
its first 300,000 rows, in a shuffle of the Store's `analyses.tsv` seeded with 585:
how ADR 0117 chose the eight it measures. It reads at most 80 sources.

Read-only on the sources.

  pixi run -e dev python benchmarks/measure_dense_n_encoding.py \\
      --analyses-tsv /data/opengwasdb/stores-0.4.0/OGS-00011/work/analyses.tsv --pick 10
  pixi run -e dev python benchmarks/measure_dense_n_encoding.py \\
      --analyses-tsv /data/opengwasdb/stores-0.4.0/OGS-00011/work/analyses.tsv \\
      --out docs/benchmark-output/opengwasdb_585_dense_n_encoding.json \\
      GCST003373 GCST005811 GCST90012007 GCST90274782 GCST90310293 GCST90451722 \\
      GCST90451754 GCST90624175 GCST90628013 GCST90809414
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numcodecs import Delta

from opengwasdb.store.arrays import compressor

CHUNK = 1000
INDEX_BYTES = 16
MISSING = np.iinfo(np.uint32).max
SEED = 585
SCAN_ROWS = 300_000
SCAN_SOURCES = 80
GWAS_SSF = "opengwasdb.gwas-ssf"
NA_VALUES = ["NA", "", ".", "NaN"]


def _chromosome_rank(chromosome: str) -> int:
    name = str(chromosome).removeprefix("chr")
    named = {"X": 23, "Y": 24, "MT": 25, "M": 25}
    return named.get(name, int(name) if name.isdigit() else 26)


def _compressed(values: np.ndarray, delta: Delta | None = None) -> int:
    """The bytes ``values`` take as 1,000-row chunks under the Store's codec."""
    blosc = compressor()
    total = 0
    for lo in range(0, len(values), CHUNK):
        chunk = np.zeros(CHUNK, dtype=values.dtype)
        part = values[lo : lo + CHUNK]
        chunk[: len(part)] = part
        data = chunk if delta is None else delta.encode(chunk)
        total += len(blosc.encode(np.ascontiguousarray(data))) + INDEX_BYTES
    return total


def _genomic_n(path: str) -> np.ndarray:
    """The source's `n` column in genomic order, NaN where a row has none."""
    frame = pd.read_csv(
        path, sep="\t", usecols=["chromosome", "base_pair_location", "n"],
        dtype={"chromosome": str, "n": "float64"}, na_values=NA_VALUES,
    )
    frame["rank"] = frame["chromosome"].map(_chromosome_rank)
    frame = frame.sort_values(["rank", "base_pair_location"], kind="stable")
    return np.asarray(frame["n"].to_numpy(), dtype=np.float64)


def _dictionary(n: np.ndarray, missing: np.ndarray, distinct: np.ndarray) -> tuple[str, int | None]:
    if len(distinct) <= 255:
        dtype: Any = np.uint8
    elif len(distinct) <= 65_535:
        dtype = np.uint16
    else:
        return "none", None
    codes = np.full(len(n), np.iinfo(dtype).max, dtype=dtype)
    codes[~missing] = np.searchsorted(distinct, n[~missing]).astype(dtype)
    table = len(compressor().encode(np.ascontiguousarray(distinct.astype(np.float64))))
    return np.dtype(dtype).name, _compressed(codes) + table


def measure(analysis_id: str, path: str) -> dict[str, Any]:
    """One source's row counts and bytes under each option (None where it cannot apply)."""
    n = _genomic_n(path)
    missing = np.isnan(n)
    present = n[~missing]
    distinct = np.unique(present)
    non_whole = int(np.count_nonzero(present != np.floor(present)))
    uint32 = uint32_delta = None
    if not non_whole:
        codes = np.full(len(n), MISSING, dtype=np.uint32)
        codes[~missing] = present.astype(np.uint32)
        uint32, uint32_delta = _compressed(codes), _compressed(codes, Delta(dtype="<u4"))
    kind, dictionary = _dictionary(n, missing, distinct)
    return {
        "analysis_id": analysis_id, "rows": len(n), "missing": int(missing.sum()),
        "distinct": len(distinct), "non_whole_rows": non_whole,
        "min": float(present.min()), "max": float(present.max()),
        "bytes": {
            "uint32": uint32, "uint32_delta": uint32_delta,
            "dictionary": dictionary, "float32": _compressed(n.astype(np.float32)),
        },
        "dictionary_kind": kind,
    }


def totals(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Bytes per cell over the whole-N sources, under each option; a source the
    dictionary cannot code is counted at its `uint32` bytes, as a build would fall back."""
    whole = [row for row in rows if row["bytes"]["uint32"] is not None]
    cells = sum(row["rows"] for row in whole)
    per_cell = {
        option: sum(row["bytes"][option] for row in whole) / cells
        for option in ("uint32", "uint32_delta", "float32")
    }
    per_cell["dictionary"] = sum(
        row["bytes"]["dictionary"] if row["bytes"]["dictionary"] is not None
        else row["bytes"]["uint32"]
        for row in whole
    ) / cells
    return {"sources": len(whole), "cells": cells, "bytes_per_cell": per_cell}


def _sources(analyses_tsv: Path) -> list[dict[str, str]]:
    with analyses_tsv.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def pick(rows: list[dict[str, str]], k: int) -> list[str]:
    """The first ``k`` GWAS-SSF Analyses whose `n` varies in its first rows, in the
    seeded shuffle; a missing N among present ones is a variation."""
    candidates = [row for row in rows if row["source_reader_capability"] == GWAS_SSF]
    random.Random(SEED).shuffle(candidates)
    picked: list[str] = []
    for row in candidates[:SCAN_SOURCES]:
        with gzip.open(row["source_file"], "rt") as handle:
            if "n" not in handle.readline().rstrip("\n").split("\t"):
                continue
        n = pd.read_csv(
            row["source_file"], sep="\t", usecols=["n"], nrows=SCAN_ROWS,
            dtype={"n": "float64"}, na_values=NA_VALUES,
        )["n"]
        present = n.dropna()
        if present.nunique() > 1 or (len(present) and n.isna().any()):
            picked.append(row["analysis_id"])
            if len(picked) == k:
                break
    return picked


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--analyses-tsv", type=Path, required=True)
    parser.add_argument("--pick", type=int, help="list the first K variable-N Analyses")
    parser.add_argument("--out", type=Path, help="write the measurement here as JSON")
    parser.add_argument("analysis_ids", nargs="*")
    args = parser.parse_args(argv)
    rows = _sources(args.analyses_tsv)
    if args.pick:
        print("\n".join(pick(rows, args.pick)))
        return 0
    path_of = {row["analysis_id"]: row["source_file"] for row in rows}
    measured = []
    for analysis_id in args.analysis_ids:
        measured.append(measure(analysis_id, path_of[analysis_id]))
        print(json.dumps(measured[-1]), file=sys.stderr, flush=True)
    result = {
        "tool": "benchmarks/measure_dense_n_encoding.py",
        "chunk_rows": CHUNK, "shard_index_bytes": INDEX_BYTES,
        "analyses": measured, "whole_n_total": totals(measured),
    }
    text = json.dumps(result, indent=2) + "\n"
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
