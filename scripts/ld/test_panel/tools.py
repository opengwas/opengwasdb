"""plink2, htslib and the binary readers the Test Panel is made with."""

from __future__ import annotations

import gzip
import json
import os
import sys
from pathlib import Path

import numpy as np

# The conversion command, running plink2 and the stamps moved into the package (#519), so that
# its Y and MT conversion and these scripts run one command; they are imported from there.
from opengwasdb.ld.build.conversion import (
    conversion_args,
    conversion_inputs,
    run,
    run_plink2,
    source_checksum,
    stamp_matches,
    version,
    write_stamp,
)
from opengwasdb.ld.build.record import sha256
from test_panel.params import Params

__all__ = [
    "BLAS_ONE_THREAD",
    "bim_positions",
    "conversion_args",
    "conversion_inputs",
    "export_rows",
    "plink2",
    "read_bed",
    "relatedness",
    "run",
    "run_plink2",
    "sha256",
    "single_threaded_blas",
    "source_checksum",
    "stamp_digest",
    "stamp_matches",
    "version",
    "write_rowid_pvar",
    "write_stamp",
]


def plink2(params: Params, args: list[str], log_name: str) -> None:
    run_plink2(
        params.plink2,
        args,
        params.work / "logs" / f"{log_name}.log",
        params.threads,
        params.memory_mb,
    )


BLAS_ONE_THREAD = {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}


def single_threaded_blas() -> None:
    """Re-run the calling script with one BLAS thread unless it already has one.

    A threaded matrix product or QR sums in an order that depends on the thread count, which
    moves a result by an ulp and a written file's bytes with it; numpy reads the setting only
    when it loads, so the process starts again.
    """
    if any(os.environ.get(k) != v for k, v in BLAS_ONE_THREAD.items()):
        os.execve(sys.executable, [sys.executable, *sys.argv], {**os.environ, **BLAS_ONE_THREAD})


def stamp_digest(target: Path) -> str:
    """The hash of `target`'s stamp, which a cache built from `target` records as its input."""
    return sha256(Path(f"{target}.stamp.json"))


def write_rowid_pvar(pvar: Path, out: Path) -> int:
    """A copy of `pvar` whose IDs are `r<row>`, 0-based record order, so plink2's outputs name
    rows unambiguously. The source IDs are rsIDs or `.`, and repeat."""
    n = 0
    with pvar.open() as src, out.open("w") as dst:
        for line in src:
            if line.startswith("#"):
                dst.write(line)
                continue
            f = line.rstrip("\n").split("\t")
            f[2] = f"r{n}"
            dst.write("\t".join(f) + "\n")
            n += 1
    return n


# 2-bit PLINK 1 codes -> count of the .bim column-5 allele, which plink2 --make-bed sets to ALT.
_CODE = np.array([2, -1, 1, 0], dtype=np.int8)
_LUT = np.stack([_CODE[(np.arange(256) >> (2 * k)) & 3] for k in range(4)], axis=1)


def read_bed(prefix: Path) -> tuple[list[str], list[str], np.ndarray]:
    """bim IDs, fam IIDs, and an int8 (variants, samples) matrix of ALT counts, -1 missing."""
    ids = [line.split("\t")[1] for line in Path(f"{prefix}.bim").read_text().splitlines()]
    fam = [line.split()[1] for line in Path(f"{prefix}.fam").read_text().splitlines()]
    nbytes = (len(fam) + 3) // 4
    raw = np.fromfile(f"{prefix}.bed", dtype=np.uint8)
    if raw[:3].tolist() != [0x6C, 0x1B, 0x01]:
        raise SystemExit(f"{prefix}.bed is not a variant-major PLINK 1 bed")
    g = _LUT[raw[3:].reshape(len(ids), nbytes)].reshape(len(ids), nbytes * 4)[:, : len(fam)]
    return ids, fam, np.ascontiguousarray(g)


def bim_positions(prefix: Path) -> np.ndarray:
    return np.array(
        [int(line.split("\t")[3]) for line in Path(f"{prefix}.bim").read_text().splitlines()]
    )


def export_rows(
    params: Params, pfile: Path, rowid_pvar: Path, rows: list[int], out: Path
) -> tuple[list[int], list[str], np.ndarray]:
    """Genotypes of the given 0-based rows of a pgen, as (rows, IIDs, ALT counts)."""
    extract = out.with_suffix(".extract")
    extract.write_text("".join(f"r{r}\n" for r in rows))
    plink2(
        params,
        [
            "--pgen",
            f"{pfile}.pgen",
            "--pvar",
            str(rowid_pvar),
            "--psam",
            f"{pfile}.psam",
            "--extract",
            str(extract),
            "--make-bed",
            "--out",
            str(out),
        ],
        out.name,
    )
    ids, fam, g = read_bed(out)
    got = [int(i[1:]) for i in ids]
    if got != sorted(rows):
        raise SystemExit(f"{out}: plink2 returned other rows than were asked for")
    return got, fam, g


def relatedness(want: set[str], meta: Path) -> dict[str, bool]:
    """Each of `want`'s gnomAD v3.1.2 `relatedness_inference.related` flag, from the sample
    metadata `meta` (gzip TSV, `s` first): True for a sample outside gnomAD's maximal set of
    unrelated samples. A sample the metadata lacks is refused, naming it, rather than taken as
    unrelated."""
    out: dict[str, bool] = {}
    with gzip.open(meta, "rt") as f:
        col = f.readline().rstrip("\n").split("\t").index("relatedness_inference")
        for line in f:
            c = line.rstrip("\n").split("\t")
            if c[0] in want:
                out[c[0]] = bool(json.loads(c[col])["related"])
    missing = want - set(out)
    if missing:
        raise SystemExit(
            f"{len(missing)} samples have no gnomAD relatedness, such as {sorted(missing)[:3]}"
        )
    return out
