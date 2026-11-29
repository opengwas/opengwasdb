"""A fake plink2 for `test_haploid_conversion.py`: it writes real pgens with pgenlib.

It imports a plain-text VCF (`--keep`, `--update-sex`, `--set-invalid-haploid-missing`) or
subsets a fileset (`--pfile`, `--extract`, `--keep`). It applies no `--geno` or `--mac` of its
own; `$FAKE_DROP` names a variant it leaves out, to stand for a plink2 that disagrees with the
rule. Every command line is appended to `$FAKE_ARGV` as JSON.
"""

from __future__ import annotations

import gzip
import json
import os
import sys
from pathlib import Path

import numpy as np
import pgenlib

HEADER = "#CHROM\tPOS\tID\tREF\tALT\tFILTER"
CODES = {"0": 0, "0/0": 0, "1": 2, "1/1": 2, ".": -9, "./.": -9}
BARE = {"--set-invalid-haploid-missing"}


def options(argv: list[str]) -> tuple[dict[str, str], set[str]]:
    opt: dict[str, str] = {}
    flags: set[str] = set()
    i = 0
    while i < len(argv):
        if argv[i] in BARE:
            flags.add(argv[i])
            i += 1
        else:
            opt[argv[i]] = argv[i + 1]
            i += 2
    return opt, flags


def ids(path: str) -> list[str]:
    return [line.split()[0] for line in Path(path).read_text().splitlines()[1:] if line]


def write(out: str, rows: list[str], psam: list[tuple[str, str]], g: np.ndarray) -> None:
    Path(f"{out}.pvar").write_text(HEADER + "\n" + "".join(r + "\n" for r in rows))
    Path(f"{out}.psam").write_text("#IID\tSEX\n" + "".join(f"{i}\t{s}\n" for i, s in psam))
    writer = pgenlib.PgenWriter(f"{out}.pgen".encode(), len(psam), len(rows), False)
    for row in g:
        writer.append_biallelic(np.ascontiguousarray(row, dtype=np.int8))
    writer.close()


def sexes(opt: dict[str, str]) -> dict[str, str]:
    if "--update-sex" not in opt:
        return {}
    lines = Path(opt["--update-sex"]).read_text().splitlines()[1:]
    return dict(line.split("\t") for line in lines if line)


def import_vcf(opt: dict[str, str], flags: set[str]) -> None:
    keep, sex = set(ids(opt["--keep"])), sexes(opt)
    het = -9 if "--set-invalid-haploid-missing" in flags else 1
    rows, g, samples, cols = [], [], [], []
    vcf = Path(opt["--vcf"])
    text = gzip.decompress(vcf.read_bytes()).decode() if vcf.suffix == ".gz" else vcf.read_text()
    for line in text.splitlines():
        f = line.split("\t")
        if line.startswith("##"):
            continue
        if line.startswith("#CHROM"):
            samples = f[9:]
            cols = [j for j, s in enumerate(samples) if s in keep]
            continue
        rows.append("\t".join([f[0], f[1], f"{f[0]}:{f[1]}:{f[3]}:{f[4]}", f[3], f[4], f[6]]))
        g.append([CODES.get(f[9 + j], het) for j in cols])
    psam = [(samples[j], sex.get(samples[j], "NA")) for j in cols]
    write(opt["--out"], rows, psam, np.array(g, dtype=np.int8).reshape(len(rows), len(cols)))


def subset(opt: dict[str, str]) -> None:
    src = opt["--pfile"]
    lines = [x for x in Path(f"{src}.pvar").read_text().splitlines() if not x.startswith("#")]
    psam = [tuple(x.split("\t")) for x in Path(f"{src}.psam").read_text().splitlines()[1:]]
    reader = pgenlib.PgenReader(f"{src}.pgen".encode(), raw_sample_ct=len(psam))
    g = np.empty((len(lines), len(psam)), dtype=np.int8)
    reader.read_range(0, len(lines), g)
    want = set(Path(opt["--extract"]).read_text().split()) - {os.environ.get("FAKE_DROP", "")}
    keep = set(ids(opt["--keep"]))
    rows = [k for k, x in enumerate(lines) if x.split("\t")[2] in want]
    cols = [k for k, p in enumerate(psam) if p[0] in keep]
    picked = [(psam[k][0], psam[k][1]) for k in cols]
    write(opt["--out"], [lines[k] for k in rows], picked, g[np.ix_(rows, cols)])


def main(argv: list[str]) -> None:
    if argv == ["--version"]:
        print(os.environ.get("FAKE_VERSION", "PLINK v2 fake"))
        return
    with Path(os.environ["FAKE_ARGV"]).open("a") as handle:
        handle.write(json.dumps(argv) + "\n")
    opt, flags = options(argv)
    import_vcf(opt, flags) if "--vcf" in opt else subset(opt)


if __name__ == "__main__":
    main(sys.argv[1:])
