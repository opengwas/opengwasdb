"""The 0.4.0 Store Reader contract bundle's world: one genome, one dbSNP table, one set of
Analyses, and the six releases built from them (#576).

The 0.3.0 bundle (`tests/store_reader_contract/generate.py`) builds its releases with the
suite's 0.3 fixture builders and then plants, by rewriting files, what no build writes in
so small a release. A 0.4.0 build writes every state the contract needs from its inputs, so
this module writes inputs that make each one, and builds every release with the package's
own builders and nothing rewritten after:

- **A Byte Genome** (`write_genome`) of contigs 1, 2 and X, each a repeat of `BACKGROUND`,
  so a site's REF is a function of its position (`ref_at`), and every other primary contig a
  stub. A source spells each variant as its CPRA, REF first, so the build forms the CPRA it
  was written for.
- **The sites** (`SITES`): SNVs on chromosomes 1, 2 and X; a multi-allelic site, three ALTs
  at one position (`MULTI_ALLELIC_POS`); insertions whose CPRAs are `LONG_CPRA_LENGTHS`
  bytes long, either side of the CPRA sidecar's 24-byte key and two over 100; and a
  deletion.
- **A dbSNP table** (`write_dbsnp`) naming most sites: one rsid naming two ALTs of the
  multi-allelic site, sites dbSNP does not hold (no rsid), a CPRA dbSNP gives two rsids (a
  dispute: the lower is chosen), and merged rsids whose current rsid a release holds (the
  alias index, a two-step chain among them).
- **The Analyses** (`ANALYSES`): `a` and `b` on GRCh38, whose null Z share a correlation
  (an interior Rho), `b` missing some cells; `c` on hg19, lifted by UCSC's chain
  (`committed_chain`), so its rows' `source_cpra` is the hg19 locus (state 2); and, in the
  Hybrid only, `d`, observed only off its Dense Component's panel (an Overflow-only
  Analysis).
- **An LD panel** (`write_panel`) keyed on read: blocks over the sites and panel-only sites
  between them, which Reference Completion imputes (`source_cpra` state 0).

Every value is a formula of a site's index, never a random draw, so the same inputs are
written on every run and every machine.
"""

from __future__ import annotations

import bz2
import gzip
import json
import math
import shutil
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np

#: The contigs that hold sites, and the length each is written at.
CONTIGS = {"1": 1_400_000, "2": 1_200_000, "X": 1_200_000}
#: Every other primary contig the genome holds, each as a stub.
STUB_CONTIGS = (*(str(n) for n in range(3, 23)), "Y", "MT")
#: The background: GRCh38 position ``p`` of a site contig holds ``BACKGROUND[(p - 1) % 4]``.
BACKGROUND = "TGCA"
#: dbSNP's accession of each contig the table names.
ACCESSION = {"1": "NC_000001.11", "2": "NC_000002.12", "X": "NC_000023.11"}

#: Where each contig's sites start, and the step between them: 1,001 bp, so successive
#: sites cycle through the background's four bases.
FIRST_POS = 1_000_001
STEP = 1_001
#: How many SNV sites each contig holds.
N_SNVS = {"1": 160, "2": 40, "X": 40}

#: The CPRA lengths, in bytes, of the insertions: either side of the CPRA sidecar's 24-byte
#: key and of the 0.2 series' 32-byte slot (`ogquery.digests.PROBED_ALID_LENGTHS`), and two
#: over 100.
LONG_CPRA_LENGTHS = (23, 24, 25, 32, 33, 101, 160)
#: The chromosome-1 site index each insertion sits beside (half a step after it).
LONG_CPRA_AFTER = (12, 30, 51, 77, 98, 121, 143)

#: The multi-allelic site: three ALTs at one position, half a step after this chr1 site.
MULTI_ALLELIC_AFTER = 60
#: The deletion, half a step after this chr1 site.
DELETION_AFTER = 90


def ref_at(chrom: str, pos: int) -> str:
    """The genome's base at 1-based ``pos`` of a site contig."""
    assert chrom in CONTIGS, chrom
    return BACKGROUND[(pos - 1) % 4]


def other_base(ref: str, k: int = 0) -> str:
    """The ``k``-th base that is not ``ref``, in ``ACGT`` order."""
    return [b for b in "ACGT" if b != ref][k % 3]


@dataclass(frozen=True)
class Site:
    """A variant of the world, spelt as its CPRA: REF first, signed for ALT."""

    chrom: str
    pos: int
    ref: str
    alt: str
    #: The site's index in `SITES`; the statistics are formulas of it.
    index: int

    @property
    def cpra(self) -> str:
        return f"{self.chrom}:{self.pos}:{self.ref}:{self.alt}"


def _insertion(chrom: str, pos: int, length: int) -> tuple[str, str]:
    """REF and ALT of an insertion at ``pos`` whose CPRA is ``length`` bytes. Its inserted
    bases never end in REF's base, so it cannot be left-aligned past ``pos``."""
    ref = ref_at(chrom, pos)
    head = len(f"{chrom}:{pos}:{ref}:{ref}")
    inserted = ("GATC" * 64)[: length - head]
    if inserted[-1] == ref:
        inserted = inserted[:-1] + other_base(ref)
    assert inserted, (chrom, pos, length)
    return ref, ref + inserted


def _sites() -> tuple[Site, ...]:
    spelt: list[tuple[str, int, str, str]] = []
    for chrom, n in N_SNVS.items():
        for i in range(n):
            pos = FIRST_POS + i * STEP
            ref = ref_at(chrom, pos)
            spelt.append((chrom, pos, ref, other_base(ref, i)))
    half = STEP // 2
    for after, length in zip(LONG_CPRA_AFTER, LONG_CPRA_LENGTHS, strict=True):
        pos = FIRST_POS + after * STEP + half
        spelt.append(("1", pos, *_insertion("1", pos, length)))
    multi = FIRST_POS + MULTI_ALLELIC_AFTER * STEP + half
    ref = ref_at("1", multi)
    spelt += [("1", multi, ref, other_base(ref, k)) for k in range(3)]
    deletion = FIRST_POS + DELETION_AFTER * STEP + half
    # Three bases deleted after the anchor: the background's period is four, so the last
    # deleted base differs from the anchor and the deletion cannot be left-aligned.
    ref = "".join(ref_at("1", deletion + k) for k in range(4))
    spelt.append(("1", deletion, ref, ref[0]))
    order = {c: k for k, c in enumerate(CONTIGS)}
    spelt.sort(key=lambda s: (order[s[0]], s[1], s[2], s[3]))
    return tuple(Site(c, p, r, a, k) for k, (c, p, r, a) in enumerate(spelt))


SITES = _sites()


# ── the Analyses ────────────────────────────────────────────────────────────────────

#: Each Analysis's sample size.
SAMPLE_SIZE = 10_000
#: The sites with a signal, by Analysis: their Z, so each Top-Hit tier holds rows.
SIGNALS = {
    "a": {20: 9.0, 21: -7.5, 70: 6.2, 150: -5.0, 200: 4.2},
    "b": {20: 8.0, 110: -6.4, 205: 5.2, 230: 4.0},
    "c": {40: 7.0},
    "d": {},
    "e": {},
}
#: How far hg19 sits behind GRCh38 over chromosome 1's sites, by UCSC's chain (one block
#: spans them): an hg19 row at ``p`` lifts to ``p + LIFT_OFFSET``, so a lifted row's
#: `source_cpra` names another position.
LIFT_OFFSET = 64_620


def _is_snv(site: Site) -> bool:
    return len(site.ref) == len(site.alt) == 1


def _snv_number(site: Site) -> int:
    """A SNV's place among its contig's SNVs (`N_SNVS`)."""
    return (site.pos - FIRST_POS) // STEP


#: Chromosome-1 SNVs only `c` observes: their row is its lifted one alone (state 2).
C_ONLY = frozenset(
    s.index for s in SITES if s.chrom == "1" and _is_snv(s) and _snv_number(s) % 17 == 3
)
#: SNVs only `d` observes: off the Hybrid's panel, so `d` is Overflow-only there.
D_ONLY = frozenset(
    s.index for s in SITES if s.chrom == "2" and _is_snv(s) and _snv_number(s) % 4 == 1
)
#: SNVs no built Analysis observes: the Hybrid's Variant Reference holds them (an
#: extraction of `e`, which no release builds), so its rows there have no `source_cpra`.
E_ONLY = frozenset(
    s.index for s in SITES if s.chrom == "X" and _is_snv(s) and _snv_number(s) % 10 == 7
)


def _observes(analysis: str, site: Site) -> bool:
    k = site.index
    if analysis == "d":
        return k in D_ONLY
    if analysis == "e":
        return k in E_ONLY
    if k in D_ONLY or k in E_ONLY:
        return False
    if analysis == "c":
        return site.chrom == "1" and _is_snv(site) and (k in C_ONLY or _snv_number(site) % 5 == 0)
    if k in C_ONLY:
        return False
    if analysis == "b":
        # Missing cells: `b` leaves every seventh site and two of the long insertions out.
        return k % 7 != 3 and not (not _is_snv(site) and k % 2)
    return True


def z_of(analysis: str, site: Site) -> float:
    """The Z an Analysis observes at a site: a signal, or a null whose `a` and `b` share
    a correlation, so their Rho is interior."""
    k = site.index
    if k in SIGNALS[analysis]:
        return SIGNALS[analysis][k]
    shared = 1.4 * math.sin(1.7 * k + 0.3)
    own = 1.2 * math.sin(2.9 * k + {"a": 1.1, "b": 0.2, "c": 2.3, "d": 0.7, "e": 1.9}[analysis])
    return round(shared + own, 4)


def se_of(site: Site) -> float:
    return round(0.02 + 0.005 * (site.index % 7), 4)


def eaf_of(site: Site) -> float:
    return round(0.05 + 0.9 * ((site.index * 37) % 89) / 88, 4)


#: A source row: (chromosome, position, REF, ALT, beta, SE, EAF), on the source's assembly.
Row = tuple[str, int, str, str, float, float, float]


def rows_of(analysis: str) -> list[Row]:
    """An Analysis's rows, each signed for ALT, on its source's assembly: `c`'s on hg19."""
    out = []
    for site in SITES:
        if not _observes(analysis, site):
            continue
        se = se_of(site)
        beta = float(f"{z_of(analysis, site) * se:.6g}")
        pos = site.pos - LIFT_OFFSET if analysis == "c" else site.pos
        out.append((site.chrom, pos, site.ref, site.alt, beta, se, eaf_of(site)))
    return out


#: The Analyses each layout builds, and the source assembly of each.
ANALYSES = {"a": "hg38", "b": "hg38", "c": "hg19"}
#: The Hybrid's Analysis observed only off its Dense Component's panel.
OVERFLOW_ONLY = "d"
HYBRID_ANALYSES = {**ANALYSES, OVERFLOW_ONLY: "hg38"}


# ── the genome, the chain and dbSNP ─────────────────────────────────────────────────


def write_genome(path: Path) -> Path:
    """The Byte Genome: each site contig a repeat of `BACKGROUND`, every other a stub."""
    from ogquery.genome import write_byte_genome

    contigs = [
        (chrom, [(BACKGROUND * (n // 4 + 1))[:n]]) for chrom, n in CONTIGS.items()
    ] + [(chrom, ["ACGT"]) for chrom in STUB_CONTIGS]
    order = {c: k for k, c in enumerate((*[str(n) for n in range(1, 23)], "X", "Y", "MT"))}
    contigs.sort(key=lambda c: order[c[0]])
    return write_byte_genome(
        path, contigs, assembly="GRCh38",
        provenance={"source": {"path": "tests/cpra_contract_world.py"}},
    )


#: The committed UCSC chains (`tests/data/liftover/README.md`).
CHAINS = Path(__file__).resolve().parent / "data" / "liftover"


@contextmanager
def committed_chain() -> Iterator[None]:
    """pyliftover's built-in hg19 -> hg38 lift reads the committed UCSC chain
    (`tests/data/liftover/`), as it does in the test suite (`conftest`), never
    `~/.pyliftover` or the web: every layout lifts `c` with it, `build-hybrid` taking no
    chain of its own."""
    import pyliftover.liftover
    from pyliftover.chainfile import open_liftover_chain_file

    chains = CHAINS
    original = pyliftover.liftover.open_liftover_chain_file

    def committed(from_db: str, to_db: str, **_where: object) -> object:
        return open_liftover_chain_file(
            from_db, to_db, search_dir=str(chains), cache_dir=None, use_web=False,
            write_cache=False,
        )

    pyliftover.liftover.open_liftover_chain_file = committed
    try:
        yield
    finally:
        pyliftover.liftover.open_liftover_chain_file = original


#: The rsid each named SNV has: ``SNV_RSID_BASE`` plus its site index.
SNV_RSID_BASE = 10_000
def _unnamed(site: Site) -> bool:
    """An SNV dbSNP does not hold: every ninth, from the fifth. It has no rsid."""
    return _is_snv(site) and site.index % 9 == 4


#: The multi-allelic site's rsid, which dbSNP gives its first two ALTs; the third has none.
MULTI_ALLELIC_RSID = 5_000
#: The insertions dbSNP names, by their CPRA length, and the rsid each is named by.
INSERTION_RSIDS = {24: 20_024, 33: 20_033, 160: 20_160}
#: The two current rsids dbSNP gives one CPRA (`DISPUTED`): the lower names it.
DISPUTED_RSIDS = (30_001, 30_002)


def _first_named(chrom: str, n: int) -> Site:
    """The ``n``-th named SNV of ``chrom`` that every built Analysis's release holds."""
    named = [
        s for s in SITES
        if s.chrom == chrom and _is_snv(s) and not _unnamed(s)
        and s.index not in C_ONLY | D_ONLY | E_ONLY and s.pos != _multi_pos()
    ]
    return named[n]


def _multi_pos() -> int:
    return FIRST_POS + MULTI_ALLELIC_AFTER * STEP + STEP // 2


#: The SNV dbSNP gives `DISPUTED_RSIDS`, and the SNVs the merged rsids point at.
DISPUTED = _first_named("1", 7)
MERGE_TARGETS = (_first_named("1", 25), _first_named("2", 3))
#: dbSNP's merges, merged -> current: each current rsid is a held SNV's.
MERGES = {
    90_001: SNV_RSID_BASE + MERGE_TARGETS[0].index,
    90_003: SNV_RSID_BASE + MERGE_TARGETS[1].index,
}
#: rs90002 was merged into rs90003, itself merged: the table follows the chain to its end,
#: so the alias index holds rs90002 -> rs90003's current rsid.
MERGED_CHAIN = (90_002, 90_003)


def aliases() -> dict[str, str]:
    """Each merged rsid the alias index holds, and the current rsid it answers."""
    held = {f"rs{merged}": f"rs{current}" for merged, current in MERGES.items()}
    return {**held, f"rs{MERGED_CHAIN[0]}": held[f"rs{MERGED_CHAIN[1]}"]}


def rsids_of(site: Site) -> tuple[int, ...]:
    """The rsids dbSNP's VCF gives a site's CPRA (two at the dispute)."""
    if site.pos == _multi_pos():
        alts = sorted(s.alt for s in SITES if s.pos == site.pos and s.chrom == site.chrom)
        return (MULTI_ALLELIC_RSID,) if site.alt in alts[:2] else ()
    if not _is_snv(site):
        return (INSERTION_RSIDS[len(site.cpra)],) if len(site.cpra) in INSERTION_RSIDS else ()
    if site == DISPUTED:
        return DISPUTED_RSIDS
    return () if _unnamed(site) else (SNV_RSID_BASE + site.index,)


def write_dbsnp(directory: Path, genome: Path) -> Path:
    """dbSNP's VCF and merged records for the world, and the table derived from them."""
    import pysam

    from opengwasdb.variants.dbsnp import derive_dbsnp_rsids

    directory.mkdir(parents=True)
    records: list[tuple[str, int, int, str, str]] = []
    multi = [s for s in SITES if s.pos == _multi_pos()]
    for site in SITES:
        if site.pos == _multi_pos():
            continue
        for rsid in rsids_of(site):
            records.append((ACCESSION[site.chrom], site.pos, rsid, site.ref, site.alt))
    named = [s.alt for s in multi if rsids_of(s)]
    records.append(
        (ACCESSION["1"], _multi_pos(), MULTI_ALLELIC_RSID, multi[0].ref, ",".join(named))
    )
    records.sort(key=lambda r: (r[0], r[1], r[2]))
    vcf = directory / "dbsnp.vcf"
    vcf.write_text(
        "##fileformat=VCFv4.2\n##dbSNP_BUILD_ID=157\n##reference=GRCh38.p14\n"
        '##INFO=<ID=dbSNPBuildID,Number=1,Type=Integer,Description="First build">\n'
        + "".join(f"##contig=<ID={a}>\n" for a in sorted(ACCESSION.values()))
        + "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        + "".join(
            f"{acc}\t{pos}\trs{rsid}\t{ref}\t{alt}\t.\t.\tdbSNPBuildID=157\n"
            for acc, pos, rsid, ref, alt in records
        ),
        encoding="utf-8",
    )
    zipped = Path(pysam.tabix_index(str(vcf), preset="vcf"))
    merges = {**MERGES, MERGED_CHAIN[0]: MERGED_CHAIN[1]}
    links = [
        {"refsnp_id": str(merged), "merged_snapshot_data": {"merged_into": [str(current)]}}
        for merged, current in sorted(merges.items())
    ]
    merged_json = directory / "merged.json.bz2"
    merged_json.write_bytes(
        bz2.compress("".join(json.dumps(link) + "\n" for link in links).encode())
    )
    output = directory / "table"
    derive_dbsnp_rsids(
        zipped, merged_json, genome, output,
        command="store-reader-contract", version="store-reader-contract", commit="", workers=1,
    )
    return output


# ── the sources ─────────────────────────────────────────────────────────────────────

def write_vcf(path: Path, rows: Iterable[Row]) -> Path:
    """A GWAS-VCF of ``rows`` (`pass2_fixtures.write_vcf`): it declares REF, so an indel
    forms its CPRA."""
    from pass2_fixtures import write_vcf as write_gwas_vcf

    return write_gwas_vcf(path, list(rows))


_VCF_MANIFEST_HEADER = (
    "trait_id\tfile_path\ttrait_name\tn\tstored_effect_scale\toriginal_sd_method"
    "\tsource_reader_capability\tsource_assembly\n"
)


def write_vcf_manifest(directory: Path, analyses: dict[str, str], name: str) -> Path:
    """A manifest of one GWAS-VCF per Analysis of ``analyses`` (id -> assembly)."""
    lines = [_VCF_MANIFEST_HEADER]
    for analysis, assembly in analyses.items():
        source = directory / f"{analysis}.vcf"
        if not source.exists():
            write_vcf(source, rows_of(analysis))
        lines.append(
            f"{analysis}\t{source}\t{analysis}\t{SAMPLE_SIZE}\tsd\tdeclared_standardised"
            f"\topengwasdb.gwas-vcf\t{assembly}\n"
        )
    manifest = directory / f"{name}.tsv"
    manifest.write_text("".join(lines), encoding="utf-8")
    return manifest


_SSF_HEADER = (
    "chromosome\tbase_pair_location\tother_allele\teffect_allele\tbeta\tstandard_error"
    "\teffect_allele_frequency\thm_code\n"
)


def write_ssf(path: Path, rows: Iterable[Row]) -> Path:
    """A harmonised GWAS-SSF of ``rows``: `hm_code` 10 declares the other allele REF."""
    with gzip.GzipFile(path, "wb", mtime=0) as fh:
        fh.write((_SSF_HEADER + "".join(
            f"{c}\t{p}\t{r}\t{a}\t{b}\t{s}\t{f}\t10\n" for c, p, r, a, b, s, f in rows
        )).encode())
    return path


def ragged_regions(path: Path) -> Path:
    """The regions every Ragged Analysis retains: each contig's sites, inside completion's
    1 Mb cap (`completion.block.REGION_CAP_BP`)."""
    from region_tables import write_region_table

    rows = []
    for analysis in ANALYSES:
        for chrom in CONTIGS:
            held = [s.pos for s in SITES if s.chrom == chrom]
            rows.append((analysis, "significant_trans", chrom, min(held), max(held)))
    return write_region_table(path, rows)


def write_ssf_manifest(directory: Path) -> Path:
    """The Ragged manifest: one harmonised GWAS-SSF per Analysis, under ``directory``."""
    lines = [
        "analysis_index\tanalysis_id\tfiltered_file\tsource_genome_build\tstored_effect_scale"
        "\toriginal_sd_method\tsample_size_kind\tsample_size\n"
    ]
    for index, (analysis, assembly) in enumerate(ANALYSES.items()):
        write_ssf(directory / f"{analysis}.tsv.gz", rows_of(analysis))
        lines.append(
            f"{index}\t{analysis}\t{analysis}.tsv.gz\t{assembly}\tsd\tdeclared_standardised"
            f"\ttotal\t{SAMPLE_SIZE}\n"
        )
    manifest = directory / "analyses.tsv"
    manifest.write_text("".join(lines), encoding="utf-8")
    return manifest


# ── the panel ───────────────────────────────────────────────────────────────────────

#: Panel-only sites, a quarter step after every third SNV of each contig: Reference
#: Completion imputes them, rows no source observed.
PANEL_ONLY_EVERY = 3
#: The panel's correlation between neighbouring rows of a block, and its sample count.
PANEL_AR = 0.8
PANEL_N = 1_000
#: How many SNVs a block spans.
BLOCK_SNVS = 40


@dataclass(frozen=True)
class PanelRow:
    chrom: str
    pos: int
    ref: str
    alt: str
    eaf: float


def panel_rows(chrom: str) -> list[PanelRow]:
    """A contig's panel: its SNVs but `D_ONLY`'s, which stay off it so that `d` is still
    Overflow-only once the Hybrid is completed, and the panel-only sites, in position
    order. EAF is ALT's."""
    rows = []
    for site in SITES:
        if site.chrom != chrom or not _is_snv(site) or site.pos == _multi_pos():
            continue
        if site.index in D_ONLY:
            continue
        rows.append(PanelRow(chrom, site.pos, site.ref, site.alt, eaf_of(site)))
        if _snv_number(site) % PANEL_ONLY_EVERY == 0:
            pos = site.pos + STEP // 4
            ref = ref_at(chrom, pos)
            rows.append(PanelRow(chrom, pos, ref, other_base(ref, 1), round(0.1 + 0.8 * (
                (site.index * 13) % 17) / 16, 4)))
    return rows


def write_panel(root: Path, ancestry: str = "EUR") -> Path:
    """A panel keyed on read (`completion.ld_panel`): each contig's rows in blocks of
    `BLOCK_SNVS` SNVs, each block an AR(1) LD of `PANEL_AR` between neighbours, its
    eigendecomposition, and its sample count."""
    for chrom in CONTIGS:
        rows = panel_rows(chrom)
        block_dir = root / ancestry / chrom
        block_dir.mkdir(parents=True)
        for start in range(0, len(rows), BLOCK_SNVS):
            block = rows[start : start + BLOCK_SNVS]
            name = f"{block[0].pos}-{block[-1].pos}"
            lines = ["CHR\tSNP\tOA\tEA\tEAF\tBP\tREF"]
            lines += [
                f"{r.chrom}\t{r.chrom}:{r.pos}:{r.ref}:{r.alt}\t{r.ref}\t{r.alt}\t{r.eaf}"
                f"\t{r.pos}\t" for r in block
            ]
            (block_dir / f"{name}.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
            n = len(block)
            ld = PANEL_AR ** np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
            values, vectors = np.linalg.eigh(ld)
            np.savez_compressed(
                block_dir / f"{name}.ldeig", values=values[::-1], vectors=vectors[:, ::-1]
            )
            (block_dir / f"{name}.provenance.json").write_text(
                json.dumps({"n_individuals": PANEL_N}), encoding="utf-8"
            )
    return root


# ── the releases ────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Inputs:
    """What every release is built from, under one root."""

    root: Path
    genome: Path
    dbsnp: Path
    #: A copy of the committed chain, for the builders that take a `--chain-file`.
    chain: Path
    panel: Path


def input_paths(build_root: Path) -> tuple[Path, Path]:
    """The Byte Genome and the dbSNP table `build` wrote under ``build_root``."""
    inputs = build_root / "inputs"
    return inputs / "grch38.bytes", inputs / "dbsnp" / "table"


def write_inputs(root: Path) -> Inputs:
    root.mkdir(parents=True)
    genome = write_genome(input_paths(root.parent)[0])
    return Inputs(
        root=root,
        genome=genome,
        dbsnp=write_dbsnp(input_paths(root.parent)[1].parent, genome),
        chain=Path(shutil.copy(CHAINS / "hg19ToHg38.over.chain.gz", root)),
        panel=write_panel(root / "panel"),
    )


def _options(release_id: str) -> object:
    """The completion every completed release is made with: every fit kept, whatever its
    correlation, so the fixture's few Analyses impute."""
    from opengwasdb.completion.options import CompletionOptions

    return CompletionOptions(min_cor=0.0, release_id=release_id)


def _cli(args: Sequence[str]) -> None:
    from typer.testing import CliRunner

    from opengwasdb.cli.main import app

    result = CliRunner().invoke(app, list(args))
    assert result.exit_code == 0, (args[0], result.output, result.exception)


def _naming(inputs: Inputs) -> list[str]:
    return ["--byte-genome", str(inputs.genome), "--dbsnp", str(inputs.dbsnp)]


def build_dense(inputs: Inputs, out: Path) -> Path:
    """The Dense release: `a`, `b` and the lifted `c`, from GWAS-VCFs."""
    from opengwasdb.layouts.dense.build_vcf import build_dense_from_vcf_manifest

    sources = _fresh(out.parent / f"{out.name}.sources")
    build_dense_from_vcf_manifest(
        write_vcf_manifest(sources, ANALYSES, "manifest"), out,
        store_id="contract", release_id="dense_observed", chain_file=inputs.chain,
        byte_genome=inputs.genome, dbsnp=inputs.dbsnp, chunk_shape=(100, 2),
        admission_record=out.parent / f"{out.name}.admission",
    )
    return out


def complete_dense(inputs: Inputs, source: Path, out: Path) -> Path:
    from opengwasdb.completion.ld_panel import PanelSource
    from opengwasdb.layouts.dense.complete import complete_dense_store

    complete_dense_store(
        source, out, PanelSource(str(inputs.panel), "EUR"), _options("dense_completed"),
        byte_genome=inputs.genome, dbsnp=inputs.dbsnp,
    )
    return out


def _fresh(path: Path) -> Path:
    path.mkdir(parents=True)
    return path


def build_ragged(inputs: Inputs, out: Path) -> Path:
    """The Ragged release: `a`, `b` and the lifted `c`, from harmonised GWAS-SSFs, each
    Analysis's every site inside its regions (`ragged_regions`)."""
    sources = _fresh(out.parent / f"{out.name}.sources")
    manifest = write_ssf_manifest(sources)
    _cli([
        "build-ragged-ssf", str(manifest), str(sources), str(out),
        "--store-id", "contract", "--release-id", "ragged_observed",
        "--association-coverage", "cis_and_signals", "--allow-unverified-eaf",
        "--regions", str(ragged_regions(sources / "regions.tsv")),
        "--chain-file", str(inputs.chain),
        "--admission-record", str(out.parent / f"{out.name}.admission"), *_naming(inputs),
    ])
    return out


def complete_ragged(inputs: Inputs, source: Path, out: Path) -> Path:
    from opengwasdb.completion.ld_panel import PanelSource
    from opengwasdb.layouts.ragged.complete import complete_ragged_store

    complete_ragged_store(
        source, out, PanelSource(str(inputs.panel), "EUR"), _options("ragged_completed"),
        byte_genome=inputs.genome, dbsnp=inputs.dbsnp,
    )
    return out


def build_hybrid(inputs: Inputs, out: Path) -> Path:
    """The Hybrid release: its Dense Component's panel the Variant Reference extracted from
    `a`, `b`, `c` and `e` (whose sites no built Analysis observes), and `d`, off that panel,
    in its Ragged Overflow alone."""
    sources = _fresh(out.parent / f"{out.name}.sources")
    extraction = write_vcf_manifest(sources, {**ANALYSES, "e": "hg38"}, "extraction")
    reference = sources / "panel.variant-ref.tsv.gz"
    _cli([
        "extract-variant-reference", str(extraction), "--output-path", str(reference),
        "--chain-file", str(inputs.chain), *_naming(inputs),
    ])
    # Extraction's gzip header records when it was written; the build records the file's
    # digest, so it is rewritten without it.
    reference.write_bytes(gzip.compress(gzip.decompress(reference.read_bytes()), mtime=0))
    _cli([
        "build-hybrid", str(write_vcf_manifest(sources, HYBRID_ANALYSES, "manifest")), str(out),
        "--variant-reference", str(reference), "--store-id", "contract",
        "--release-id", "hybrid_observed", "--chunk-variants", "100",
        "--admission-record", str(out.parent / f"{out.name}.admission"), *_naming(inputs),
    ])
    return out


def complete_hybrid(inputs: Inputs, source: Path, out: Path) -> Path:
    from opengwasdb.completion.ld_panel import PanelSource
    from opengwasdb.layouts.hybrid.complete import complete_hybrid_store

    complete_hybrid_store(
        source, out, PanelSource(str(inputs.panel), "EUR"), _options("hybrid_completed"),
        byte_genome=inputs.genome, dbsnp=inputs.dbsnp,
    )
    return out


#: The layouts, each built Observed-Only and Reference-Completed.
LAYOUTS = ("dense", "ragged", "hybrid")


def build(root: Path) -> dict[str, Path]:
    """The six releases, as the builders write them, under `root`, with their inputs."""
    built: dict[str, Path] = {}
    with committed_chain():
        inputs = write_inputs(root / "inputs")
        builders = {
            "dense": (build_dense, complete_dense),
            "ragged": (build_ragged, complete_ragged),
            "hybrid": (build_hybrid, complete_hybrid),
        }
        for layout in LAYOUTS:
            make, complete = builders[layout]
            observed = make(inputs, root / f"{layout}_observed")
            built[f"{layout}_observed"] = observed
            built[f"{layout}_completed"] = complete(inputs, observed, root / f"{layout}_completed")
    return built
