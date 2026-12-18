"""A bounded, deterministic 0.4.0 Hybrid world for timing Hybrid finalisation (#591).

The OGS-00011 completion spent 34h 15m between its first Dense Top-Hit write and the
crossover log, with 1,853,664,245 Overflow observations moving onto the Dense Component.
That interval cannot be rerun to find out where the time goes, so this module writes a
small world with the same shapes, built and completed by the package's own builders:

- **A Byte Genome** whose chromosome 1 is all ``A`` from 1 to past the last site, so every
  site is the SNV ``1:<pos>:A:G``; every other primary contig is a stub. Sites lie in
  GRCh38's gap-free stretch 2,746,291-12,954,384 of chromosome 1.
- **A dbSNP table** naming the first two sites, as a CPRA build requires one.
- **Backbone sites**: on the Variant Reference only (an extraction-only source), never
  observed. They give the Dense Component rows enough for several 100,000-row shards, so
  where the crossovers fall decides how many shards a fold touches: across every row shard
  (``sparse``) or inside the first (``dense``).
- **LD blocks** of ``block_size`` sites. In each, by the site's index ``j`` in its block:
  ``j % 4`` of 0 or 1 is a **tag** (on the Variant Reference, observed in the Dense
  Component); 2 a **target** (panel only, observed by nobody, so imputed); 3 a **crossover
  site** (observed, but off the Variant Reference, so in the Overflow, and on the panel
  where the workload has crossovers). A crossover site with ``j % 8 == 7`` has panel EAF
  0.02, below every Analysis's observed MAF floor (0.1), so the Dense pass skips it.
- **One off-panel control** after each block: observed in the Overflow, on no panel.
- **Analyses** ``a00``..: Analysis ``a`` observes no tag of block ``b`` where
  ``(a + b) % 4 == 0``, so its cells there fail to impute and its crossovers land on missing
  cells. Elsewhere the block is filled only where the fit of its formula z values passes
  the completion's ``min_cor`` gate (0.7, `impute_z_block`), and the rest fail: about one
  block in five per Analysis fills, which block depending on the positions, so the
  ``sparse`` and ``dense`` worlds fill different blocks. The Dense manifest's
  ``crossover_overwritten`` and the ``completion_quality`` rows record which; the
  benchmark's probes pair each crossover with a target of the same block and Analysis, so
  a probe shows what the fold overwrote. The last Analysis is left Observed-Only by name
  (``--not-imputed``). ``a % 3 == 0`` reports a per-row N that varies (the narrow `n`
  grid), ``a % 3 == 1`` a constant N, ``a % 3 == 2`` none. Where ``(a + b) % 5 == 1`` the
  block's first crossover carries an extreme z and SE (code-range exceptions).

Every value is a formula of a site's and an Analysis's index, never a random draw.

The ``sparse`` and ``dense`` worlds differ in more than shard placement: a site's index
sets its z, EAF and N, so moving the blocks changes the values and which blocks fill. The
``no-crossover`` control leaves the crossover sites off the panel, which changes every
block's LD problem and leaves 75,264 Overflow associations against the crossover worlds'
1,536. It shows the path with no crossovers; subtracting it from a crossover world does not
isolate the crossovers' cost (#591 ruling).

`build_world` records every file it wrote, by SHA-256 (`world.json`), and reuses a world
only after reading every file again and finding each unchanged, with this module's own
source unchanged too; anything else is refused, never rebuilt over.
"""

from __future__ import annotations

import bz2
import hashlib
import json
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

CHROM = "1"
#: The first site, and the step between sites: inside 2,746,291-12,954,384, gap-free.
FIRST_POS = 2_800_001
STEP = 16
LAST_ALLOWED = 12_954_384
REF, ALT = "A", "G"
#: The Variant Reference's backbone rows are the Dense Component's shards' fill.
SHARD_ROWS = 100_000
#: The sample size each manifest row declares, and the base of a varying per-row N.
DECLARED_N = 20_000
PANEL_INDIVIDUALS = 1000
FLOOR_EAF = 0.02
NOT_IMPUTED_REASON = "left Observed-Only by name to exercise exclusions (#591)"


@dataclass(frozen=True)
class Workload:
    """One bounded world's dimensions."""

    name: str
    n_analyses: int
    backbone_rows: int
    n_blocks: int
    block_size: int
    #: "sparse": blocks across every row shard; "dense": every block inside the first.
    spread: str
    #: Whether the panel covers the crossover sites (False: the no-crossover control).
    crossovers: bool

    def __post_init__(self) -> None:
        if self.spread not in ("sparse", "dense"):
            raise ValueError(f"spread must be sparse or dense, not {self.spread!r}")
        if self.block_size % 8 or self.block_size < 8:
            raise ValueError("block_size must be a positive multiple of 8")
        if self.n_analyses < 4:
            raise ValueError("a world needs at least 4 Analyses to hold every case")
        if FIRST_POS + STEP * self.n_sites > LAST_ALLOWED:
            raise ValueError(f"{self.name}: {self.n_sites:,} sites run past GRCh38's gap")

    @property
    def n_sites(self) -> int:
        return self.backbone_rows + self.n_blocks * (self.block_size + 1)

    def record(self) -> dict[str, object]:
        return asdict(self)


#: The workloads a run times. The sparse and dense ones differ only in where their blocks
#: fall; the no-crossover control only in its panel.
WORKLOADS = {
    w.name: w
    for w in (
        Workload("sparse", 32, 540_000, 48, 192, "sparse", True),
        Workload("dense", 32, 540_000, 48, 192, "dense", True),
        Workload("no-crossover", 32, 540_000, 48, 192, "sparse", False),
        # The test's world: one shard, every case, seconds to build.
        Workload("tiny", 6, 200, 4, 16, "sparse", True),
    )
}


@dataclass(frozen=True)
class Site:
    index: int
    pos: int
    #: backbone, tag, target, crossover or control
    role: str
    block: int
    j: int

    @property
    def cpra(self) -> str:
        return f"{CHROM}:{self.pos}:{REF}:{ALT}"


def sites(w: Workload) -> list[Site]:
    """Every site in position order. Block ``b`` starts at grid slot ``starts[b]``; the
    backbone fills every other slot."""
    span = w.block_size + 1
    total = w.n_sites
    if w.spread == "sparse":
        stride = total // w.n_blocks
        starts = [b * stride + (stride - span) // 2 for b in range(w.n_blocks)]
    else:
        # Packed into the first row shard's rows: the backbone before them is short.
        head = min(w.backbone_rows, SHARD_ROWS // 4)
        starts = [head + b * span for b in range(w.n_blocks)]
    overlapping = any(b - a < span for a, b in zip(starts, starts[1:], strict=False))
    if starts[-1] + span > total or overlapping:
        raise ValueError(f"{w.name}: blocks overlap or overrun the grid")
    roles: list[tuple[str, int, int]] = [("backbone", -1, -1)] * total
    for b, start in enumerate(starts):
        for j in range(w.block_size):
            roles[start + j] = (("tag", "tag", "target", "crossover")[j % 4], b, j)
        roles[start + w.block_size] = ("control", b, w.block_size)
    return [
        Site(i, FIRST_POS + STEP * i, role, block, j)
        for i, (role, block, j) in enumerate(roles)
    ]


def panel_eaf(site: Site) -> float:
    if site.role == "crossover" and site.j % 8 == 7:
        return FLOOR_EAF
    return round(0.1 + 0.3 * ((site.index * 5) % 7) / 6, 4)


def observes(w: Workload, a: int, site: Site) -> bool:
    """Whether Analysis ``a`` observes ``site``."""
    if site.role == "tag":
        return (a + site.block) % 4 != 0
    return site.role in ("crossover", "control")


def is_extreme(a: int, site: Site) -> bool:
    """The block's first crossover, for one block in five per Analysis: z and SE outside
    every code's range, so its encodings need their exception tables."""
    return site.role == "crossover" and site.j == 3 and (a + site.block) % 5 == 1


def association(a: int, site: Site) -> tuple[float, float, float]:
    """Analysis ``a``'s ``(z, SE, EAF)`` at ``site``, ALT-signed (EA is ALT)."""
    i = site.index
    eaf = round(0.1 + 0.4 * ((i * 7 + a) % 9) / 8, 4)
    stated = sample_size(a, site)
    # The SE a standardised trait has at this N and frequency, so the build's residual SE
    # model earns its bytes, as it does on OGS-00011; the extreme cell is 20 times it.
    se = round(float(1 / np.sqrt(2 * int(stated or DECLARED_N) * eaf * (1 - eaf))), 6)
    if is_extreme(a, site):
        return 150.0, round(20 * se, 6), eaf
    z = round(((i * 31 + a * 17) % 97) / 97 * 12 - 6, 4)
    return z, se, eaf


def sample_size(a: int, site: Site) -> str | None:
    """Analysis ``a``'s FORMAT `SS` at ``site``: varying, constant or absent."""
    if a % 3 == 0:
        return str(DECLARED_N - 500 * ((site.index + a) % 7))
    if a % 3 == 1:
        return str(DECLARED_N)
    return None


def analysis_id(a: int) -> str:
    return f"a{a:02d}"


def not_imputed(w: Workload) -> dict[str, str]:
    return {analysis_id(w.n_analyses - 1): NOT_IMPUTED_REASON}


# ── writing the inputs ─────────────────────────────────────────────────────────────


_VCF_HEADER = (
    "##fileformat=VCFv4.2\n"
    '##FILTER=<ID=PASS,Description="All filters passed">\n'
    '##FORMAT=<ID=ES,Number=A,Type=Float,Description="Effect size">\n'
    '##FORMAT=<ID=SE,Number=A,Type=Float,Description="Standard error">\n'
    '##FORMAT=<ID=AF,Number=A,Type=Float,Description="Allele frequency">\n'
    '##FORMAT=<ID=SS,Number=A,Type=Float,Description="Sample size">\n'
    "##SAMPLE=<ID=STUDY1,StudyType=Continuous>\n"
    "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tSTUDY1\n"
)


def _write_vcf(path: Path, rows: list[tuple[Site, float, float, float, str | None]]) -> Path:
    lines = []
    for site, z, se, eaf, n in rows:
        fields, values = ("ES:SE:AF", f"{z * se:.6g}:{se}:{eaf}")
        if n is not None:
            fields, values = fields + ":SS", values + f":{n}"
        lines.append(f"{CHROM}\t{site.pos}\t.\t{REF}\t{ALT}\t.\tPASS\t.\t{fields}\t{values}\n")
    path.write_text(_VCF_HEADER + "".join(lines), encoding="utf-8")
    return path


_MANIFEST_HEADER = (
    "trait_id\tfile_path\ttrait_name\tn\tstored_effect_scale\toriginal_sd_method"
    "\tsource_assembly\tsample_size_column_exclusion_reason\tsample_size_scope\n"
)


def _manifest_row(name: str, path: Path) -> str:
    return (
        f"{name}\t{path}\t{name}\t{DECLARED_N}\tsd\tdeclared_standardised"
        "\thg38\t\tanalysis_level\n"
    )


def write_genome(path: Path, last_pos: int) -> Path:
    from ogquery.genome import write_byte_genome

    others = [*map(str, range(2, 23)), "X", "Y", "MT"]
    return Path(write_byte_genome(
        path,
        [(CHROM, [REF * (last_pos + 1000)]), *((name, ["ACGT"]) for name in others)],
        assembly="GRCh38",
        provenance={"fixture": "benchmarks/_hybrid_world.py (#591)"},
    ))


def write_dbsnp(directory: Path, genome: Path, named: list[Site]) -> Path:
    import pysam

    from opengwasdb.variants.dbsnp import derive_dbsnp_rsids

    directory.mkdir(parents=True, exist_ok=True)
    vcf = directory / "dbsnp.vcf"
    vcf.write_text(
        "##fileformat=VCFv4.2\n##dbSNP_BUILD_ID=157\n##reference=GRCh38.p14\n"
        '##INFO=<ID=dbSNPBuildID,Number=1,Type=Integer,Description="First build">\n'
        "##contig=<ID=NC_000001.11>\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        + "".join(
            f"NC_000001.11\t{s.pos}\trs{k + 1}\t{REF}\t{ALT}\t.\t.\tdbSNPBuildID=157\n"
            for k, s in enumerate(named)
        ),
        encoding="utf-8",
    )
    zipped = Path(pysam.tabix_index(str(vcf), preset="vcf", force=True))
    merged = directory / "merged.json.bz2"
    link = {"refsnp_id": "900", "merged_snapshot_data": {"merged_into": ["1"]}}
    merged.write_bytes(bz2.compress((json.dumps(link) + "\n").encode()))
    output = directory / "table"
    derive_dbsnp_rsids(
        zipped, merged, genome, output, command="benchmark", version="benchmark",
        commit="benchmark", workers=1,
    )
    return output


def _block_ld(n: int) -> tuple[np.ndarray, np.ndarray]:
    """An AR(1) correlation of ``n`` sites (rho 0.9), as eigenvalues descending."""
    idx = np.arange(n)
    ld = 0.9 ** np.abs(idx[:, None] - idx[None, :])
    values, vectors = np.linalg.eigh(ld)
    return values[::-1], vectors[:, ::-1]


def write_panel(root: Path, w: Workload, all_sites: list[Site]) -> Path:
    """A panel keyed on read: one block per world block, over its tags and targets, and
    its crossover sites where the workload has crossovers."""
    by_block: dict[int, list[Site]] = {}
    for site in all_sites:
        on_panel = site.role in ("tag", "target") or (site.role == "crossover" and w.crossovers)
        if on_panel:
            by_block.setdefault(site.block, []).append(site)
    block_dir = root / "EUR" / CHROM
    block_dir.mkdir(parents=True, exist_ok=True)
    for members in by_block.values():
        name = f"{members[0].pos}-{members[-1].pos}"
        lines = ["CHR\tSNP\tOA\tEA\tEAF\tBP\tREF"]
        lines += [
            f"{CHROM}\t{s.cpra}\t{REF}\t{ALT}\t{panel_eaf(s)}\t{s.pos}\t" for s in members
        ]
        (block_dir / f"{name}.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
        values, vectors = _block_ld(len(members))
        np.savez_compressed(block_dir / f"{name}.ldeig", values=values, vectors=vectors)
        (block_dir / f"{name}.provenance.json").write_text(
            json.dumps({"n_individuals": PANEL_INDIVIDUALS}), encoding="utf-8"
        )
    return root


@dataclass(frozen=True)
class World:
    root: Path
    workload: Workload
    genome: Path
    dbsnp: Path
    source: Path
    panel: Path


def build_world(root: Path, w: Workload, *, n_workers: int = 1) -> World:
    """Write ``w``'s inputs under ``root`` and build its Observed-Only Hybrid source with
    the package's own extraction and Hybrid builder. Reused where ``root`` holds one."""
    from typer.testing import CliRunner

    from opengwasdb.cli.main import app
    from opengwasdb.layouts.hybrid.build import build_hybrid_from_vcf_manifest

    all_sites = sites(w)
    genome_path = root / "grch38.bytes"
    source = root / "source.opengwasdb"
    world = World(
        root, w, genome_path, root / "dbsnp" / "table", source, root / "panel"
    )
    done = root / "world.json"
    if done.exists():
        verify_world(root, w)
        return world
    if root.exists() and any(root.iterdir()):
        raise SystemExit(f"{root} holds files but no world.json: not a world to reuse or overwrite")
    root.mkdir(parents=True, exist_ok=True)
    genome = write_genome(genome_path, all_sites[-1].pos)
    dbsnp = write_dbsnp(root / "dbsnp", genome, all_sites[:2])
    write_panel(world.panel, w, all_sites)

    on_reference = [s for s in all_sites if s.role in ("backbone", "tag")]
    reference_vcf = _write_vcf(
        root / "reference.vcf",
        [(s, 1.0, 0.1, 0.3, None) for s in on_reference],
    )
    extraction = root / "extract.tsv"
    extraction.write_text(_MANIFEST_HEADER + _manifest_row("reference", reference_vcf))
    reference = root / "world.variant-ref.tsv.gz"
    extracted = CliRunner().invoke(app, [
        "extract-variant-reference", str(extraction), "--output-path", str(reference),
        "--byte-genome", str(genome), "--dbsnp", str(dbsnp),
    ])
    if extracted.exit_code != 0:
        raise RuntimeError(f"extraction failed: {extracted.output}") from extracted.exception
    stamp_frozen_variant_reference(reference, w.name)

    rows = []
    for a in range(w.n_analyses):
        held = [
            (s, *association(a, s), sample_size(a, s)) for s in all_sites if observes(w, a, s)
        ]
        rows.append(_manifest_row(analysis_id(a), _write_vcf(root / f"{analysis_id(a)}.vcf", held)))
    manifest = root / "build.tsv"
    manifest.write_text(_MANIFEST_HEADER + "".join(rows), encoding="utf-8")
    build_hybrid_from_vcf_manifest(
        manifest, source, variant_reference=reference, byte_genome=genome, dbsnp=dbsnp,
        store_id="OGS-BENCH-591", release_id=w.name, n_workers=n_workers, overwrite=True,
    )
    done.write_text(json.dumps(_world_record(root, w), indent=1, sort_keys=True))
    return world


#: Each #591 frozen world's variant reference: its two gzip members' header mtimes and
#: the file's SHA-256, the digest each frozen manifest records as
#: `build_inputs.variant_reference_sha256` (docs/benchmark-output/
#: opengwasdb_591_hybrid_finalisation_baseline.json). `extract-variant-reference` stamps
#: each member's 4-byte MTIME with the wall clock, so a fresh world's file can differ
#: from the frozen one only in those two fields, eight bytes; four of them changed in the
#: observed replay (https://github.com/opengwas/opengwasdb/issues/592#issuecomment-7824993953).
FROZEN_VARIANT_REFERENCE: dict[str, tuple[tuple[int, int], str]] = {
    "sparse": ((1797536984, 1797536982),
               "162380a4cf3cc3d8c08f728afc487ea3b96d21eea8ccaad641196d535bbc95c2"),
    "dense": ((1797538175, 1797538174),
              "959a05e6e1c8b37e831fe43104e0b9f256a031c88de656b6cf0acabd6f72e411"),
    "no-crossover": ((1797539335, 1797539333),
                     "b6d3684d37e0cbae6736a7e1f2f7c8da15a88c2cf01021f28d7a4c6287c6f819"),
}
#: The frozen worlds' members by name, in order: the extractor's header member, named for
#: the output, then its one window's member; each header flags its name (FNAME) alone.
_MEMBER_NAMES = (b"world.variant-ref.tsv", b"member.000000.tsv")
_FNAME = 0x08


def _gzip_members(raw: bytes) -> list[int]:
    """The offset of each gzip member of ``raw``, each read through: a header of the
    extractor's form (deflate, FNAME alone, the name of `_MEMBER_NAMES` in its place), a
    deflate stream and a trailer whose CRC-32 and length are its data's. Anything else
    stops generation."""
    offsets, at = [], 0
    while at < len(raw):
        name = _MEMBER_NAMES[min(len(offsets), len(_MEMBER_NAMES) - 1)]
        name_end = at + 10 + len(name)
        if (raw[at:at + 4] != bytes([0x1F, 0x8B, 0x08, _FNAME])
                or raw[at + 10:name_end + 1] != name + b"\0"):
            raise SystemExit(f"the variant reference's member at byte {at} has another "
                             f"header than the extractor writes (named {name.decode()})")
        stream = zlib.decompressobj(-zlib.MAX_WBITS)
        data = stream.decompress(raw[name_end + 1:])
        trailer = stream.unused_data[:8]
        if not stream.eof or len(trailer) != 8 or trailer != (
                zlib.crc32(data).to_bytes(4, "little")
                + (len(data) % 2**32).to_bytes(4, "little")):
            raise SystemExit(f"the variant reference's member at byte {at} is not whole")
        offsets.append(at)
        at = len(raw) - len(stream.unused_data) + 8
    return offsets


def stamp_frozen_variant_reference(path: Path, workload: str) -> None:
    """Give a frozen world's freshly extracted variant reference the frozen members'
    mtimes, at generation only, so a fresh world reproduces the frozen one byte for byte
    (#592): refused, the file left as it was, unless it is two members of the extractor's
    form and, so stamped, the frozen file byte for byte. A world the baseline does not
    hold is left alone; the extractor itself is unchanged."""
    held = FROZEN_VARIANT_REFERENCE.get(workload)
    if held is None:
        return
    mtimes, sha256 = held
    raw = path.read_bytes()
    members = _gzip_members(raw)
    if len(members) != len(mtimes):
        raise SystemExit(f"{path}: {len(members)} gzip member(s), not the frozen world's "
                         f"{len(mtimes)} gzip members")
    stamped = bytearray(raw)
    for at, mtime in zip(members, mtimes, strict=True):
        stamped[at + 4:at + 8] = mtime.to_bytes(4, "little")
    found = hashlib.sha256(stamped).hexdigest()
    if found != sha256:
        raise SystemExit(f"{path}: stamped with the frozen mtimes it has SHA-256 {found}, "
                         f"not the frozen {workload} world's {sha256}: more than the "
                         "mtimes changed")
    path.write_bytes(bytes(stamped))


#: The files that are the world's inputs, as the generator wrote them: their digest is the
#: same wherever and whenever the world is built. The manifests name absolute paths, and
#: the dbSNP table and the source are what the package's own builders made of the inputs.
_INPUTS = ("grch38.bytes", "reference.vcf", "a*.vcf", "panel/**/*")


def _files(root: Path) -> dict[str, tuple[int, str]]:
    from opengwasdb.model.digests import compute_file_sha256

    return {
        path.relative_to(root).as_posix(): (path.stat().st_size, compute_file_sha256(path))
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name != "world.json"
    }


def _inputs(files: dict[str, tuple[int, str]], root: Path) -> list[str]:
    chosen = {p.relative_to(root).as_posix() for g in _INPUTS for p in root.glob(g)}
    return sorted(name for name in files if name in chosen)


def _world_record(root: Path, w: Workload) -> dict[str, object]:
    from opengwasdb.model.digests import compute_file_sha256, files_sha256

    files = _files(root)
    inputs = _inputs(files, root)
    return {
        "workload": w.record(),
        "generator_sha256": compute_file_sha256(Path(__file__)),
        "inputs_sha256": files_sha256((n, files[n][0], files[n][1]) for n in inputs),
        "n_inputs": len(inputs),
        "files": {name: list(entry) for name, entry in files.items()},
    }


def verify_world(root: Path, w: Workload) -> dict[str, object]:
    """``root``'s world record, after reading every file again: refused unless the
    workload, this generator's source and every file's size and digest are as recorded."""
    recorded = json.loads((root / "world.json").read_text())
    found = _world_record(root, w)
    for key in ("workload", "generator_sha256", "files"):
        if recorded.get(key) != found[key]:
            raise SystemExit(
                f"{root}: the world's {key} differs from its world.json; build it again "
                "under a fresh --work"
            )
    return found
