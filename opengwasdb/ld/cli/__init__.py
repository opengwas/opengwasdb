"""The `opengwasdb ld` commands: `build`, `import`, `validate`, `info`, `derive-partners`, `panel`,
`panel-join`, `panukb-panel`, `convert` and `mt-calls` (layer 3).

A thin shell over the public functions, so a job and a person run exactly what a caller of the
package runs: `build` (ogld#5), `validate` and `info` (ogld#4), `derive-partners` (ogld#69), and
`convert` and `mt-calls`, Y and MT to filesets of complete variants (#519, ADR 0109).
Exit status: 0 done, 1 the store breaks a rule, 2 a refusal: a `Refusal`, an `InputError`, a
`VariantNormalisationError`, a `GenotypeExtraMissing` (a build that needs pgenlib without the
`genotype` extra, which `opengwasdb[ld-build]` installs), a `ToolFailed` (plink2 exited non-zero,
or kept other variants than the Y or MT rule did) or an environment variable under an old
name, printed as
`opengwasdb ld <command>: <problem>`. A command line the parser refuses also exits 2, but prints
Click's own `Usage: … Error: …`. Any other exception is a fault inside `opengwasdb.ld` and
propagates with its traceback.

An option left out takes the default `BuildInputs`, `ImportInputs` and the functions declare, so
no default is written twice: an option the command line did not set is None here and is not
passed on (`_given`).
"""

from __future__ import annotations

import functools
import json
import os
import shutil
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

import typer
from ogquery.ld.format import InputError, Refusal
from ogquery.opening import GenotypeExtraMissing

from opengwasdb.ld import env
from opengwasdb.ld.build import BuildInputs, build, build_genotypes, haploid, mt_calls
from opengwasdb.ld.build.conversion import Plink2, ToolFailed
from opengwasdb.ld.build.importing.policy import DISPLACED_CAP, FAR_TARGET_BP
from opengwasdb.ld.format import FAR_BP, NEAR_BP
from opengwasdb.ld.query import open as open_store
from opengwasdb.ld.query.validation import validate_at
from opengwasdb.ld.store import Finding
from opengwasdb.ld.store.assembly import derive_partners
from opengwasdb.store_reader.identity import VariantNormalisationError

if TYPE_CHECKING:
    from opengwasdb.ld.build.cpra_panel import BlockSpan, GeneratedPanel, LdSource, Part
    from opengwasdb.ld.build.panel_join import PanelInput
    from opengwasdb.ld.format.cpra_panel import RegionsRecord

ld_app = typer.Typer(
    name="ld",
    help="Build, validate and inspect LD Stores.",
    no_args_is_help=True,
    add_completion=False,
)

_THREADS = {"min": 1}
_REFUSED = (Refusal, InputError, VariantNormalisationError, GenotypeExtraMissing, ToolFailed)


def _exits(command: str) -> Callable[[Callable[..., int]], Callable[..., None]]:
    """Run one command: refuse an old environment variable first, map a refusal to exit 2 and
    its status to the process's exit code."""

    def decorate(run: Callable[..., int]) -> Callable[..., None]:
        @functools.wraps(run)
        def command_with_status(*args: Any, **options: Any) -> None:
            try:
                env.refuse_legacy()
                status = run(*args, **options)
            except _REFUSED as problem:
                print(f"opengwasdb ld {command}: {problem}", file=sys.stderr)
                status = 2
            if status:
                raise typer.Exit(status)

        return command_with_status

    return decorate


def _given(**options: Any) -> dict[str, Any]:
    """The options the command line set; the rest keep the defaults the callee declares."""
    return {name: value for name, value in options.items() if value is not None}


def _info_min(text: str | None) -> dict[str, Any]:
    """`--info-min`: a number, or `none` for no INFO filter; left out, `BuildInputs`' default."""
    if text is None:
        return {}
    if text.lower() == "none":
        return {"info_min": None}
    try:
        return {"info_min": float(text)}
    except ValueError:
        raise typer.BadParameter(
            f"needs a number or none, not {text!r}", param_hint="--info-min"
        ) from None


_PcCheckFrom = Annotated[
    Path | None,
    typer.Option(
        help="the ancestry's main Store, whose passed PC Check a build of Y or MT alone records "
        "in place of running one (ADR 0109, D5)",
    ),
]


@ld_app.command("build")
@_exits("build")
def build_command(
    out: Annotated[Path, typer.Argument(help="the Store to write; it must not exist")],
    *,
    genotypes: Annotated[
        bool, typer.Option("--genotypes", help="write a Genotype Store sidecar")
    ] = False,
    pgen: Annotated[list[Path], typer.Option(help="repeat for one file per chromosome")],
    keep: Annotated[Path, typer.Option()],
    pcs: Annotated[Path | None, typer.Option()] = None,
    pc_source: Annotated[str | None, typer.Option()] = None,
    panel_id: Annotated[str, typer.Option()],
    ancestry: Annotated[str, typer.Option()],
    genotype_source: Annotated[str, typer.Option()],
    r_scale: Annotated[
        int,
        typer.Option(
            help="the store's r scale, r̂ = code / r_scale, as ADR 0090 sets it for the panel; "
            "no default",
        ),
    ],
    t_partner: Annotated[
        float,
        typer.Option(
            help="the r² a pair within near_bp must reach to be in the Partner Rows; "
            "no default, and never above t_far (partner-rows §3)",
        ),
    ],
    byte_genome: _ByteGenome,
    k: Annotated[int | None, typer.Option()] = None,
    k_min: Annotated[int | None, typer.Option()] = None,
    mac_min: Annotated[int | None, typer.Option()] = None,
    mac_min_haploid: Annotated[
        int | None, typer.Option(help="the MAC floor on Y and MT (ADR 0109); default 10")
    ] = None,
    info_min: Annotated[str | None, typer.Option(help="a number, or none")] = None,
    threads: Annotated[int | None, typer.Option()] = None,
    pc_check_from: _PcCheckFrom = None,
) -> int:
    """Build an LD Store from a Source Panel (docs/spec/build-inputs.md)."""
    inputs = BuildInputs(
        pgen=tuple(pgen),
        keep=keep,
        pcs=pcs,
        pc_source=pc_source,
        panel_id=panel_id,
        ancestry=ancestry,
        genotype_source=genotype_source,
        r_scale=r_scale,
        t_partner=t_partner,
        byte_genome=byte_genome,
        **_given(k=k, k_min=k_min, mac_min=mac_min, mac_min_haploid=mac_min_haploid),
        **_given(pc_check_from=pc_check_from),
        **_info_min(info_min),
    )
    builder = build_genotypes if genotypes else build
    print(json.dumps(builder(inputs, out, **_given(threads=threads)), indent=1))
    return 0


# The defaults quoted below are `ImportInputs`' own: its `far_target_bp` and `displaced_cap` default
# to these same policy constants, so the help text names the one source.
_FarTarget = Annotated[
    int | None,
    typer.Option(
        min=NEAR_BP + 1,
        max=FAR_BP,
        help="complete radius every chromosome must reach, after dropping displaced liftover "
        f"(default {FAR_TARGET_BP}; above the Near Band, at most far_bp)",
    ),
]
_DisplacedCap = Annotated[
    int | None,
    typer.Option(
        min=0,
        help="most variants one displaced liftover segment may lose; a larger one refuses "
        f"(default {DISPLACED_CAP})",
    ),
]


#: The GRCh38 Byte Genome a build or an import forms each CPRA against (ADR 0108 §7; #462).
_ByteGenome = Annotated[
    Path,
    typer.Option(help="the GRCh38 Byte Genome each CPRA is formed against (ADR 0108 §7)"),
]
_Ledger = Annotated[Path | None, typer.Option(help="supplied part listing/SHA-256 ledger")]
_Parts = Annotated[Path | None, typer.Option(help="read-only directory of existing parts")]
_DeleteParts = Annotated[
    bool | None, typer.Option("--delete-parts", help="delete owned downloads after close")
]
_DownloadWorkers = Annotated[
    int | None, typer.Option(help="parts of a chromosome downloaded at once", **_THREADS)
]
_JoinOnto = Annotated[
    Path | None,
    typer.Option(
        help="a published or joined Store to join this import onto, read only, into OUT: its "
        "chromosomes and the imported ones (ADR 0109, #519 R3)",
    ),
]
_PlanOnly = Annotated[
    bool,
    typer.Option(
        "--plan-only",
        help="write WORK/plan.json and the lifted tables, then exit: no listing, no "
        "download, OUT not created; the same command without it resumes from the plan",
    ),
]


def _import_result(inputs: Any, out: Path, plan_only: bool) -> Mapping[str, object]:
    """Run the import, or only its plan, and return what the command prints."""
    # Optional dependencies are loaded only on this path, never when opening an LD Store.
    from opengwasdb.ld.build.importing.run import _plan_path, import_panukb, plan_panukb

    if not plan_only:
        return import_panukb(inputs, out)
    plan = plan_panukb(inputs, out)
    return {
        "plan": str(_plan_path(inputs)),
        "far_bp": plan["far_bp"],
        "chromosomes": list(plan["chromosomes"]),
    }


@ld_app.command("import")
@_exits("import")
def import_command(
    out: Annotated[Path, typer.Argument(help="the Store to write; it must not exist")],
    *,
    metadata: Annotated[Path, typer.Option()],
    variants: Annotated[Path, typer.Option()],
    chain: Annotated[Path, typer.Option()],
    byte_genome: _ByteGenome,
    work: Annotated[Path, typer.Option()],
    ledger: _Ledger = None,
    parts: _Parts = None,
    delete_parts: _DeleteParts = None,
    threads: Annotated[int | None, typer.Option(**_THREADS)] = None,
    download_workers: _DownloadWorkers = None,
    far_target_bp: _FarTarget = None,
    displaced_cap: _DisplacedCap = None,
    plan_only: _PlanOnly = False,
    join_onto: _JoinOnto = None,
) -> int:
    """Import Pan-UKB published LD (ADR 0101)."""
    from opengwasdb.ld.build.importing.run import ImportInputs

    inputs = ImportInputs(
        metadata=metadata,
        variants=variants,
        chain=chain,
        byte_genome=byte_genome,
        work=work,
        **_given(
            ledger=ledger,
            parts=parts,
            delete_parts=delete_parts,
            threads=threads,
            download_workers=download_workers,
            far_target_bp=far_target_bp,
            displaced_cap=displaced_cap,
            join_onto=join_onto,
        ),
    )
    try:
        made = _import_result(inputs, out, plan_only)
    except (ValueError, OSError) as problem:
        raise InputError(str(problem)) from problem
    print(json.dumps(made, indent=1))
    return 0


_Donor = Annotated[Path, typer.Option(help="the legacy A1-signed 0.2.0 Pan-UKB Store, read only")]
_Bindings = Annotated[
    Path,
    typer.Option(
        help="directory of <chrom>.binding.npz: each donor row's source row, sign, position"
    ),
]
_KeptFar = Annotated[
    int, typer.Option(help="the donor's radius, which the conversion keeps", min=NEAR_BP + 1)
]
_VerifiedParts = Annotated[
    list[Path], typer.Option(help="read-only directory of verified source parts; repeatable")
]
_Chromosomes = Annotated[
    str | None, typer.Option(help="comma-separated donor chromosomes (default: all)")
]
_Workers = Annotated[
    int | None, typer.Option(help="chromosomes written at once, one process each", **_THREADS)
]
_ConvertPlanOnly = Annotated[
    bool,
    typer.Option(
        "--plan-only",
        help="write WORK/conversion.json, after target-only rows' diagonal QC, and print the "
        "parts it reads and those on no --parts folder, then exit: OUT not created; the same "
        "command without it resumes from the plan",
    ),
]
_DonorRowsOnly = Annotated[
    bool,
    typer.Option(
        "--donor-rows-only",
        help="keep only the rows the donor holds: a row only the source holds is excluded and "
        "recorded, never read (owner ruling, 2 December 2026); the plan's identity records it",
    ),
]
_GenomeDigest = Annotated[
    str, typer.Option(help="the Byte Genome's pinned sequence digest; another is refused")
]


@ld_app.command("convert-legacy")
@_exits("convert-legacy")
def convert_legacy_command(
    out: Annotated[Path, typer.Argument(help="the CPRA Store to write; it must not exist")],
    *,
    donor: _Donor,
    bindings: _Bindings,
    far_bp: _KeptFar,
    metadata: Annotated[Path, typer.Option()],
    variants: Annotated[Path, typer.Option()],
    chain: Annotated[Path, typer.Option()],
    byte_genome: _ByteGenome,
    byte_genome_digest: _GenomeDigest,
    work: Annotated[Path, typer.Option()],
    ledger: Annotated[Path, typer.Option(help="part listing: the size of every part")],
    parts: _VerifiedParts,
    chromosomes: _Chromosomes = None,
    threads: Annotated[int | None, typer.Option(**_THREADS)] = None,
    workers: _Workers = None,
    plan_only: _ConvertPlanOnly = False,
    donor_rows_only: _DonorRowsOnly = False,
) -> int:
    """Convert a legacy Pan-UKB LD Store to a CPRA Store once, re-signed for ALT (#532)."""
    from opengwasdb.ld.build.importing.converting import (
        ConvertInputs,
        convert_panukb,
        plan_conversion,
    )
    from opengwasdb.ld.build.importing.run import ImportInputs

    importing = ImportInputs(
        metadata=metadata,
        variants=variants,
        chain=chain,
        byte_genome=byte_genome,
        work=work,
        ledger=ledger,
        **_given(threads=threads),
    )
    inputs = ConvertInputs(
        importing=importing,
        donor=donor,
        bindings=bindings,
        parts=tuple(parts),
        far_bp=far_bp,
        genome_digest=byte_genome_digest,
        chromosomes=tuple(chromosomes.split(",")) if chromosomes else None,
        donor_rows_only=donor_rows_only,
        **_given(workers=workers),
    )
    try:
        made = plan_conversion(inputs, out) if plan_only else convert_panukb(inputs, out)
    except (ValueError, OSError) as problem:
        raise InputError(str(problem)) from problem
    print(json.dumps(made, indent=1))
    return 0


def report(findings: dict[str, list[Finding]]) -> int:
    """Print each rule's verdict and its findings; 1 when any rule failed, else 0."""
    for rule, found in findings.items():
        print(f"{'FAIL' if found else 'ok  '} {rule}")
        for finding in found:
            print(f"     {finding.where}: {finding.message}")
    return 1 if any(findings.values()) else 0


@ld_app.command("validate")
@_exits("validate")
def validate_command(
    location: Annotated[str, typer.Argument()],
    *,
    threads: Annotated[
        int | None, typer.Option(help="blocks read and checked at once", **_THREADS)
    ] = None,
) -> int:
    """Run every validation rule (docs/spec/ld-store.md §12)."""
    return report(validate_at(location, **_given(threads=threads)))


@ld_app.command("info")
@_exits("info")
def info_command(location: Annotated[str, typer.Argument()]) -> int:
    """Print the provenance."""
    print(json.dumps(open_store(location).provenance, indent=1))
    return 0


@ld_app.command("derive-partners")
@_exits("derive-partners")
def derive_command(
    store: Annotated[Path, typer.Argument()],
    *,
    t_partner: Annotated[
        float,
        typer.Option(
            help="the r² a pair within near_bp must reach to be in the Partner Rows; "
            "no default, and never above the store's t_far (partner-rows §3)",
        ),
    ],
    threads: Annotated[
        int | None, typer.Option(help="compressor threads within one chromosome", **_THREADS)
    ] = None,
    processes: Annotated[
        int | None, typer.Option(help="chromosomes derived at once, largest first", **_THREADS)
    ] = None,
    chromosomes: Annotated[
        list[str] | None,
        typer.Option(
            metavar="CHROM",
            help="a chromosome to derive; repeat for each; every one the store lacks by default",
        ),
    ] = None,
    drop_index: Annotated[
        bool,
        typer.Option(
            "--drop-index",
            help="afterwards remove a Proxy Index the store still holds — a leftover of a store "
            "derived before format 0.2.0 had none — if its Partner Rows pass their rules",
        ),
    ] = False,
) -> int:
    """Add the Partner Rows to an existing LD Store (docs/spec/partner-rows.md §6.2)."""
    made = derive_partners(
        store,
        t_partner=t_partner,
        chromosomes=chromosomes or None,
        drop_index=drop_index,
        **_given(threads=threads, processes=processes),
    )
    if made is None:
        print(
            f"opengwasdb ld derive-partners: {store}: the chromosomes asked for are derived, and "
            "the provenance is not written until every chromosome of the Variant Set has its "
            "Partner Rows (partner-rows §6.2)",
            file=sys.stderr,
        )
        return 0
    print(json.dumps(made, indent=1))
    return 0


def _plink2(binary: Path | None, threads: int, memory_mb: int) -> Plink2:
    """`--plink2`, else plink2 on PATH; refused, naming the option, if neither, or if the path
    given is not an executable file."""
    if binary is not None and not (binary.is_file() and os.access(binary, os.X_OK)):
        raise InputError(f"--plink2 {binary} is not an executable file")
    found = binary or (Path(w) if (w := shutil.which("plink2")) else None)
    if found is None:
        raise InputError("no plink2: pass --plink2 or put plink2 on PATH")
    return Plink2(found, threads, memory_mb)


@ld_app.command("convert")
@_exits("convert")
def convert_command(
    chromosome: Annotated[str, typer.Argument(help="Y or MT")],
    *,
    source: Annotated[
        Path, typer.Option(help="Y: the unphased chrY VCF; MT: the hard calls `mt-calls` wrote")
    ],
    keep: Annotated[Path, typer.Option(help="the ancestry's unrelated keep file (#IID)")],
    out: Annotated[Path, typer.Option(help="the fileset prefix to write")],
    panel: Annotated[str, typer.Option(help="the ancestry or panel, named in refusals")],
    sex: Annotated[
        Path | None,
        typer.Option(help="Y only: the `#IID SEX` file (1 male, 2 female); refused for MT"),
    ] = None,
    plink2: Annotated[Path | None, typer.Option(help="default: plink2 on PATH")] = None,
    threads: Annotated[int, typer.Option(min=1)] = 4,
    memory: Annotated[int, typer.Option(help="plink2's --memory, in MB", min=1)] = 8000,
) -> int:
    """Convert Y or MT to a pgen fileset of complete variants, by the owner's rules (ADR 0109).

    Writes the fileset at OUT, its effective keep `OUT.keep` and what each step dropped
    `OUT.conversion.json`; prints the counts."""
    job = haploid.Job(chromosome, source, keep, out, panel, sex)
    record = haploid.convert(job, _plink2(plink2, threads, memory))
    print(json.dumps(haploid.summary(record), indent=1))
    return 0


@ld_app.command("mt-calls")
@_exits("mt-calls")
def mt_calls_command(
    dense: Annotated[Path, typer.Option(help="the dense chrM VCF (GT, AD, DP)")],
    out: Annotated[Path, typer.Option(help="the haploid hard-call VCF to write (.vcf.gz)")],
) -> int:
    """Call MT haploid from reads (ADR 0109, decision 12); counts to `OUT.counts.json`."""
    counts = mt_calls.write_mt_calls(dense, out)
    print(json.dumps({k: v for k, v in counts.items() if k != mt_calls.UNCOVERED}, indent=1))
    return 0


@ld_app.command("panel")
@_exits("panel")
def panel_command(
    out: Annotated[Path, typer.Argument(help="the panel root; OUT/ANCESTRY must not exist")],
    *,
    blocks: Annotated[
        list[Path],
        typer.Option(help="a regions file (`chr start end`, optionally `ancestry`); repeat"),
    ],
    ancestry: Annotated[str, typer.Option()],
    genotypes: Annotated[
        Path | None,
        typer.Option(
            help="the ancestry's one Genotype Store, format 0.3.0 or later (#538); an older "
            "store is refused, naming its format"
        ),
    ] = None,
    ld_store: Annotated[
        Path | None,
        typer.Option(
            help="a CPRA LD Store (format 0.3.0), whose stored r gives a block's LD within the "
            "Near Band; with --genotypes, the EUR composite: the autosomes and non-PAR X from "
            "it, PAR1, PAR2, Y and MT from the Genotype Store (#539)"
        ),
    ] = None,
    chromosomes: Annotated[
        list[str] | None,
        typer.Option("--chromosome", metavar="CHROM", help="only these; repeat; all by default"),
    ] = None,
    threads: Annotated[
        int, typer.Option(help="BLAS threads for each block's decomposition", min=1)
    ] = 4,
    jobs: Annotated[
        int,
        typer.Option(
            help="blocks decomposed at once, each in a worker process of its own using "
            "--threads; peak memory is the blocks in flight, each its r and its eigenvectors",
            min=1,
        ),
    ] = 1,
) -> int:
    """Generate a CPRA-native completion panel (ADR 0114) from a one-Store Genotype Store of
    format 0.3.0 or later, a CPRA LD Store, or both as the EUR composite (#539).

    Prints the panel's digest (#327), its genome's sequence digest, its sources and its block
    counts."""
    from threadpoolctl import threadpool_limits

    from opengwasdb.ld.build.cpra_panel import Jobs

    spans, regions = _panel_regions(blocks, ancestry, chromosomes)
    workers = Jobs(jobs, threads) if jobs > 1 else None
    with _panel_parts(spans, genotypes, ld_store) as parts, threadpool_limits(limits=threads):
        from opengwasdb.ld.build.cpra_panel import generate_composite

        made = generate_composite(parts, out, ancestry=ancestry, regions=regions, jobs=workers)
    _print_panel(made, out / ancestry)
    return 0


@ld_app.command("panel-join")
@_exits("panel-join")
def panel_join_command(
    out: Annotated[Path, typer.Argument(help="the panel root; OUT/ANCESTRY must not exist")],
    *,
    panels: Annotated[
        list[str],
        typer.Option(
            "--panel", metavar="DIR[=CHROM,...]",
            help="a finished panel's ancestry directory, and the chromosomes it gives (all by "
            "default); repeat",
        ),
    ],
    ancestry: Annotated[str, typer.Option()],
) -> int:
    """Join finished CPRA-native panels of one ancestry into one, decomposing nothing (ADR 0120).

    A chromosome comes from one panel: two giving it are refused. Prints what `panel` prints."""
    from opengwasdb.ld.build.panel_join import join_panels

    made = join_panels([_panel_input(given) for given in panels], out, ancestry=ancestry)
    _print_panel(made, out / ancestry)
    return 0


def _panel_input(given: str) -> PanelInput:
    """`DIR` or `DIR=CHROM,...`; a list naming no chromosome is refused, not read as all."""
    from opengwasdb.ld.build.panel_join import PanelInput

    path, named, listed = given.partition("=")
    chromosomes = tuple(filter(None, listed.split(",")))
    if named and not chromosomes:
        raise InputError(f"--panel {given}: names no chromosome after `=`")
    return PanelInput(Path(path), chromosomes)


@ld_app.command("panukb-panel")
@_exits("panukb-panel")
def panukb_panel_command(
    out: Annotated[Path, typer.Argument(help="the panel root; OUT/ANCESTRY must not exist")],
    *,
    ancestry: Annotated[str, typer.Option(help="a Pan-UKB ancestry: AFR, AMR, CSA, EAS, MID")],
    blocks: Annotated[
        list[Path],
        typer.Option(help="a regions file (`chr start end`, optionally `ancestry`); repeat"),
    ],
    chain: Annotated[Path, typer.Option(help="the GRCh37 to GRCh38 chain")],
    byte_genome: _ByteGenome,
    work: Annotated[
        Path,
        typer.Option(help="holds the build until it is done; run again with it to resume"),
    ],
    chromosomes: Annotated[
        list[str] | None,
        typer.Option("--chromosome", metavar="CHROM", help="only these; repeat; all by default"),
    ] = None,
    jobs: Annotated[int, typer.Option(help="blocks decomposed at once", **_THREADS)] = 1,
    threads: Annotated[int, typer.Option(help="BLAS threads for each block", **_THREADS)] = 4,
    lift_processes: Annotated[int, typer.Option(help="variant lifts at once", **_THREADS)] = 8,
    download_workers: Annotated[int, typer.Option(help="downloads at once", **_THREADS)] = 8,
) -> int:
    """Generate a completion panel of an ancestry's autosomes from Pan-UKB's published LD matrix
    (ADR 0121), a chromosome at a time, each one's downloads deleted once it is made.

    X, Y and MT come from another panel (`panel-join`). Prints what `panel` prints."""
    from opengwasdb.ld.build.cpra_panel import Jobs
    from opengwasdb.ld.build.panukb_panel import BlockSet, Resources, build_panukb_panel
    from opengwasdb.ld.build.panukb_source import Reference

    spans, regions = _panel_regions(blocks, ancestry, chromosomes)
    made = build_panukb_panel(
        BlockSet(spans, regions), out, ancestry=ancestry,
        reference=Reference(chain, byte_genome), work=work,
        resources=Resources(Jobs(jobs, threads), lift_processes, download_workers),
    )
    _print_panel(made, out / ancestry)
    return 0


def _print_panel(made: GeneratedPanel, panel: Path) -> None:
    """What `panel` prints: the panel's path and digest, its genome, sources and counts."""
    record = made.provenance
    print(json.dumps({
        "panel": str(panel),
        "panel_digest": made.digest,
        "sequence_digest": record["sequence_digest"],
        "sources": record["sources"],
        "n_blocks": len(record["blocks"]),
        "n_variants": sum(block["n_variants"] for block in record["blocks"].values()),
        "empty_blocks": record["empty_blocks"],
    }, indent=1))


def _panel_regions(
    blocks: list[Path], ancestry: str, chromosomes: list[str] | None
) -> tuple[list[BlockSpan], list[RegionsRecord]]:
    """Each regions file's blocks of `ancestry` on `chromosomes` (all where None), and its
    record, the SHA-256 of the one read its blocks were parsed from (`read_regions`)."""
    from opengwasdb.ld.build.cpra_panel import read_regions

    spans: list[BlockSpan] = []
    regions: list[RegionsRecord] = []
    for path in blocks:
        defined, read = read_regions(path, ancestry)
        spans += [span for span in defined if not chromosomes or span.chrom in chromosomes]
        regions.append(read)
    return spans, regions


@contextmanager
def _panel_parts(
    spans: list[BlockSpan], genotypes: Path | None, ld_store: Path | None
) -> Iterator[list[Part]]:
    """The panel's parts: every span from the one source given, or the EUR composite's split
    (`composite_parts`) when both are."""
    from opengwasdb.ld.build.cpra_panel import GenotypeStoreSource, Part, composite_parts
    from opengwasdb.ld.build.ld_store_source import LdStoreSource

    if genotypes is None and ld_store is None:
        raise InputError("a panel needs a source: --genotypes, --ld-store, or both")
    with ExitStack() as stack:
        gt = stack.enter_context(GenotypeStoreSource.open(genotypes)) if genotypes else None
        ld = stack.enter_context(LdStoreSource.open(ld_store)) if ld_store else None
        if gt is not None and ld is not None:
            yield composite_parts(spans, ld_store=ld, genotypes=gt)
        else:
            source: LdSource | None = gt or ld
            assert source is not None
            yield [Part(source, spans)]


def main(argv: Sequence[str] | None = None) -> int:
    """Run one `opengwasdb ld` command line and return its exit status.

    The entry point a test or a script calls; the same commands are `opengwasdb ld …`. A command
    line the parser refuses exits 2 with click's usage message, as a `SystemExit`.
    """
    try:
        status = ld_app(
            args=None if argv is None else list(argv),
            prog_name="opengwasdb ld",
            standalone_mode=False,
        )
    except Exception as problem:
        # The parser's own refusals (a ClickException, whichever click typer carries): its usage
        # message, then exit 2. Matched by what they offer, so this needs no import of click,
        # which newer typer vendors and older typer takes from the environment.
        if not (hasattr(problem, "show") and hasattr(problem, "exit_code")):
            raise
        problem.show()
        raise SystemExit(problem.exit_code) from None
    return int(status or 0)


__all__ = ["ld_app", "main", "report"]
